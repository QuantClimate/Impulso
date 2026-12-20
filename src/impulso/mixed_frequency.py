"""Mixed-frequency and ragged-edge Bayesian VAR (Schorfheide & Song 2015).

`MixedFrequencyVAR` is a sibling estimator to `VAR` and `ConjugateVAR`
(following ADR-0004): it pairs a linear-Gaussian companion state-space
representation with Impulso's conjugate Normal-Inverse-Wishart engine
(`_conjugate`) and an exact Durbin-Koopman simulation smoother
(`_simulation_smoother`).

Every endogenous variable evolves at a common base (highest) frequency, while
observed columns may contain arbitrary `NaN` gaps, staggered starts, ragged
edges at the end of the sample, or lower-frequency linear temporal
aggregations (`"quarterly_average"`, `"quarterly_sum"`, `"mariano_murasawa"`,
or custom weight vectors via `Aggregation`).

`MixedFrequencyVAR.fit` returns `FittedMixedFrequencyVAR`, a subclass of
`FittedVAR` whose posterior satisfies the shared posterior schema (`B`,
`intercept`, `L`) and also retains the full `(chain, draw, time, var)`
posterior draws of the base-frequency latent panel (`y_latent`). All
downstream `FittedVAR` and `IdentifiedVAR` methods work unchanged, while
`latent_series()`, `nowcast()`, and `forecast()` propagate full filtering and
ragged-edge uncertainty.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import Field, field_validator, model_validator

from impulso._arviz_compat import InferenceDataLike, make_idata
from impulso._base import ImpulsoBaseModel, ImpulsoModel
from impulso._conjugate import split_intercept
from impulso._mf_sampler import sample_mf_bvar
from impulso._posterior import COEFFICIENTS, INTERCEPT, LATENT_ENDOG, posterior_dataset
from impulso._posterior_validation import validate_posterior_schema
from impulso._time import coerce_datetime_index, extract_xarray_columns
from impulso.data import VARData, _duplicates, _format_names
from impulso.evidence import ModelEvidence
from impulso.fitted import FittedVAR
from impulso.observation import Gaussian
from impulso.priors import NIWPrior
from impulso.protocols import ErrorDistribution, VolatilityProcess
from impulso.volatility import Constant

if TYPE_CHECKING:
    from impulso.results import LatentSeriesResult


class Aggregation(ImpulsoModel):
    """Linear temporal-aggregation rule linking base-frequency states to an observed series.

    When a variable is observed at date `t`, the observation satisfies

        z_t = sum_{l=0}^{m - 1} weights[l] * y_{t - l},

    where `weights[0]` multiplies the contemporaneous base-frequency value
    `y_t`, `weights[1]` multiplies `y_{t-1}`, and so on.

    Attributes:
        weights: Non-empty tuple of finite aggregation weights `(w_0, ..., w_{m-1})`,
            not all zero.
        kind: Descriptive label (`"point"`, `"average"`, `"sum"`,
            `"mariano_murasawa"`, or `"custom"`).
    """

    weights: tuple[float, ...]
    kind: str = "custom"

    @field_validator("weights")
    @classmethod
    def _validate_weights(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if len(value) == 0:
            raise ValueError("Aggregation weights must be non-empty.")
        if not all(math.isfinite(w) for w in value):
            raise ValueError(f"Aggregation weights must be finite, got {value!r}.")
        if not any(w != 0.0 for w in value):
            raise ValueError("Aggregation weights must contain at least one non-zero entry.")
        return value

    @property
    def window(self) -> int:
        """Number of base-frequency periods spanned by this aggregation."""
        return len(self.weights)

    @classmethod
    def point(cls) -> Aggregation:
        """Direct base-frequency observation (or end-of-period stock): `z_t = y_t`."""
        return cls(weights=(1.0,), kind="point")

    @classmethod
    def average(cls, periods: int = 3) -> Aggregation:
        """Equal-weighted temporal average over `periods` base-frequency periods.

        Args:
            periods: Number of base-frequency periods per low-frequency
                observation (e.g. `3` for monthly-to-quarterly averages,
                `4` for quarterly-to-annual averages). Must be >= 2.
        """
        if periods < 2:
            raise ValueError(f"periods must be >= 2 for average aggregation, got {periods}.")
        w = 1.0 / periods
        return cls(weights=(w,) * periods, kind="average")

    @classmethod
    def sum(cls, periods: int = 3) -> Aggregation:
        """Cumulative temporal sum over `periods` base-frequency periods.

        Args:
            periods: Number of base-frequency periods per low-frequency flow
                observation (e.g. `3` for total quarterly rainfall or
                emissions from monthly flows). Must be >= 2.
        """
        if periods < 2:
            raise ValueError(f"periods must be >= 2 for sum aggregation, got {periods}.")
        return cls(weights=(1.0,) * periods, kind="sum")

    @classmethod
    def mariano_murasawa(cls, periods: int = 3) -> Aggregation:
        """Mariano-Murasawa (2003) log-difference aggregation weights.

        Approximates the low-frequency log-change of a temporal average in terms
        of base-frequency log-changes. For `periods=3` (quarterly growth from
        monthly growth) this gives `(1/3, 2/3, 1, 2/3, 1/3)`.

        Args:
            periods: Frequency ratio (e.g. `3` for monthly-to-quarterly).
                Must be >= 2.
        """
        if periods < 2:
            raise ValueError(f"periods must be >= 2 for mariano_murasawa aggregation, got {periods}.")
        ramp = [i / periods for i in range(1, periods + 1)]
        weights = tuple(ramp + ramp[-2::-1])
        return cls(weights=weights, kind="mariano_murasawa")


_AGGREGATION_SHORTHANDS: dict[str, Aggregation] = {
    "point": Aggregation.point(),
    "quarterly_average": Aggregation.average(3),
    "quarterly_sum": Aggregation.sum(3),
    "mariano_murasawa": Aggregation.mariano_murasawa(3),
}


def resolve_aggregation(spec: Aggregation | str) -> Aggregation:
    """Resolve a string shorthand or `Aggregation` instance into an `Aggregation`.

    Supported shorthands: `"point"`, `"quarterly_average"`, `"quarterly_sum"`,
    `"mariano_murasawa"`. For other frequency ratios (e.g. annual-from-monthly
    or annual-from-quarterly), pass `Aggregation.average(k)` or
    `Aggregation.sum(k)` directly.
    """
    if isinstance(spec, Aggregation):
        return spec
    if isinstance(spec, str):
        if spec in _AGGREGATION_SHORTHANDS:
            return _AGGREGATION_SHORTHANDS[spec]
        valid = ", ".join(repr(k) for k in sorted(_AGGREGATION_SHORTHANDS))
        raise ValueError(
            f"Unknown aggregation shorthand {spec!r}. Valid shorthands: {valid}; "
            "or pass an `Aggregation` instance directly."
        )
    raise TypeError(f"Aggregation must be an Aggregation instance or string shorthand, got {type(spec).__name__}.")


class MixedFrequencyData(ImpulsoBaseModel):
    """Immutable, validated data container for mixed-frequency and ragged-edge VARs.

    Unlike `VARData` — which requires every entry to be finite —
    `MixedFrequencyData` permits `NaN` entries to represent unobserved
    intra-period dates for lower-frequency series, in-sample missing
    observations, staggered start dates, and trailing ragged edges. Non-finite
    infinities (`+/-inf`) are still rejected at construction.

    Attributes:
        endog: Base-frequency array of shape `(T, n)` with `T >= 2`, `n >= 2`.
            `NaN` marks missing or intra-period unobserved values. Read-only.
        endog_names: Unique names of the `n` endogenous variables.
        index: Strictly increasing, unique base-frequency `DatetimeIndex` of
            length `T`.
        aggregations: Mapping from every variable name in `endog_names` to its
            `Aggregation` rule. Variables omitted at construction default to
            `Aggregation.point()`.
    """

    endog: np.ndarray = Field(repr=False)
    endog_names: list[str]
    index: pd.DatetimeIndex = Field(repr=False)
    aggregations: dict[str, Aggregation] = Field(default_factory=dict)

    @field_validator("aggregations", mode="before")
    @classmethod
    def _coerce_aggregations(cls, value: object) -> object:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise TypeError(f"aggregations must be a mapping, got {type(value).__name__}.")
        return {str(k): resolve_aggregation(v) for k, v in value.items()}

    def _validate_shapes_and_index(self, endog: np.ndarray) -> None:
        if endog.ndim != 2:
            raise ValueError(f"endog must be 2-D (T, n), got shape {endog.shape}.")
        t_obs, n_vars = endog.shape
        if n_vars < 2:
            raise ValueError(f"Minimum 2 endogenous variables required, got {n_vars}.")
        if t_obs < 2:
            raise ValueError(f"Minimum 2 time periods required, got {t_obs}.")
        if len(self.endog_names) != n_vars:
            raise ValueError(f"endog_names length {len(self.endog_names)} != endog columns {n_vars}.")
        if len(self.index) != t_obs:
            raise ValueError(f"index length {len(self.index)} != endog rows {t_obs}.")
        if not self.index.is_unique:
            raise ValueError("index has duplicate dates; each row must be a distinct period.")
        if not self.index.is_monotonic_increasing:
            raise ValueError("index must be sorted oldest-first; call df.sort_index() before building the data.")

    def _validate_values_and_names(self, endog: np.ndarray) -> None:
        dups = _duplicates(self.endog_names)
        if dups:
            raise ValueError(f"endog_names must be unique, got duplicates: {_format_names(dups)}.")
        if np.isinf(endog).any():
            raise ValueError("endog contains infinite values (+/-inf); only finite numbers and NaN are allowed.")
        for j, name in enumerate(self.endog_names):
            finite_vals = endog[np.isfinite(endog[:, j]), j]
            if finite_vals.size < 2:
                raise ValueError(
                    f"Endogenous variable {name!r} has only {finite_vals.size} observed value(s); "
                    "at least 2 finite observations are required."
                )
            if float(np.ptp(finite_vals)) == 0.0:
                raise ValueError(
                    f"Endogenous variable {name!r} is constant across all observed dates; "
                    "every series must vary within the sample."
                )

    @model_validator(mode="after")
    def _validate(self) -> Self:
        endog = np.asarray(self.endog, dtype=np.float64)
        self._validate_shapes_and_index(endog)
        self._validate_values_and_names(endog)

        unknown = [k for k in self.aggregations if k not in self.endog_names]
        if unknown:
            raise ValueError(
                f"aggregations contains unknown variable(s): {_format_names(unknown)}. "
                f"Known endog_names: {_format_names(self.endog_names)}."
            )

        resolved_aggs = {name: self.aggregations.get(name, Aggregation.point()) for name in self.endog_names}
        endog_copy = endog.copy()
        endog_copy.flags.writeable = False
        object.__setattr__(self, "endog", endog_copy)
        object.__setattr__(self, "aggregations", resolved_aggs)
        return self

    @classmethod
    def from_df(
        cls,
        df: pd.DataFrame,
        endog: list[str],
        aggregations: Mapping[str, Aggregation | str] | None = None,
    ) -> MixedFrequencyData:
        """Construct `MixedFrequencyData` from a base-frequency pandas DataFrame.

        Args:
            df: DataFrame indexed by a base-frequency `DatetimeIndex` or
                `PeriodIndex` (converted via `to_timestamp()`), with `NaN` in
                unobserved entries (intra-quarter dates, gaps, or ragged edges).
            endog: Endogenous column names in variable order.
            aggregations: Optional mapping from variable name to an
                `Aggregation` or shorthand (`"point"`, `"quarterly_average"`,
                `"quarterly_sum"`, `"mariano_murasawa"`). Omitted variables
                default to `"point"`.

        Returns:
            Validated, read-only `MixedFrequencyData`.

        Raises:
            TypeError: If `df.index` is not a `pd.DatetimeIndex` or
                `pd.PeriodIndex`.
            ValueError: If any column in `endog` is missing from `df` or fails
                validation.
        """
        index = coerce_datetime_index(df.index)
        missing_cols = [c for c in endog if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Columns not found in DataFrame: {_format_names(missing_cols)}.")

        return cls(
            endog=df[endog].to_numpy(dtype=np.float64, copy=True, na_value=np.nan),
            endog_names=list(endog),
            index=index,
            aggregations=dict(aggregations) if aggregations is not None else {},
        )

    @classmethod
    def from_xarray(
        cls,
        ds: xr.Dataset,
        endog: list[str],
        aggregations: Mapping[str, Aggregation | str] | None = None,
        *,
        time_dim: str = "time",
    ) -> MixedFrequencyData:
        """Construct `MixedFrequencyData` from a base-frequency `xarray.Dataset`.

        Each variable in `endog` must be 1-D along `time_dim`; `NaN` entries
        are preserved as unobserved intra-period dates, sensor gaps, or ragged
        edges. Standard `datetime64` coordinates and Gregorian-compatible
        `cftime` calendars are coerced to a `pd.DatetimeIndex`.

        Args:
            ds: Source `xarray.Dataset` at the shared base frequency.
            endog: Endogenous data-variable names in variable order.
            aggregations: Optional mapping from variable name to an
                `Aggregation` or shorthand. Omitted variables default to
                `"point"`.
            time_dim: Name of the time dimension and coordinate. Defaults to
                `"time"`.

        Returns:
            Validated, read-only `MixedFrequencyData`.
        """
        endog_arr, index = extract_xarray_columns(ds, endog, time_dim=time_dim)
        return cls(
            endog=endog_arr,
            endog_names=list(endog),
            index=index,
            aggregations=dict(aggregations) if aggregations is not None else {},
        )

    @property
    def observed_mask(self) -> np.ndarray:
        """Boolean array of shape `(T, n)` marking observed (finite) entries."""
        return np.isfinite(self.endog)

    def weights_tuple(self) -> tuple[np.ndarray, ...]:
        """Aggregation weight arrays in `endog_names` column order."""
        return tuple(np.asarray(self.aggregations[name].weights, dtype=np.float64) for name in self.endog_names)

    def ragged_edge_start(self, variable: str | None = None) -> pd.Timestamp | None:
        """First date of the trailing unobserved (ragged-edge) tail, or `None`.

        Args:
            variable: Optional variable name. When `None`, returns the earliest
                trailing unobserved date across all variables (the start of the
                system's ragged edge).

        Returns:
            `pd.Timestamp` of the first trailing missing date, or `None` when
            every considered variable is observed at the final date `index[-1]`.

        Raises:
            ValueError: If `variable` is not in `endog_names`.
        """
        if variable is not None:
            if variable not in self.endog_names:
                raise ValueError(f"Unknown variable {variable!r}; expected one of {self.endog_names}.")
            cols = [self.endog_names.index(variable)]
        else:
            cols = list(range(len(self.endog_names)))

        n_obs = self.endog.shape[0]
        earliest_tail: int | None = None
        for j in cols:
            last_obs = int(np.flatnonzero(np.isfinite(self.endog[:, j]))[-1])
            if last_obs < n_obs - 1:
                tail_start = last_obs + 1
                if earliest_tail is None or tail_start < earliest_tail:
                    earliest_tail = tail_start

        return None if earliest_tail is None else self.index[earliest_tail]

    def missing_summary(self) -> pd.DataFrame:
        """Per-variable observation counts, date spans, and aggregation rules.

        Returns:
            DataFrame indexed by `endog_names` with columns `aggregation`,
            `window`, `observed`, `missing`, `first_observed`, and
            `last_observed`.
        """
        rows = []
        n_obs = self.endog.shape[0]
        for j, name in enumerate(self.endog_names):
            obs_idx = np.flatnonzero(np.isfinite(self.endog[:, j]))
            agg = self.aggregations[name]
            rows.append({
                "aggregation": agg.kind,
                "window": agg.window,
                "observed": int(obs_idx.size),
                "missing": int(n_obs - obs_idx.size),
                "first_observed": self.index[int(obs_idx[0])],
                "last_observed": self.index[int(obs_idx[-1])],
            })
        return pd.DataFrame(rows, index=pd.Index(self.endog_names, name="variable"))


class FittedMixedFrequencyVAR(FittedVAR):
    """Fitted mixed-frequency / ragged-edge Bayesian VAR.

    Subclasses `FittedVAR` so every reduced-form and structural method
    (`set_identification_strategy`, `granger_causality`, `sigma`, `coefficients`,
    `intercepts`) works directly.

    * `self.idata.posterior["y_latent"]` stores the full `(chain, draw, time, var)`
      smoothed base-frequency posterior draws.
    * `self.mf_data` preserves the original mixed-frequency / ragged-edge
      observations and aggregation rules.
    * `self.data` holds a validated `VARData` populated with the posterior median
      base-frequency path (for downstream structural consumers such as
      `IdentifiedVAR.historical_decomposition`).
    * `self.forecast()`, `self.conditional_forecast()`, and
      `IdentifiedVAR.structural_scenario()` propagate each posterior draw from
      its *own* terminal latent lags `y_latent[:, :, -p:, :]` (via
      `impulso._scenario.deterministic_forecast_path`), preserving full
      filtering and ragged-edge uncertainty at short horizons.

    Attributes:
        mf_data: Original `MixedFrequencyData` used in estimation.
    """

    mf_data: MixedFrequencyData

    @classmethod
    def from_posterior(
        cls,
        idata: InferenceDataLike,
        data: VARData,
        n_lags: int,
        *,
        volatility: VolatilityProcess | None = None,
        error_dist: ErrorDistribution | None = None,
        pymc_model: Any = None,
        evidence: ModelEvidence | None = None,
        mf_data: MixedFrequencyData | None = None,
    ) -> FittedMixedFrequencyVAR:
        """Wrap a mixed-frequency posterior into a validated `FittedMixedFrequencyVAR`.

        Extends `FittedVAR.from_posterior` by requiring `mf_data` and validating
        the posterior's `y_latent` variable `(chain, draw, time, var)` against
        `mf_data.endog.shape`.

        Args:
            idata: InferenceData-schema container carrying the reduced-form
                posterior (`B`, `intercept`, `L`) and `y_latent`.
            data: Complete plug-in `VARData` (e.g. posterior-median latent path)
                consumed by downstream `IdentifiedVAR` methods.
            n_lags: Lag order.
            volatility: Volatility process (defaults to `Constant()`).
            error_dist: Observation error distribution (defaults to `Gaussian()`).
            pymc_model: Optional PyMC model (passed through).
            evidence: Optional `ModelEvidence` (passed through).
            mf_data: Original `MixedFrequencyData` (required).

        Returns:
            A validated `FittedMixedFrequencyVAR`.

        Raises:
            ValueError: If `mf_data` is omitted, its shape/names disagree with
                `data`, or `y_latent` is missing or mis-shaped.
        """
        if mf_data is None:
            raise ValueError(
                "FittedMixedFrequencyVAR.from_posterior requires `mf_data` (the original MixedFrequencyData). "
                "Use `FittedVAR.from_posterior` if you only have balanced VARData."
            )
        if (
            mf_data.endog_names != data.endog_names
            or mf_data.endog.shape != data.endog.shape
            or not mf_data.index.equals(data.index)
        ):
            raise ValueError(
                "FittedMixedFrequencyVAR.from_posterior: `mf_data` and `data` must have matching "
                "endog_names, shape, and index."
            )

        resolved_volatility = volatility if volatility is not None else Constant()
        resolved_error_dist = error_dist if error_dist is not None else Gaussian()
        posterior = posterior_dataset(idata)
        validate_posterior_schema(posterior, data, n_lags, resolved_volatility, resolved_error_dist)

        if LATENT_ENDOG not in posterior:
            raise ValueError(
                f"FittedMixedFrequencyVAR.from_posterior: posterior is missing required variable {LATENT_ENDOG!r}."
            )
        y_da = posterior[LATENT_ENDOG]
        expected_dims = ("chain", "draw", "time", "var")
        if set(y_da.dims) != set(expected_dims):
            raise ValueError(
                f"FittedMixedFrequencyVAR.from_posterior: {LATENT_ENDOG!r} has dims {y_da.dims}, "
                f"expected {expected_dims} (any order)."
            )
        n_obs, n_vars = mf_data.endog.shape
        if y_da.sizes["time"] != n_obs or y_da.sizes["var"] != n_vars:
            raise ValueError(
                f"FittedMixedFrequencyVAR.from_posterior: {LATENT_ENDOG!r} has (time, var) = "
                f"({y_da.sizes['time']}, {y_da.sizes['var']}), expected ({n_obs}, {n_vars})."
            )
        if not np.all(np.isfinite(y_da.values)):
            raise ValueError(
                f"FittedMixedFrequencyVAR.from_posterior: {LATENT_ENDOG!r} contains non-finite values (NaN or Inf)."
            )

        return cls.model_construct(
            idata=idata,
            n_lags=n_lags,
            data=data,
            var_names=list(data.endog_names),
            volatility=resolved_volatility,
            error_dist=resolved_error_dist,
            pymc_model=pymc_model,
            evidence=evidence,
            mf_data=mf_data,
        )

    def _rescaled_observed(self) -> np.ndarray:
        """Observed panel rescaled by `1 / sum(w)` so flows sit on base-frequency units."""
        obs = self.mf_data.endog.copy()
        for j, name in enumerate(self.mf_data.endog_names):
            w_sum = sum(self.mf_data.aggregations[name].weights)
            if abs(w_sum) > 1e-12 and w_sum != 1.0:
                obs[:, j] = obs[:, j] / w_sum
        return obs

    def latent_series(
        self,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        *,
        variables: list[str] | None = None,
    ) -> LatentSeriesResult:
        """Posterior distribution of the smoothed base-frequency series.

        Args:
            start: Optional inclusive start timestamp (or date string) to slice
                the returned window.
            end: Optional inclusive end timestamp (or date string).
            variables: Optional subset of variable names to include.

        Returns:
            `LatentSeriesResult` implementing Impulso's result quartet
            (`median`, `hdi`, `to_dataframe`, `plot`).

        Raises:
            ValueError: If `start`/`end` selects an empty window or `variables`
                contains an unknown name.
        """
        from impulso._scenario import resolve_output_window
        from impulso.results import LatentSeriesResult

        start_ts = pd.Timestamp(start) if start is not None else None
        end_ts = pd.Timestamp(end) if end is not None else None
        t0, t1 = resolve_output_window(self.mf_data.index, start_ts, end_ts)

        if variables is None:
            selected_vars = list(self.var_names)
            col_idx = list(range(len(self.var_names)))
        else:
            if not variables:
                raise ValueError("variables must be non-empty when specified.")
            unknown = [v for v in variables if v not in self.var_names]
            if unknown:
                raise ValueError(f"Unknown variable(s): {_format_names(unknown)}; expected subset of {self.var_names}.")
            selected_vars = list(variables)
            col_idx = [self.var_names.index(v) for v in selected_vars]

        posterior = self._posterior()
        y_da = posterior[LATENT_ENDOG].transpose("chain", "draw", "time", "var").isel(time=slice(t0, t1), var=col_idx)
        index_slice = self.mf_data.index[t0:t1]
        latent_da = xr.DataArray(
            y_da.values,
            dims=["chain", "draw", "time", "var"],
            coords={"time": ("time", index_slice), "var": selected_vars},
            name="latent",
        )
        obs_slice = self._rescaled_observed()[t0:t1][:, col_idx]
        return LatentSeriesResult(
            idata=make_idata(posterior_predictive=xr.Dataset({"latent": latent_da})),
            var_names=selected_vars,
            index=index_slice,
            observed=obs_slice,
        )

    def nowcast(self, variable: str | None = None) -> LatentSeriesResult:
        """Extract the posterior nowcast over the trailing ragged-edge window.

        Args:
            variable: Optional variable name. When specified, returns the
                trailing unobserved window for that variable only; when `None`,
                returns all variables from the earliest trailing unobserved
                date through the end of the sample.

        Returns:
            `LatentSeriesResult` over the ragged-edge dates.

        Raises:
            ValueError: If there are no trailing missing observations (no
                ragged edge) for the requested variable(s), or if `variable`
                is unknown.
        """
        start_ts = self.mf_data.ragged_edge_start(variable=variable)
        if start_ts is None:
            scope = f"variable {variable!r}" if variable is not None else "any variable"
            raise ValueError(
                f"No ragged edge found for {scope}: observed through the final date "
                f"{self.mf_data.index[-1]}. Use `latent_series()` for in-sample interpolation "
                "or `forecast()` for out-of-sample horizons."
            )
        variables = [variable] if variable is not None else None
        return self.latent_series(start=start_ts, variables=variables)


class MixedFrequencyVAR(ImpulsoBaseModel):
    """Mixed-frequency and ragged-edge Bayesian VAR estimator (Schorfheide & Song 2015).

    Estimates a conjugate Normal-Inverse-Wishart VAR at the base (highest)
    frequency using a blocked Gibbs sampler with an exact Durbin-Koopman
    simulation smoother for missing entries, ragged edges, and linear temporal
    aggregations (quarterly averages, quarterly sums, Mariano-Murasawa growth
    rates, or custom weights).

    Attributes:
        lags: Number of base-frequency lags `p` (>= 1).
        prior: Conjugate Minnesota `NIWPrior`. Set `select=True` to estimate
            Minnesota tightness `lambda_` jointly via Metropolis-within-Gibbs.
        draws: Number of retained posterior draws after burn-in.
        tune: Number of burn-in Gibbs iterations discarded before retention.
        thin: Thinning interval applied to retained draws (default `1`).
        seed: Optional RNG seed for reproducibility.
        initial_state_scale: Prior standard deviation multiplier (in empirical
            series SD units) on the initial companion state `s_{p-1}`.
    """

    lags: int = Field(ge=1)
    prior: NIWPrior = Field(default_factory=NIWPrior)
    draws: int = Field(1000, ge=1)
    tune: int = Field(500, ge=0)
    thin: int = Field(1, ge=1)
    seed: int | None = None
    initial_state_scale: float = Field(5.0, gt=0)

    @field_validator("prior", mode="before")
    @classmethod
    def _require_niw_prior(cls, value: object) -> object:
        """Reject non-conjugate prior objects with a clear message."""
        if isinstance(value, (Mapping, NIWPrior)):
            return value
        raise ValueError(
            f"MixedFrequencyVAR requires a conjugate NIWPrior, got {type(value).__name__}. "
            "Independent-Normal priors (e.g. MinnesotaPrior) belong to the PyMC/NUTS "
            "estimator: use `impulso.VAR(prior=...)` for balanced single-frequency data."
        )

    def fit(self, data: MixedFrequencyData | VARData) -> FittedMixedFrequencyVAR:
        """Estimate the mixed-frequency / ragged-edge BVAR by blocked Gibbs sampling.

        Args:
            data: A `MixedFrequencyData` panel (which may contain `NaN` gaps,
                ragged edges, and temporal aggregations) or a complete
                `VARData` panel (treated as all-point base-frequency data).

        Returns:
            A `FittedMixedFrequencyVAR` carrying both the standard reduced-form
            posterior (`B`, `intercept`, `L`) and the smoothed base-frequency
            draws (`y_latent`).

        Raises:
            ValueError: If `data` carries exogenous regressors (not supported
                by the conjugate state-space engine) or has `T <= lags`.
        """
        if isinstance(data, VARData):
            if data.exog is not None:
                raise ValueError(
                    "MixedFrequencyVAR does not support exogenous regressors. "
                    "Drop `exog` from VARData or use `impulso.VAR` for balanced VARX data."
                )
            mf_data = MixedFrequencyData(
                endog=data.endog,
                endog_names=list(data.endog_names),
                index=data.index,
            )
        else:
            mf_data = data

        n_obs_total = mf_data.endog.shape[0]
        if n_obs_total <= self.lags:
            raise ValueError(
                f"Sample length T={n_obs_total} must exceed lags={self.lags}; "
                "provide more observations or reduce `lags`."
            )

        result = sample_mf_bvar(
            mf_data.endog,
            mf_data.weights_tuple(),
            self.lags,
            self.prior,
            draws=self.draws,
            tune=self.tune,
            thin=self.thin,
            seed=self.seed,
            initial_state_scale=self.initial_state_scale,
        )

        intercept, b_lags = split_intercept(result["B_full"])
        posterior_vars: dict[str, tuple[list[str], object]] = {
            COEFFICIENTS: (["chain", "draw", "var", "coeff"], b_lags[None]),
            INTERCEPT: (["chain", "draw", "var"], intercept[None]),
            "L": (["chain", "draw", "var1", "var2"], result["L"][None]),
            LATENT_ENDOG: (["chain", "draw", "time", "var"], result["Y_latent"][None]),
        }
        for name, arr in result["hyperparameters"].items():
            posterior_vars[name] = (["chain", "draw"], arr[None])

        posterior = xr.Dataset(
            posterior_vars,
            coords={
                "time": ("time", mf_data.index),
                "var": mf_data.endog_names,
            },
        )
        posterior.attrs["in_sample_length"] = n_obs_total - self.lags
        if result["hyperparameters"]:
            posterior.attrs["metropolis_acceptance_rate"] = float(result["acceptance_rate"])

        idata = make_idata(posterior=posterior)
        median_path = np.median(result["Y_latent"], axis=0)
        plug_in_data = VARData(
            endog=median_path,
            endog_names=list(mf_data.endog_names),
            index=mf_data.index,
        )

        return FittedMixedFrequencyVAR.from_posterior(
            idata,
            plug_in_data,
            self.lags,
            volatility=Constant(),
            error_dist=Gaussian(),
            mf_data=mf_data,
        )
