"""Deterministic volatility break for the conjugate VAR (Lenza-Primiceri, 2020).

`ConjugateVolatility` is the query-surface adapter a conjugate fit attaches when
volatility is time-varying. It reports `L_t = s_t * L_base`, where
`L_base = posterior["L"]` is the base Cholesky factor drawn by the conjugate
engine and `s_t >= 0` is a deterministic volatility multiplier (so
`Sigma_t = s_t**2 * Sigma_base`). Alongside the read-only query surface it
exposes the two estimation-side hooks the marginal-likelihood sampler consumes:

- `hyperparameter_priors()` — the 1-D priors on the free volatility hyperparameters.
- `log_scales(theta, T)` — the in-sample log-scale path `log s_t` fed to
  `impulso._conjugate.log_marginal_likelihood(log_scales=...)`.

`PandemicBreak` implements the Lenza-Primiceri (2020) COVID-19 break: three free
outbreak scales at `t*`, `t*+1`, `t*+2` (March-May 2020) with Pareto(1, 1) priors
and a Beta-distributed geometric decay `rho` back toward 1 afterwards.

See docs/adr/0004-conjugate-var-is-a-sibling-estimator.md and the build contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
import pandas as pd
from pydantic import Field
from scipy import stats

from impulso._base import ImpulsoModel
from impulso._constants import Constants as C

if TYPE_CHECKING:
    import xarray as xr

    from impulso.data import VARData

# Hyperparameter names shared by `hyperparameter_priors`, `log_scales`, and the
# posterior variables the sampler packs. Kept in one place so the three stay in sync.
_SCALE_KEYS: tuple[str, str, str] = ("s_march", "s_april", "s_may")
_DECAY_KEY: str = "rho"


class _FrozenDist(Protocol):
    """Minimal structural type for a SciPy frozen 1-D distribution."""

    def logpdf(self, x: float) -> float: ...

    def support(self) -> tuple[float, float]: ...


@dataclass(frozen=True)
class Prior1D:
    """A one-dimensional hyperparameter prior: log-density plus bounded support.

    Thin wrapper over a SciPy frozen distribution so the marginal-likelihood
    sampler has a stable seam — `logpdf` for the objective, `support` for
    proposal bounds — that does not depend on SciPy's private frozen type.

    Attributes:
        dist: The underlying SciPy frozen distribution.
    """

    dist: _FrozenDist

    def logpdf(self, x: float) -> float:
        """Log prior density at `x` (`-inf` outside the support)."""
        return self.dist.logpdf(x)

    @property
    def support(self) -> tuple[float, float]:
        """`(lower, upper)` bounds of the prior support."""
        lower, upper = self.dist.support()
        return float(lower), float(upper)


class ConjugateVolatility(ImpulsoModel):
    """Query-surface adapter for a deterministically time-varying conjugate VAR.

    Reports `L_t = s_t * L_base`, where `L_base = posterior["L"]` is the base
    Cholesky factor drawn by the conjugate engine and `s_t` is a deterministic
    volatility multiplier whose schedule is defined by the subclass. The
    multiplier's free hyperparameters are estimated by the marginal-likelihood
    sampler through `hyperparameter_priors` and `log_scales`.

    Subclasses implement the schedule via `log_scales`, `hyperparameter_priors`,
    `_posterior_scales`, and `_forecast_indices`; the query surface itself
    (`cholesky_at` / `cholesky_path` / `forecast_cholesky_path`) is shared here.

    Attributes:
        is_time_varying: Always `True` — `Sigma_t` varies across `t`.
    """

    is_time_varying: bool = True

    # --- estimation-side surface (subclass-provided) ---
    def hyperparameter_priors(self) -> dict[str, Prior1D]:
        """1-D priors on the free volatility hyperparameters, keyed by name."""
        raise NotImplementedError

    def log_scales(self, theta: dict[str, float], T: int) -> np.ndarray:
        """In-sample log-scale path `log s_t` of shape `(T,)` for hyperparameters `theta`.

        Fed to `impulso._conjugate.log_marginal_likelihood(log_scales=...)`.
        """
        raise NotImplementedError

    # --- scale hooks (subclass-provided) ---
    def _posterior_scales(self, posterior: xr.Dataset, time_indices: np.ndarray) -> np.ndarray:
        """Posterior scale draws `s_t` at absolute in-sample `time_indices`.

        Returns shape `(chains, draws, len(time_indices))`.
        """
        raise NotImplementedError

    def _forecast_indices(self, steps: int) -> np.ndarray:
        """Absolute in-sample-equivalent time indices for forecast steps `0..steps-1`."""
        raise NotImplementedError

    # --- query surface (shared) ---
    def cholesky_at(self, posterior: xr.Dataset, t: int | None) -> np.ndarray:
        """Cholesky factor `L_t = s_t * L_base` at time `t` for every draw.

        Args:
            posterior: Dataset with the base factor `L` (chains, draws, n, n) and
                the subclass's scale-hyperparameter draws.
            t: In-sample time index. `None` returns the baseline factor
                (`s_t = 1`), i.e. the pandemic-free covariance — a deterministic
                break stores no explicit "most recent" time to resolve.

        Returns:
            `(chains, draws, n_vars, n_vars)`.

        Raises:
            ValueError: If `t` is negative or, when the posterior carries its
                `in_sample_length` attr, not below it.
        """
        base = posterior["L"].values
        if t is None:
            return base.copy()
        T = posterior.attrs.get("in_sample_length")
        if t < 0 or (T is not None and t >= T):
            raise ValueError(f"t={t} is out of range for the in-sample window [0, {T if T is not None else 'T'})")
        scale = self._posterior_scales(posterior, np.asarray([t]))[:, :, 0]  # (C, D)
        return scale[:, :, None, None] * base

    def cholesky_path(self, posterior: xr.Dataset, T: int) -> np.ndarray:
        """Cholesky factor path `L_t` for `t` in `0..T-1`.

        Returns `(chains, draws, T, n_vars, n_vars)`.
        """
        base = posterior["L"].values
        scale = self._posterior_scales(posterior, np.arange(T))  # (C, D, T)
        return scale[:, :, :, None, None] * base[:, :, None, :, :]

    def forecast_cholesky_path(
        self,
        posterior: xr.Dataset,
        steps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Cholesky factor path for `steps` ahead, continuing the deterministic decay.

        `rng` is accepted for parity with stochastic adapters and ignored — the
        post-sample scale path is deterministic given the posterior draws.

        The forecast anchor is the posterior's `in_sample_length` attr
        (stamped by `ConjugateVAR.fit`): step `k` continues the scale
        schedule at absolute index `in_sample_length + k`, so the forecast
        origin joins the last in-sample scale with no discontinuity.
        Posteriors without the attr fall back to the subclass's legacy
        `_forecast_indices` assumption with a warning.

        Returns `(chains, draws, steps, n_vars, n_vars)`.
        """
        import warnings

        base = posterior["L"].values
        anchor = posterior.attrs.get("in_sample_length")
        if anchor is None:
            warnings.warn(
                "posterior carries no 'in_sample_length' attr; falling back to the "
                "adapter's legacy forecast anchor, which assumes the estimation "
                "sample ends immediately after the break window. If the sample "
                "extends further, forecast volatility will be discontinuous at the "
                "origin — refit with a current ConjugateVAR (which stamps the attr) "
                "or set posterior.attrs['in_sample_length'].",
                UserWarning,
                stacklevel=2,
            )
            indices = self._forecast_indices(steps)
        else:
            indices = int(anchor) + np.arange(steps)
        scale = self._posterior_scales(posterior, indices)  # (C, D, steps)
        return scale[:, :, :, None, None] * base[:, :, None, :, :]


def _resolve_break_start(date: str | pd.Timestamp, data: VARData, lags: int) -> int:
    """Resolve a calendar break date into its lag-trimmed in-sample index."""
    if lags < 1:
        raise ValueError(f"lags must be >= 1, got {lags}.")
    ts = pd.Timestamp(date)
    matches = np.flatnonzero(data.index == ts)
    if matches.size == 0:
        raise ValueError(
            f"Break date {ts.isoformat()} not found in data.index "
            f"(spanning {data.index[0].isoformat()} to {data.index[-1].isoformat()})."
        )
    pos = int(matches[0])
    if pos < lags:
        raise ValueError(
            f"Break date {ts.isoformat()} is at row {pos}, which falls inside the first "
            f"{lags} observation(s) dropped as initial lags; the lag-trimmed estimation "
            f"sample starts at {data.index[lags].isoformat()}."
        )
    return pos - lags


class _BaseVolatilityBreak(ConjugateVolatility):
    """Shared implementation for deterministic multi-period volatility breaks."""

    start: int = Field(ge=0)

    def _scale_keys(self) -> tuple[str, ...]:
        raise NotImplementedError

    def _has_decay(self) -> bool:
        return True

    def hyperparameter_priors(self) -> dict[str, Prior1D]:
        outbreak = Prior1D(stats.pareto(b=1.0, scale=1.0))
        priors: dict[str, Prior1D] = dict.fromkeys(self._scale_keys(), outbreak)
        if self._has_decay():
            priors[_DECAY_KEY] = Prior1D(stats.beta(a=C.PANDEMIC_RHO_BETA_A, b=C.PANDEMIC_RHO_BETA_B))
        return priors

    def log_scales(self, theta: dict[str, float], T: int) -> np.ndarray:
        keys = self._scale_keys()
        n_periods = len(keys)
        if self.start + n_periods > T:
            raise ValueError(
                f"{type(self).__name__}(start={self.start}) does not fit the {T}-observation lag-trimmed sample: "
                f"its {n_periods} break period(s) need start <= {T - n_periods}. "
                "Set start to the break's index in the lag-trimmed data, or drop the break."
            )
        scale_values = [theta[key] for key in keys]
        rho = theta[_DECAY_KEY] if self._has_decay() else None
        return np.log(self._scale_series(scale_values, rho, np.arange(T)))

    def _posterior_scales(self, posterior: xr.Dataset, time_indices: np.ndarray) -> np.ndarray:
        scale_values = [posterior[key].values for key in self._scale_keys()]
        rho = posterior[_DECAY_KEY].values if self._has_decay() else None
        return self._scale_series(scale_values, rho, time_indices)

    def _forecast_indices(self, steps: int) -> np.ndarray:
        return self.start + len(self._scale_keys()) + np.arange(steps)

    def _scale_series(
        self,
        scale_values: list[float | np.ndarray],
        rho: float | np.ndarray | None,
        time_indices: np.ndarray,
    ) -> np.ndarray:
        """Volatility multiplier `s_t` at `time_indices`, shared by estimation and query paths.

        Accepts scalar hyperparameters (`theta`, giving shape `(M,)`) or
        `(chains, draws)` posterior-draw arrays (giving `(chains, draws, M)`),
        where `M = len(time_indices)`.
        """
        arrays = [np.asarray(v, dtype=float) for v in scale_values]
        rho_arr = np.asarray(rho, dtype=float) if rho is not None else None
        shapes = [arr.shape for arr in arrays]
        if rho_arr is not None:
            shapes.append(rho_arr.shape)
        batch = np.broadcast_shapes(*shapes)
        offset = np.asarray(time_indices) - self.start  # j = t - t*, shape (M,)

        def col(value: np.ndarray) -> np.ndarray:
            return np.broadcast_to(value, batch)[..., np.newaxis]  # (*batch, 1)

        scales = np.ones(batch + offset.shape, dtype=float)  # t < t* -> 1
        for k, arr in enumerate(arrays):
            scales = np.where(offset == k, col(arr), scales)

        n_periods = len(arrays)
        if rho_arr is not None:
            last_scale = col(arrays[-1])
            decay = 1.0 + (last_scale - 1.0) * col(rho_arr) ** (offset - (n_periods - 1))
            scales = np.where(offset >= n_periods, decay, scales)
        return scales


class VolatilityBreak(_BaseVolatilityBreak):
    """Date-flexible deterministic volatility break for `ConjugateVAR`.

    Generalises the Lenza-Primiceri (2020) break to any known-date regime or
    extreme event (volcanic eruptions, extreme weather/droughts, energy crises,
    financial crashes) with configurable break duration `periods` and optional
    geometric decay back toward baseline volatility::

        s_t = 1                                         for t < start
        s_t = s_0, ..., s_{k-1}                         for t = start .. start + k - 1
        s_t = 1 + (s_{k-1} - 1) * rho**(j - (k - 1))    for t >= start + k  (if decay=True)
        s_t = 1                                         for t >= start + k  (if decay=False)

    Each break scale carries a `Pareto(1, 1)` prior (`support >= 1`); when
    `decay=True`, `rho` carries the Lenza-Primiceri Beta prior (mode 0.8,
    sd 0.2). Use `VolatilityBreak.from_date` to construct directly from a
    calendar timestamp rather than computing the lag-trimmed offset by hand.

    Attributes:
        name: Discriminator key (always `"volatility_break"`).
        start: Zero-based index of the break onset in the lag-trimmed sample.
        periods: Number of free break-scale periods (`>= 1`). Default `3`.
        decay: Whether volatility decays geometrically after the break window
            (`True`, default) or returns immediately to baseline (`False`).
    """

    name: Literal["volatility_break"] = "volatility_break"
    periods: int = Field(default=3, ge=1)
    decay: bool = True

    def _scale_keys(self) -> tuple[str, ...]:
        return tuple(f"s_{i}" for i in range(self.periods))

    def _has_decay(self) -> bool:
        return self.decay

    @classmethod
    def from_date(
        cls,
        date: str | pd.Timestamp,
        data: VARData,
        lags: int,
        *,
        periods: int = 3,
        decay: bool = True,
    ) -> VolatilityBreak:
        """Construct a `VolatilityBreak` from a calendar date in `data.index`.

        Args:
            date: Timestamp (or ISO date string) of the break onset; must match
                an entry in `data.index[lags:]`.
            data: The `VARData` to be fitted.
            lags: VAR lag order `p` (determines the initial lag-trim offset).
            periods: Number of free break-scale periods (`>= 1`). Default `3`.
            decay: Whether post-break volatility decays geometrically. Default `True`.

        Returns:
            A `VolatilityBreak` anchored at the corresponding lag-trimmed index.
        """
        start = _resolve_break_start(date, data, lags)
        return cls(start=start, periods=periods, decay=decay)


class PandemicBreak(_BaseVolatilityBreak):
    """Lenza-Primiceri (2020) deterministic COVID-19 volatility break.

    Three free outbreak scales at `t*`, `t*+1`, `t*+2` (March-May 2020) inflate
    the residual covariance, after which volatility decays geometrically back
    toward its pre-pandemic level (`j = t - t*`)::

        s_t = 1                              for t < t*        (pre-pandemic)
        s_t = s_march, s_april, s_may        at t*, t*+1, t*+2 (outbreak)
        s_t = 1 + (s_may - 1) * rho**(j - 2) for t >= t*+3     (decay)

    The forecast path continues the decay: step `k` (June 2020 onward, `t*+3+k`)
    uses `1 + (s_may - 1) * rho**(k + 1)`. Each outbreak scale carries a
    Pareto(1, 1) prior (support `>= 1`); `rho` carries a Beta prior with mode 0.8
    and sd 0.2.

    Attributes:
        name: Discriminator key (always `"pandemic_break"`).
        start: Index of `t*` (March 2020) in the lag-trimmed in-sample data.
    """

    name: Literal["pandemic_break"] = "pandemic_break"

    def _scale_keys(self) -> tuple[str, ...]:
        return _SCALE_KEYS

    @classmethod
    def from_date(
        cls,
        date: str | pd.Timestamp,
        data: VARData,
        lags: int,
    ) -> PandemicBreak:
        """Construct a `PandemicBreak` from a calendar date in `data.index`."""
        return cls(start=_resolve_break_start(date, data, lags))
