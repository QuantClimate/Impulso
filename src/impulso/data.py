"""VARData — validated, immutable data container for VAR models."""

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Self

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from impulso._base import ImpulsoBaseModel
from impulso._time import coerce_datetime_index, extract_xarray_columns

if TYPE_CHECKING:
    import xarray as xr


def _duplicates(names: Iterable[str]) -> list[str]:
    """Return the values appearing more than once, in first-appearance order."""
    names = list(names)
    counts = Counter(names)
    return [name for name in dict.fromkeys(names) if counts[name] > 1]


def _format_names(names: Sequence[str]) -> str:
    """Render a name list for error messages."""
    return ", ".join(repr(name) for name in names)


class VARData(ImpulsoBaseModel):
    """Immutable, validated container for VAR estimation data.

    Variable names must be unique. `endog_names` and `exog_names` are each
    checked for internal duplicates, and the two must not share any name —
    a single label cannot refer to both an endogenous and an exogenous column.

    Exogenous columns must vary within the sample. A column that is exactly
    constant is collinear with the intercept every VAR carries, so it is not
    identified; it is rejected rather than silently soaking up an arbitrary
    share of the intercept.

    Endogenous columns must vary within the sample too. A
    constant series has no residual variance for any VAR estimator to fit,
    and once a Minnesota-style prior scales its cross-lag terms by each
    column's AR(1) residual scale (`sigma_i / sigma_j`, docs/adr/0015), a
    zero `sigma` collapses that variable's own row of the prior toward zero
    and sends every other row's coefficient on its lag toward infinity or
    `nan`. A column that merely varies little is not affected — only an
    exactly-constant one is rejected.

    Every value must be finite. NaN or Inf in either block is rejected at
    construction, not left to surface later as a failed fit or an all-NaN
    posterior.

    Immutability extends to the arrays themselves: `endog` and `exog` are
    copied and marked read-only once validation passes, so a fitted model can
    never be re-pointed at data that was mutated underneath it.

    Attributes:
        endog: Endogenous variable array of shape (T, n) where T >= 1 and n >= 2.
            Every column must vary within the sample.
        endog_names: Names for each endogenous variable. Must be unique.
        exog: Optional exogenous variable array of shape (T, k). Every column
            must take at least two distinct values. Endogenous variables are
            modelled jointly and each carries a structural shock; exogenous
            regressors enter contemporaneously, are never explained by the
            system, and carry no shock of their own. Which columns belong on
            which side is a modelling assumption the data cannot check.
        exog_names: Names for each exogenous variable. Required if exog is provided.
            Must be unique and disjoint from `endog_names`.
        index: DatetimeIndex of length T.
    """

    endog: np.ndarray = Field(repr=False)
    endog_names: list[str]
    exog: np.ndarray | None = Field(default=None, repr=False)
    exog_names: list[str] | None = None
    index: pd.DatetimeIndex = Field(repr=False)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        t, n = self.endog.shape
        self._validate_shapes(t, n)
        self._validate_endog_varies(self.endog, self.endog_names)
        self._validate_exog(t)
        self._validate_unique_names()
        self._validate_finite()
        self._make_readonly()
        return self

    def _validate_shapes(self, t: int, n: int) -> None:
        if n < 2:
            raise ValueError(f"Minimum 2 endogenous variables required, got {n}")
        if len(self.endog_names) != n:
            raise ValueError(f"endog_names length {len(self.endog_names)} != endog columns {n}")
        if len(self.index) != t:
            raise ValueError(f"index length {len(self.index)} != endog rows {t}")
        if not self.index.is_unique:
            raise ValueError("index has duplicate dates; each row must be a distinct period")
        if not self.index.is_monotonic_increasing:
            raise ValueError("index must be sorted oldest-first; call df.sort_index() before building the data")

    @staticmethod
    def _validate_endog_varies(endog: np.ndarray, endog_names: Sequence[str]) -> None:
        """Reject endogenous columns that are exactly constant.

        A constant series has zero residual variance, so no VAR estimator —
        conjugate or PyMC — has a coherent shock to fit for it: the
        covariance matrix is singular in that row/column. Keying the
        Minnesota cross-lag prior off each column's AR(1) residual scale
        (`sigma_i / sigma_j`, docs/adr/0015) makes the failure sharper still:
        a zero `sigma` collapses that column's own row of the prior toward
        zero, sends every other row's coefficient on its lag toward
        infinity, and turns the own-lag entry into `0.0 / 0.0 = nan`.
        Mirrors `_validate_exog_varies` below.
        """
        # NaN/Inf columns give a NaN range, which is not == 0; they fall through to
        # the finiteness check instead, whose message names the real problem.
        constant = [name for name, col in zip(endog_names, endog.T, strict=True) if np.ptp(col).item() == 0.0]
        if constant:
            raise ValueError(
                f"endog columns must vary within the sample, got constant columns: {_format_names(constant)}. "
                "A constant endogenous series has no residual variance for any VAR estimator to fit, and "
                "collapses the Minnesota cross-lag prior's sigma_i/sigma_j scaling (docs/adr/0015) toward "
                "zero in its own equation while sending every other equation's coefficient on its lag "
                "toward infinity or nan. Drop the column — a variable that never moves carries no dynamics "
                "to model jointly with the others."
            )

    def _validate_exog(self, t: int) -> None:
        if self.exog is not None:
            if self.exog.shape[0] != t:
                raise ValueError(f"exog rows {self.exog.shape[0]} != endog rows {t}")
            if self.exog_names is None:
                raise ValueError("exog_names required when exog is provided")
            if len(self.exog_names) != self.exog.shape[1]:
                raise ValueError(f"exog_names length {len(self.exog_names)} != exog columns {self.exog.shape[1]}")
            self._validate_exog_varies(self.exog, self.exog_names)
        elif self.exog_names is not None:
            raise ValueError("exog_names provided without exog")

    @staticmethod
    def _validate_exog_varies(exog: np.ndarray, exog_names: Sequence[str]) -> None:
        """Reject exogenous columns that are exactly constant.

        Every VAR carries an intercept, so a constant regressor is perfectly
        collinear with it: the likelihood cannot separate the two, and the pair
        is only pinned down by their priors. A constant column also has zero
        sample spread, so no scale-adaptive prior can be formed for it (ADR-0012).
        """
        # NaN/Inf columns give a NaN range, which is not == 0; they fall through to
        # the finiteness check instead, whose message names the real problem.
        constant = [name for name, col in zip(exog_names, exog.T, strict=True) if np.ptp(col).item() == 0.0]
        if constant:
            raise ValueError(
                f"exog columns must vary within the sample, got constant columns: {_format_names(constant)}. "
                "A constant regressor is collinear with the intercept every VAR already includes, so its "
                "coefficient is not identified. Drop the column, or — if you meant a level shift — encode it "
                "as a dummy that changes value within the sample."
            )

    def _validate_unique_names(self) -> None:
        endog_dupes = _duplicates(self.endog_names)
        if endog_dupes:
            raise ValueError(
                f"endog_names must be unique, got duplicates: {_format_names(endog_dupes)}. "
                "Rename the repeated columns (or drop the repeats) before constructing VARData — "
                "duplicate names make variable selection, plotting, and result labelling ambiguous."
            )
        if self.exog_names is None:
            return
        exog_dupes = _duplicates(self.exog_names)
        if exog_dupes:
            raise ValueError(
                f"exog_names must be unique, got duplicates: {_format_names(exog_dupes)}. "
                "Rename the repeated columns (or drop the repeats) before constructing VARData."
            )
        endog_set = set(self.endog_names)
        overlap = [name for name in self.exog_names if name in endog_set]
        if overlap:
            raise ValueError(
                f"endog_names and exog_names must not overlap, got shared names: {_format_names(overlap)}. "
                "A variable cannot be both endogenous and exogenous; rename one of the columns."
            )

    def _validate_finite(self) -> None:
        """Reject NaN or Inf anywhere in the endogenous or exogenous block.

        Non-finite values propagate silently through the likelihood, so they are
        caught at construction rather than emerging as a stalled sampler or an
        all-NaN posterior.
        """
        if not np.isfinite(self.endog).all():
            raise ValueError("endog contains NaN or Inf values")
        if self.exog is not None and not np.isfinite(self.exog).all():
            raise ValueError("exog contains NaN or Inf values")

    def _make_readonly(self) -> None:
        """Copy `endog` and `exog` and mark the copies read-only.

        Runs last, once validation has passed. The copy severs the arrays from
        whatever the caller still holds and the write flag keeps them severed:
        a fitted model keeps a reference to its `VARData`, so without this it
        could be re-pointed at data it was never estimated on.
        """
        endog_copy = self.endog.copy()
        endog_copy.flags.writeable = False
        object.__setattr__(self, "endog", endog_copy)
        if self.exog is not None:
            exog_copy = self.exog.copy()
            exog_copy.flags.writeable = False
            object.__setattr__(self, "exog", exog_copy)

    @classmethod
    def from_df(
        cls,
        df: pd.DataFrame,
        endog: list[str],
        exog: list[str] | None = None,
    ) -> Self:
        """Construct VARData from a pandas DataFrame.

        Column names must be unique within `endog`, within `exog`, and across
        the two — pandas silently widens the selection when a label is repeated
        or when `df` itself carries duplicate column labels, which would produce
        arrays that no longer match their names.

        Args:
            df: DataFrame with a `DatetimeIndex` or `PeriodIndex` (converted
                to period-start timestamps via `to_timestamp()`).
            endog: Column names for endogenous variables.
            exog: Column names for exogenous variables (optional).

        Returns:
            Validated VARData instance.
        """
        index = coerce_datetime_index(df.index)

        cls._validate_df_columns(df, endog, exog)

        endog_arr = df[endog].to_numpy(dtype=np.float64)
        exog_arr = df[exog].to_numpy(dtype=np.float64) if exog is not None else None

        return cls(
            endog=endog_arr,
            endog_names=list(endog),
            exog=exog_arr,
            exog_names=list(exog) if exog is not None else None,
            index=index,
        )

    @classmethod
    def from_xarray(
        cls,
        ds: "xr.Dataset",
        endog: list[str],
        exog: list[str] | None = None,
        *,
        time_dim: str = "time",
    ) -> Self:
        """Construct `VARData` from an `xarray.Dataset`.

        Each selected variable must be 1-D along `time_dim`; spatially gridded
        or ensemble datasets (such as ERA5 or CMIP6 outputs) should be
        aggregated or sliced to a single time series first. Standard
        `datetime64` coordinates and `cftime` calendars whose dates exist in
        the Gregorian calendar are coerced to a `pd.DatetimeIndex`.

        Args:
            ds: Source `xarray.Dataset` containing 1-D time series variables.
            endog: Data-variable names for endogenous variables.
            exog: Optional data-variable names for exogenous variables.
            time_dim: Name of the time dimension and coordinate. Defaults to
                `"time"`.

        Returns:
            Validated, read-only `VARData` instance.
        """
        endog_arr, index = extract_xarray_columns(ds, endog, time_dim=time_dim)
        exog_arr = None
        if exog is not None:
            exog_arr, _ = extract_xarray_columns(ds, exog, time_dim=time_dim)

        return cls(
            endog=endog_arr,
            endog_names=list(endog),
            exog=exog_arr,
            exog_names=list(exog) if exog is not None else None,
            index=index,
        )

    @staticmethod
    def _validate_df_columns(df: pd.DataFrame, endog: list[str], exog: list[str] | None) -> None:
        """Reject selections that pandas would silently widen into misaligned arrays."""
        requested = [*endog, *(exog or [])]
        df_dupes = _duplicates(name for name in df.columns if name in set(requested))
        if df_dupes:
            raise ValueError(
                f"DataFrame has duplicate column labels for selected variables: {_format_names(df_dupes)}. "
                "pandas returns every matching column, so the extracted array would not line up with its "
                "names. De-duplicate the DataFrame columns before calling from_df."
            )
