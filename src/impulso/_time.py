"""Calendar helpers for building forecast axes and coercing time indices."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import xarray as xr


def _is_cftime_like(obj: Any) -> bool:
    """Return True for cftime datetime objects without importing `cftime`."""
    return all(hasattr(obj, attr) for attr in ("year", "month", "day", "calendar"))


def _cftime_items_to_datetime_index(items: Sequence[Any]) -> pd.DatetimeIndex:
    """Convert cftime-like objects to a Gregorian `DatetimeIndex`."""
    timestamps: list[pd.Timestamp] = []
    for item in items:
        try:
            timestamps.append(
                pd.Timestamp(
                    year=int(item.year),
                    month=int(item.month),
                    day=int(item.day),
                    hour=int(getattr(item, "hour", 0)),
                    minute=int(getattr(item, "minute", 0)),
                    second=int(getattr(item, "second", 0)),
                    microsecond=int(getattr(item, "microsecond", 0)),
                )
            )
        except ValueError as exc:
            calendar = getattr(item, "calendar", "non-standard")
            raise ValueError(
                f"Cannot convert {calendar!r} cftime date {item!r} to a Gregorian DatetimeIndex: {exc}. "
                "Convert the calendar first (for example `ds.convert_calendar('standard', align_on='year')`) "
                "or resample to monthly/annual frequency before passing the dataset to Impulso."
            ) from exc
    return pd.DatetimeIndex(timestamps)


def coerce_datetime_index(index: object) -> pd.DatetimeIndex:
    """Coerce a supported time index or coordinate into a `pd.DatetimeIndex`.

    Accepts `pd.DatetimeIndex`, `pd.PeriodIndex` (converted via
    `to_timestamp()`), `xarray.CFTimeIndex`, 1-D `datetime64` arrays, and
    1-D sequences of `cftime`-like objects.

    Args:
        index: Candidate time index or coordinate values.

    Returns:
        A `pd.DatetimeIndex`.

    Raises:
        TypeError: If `index` is not a supported datetime, period, or cftime
            index/coordinate.
        ValueError: If a non-standard `cftime` calendar contains dates with no
            Gregorian equivalent (such as February 30 in a `360_day` calendar).
    """
    if isinstance(index, pd.DatetimeIndex):
        return index
    if isinstance(index, pd.PeriodIndex):
        return index.to_timestamp()
    if hasattr(index, "to_datetimeindex") and callable(index.to_datetimeindex):
        try:
            return pd.DatetimeIndex(index.to_datetimeindex())
        except ValueError as exc:
            raise ValueError(
                f"Cannot convert cftime index to a Gregorian DatetimeIndex: {exc}. "
                "Convert the calendar first (for example `ds.convert_calendar('standard', align_on='year')`) "
                "or resample to monthly/annual frequency before passing the dataset to Impulso."
            ) from exc

    arr = np.asarray(index) if isinstance(index, (np.ndarray, pd.Index)) else None
    if arr is not None and arr.ndim == 1:
        if np.issubdtype(arr.dtype, np.datetime64):
            return pd.DatetimeIndex(arr)
        if arr.size > 0 and _is_cftime_like(arr[0]):
            return _cftime_items_to_datetime_index(arr.tolist())

    raise TypeError(f"Expected a DatetimeIndex, PeriodIndex, or datetime/cftime coordinate, got {type(index).__name__}")


def extract_xarray_columns(
    ds: "xr.Dataset",
    names: Sequence[str],
    time_dim: str = "time",
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Validate and extract 1-D time-indexed variables from an `xarray.Dataset`.

    Args:
        ds: Source `xarray.Dataset`.
        names: Ordered variable names to extract.
        time_dim: Name of the time dimension and coordinate in `ds`.

    Returns:
        Tuple of `(values, index)` where `values` has shape `(T, len(names))`
        and dtype `float64`, and `index` is a coerced `pd.DatetimeIndex`.

    Raises:
        TypeError: If `ds` is not an `xarray.Dataset` or the time coordinate
            cannot be coerced to a `DatetimeIndex`.
        ValueError: If `time_dim` or any requested variable is missing, or if
            a selected variable has extra non-time dimensions.
    """
    import xarray as xr

    if not isinstance(ds, xr.Dataset):
        raise TypeError(
            f"Expected an xarray.Dataset, got {type(ds).__name__}. "
            "If you have an xarray.DataArray, convert it with `da.to_dataset(dim=...)` first."
        )
    if time_dim not in ds.dims:
        raise ValueError(f"time_dim {time_dim!r} not found in Dataset dimensions {tuple(ds.dims)}.")
    if time_dim not in ds.coords:
        raise ValueError(
            f"time_dim {time_dim!r} has no coordinate values in Dataset; attach a datetime or cftime coordinate."
        )

    missing = [name for name in names if name not in ds.data_vars]
    if missing:
        formatted = ", ".join(repr(m) for m in missing)
        raise ValueError(f"Variables not found in Dataset: {formatted}.")

    for name in names:
        var_dims = ds[name].dims
        if var_dims != (time_dim,):
            raise ValueError(
                f"Variable {name!r} must be 1-D along ({time_dim!r},), got dimensions {var_dims}. "
                "Aggregate or select spatial/ensemble dimensions first (for example `ds.mean(dim=('lat', 'lon'))` "
                "or `ds.sel(...)`)."
            )

    raw_time = ds.indexes[time_dim] if time_dim in ds.indexes else ds.coords[time_dim].values
    index = coerce_datetime_index(raw_time)

    cols = [np.asarray(ds[name].to_numpy(), dtype=np.float64) for name in names]
    arr = np.column_stack(cols) if cols else np.empty((len(index), 0), dtype=np.float64)
    return arr, index


def infer_index_freq(index: pd.Index | None) -> pd.offsets.BaseOffset | None:
    """Detect the sampling frequency of an observed index.

    The index's own `freq` attribute wins; when it is unset, `pd.infer_freq`
    is consulted. Returns `None` for non-datetime indices, irregular dates,
    or samples too short to infer from (fewer than three observations).

    Args:
        index: Observed index, typically `VARData.index` / `SVData.index`.

    Returns:
        A pandas offset, or `None` when no frequency is detectable.
    """
    if not isinstance(index, pd.DatetimeIndex) or len(index) == 0:
        return None
    if index.freq is not None:
        return index.freq
    try:
        inferred = pd.infer_freq(index)
    except (TypeError, ValueError):
        # <3 observations, or a non-datetime-like index sneaking through.
        return None
    return pd.tseries.frequencies.to_offset(inferred) if inferred is not None else None


def forecast_index(index: pd.Index | None, steps: int) -> pd.Index:
    """Build the out-of-sample axis continuing `index` for `steps` periods.

    When a frequency is detectable on `index`, the axis is a `DatetimeIndex`
    named `time` starting one offset after the last observation. Otherwise it
    falls back to a step-numbered `RangeIndex` (`0..steps-1`, named `step`),
    which is the axis undated inputs have always produced.

    Args:
        index: Observed index, or `None` for a step-numbered axis.
        steps: Number of forecast steps.

    Returns:
        A `DatetimeIndex` continuing the calendar, or a `RangeIndex` of steps.
    """
    freq = infer_index_freq(index)
    if freq is None or index is None:
        return pd.RangeIndex(steps, name="step")
    return pd.date_range(start=index[-1] + freq, periods=steps, freq=freq, name="time")
