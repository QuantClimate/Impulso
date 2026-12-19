# Preparing Data for VARData

`VARData` validates and freezes the inputs to Impulso models: **endogenous** series modelled
jointly by the vector autoregression (VAR) and optional **exogenous** regressors entering as
external drivers. Build it from a pandas DataFrame or NumPy arrays.

## From a pandas DataFrame

Pass a DataFrame with a `DatetimeIndex` or `PeriodIndex` (converted to period-start timestamps via `to_timestamp()`) to `VARData.from_df`:

```python
import pandas as pd
from impulso import VARData

df = pd.read_csv("macro_data.csv", index_col="date", parse_dates=True)
data = VARData.from_df(df, endog=["gdp", "inflation", "rate"])
```

## From an xarray Dataset

Climate and reanalysis series (such as ERA5 or CMIP6 outputs) often live in `xarray.Dataset` objects. Once spatial or ensemble dimensions have been aggregated or selected down to 1-D series along the time axis, pass the dataset directly to `VARData.from_xarray` (or `MixedFrequencyData.from_xarray` for mixed-frequency panels with `NaN` gaps):

```python
from impulso import VARData

# Spatially average a gridded dataset down to a 1-D time axis first
regional = ds.mean(dim=("lat", "lon"))
data = VARData.from_xarray(
    regional,
    endog=["temperature", "precipitation", "wind"],
    exog=["radiative_forcing"],
    time_dim="time",
)
```

Standard `datetime64` coordinates and Gregorian-compatible `cftime` calendars (`noleap`, `365_day`, monthly `360_day`) are coerced to a `DatetimeIndex` automatically. If a non-standard `cftime` calendar contains dates without a Gregorian equivalent (such as daily `360_day` February 30), convert it first with `ds.convert_calendar("standard", align_on="year")` or resample to monthly frequency.

## With exogenous variables

Pass exogenous column names via `exog`:

```python
data = VARData.from_df(
    df,
    endog=["gdp", "inflation", "rate"],
    exog=["oil_price"],
)
```

## From NumPy arrays

Construct `VARData` directly from NumPy arrays:

```python
import numpy as np

data = VARData(
    endog=endog_array,           # shape (T, n), n >= 2
    endog_names=["gdp", "inflation", "rate"],
    index=pd.date_range("2000-01-01", periods=T, freq="QS"),
)
```

## Validation rules

`VARData` validates inputs on construction and stores read-only copies so external edits
never mutate a fitted model's data:

- **Variable count:** `endog` must hold at least two columns.
- **Finite values:** `endog` and `exog` reject `NaN` and `Inf`.
- **Aligned shapes:** `endog_names` matches `endog.shape[1]` and `index` matches
  `endog.shape[0]`. Supply `exog` and `exog_names` together, matching `endog` rows and each
  other's columns.
- **Unique names:** names are unique within `endog_names` and `exog_names`, with no overlap.
- **Ordered dates:** `index` holds unique timestamps sorted oldest-first.
- **Varying exogenous columns:** every `exog` column must vary. A constant regressor is
  collinear with the VAR intercept and unidentified; drop it, or encode a level shift as an
  in-sample dummy.
- **Varying endogenous columns:** every `endog` column must vary. A constant series has zero
  residual variance, breaks the Minnesota prior's cross-lag scaling (ADR-0015), and carries
  no dynamics to model; drop it.
