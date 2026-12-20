"""Tests for VARData."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from impulso.data import VARData


class TestVARDataConstruction:
    def test_basic_construction(self, sample_endog, sample_index, endog_names):
        data = VARData(
            endog=sample_endog,
            endog_names=endog_names,
            index=sample_index,
        )
        assert data.endog.shape == (100, 3)
        assert data.exog is None
        assert data.exog_names is None
        assert len(data.endog_names) == 3

    def test_with_exog(self, sample_endog, sample_index, endog_names):
        rng = np.random.default_rng(42)
        exog = rng.standard_normal((100, 1))
        data = VARData(
            endog=sample_endog,
            endog_names=endog_names,
            exog=exog,
            exog_names=["oil_price"],
            index=sample_index,
        )
        assert data.exog is not None
        assert data.exog.shape == (100, 1)

    def test_frozen(self, sample_endog, sample_index, endog_names):
        data = VARData(
            endog=sample_endog,
            endog_names=endog_names,
            index=sample_index,
        )
        with pytest.raises(ValidationError):
            data.endog = np.zeros((100, 3))

    def test_arrays_not_writeable(self, sample_endog, sample_index, endog_names):
        data = VARData(
            endog=sample_endog,
            endog_names=endog_names,
            index=sample_index,
        )
        with pytest.raises(ValueError):
            data.endog[0, 0] = 999.0


class TestVARDataValidation:
    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_rejects_nonfinite(self, sample_index, endog_names, bad_val, rng):
        # Varying, not `np.full`: a constant column would now be caught by the
        # endog-variation check before this test's NaN/Inf column
        # ever gets a chance to fire the message under test.
        bad = rng.standard_normal((100, 3))
        bad[0, 2] = bad_val
        with pytest.raises(ValueError, match="NaN or Inf"):
            VARData(endog=bad, endog_names=endog_names, index=sample_index)

    def test_rejects_single_variable(self, sample_index):
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError, match="Minimum 2"):
            VARData(
                endog=rng.standard_normal((100, 1)),
                endog_names=["gdp"],
                index=sample_index,
            )

    def test_rejects_mismatched_names(self, sample_endog, sample_index):
        with pytest.raises(ValueError, match="endog_names length"):
            VARData(endog=sample_endog, endog_names=["a", "b"], index=sample_index)

    def test_rejects_mismatched_index(self, sample_endog, endog_names):
        short_index = pd.date_range("2000-01-01", periods=50, freq="QS")
        with pytest.raises(ValueError, match="index length"):
            VARData(endog=sample_endog, endog_names=endog_names, index=short_index)

    def test_rejects_descending_index(self, sample_endog, sample_index, endog_names):
        with pytest.raises(ValueError, match="sort_index"):
            VARData(endog=sample_endog, endog_names=endog_names, index=sample_index[::-1])

    def test_rejects_duplicate_dates(self, sample_endog, endog_names):
        dup = pd.DatetimeIndex(list(pd.date_range("2000-01-01", periods=50, freq="QS")) * 2).sort_values()
        with pytest.raises(ValueError, match="duplicate"):
            VARData(endog=sample_endog, endog_names=endog_names, index=dup)

    def test_rejects_exog_names_without_exog(self, sample_endog, sample_index, endog_names):
        with pytest.raises(ValueError, match="exog_names provided without exog"):
            VARData(
                endog=sample_endog,
                endog_names=endog_names,
                exog_names=["oil"],
                index=sample_index,
            )

    def test_rejects_exog_without_names(self, sample_endog, sample_index, endog_names):
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError, match="exog_names required"):
            VARData(
                endog=sample_endog,
                endog_names=endog_names,
                exog=rng.standard_normal((100, 1)),
                index=sample_index,
            )


class TestVARDataExogVariation:
    """Exactly-constant exog columns are collinear with the intercept."""

    @pytest.mark.parametrize("fill", [1.0, 0.0, -3.5])
    def test_rejects_constant_exog_column(self, sample_endog, sample_index, endog_names, fill):
        with pytest.raises(ValueError, match=r"constant columns: 'level'"):
            VARData(
                endog=sample_endog,
                endog_names=endog_names,
                exog=np.full((100, 1), fill),
                exog_names=["level"],
                index=sample_index,
            )

    def test_error_names_every_constant_column_and_points_at_the_fix(
        self, sample_endog, sample_index, endog_names, rng
    ):
        exog = np.column_stack([np.ones(100), rng.standard_normal(100), np.zeros(100)])
        with pytest.raises(ValueError, match=r"constant columns: 'ones', 'zeros'") as exc:
            VARData(
                endog=sample_endog,
                endog_names=endog_names,
                exog=exog,
                exog_names=["ones", "oil", "zeros"],
                index=sample_index,
            )
        assert "collinear with the intercept" in str(exc.value)

    def test_accepts_column_that_varies_only_once(self, sample_endog, sample_index, endog_names):
        """A step dummy varies within the sample, so it is identified."""
        dummy = np.zeros(100)
        dummy[75:] = 1.0
        data = VARData(
            endog=sample_endog,
            endog_names=endog_names,
            exog=dummy[:, None],
            exog_names=["break"],
            index=sample_index,
        )
        assert data.exog is not None
        assert data.exog.shape == (100, 1)

    def test_accepts_near_constant_column(self, sample_endog, sample_index, endog_names, rng):
        """Only exactly-constant columns are rejected; tiny variation is legal."""
        col = 1.0 + 1e-13 * rng.standard_normal(100)
        data = VARData(
            endog=sample_endog,
            endog_names=endog_names,
            exog=col[:, None],
            exog_names=["almost_flat"],
            index=sample_index,
        )
        assert data.exog is not None

    def test_nonfinite_exog_still_reports_nan_not_constant(self, sample_endog, sample_index, endog_names):
        bad = np.full((100, 1), np.nan)
        with pytest.raises(ValueError, match="NaN or Inf"):
            VARData(
                endog=sample_endog,
                endog_names=endog_names,
                exog=bad,
                exog_names=["broken"],
                index=sample_index,
            )

    def test_from_df_rejects_constant_exog_column(self, rng):
        index = pd.date_range("2000-01-01", periods=100, freq="QS")
        df = pd.DataFrame(rng.standard_normal((100, 3)), columns=["gdp", "inflation", "rate"], index=index)
        df["const"] = 1.0
        with pytest.raises(ValueError, match=r"constant columns: 'const'"):
            VARData.from_df(df, endog=["gdp", "inflation", "rate"], exog=["const"])


class TestVARDataEndogVariation:
    """Exactly-constant endog columns are structurally degenerate for any VAR
    estimator, and collapse `MinnesotaPrior`'s cross-lag scaling once it keys off
    each column's AR(1) residual sd, sigma_i/sigma_j (docs/adr/0015).
    """

    @pytest.mark.parametrize("fill", [1.0, 0.0, -3.5])
    def test_rejects_constant_endog_column(self, sample_index, fill):
        endog = np.column_stack([np.full(100, fill), np.arange(100, dtype=float)])
        with pytest.raises(ValueError, match=r"constant columns: 'level'"):
            VARData(endog=endog, endog_names=["level", "trend"], index=sample_index)

    def test_error_names_every_constant_column_and_points_at_the_fix(self, sample_index, rng):
        endog = np.column_stack([np.ones(100), rng.standard_normal(100), np.zeros(100)])
        with pytest.raises(ValueError, match=r"constant columns: 'ones', 'zeros'") as exc:
            VARData(endog=endog, endog_names=["ones", "varying", "zeros"], index=sample_index)
        assert "no residual variance" in str(exc.value)

    def test_accepts_column_that_varies_only_once(self, sample_index, rng):
        """A step shift varies within the sample, so it is identified."""
        step = np.zeros(100)
        step[75:] = 1.0
        endog = np.column_stack([step, rng.standard_normal(100)])
        data = VARData(endog=endog, endog_names=["step", "y"], index=sample_index)
        assert data.endog.shape == (100, 2)

    def test_accepts_near_constant_column(self, sample_index, rng):
        """Only exactly-constant columns are rejected; tiny variation is legal."""
        col = 1.0 + 1e-13 * rng.standard_normal(100)
        endog = np.column_stack([col, rng.standard_normal(100)])
        data = VARData(endog=endog, endog_names=["almost_flat", "y"], index=sample_index)
        assert data.endog.shape == (100, 2)

    def test_nonfinite_endog_still_reports_nan_not_constant(self, sample_index, rng):
        bad = np.column_stack([np.full(100, np.nan), rng.standard_normal(100)])
        with pytest.raises(ValueError, match="NaN or Inf"):
            VARData(endog=bad, endog_names=["broken", "y"], index=sample_index)

    def test_from_df_rejects_constant_endog_column(self, rng):
        index = pd.date_range("2000-01-01", periods=100, freq="QS")
        df = pd.DataFrame(rng.standard_normal((100, 3)), columns=["gdp", "inflation", "rate"], index=index)
        df["gdp"] = 5.0
        with pytest.raises(ValueError, match=r"constant columns: 'gdp'"):
            VARData.from_df(df, endog=["gdp", "inflation", "rate"])


class TestVARDataNameUniqueness:
    def test_rejects_duplicate_endog_names(self, sample_endog, sample_index):
        with pytest.raises(ValueError, match=r"endog_names must be unique, got duplicates: 'gdp'"):
            VARData(
                endog=sample_endog,
                endog_names=["gdp", "gdp", "rate"],
                index=sample_index,
            )

    def test_duplicate_endog_message_lists_every_duplicate(self, sample_index, rng):
        endog = rng.standard_normal((100, 4))
        with pytest.raises(ValueError, match=r"duplicates: 'gdp', 'rate'"):
            VARData(
                endog=endog,
                endog_names=["gdp", "rate", "gdp", "rate"],
                index=sample_index,
            )

    def test_rejects_duplicate_exog_names(self, sample_endog, sample_index, endog_names, rng):
        with pytest.raises(ValueError, match=r"exog_names must be unique, got duplicates: 'oil'"):
            VARData(
                endog=sample_endog,
                endog_names=endog_names,
                exog=rng.standard_normal((100, 2)),
                exog_names=["oil", "oil"],
                index=sample_index,
            )

    def test_rejects_endog_exog_overlap(self, sample_endog, sample_index, endog_names, rng):
        with pytest.raises(ValueError, match=r"endog_names and exog_names must not overlap, got shared names: 'gdp'"):
            VARData(
                endog=sample_endog,
                endog_names=endog_names,
                exog=rng.standard_normal((100, 1)),
                exog_names=[endog_names[0]],
                index=sample_index,
            )

    def test_accepts_unique_names(self, sample_endog, sample_index, endog_names, rng):
        data = VARData(
            endog=sample_endog,
            endog_names=endog_names,
            exog=rng.standard_normal((100, 2)),
            exog_names=["oil", "fx"],
            index=sample_index,
        )
        assert data.endog_names == endog_names
        assert data.exog_names == ["oil", "fx"]


class TestVARDataFromDFNameUniqueness:
    @staticmethod
    def _frame(columns: list[str], rng) -> pd.DataFrame:
        index = pd.date_range("2000-01-01", periods=100, freq="QS")
        return pd.DataFrame(
            rng.standard_normal((100, len(columns))),
            columns=columns,
            index=index,
        )

    def test_from_df_rejects_duplicated_endog_selection(self, rng):
        df = self._frame(["gdp", "inflation", "rate"], rng)
        with pytest.raises(ValueError, match=r"endog_names must be unique, got duplicates: 'gdp'"):
            VARData.from_df(df, endog=["gdp", "gdp", "rate"])

    def test_from_df_rejects_endog_exog_overlap(self, rng):
        df = self._frame(["gdp", "inflation", "rate"], rng)
        with pytest.raises(ValueError, match=r"must not overlap, got shared names: 'rate'"):
            VARData.from_df(df, endog=["gdp", "inflation", "rate"], exog=["rate"])

    def test_from_df_rejects_duplicate_dataframe_labels(self, rng):
        df = self._frame(["gdp", "gdp", "rate"], rng)
        with pytest.raises(ValueError, match=r"duplicate column labels for selected variables: 'gdp'"):
            VARData.from_df(df, endog=["gdp", "rate"])

    def test_from_df_ignores_duplicate_labels_outside_selection(self, rng):
        df = self._frame(["gdp", "inflation", "rate", "rate"], rng)
        data = VARData.from_df(df, endog=["gdp", "inflation"])
        assert data.endog.shape == (100, 2)


class TestVARDataFromDF:
    def test_from_df_endog_only(self):
        rng = np.random.default_rng(42)
        index = pd.date_range("2000-01-01", periods=100, freq="QS")
        df = pd.DataFrame(
            rng.standard_normal((100, 3)),
            columns=["gdp", "inflation", "rate"],
            index=index,
        )
        data = VARData.from_df(df, endog=["gdp", "inflation", "rate"])
        assert data.endog.shape == (100, 3)
        assert data.endog_names == ["gdp", "inflation", "rate"]
        assert data.exog is None

    def test_from_df_with_exog(self):
        rng = np.random.default_rng(42)
        index = pd.date_range("2000-01-01", periods=100, freq="QS")
        df = pd.DataFrame(
            rng.standard_normal((100, 4)),
            columns=["gdp", "inflation", "rate", "oil"],
            index=index,
        )
        data = VARData.from_df(df, endog=["gdp", "inflation", "rate"], exog=["oil"])
        assert data.exog is not None
        assert data.exog.shape == (100, 1)
        assert data.exog_names == ["oil"]

    def test_from_df_requires_datetime_index(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        with pytest.raises(TypeError, match="DatetimeIndex"):
            VARData.from_df(df, endog=["a", "b"])

    def test_from_df_accepts_period_index(self):
        rng = np.random.default_rng(7)
        periods = pd.period_range("2000Q1", periods=24, freq="Q")
        df = pd.DataFrame(rng.standard_normal((24, 2)), columns=["gdp", "cpi"], index=periods)
        data = VARData.from_df(df, endog=["gdp", "cpi"])
        assert isinstance(data.index, pd.DatetimeIndex)
        assert data.index[0] == pd.Timestamp("2000-01-01")
        assert len(data.index) == 24


class _FakeCFTime:
    """Lightweight duck-typed stand-in for cftime datetime objects."""

    def __init__(self, year: int, month: int, day: int, calendar: str = "noleap") -> None:
        self.year = year
        self.month = month
        self.day = day
        self.hour = 0
        self.minute = 0
        self.second = 0
        self.microsecond = 0
        self.calendar = calendar

    def __repr__(self) -> str:
        return f"_FakeCFTime({self.year:04d}-{self.month:02d}-{self.day:02d}, {self.calendar!r})"


class _FakeCFTimeIndex:
    """Lightweight duck-typed stand-in for xarray.CFTimeIndex."""

    def __init__(self, dates: list[str] | None = None, *, fail: bool = False) -> None:
        self._dates = dates or []
        self._fail = fail

    def to_datetimeindex(self) -> pd.DatetimeIndex:
        if self._fail:
            raise ValueError("day is out of range for month (Feb 30)")
        return pd.DatetimeIndex(self._dates)


class TestVARDataFromXarray:
    def test_from_xarray_endog_only(self):
        import xarray as xr

        rng = np.random.default_rng(1)
        time = pd.date_range("2000-01-01", periods=36, freq="MS")
        ds = xr.Dataset(
            {
                "temperature": ("time", rng.standard_normal(36)),
                "precipitation": ("time", rng.standard_normal(36)),
                "unused": ("time", rng.standard_normal(36)),
            },
            coords={"time": time},
        )
        data = VARData.from_xarray(ds, endog=["temperature", "precipitation"])
        assert data.endog.shape == (36, 2)
        assert data.endog_names == ["temperature", "precipitation"]
        assert data.exog is None
        assert data.index.equals(time)

    def test_from_xarray_with_exog_and_custom_time_dim(self):
        import xarray as xr

        rng = np.random.default_rng(2)
        dates = pd.date_range("1990-01-01", periods=24, freq="QS")
        ds = xr.Dataset(
            {
                "temp": ("date", rng.standard_normal(24)),
                "precip": ("date", rng.standard_normal(24)),
                "forcing": ("date", np.linspace(0.0, 2.0, 24)),
            },
            coords={"date": dates},
        )
        data = VARData.from_xarray(ds, endog=["temp", "precip"], exog=["forcing"], time_dim="date")
        assert data.endog.shape == (24, 2)
        assert data.exog is not None
        assert data.exog.shape == (24, 1)
        assert data.exog_names == ["forcing"]

    def test_from_xarray_accepts_cftime_like_coords(self):
        import xarray as xr

        rng = np.random.default_rng(3)
        cftimes = np.array([_FakeCFTime(2000 + m // 12, (m % 12) + 1, 15, calendar="noleap") for m in range(18)])
        ds = xr.Dataset(
            {
                "t2m": ("time", rng.standard_normal(18)),
                "wind": ("time", rng.standard_normal(18)),
            },
            coords={"time": cftimes},
        )
        data = VARData.from_xarray(ds, endog=["t2m", "wind"])
        assert isinstance(data.index, pd.DatetimeIndex)
        assert data.index[0] == pd.Timestamp("2000-01-15")
        assert data.index[-1] == pd.Timestamp("2001-06-15")

    def test_from_xarray_rejects_non_gregorian_cftime_date(self):
        import xarray as xr

        rng = np.random.default_rng(4)
        cftimes = np.array([
            _FakeCFTime(2000, 2, 28, calendar="360_day"),
            _FakeCFTime(2000, 2, 30, calendar="360_day"),
            _FakeCFTime(2000, 3, 1, calendar="360_day"),
        ])
        ds = xr.Dataset(
            {"a": ("time", rng.standard_normal(3)), "b": ("time", rng.standard_normal(3))},
            coords={"time": cftimes},
        )
        with pytest.raises(ValueError, match="convert_calendar"):
            VARData.from_xarray(ds, endog=["a", "b"])

    def test_coerce_datetime_index_cftime_index_interface(self):
        from impulso._time import coerce_datetime_index

        ok = _FakeCFTimeIndex(["2000-01-01", "2000-02-01"])
        idx = coerce_datetime_index(ok)
        assert isinstance(idx, pd.DatetimeIndex)
        assert len(idx) == 2

        bad = _FakeCFTimeIndex(fail=True)
        with pytest.raises(ValueError, match="convert_calendar"):
            coerce_datetime_index(bad)

    def test_coerce_datetime_index_datetime64_array_and_invalid_inputs(self):
        from impulso._time import coerce_datetime_index

        dt64 = np.array(["2000-01-01", "2000-02-01", "2000-03-01"], dtype="datetime64[ns]")
        idx = coerce_datetime_index(dt64)
        assert isinstance(idx, pd.DatetimeIndex)
        assert list(idx) == list(pd.date_range("2000-01-01", periods=3, freq="MS"))

        with pytest.raises(TypeError, match="DatetimeIndex"):
            coerce_datetime_index(["2000-01-01", "2000-02-01"])
        with pytest.raises(TypeError, match="DatetimeIndex"):
            coerce_datetime_index(dt64.reshape(1, 3))
        with pytest.raises(TypeError, match="DatetimeIndex"):
            coerce_datetime_index(np.array([], dtype=object))

    def test_from_xarray_rejects_non_dataset(self):
        import xarray as xr

        da = xr.DataArray(np.arange(10.0), dims=("time",), coords={"time": pd.date_range("2000-01-01", periods=10)})
        with pytest.raises(TypeError, match=r"xarray\.Dataset"):
            VARData.from_xarray(da, endog=["a", "b"])  # type: ignore[arg-type]

    def test_from_xarray_rejects_missing_time_dim_or_coord(self):
        import xarray as xr

        rng = np.random.default_rng(5)
        ds_no_dim = xr.Dataset({"a": ("t", rng.standard_normal(10)), "b": ("t", rng.standard_normal(10))})
        with pytest.raises(ValueError, match="time_dim 'time' not found"):
            VARData.from_xarray(ds_no_dim, endog=["a", "b"])

        ds_no_coord = xr.Dataset({"a": ("time", rng.standard_normal(10)), "b": ("time", rng.standard_normal(10))})
        with pytest.raises(ValueError, match="no coordinate values"):
            VARData.from_xarray(ds_no_coord, endog=["a", "b"])

    def test_from_xarray_rejects_missing_variable(self):
        import xarray as xr

        rng = np.random.default_rng(6)
        time = pd.date_range("2000-01-01", periods=10, freq="MS")
        ds = xr.Dataset({"a": ("time", rng.standard_normal(10))}, coords={"time": time})
        with pytest.raises(ValueError, match="Variables not found in Dataset: 'b'"):
            VARData.from_xarray(ds, endog=["a", "b"])

    def test_from_xarray_rejects_multidimensional_spatial_variable(self):
        import xarray as xr

        rng = np.random.default_rng(7)
        time = pd.date_range("2000-01-01", periods=10, freq="MS")
        ds = xr.Dataset(
            {
                "temp": (("time", "lat"), rng.standard_normal((10, 3))),
                "precip": ("time", rng.standard_normal(10)),
            },
            coords={"time": time, "lat": [50.0, 51.0, 52.0]},
        )
        with pytest.raises(ValueError, match="must be 1-D"):
            VARData.from_xarray(ds, endog=["temp", "precip"])

    def test_from_xarray_rejects_non_datetime_coord(self):
        import xarray as xr

        rng = np.random.default_rng(8)
        ds = xr.Dataset(
            {"a": ("time", rng.standard_normal(10)), "b": ("time", rng.standard_normal(10))},
            coords={"time": np.arange(10)},
        )
        with pytest.raises(TypeError, match="DatetimeIndex"):
            VARData.from_xarray(ds, endog=["a", "b"])
