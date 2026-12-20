"""Tests for result objects."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError

from impulso._arviz_compat import make_idata
from impulso.results import (
    ConditionalForecastResult,
    CounterfactualResult,
    DynamicMultiplierResult,
    FEVDResult,
    ForecastResult,
    HDIResult,
    HistoricalDecompositionResult,
    IRFResult,
    LagOrderResult,
    SVForecastResult,
    VARResultBase,
    VolatilityResult,
)
from impulso.scenario import VariablePath


class TestHDIResult:
    def test_construction(self):
        lower = pd.DataFrame({"a": [1.0], "b": [2.0]})
        upper = pd.DataFrame({"a": [3.0], "b": [4.0]})
        hdi = HDIResult(lower=lower, upper=upper, prob=0.89)
        assert hdi.prob == 0.89

    def test_frozen(self):
        lower = pd.DataFrame({"a": [1.0]})
        upper = pd.DataFrame({"a": [2.0]})
        hdi = HDIResult(lower=lower, upper=upper, prob=0.89)
        with pytest.raises(ValidationError):
            hdi.prob = 0.95


class TestLagOrderResult:
    def test_construction(self):
        table = pd.DataFrame({"aic": [100, 95], "bic": [110, 105], "hq": [105, 100]}, index=[1, 2])
        result = LagOrderResult(aic=2, bic=2, hq=2, criteria_table=table)
        assert result.aic == 2
        assert result.bic == 2

    def test_summary_returns_table(self):
        table = pd.DataFrame({"aic": [100, 95], "bic": [110, 105], "hq": [105, 100]}, index=[1, 2])
        result = LagOrderResult(aic=2, bic=2, hq=2, criteria_table=table)
        summary = result.summary()
        assert isinstance(summary, pd.DataFrame)

    def test_criteria_table_excluded_from_repr(self):
        table = pd.DataFrame({"aic": [100]}, index=[1])
        result = LagOrderResult(aic=1, bic=1, hq=1, criteria_table=table)
        assert "criteria_table" not in repr(result)


class TestForecastResult:
    def test_is_subclass_of_base(self):
        assert issubclass(ForecastResult, VARResultBase)


class TestStructuralResults:
    def test_irf_result_is_subclass(self):
        assert issubclass(IRFResult, VARResultBase)

    def test_fevd_result_is_subclass(self):
        assert issubclass(FEVDResult, VARResultBase)

    def test_hd_result_is_subclass(self):
        assert issubclass(HistoricalDecompositionResult, VARResultBase)


class TestForecastResultMethods:
    def _make_result(self):
        rng = np.random.default_rng(42)
        data = rng.standard_normal((2, 50, 4, 2))
        da = xr.DataArray(
            data,
            dims=["chain", "draw", "step", "variable"],
            coords={"variable": ["y1", "y2"]},
            name="forecast",
        )
        idata = make_idata(posterior_predictive=xr.Dataset({"forecast": da}))
        return ForecastResult.model_construct(idata=idata, steps=4, var_names=["y1", "y2"])

    def test_median_shape(self):
        result = self._make_result()
        med = result.median()
        assert med.shape == (4, 2)
        assert list(med.columns) == ["y1", "y2"]

    def test_hdi_bounds_ordered(self):
        result = self._make_result()
        hdi = result.hdi(prob=0.89)
        assert (hdi.upper.values >= hdi.lower.values).all()

    def test_to_dataframe_shape(self):
        result = self._make_result()
        df = result.to_dataframe()
        assert df.shape == (4, 2)


def _make_irf_result(responses=("gdp", "inf"), shocks=("e_gdp", "e_inf"), horizon=10):
    rng = np.random.default_rng(42)
    n_resp = len(responses)
    n_shock = len(shocks)
    data = rng.standard_normal((2, 50, horizon + 1, n_resp, n_shock))
    da = xr.DataArray(
        data,
        dims=["chain", "draw", "horizon", "response", "shock"],
        coords={
            "response": list(responses),
            "shock": list(shocks),
            "horizon": np.arange(horizon + 1),
        },
        name="irf",
    )
    idata = make_idata(posterior_predictive=xr.Dataset({"irf": da}))
    return IRFResult.model_construct(idata=idata, horizon=horizon, var_names=list(responses))


def _make_fevd_result(responses=("gdp", "inf"), shocks=("e_gdp", "e_inf"), horizon=10):
    rng = np.random.default_rng(43)
    n_resp = len(responses)
    n_shock = len(shocks)
    data = rng.uniform(size=(2, 50, horizon + 1, n_resp, n_shock))
    data = data / data.sum(axis=-1, keepdims=True)  # rows sum to 1, like an FEVD
    da = xr.DataArray(
        data,
        dims=["chain", "draw", "horizon", "response", "shock"],
        coords={
            "response": list(responses),
            "shock": list(shocks),
            "horizon": np.arange(horizon + 1),
        },
        name="fevd",
    )
    idata = make_idata(posterior_predictive=xr.Dataset({"fevd": da}))
    return FEVDResult.model_construct(idata=idata, horizon=horizon, var_names=list(responses))


def _make_hd_result(responses=("gdp", "inf"), shocks=("e_gdp", "e_inf"), n_periods=24):
    rng = np.random.default_rng(44)
    n_resp = len(responses)
    n_shock = len(shocks)
    data = rng.standard_normal((2, 50, n_periods, n_resp, n_shock))
    time_index = pd.date_range("2000-01-01", periods=n_periods, freq="QS")
    da = xr.DataArray(
        data,
        dims=["chain", "draw", "time", "response", "shock"],
        coords={
            "response": list(responses),
            "shock": list(shocks),
            "time": ("time", time_index),
        },
        name="hd",
    )
    idata = make_idata(posterior_predictive=xr.Dataset({"hd": da}))
    return HistoricalDecompositionResult.model_construct(idata=idata, var_names=list(responses))


class TestIRFResultMethods:
    def test_median_shape_and_labels(self):
        """IRF.median() returns wide DataFrame indexed by horizon with
        MultiIndex(['response','shock']) on columns.
        """
        result = _make_irf_result(horizon=10)
        med = result.median()
        assert isinstance(med, pd.DataFrame)
        assert med.shape == (11, 4)
        assert isinstance(med.columns, pd.MultiIndex)
        assert med.columns.names == ["response", "shock"]
        assert set(med.columns.tolist()) == {
            ("gdp", "e_gdp"),
            ("gdp", "e_inf"),
            ("inf", "e_gdp"),
            ("inf", "e_inf"),
        }
        # Row index is the integer horizon 0..H
        assert list(med.index) == list(range(11))

    def test_median_values_round_trip_labels(self):
        """Values selected by label must match values pulled from the raw
        DataArray, proving the column labelling isn't swapped or permuted.
        """
        result = _make_irf_result(horizon=10)
        med = result.median()
        raw = result.idata.posterior_predictive["irf"].median(dim=("chain", "draw"))
        for resp in ("gdp", "inf"):
            for shock in ("e_gdp", "e_inf"):
                np.testing.assert_allclose(
                    med[(resp, shock)].values,
                    raw.sel(response=resp, shock=shock).values,
                )

    def test_hdi_shape_and_labels(self):
        """HDIResult.lower / .upper must mirror median()'s shape and labels."""
        result = _make_irf_result(horizon=10)
        hdi = result.hdi(prob=0.89)
        for frame in (hdi.lower, hdi.upper):
            assert isinstance(frame, pd.DataFrame)
            assert frame.shape == (11, 4)
            assert isinstance(frame.columns, pd.MultiIndex)
            assert frame.columns.names == ["response", "shock"]
            assert set(frame.columns.tolist()) == {
                ("gdp", "e_gdp"),
                ("gdp", "e_inf"),
                ("inf", "e_gdp"),
                ("inf", "e_inf"),
            }
            assert list(frame.index) == list(range(11))
        assert (hdi.upper.values >= hdi.lower.values).all()

    def test_shock_names_follow_shock_coord(self):
        """shock_names reads the `shock` coordinate, not var_names."""
        result = _make_irf_result(shocks=("supply", "demand"))
        assert result.shock_names == ["supply", "demand"]
        assert all(isinstance(s, str) for s in result.shock_names)


class TestFEVDResultMethods:
    def test_median_shape_and_labels(self):
        """FEVD.median() returns wide DataFrame indexed by horizon with
        MultiIndex(['response','shock']) on columns.
        """
        result = _make_fevd_result(horizon=10)
        med = result.median()
        assert isinstance(med, pd.DataFrame)
        assert med.shape == (11, 4)
        assert isinstance(med.columns, pd.MultiIndex)
        assert med.columns.names == ["response", "shock"]
        assert set(med.columns.tolist()) == {
            ("gdp", "e_gdp"),
            ("gdp", "e_inf"),
            ("inf", "e_gdp"),
            ("inf", "e_inf"),
        }
        assert list(med.index) == list(range(11))

    def test_median_values_round_trip_labels(self):
        result = _make_fevd_result(horizon=10)
        med = result.median()
        raw = result.idata.posterior_predictive["fevd"].median(dim=("chain", "draw"))
        for resp in ("gdp", "inf"):
            for shock in ("e_gdp", "e_inf"):
                np.testing.assert_allclose(
                    med[(resp, shock)].values,
                    raw.sel(response=resp, shock=shock).values,
                )

    def test_hdi_shape_and_labels(self):
        result = _make_fevd_result(horizon=10)
        hdi = result.hdi(prob=0.89)
        for frame in (hdi.lower, hdi.upper):
            assert isinstance(frame, pd.DataFrame)
            assert frame.shape == (11, 4)
            assert isinstance(frame.columns, pd.MultiIndex)
            assert frame.columns.names == ["response", "shock"]
            assert list(frame.index) == list(range(11))
        assert (hdi.upper.values >= hdi.lower.values).all()

    def test_shock_names_follow_shock_coord(self):
        """shock_names reads the `shock` coordinate, not var_names."""
        result = _make_fevd_result(shocks=("supply", "demand"))
        assert result.shock_names == ["supply", "demand"]
        assert all(isinstance(s, str) for s in result.shock_names)


class TestHistoricalDecompositionResultMethods:
    def test_median_indexed_by_time_with_multiindex_columns(self):
        """HD.median() returns wide DataFrame indexed by a DatetimeIndex
        (the per-t in-sample dates) with MultiIndex(['response','shock'])
        on columns. The shape is (T, n_resp * n_shock).
        """
        result = _make_hd_result(n_periods=24)
        med = result.median()
        assert isinstance(med, pd.DataFrame)
        assert med.shape == (24, 4)
        assert isinstance(med.index, pd.DatetimeIndex)
        expected_index = pd.date_range("2000-01-01", periods=24, freq="QS")
        assert med.index.name == "time"
        np.testing.assert_array_equal(med.index.values, expected_index.values)
        assert isinstance(med.columns, pd.MultiIndex)
        assert med.columns.names == ["response", "shock"]
        assert set(med.columns.tolist()) == {
            ("gdp", "e_gdp"),
            ("gdp", "e_inf"),
            ("inf", "e_gdp"),
            ("inf", "e_inf"),
        }

    def test_median_values_round_trip_labels(self):
        result = _make_hd_result(n_periods=24)
        med = result.median()
        raw = result.idata.posterior_predictive["hd"].median(dim=("chain", "draw"))
        for resp in ("gdp", "inf"):
            for shock in ("e_gdp", "e_inf"):
                np.testing.assert_allclose(
                    med[(resp, shock)].values,
                    raw.sel(response=resp, shock=shock).values,
                )

    def test_hdi_shape_and_labels(self):
        result = _make_hd_result(n_periods=24)
        hdi = result.hdi(prob=0.89)
        expected_index = pd.date_range("2000-01-01", periods=24, freq="QS")
        for frame in (hdi.lower, hdi.upper):
            assert isinstance(frame, pd.DataFrame)
            assert frame.shape == (24, 4)
            assert isinstance(frame.index, pd.DatetimeIndex)
            assert frame.index.name == "time"
            np.testing.assert_array_equal(frame.index.values, expected_index.values)
            assert isinstance(frame.columns, pd.MultiIndex)
            assert frame.columns.names == ["response", "shock"]
        assert (hdi.upper.values >= hdi.lower.values).all()

    def test_shock_names_follow_shock_coord(self):
        """shock_names reads the `shock` coordinate, so a partially-identified
        decomposition surfaces its `unidentified_remainder` column.
        """
        result = _make_hd_result(shocks=("target", "unidentified_remainder"))
        assert result.shock_names == ["target", "unidentified_remainder"]

    def test_deviation_is_median_of_shock_sum(self):
        """deviation() is the median of the per-draw sum over shocks, with
        the index and columns of the per-variable frames.
        """
        result = _make_hd_result(n_periods=24)
        dev = result.deviation()
        raw = result.idata.posterior_predictive["hd"]
        expected = raw.sum("shock").median(dim=("chain", "draw")).transpose("time", "response")
        assert isinstance(dev.index, pd.DatetimeIndex)
        assert dev.index.name == "time"
        assert list(dev.columns) == ["gdp", "inf"]
        np.testing.assert_allclose(dev.values, expected.values)

    def test_deviation_excludes_failed_nan_draws(self):
        """All-NaN draws (failed identification) must drop out of the median,
        not enter it as a zero sum.
        """
        result = _make_hd_result(n_periods=24)
        hd = result.idata.posterior_predictive["hd"]
        hd[:, :20] = np.nan
        expected = hd[:, 20:].sum("shock").median(dim=("chain", "draw")).transpose("time", "response")
        np.testing.assert_allclose(result.deviation().values, expected.values)


def _make_conditional_forecast_result(conditions=(), attrs=None, steps=4, n_vars=2):
    rng = np.random.default_rng(45)
    names = [f"y{i + 1}" for i in range(n_vars)]
    data = rng.standard_normal((2, 50, steps, n_vars))
    da = xr.DataArray(
        data,
        dims=["chain", "draw", "step", "variable"],
        coords={"variable": names},
        name="forecast",
    )
    ds = xr.Dataset({"forecast": da}, attrs=dict(attrs or {}))
    idata = make_idata(posterior_predictive=ds)
    return ConditionalForecastResult.model_construct(
        idata=idata,
        steps=steps,
        var_names=names,
        conditions=list(conditions),
    )


class TestConditionalForecastResultAccessors:
    def test_n_restrictions_reads_dataset_attrs(self):
        result = _make_conditional_forecast_result(attrs={"n_restrictions": 3})
        assert result.n_restrictions == 3

    def test_n_restrictions_defaults_to_zero_without_metadata(self):
        """A hand-built result without plausibility attrs reports zero."""
        result = _make_conditional_forecast_result()
        assert result.n_restrictions == 0

    def test_pinned_values_resolves_scalars_arrays_and_nans(self):
        """A scalar broadcasts to every step; an array pins a leading run
        with NaN entries left free; unconditioned variables map to [].
        """
        conditions = [
            VariablePath(variable="y1", values=np.array([0.4, np.nan, -0.2])),
            VariablePath(variable="y2", values=1.5),
        ]
        result = _make_conditional_forecast_result(conditions=conditions, steps=4)
        pins = result.pinned_values()
        assert pins["y1"] == [(1, 0.4), (3, -0.2)]
        assert pins["y2"] == [(1, 1.5), (2, 1.5), (3, 1.5), (4, 1.5)]

    def test_pinned_values_empty_without_conditions(self):
        result = _make_conditional_forecast_result()
        assert result.pinned_values() == {"y1": [], "y2": []}


def _draws(*shape, seed=46):
    return np.random.default_rng(seed).standard_normal((2, 50, *shape))


def _make_dynamic_multiplier_result():
    da = xr.DataArray(
        _draws(5, 2, 1),
        dims=["chain", "draw", "horizon", "response", "exog"],
        coords={"horizon": np.arange(5), "response": ["y1", "y2"], "exog": ["x"]},
        name="dynamic_multiplier",
    )
    idata = make_idata(posterior_predictive=xr.Dataset({"dynamic_multiplier": da}))
    return DynamicMultiplierResult.model_construct(idata=idata, horizon=4, var_names=["y1", "y2"], exog_names=["x"])


def _make_counterfactual_result():
    time = pd.date_range("2000-01-01", periods=6, freq="QS")
    da = xr.DataArray(
        _draws(6, 2),
        dims=["chain", "draw", "time", "variable"],
        coords={"time": time, "variable": ["y1", "y2"]},
        name="counterfactual",
    )
    idata = make_idata(posterior_predictive=xr.Dataset({"counterfactual": da}))
    return CounterfactualResult.model_construct(idata=idata, var_names=["y1", "y2"])


def _make_volatility_result():
    h = xr.DataArray(_draws(6), dims=["chain", "draw", "time"], name="h")
    idata = make_idata(posterior=xr.Dataset({"h": h}))
    index = pd.date_range("2000-01-01", periods=6, freq="QS")
    return VolatilityResult.model_construct(idata=idata, series_name="y", index=index)


def _make_sv_forecast_result():
    da = xr.DataArray(_draws(4), dims=["chain", "draw", "step"], name="forecast")
    idata = make_idata(posterior_predictive=xr.Dataset({"forecast": da}))
    return SVForecastResult.model_construct(idata=idata, series_name="y", steps=4, index=None)


@pytest.mark.parametrize(
    "make_result",
    [
        TestForecastResultMethods()._make_result,
        _make_irf_result,
        _make_dynamic_multiplier_result,
        _make_fevd_result,
        _make_hd_result,
        _make_conditional_forecast_result,
        _make_counterfactual_result,
        _make_volatility_result,
        _make_sv_forecast_result,
    ],
    ids=lambda f: f.__name__,
)
def test_hdi_forwards_prob(make_result):
    """`prob=` must reach the HDI: a narrower band nests strictly inside a wider one."""
    result = make_result()
    narrow, wide = result.hdi(prob=0.5), result.hdi(prob=0.95)
    assert (wide.lower.values <= narrow.lower.values).all()
    assert (narrow.upper.values <= wide.upper.values).all()
    assert ((wide.upper - wide.lower).values > (narrow.upper - narrow.lower).values).all()


class TestForecastTailRiskQueries:
    def _make_deterministic_forecast(self) -> ForecastResult:
        # 1 chain x 100 draws: values 1..100 for gdp, -50..49 for cpi at every step
        draws_gdp = np.arange(1.0, 101.0)
        draws_cpi = np.arange(-50.0, 50.0)
        arr = np.zeros((1, 100, 3, 2))
        for step in range(3):
            arr[0, :, step, 0] = draws_gdp + step * 10.0
            arr[0, :, step, 1] = draws_cpi
        da = xr.DataArray(arr, dims=["chain", "draw", "step", "variable"], coords={"variable": ["gdp", "cpi"]})
        idata = make_idata(posterior_predictive=xr.Dataset({"forecast": da}))
        return ForecastResult(idata=idata, steps=3, var_names=["gdp", "cpi"])

    def test_scalar_and_sequence_quantiles(self):
        res = self._make_deterministic_forecast()
        q50 = res.quantile(0.5)
        assert list(q50.columns) == ["gdp", "cpi"]
        assert q50.index.name == "step"
        np.testing.assert_allclose(q50.values, res.median().values)

        qs = res.quantile([0.05, 0.5, 0.95])
        assert isinstance(qs.columns, pd.MultiIndex)
        assert list(qs.columns.names) == ["variable", "quantile"]
        assert (qs[("gdp", 0.05)] < qs[("gdp", 0.5)]).all()
        assert (qs[("gdp", 0.5)] < qs[("gdp", 0.95)]).all()

    def test_expected_shortfall_lower_and_upper(self):
        res = self._make_deterministic_forecast()
        es_low = res.expected_shortfall(0.05, tail="lower")
        es_high = res.expected_shortfall(0.05, tail="upper")
        q05 = res.quantile(0.05)
        q95 = res.quantile(0.95)

        # For 1..100, lowest 5 draws are [1, 2, 3, 4, 5] -> mean = 3.0; highest 5 are [96..100] -> mean = 98.0
        np.testing.assert_allclose(es_low["gdp"].iloc[0], 3.0)
        np.testing.assert_allclose(es_high["gdp"].iloc[0], 98.0)
        assert (es_low.values <= q05.values).all()
        assert (es_high.values >= q95.values).all()

    def test_prob_exceeds_and_prob_below_scalar_and_mapping(self):
        res = self._make_deterministic_forecast()
        # For cpi = -50..49: 49 values > 0, 50 values < 0, 1 value == 0
        above = res.prob_exceeds(0.0)
        below = res.prob_below(0.0)
        np.testing.assert_allclose(above["cpi"], 0.49)
        np.testing.assert_allclose(below["cpi"], 0.50)
        np.testing.assert_allclose(above["gdp"], 1.0)
        np.testing.assert_allclose(below["gdp"], 0.0)

        mapped = res.prob_exceeds({"gdp": 50.0, "cpi": 25.0})
        assert list(mapped.columns) == ["gdp", "cpi"]
        np.testing.assert_allclose(mapped["gdp"].iloc[0], 0.50)
        np.testing.assert_allclose(mapped["cpi"].iloc[0], 0.24)

        subset_below = res.prob_below({"cpi": 0.0})
        assert list(subset_below.columns) == ["cpi"]
        np.testing.assert_allclose(subset_below["cpi"], 0.50)

    def test_conditional_forecast_and_scenario_support_tail_queries_with_hard_pin(self):
        from impulso.results import ScenarioResult

        rng = np.random.default_rng(10)
        arr = rng.standard_normal((2, 40, 3, 2))
        arr[:, :, :, 1] = 2.5  # hard-pinned variable
        da = xr.DataArray(arr, dims=["chain", "draw", "step", "variable"], coords={"variable": ["y1", "y2"]})
        idata = make_idata(posterior_predictive=xr.Dataset({"forecast": da}))
        cond = ConditionalForecastResult(idata=idata, steps=3, var_names=["y1", "y2"])
        scen = ScenarioResult(idata=idata, steps=3, var_names=["y1", "y2"])

        for result in (cond, scen):
            np.testing.assert_allclose(result.quantile(0.05)["y2"], 2.5)
            np.testing.assert_allclose(result.expected_shortfall(0.05, tail="lower")["y2"], 2.5)
            np.testing.assert_allclose(result.expected_shortfall(0.05, tail="upper")["y2"], 2.5)
            np.testing.assert_allclose(result.prob_exceeds({"y2": 2.0})["y2"], 1.0)
            np.testing.assert_allclose(result.prob_below({"y2": 2.0})["y2"], 0.0)

    def test_validation_errors(self):
        res = self._make_deterministic_forecast()
        with pytest.raises(ValueError, match="quantile q"):
            res.quantile(1.5)
        with pytest.raises(ValueError, match="at least one"):
            res.quantile([])
        with pytest.raises(ValueError, match="invalid values"):
            res.quantile([0.1, -0.2])
        with pytest.raises(ValueError, match="alpha"):
            res.expected_shortfall(0.0)
        with pytest.raises(ValueError, match="alpha"):
            res.expected_shortfall(1.0)
        with pytest.raises(ValueError, match="tail"):
            res.expected_shortfall(0.05, tail="both")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must not be empty"):
            res.prob_exceeds({})
        with pytest.raises(ValueError, match="Unknown variable"):
            res.prob_exceeds({"missing": 1.0})
        with pytest.raises(ValueError, match="finite"):
            res.prob_below(np.nan)
        with pytest.raises(ValueError, match="finite"):
            res.prob_exceeds({"gdp": np.inf})


class TestForecastScoring:
    def _make_forecast(self, arr: np.ndarray, var_names: list[str]) -> ForecastResult:
        da = xr.DataArray(arr, dims=["chain", "draw", "step", "variable"], coords={"variable": var_names})
        idata = make_idata(posterior_predictive=xr.Dataset({"forecast": da}))
        return ForecastResult(idata=idata, steps=arr.shape[2], var_names=var_names)

    def test_crps_matches_bruteforce_pairwise_formula(self):
        rng = np.random.default_rng(123)
        draws = rng.standard_normal((2, 30, 4, 2))
        actual = rng.standard_normal((4, 2))
        res = self._make_forecast(draws, ["y1", "y2"])

        score = res.score(actual)
        flat = draws.reshape(-1, 4, 2)
        for h in range(4):
            for j in range(2):
                x = flat[:, h, j]
                y = actual[h, j]
                brute = np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :]))
                np.testing.assert_allclose(score.crps.iloc[h, j], brute, atol=1e-12)

    def test_degenerate_perfect_forecast_scores_zero(self):
        actual = np.array([[1.0, -2.0], [3.0, 0.5], [-1.5, 4.0]])
        draws = np.broadcast_to(actual[None, None, :, :], (2, 20, 3, 2)).copy()
        res = self._make_forecast(draws, ["a", "b"])
        score = res.score(actual)

        np.testing.assert_allclose(score.crps.values, 0.0, atol=1e-12)
        np.testing.assert_allclose(score.energy_score.values, 0.0, atol=1e-12)
        assert score.mean_energy_score == 0.0
        assert score.covered.all().all()
        summary = score.summary()
        np.testing.assert_allclose(summary["rmse"].values, 0.0, atol=1e-12)
        np.testing.assert_allclose(summary["mae"].values, 0.0, atol=1e-12)
        np.testing.assert_allclose(summary["coverage"].values, 1.0)

    def test_energy_score_matches_crps_in_1d(self):
        rng = np.random.default_rng(77)
        draws = rng.standard_normal((1, 80, 3, 1))
        actual = rng.standard_normal((3, 1))
        res = self._make_forecast(draws, ["only"])
        score = res.score(actual)
        np.testing.assert_allclose(score.energy_score.values, score.crps["only"].values, atol=1e-12)

    def test_proper_scoring_prefers_unbiased_over_shifted(self):
        rng = np.random.default_rng(99)
        actual = np.zeros((6, 2))
        unbiased = self._make_forecast(rng.standard_normal((2, 200, 6, 2)), ["y1", "y2"])
        biased = self._make_forecast(rng.standard_normal((2, 200, 6, 2)) + 3.0, ["y1", "y2"])

        s_good = unbiased.score(actual)
        s_bad = biased.score(actual)
        assert (s_good.summary()["crps"] < s_bad.summary()["crps"]).all()
        assert s_good.mean_energy_score < s_bad.mean_energy_score
        assert (s_good.summary()["coverage"] > s_bad.summary()["coverage"]).all()

    def test_dataframe_column_alignment_and_conditional_forecast_support(self):
        rng = np.random.default_rng(5)
        draws = rng.standard_normal((2, 40, 3, 2))
        actual_arr = rng.standard_normal((3, 2))
        actual_df = pd.DataFrame({"extra": [9.0, 9.0, 9.0], "y2": actual_arr[:, 1], "y1": actual_arr[:, 0]})

        res = self._make_forecast(draws, ["y1", "y2"])
        s_arr = res.score(actual_arr)
        s_df = res.score(actual_df)
        pd.testing.assert_frame_equal(s_arr.summary(), s_df.summary())
        pd.testing.assert_frame_equal(s_arr.pit, s_df.pit)
        assert ((s_df.pit.values >= 0.0) & (s_df.pit.values <= 1.0)).all()

        cond = ConditionalForecastResult(idata=res.idata, steps=3, var_names=["y1", "y2"])
        pd.testing.assert_frame_equal(cond.score(actual_df).summary(), s_df.summary())

    def test_score_validation_errors(self):
        rng = np.random.default_rng(6)
        res = self._make_forecast(rng.standard_normal((2, 10, 3, 2)), ["y1", "y2"])
        actual = np.zeros((3, 2))

        with pytest.raises(ValueError, match="hdi_prob"):
            res.score(actual, hdi_prob=1.0)
        with pytest.raises(ValueError, match="missing variable"):
            res.score(pd.DataFrame({"y1": [0.0, 0.0, 0.0]}))
        with pytest.raises(ValueError, match="must have shape"):
            res.score(np.zeros((4, 2)))
        bad = actual.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            res.score(bad)
