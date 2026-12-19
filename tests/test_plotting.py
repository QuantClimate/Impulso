"""Tests for plotting functions."""

import itertools

import matplotlib
import numpy as np
import xarray as xr
from matplotlib.figure import Figure

matplotlib.use("Agg")

from impulso._arviz_compat import make_idata
from impulso.plotting import plot_fevd, plot_forecast, plot_historical_decomposition, plot_irf
from impulso.results import FEVDResult, ForecastResult, HistoricalDecompositionResult, IRFResult


def _make_forecast_result(n_vars=2, steps=8) -> ForecastResult:
    rng = np.random.default_rng(42)
    names = [f"y{i + 1}" for i in range(n_vars)]
    data = rng.standard_normal((2, 50, steps, n_vars))
    da = xr.DataArray(
        data,
        dims=["chain", "draw", "step", "variable"],
        coords={"variable": names},
        name="forecast",
    )
    idata = make_idata(posterior_predictive=xr.Dataset({"forecast": da}))
    return ForecastResult.model_construct(idata=idata, steps=steps, var_names=names)


def _make_irf_result(n_vars=2, horizon=10) -> IRFResult:
    rng = np.random.default_rng(42)
    names = [f"y{i + 1}" for i in range(n_vars)]
    data = rng.standard_normal((2, 50, horizon + 1, n_vars, n_vars))
    da = xr.DataArray(
        data,
        dims=["chain", "draw", "horizon", "response", "shock"],
        coords={"response": names, "shock": names, "horizon": np.arange(horizon + 1)},
        name="irf",
    )
    idata = make_idata(posterior_predictive=xr.Dataset({"irf": da}))
    return IRFResult.model_construct(idata=idata, horizon=horizon, var_names=names)


def _make_fevd_result(n_vars=2, horizon=10, shock_names=None) -> FEVDResult:
    rng = np.random.default_rng(42)
    names = [f"y{i + 1}" for i in range(n_vars)]
    shocks = list(shock_names) if shock_names is not None else names
    # FEVD shares should sum to 1 across shocks
    raw = np.abs(rng.standard_normal((2, 50, horizon + 1, n_vars, n_vars)))
    raw = raw / raw.sum(axis=-1, keepdims=True)
    da = xr.DataArray(
        raw,
        dims=["chain", "draw", "horizon", "response", "shock"],
        coords={"response": names, "shock": shocks},
        name="fevd",
    )
    idata = make_idata(posterior_predictive=xr.Dataset({"fevd": da}))
    return FEVDResult.model_construct(idata=idata, horizon=horizon, var_names=names)


def _make_hd_result(n_vars=2, T=20, shock_names=None, freq="D") -> HistoricalDecompositionResult:
    import pandas as pd

    rng = np.random.default_rng(42)
    names = [f"y{i + 1}" for i in range(n_vars)]
    shocks = list(shock_names) if shock_names is not None else names
    data = rng.standard_normal((2, 50, T, n_vars, len(shocks)))
    da = xr.DataArray(
        data,
        dims=["chain", "draw", "time", "response", "shock"],
        coords={"response": names, "shock": shocks, "time": pd.date_range("2020-01-01", periods=T, freq=freq)},
        name="hd",
    )
    idata = make_idata(posterior_predictive=xr.Dataset({"hd": da}))
    return HistoricalDecompositionResult.model_construct(idata=idata, var_names=names)


class TestPlotForecast:
    def test_returns_figure(self):
        result = _make_forecast_result()
        fig = plot_forecast(result)
        assert isinstance(fig, Figure)

    def test_has_correct_axes(self):
        result = _make_forecast_result(n_vars=3)
        fig = plot_forecast(result)
        assert len(fig.axes) == 3

    def test_title(self):
        result = _make_forecast_result()
        fig = plot_forecast(result)
        assert fig._suptitle.get_text() == "Forecast"


class TestPlotIRF:
    def test_returns_figure(self):
        result = _make_irf_result()
        fig = plot_irf(result)
        assert isinstance(fig, Figure)

    def test_has_correct_axes(self):
        result = _make_irf_result(n_vars=2)
        fig = plot_irf(result)
        assert len(fig.axes) == 4  # 2x2 grid

    def test_title(self):
        result = _make_irf_result()
        fig = plot_irf(result)
        assert fig._suptitle.get_text() == "Impulse Response Functions"

    def test_cumulative_title(self):
        result = _make_irf_result().model_copy(update={"cumulative": True})
        fig = plot_irf(result)
        assert fig._suptitle.get_text() == "Cumulative Impulse Response Functions"

    def test_variable_subset_keeps_every_shock(self):
        result = _make_irf_result(n_vars=2)
        fig = plot_irf(result, variables=["y1"])
        assert [ax.get_title() for ax in fig.axes] == ["y1 -> y1", "y2 -> y1"]


class TestPlotFEVD:
    def test_returns_figure(self):
        result = _make_fevd_result()
        fig = plot_fevd(result)
        assert isinstance(fig, Figure)

    def test_has_correct_axes(self):
        result = _make_fevd_result(n_vars=3)
        fig = plot_fevd(result)
        assert len(fig.axes) == 3

    def test_title(self):
        result = _make_fevd_result()
        fig = plot_fevd(result)
        assert fig._suptitle.get_text() == "Forecast Error Variance Decomposition"

    def test_legend_labels_come_from_shock_coord(self):
        """Reordered Cholesky: the shock coord differs from var_names."""
        result = _make_fevd_result(shock_names=["y2", "y1"])
        fig = plot_fevd(result)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert labels == ["y2", "y1"]


class TestPlotHistoricalDecomposition:
    def test_returns_figure(self):
        result = _make_hd_result()
        fig = plot_historical_decomposition(result)
        assert isinstance(fig, Figure)

    def test_has_correct_axes(self):
        result = _make_hd_result(n_vars=3)
        fig = plot_historical_decomposition(result)
        assert len(fig.axes) == 3

    def test_title(self):
        result = _make_hd_result()
        fig = plot_historical_decomposition(result)
        assert fig._suptitle.get_text() == "Historical Decomposition"

    def test_legend_labels_come_from_shock_coord(self):
        """Partial identification: labels read the shock coord, not var_names."""
        result = _make_hd_result(n_vars=3, shock_names=["target", "unidentified_remainder"])
        fig = plot_historical_decomposition(result)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        # matplotlib collects ax.lines before bar containers in the legend.
        assert labels == ["deviation from baseline", "target", "unidentified_remainder"]

    def test_deviation_line_matches_median_of_sum(self):
        """The overlay is the median of the per-draw shock sum (= data - baseline)."""
        result = _make_hd_result()
        fig = plot_historical_decomposition(result)
        expected = result.idata.posterior_predictive["hd"].sum("shock").median(dim=("chain", "draw"))
        for i, resp in enumerate(result.var_names):
            lines = [ln for ln in fig.axes[i].get_lines() if ln.get_label() == "deviation from baseline"]
            assert len(lines) == 1
            np.testing.assert_allclose(lines[0].get_ydata(), expected.sel(response=resp).values, atol=1e-12)

    def test_x_axis_uses_time_index(self):
        """Bars and line sit on the result's dates, with bars as wide as the sampling step."""
        import matplotlib.dates as mdates
        import pandas as pd

        result = _make_hd_result(freq="MS")
        fig = plot_historical_decomposition(result)
        ax = fig.axes[0]
        line = next(ln for ln in ax.get_lines() if ln.get_label() == "deviation from baseline")
        assert pd.DatetimeIndex(line.get_xdata()).equals(result.median().index)
        first_bar = ax.patches[0]
        assert first_bar.get_width() >= 28  # one month, in matplotlib date units (days)
        assert mdates.num2date(first_bar.get_x() + first_bar.get_width() / 2).date() == result.median().index[0].date()
        # Uneven month lengths must not make neighbouring bars overlap (first shock's positive bars).
        bars = ax.patches[: len(result.median().index)]
        for left, right in itertools.pairwise(bars):
            assert left.get_x() + left.get_width() <= right.get_x() + 1e-9

    def test_single_period_renders_bar(self):
        fig = plot_historical_decomposition(_make_hd_result(T=1, freq="MS"))
        assert fig.axes[0].patches[0].get_width() > 0


def test_plot_volatility_returns_figure(synthetic_sv_idata):
    import pandas as pd
    from matplotlib.figure import Figure

    from impulso.results import VolatilityResult

    result = VolatilityResult(
        idata=synthetic_sv_idata,
        series_name="sim",
        index=pd.date_range("2000-01-01", periods=100, freq="MS"),
    )
    fig = result.plot()
    assert isinstance(fig, Figure)


def _make_sv_forecast_result(steps=12, index=None):
    from impulso.results import SVForecastResult

    rng = np.random.default_rng(0)
    forecast = rng.standard_normal((2, 50, steps))
    idata = make_idata(
        posterior_predictive=xr.Dataset({"forecast": xr.DataArray(forecast, dims=["chain", "draw", "step"])})
    )
    return SVForecastResult(idata=idata, series_name="sim", steps=steps, index=index)


def test_plot_sv_forecast_returns_figure():
    result = _make_sv_forecast_result()
    fig = result.plot()
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Step ahead"
    np.testing.assert_array_equal(ax.get_lines()[0].get_xdata(), np.arange(12))


def test_plot_sv_forecast_uses_calendar_axis():
    import matplotlib.dates as mdates
    import pandas as pd

    idx = pd.date_range("2008-05-01", periods=12, freq="MS")
    fig = _make_sv_forecast_result(index=idx).plot()
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Date"
    np.testing.assert_allclose(ax.get_lines()[0].get_xdata(orig=False), mdates.date2num(idx))
