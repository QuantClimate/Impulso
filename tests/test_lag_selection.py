"""Tests for lag order selection."""

import numpy as np
import pandas as pd
import pytest

from impulso._lag_selection import select_lag_order
from impulso.data import VARData
from impulso.results import LagOrderResult


@pytest.fixture
def var_data(var_data_3v_dgp2):
    return var_data_3v_dgp2


@pytest.fixture
def var_data_2v_with_exog():
    rng = np.random.default_rng(42)
    T, n = 200, 2
    y = np.zeros((T, n))
    for t in range(1, T):
        y[t] = 0.5 * y[t - 1] + rng.standard_normal(n) * 0.1
    exog = rng.standard_normal((T, 1))
    index = pd.date_range("2000-01-01", periods=T, freq="QS")
    return VARData(endog=y, endog_names=["y1", "y2"], exog=exog, exog_names=["x1"], index=index)


def _inline_criteria_table(y: np.ndarray, exog: np.ndarray | None, max_lags: int) -> pd.DataFrame:
    # Every candidate is fitted on the same last T - max_lags rows (Lütkepohl 2005, §4.3).
    T, n = y.shape
    T_eff = T - max_lags
    Y = y[max_lags:]
    rows = []
    for p in range(1, max_lags + 1):
        x_lag = np.hstack([y[max_lags - lag : T - lag] for lag in range(1, p + 1)])
        X_parts = [np.ones((T_eff, 1)), x_lag]
        if exog is not None:
            X_parts.append(exog[max_lags:])
        X = np.hstack(X_parts)

        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        resid = Y - X @ beta
        sigma = (resid.T @ resid) / T_eff

        sign, logdet = np.linalg.slogdet(sigma)
        if sign <= 0:
            logdet = np.inf

        k_params = X.shape[1] * n
        aic = logdet + 2 * k_params / T_eff
        bic = logdet + np.log(T_eff) * k_params / T_eff
        hq = logdet + 2 * np.log(np.log(T_eff)) * k_params / T_eff

        rows.append({"lag": p, "aic": aic, "bic": bic, "hq": hq})

    return pd.DataFrame(rows).set_index("lag")


class TestSelectLagOrder:
    def test_returns_lag_order_result(self, var_data):
        result = select_lag_order(var_data, max_lags=8)
        assert isinstance(result, LagOrderResult)

    def test_aic_bic_hq_are_positive_ints(self, var_data):
        result = select_lag_order(var_data, max_lags=8)
        assert result.aic >= 1
        assert result.bic >= 1
        assert result.hq >= 1

    def test_summary_has_expected_columns(self, var_data):
        result = select_lag_order(var_data, max_lags=8)
        summary = result.summary()
        assert "aic" in summary.columns
        assert "bic" in summary.columns
        assert "hq" in summary.columns

    def test_summary_rows_match_max_lags(self, var_data):
        result = select_lag_order(var_data, max_lags=6)
        assert len(result.summary()) == 6


class TestSelectLagOrderGoldenEquality:
    def test_golden_equality_with_inline_computation_2v(self, var_data_2v):
        max_lags = 4
        result = select_lag_order(var_data_2v, max_lags=max_lags)
        expected = _inline_criteria_table(var_data_2v.endog, None, max_lags)

        pd.testing.assert_frame_equal(result.summary(), expected)
        assert result.aic == int(expected["aic"].idxmin())
        assert result.bic == int(expected["bic"].idxmin())
        assert result.hq == int(expected["hq"].idxmin())

    def test_golden_equality_with_inline_computation_3v_dgp2(self, var_data_3v_dgp2):
        max_lags = 5
        result = select_lag_order(var_data_3v_dgp2, max_lags=max_lags)
        expected = _inline_criteria_table(var_data_3v_dgp2.endog, None, max_lags)

        pd.testing.assert_frame_equal(result.summary(), expected)
        assert result.aic == int(expected["aic"].idxmin())
        assert result.bic == int(expected["bic"].idxmin())
        assert result.hq == int(expected["hq"].idxmin())

    def test_golden_equality_with_inline_computation_with_exog(self, var_data_2v_with_exog):
        max_lags = 4
        result = select_lag_order(var_data_2v_with_exog, max_lags=max_lags)
        expected = _inline_criteria_table(var_data_2v_with_exog.endog, var_data_2v_with_exog.exog, max_lags)

        pd.testing.assert_frame_equal(result.summary(), expected)
        assert result.aic == int(expected["aic"].idxmin())
        assert result.bic == int(expected["bic"].idxmin())
        assert result.hq == int(expected["hq"].idxmin())


def _simulated_var2(seed: int, T: int = 60, n: int = 3) -> VARData:
    rng = np.random.default_rng(seed)
    y = np.zeros((T, n))
    for t in range(2, T):
        y[t] = 0.4 * y[t - 1] + 0.25 * y[t - 2] + rng.standard_normal(n)
    return VARData(endog=y, endog_names=["a", "b", "c"], index=pd.date_range("2000-01-01", periods=T, freq="QS"))


class TestSelectLagOrderCommonSample:
    def test_matches_statsmodels_select_order(self):
        """Seed 3 picked a different AIC order when each p used its own sample."""
        statsmodels_var = pytest.importorskip("statsmodels.tsa.api").VAR
        data = _simulated_var2(seed=3)

        result = select_lag_order(data, max_lags=8)
        ics = statsmodels_var(data.endog).select_order(8, trend="c").ics

        for ours, theirs in (("aic", "aic"), ("bic", "bic"), ("hq", "hqic")):
            # statsmodels also scores p = 0; Impulso starts at p = 1.
            np.testing.assert_allclose(result.criteria_table[ours].to_numpy(), ics[theirs][1:])
        assert result.aic == int(np.argmin(ics["aic"][1:])) + 1

    def test_rejects_max_lags_that_saturate_the_regression(self):
        """White noise, T=40, n=3: at p=12 there are more regressors than rows, so max_lags always won."""
        y = np.random.default_rng(1).standard_normal((40, 3))
        data = VARData(endog=y, endog_names=["a", "b", "c"], index=pd.date_range("2000-01-01", periods=40, freq="QS"))
        with pytest.raises(ValueError, match="max_lags"):
            select_lag_order(data, max_lags=12)
