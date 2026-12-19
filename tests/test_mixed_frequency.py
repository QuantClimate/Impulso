"""Focused unit, recovery, and integration tests for MixedFrequencyVAR."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

from impulso import (
    Aggregation,
    Cholesky,
    ConjugateVAR,
    FittedMixedFrequencyVAR,
    FittedVAR,
    LatentSeriesResult,
    MinnesotaPrior,
    MixedFrequencyData,
    MixedFrequencyVAR,
    NIWPrior,
    VARData,
)

matplotlib.use("Agg")


def _simulate_var1_panel(n_obs: int = 180, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Simulate a well-identified 2-variable stationary VAR(1) at monthly frequency."""
    rng = np.random.default_rng(seed)
    A1 = np.array([[0.70, 0.15], [-0.25, 0.65]])
    L_true = np.array([[0.40, 0.0], [0.15, 0.35]])
    y = np.zeros((n_obs, 2))
    for t in range(1, n_obs):
        y[t] = A1 @ y[t - 1] + L_true @ rng.standard_normal(2)
    index = pd.date_range("2010-01-01", periods=n_obs, freq="MS")
    df = pd.DataFrame(y, index=index, columns=["fast", "slow"])
    return df, A1, L_true @ L_true.T


def _make_mixed_frequency_df(full_df: pd.DataFrame, *, ragged_tail: int = 2) -> pd.DataFrame:
    """Turn `slow` into a quarterly average with a trailing ragged edge."""
    mf_df = full_df.copy()
    slow_q = full_df["slow"].rolling(3).mean()
    mask = np.zeros(len(full_df), dtype=bool)
    mask[2::3] = True  # quarter-end months (Mar, Jun, Sep, Dec)
    if ragged_tail > 0:
        mask[-ragged_tail:] = False
    mf_df["slow"] = np.where(mask, slow_q.values, np.nan)
    return mf_df


class TestAggregationAndDataValidation:
    def test_aggregation_factories_and_shorthands(self):
        assert Aggregation.point().weights == (1.0,)
        assert Aggregation.average(3).weights == pytest.approx((1 / 3, 1 / 3, 1 / 3))
        assert Aggregation.sum(3).weights == (1.0, 1.0, 1.0)
        assert Aggregation.mariano_murasawa(3).weights == pytest.approx((1 / 3, 2 / 3, 1.0, 2 / 3, 1 / 3))
        assert Aggregation.average(4).window == 4

        with pytest.raises(ValueError, match="non-empty"):
            Aggregation(weights=())
        with pytest.raises(ValueError, match="non-zero"):
            Aggregation(weights=(0.0, 0.0))
        with pytest.raises(ValueError, match="finite"):
            Aggregation(weights=(1.0, float("nan")))
        with pytest.raises(ValueError, match=">= 2"):
            Aggregation.average(1)
        with pytest.raises(ValueError, match=">= 2"):
            Aggregation.sum(1)
        with pytest.raises(ValueError, match=">= 2"):
            Aggregation.mariano_murasawa(1)

    def test_mixed_frequency_data_allows_nan_rejects_inf_and_invalid(self):
        full_df, _, _ = _simulate_var1_panel(n_obs=24)
        mf_df = _make_mixed_frequency_df(full_df, ragged_tail=2)
        mf_df.iloc[7, 0] = np.nan  # internal gap in fast series

        data = MixedFrequencyData.from_df(
            mf_df,
            endog=["fast", "slow"],
            aggregations={"slow": "quarterly_average"},
        )
        assert data.endog.flags.writeable is False
        assert data.aggregations["fast"] == Aggregation.point()
        assert data.aggregations["slow"].kind == "average"
        assert data.observed_mask.shape == (24, 2)
        assert data.ragged_edge_start() == mf_df.index[-3]
        assert data.ragged_edge_start("fast") is None
        assert data.ragged_edge_start("slow") == mf_df.index[-3]

        summary = data.missing_summary()
        assert list(summary.index) == ["fast", "slow"]
        assert summary.loc["fast", "missing"] == 1
        assert summary.loc["slow", "aggregation"] == "average"

        # Inf rejected
        inf_df = mf_df.copy()
        inf_df.iloc[0, 0] = np.inf
        with pytest.raises(ValueError, match="infinite"):
            MixedFrequencyData.from_df(inf_df, endog=["fast", "slow"])

        # Unknown aggregation key rejected
        with pytest.raises(ValueError, match="unknown variable"):
            MixedFrequencyData.from_df(mf_df, endog=["fast", "slow"], aggregations={"ghost": "quarterly_average"})

        # Unknown shorthand rejected
        with pytest.raises(ValueError, match="Unknown aggregation shorthand"):
            MixedFrequencyData.from_df(mf_df, endog=["fast", "slow"], aggregations={"slow": "weekly_avg"})

        # Constant observed column rejected
        const_df = mf_df.copy()
        const_df["fast"] = 3.0
        with pytest.raises(ValueError, match="constant"):
            MixedFrequencyData.from_df(const_df, endog=["fast", "slow"])

        # Fewer than 2 observed values rejected
        sparse_df = mf_df.copy()
        sparse_df["slow"] = np.nan
        sparse_df.iloc[2, 1] = 1.0
        with pytest.raises(ValueError, match="at least 2 finite"):
            MixedFrequencyData.from_df(sparse_df, endog=["fast", "slow"])

        # Non-DatetimeIndex and missing columns rejected
        with pytest.raises(TypeError, match="DatetimeIndex"):
            MixedFrequencyData.from_df(mf_df.reset_index(drop=True), endog=["fast", "slow"])
        with pytest.raises(ValueError, match="Columns not found"):
            MixedFrequencyData.from_df(mf_df, endog=["fast", "missing_col"])
        with pytest.raises(ValueError, match="Unknown variable"):
            data.ragged_edge_start("nonexistent")

        # Modern pandas nullable dtypes (Float64 / pd.NA) convert cleanly to float64 NaN
        nullable_df = mf_df.astype("Float64")
        nullable_data = MixedFrequencyData.from_df(
            nullable_df,
            endog=["fast", "slow"],
            aggregations={"slow": "quarterly_average"},
        )
        np.testing.assert_allclose(nullable_data.endog, data.endog, equal_nan=True)

    def test_mixed_frequency_data_shape_index_and_type_guards(self):
        idx = pd.date_range("2020-01-01", periods=6, freq="MS")
        vals = np.column_stack([np.arange(6, dtype=float), np.arange(6, dtype=float) * 2.0])

        with pytest.raises(ValueError, match="2-D"):
            MixedFrequencyData(endog=np.arange(6, dtype=float), endog_names=["a", "b"], index=idx)
        with pytest.raises(ValueError, match="Minimum 2 endogenous"):
            MixedFrequencyData(endog=vals[:, :1], endog_names=["a"], index=idx)
        with pytest.raises(ValueError, match="Minimum 2 time periods"):
            MixedFrequencyData(endog=vals[:1], endog_names=["a", "b"], index=idx[:1])
        with pytest.raises(ValueError, match="endog_names length"):
            MixedFrequencyData(endog=vals, endog_names=["a"], index=idx)
        with pytest.raises(ValueError, match="index length"):
            MixedFrequencyData(endog=vals, endog_names=["a", "b"], index=idx[:-1])
        with pytest.raises(ValueError, match="duplicate dates"):
            dup_idx = pd.DatetimeIndex([idx[0], idx[0], *idx[2:]])
            MixedFrequencyData(endog=vals, endog_names=["a", "b"], index=dup_idx)
        with pytest.raises(ValueError, match="sorted oldest-first"):
            MixedFrequencyData(endog=vals, endog_names=["a", "b"], index=idx[::-1])
        with pytest.raises(ValueError, match="must be unique"):
            MixedFrequencyData(endog=vals, endog_names=["a", "a"], index=idx)
        with pytest.raises(TypeError, match="must be a mapping"):
            MixedFrequencyData(endog=vals, endog_names=["a", "b"], index=idx, aggregations=["point"])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Aggregation instance or string"):
            MixedFrequencyData(endog=vals, endog_names=["a", "b"], index=idx, aggregations={"a": 123})  # type: ignore[arg-type]
        # None aggregations defaults cleanly to all-point
        none_agg = MixedFrequencyData(endog=vals, endog_names=["a", "b"], index=idx, aggregations=None)  # type: ignore[arg-type]
        assert none_agg.aggregations == {"a": Aggregation.point(), "b": Aggregation.point()}


class TestMixedFrequencyVAREstimation:
    def test_rejects_non_niw_prior_and_exog_var_data(self):
        with pytest.raises(ValueError, match="requires a conjugate NIWPrior"):
            MixedFrequencyVAR(lags=2, prior=MinnesotaPrior())  # type: ignore[arg-type]

        full_df, _, _ = _simulate_var1_panel(n_obs=24)
        var_data = VARData(
            endog=full_df.to_numpy(),
            endog_names=["fast", "slow"],
            exog=np.arange(24, dtype=float)[:, None],
            exog_names=["trend"],
            index=full_df.index,
        )
        with pytest.raises(ValueError, match="exogenous"):
            MixedFrequencyVAR(lags=1, draws=10, tune=5, seed=0).fit(var_data)

        short_data = MixedFrequencyData.from_df(full_df.iloc[:3], endog=["fast", "slow"])
        with pytest.raises(ValueError, match="must exceed lags"):
            MixedFrequencyVAR(lags=3, draws=5, tune=2, seed=0).fit(short_data)

    def test_complete_data_matches_conjugate_var(self):
        """On balanced complete data, MixedFrequencyVAR matches ConjugateVAR's posterior."""
        full_df, _, _ = _simulate_var1_panel(n_obs=90, seed=11)
        var_data = VARData.from_df(full_df, endog=["fast", "slow"])
        prior = NIWPrior(tightness=0.2, select=False, own_lag_mean=0.0)

        fit_conj = ConjugateVAR(lags=1, prior=prior, draws=800, tune=0, seed=0).fit(var_data)
        fit_mf = MixedFrequencyVAR(lags=1, prior=prior, draws=800, tune=100, seed=0).fit(var_data)

        assert isinstance(fit_mf, FittedMixedFrequencyVAR)
        assert isinstance(fit_mf, FittedVAR)

        # Latent series reproduces observed complete data identically on every draw.
        y_latent = fit_mf.idata.posterior["y_latent"].values
        expected = np.broadcast_to(full_df.to_numpy()[None], y_latent[0].shape)
        np.testing.assert_allclose(y_latent[0], expected, atol=1e-10)

        # Posterior means of B and Sigma match ConjugateVAR within Monte Carlo noise.
        np.testing.assert_allclose(
            fit_mf.coefficients.mean(axis=(0, 1)), fit_conj.coefficients.mean(axis=(0, 1)), atol=0.03
        )
        np.testing.assert_allclose(fit_mf.sigma().mean(axis=(0, 1)), fit_conj.sigma().mean(axis=(0, 1)), atol=0.03)

    def test_mixed_frequency_recovery_and_ragged_edge_nowcast(self):
        """Recovers latent monthly series and VAR dynamics from quarterly averages + ragged edge."""
        full_df, A1_true, _ = _simulate_var1_panel(n_obs=240, seed=42)
        mf_df = _make_mixed_frequency_df(full_df, ragged_tail=2)
        mf_data = MixedFrequencyData.from_df(
            mf_df,
            endog=["fast", "slow"],
            aggregations={"slow": "quarterly_average"},
        )

        prior = NIWPrior(tightness=0.2, select=True, own_lag_mean=0.0)
        fitted = MixedFrequencyVAR(lags=1, prior=prior, draws=400, tune=300, seed=7).fit(mf_data)

        # Hyperparameter selection ran cleanly.
        assert "lambda_" in fitted.idata.posterior
        acc = fitted.idata.posterior.attrs["metropolis_acceptance_rate"]
        assert 0.0 < acc < 1.0

        # Every retained draw satisfies every quarterly-average constraint identically.
        y_draws = fitted.idata.posterior["y_latent"].values[0]  # (draws, T, 2)
        obs_q = np.flatnonzero(np.isfinite(mf_df["slow"].to_numpy()))
        for t in obs_q:
            q_avg = y_draws[:, t - 2 : t + 1, 1].mean(axis=1)
            np.testing.assert_allclose(q_avg, mf_df["slow"].iloc[t], atol=1e-10)

        # Latent recovery: beats naive step-forward/backward fill and achieves sensible HDI coverage.
        latent = fitted.latent_series()
        assert isinstance(latent, LatentSeriesResult)
        med = latent.median()
        hdi = latent.hdi(prob=0.89)
        assert list(med.columns) == ["fast", "slow"]
        assert len(med) == len(full_df)

        true_slow = full_df["slow"].to_numpy()
        mf_rmse = float(np.sqrt(np.mean((med["slow"].to_numpy() - true_slow) ** 2)))
        naive_step = mf_df["slow"].bfill().ffill().to_numpy()
        naive_rmse = float(np.sqrt(np.mean((naive_step - true_slow) ** 2)))
        assert mf_rmse < naive_rmse

        covered = (true_slow >= hdi.lower["slow"].to_numpy()) & (true_slow <= hdi.upper["slow"].to_numpy())
        assert 0.70 <= float(covered.mean()) <= 0.99

        # Dynamics recovery: posterior median recovers true A1 within 0.20
        # despite observing `slow` only as quarterly averages.
        A1_hat = np.median(fitted.coefficients, axis=(0, 1))
        np.testing.assert_allclose(A1_hat, A1_true, atol=0.20)

        # Nowcast extracts the exact trailing ragged edge (both single-var and full-system).
        nc = fitted.nowcast("slow")
        assert nc.var_names == ["slow"]
        assert nc.index[0] == mf_df.index[-3]
        assert nc.index[-1] == mf_df.index[-1]
        assert len(nc.median()) == 3
        nc_all = fitted.nowcast()
        assert nc_all.var_names == ["fast", "slow"]
        assert len(nc_all.to_dataframe()) == 3

        # Variable subsetting and plot work cleanly.
        sub = fitted.latent_series(variables=["slow"])
        assert sub.var_names == ["slow"]
        with pytest.raises(ValueError, match="Unknown variable"):
            fitted.latent_series(variables=["unknown"])
        fig = latent.plot()
        assert fig is not None

    def test_nowcast_raises_when_no_ragged_edge(self):
        full_df, _, _ = _simulate_var1_panel(n_obs=30, seed=3)
        data = MixedFrequencyData.from_df(full_df, endog=["fast", "slow"])
        fitted = MixedFrequencyVAR(lags=1, prior=NIWPrior(own_lag_mean=0.0), draws=30, tune=20, seed=0).fit(data)
        with pytest.raises(ValueError, match="No ragged edge"):
            fitted.nowcast()

    def test_downstream_forecast_and_structural_pipeline(self):
        """FittedMixedFrequencyVAR flows into forecast() and IdentifiedVAR unchanged."""
        full_df, _, _ = _simulate_var1_panel(n_obs=60, seed=9)
        mf_df = _make_mixed_frequency_df(full_df, ragged_tail=2)
        mf_data = MixedFrequencyData.from_df(
            mf_df,
            endog=["fast", "slow"],
            aggregations={"slow": "quarterly_average"},
        )
        fitted = MixedFrequencyVAR(
            lags=2,
            prior=NIWPrior(tightness=0.2, own_lag_mean=0.0),
            draws=80,
            tune=50,
            seed=4,
        ).fit(mf_data)

        # Forecast propagates per-draw terminal latent uncertainty.
        fc_density = fitted.forecast(steps=6, include_shock_uncertainty=True, seed=0)
        fc_mean = fitted.forecast(steps=6, include_shock_uncertainty=False)
        assert fc_density.median().shape == (6, 2)
        assert fc_mean.mode == "mean"
        # Density bands are wider than mean-only bands.
        w_density = (fc_density.hdi().upper - fc_density.hdi().lower).to_numpy()
        w_mean = (fc_mean.hdi().upper - fc_mean.hdi().lower).to_numpy()
        assert np.all(w_density > w_mean)

        # Cross-feature identity: conditional_forecast with no conditions reproduces forecast()
        # draw-by-draw (including per-draw terminal ragged-edge latent uncertainty).
        cf_uncond = fitted.conditional_forecast(steps=6, conditions=[], seed=0)
        np.testing.assert_allclose(
            cf_uncond.idata.posterior_predictive["forecast"].values,
            fc_density.idata.posterior_predictive["forecast"].values,
            atol=1e-12,
        )

        with pytest.raises(ValueError, match="exog_future provided"):
            fitted.forecast(steps=2, exog_future=np.zeros((2, 1)))
        with pytest.raises(ValueError, match="non-empty"):
            fitted.latent_series(variables=[])

        # Structural identification works straight off FittedMixedFrequencyVAR.
        identified = fitted.set_identification_strategy(Cholesky(ordering=["fast", "slow"]))
        irf = identified.impulse_response(horizon=8)
        fevd = identified.fevd(horizon=8)
        hd = identified.historical_decomposition()
        assert irf.median().shape == (9, 4)
        assert fevd.median().shape == (9, 4)
        assert hd.median().shape == (60 - 2, 4)

        # Granger causality also works.
        gc = fitted.granger_causality("fast", "slow", rope=0.05)
        assert gc.p_rope is not None
        assert 0.0 <= gc.p_rope <= 1.0

    @pytest.mark.parametrize(
        ("shorthand", "weights", "obs_start"),
        [
            ("quarterly_sum", np.array([1.0, 1.0, 1.0]), 2),
            ("mariano_murasawa", np.array([1 / 3, 2 / 3, 1.0, 2 / 3, 1 / 3]), 4),
        ],
    )
    def test_quarterly_sum_and_mariano_murasawa_constraints(self, shorthand, weights, obs_start):
        """Both flow-sum and Mariano-Murasawa aggregations hold identically on every draw."""
        full_df, _, _ = _simulate_var1_panel(n_obs=45, seed=19)
        mf_df = full_df.copy()
        m = len(weights)
        slow_raw = full_df["slow"].to_numpy()
        agg_series = np.full(len(full_df), np.nan)
        for t in range(obs_start, len(full_df), 3):
            agg_series[t] = sum(weights[ell] * slow_raw[t - ell] for ell in range(m))
        mf_df["slow"] = agg_series

        mf_data = MixedFrequencyData.from_df(
            mf_df,
            endog=["fast", "slow"],
            aggregations={"slow": shorthand},
        )
        fitted = MixedFrequencyVAR(
            lags=1,
            prior=NIWPrior(tightness=0.2, own_lag_mean=0.0),
            draws=40,
            tune=30,
            seed=1,
        ).fit(mf_data)

        y_draws = fitted.idata.posterior["y_latent"].values[0]
        for t in range(obs_start, len(full_df), 3):
            implied = sum(weights[ell] * y_draws[:, t - ell, 1] for ell in range(m))
            np.testing.assert_allclose(implied, agg_series[t], atol=1e-10)

    def test_staggered_start_thinning_and_from_posterior_validation(self):
        """Handles staggered starts, thinning > 1, and validates `from_posterior`."""
        full_df, _, _ = _simulate_var1_panel(n_obs=40, seed=21)
        mf_df = full_df.copy()
        mf_df.iloc[:12, 1] = np.nan  # staggered start on `slow`
        mf_data = MixedFrequencyData.from_df(mf_df, endog=["fast", "slow"])

        fitted = MixedFrequencyVAR(
            lags=2,
            prior=NIWPrior(tightness=0.2, own_lag_mean=0.0),
            draws=20,
            tune=10,
            thin=2,
            seed=5,
        ).fit(mf_data)
        assert fitted.coefficients.shape == (1, 20, 2, 4)
        assert np.all(np.isfinite(fitted.latent_series().median().to_numpy()))

        # Round-trip through FittedMixedFrequencyVAR.from_posterior
        rebuilt = FittedMixedFrequencyVAR.from_posterior(
            fitted.idata,
            fitted.data,
            fitted.n_lags,
            mf_data=mf_data,
        )
        assert rebuilt.mf_data is mf_data
        np.testing.assert_allclose(
            rebuilt.latent_series().median().to_numpy(), fitted.latent_series().median().to_numpy()
        )

        # Missing mf_data or mismatched/missing y_latent are rejected loudly
        with pytest.raises(ValueError, match="requires `mf_data`"):
            FittedMixedFrequencyVAR.from_posterior(fitted.idata, fitted.data, fitted.n_lags)

        wrong_mf = MixedFrequencyData.from_df(mf_df.iloc[1:], endog=["fast", "slow"])
        with pytest.raises(ValueError, match="matching endog_names, shape, and index"):
            FittedMixedFrequencyVAR.from_posterior(fitted.idata, fitted.data, fitted.n_lags, mf_data=wrong_mf)

        shifted_mf = MixedFrequencyData(
            endog=mf_data.endog,
            endog_names=list(mf_data.endog_names),
            index=mf_data.index + pd.DateOffset(months=1),
        )
        with pytest.raises(ValueError, match="matching endog_names, shape, and index"):
            FittedMixedFrequencyVAR.from_posterior(fitted.idata, fitted.data, fitted.n_lags, mf_data=shifted_mf)

        from impulso._arviz_compat import get_group_dataset, make_idata

        post = get_group_dataset(fitted.idata, "posterior")
        # Transposed y_latent dims are accepted and transparently re-aligned by latent_series()
        transposed_post = post.assign(y_latent=post["y_latent"].transpose("time", "var", "draw", "chain"))
        rebuilt_t = FittedMixedFrequencyVAR.from_posterior(
            make_idata(posterior=transposed_post),
            fitted.data,
            fitted.n_lags,
            mf_data=mf_data,
        )
        np.testing.assert_allclose(
            rebuilt_t.latent_series().median().to_numpy(),
            fitted.latent_series().median().to_numpy(),
        )

        nan_y = post["y_latent"].values.copy()
        nan_y[0, 0, -1, 0] = np.nan
        nan_post = post.assign(y_latent=(post["y_latent"].dims, nan_y))
        with pytest.raises(ValueError, match="non-finite"):
            FittedMixedFrequencyVAR.from_posterior(
                make_idata(posterior=nan_post),
                fitted.data,
                fitted.n_lags,
                mf_data=mf_data,
            )

        post_no_latent = post.drop_vars("y_latent")
        with pytest.raises(ValueError, match="missing required variable 'y_latent'"):
            FittedMixedFrequencyVAR.from_posterior(
                make_idata(posterior=post_no_latent),
                fitted.data,
                fitted.n_lags,
                mf_data=mf_data,
            )

        bad_dims = post_no_latent.assign(y_latent=(("chain", "draw", "var"), np.zeros((1, 20, 2))))
        with pytest.raises(ValueError, match="has dims"):
            FittedMixedFrequencyVAR.from_posterior(
                make_idata(posterior=bad_dims),
                fitted.data,
                fitted.n_lags,
                mf_data=mf_data,
            )

        bad_shape = post_no_latent.drop_dims("time").assign(
            y_latent=(("chain", "draw", "time", "var"), np.zeros((1, 20, 5, 2)))
        )
        with pytest.raises(ValueError, match="expected"):
            FittedMixedFrequencyVAR.from_posterior(
                make_idata(posterior=bad_shape),
                fitted.data,
                fitted.n_lags,
                mf_data=mf_data,
            )

    def test_explosive_smoother_retries_exhaust_and_raise(self, monkeypatch):
        """Exhausting MAX_EXPLOSIVE_RETRIES on non-finite smoother draws raises RuntimeError."""
        import impulso._mf_sampler as mf_sampler
        from impulso._constants import Constants as C

        calls = 0

        def _always_nan(*args, **kwargs):
            nonlocal calls
            calls += 1
            return np.full((12, 2), np.nan)

        monkeypatch.setattr(mf_sampler, "durbin_koopman_draw", _always_nan)
        full_df, _, _ = _simulate_var1_panel(n_obs=12, seed=1)
        data = MixedFrequencyData.from_df(full_df, endog=["fast", "slow"])
        with pytest.raises(RuntimeError, match="non-finite states"):
            MixedFrequencyVAR(lags=1, prior=NIWPrior(own_lag_mean=0.0), draws=2, tune=0, seed=0).fit(data)
        assert calls == C.MAX_EXPLOSIVE_RETRIES


class TestMixedFrequencyPublicAPI:
    def test_exports_in_impulso_namespace(self):
        import impulso

        for name in (
            "Aggregation",
            "MixedFrequencyData",
            "MixedFrequencyVAR",
            "FittedMixedFrequencyVAR",
            "LatentSeriesResult",
        ):
            assert name in impulso.__all__
            assert getattr(impulso, name) is not None


class TestMixedFrequencyIngestion:
    def test_from_df_accepts_period_index(self):
        full_df, _, _ = _simulate_var1_panel(n_obs=24, seed=4)
        mf_df = _make_mixed_frequency_df(full_df, ragged_tail=2)
        mf_df.index = mf_df.index.to_period("M")

        data = MixedFrequencyData.from_df(
            mf_df,
            endog=["fast", "slow"],
            aggregations={"slow": "quarterly_average"},
        )
        assert isinstance(data.index, pd.DatetimeIndex)
        assert data.endog.shape == (24, 2)
        assert data.ragged_edge_start() is not None

    def test_from_xarray_preserves_nans_and_aggregations(self):
        import xarray as xr

        full_df, _, _ = _simulate_var1_panel(n_obs=24, seed=5)
        mf_df = _make_mixed_frequency_df(full_df, ragged_tail=2)
        ds = xr.Dataset(
            {
                "fast": ("time", mf_df["fast"].to_numpy()),
                "slow": ("time", mf_df["slow"].to_numpy()),
            },
            coords={"time": mf_df.index},
        )
        data = MixedFrequencyData.from_xarray(
            ds,
            endog=["fast", "slow"],
            aggregations={"slow": "quarterly_average"},
        )
        assert data.endog.shape == (24, 2)
        assert np.isnan(data.endog[-1, 1])
        assert data.aggregations["slow"] == Aggregation.average(3)

    def test_from_xarray_rejects_spatial_variable(self):
        import xarray as xr

        rng = np.random.default_rng(6)
        time = pd.date_range("2020-01-01", periods=12, freq="MS")
        ds = xr.Dataset(
            {
                "fast": (("time", "lon"), rng.standard_normal((12, 2))),
                "slow": ("time", rng.standard_normal(12)),
            },
            coords={"time": time, "lon": [10.0, 11.0]},
        )
        with pytest.raises(ValueError, match="must be 1-D"):
            MixedFrequencyData.from_xarray(ds, endog=["fast", "slow"])
