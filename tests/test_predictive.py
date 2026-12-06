"""Tests for the prior- and posterior-predictive APIs."""

import subprocess
import sys

import arviz as az
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from impulso import VAR, VARData
from impulso._arviz_compat import ARVIZ_V1
from impulso._conjugate import ar1_residual_sd
from impulso._lag_selection import select_lag_order
from impulso._residuals import fitted_values, reduced_form_residuals
from impulso.fitted import FittedVAR
from impulso.spec import _exog_prior_sigma
from impulso.volatility import Constant


def _group_names(idata) -> set[str]:
    """Schema group names, read through the installed ArviZ line's own API.

    Deliberately not routed through the compat seam: the point of these tests
    is that `idata` really is the upstream-native container, so the upstream
    accessor is what should be exercised.
    """
    return set(idata.children) if ARVIZ_V1 else set(idata.groups())


def _merge_groups(target, extra) -> None:
    """Attach `extra`'s groups to `target` in place, as a user would."""
    if ARVIZ_V1:
        target.update(extra)
    else:
        target.extend(extra)


# Driven in a fresh interpreter: enable_runtime_checks() beartype-wraps the
# library's classes in place, so the wrapping must not leak into the rest of
# the suite. Beartype resolves return annotations on call, and it cannot
# resolve a DOTTED forward reference whose module is TYPE_CHECKING-only
# (`"pm.Model"` blows up with BeartypeCallHintForwardRefException). This
# script is the regression fence for that.
_RUNTIME_CHECKS_SCRIPT = """
import numpy as np
import pandas as pd

import impulso

impulso.enable_runtime_checks()

from beartype.roar import BeartypeCallHintViolation
from impulso import VAR, VARData

rng = np.random.default_rng(0)
index = pd.date_range("2000-01-01", periods=40, freq="QS")
data = VARData(endog=rng.standard_normal((40, 2)) * 0.1, endog_names=["y1", "y2"], index=index)

spec = VAR(lags=1)
prior = spec.prior_predictive(data, draws=5, random_seed=0)
assert prior.prior_predictive["obs"].shape == (1, 5, 39, 2)

fitted = spec.fit(data, sampler=impulso.NUTSSampler(draws=5, tune=5, chains=1, cores=1, progressbar=False))
assert fitted.posterior_predictive(seed=0).posterior_predictive["obs"].shape == (1, 5, 39, 2)
print("PREDICTIVE_OK")

try:
    spec.prior_predictive(data, draws="five")
except BeartypeCallHintViolation:
    print("VIOLATION_CAUGHT")
else:
    raise AssertionError("beartype did not flag draws='five'")
"""


@pytest.fixture
def var_data_2v_exog(var_data_2v):
    """`var_data_2v` plus a single deterministic exogenous column."""
    T = var_data_2v.endog.shape[0]
    exog = np.linspace(-1.0, 1.0, T).reshape(T, 1)
    return VARData(
        endog=var_data_2v.endog,
        endog_names=list(var_data_2v.endog_names),
        exog=exog,
        exog_names=["x1"],
        index=var_data_2v.index,
    )


@pytest.fixture
def var_data_2v_correlated():
    """VAR(1) DGP whose reduced-form shocks are strongly cross-correlated.

    `var_data_2v`'s shocks are independent, so `L` and `L.T` imply almost
    the same covariance and a Cholesky-orientation bug would slip through
    the drift fence. Here `corr(u1, u2) ~ 0.83`.
    """
    rng = np.random.default_rng(11)
    T, n = 200, 2
    A = np.array([[0.5, 0.1], [0.0, 0.4]])
    L_true = np.array([[0.20, 0.0], [0.15, 0.10]])
    y = np.zeros((T, n))
    for t in range(1, T):
        y[t] = A @ y[t - 1] + L_true @ rng.standard_normal(n)
    return VARData(
        endog=y,
        endog_names=["y1", "y2"],
        index=pd.date_range("2000-01-01", periods=T, freq="QS"),
    )


@pytest.fixture
def var_data_2v_vol_shift():
    """`var_data_2v`'s DGP, but the shock scale steps from 0.1 to 0.4 halfway.

    `var_data_2v` is homoskedastic, so a stochastic-volatility fit has almost
    no per-t variation in Sigma_t to track. The replicate-spread correlation
    then sat near 0.47, around its 0.4 bar, and flipped with runner-level
    numerics. With a real volatility shift it sits near 0.96, while a pooled
    covariance still scores near 0.
    """
    rng = np.random.default_rng(42)
    T, n = 200, 2
    y = np.zeros((T, n))
    for t in range(1, T):
        scale = 0.1 if t < T // 2 else 0.4
        y[t] = 0.5 * y[t - 1] + rng.standard_normal(n) * scale
    return VARData(
        endog=y,
        endog_names=["y1", "y2"],
        index=pd.date_range("2000-01-01", periods=T, freq="QS"),
    )


@pytest.fixture
def fitted_2v(synthetic_idata_2v, var_data_2v):
    """FittedVAR over the synthetic 2-var posterior — no MCMC."""
    return FittedVAR(
        idata=synthetic_idata_2v,
        n_lags=1,
        data=var_data_2v,
        var_names=["y1", "y2"],
        volatility=Constant(),
    )


class TestPriorPredictive:
    """`VAR.prior_predictive` draws from the same graph `fit` samples."""

    def test_groups_and_variable(self, var_data_2v):
        idata = VAR(lags=1).prior_predictive(var_data_2v, draws=50, random_seed=0)

        assert {"prior", "prior_predictive", "observed_data"} <= _group_names(idata)
        assert "obs" in idata.prior_predictive
        assert "obs" in idata.observed_data
        # The latents are simulated too, so the prior itself is inspectable.
        assert {"intercept", "B", "sigma_sd"} <= set(idata.prior.data_vars)

    def test_shape_dims_and_coords(self, var_data_2v):
        idata = VAR(lags=1).prior_predictive(var_data_2v, draws=50, random_seed=0)

        obs = idata.prior_predictive["obs"]
        # PyMC's prior predictive is a single chain.
        assert obs.shape == (1, 50, 199, 2)
        assert obs.dims == ("chain", "draw", "time", "var")
        assert list(obs.coords["var"].values) == ["y1", "y2"]
        assert np.array_equal(
            pd.to_datetime(obs.coords["time"].values),
            var_data_2v.index[1:],
        )
        assert idata.observed_data["obs"].dims == ("time", "var")
        assert np.array_equal(idata.observed_data["obs"].values, var_data_2v.endog[1:])

    def test_random_seed_is_reproducible(self, var_data_2v):
        spec = VAR(lags=1)
        a = spec.prior_predictive(var_data_2v, draws=20, random_seed=0)
        b = spec.prior_predictive(var_data_2v, draws=20, random_seed=0)
        c = spec.prior_predictive(var_data_2v, draws=20, random_seed=1)

        assert np.array_equal(a.prior_predictive["obs"].values, b.prior_predictive["obs"].values)
        assert not np.array_equal(a.prior_predictive["obs"].values, c.prior_predictive["obs"].values)

    def test_lag_order_trims_the_time_axis(self, var_data_2v):
        idata = VAR(lags=3).prior_predictive(var_data_2v, draws=10, random_seed=0)

        assert idata.prior_predictive["obs"].shape[2] == 197

    def test_criterion_lags_resolve_like_fit(self, var_data_2v):
        idata = VAR(lags="bic").prior_predictive(var_data_2v, draws=10, random_seed=0)

        expected_lags = select_lag_order(var_data_2v, max_lags=12).bic
        assert idata.prior_predictive["obs"].shape[2] == 200 - expected_lags

    def test_exogenous_regressors_are_simulated(self, var_data_2v_exog):
        idata = VAR(lags=1).prior_predictive(var_data_2v_exog, draws=10, random_seed=0)

        assert "B_exog" in idata.prior
        assert idata.prior["B_exog"].shape == (1, 10, 2, 1)

    def test_b_exog_draws_use_the_scale_adaptive_prior(self, var_data_2v_exog):
        """The simulated `B_exog` spreads at `_exog_prior_sigma`, not at 1.

        `_build_pymc_model` owns the scaled exog prior, so the graph this
        method draws from is the graph `fit` samples. Were the scaling to
        live in `fit`, these draws would come out at unit scale and the
        check would describe a model nobody fitted.
        """
        idata = VAR(lags=1).prior_predictive(var_data_2v_exog, draws=4000, random_seed=0)

        expected = _exog_prior_sigma(
            ar1_residual_sd(var_data_2v_exog.endog),
            var_data_2v_exog.exog[1:],
            100.0,
        )
        got = idata.prior["B_exog"].values[0].std(axis=0, ddof=1)

        np.testing.assert_allclose(got, expected, rtol=0.1)
        # The old unit-scale prior is orders of magnitude away from this.
        assert np.all(expected > 10.0)

    def test_observed_series_falls_within_the_prior_band(self, var_data_2v):
        """Issue AC: the observed series must sit inside the 95% prior band.

        Quantiles, never mean +/- k*sd: the HalfCauchy scale prior has no
        finite moments, so a moment-based band is meaningless here.
        """
        idata = VAR(lags=1).prior_predictive(var_data_2v, draws=500, random_seed=0)

        draws = idata.prior_predictive["obs"].values[0]  # (draws, time, var)
        lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
        observed = var_data_2v.endog[1:]
        covered = (observed >= lower) & (observed <= upper)
        assert covered.mean() >= 0.9

    def test_plot_ppc_smoke(self, var_data_2v):
        """ArviZ's PPC plot must accept the group as returned (datetime time coord)."""
        idata = VAR(lags=1).prior_predictive(var_data_2v, draws=20, random_seed=0)

        if ARVIZ_V1:
            # ArviZ 1 renamed plot_ppc to plot_ppc_dist and reads the observed
            # series from `observed_data`, which the prior group does not pair
            # with, so point it at `prior_predictive` explicitly.
            plotted = az.plot_ppc_dist(idata, group="prior_predictive", num_samples=5)
        else:
            plotted = az.plot_ppc(idata, group="prior", num_pp_samples=5)
        assert plotted is not None


class TestPosteriorPredictive:
    """`FittedVAR.posterior_predictive` replicates the estimation sample."""

    def test_shape_dims_and_observed_data(self, fitted_2v, var_data_2v):
        ppc = fitted_2v.posterior_predictive(seed=0)

        obs = ppc.posterior_predictive["obs"]
        assert obs.shape == (2, 50, 199, 2)
        assert obs.dims == ("chain", "draw", "time", "var")
        assert list(obs.coords["var"].values) == ["y1", "y2"]
        assert np.array_equal(pd.to_datetime(obs.coords["time"].values), var_data_2v.index[1:])
        assert ppc.observed_data["obs"].dims == ("time", "var")
        assert np.array_equal(ppc.observed_data["obs"].values, var_data_2v.endog[1:])

    def test_named_dataframe_index_survives(self, synthetic_idata_2v, var_data_2v):
        """A `from_df` index named e.g. "date" must not hijack the time dim.

        xarray adopts a pandas Index's name as the coordinate's dimension,
        which used to clash with the explicit "time" dim and raise.
        """
        df = pd.DataFrame(var_data_2v.endog, columns=["y1", "y2"], index=var_data_2v.index.rename("date"))
        data = VARData.from_df(df, endog=["y1", "y2"])
        fitted = FittedVAR(
            idata=synthetic_idata_2v,
            n_lags=1,
            data=data,
            var_names=["y1", "y2"],
            volatility=Constant(),
        )

        ppc = fitted.posterior_predictive(seed=0)
        assert ppc.posterior_predictive["obs"].dims == ("chain", "draw", "time", "var")
        assert np.array_equal(pd.to_datetime(ppc.posterior_predictive["obs"].coords["time"].values), data.index[1:])

    def test_mean_mode_ties_the_residual_helpers(self, fitted_2v, var_data_2v):
        """Mean mode IS the conditional mean, so observed - mean IS the residual."""
        ppc = fitted_2v.posterior_predictive(simulate_innovations=False)

        posterior = fitted_2v.idata.posterior
        mu = fitted_values(posterior, var_data_2v, 1)
        assert np.array_equal(ppc.posterior_predictive["obs"].values, mu)

        implied = ppc.observed_data["obs"].values - ppc.posterior_predictive["obs"].values
        assert np.array_equal(implied, reduced_form_residuals(posterior, var_data_2v, 1))

    def test_mean_mode_consumes_no_randomness(self, fitted_2v):
        """Two unseeded mean-mode calls must agree exactly."""
        a = fitted_2v.posterior_predictive(simulate_innovations=False)
        b = fitted_2v.posterior_predictive(simulate_innovations=False)

        assert np.array_equal(
            a.posterior_predictive["obs"].values,
            b.posterior_predictive["obs"].values,
        )

    def test_seed_is_reproducible_and_accepts_a_generator(self, fitted_2v):
        a = fitted_2v.posterior_predictive(seed=0)
        b = fitted_2v.posterior_predictive(seed=0)
        c = fitted_2v.posterior_predictive(seed=1)
        g = fitted_2v.posterior_predictive(seed=np.random.default_rng(0))

        assert np.array_equal(a.posterior_predictive["obs"].values, b.posterior_predictive["obs"].values)
        assert not np.array_equal(a.posterior_predictive["obs"].values, c.posterior_predictive["obs"].values)
        assert np.array_equal(a.posterior_predictive["obs"].values, g.posterior_predictive["obs"].values)

    def test_innovations_carry_the_models_sigma(self, fitted_2v, var_data_2v):
        """Standardising by each draw's own L must leave white noise.

        This is the assertion that pins the deviation from the issue text:
        Sigma comes from the volatility seam (the model's own Sigma), not
        from an empirical residual covariance.
        """
        ppc = fitted_2v.posterior_predictive(seed=0)

        posterior = fitted_2v.idata.posterior
        mu = fitted_values(posterior, var_data_2v, 1)
        innovations = ppc.posterior_predictive["obs"].values - mu  # (C, D, T, n)
        L = posterior["L"].values  # (C, D, n, n)

        # eps = L^-1 @ innovation, solved per draw against the whole time block.
        eps = np.linalg.solve(
            L[:, :, np.newaxis, :, :],
            innovations[..., np.newaxis],
        )[..., 0]
        pooled = eps.reshape(-1, eps.shape[-1])  # (C*D*T, n)

        assert pooled.shape[0] == 2 * 50 * 199
        assert np.abs(pooled.mean(axis=0)).max() < 0.05
        assert np.allclose(np.cov(pooled, rowvar=False), np.eye(2), atol=0.06)

    def test_does_not_mutate_the_fit(self, fitted_2v):
        before = _group_names(fitted_2v.idata)
        ppc = fitted_2v.posterior_predictive(seed=0)

        assert _group_names(fitted_2v.idata) == before
        assert "posterior_predictive" not in before

        # The documented recipe for attaching it must work on both stacks.
        _merge_groups(fitted_2v.idata, ppc)
        assert "posterior_predictive" in _group_names(fitted_2v.idata)

    def test_exog_without_b_exog_raises(self, synthetic_idata_2v, var_data_2v_exog):
        fitted = FittedVAR(
            idata=synthetic_idata_2v,
            n_lags=1,
            data=var_data_2v_exog,
            var_names=["y1", "y2"],
            volatility=Constant(),
        )

        with pytest.raises(ValueError, match="B_exog"):
            fitted.posterior_predictive(seed=0)

    def test_conjugate_var_posterior_predictive(self, var_data_2v):
        """ConjugateVAR builds no PyMC graph, so NumPy parity is the point."""
        from impulso.conjugate import ConjugateVAR
        from impulso.priors import NIWPrior

        fitted = ConjugateVAR(lags=1, prior=NIWPrior(), draws=40, tune=40, seed=0).fit(var_data_2v)
        assert fitted.pymc_model is None

        ppc = fitted.posterior_predictive(seed=0)
        assert ppc.posterior_predictive["obs"].shape == (1, 40, 199, 2)
        assert np.isfinite(ppc.posterior_predictive["obs"].values).all()

    def test_student_t_replicates_have_heavy_tailed_innovations(self, var_data_2v):
        """Under StudentT(nu=5) the innovation variance is nu/(nu-2) = 5/3, as in `forecast`.

        Variance alone cannot tell a t(5) from a variance-matched Gaussian, so the
        tail mass is pinned too (issue #232). Kurtosis would not do: a t(5)
        sample kurtosis has infinite variance.
        """
        import xarray as xr

        from impulso._arviz_compat import make_idata
        from impulso.observation import StudentT

        c, d, n = 1, 400, 2
        posterior = xr.Dataset({
            "B": (("chain", "draw", "var", "coeff"), np.zeros((c, d, n, n))),
            "intercept": (("chain", "draw", "var"), np.zeros((c, d, n))),
            "L": (("chain", "draw", "var1", "var2"), np.broadcast_to(np.eye(n), (c, d, n, n)).copy()),
            "nu": (("chain", "draw"), np.full((c, d), 5.0)),
        })
        fitted = FittedVAR.from_posterior(make_idata(posterior=posterior), var_data_2v, 1, error_dist=StudentT(nu=5.0))
        replicates = fitted.posterior_predictive(seed=0).posterior_predictive["obs"].values
        assert replicates.var() == pytest.approx(5 / 3, rel=0.05)
        # P(|t_5| > 4) = 0.01032 (scipy.stats.t.sf); a Gaussian with variance 5/3 gives 0.00195.
        assert (np.abs(replicates) > 4.0).mean() == pytest.approx(0.01032, rel=0.15)

    def test_plot_ppc_smoke(self, fitted_2v):
        ppc = fitted_2v.posterior_predictive(seed=0)

        plotted = az.plot_ppc_dist(ppc, num_samples=5) if ARVIZ_V1 else az.plot_ppc(ppc, num_pp_samples=5)
        assert plotted is not None


class TestPredictiveRuntimeChecks:
    """Both methods must survive `impulso.enable_runtime_checks()`."""

    @pytest.mark.slow
    def test_beartype_resolves_the_predictive_annotations(self):
        result = subprocess.run(  # noqa: S603
            [sys.executable, "-c", _RUNTIME_CHECKS_SCRIPT],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        assert "PREDICTIVE_OK" in result.stdout, result.stdout
        assert "VIOLATION_CAUGHT" in result.stdout, result.stdout


class TestPredictiveAgainstPyMC:
    """The drift fence for ADR-0011: NumPy replicates must match the graph."""

    @pytest.mark.slow
    def test_matches_sample_posterior_predictive(self, var_data_2v_correlated):
        """Moment agreement with `pm.sample_posterior_predictive` on a real fit.

        Both routes reuse the same posterior draws, so the conditional
        means are identical by construction and only the innovation law
        can differ. The comparison is therefore stated on the innovations:
        per-(time, var) means in Monte Carlo standard-error units (a
        fixed atol would depend on the DGP's scale) plus the pooled
        innovation covariance, which a transposed or mis-scaled Cholesky
        breaks immediately.

        The fixture's shocks are strongly cross-correlated on purpose: with
        a near-diagonal Sigma, `L` and `L.T` produce nearly the same
        covariance, so the fence would not bite.
        """
        import pymc as pm

        from impulso.samplers import NUTSSampler

        data = var_data_2v_correlated
        draws = 400
        sampler = NUTSSampler(draws=draws, tune=400, chains=1, cores=1, random_seed=3, progressbar=False)
        fitted = VAR(lags=1).fit(data, sampler=sampler)

        ours = fitted.posterior_predictive(seed=0).posterior_predictive["obs"].values
        with fitted.pymc_model:
            theirs = (
                pm
                .sample_posterior_predictive(
                    fitted.idata,
                    random_seed=1,
                    progressbar=False,
                )
                .posterior_predictive["obs"]
                .values
            )

        assert ours.shape == theirs.shape

        mu = fitted_values(fitted.idata.posterior, data, 1)
        ours_innov = (ours - mu).reshape(-1, 2)
        theirs_innov = (theirs - mu).reshape(-1, 2)

        # Per-(time, var) means, normalised by the Monte Carlo standard
        # error of the difference (sigma * sqrt(2 / draws)). 398 cells, so
        # 5 sigma is a ~2e-4 false-failure budget.
        se = theirs_innov.std(axis=0) * np.sqrt(2.0 / draws)
        z = np.abs(ours.mean(axis=(0, 1)) - theirs.mean(axis=(0, 1))) / se
        assert z.max() < 5.0

        assert np.allclose(ours_innov.std(axis=0), theirs_innov.std(axis=0), rtol=0.05)
        theirs_cov = np.cov(theirs_innov, rowvar=False)
        assert np.allclose(
            np.cov(ours_innov, rowvar=False),
            theirs_cov,
            atol=0.05 * np.abs(theirs_cov).max(),
        )

        # Moments 1-2 are shape-blind: a variance-matched Student-t passes them
        # (issue #232). Standardise by each draw's own L so each pool is iid N(0, I)
        # under the null, then compare excess kurtosis and the full marginal.
        from scipy import stats

        L = fitted.idata.posterior["L"].values[:, :, np.newaxis]  # (C, D, 1, n, n)
        ours_eps = np.linalg.solve(L, (ours - mu)[..., np.newaxis])[..., 0].reshape(-1, 2)
        theirs_eps = np.linalg.solve(L, (theirs - mu)[..., np.newaxis])[..., 0].reshape(-1, 2)

        # Excess kurtosis of N iid normals has SE sqrt(24 / N); the difference of two
        # pools has SE sqrt(48 / N). 6 SE + 0.02 slack is ~0.17 at N = 79,600, against
        # ~1.9 for a t(7) pool. The KS p-value is uniform under the null.
        kurt_tol = 6.0 * np.sqrt(48.0 / ours_eps.shape[0]) + 0.02
        for i in range(2):
            ours_k = stats.kurtosis(ours_eps[:, i], bias=False)
            theirs_k = stats.kurtosis(theirs_eps[:, i], bias=False)
            assert abs(ours_k - theirs_k) < kurt_tol, f"excess kurtosis {ours_k:.4f} vs {theirs_k:.4f}"
            assert stats.ks_2samp(ours_eps[:, i], theirs_eps[:, i]).pvalue > 1e-6

    @pytest.mark.slow
    def test_observed_falls_within_the_posterior_band(self, var_data_2v):
        from impulso.samplers import NUTSSampler

        sampler = NUTSSampler(draws=200, tune=200, chains=1, cores=1, random_seed=3, progressbar=False)
        fitted = VAR(lags=1).fit(var_data_2v, sampler=sampler)

        draws = fitted.posterior_predictive(seed=0).posterior_predictive["obs"].values
        flat = draws.reshape(-1, *draws.shape[2:])  # (chain*draw, time, var)
        lower, upper = np.quantile(flat, [0.025, 0.975], axis=0)
        observed = var_data_2v.endog[1:]
        covered = (observed >= lower) & (observed <= upper)
        assert covered.mean() >= 0.85

    @pytest.mark.slow
    def test_stochastic_volatility_innovations_vary_with_t(self, var_data_2v_vol_shift):
        """Under SV the replicate spread must track the model's own Sigma_t.

        This is the assertion behind the volatility-seam deviation: the
        innovations come from `cholesky_path` (per-t), so their spread
        follows Sigma_t. A single pooled residual covariance — or
        `cholesky_at` — would give a flat spread across t.
        """
        from impulso.samplers import NUTSSampler
        from impulso.sv.spec import StochasticVolatility

        sampler = NUTSSampler(
            draws=30, tune=30, chains=1, cores=1, random_seed=0, progressbar=False, nuts_sampler="pymc"
        )
        fitted = VAR(lags=1, volatility=StochasticVolatility()).fit(var_data_2v_vol_shift, sampler=sampler)

        ppc = fitted.posterior_predictive(seed=0).posterior_predictive["obs"].values
        assert np.isfinite(ppc).all()

        posterior = fitted.idata.posterior
        T = var_data_2v_vol_shift.endog.shape[0] - 1
        mu = fitted_values(posterior, var_data_2v_vol_shift, 1)
        empirical_sd = (ppc - mu).std(axis=(0, 1))  # (T, n)

        L_path = fitted.volatility.cholesky_path(posterior, T=T)  # (C, D, T, n, n)
        model_sd = np.sqrt((L_path**2).sum(axis=-1)).mean(axis=(0, 1))  # (T, n)

        # Not flat across t ...
        assert empirical_sd.max() / empirical_sd.min() > 1.5
        # ... and varying in step with the model's own per-t scale.
        for i in range(2):
            corr = np.corrcoef(empirical_sd[:, i], model_sd[:, i])[0, 1]
            assert corr > 0.4
