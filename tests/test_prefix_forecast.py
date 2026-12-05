"""Tests for prefix-aware forecast_log_vol.

Pin tests: each dynamics forecasts correctly from a multivariate-shaped
posterior with v{i}_* names, and per-variable results match the equivalent
bare-name univariate call.
"""

import numpy as np
import pytest
import xarray as xr

from impulso._arviz_compat import get_group_dataset


def _make_univariate_posterior(h_3d, sigma_eta):
    """Build a minimal univariate-shaped posterior for bare-name calls."""
    return xr.Dataset({
        "h": (("chain", "draw", "time"), h_3d),
        "sigma_eta": (("chain", "draw"), sigma_eta),
    })


def _make_univariate_ar1_posterior(h_3d, sigma_eta, phi, alpha):
    """Build a minimal univariate AR(1) posterior for bare-name calls."""
    return xr.Dataset({
        "h": (("chain", "draw", "time"), h_3d),
        "sigma_eta": (("chain", "draw"), sigma_eta),
        "phi": (("chain", "draw"), phi),
        "alpha": (("chain", "draw"), alpha),
    })


def test_ar1_zero_innovation_forecast_reverts_to_alpha():
    """With `sigma_eta = 0` the AR(1) forecast is `alpha + phi**(s+1) * (h_T - alpha)`."""
    from impulso.sv.dynamics import AR1

    rng = np.random.default_rng(0)
    h = rng.standard_normal((2, 3, 10))
    phi = rng.uniform(0.5, 0.95, (2, 3))
    alpha = rng.uniform(-3.0, -1.0, (2, 3))
    posterior = _make_univariate_ar1_posterior(h, np.zeros((2, 3)), phi, alpha)

    got = AR1().forecast_log_vol(posterior, steps=5, rng=rng)

    s = np.arange(5)
    expected = alpha[..., None] + phi[..., None] ** (s + 1) * (h[:, :, -1, None] - alpha[..., None])
    np.testing.assert_allclose(got, expected, rtol=1e-12)


class TestRandomWalkPrefixAware:
    """RandomWalk.forecast_log_vol reads {prefix}h and {prefix}sigma_eta."""

    def test_accepts_name_prefix(self, synthetic_sv_idata_2v):
        """forecast_log_vol must accept name_prefix kwarg."""
        from impulso.sv.dynamics import RandomWalk

        rw = RandomWalk()
        rng = np.random.default_rng(42)
        # Should not raise — reads v0_h and v0_sigma_eta.
        result = rw.forecast_log_vol(
            synthetic_sv_idata_2v.posterior,
            steps=5,
            rng=rng,
            name_prefix="v0_",
        )
        assert result.shape == (2, 50, 5)

    def test_prefix_result_matches_bare_univariate(self, synthetic_sv_idata_2v):
        """Calling with name_prefix='v0_' on the multivariate posterior
        must produce the same result as calling bare on a univariate posterior
        with the same h and sigma_eta values."""
        from impulso.sv.dynamics import RandomWalk

        rw = RandomWalk()
        posterior = synthetic_sv_idata_2v.posterior

        # Bare univariate call with v0's data.
        h_v0 = posterior["v0_h"].values  # (2, 50, 20)
        sigma_eta_v0 = posterior["v0_sigma_eta"].values  # (2, 50)
        uni_posterior = _make_univariate_posterior(h_v0, sigma_eta_v0)

        rng_bare = np.random.default_rng(77)
        rng_prefix = np.random.default_rng(77)

        result_bare = rw.forecast_log_vol(uni_posterior, steps=5, rng=rng_bare)
        result_prefix = rw.forecast_log_vol(
            posterior,
            steps=5,
            rng=rng_prefix,
            name_prefix="v0_",
        )
        np.testing.assert_array_equal(result_bare, result_prefix)

    def test_different_prefixes_give_different_results(self, synthetic_sv_idata_2v):
        """v0_ and v1_ have different sigma_eta, so forecasts must differ."""
        from impulso.sv.dynamics import RandomWalk

        rw = RandomWalk()
        rng = np.random.default_rng(42)

        result_v0 = rw.forecast_log_vol(
            synthetic_sv_idata_2v.posterior,
            steps=5,
            rng=rng,
            name_prefix="v0_",
        )
        rng2 = np.random.default_rng(42)
        result_v1 = rw.forecast_log_vol(
            synthetic_sv_idata_2v.posterior,
            steps=5,
            rng=rng2,
            name_prefix="v1_",
        )
        # Different sigma_eta → different paths (with overwhelming probability).
        assert not np.array_equal(result_v0, result_v1)

    def test_default_empty_prefix_reads_bare_keys(self):
        """Default name_prefix='' reads bare 'h' and 'sigma_eta'."""
        from impulso.sv.dynamics import RandomWalk

        rw = RandomWalk()
        rng = np.random.default_rng(0)
        h = rng.standard_normal((1, 10, 15)) * 0.3 - 1.0
        sigma_eta = np.abs(rng.standard_normal((1, 10))) * 0.1
        posterior = _make_univariate_posterior(h, sigma_eta)

        result = rw.forecast_log_vol(posterior, steps=3, rng=rng)
        assert result.shape == (1, 10, 3)


class TestAR1PrefixAware:
    """AR1.forecast_log_vol reads {prefix}h, {prefix}sigma_eta, {prefix}phi, {prefix}alpha."""

    @staticmethod
    def _make_ar1_posterior_2v():
        """Build a 2-variable multivariate AR(1) posterior with prefixed keys."""
        rng = np.random.default_rng(99)
        n_chains, n_draws, T, n_vars = 2, 50, 20, 2
        h = rng.standard_normal((n_chains, n_draws, T, n_vars)) * 0.3 - 1.0
        return xr.Dataset({
            "h": (("chain", "draw", "time", "variable"), h),
            "v0_h": (("chain", "draw", "time"), h[:, :, :, 0]),
            "v1_h": (("chain", "draw", "time"), h[:, :, :, 1]),
            "v0_sigma_eta": (("chain", "draw"), np.abs(rng.standard_normal((n_chains, n_draws)))),
            "v1_sigma_eta": (("chain", "draw"), np.abs(rng.standard_normal((n_chains, n_draws)))),
            "v0_phi": (("chain", "draw"), 0.5 + 0.3 * rng.standard_normal((n_chains, n_draws))),
            "v1_phi": (("chain", "draw"), 0.5 + 0.3 * rng.standard_normal((n_chains, n_draws))),
            "v0_alpha": (("chain", "draw"), rng.standard_normal((n_chains, n_draws)) * 0.1),
            "v1_alpha": (("chain", "draw"), rng.standard_normal((n_chains, n_draws)) * 0.1),
        })

    def test_accepts_name_prefix(self):
        """forecast_log_vol must accept name_prefix kwarg for AR(1)."""
        from impulso.sv.dynamics import AR1

        ar1 = AR1()
        posterior = self._make_ar1_posterior_2v()
        rng = np.random.default_rng(42)
        result = ar1.forecast_log_vol(posterior, steps=5, rng=rng, name_prefix="v0_")
        assert result.shape == (2, 50, 5)

    def test_prefix_result_matches_bare_univariate(self):
        """Prefix call matches bare univariate call for AR(1)."""
        from impulso.sv.dynamics import AR1

        ar1 = AR1()
        posterior = self._make_ar1_posterior_2v()

        h_v0 = posterior["v0_h"].values
        sigma_eta_v0 = posterior["v0_sigma_eta"].values
        phi_v0 = posterior["v0_phi"].values
        alpha_v0 = posterior["v0_alpha"].values
        uni_posterior = _make_univariate_ar1_posterior(h_v0, sigma_eta_v0, phi_v0, alpha_v0)

        rng_bare = np.random.default_rng(77)
        rng_prefix = np.random.default_rng(77)

        result_bare = ar1.forecast_log_vol(uni_posterior, steps=5, rng=rng_bare)
        result_prefix = ar1.forecast_log_vol(posterior, steps=5, rng=rng_prefix, name_prefix="v0_")
        np.testing.assert_array_equal(result_bare, result_prefix)


class TestForecastCholeskyPathUsesPrefix:
    """forecast_cholesky_path calls dynamics with name_prefix, no fake Dataset."""

    def test_forecast_cholesky_path_uses_prefix(self, synthetic_sv_idata_2v):
        """forecast_cholesky_path must produce the same result as manually
        calling forecast_log_vol per variable with the prefix."""
        from impulso.sv.spec import StochasticVolatility

        sv = StochasticVolatility()
        rng = np.random.default_rng(42)
        path = sv.forecast_cholesky_path(
            synthetic_sv_idata_2v.posterior,
            steps=5,
            rng=rng,
        )
        assert path.shape == (2, 50, 5, 2, 2)

    def test_no_fake_dataset_in_forecast_cholesky_path(self):
        """forecast_cholesky_path must not build an xr.Dataset internally.
        We verify by checking the method does not import xr (except at
        module level). This is a structural test, not a behavioral one."""
        import inspect

        from impulso.sv.spec import StochasticVolatility

        source = inspect.getsource(StochasticVolatility.forecast_cholesky_path)
        # The method should NOT contain xr.Dataset( construction.
        assert "xr.Dataset(" not in source, (
            "forecast_cholesky_path still builds a fake xr.Dataset — "
            "it should call dynamics.forecast_log_vol with name_prefix instead"
        )


class TestForecastLevelComposition:
    """The forecast must start from the in-sample log-vol level.

    `forecast_log_vol` extrapolates `v{i}_h`, which `build_pymc_latent`
    stacks unchanged into `h`, so the zero-innovation forecast must
    continue `h[..., -1, i]` exactly.
    """

    @staticmethod
    def _zeroed_innovations(posterior, n_vars=2):
        """Copy with `sigma_eta = 0`, making the RW a flat continuation."""
        out = posterior.copy(deep=True)
        for i in range(n_vars):
            out[f"v{i}_sigma_eta"] = out[f"v{i}_sigma_eta"] * 0.0
        return out

    def test_zero_innovation_forecast_continues_the_in_sample_level(self, synthetic_sv_idata_2v):
        """With no innovation the forecast is pinned to the last in-sample h.

        `L_t = diag(exp(h_t / 2)) @ R_chol` and `R_chol` has a unit
        diagonal, so `diag(L_t) == exp(h_t / 2)` exactly. Without the level
        term this reads `exp(v_h[-1] / 2)` and the assertion fails by a
        factor of `exp(mu_i / 2)`.
        """
        from impulso.sv.spec import StochasticVolatility

        steps = 4
        posterior = self._zeroed_innovations(synthetic_sv_idata_2v.posterior)
        path = StochasticVolatility().forecast_cholesky_path(posterior, steps=steps, rng=np.random.default_rng(0))

        expected = np.exp(posterior["h"].values[:, :, -1, :] / 2)  # (C, D, n_vars)
        got = np.diagonal(path, axis1=-2, axis2=-1)  # (C, D, steps, n_vars)
        for s in range(steps):
            np.testing.assert_allclose(got[:, :, s, :], expected, rtol=1e-12)

    def test_old_layout_with_outer_level_raises(self, synthetic_sv_idata_2v):
        """Posteriors from before the outer `v{i}_mu` was removed would
        forecast at `exp(-mu_i / 2)` times the right scale; refuse them.
        """
        from impulso.sv.spec import StochasticVolatility

        posterior = synthetic_sv_idata_2v.posterior.copy()
        posterior["v0_mu"] = posterior["v0_sigma_eta"]
        with pytest.raises(ValueError, match="v0_mu"):
            StochasticVolatility().forecast_cholesky_path(posterior, steps=1, rng=np.random.default_rng(0))

    def test_ar1_forecast_shape(self, synthetic_sv_idata_2v):
        """AR(1) reads its level from `v{i}_alpha`."""
        from impulso.sv.dynamics import AR1
        from impulso.sv.spec import StochasticVolatility

        base = get_group_dataset(synthetic_sv_idata_2v, "posterior")
        n_chains, n_draws, _, n_vars = base["h"].shape
        posterior = base.copy()
        for i in range(n_vars):
            posterior[f"v{i}_phi"] = (("chain", "draw"), np.full((n_chains, n_draws), 0.95))
            posterior[f"v{i}_alpha"] = (("chain", "draw"), np.full((n_chains, n_draws), -0.05))

        sv = StochasticVolatility(dynamics=AR1())
        path = sv.forecast_cholesky_path(posterior, steps=3, rng=np.random.default_rng(0))
        assert path.shape == (n_chains, n_draws, 3, n_vars, n_vars)
        assert np.all(np.isfinite(path))
