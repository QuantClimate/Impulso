"""Focused mathematical verification of the Durbin-Koopman simulation smoother.

Tests verify:
1. Exact agreement of `kalman_smoother_mean` against brute-force stacked
   joint-Gaussian conditioning `E[Y | Z] = mu_Y + Cov(Y, Z) Cov(Z, Z)^{-1} (Z - mu_Z)`.
2. Exact distributional correctness of `durbin_koopman_draw` (Monte Carlo mean
   and covariance converge to the exact analytical Gaussian conditional).
3. Exact pathwise constraint satisfaction for point observations, quarterly
   averages, quarterly sums, and Mariano-Murasawa growth weights.
4. Edge cases: ragged edges, early aggregated observations at t = 0, and
   redundant observations.
"""

from __future__ import annotations

import numpy as np
import pytest

from impulso._simulation_smoother import (
    ObservationStep,
    _filter_step,
    build_observation_schedule,
    durbin_koopman_draw,
    kalman_smoother_mean,
    unpack_latent_path,
)


def _exact_joint_gaussian_posterior(
    intercept: np.ndarray,
    B_lags: np.ndarray,
    Sigma: np.ndarray,
    a_init: np.ndarray,
    P_init: np.ndarray,
    schedule,
) -> tuple[np.ndarray, np.ndarray]:
    """Brute-force exact conditional mean & covariance of Y (flattened) given Z.

    Builds the full joint Gaussian over all states `S = [s_{p-1}, s_p, ..., s_{T-1}]`
    and applies textbook multivariate normal conditioning. Only practical for
    small T, making it an ideal independent oracle for the O(T) smoother.
    """
    n = schedule.n_vars
    p = schedule.n_lags
    r = schedule.state_horizon
    k = n * r
    n_steps = len(schedule.steps)

    # Full companion matrix F (k x k) and d (k,)
    F = np.zeros((k, k))
    F[:n, : n * p] = B_lags
    if k > n:
        F[n:, :-n] = np.eye(k - n)
    d = np.zeros(k)
    d[:n] = intercept
    Q = np.zeros((k, k))
    Q[:n, :n] = Sigma

    # Joint distribution of stacked states S of length (n_steps + 1) * k
    m_total = (n_steps + 1) * k
    mu_s = np.zeros(m_total)
    cov_s = np.zeros((m_total, m_total))

    mu_s[:k] = a_init
    cov_s[:k, :k] = P_init
    for idx in range(1, n_steps + 1):
        sl_prev = slice((idx - 1) * k, idx * k)
        sl_curr = slice(idx * k, (idx + 1) * k)
        mu_s[sl_curr] = d + F @ mu_s[sl_prev]
        # Cross-covariances with all earlier blocks
        for j in range(idx):
            sl_j = slice(j * k, (j + 1) * k)
            c = F @ cov_s[sl_prev, sl_j]
            cov_s[sl_curr, sl_j] = c
            cov_s[sl_j, sl_curr] = c.T
        cov_s[sl_curr, sl_curr] = F @ cov_s[sl_prev, sl_prev] @ F.T + Q

    # Linear map M_y extracting flattened Y (T * n) from S
    T = schedule.n_obs_total
    M_y = np.zeros((T * n, m_total))
    for t in range(p):
        lag = p - 1 - t
        M_y[t * n : (t + 1) * n, lag * n : (lag + 1) * n] = np.eye(n)
    for idx in range(n_steps):
        t = p + idx
        M_y[t * n : (t + 1) * n, (idx + 1) * k : (idx + 1) * k + n] = np.eye(n)

    # Stacked observation matrix H_all and vector z_all
    H_blocks = []
    z_blocks = []
    all_steps = [schedule.init_step, *schedule.steps]
    for idx, step in enumerate(all_steps):
        if step.z.size == 0:
            continue
        row_block = np.zeros((step.z.size, m_total))
        row_block[:, idx * k : (idx + 1) * k] = step.H
        H_blocks.append(row_block)
        z_blocks.append(step.z)

    H_all = np.vstack(H_blocks)
    z_all = np.concatenate(z_blocks)

    mu_y = M_y @ mu_s
    mu_z = H_all @ mu_s
    cov_yy = M_y @ cov_s @ M_y.T
    cov_yz = M_y @ cov_s @ H_all.T
    cov_zz = H_all @ cov_s @ H_all.T

    gain = np.linalg.solve(cov_zz, cov_yz.T).T
    post_mean = mu_y + gain @ (z_all - mu_z)
    post_cov = cov_yy - gain @ cov_yz.T
    return post_mean.reshape(T, n), 0.5 * (post_cov + post_cov.T)


def _toy_system():
    """Small 2-variable VAR(2) with mixed frequency (quarterly average) and ragged edge."""
    intercept = np.array([0.1, -0.05])
    A1 = np.array([[0.55, 0.15], [-0.10, 0.60]])
    A2 = np.array([[0.10, -0.05], [0.08, 0.05]])
    B_lags = np.hstack([A1, A2])
    L_sigma = np.array([[0.4, 0.0], [0.15, 0.35]])
    Sigma = L_sigma @ L_sigma.T

    # T = 10 periods: var 0 monthly with 1 internal gap (t=4), var 1 quarterly average
    # observed at t=2, 5, 8 (leaving t=9 as a ragged-edge nowcast date).
    endog = np.full((10, 2), np.nan)
    endog[:, 0] = [0.2, 0.5, 0.4, 0.8, np.nan, 0.6, 0.3, -0.1, 0.2, 0.4]
    endog[2, 1] = 0.35
    endog[5, 1] = -0.20
    endog[8, 1] = 0.10

    weights = (np.array([1.0]), np.array([1 / 3, 1 / 3, 1 / 3]))
    schedule = build_observation_schedule(endog, weights, n_lags=2)
    a_init = np.zeros(schedule.state_dim)
    P_init = np.eye(schedule.state_dim) * 4.0
    return intercept, B_lags, L_sigma, Sigma, a_init, P_init, endog, schedule


class TestKalmanAndDurbinKoopmanSmoother:
    def test_smoother_mean_matches_exact_gaussian_oracle(self):
        intercept, B_lags, _, Sigma, a_init, P_init, _, schedule = _toy_system()

        s_init_hat, s_steps_hat = kalman_smoother_mean(intercept, B_lags, Sigma, a_init, P_init, schedule)
        y_smooth = unpack_latent_path(s_init_hat, s_steps_hat, n_vars=2, n_lags=2)

        oracle_mean, _ = _exact_joint_gaussian_posterior(intercept, B_lags, Sigma, a_init, P_init, schedule)
        np.testing.assert_allclose(y_smooth, oracle_mean, atol=1e-11, rtol=1e-11)

    def test_durbin_koopman_draws_match_exact_posterior_moments(self):
        intercept, B_lags, L_sigma, Sigma, a_init, P_init, _, schedule = _toy_system()
        oracle_mean, oracle_cov = _exact_joint_gaussian_posterior(intercept, B_lags, Sigma, a_init, P_init, schedule)

        rng = np.random.default_rng(123)
        n_draws = 4000
        draws = np.empty((n_draws, 10, 2))
        for i in range(n_draws):
            draws[i] = durbin_koopman_draw(intercept, B_lags, L_sigma, a_init, P_init, schedule, rng)

        mc_mean = draws.mean(axis=0)
        flat = draws.reshape(n_draws, -1)
        mc_cov = np.cov(flat, rowvar=False)

        np.testing.assert_allclose(mc_mean, oracle_mean, atol=0.03)
        np.testing.assert_allclose(mc_cov, oracle_cov, atol=0.03)

    @pytest.mark.parametrize(
        ("weights_v1", "obs_dates"),
        [
            (np.array([1 / 3, 1 / 3, 1 / 3]), [2, 5, 8]),
            (np.array([1.0, 1.0, 1.0]), [2, 5, 8]),
            (np.array([1 / 3, 2 / 3, 1.0, 2 / 3, 1 / 3]), [4, 7]),
        ],
    )
    def test_draws_satisfy_aggregation_constraints_identically(self, weights_v1, obs_dates):
        intercept, B_lags, L_sigma, _, _, _, _, _ = _toy_system()
        endog = np.full((10, 2), np.nan)
        endog[:, 0] = [0.2, 0.5, 0.4, 0.8, np.nan, 0.6, 0.3, -0.1, 0.2, 0.4]
        for idx, t in enumerate(obs_dates):
            endog[t, 1] = 0.25 * (idx - 0.5)

        weights = (np.array([1.0]), weights_v1)
        schedule = build_observation_schedule(endog, weights, n_lags=2)
        a_init = np.zeros(schedule.state_dim)
        P_init = np.eye(schedule.state_dim) * 4.0

        rng = np.random.default_rng(7)
        y_star = durbin_koopman_draw(intercept, B_lags, L_sigma, a_init, P_init, schedule, rng)

        # Observed point values on var 0 hold identically.
        obs_v0 = np.isfinite(endog[:, 0])
        np.testing.assert_allclose(y_star[obs_v0, 0], endog[obs_v0, 0], atol=1e-10)

        # Linear temporal aggregation holds identically at every observed date of var 1.
        m = len(weights_v1)
        for t in obs_dates:
            implied = sum(weights_v1[ell] * y_star[t - ell, 1] for ell in range(m))
            np.testing.assert_allclose(implied, endog[t, 1], atol=1e-10)

    def test_early_aggregated_observation_expands_state_horizon(self):
        """An aggregated observation at t=0 requires pre-sample lags inside s_{p-1}."""
        endog = np.full((8, 2), np.nan)
        endog[:, 0] = np.linspace(0.0, 1.0, 8)
        endog[0, 1] = 0.5
        endog[3, 1] = -0.2
        endog[6, 1] = 0.1

        weights = (np.array([1.0]), np.array([1 / 3, 1 / 3, 1 / 3]))
        schedule = build_observation_schedule(endog, weights, n_lags=2)
        # At t=0 with p=2 and m=3: lag = (2-1-0) + 2 = 3 -> state_horizon = 4
        assert schedule.state_horizon == 4

        intercept = np.zeros(2)
        B_lags = np.array([[0.4, 0.0, 0.1, 0.0], [0.0, 0.4, 0.0, 0.1]])
        L_sigma = np.eye(2) * 0.2
        a_init = np.zeros(schedule.state_dim)
        P_init = np.eye(schedule.state_dim) * 4.0

        y_star = durbin_koopman_draw(intercept, B_lags, L_sigma, a_init, P_init, schedule, np.random.default_rng(0))
        assert y_star.shape == (8, 2)
        assert np.all(np.isfinite(y_star))
        np.testing.assert_allclose(y_star[:, 0], endog[:, 0], atol=1e-10)
        np.testing.assert_allclose(y_star[1:4, 1].mean(), endog[3, 1], atol=1e-10)
        np.testing.assert_allclose(y_star[4:7, 1].mean(), endog[6, 1], atol=1e-10)

    def test_small_scale_series_are_not_silently_dropped(self):
        """Series with variance well below 1e-12 still pin exact observations."""
        scale = 1e-8
        intercept, B_lags, L_sigma, _, a_init, P_init, endog, _ = _toy_system()
        endog_tiny = endog * scale
        weights = (np.array([1.0]), np.array([1 / 3, 1 / 3, 1 / 3]))
        schedule_tiny = build_observation_schedule(endog_tiny, weights, n_lags=2)

        y_star = durbin_koopman_draw(
            intercept * scale,
            B_lags,
            L_sigma * scale,
            a_init * scale,
            P_init * (scale**2),
            schedule_tiny,
            np.random.default_rng(11),
        )
        obs_v0 = np.isfinite(endog_tiny[:, 0])
        np.testing.assert_allclose(y_star[obs_v0, 0], endog_tiny[obs_v0, 0], rtol=1e-9, atol=0.0)
        for t in (2, 5, 8):
            np.testing.assert_allclose(y_star[t - 2 : t + 1, 1].mean(), endog_tiny[t, 1], rtol=1e-9, atol=0.0)

    def test_mixed_unit_panel_preserves_small_scale_variable(self):
        """A huge-unit variable (1e8) alongside a tiny-unit variable (1e-6) pins both."""
        intercept, B_lags, L_sigma, _, a_init, P_init, endog, _ = _toy_system()
        scales = np.array([1e8, 1e-6])
        D = np.diag(scales)
        D_inv = np.diag(1.0 / scales)
        A1_s = D @ B_lags[:, :2] @ D_inv
        A2_s = D @ B_lags[:, 2:] @ D_inv
        B_scaled = np.hstack([A1_s, A2_s])
        L_scaled = D @ L_sigma
        endog_scaled = endog * scales[None, :]
        weights = (np.array([1.0]), np.array([1 / 3, 1 / 3, 1 / 3]))
        schedule_s = build_observation_schedule(endog_scaled, weights, n_lags=2)
        state_scales = np.tile(scales, schedule_s.state_horizon)
        a_scaled = a_init * state_scales
        P_scaled = (P_init * state_scales[:, None]) * state_scales[None, :]

        y_star = durbin_koopman_draw(
            intercept * scales,
            B_scaled,
            L_scaled,
            a_scaled,
            P_scaled,
            schedule_s,
            np.random.default_rng(17),
        )
        obs_v0 = np.isfinite(endog_scaled[:, 0])
        np.testing.assert_allclose(y_star[obs_v0, 0], endog_scaled[obs_v0, 0], rtol=1e-9, atol=0.0)
        for t in (2, 5, 8):
            np.testing.assert_allclose(y_star[t - 2 : t + 1, 1].mean(), endog_scaled[t, 1], rtol=1e-9, atol=0.0)

    def test_filter_step_skips_redundant_zero_variance_observations(self):
        """Duplicate unit and weighted rows have zero residual variance and are skipped safely."""
        a = np.zeros(2, dtype=np.float64)
        P = np.eye(2, dtype=np.float64)
        # Row 0 pins x_0 = 1.5; row 1 duplicates x_0 (f == 0).
        # Row 2 pins (x_0 + x_1)/2 = 2.0; row 3 duplicates it (f == 0).
        H = np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.5, 0.5],
                [0.5, 0.5],
            ],
            dtype=np.float64,
        )
        z = np.array([1.5, 1.5, 2.0, 2.0], dtype=np.float64)
        step = ObservationStep(H=H, z=z, unit_cols=np.array([0, 0, -1, -1], dtype=np.intp))

        a_out, P_out, recs = _filter_step(a, P, step)
        assert len(recs) == 2  # both redundant rows skipped
        np.testing.assert_allclose(a_out, [1.5, 2.5], atol=1e-12)
        np.testing.assert_allclose(P_out, np.zeros((2, 2)), atol=1e-12)

    def test_schedule_rejects_short_sample_and_weight_mismatch(self):
        endog = np.ones((2, 2))
        with pytest.raises(ValueError, match="must exceed n_lags"):
            build_observation_schedule(endog, (np.array([1.0]), np.array([1.0])), n_lags=2)
        with pytest.raises(ValueError, match="weight vectors"):
            build_observation_schedule(np.ones((5, 2)), (np.array([1.0]),), n_lags=1)
