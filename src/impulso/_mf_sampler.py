"""Blocked Gibbs sampler for mixed-frequency and ragged-edge conjugate BVARs.

Implements the Schorfheide & Song (2015) state-space Gibbs sampler paired with
Impulso's conjugate Normal-Inverse-Wishart engine (`_conjugate`) and exact
Durbin-Koopman simulation smoother (`_simulation_smoother`):

    1. **State block**: Draw the full base-frequency latent panel
       `Y* ~ p(Y | Z_obs, B, Sigma)` using the Durbin-Koopman simulation
       smoother on the companion state-space form. Every observed point value
       and linear temporal-aggregation constraint holds identically on `Y*`.
    2. **Hyperparameter block** (when `prior.select` is True): Update the
       Minnesota tightness `lambda_` via a collapsed Metropolis-within-Gibbs
       step targeting `p(Y* | lambda_) p(lambda_)` using the closed-form
       Giannone-Lenza-Primiceri marginal likelihood.
    3. **Parameter block**: Conditional on `(Y*, lambda_)`, draw
       `(B_full, Sigma, L)` directly from the closed-form conjugate NIW
       posterior (`niw_posterior` + `draw_niw`).

Pure NumPy/SciPy; no PyMC.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import gamma as _gamma

from impulso._conjugate import (
    ar1_residual_sd,
    draw_niw,
    log_marginal_likelihood,
    niw_posterior,
    split_intercept,
)
from impulso._conjugate_sampler import _design, _gamma_shape_scale
from impulso._simulation_smoother import build_observation_schedule, durbin_koopman_draw
from impulso.priors import NIWPrior

_MAX_EXPLOSIVE_RETRIES: int = 10


def _initial_path_and_scale(
    endog: np.ndarray,
    weights_per_var: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build initial base-frequency path, fixed Minnesota scale, and empirical variance.

    For each variable, observed (finite) entries are divided by `sum(w)` when
    nonzero so aggregated flows (e.g. quarterly sums or Mariano-Murasawa
    differences) sit on the base-frequency scale. The fixed Minnesota scale
    `sigma` is computed from the *observed* rescaled entries directly (never
    from linearly interpolated points, which would artificially depress AR(1)
    residual variance on low-frequency series).

    Args:
        endog: Observed panel of shape `(T, n)` with `NaN` for missing values.
        weights_per_var: Tuple of `n` aggregation weight arrays.

    Returns:
        Tuple `(y_init_guess, sigma, emp_var)` where `y_init_guess` has shape
        `(T, n)` (finite everywhere), `sigma` has shape `(n,)` (strictly
        positive AR(1) residual scales), and `emp_var` has shape `(n,)`
        (empirical base-frequency variance for the initial state prior).
    """
    n_obs, n_vars = endog.shape
    t_grid = np.arange(n_obs, dtype=np.float64)
    y_guess = np.empty((n_obs, n_vars), dtype=np.float64)
    sigma = np.empty(n_vars, dtype=np.float64)
    emp_var = np.empty(n_vars, dtype=np.float64)

    for j in range(n_vars):
        col = endog[:, j]
        obs_idx = np.flatnonzero(np.isfinite(col))
        obs_vals = col[obs_idx]
        w_sum = float(np.sum(weights_per_var[j]))
        scaled = obs_vals / w_sum if abs(w_sum) > 1e-12 else obs_vals.copy()

        # Linearly interpolate internal gaps and hold boundary values flat.
        y_guess[:, j] = np.interp(t_grid, obs_idx.astype(np.float64), scaled)

        var_j = float(np.var(scaled, ddof=1)) if scaled.size > 1 else float(np.var(scaled))
        sd_j = float(ar1_residual_sd(scaled[:, None])[0]) if scaled.size >= 4 else float(np.sqrt(max(var_j, 0.0)))
        tiny = float(np.finfo(np.float64).tiny)
        if not np.isfinite(sd_j) or sd_j <= 0.0:
            sd_j = float(np.sqrt(max(var_j, tiny)))

        sigma[j] = sd_j
        emp_var[j] = max(var_j, sd_j * sd_j, tiny)

    return y_guess, sigma, emp_var


def _initial_state_prior(
    y_guess: np.ndarray,
    emp_var: np.ndarray,
    n_lags: int,
    state_horizon: int,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct the weakly informative proper Gaussian prior on `s_{p-1}`.

    `s_{p-1} = [y_{p-1}', y_{p-2}', ..., y_{p - r}']'` is centred on the
    initial guess (with pre-sample lags padded by `y_guess[0]`) and given
    diagonal covariance `(scale**2) * emp_var` on every lag block.
    """
    n_vars = y_guess.shape[1]
    a_init = np.empty(n_vars * state_horizon, dtype=np.float64)
    for lag in range(state_horizon):
        t_idx = max(n_lags - 1 - lag, 0)
        a_init[lag * n_vars : (lag + 1) * n_vars] = y_guess[t_idx]

    diag_sd = np.tile(scale * np.sqrt(emp_var), state_horizon)
    p_init = np.diag(diag_sd * diag_sd)
    p_init_factor = np.diag(diag_sd)
    return a_init, p_init, p_init_factor


def _draw_latent_state(
    b_full_curr: np.ndarray,
    l_curr: np.ndarray,
    post,
    a_init: np.ndarray,
    p_init: np.ndarray,
    p_init_factor: np.ndarray,
    schedule,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Block 1: draw `Y* | Z_obs, B, Sigma`, retrying if an extreme NIW draw overflows."""
    for _ in range(_MAX_EXPLOSIVE_RETRIES):
        intercept_curr, b_lags_curr = split_intercept(b_full_curr)
        candidate = durbin_koopman_draw(
            intercept_curr,
            b_lags_curr,
            l_curr,
            a_init,
            p_init,
            schedule,
            rng,
            P_init_factor=p_init_factor,
        )
        if np.all(np.isfinite(candidate)):
            return candidate, b_full_curr, l_curr
        # Rare fallback: an extreme NIW draw produced an overflowing companion
        # transition; resample (B, Sigma, L) from the previous NIW posterior.
        retry = draw_niw(post, 1, rng)
        b_full_curr = retry["B_full"][0]
        l_curr = retry["L"][0]

    raise RuntimeError(
        "Simulation smoother produced non-finite states after repeated NIW parameter "
        "draws. Tighten NIWPrior.tightness (or set own_lag_mean=0.0 for stationary "
        "series) to prevent explosive companion dynamics."
    )


def _mh_update_tightness(
    u_lam: float,
    lam: float,
    yd_curr: np.ndarray,
    xd_curr: np.ndarray,
    *,
    y_resp: np.ndarray,
    x_reg: np.ndarray,
    y_guess: np.ndarray,
    sigma: np.ndarray,
    n_lags: int,
    prior: NIWPrior,
    gamma_shape: float,
    gamma_scale: float,
    rw_step: float,
    rng: np.random.Generator,
) -> tuple[float, float, np.ndarray, np.ndarray, bool]:
    """Block 2: collapsed Metropolis-within-Gibbs step for Minnesota tightness `lambda_`."""
    log_curr = (
        log_marginal_likelihood(y_resp, x_reg, yd_curr, xd_curr)
        + float(_gamma.logpdf(lam, gamma_shape, scale=gamma_scale))
        + u_lam
    )

    u_prop = u_lam + rw_step * float(rng.standard_normal())
    lam_prop = float(np.exp(u_prop))
    if np.isfinite(lam_prop) and lam_prop > 0.0:
        yd_prop, xd_prop = prior.build_dummies(y_guess, n_lags, sigma, tightness=lam_prop)
        log_prop = (
            log_marginal_likelihood(y_resp, x_reg, yd_prop, xd_prop)
            + float(_gamma.logpdf(lam_prop, gamma_shape, scale=gamma_scale))
            + u_prop
        )
    else:
        yd_prop, xd_prop = yd_curr, xd_curr
        log_prop = -np.inf

    accepted = bool(np.isfinite(log_prop) and (np.log(rng.random()) < log_prop - log_curr))
    if accepted:
        return u_prop, lam_prop, yd_prop, xd_prop, True
    return u_lam, lam, yd_curr, xd_curr, False


def sample_mf_bvar(
    endog: np.ndarray,
    weights_per_var: tuple[np.ndarray, ...],
    n_lags: int,
    prior: NIWPrior,
    *,
    draws: int,
    tune: int,
    thin: int,
    seed: int | None,
    initial_state_scale: float,
) -> dict:
    """Run the blocked Gibbs sampler for a mixed-frequency / ragged-edge BVAR.

    Args:
        endog: Observed base-frequency panel of shape `(T, n)` with `NaN` for
            missing or intra-period unobserved entries.
        weights_per_var: Tuple of `n` 1-D aggregation weight arrays.
        n_lags: VAR lag order `p >= 1`.
        prior: Conjugate `NIWPrior`. When `prior.select` is True, `lambda_` is
            updated jointly via a collapsed Metropolis-within-Gibbs step.
        draws: Number of retained posterior draws.
        tune: Number of burn-in iterations discarded before retention.
        thin: Retain every `thin`-th draw after burn-in.
        seed: Optional seed for the NumPy RNG.
        initial_state_scale: Prior SD multiplier on the initial companion state.

    Returns:
        Dictionary with:
            * `B_full`: shape `(draws, n, 1 + n * p)`
            * `L`: shape `(draws, n, n)` lower-triangular Cholesky of `Sigma`
            * `Y_latent`: shape `(draws, T, n)` smoothed base-frequency paths
            * `hyperparameters`: `{}` or `{"lambda_": array of shape (draws,)}`
            * `acceptance_rate`: float (Metropolis acceptance rate when
              `prior.select` is True, else `1.0`).

    Raises:
        RuntimeError: If repeated NIW draws produce numerically explosive state
            transitions that overflow the simulation smoother.
    """
    rng = np.random.default_rng(seed)
    endog = np.asarray(endog, dtype=np.float64)
    n_obs_total, n_vars = endog.shape
    n_coeff = 1 + n_vars * n_lags

    schedule = build_observation_schedule(endog, weights_per_var, n_lags)
    y_guess, sigma, emp_var = _initial_path_and_scale(endog, weights_per_var)
    a_init, p_init, p_init_factor = _initial_state_prior(
        y_guess, emp_var, n_lags, schedule.state_horizon, initial_state_scale
    )

    # Prior dummy baseline is fixed to y_guess / sigma so p(B, Sigma | lambda)
    # never drifts across Gibbs iterations. Carry (yd_curr, xd_curr) across
    # iterations so they are only rebuilt when a new lambda_ is proposed.
    lam = float(prior.tightness)
    yd_curr, xd_curr = prior.build_dummies(y_guess, n_lags, sigma, tightness=lam)
    gamma_shape, gamma_scale = _gamma_shape_scale(prior.lambda_mode, prior.lambda_sd) if prior.select else (1.0, 1.0)
    u_lam = float(np.log(lam))
    rw_step = 0.25

    # Seed (B, Sigma, L) from the NIW posterior on the initial interpolated path.
    y_resp0, x_reg0 = _design(y_guess, n_lags)
    post = niw_posterior(y_resp0, x_reg0, yd_curr, xd_curr)
    drawn = draw_niw(post, 1, rng)
    b_full_curr = drawn["B_full"][0]
    l_curr = drawn["L"][0]

    b_full_out = np.empty((draws, n_vars, n_coeff), dtype=np.float64)
    l_out = np.empty((draws, n_vars, n_vars), dtype=np.float64)
    y_latent_out = np.empty((draws, n_obs_total, n_vars), dtype=np.float64)
    lam_out = np.empty(draws, dtype=np.float64) if prior.select else None

    retained_mh_accepts = 0
    retained_mh_steps = 0
    saved = 0

    for it in range(tune + draws * thin):
        y_star, b_full_curr, l_curr = _draw_latent_state(
            b_full_curr, l_curr, post, a_init, p_init, p_init_factor, schedule, rng
        )
        y_resp, x_reg = _design(y_star, n_lags)

        if prior.select:
            u_lam, lam, yd_curr, xd_curr, accepted = _mh_update_tightness(
                u_lam,
                lam,
                yd_curr,
                xd_curr,
                y_resp=y_resp,
                x_reg=x_reg,
                y_guess=y_guess,
                sigma=sigma,
                n_lags=n_lags,
                prior=prior,
                gamma_shape=gamma_shape,
                gamma_scale=gamma_scale,
                rw_step=rw_step,
                rng=rng,
            )
            if it < tune:
                gain = min(0.1, 1.0 / (it + 1) ** 0.6)
                rw_step = float(np.clip(rw_step * np.exp(gain * (float(accepted) - 0.35)), 1e-3, 2.0))
            else:
                retained_mh_steps += 1
                retained_mh_accepts += int(accepted)

        # Block 3: exact conjugate NIW draw (B, Sigma, L) | Y*, lambda_.
        post = niw_posterior(y_resp, x_reg, yd_curr, xd_curr)
        drawn = draw_niw(post, 1, rng)
        b_full_curr = drawn["B_full"][0]
        l_curr = drawn["L"][0]

        if it >= tune and (it - tune) % thin == 0:
            b_full_out[saved] = b_full_curr
            l_out[saved] = l_curr
            y_latent_out[saved] = y_star
            if lam_out is not None:
                lam_out[saved] = lam
            saved += 1

    hyper = {"lambda_": lam_out} if lam_out is not None else {}
    acc_rate = retained_mh_accepts / retained_mh_steps if retained_mh_steps > 0 else 1.0

    return {
        "B_full": b_full_out,
        "L": l_out,
        "Y_latent": y_latent_out,
        "hyperparameters": hyper,
        "acceptance_rate": float(acc_rate),
    }
