"""Durbin-Koopman simulation smoother for linear-Gaussian companion VAR state spaces.

Pure NumPy implementation of the exact Kalman filter, univariate disturbance
smoother (Koopman & Durbin 2000), and simulation smoother (Durbin & Koopman
2002) for mixed-frequency and missing-data Bayesian VARs (Schorfheide & Song
2015).

Model structure:
    At the base (highest) frequency `t = 0, ..., T - 1`, the latent vector
    `y_t` in `R^n` follows a Gaussian VAR(`p`):

        y_t = c + sum_{l=1}^{p} A_l y_{t-l} + u_t,   u_t ~ N(0, Sigma).

    With state horizon `r >= max(p, m_max)`, the companion state is

        s_t = [y_t', y_{t-1}', ..., y_{t-r+1}']'  in R^{n * r}.

    Transitions run for `t = p, ..., T - 1` (`T - p` equations, matching
    `VAR` and `ConjugateVAR` exactly):

        s_t = d + F s_{t-1} + G u_t,   s_{p-1} ~ N(a_init, P_init).

    Every observation at `t < p` (the initial block) is a linear combination
    of `s_{p-1}`, and every observation at `t >= p` is a linear combination of
    `s_t`, with exact zero measurement error (`R_t = 0`):

        z_{t, i} = h_{t, i}' s_t.

    Processing scalar observations sequentially (Koopman & Durbin 2000) avoids
    inverting potentially rank-deficient innovation matrices when `R_t = 0`,
    and the companion-matrix structure reduces every predict step from
    `O((n*r)^3)` to `O(n * (n*r)^2)`. The backward recursion propagates the
    score vector `r_t` directly and never inverts `P_{t|t-1}` (which is
    singular because `Q = G Sigma G'` has rank `n`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from impulso._conjugate import _pd_factor

# Relative innovation-variance tolerance below which an observation is treated
# as already deterministically pinned by prior observations. Scaled by the
# active state covariance scale (and ||h||^2) so tiny physical units are never
# dropped silently.
_REL_VAR_TOL: float = 1e-12


@dataclass(frozen=True)
class ObservationStep:
    """Linear measurement equations observed at a single state index.

    Attributes:
        H: Measurement matrix of shape `(m, state_dim)`. Empty `(0, state_dim)`
            when no variable is observed at this step.
        z: Observed scalar values of shape `(m,)`.
        unit_cols: Optional column index for each row when that row is a single
            unit selector (`H[i, j] = 1.0`, all other entries zero), or `-1`
            for a multi-lag / weighted aggregation row. Enables O(state_dim)
            fast updates on base-frequency point observations.
    """

    H: np.ndarray
    z: np.ndarray
    unit_cols: np.ndarray


@dataclass(frozen=True)
class ObservationSchedule:
    """Pre-built time-varying measurement schedule for a mixed-frequency sample.

    Attributes:
        n_obs_total: Full base-frequency sample length `T`.
        n_vars: Number of endogenous variables `n`.
        n_lags: VAR lag order `p`.
        state_horizon: Companion horizon `r` (`state_dim = n * r`).
        init_step: Observations mapped onto the initial state `s_{p-1}` (all
            observed entries at `t = 0, ..., p - 1`).
        steps: List of length `T - p`, where `steps[k]` holds the observations
            at date `t = p + k` mapped onto state `s_{p + k}`.
    """

    n_obs_total: int
    n_vars: int
    n_lags: int
    state_horizon: int
    init_step: ObservationStep
    steps: tuple[ObservationStep, ...]

    @property
    def state_dim(self) -> int:
        """Dimension `n * r` of the companion state vector."""
        return self.n_vars * self.state_horizon


def _pack_step(rows: list[np.ndarray], values: list[float], unit_cols: list[int], state_dim: int) -> ObservationStep:
    """Pack Python lists of rows and values into an `ObservationStep`."""
    if not rows:
        return ObservationStep(
            H=np.empty((0, state_dim), dtype=np.float64),
            z=np.empty(0, dtype=np.float64),
            unit_cols=np.empty(0, dtype=np.intp),
        )
    return ObservationStep(
        H=np.vstack(rows).astype(np.float64, copy=False),
        z=np.asarray(values, dtype=np.float64),
        unit_cols=np.asarray(unit_cols, dtype=np.intp),
    )


def _build_obs_rows_for_date(
    row_values: np.ndarray,
    weights_per_var: tuple[np.ndarray, ...],
    base_lag: int,
    state_dim: int,
) -> tuple[list[np.ndarray], list[float], list[int]]:
    """Build measurement rows, values, and unit-column markers for one date."""
    n_vars = row_values.shape[0]
    rows: list[np.ndarray] = []
    vals: list[float] = []
    ucols: list[int] = []
    for j in range(n_vars):
        val = row_values[j]
        if not np.isfinite(val):
            continue
        w = weights_per_var[j]
        row = np.zeros(state_dim, dtype=np.float64)
        for ell, weight in enumerate(w):
            row[(base_lag + ell) * n_vars + j] = weight
        rows.append(row)
        vals.append(float(val))
        is_unit = len(w) == 1 and w[0] == 1.0
        ucols.append(base_lag * n_vars + j if is_unit else -1)
    return rows, vals, ucols


def _compute_state_horizon(
    endog: np.ndarray,
    weights_per_var: tuple[np.ndarray, ...],
    n_lags: int,
) -> int:
    """Minimal companion horizon `r` covering lags, aggregation windows, and `t < p` obs."""
    m_max = max(len(w) for w in weights_per_var)
    max_init_lag = n_lags - 1
    for t in range(n_lags):
        for j, w in enumerate(weights_per_var):
            if np.isfinite(endog[t, j]):
                max_init_lag = max(max_init_lag, (n_lags - 1 - t) + (len(w) - 1))
    return max(n_lags, m_max, max_init_lag + 1)


def build_observation_schedule(
    endog: np.ndarray,
    weights_per_var: tuple[np.ndarray, ...],
    n_lags: int,
) -> ObservationSchedule:
    """Build the time-varying companion observation schedule once for a dataset.

    Args:
        endog: Observed array of shape `(T, n)` where `NaN` marks unobserved
            entries. Must satisfy `T > n_lags`.
        weights_per_var: Tuple of `n` 1-D weight arrays; `weights_per_var[j]`
            has length `m_j >= 1` giving
            `z_{t, j} = sum_{l=0}^{m_j - 1} w_{j, l} * y_{t - l, j}`.
        n_lags: VAR lag order `p >= 1`.

    Returns:
        An `ObservationSchedule` ready for repeated simulation-smoother draws.

    Raises:
        ValueError: If `endog` has fewer than `n_lags + 1` rows or weight
            count disagrees with `endog.shape[1]`.
    """
    endog = np.asarray(endog, dtype=np.float64)
    n_obs_total, n_vars = endog.shape
    if n_obs_total <= n_lags:
        raise ValueError(f"Sample length T={n_obs_total} must exceed n_lags={n_lags}.")
    if len(weights_per_var) != n_vars:
        raise ValueError(f"Expected {n_vars} weight vectors, got {len(weights_per_var)}.")

    state_horizon = _compute_state_horizon(endog, weights_per_var, n_lags)
    state_dim = n_vars * state_horizon

    # Build initial-state observations (all finite entries with t < p).
    init_rows: list[np.ndarray] = []
    init_vals: list[float] = []
    init_unit: list[int] = []
    for t in range(n_lags):
        rows, vals, ucols = _build_obs_rows_for_date(endog[t], weights_per_var, n_lags - 1 - t, state_dim)
        init_rows.extend(rows)
        init_vals.extend(vals)
        init_unit.extend(ucols)
    init_step = _pack_step(init_rows, init_vals, init_unit, state_dim)

    # Build transition-step observations (t = p, ..., T - 1).
    steps: list[ObservationStep] = []
    for t in range(n_lags, n_obs_total):
        rows, vals, ucols = _build_obs_rows_for_date(endog[t], weights_per_var, 0, state_dim)
        steps.append(_pack_step(rows, vals, ucols, state_dim))

    return ObservationSchedule(
        n_obs_total=n_obs_total,
        n_vars=n_vars,
        n_lags=n_lags,
        state_horizon=state_horizon,
        init_step=init_step,
        steps=tuple(steps),
    )


def _companion_transition_top(B_lags: np.ndarray, state_dim: int) -> np.ndarray:
    """Top `n` rows of companion matrix `F`, padded with zeros to `state_dim` columns."""
    n_vars, n_coeff = B_lags.shape
    if n_coeff == state_dim:
        return np.asarray(B_lags, dtype=np.float64)
    a_top = np.zeros((n_vars, state_dim), dtype=np.float64)
    a_top[:, :n_coeff] = B_lags
    return a_top


def _predict_state(
    a: np.ndarray,
    P: np.ndarray,
    intercept: np.ndarray,
    A_top: np.ndarray,
    Sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Companion predict step: `a_next = d + F a`, `P_next = F P F' + Q`."""
    n_vars = intercept.shape[0]
    state_dim = a.shape[0]

    a_next = np.empty(state_dim, dtype=np.float64)
    a_next[:n_vars] = intercept + A_top @ a
    if state_dim > n_vars:
        a_next[n_vars:] = a[:-n_vars]

    P_next = np.empty((state_dim, state_dim), dtype=np.float64)
    AP = A_top @ P  # (n, state_dim)
    top_left = AP @ A_top.T + Sigma
    P_next[:n_vars, :n_vars] = 0.5 * (top_left + top_left.T)
    if state_dim > n_vars:
        P_next[n_vars:, n_vars:] = P[:-n_vars, :-n_vars]
        cross = AP[:, :-n_vars]
        P_next[:n_vars, n_vars:] = cross
        P_next[n_vars:, :n_vars] = cross.T

    return a_next, P_next


def _filter_step(
    a: np.ndarray,
    P: np.ndarray,
    step: ObservationStep,
    z_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, float, float, np.ndarray, int]]]:
    """Process all scalar observations at one date sequentially (`R = 0`), mutating `a` and `P` in place.

    Callers that need the pre-update `(a, P)` preserved must copy them before
    calling this helper.

    Returns updated `(a, P)` and a list of active scalar-update records
    `(h, v, f, k, unit_col)` needed by the univariate backward smoother.
    """
    z = step.z if z_override is None else z_override
    n_obs_step = z.shape[0]
    if n_obs_step == 0:
        return a, P, []

    records: list[tuple[np.ndarray, float, float, np.ndarray, int]] = []
    H = step.H
    unit_cols = step.unit_cols
    # Snapshot per-coordinate prior variance scale once per step so the
    # relative threshold is row-local and invariant to other variables' units.
    diag_before = np.abs(np.diag(P))

    for i in range(n_obs_step):
        ucol = int(unit_cols[i])
        if ucol >= 0:
            v = float(z[i] - a[ucol])
            Ph = P[:, ucol].copy()
            f = float(Ph[ucol])
            ref = float(diag_before[ucol])
            if f <= 0.0 or f <= _REL_VAR_TOL * ref:
                continue
            k = Ph / f
            a += k * v
            P -= np.outer(Ph, k)
            # Exact zeroing on a pinned unit coordinate prevents tiny negative drift.
            P[ucol, :] = 0.0
            P[:, ucol] = 0.0
            P = 0.5 * (P + P.T)
            records.append((H[i], v, f, k, ucol))
        else:
            h = H[i]
            v = float(z[i] - h @ a)
            Ph = P @ h
            f = float(h @ Ph)
            ref = float((h * h) @ diag_before)
            if f <= 0.0 or f <= _REL_VAR_TOL * ref:
                continue
            k = Ph / f
            a += k * v
            P -= np.outer(Ph, k)
            P = 0.5 * (P + P.T)
            records.append((h, v, f, k, -1))

    return a, P, records


def _backward_obs_update(
    r: np.ndarray,
    records: list[tuple[np.ndarray, float, float, np.ndarray, int]],
) -> np.ndarray:
    """Reverse-order univariate score update across one step's observations."""
    for h, v, f, k, ucol in reversed(records):
        scalar = v / f - float(k @ r)
        if ucol >= 0:
            r[ucol] += scalar
        else:
            r += h * scalar
    return r


def kalman_smoother_mean(
    intercept: np.ndarray,
    B_lags: np.ndarray,
    Sigma: np.ndarray,
    a_init: np.ndarray,
    P_init: np.ndarray,
    schedule: ObservationSchedule,
    *,
    z_init_override: np.ndarray | None = None,
    z_steps_override: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Kalman smoother mean `E[s | z]` for a companion VAR state space.

    Uses Koopman & Durbin (2000) univariate sequential filtering and backward
    score recursion (`r_t`), so singular `P_{t|t-1}` (from rank-deficient
    companion `Q`) and exact observations (`R_t = 0`) never cause a matrix
    inversion failure.

    Args:
        intercept: Intercept vector `c` of shape `(n,)`.
        B_lags: Lag coefficient matrix `[A_1, ..., A_p]` of shape `(n, n*p)`.
        Sigma: Innovation covariance matrix of shape `(n, n)`.
        a_init: Prior mean of initial state `s_{p-1}`, shape `(n*r,)`.
        P_init: Prior covariance of initial state `s_{p-1}`, shape `(n*r, n*r)`.
        schedule: Pre-built `ObservationSchedule`.
        z_init_override: Optional replacement observations for `init_step`
            (used by Durbin-Koopman difference smoothing).
        z_steps_override: Optional replacement observations for each step in
            `schedule.steps`.

    Returns:
        Tuple `(s_init_hat, s_steps_hat)` where `s_init_hat` has shape `(n*r,)`
        (smoothed `s_{p-1}`) and `s_steps_hat` has shape `(T - p, n*r)`
        (smoothed `s_p, ..., s_{T-1}`).
    """
    n_vars = schedule.n_vars
    state_dim = schedule.state_dim
    n_steps = len(schedule.steps)
    A_top = _companion_transition_top(B_lags, state_dim)

    # Storage for predicted states (needed for s_hat_t = a_{t|t-1} + P_{t|t-1} r_{t,0})
    # and per-step univariate filter records.
    a_pred = np.empty((n_steps + 1, state_dim), dtype=np.float64)
    P_pred = np.empty((n_steps + 1, state_dim, state_dim), dtype=np.float64)
    all_records: list[list[tuple[np.ndarray, float, float, np.ndarray, int]]] = []

    # Step 0: initial state s_{p-1} (copy once so caller's a_init / P_init stay untouched).
    a_curr = np.array(a_init, dtype=np.float64, copy=True)
    p_init_arr = np.asarray(P_init, dtype=np.float64)
    P_curr = 0.5 * (p_init_arr + p_init_arr.T)
    a_pred[0] = a_curr
    P_pred[0] = P_curr
    a_filt, P_filt, recs = _filter_step(a_curr, P_curr, schedule.init_step, z_init_override)
    all_records.append(recs)

    # Steps 1..n_steps: transition t = p, ..., T - 1
    for idx in range(n_steps):
        a_curr, P_curr = _predict_state(a_filt, P_filt, intercept, A_top, Sigma)
        a_pred[idx + 1] = a_curr
        P_pred[idx + 1] = P_curr
        z_ov = None if z_steps_override is None else z_steps_override[idx]
        a_filt, P_filt, recs = _filter_step(a_curr, P_curr, schedule.steps[idx], z_ov)
        all_records.append(recs)

    # Backward score recursion: r starts at 0 at the end of the final step.
    r = np.zeros(state_dim, dtype=np.float64)
    s_hat = np.empty((n_steps + 1, state_dim), dtype=np.float64)

    for idx in range(n_steps, -1, -1):
        r = _backward_obs_update(r, all_records[idx])
        s_hat[idx] = a_pred[idx] + P_pred[idx] @ r
        if idx > 0:
            # Companion F' @ r: top n entries map through A_top', lower entries shift up by n.
            r_prev = A_top.T @ r[:n_vars]
            if state_dim > n_vars:
                r_prev[:-n_vars] += r[n_vars:]
            r = r_prev

    return s_hat[0], s_hat[1:]


def unpack_latent_path(s_init: np.ndarray, s_steps: np.ndarray, n_vars: int, n_lags: int) -> np.ndarray:
    """Extract the full `(T, n)` base-frequency latent path from companion states.

    Args:
        s_init: State `s_{p-1} = [y_{p-1}', ..., y_0', ...]'` of shape `(n*r,)`.
        s_steps: States `s_p, ..., s_{T-1}` of shape `(T - p, n*r)`.
        n_vars: Number of endogenous variables `n`.
        n_lags: VAR lag order `p`.

    Returns:
        Latent path `Y` of shape `(T, n)` in chronological order `t = 0..T-1`.
    """
    n_steps = s_steps.shape[0]
    y = np.empty((n_lags + n_steps, n_vars), dtype=np.float64)
    for t in range(n_lags):
        lag = n_lags - 1 - t
        y[t] = s_init[lag * n_vars : (lag + 1) * n_vars]
    if n_steps > 0:
        y[n_lags:] = s_steps[:, :n_vars]
    return y


def durbin_koopman_draw(
    intercept: np.ndarray,
    B_lags: np.ndarray,
    L_sigma: np.ndarray,
    a_init: np.ndarray,
    P_init: np.ndarray,
    schedule: ObservationSchedule,
    rng: np.random.Generator,
    *,
    P_init_factor: np.ndarray | None = None,
) -> np.ndarray:
    """Draw one exact latent path `Y* ~ p(Y | Z_obs, B, Sigma)` (Durbin & Koopman 2002).

    1. Simulate an unconditional state path `s+` from the prior and companion
       transitions, and compute implied observations `z+ = H_t s_t+`.
    2. Run the homogeneous Kalman smoother (`c = 0`, `a_init = 0`) on the
       difference observations `z_tilde = z_obs - z+` to obtain `s_hat_diff`.
    3. Return `s* = s_hat_diff + s+`, unpacked into `(T, n)`.

    Every observed point value and every linear temporal-aggregation constraint
    holds identically on the returned path up to floating-point precision.

    Args:
        intercept: Intercept vector `c` of shape `(n,)`.
        B_lags: Lag coefficient matrix `[A_1, ..., A_p]` of shape `(n, n*p)`.
        L_sigma: Lower-triangular Cholesky factor of `Sigma` (`Sigma = L L'`),
            shape `(n, n)`.
        a_init: Prior mean of initial state `s_{p-1}`, shape `(n*r,)`.
        P_init: Prior covariance of initial state `s_{p-1}`, shape `(n*r, n*r)`.
        schedule: Pre-built `ObservationSchedule`.
        rng: NumPy random generator.
        P_init_factor: Optional pre-computed factor `C` with `C @ C.T = P_init`
            to avoid re-factoring `P_init` on every Gibbs draw.

    Returns:
        Simulated latent base-frequency path `Y*` of shape `(T, n)`.
    """
    n_vars = schedule.n_vars
    state_dim = schedule.state_dim
    n_steps = len(schedule.steps)
    A_top = _companion_transition_top(B_lags, state_dim)
    Sigma = L_sigma @ L_sigma.T

    # 1. Unconditional simulation s+ and synthetic observations z+
    factor = _pd_factor(P_init) if P_init_factor is None else P_init_factor
    s_init_plus = a_init + factor @ rng.standard_normal(state_dim)
    z_init_tilde = schedule.init_step.z - schedule.init_step.H @ s_init_plus

    s_steps_plus = np.empty((n_steps, state_dim), dtype=np.float64)
    z_steps_tilde: list[np.ndarray] = []
    eps = rng.standard_normal((n_steps, n_vars))
    innov = eps @ L_sigma.T  # (n_steps, n)

    s_prev = s_init_plus
    for idx in range(n_steps):
        s_curr = np.empty(state_dim, dtype=np.float64)
        s_curr[:n_vars] = intercept + A_top @ s_prev + innov[idx]
        if state_dim > n_vars:
            s_curr[n_vars:] = s_prev[:-n_vars]
        s_steps_plus[idx] = s_curr
        step = schedule.steps[idx]
        z_steps_tilde.append(step.z - step.H @ s_curr)
        s_prev = s_curr

    # 2. Homogeneous smoother on z_tilde = z_obs - z+ (d = 0, a_init = 0)
    zero_intercept = np.zeros(n_vars, dtype=np.float64)
    zero_init = np.zeros(state_dim, dtype=np.float64)
    s_init_diff, s_steps_diff = kalman_smoother_mean(
        zero_intercept,
        B_lags,
        Sigma,
        zero_init,
        P_init,
        schedule,
        z_init_override=z_init_tilde,
        z_steps_override=z_steps_tilde,
    )

    # 3. Combine s* = s_hat_diff + s+ and unpack to (T, n)
    return unpack_latent_path(
        s_init_diff + s_init_plus,
        s_steps_diff + s_steps_plus,
        n_vars,
        schedule.n_lags,
    )
