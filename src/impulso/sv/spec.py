"""StochasticVolatility model specification."""

from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import field_validator

from impulso._base import ImpulsoBaseModel, reject_untagged_prior
from impulso.sv.data import SVData
from impulso.sv.dynamics import AR1, SV_DYNAMICS_REGISTRY, RandomWalk, SVDynamics
from impulso.sv.priors import SVDefaultPrior, SVPrior

if TYPE_CHECKING:
    import pytensor.tensor as pt
    import xarray as xr

    from impulso.protocols import Sampler
    from impulso.sv.fitted import FittedSV

_SV_PRIOR_REGISTRY: dict[str, type] = {
    "default": SVDefaultPrior,
}


class StochasticVolatility(ImpulsoBaseModel):
    """Univariate stochastic volatility model.

    Attributes:
        name: Discriminator key for the volatility-process registry
            (always `"sv"`).
        is_time_varying: Always `True` — Σ_t evolves over t.
        dynamics: Log-volatility dynamics. String shorthand (`"random_walk"`
            or `"ar1"`) or an explicit `SVDynamics` instance (e.g.
            `RandomWalk()`, `AR1()`).
        prior: Prior shorthand string or SVPrior instance.
    """

    name: Literal["sv"] = "sv"
    is_time_varying: bool = True
    # No explicit `Field(discriminator=...)`: see spec.py's `VAR.volatility` for why —
    # this class is itself a discriminated-union variant there, and a discriminator on
    # a nested field like this one trips a pydantic 2.0 bug in that configuration.
    dynamics: Literal["random_walk", "ar1"] | RandomWalk | AR1 | SVDynamics = "random_walk"
    prior: Literal["default"] | SVDefaultPrior | SVPrior = "default"

    _prior_is_tagged = field_validator("prior", mode="before")(reject_untagged_prior)

    @property
    def resolved_dynamics(self) -> SVDynamics:
        """Resolve string shorthand to a concrete SVDynamics instance."""
        if isinstance(self.dynamics, str):
            return SV_DYNAMICS_REGISTRY[self.dynamics]()
        return self.dynamics

    @property
    def resolved_prior(self) -> SVPrior:
        """Resolve string shorthand to a concrete SVPrior instance."""
        if isinstance(self.prior, str):
            return _SV_PRIOR_REGISTRY[self.prior]()
        return self.prior

    @staticmethod
    def _default_sampler() -> "Sampler":
        """Default sampler for SV: cores=1 (macOS PyMC segfault), target_accept=0.9."""
        from impulso.samplers import NUTSSampler

        return NUTSSampler(cores=1, chains=4, target_accept=0.9)

    def fit(
        self,
        data: SVData,
        sampler: "Sampler | None" = None,
    ) -> "FittedSV":
        """Fit the SV model via NUTS.

        Args:
            data: SVData container.
            sampler: Sampler instance. Defaults to `_default_sampler()`
                (`cores=1`, `chains=4`, `target_accept=0.9`).

        Returns:
            FittedSV with posterior draws.
        """
        from impulso.sv.fitted import FittedSV

        if sampler is None:
            sampler = self._default_sampler()

        dynamics = self.resolved_dynamics
        prior_params = self.resolved_prior.build_priors(data.y)
        model = self._build_pymc_model(data.y, prior_params, dynamics)
        idata = sampler.sample(model)

        return FittedSV.model_construct(
            idata=idata,
            data=data,
            dynamics=dynamics,
        )

    def _build_pymc_model(self, y: np.ndarray, prior_params: dict, dynamics: SVDynamics):
        """Build the PyMC model with the given log-vol dynamics."""
        import pymc as pm
        import pytensor.tensor as pt

        T = len(y)
        with pm.Model() as model:
            mu = pm.Normal("mu", mu=prior_params["mu_mu"], sigma=prior_params["mu_sigma"])
            sigma_eta = pm.HalfNormal("sigma_eta", sigma=prior_params["sigma_eta_scale"])
            h = dynamics.build_latent_path(prior_params, T, sigma_eta)
            pm.Normal("y", mu=mu, sigma=pm.math.exp(pt.mul(0.5, h)), observed=y)

        return model

    def build_pymc_latent(
        self,
        n_vars: int,
        T: int,
        data: np.ndarray | None = None,
    ) -> "pt.TensorVariable":
        """Register the Clark-style multivariate SV latents.

        For each `i` in `0..n_vars-1`: per-variable priors are seeded
        from `data[:, i]` (typically VAR OLS residuals), then a log-vol
        path `h_i,t` is registered via the configured dynamics, whose own
        parameters (random-walk `h0`, AR(1) `alpha`) carry the per-variable
        log-vol level. The shared mixing factor
        `R_chol` (a unit-diagonal lower-triangular `n_vars x n_vars`
        matrix) is registered once via the manual LKJ workaround. Note:
        pinning the diagonal of a Cholesky factor to 1 does **not** make
        `R_chol @ R_chol.T` a correlation matrix; the Gram-matrix
        diagonal is `1 + sum_j off[i,j]^2`. The diagonal pin is an
        *identifiability* device: all volatility scaling lives in `h`,
        so `R_chol` is identified only up to its off-diagonal mixing
        entries. The manual assembly avoids PyMC's `LKJCholeskyCov` /
        `LKJCorr`, which are broken on the supported dependency set; see
        docs/adr/0014-manual-cholesky-parameterisation.md.

        Args:
            n_vars: Number of structural shocks / endogenous variables.
            T: Number of in-sample observations.
            data: Per-variable series of shape `(T, n_vars)` used to
                seed per-variable priors. Required — the VAR pipeline
                passes OLS residuals; direct callers should do the same.

        Returns:
            `L_t` of shape `(T, n_vars, n_vars)` where
            `L_t[t] = diag(exp(h_t / 2)) @ R_chol`.
        """
        import pymc as pm
        import pytensor.tensor as pt

        if data is None:
            raise ValueError(
                "Multivariate StochasticVolatility.build_pymc_latent requires `data` "
                "to seed per-variable priors. The VAR pipeline passes OLS residuals; "
                "direct callers should pass the same."
            )
        if data.shape != (T, n_vars):
            raise ValueError(f"data shape {data.shape} != expected ({T}, {n_vars})")

        dynamics = self.resolved_dynamics

        # Per-variable log-vol paths with data-informed priors.
        h_paths = []
        for i in range(n_vars):
            prefix = f"v{i}_"
            prior_params_i = self.resolved_prior.build_priors(data[:, i])
            sigma_eta_i = pm.HalfNormal(f"{prefix}sigma_eta", sigma=prior_params_i["sigma_eta_scale"])
            h_paths.append(dynamics.build_latent_path(prior_params_i, T, sigma_eta_i, name_prefix=prefix))

        # h: (T, n_vars) — stacked per-variable log-vol levels.
        h = pt.stack(h_paths, axis=1)
        pm.Deterministic("h", h)

        # Unit-diagonal lower-triangular mixing factor R_chol (n_vars x n_vars).
        # Manual parameterisation per ADR-0014 (docs/adr/0014-manual-cholesky-parameterisation.md).
        # Diagonal pinned to 1 for identification (vol scale lives in h, so the
        # mixing factor is identified only by its off-diagonals); off-diagonals
        # from Normal(0, 0.5). This does NOT make R_chol @ R_chol.T a correlation
        # matrix — its diagonal is 1 + sum_j off[i,j]^2.
        n_tril = n_vars * (n_vars - 1) // 2
        R_chol = pt.eye(n_vars)
        if n_tril > 0:
            offdiag = pm.Normal("R_chol_offdiag", mu=0.0, sigma=0.5, shape=n_tril)
            idx = 0
            for i in range(1, n_vars):
                for j in range(i):
                    R_chol = pt.set_subtensor(R_chol[i, j], offdiag[idx])
                    idx += 1
        pm.Deterministic("R_chol", R_chol)

        # L_t = diag(exp(h_t / 2)) @ R_chol for each t.
        # Broadcasting: L[t, i, j] = sigma_t[t, i] * R_chol[i, j].
        sigma_t = pt.exp(h / 2)  # (T, n_vars)
        return sigma_t[:, :, None] * R_chol[None, :, :]  # (T, n_vars, n_vars)

    @staticmethod
    def _clark_reconstruct(h: np.ndarray, R_chol: np.ndarray) -> np.ndarray:
        """Clark reconstruction: L = diag(exp(h / 2)) @ R_chol.

        Private NumPy home for the per-variable-SD-times-mixing-factor
        computation shared by ``cholesky_at``, ``cholesky_path``, and
        ``forecast_cholesky_path``.

        Args:
            h: Log-volatility, shape ``(..., n_vars)`` where ``...`` is
                any leading batch dimensions (e.g. ``(C, D)`` for a single
                time slice or ``(C, D, T)`` for a full path).
            R_chol: Unit-diagonal lower-triangular mixing factor, shape
                ``(C, D, n_vars, n_vars)``.

        Returns:
            Cholesky factor ``L`` with shape ``(..., n_vars, n_vars)``.
        """
        # Insert singleton axes between R_chol's batch dims and its (n, n)
        # trailing dims so it broadcasts against h's extra leading axes.
        extra = h.ndim - (R_chol.ndim - 1)
        R = R_chol.shape[:-2] + (1,) * extra + R_chol.shape[-2:]
        return np.exp(h / 2)[..., :, np.newaxis] * R_chol.reshape(R)

    def cholesky_at(self, posterior: "xr.Dataset", t: int | None) -> np.ndarray:
        """Return L_t = diag(exp(h_t / 2)) @ R_chol for the requested t.

        Args:
            posterior: An xarray Dataset containing `h` of shape
                (chains, draws, T, n_vars) and `R_chol` of shape
                (chains, draws, n_vars, n_vars).
            t: Time index. `None` defaults to the most recent (T-1).

        Returns:
            Cholesky factor at time t, shape (chains, draws, n_vars, n_vars).
        """
        h = posterior["h"].values  # (C, D, T, n_vars)
        R_chol = posterior["R_chol"].values  # (C, D, n_vars, n_vars)

        if t is None:
            t = h.shape[2] - 1
        if not (0 <= t < h.shape[2]):
            raise ValueError(f"t={t} is out of range for T={h.shape[2]}")

        return self._clark_reconstruct(h[:, :, t, :], R_chol)

    def cholesky_path(self, posterior: "xr.Dataset", T: int) -> np.ndarray:
        """Return the full L_t path for t in 0..T-1.

        Args:
            posterior: An xarray Dataset containing `h` (chains, draws, T, n_vars)
                and `R_chol` (chains, draws, n_vars, n_vars).
            T: Expected length of the time axis. Must match h.shape[2].

        Returns:
            (chains, draws, T, n_vars, n_vars).
        """
        h = posterior["h"].values
        R_chol = posterior["R_chol"].values

        if h.shape[2] != T:
            raise ValueError(f"posterior['h'] has T={h.shape[2]}, requested T={T}")

        return self._clark_reconstruct(h, R_chol)

    def forecast_cholesky_path(
        self,
        posterior: "xr.Dataset",
        steps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Forecast the per-t Cholesky factor for ``steps`` ahead.

        Each variable's log-vol is extrapolated independently using the
        configured dynamics with ``name_prefix=f"v{i}_"`` so the dynamics
        reads ``{prefix}h``, ``{prefix}sigma_eta``, and its own
        hyperparameters directly from the full posterior.  The correlation
        Cholesky ``R_chol`` is held constant (Clark-style assumption).

        Args:
            posterior: Dataset with per-variable log-vol paths (`h`)
                and `R_chol`.
            steps: Forecast horizon.
            rng: Random number generator for the extrapolation
                innovations.

        Returns:
            `(chains, draws, steps, n_vars, n_vars)`.

        Raises:
            ValueError: If the posterior has an outer per-variable level
                `v{i}_mu` (fitted by an older Impulso version), which
                `v{i}_h` excludes, so the forecast would drop it.
        """
        stale = [f"v{i}_mu" for i in range(posterior["h"].shape[-1]) if f"v{i}_mu" in posterior]
        if stale:
            raise ValueError(
                f"Posterior contains {stale}, an outer log-vol level from an older Impulso "
                "version that this forecast would silently drop. Refit the model."
            )
        dynamics = self.resolved_dynamics

        h = posterior["h"].values  # (C, D, T, n_vars)
        R_chol = posterior["R_chol"].values  # (C, D, n_vars, n_vars)
        n_chains, n_draws, _, n_vars = h.shape

        h_forecast = np.zeros((n_chains, n_draws, steps, n_vars))
        for i in range(n_vars):
            h_forecast[:, :, :, i] = dynamics.forecast_log_vol(posterior, steps, rng, name_prefix=f"v{i}_")
        return self._clark_reconstruct(h_forecast, R_chol)
