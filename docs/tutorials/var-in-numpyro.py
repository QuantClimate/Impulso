# ---
# jupyter:
#   jupytext:
#     default_lexer: python
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # A VAR Inside a NumPyro Model

# %% tags=["remove-cell"]
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["remove-cell"]
import os

# Smoke-render flag: set IMPULSO_DOCS_CI=1 to shrink MCMC for fast CI builds.
ci = os.environ.get("IMPULSO_DOCS_CI") == "1"

# %% [markdown]
# Impulso defines its Bayesian vector autoregression (VAR) in PyMC. To embed a VAR inside a
# [NumPyro](https://num.pyro.ai/) model, `VAR.compile_for_numpyro` builds the PyMC graph once
# through `VAR.build_in_model` (the **embedded path**) and compiles its log-density into JAX
# functions. The result is a **compiled NumPyro block**: a callable invoked inside NumPyro on
# the VAR's endogenous (jointly modelled) series. Priors and likelihood match `VAR.fit`
# exactly, and compilation runs one way, from PyMC to NumPyro.
#
# We embed a VAR inside a NumPyro model with an unknown level shift, sample the joint posterior
# with NumPyro's No-U-Turn Sampler (NUTS), wrap the draws in a `FittedVAR`, and plot impulse
# responses.
#
# Compilation requires JAX and NumPyro from the `numpyro` extra:
#
# ```
# pip install "impulso[numpyro]"
# ```
#
# or, with uv:
#
# ```
# uv add "impulso[numpyro]"
# ```
#
# Calling `VAR.compile_for_numpyro` without them raises an `ImportError` naming the missing
# packages.

# %%
import time

import arviz as az
import jax
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_value
from qc_core import plotting

from impulso import VAR, VARData, ar1_residual_sd
from impulso.fitted import FittedVAR
from impulso.identification import Cholesky
from impulso.priors import MinnesotaPrior

plotting.use_ledger_style()

# %% [markdown]
# ## Simulate two series with a level shift
#
# Our NumPyro model explains 200 quarters (`1975Q1–2024Q4`) of output growth and inflation,
# both in per cent. Each series sums two parts:
#
# - a **shift-free series** $v_t$ following a one-lag VAR (`VAR(1)`) with an intercept, and
# - a **level shift** $\delta$ of unknown size starting in `2005Q1` (120 pre-break and 80
#   post-break quarters).
#
# $$
# y_t = \delta \, s_t + v_t, \qquad v_t = c + A v_{t-1} + \varepsilon_t,
# \qquad \varepsilon_t \sim \mathcal{N}(0, \Sigma),
# $$
#
# where $s_t$ equals 0 before `2005Q1` and 1 from `2005Q1` onwards, $c$ is the intercept
# vector, $A$ holds the one-quarter lag coefficients, and $\varepsilon_t$ is the unpredictable
# quarterly innovation with covariance $\Sigma$. Because NumPyro infers $\delta$, the model
# computes $v_t = y_t - \delta \, s_t$ at each draw and passes that array to the VAR.
#
# Simulating the series after a 100-quarter burn-in lets us check posterior estimates against
# known values. Pre-break means are 2.5% for output growth and 2.0% for inflation; at `2005Q1`,
# output growth drops by 1.0 percentage point and inflation rises by 1.5 percentage points.
#
# | Equation | Own lag | Cross lag | Innovation standard deviation |
# |----------|---------|-----------|-------------------------------|
# | **Output growth** | 0.5 | −0.2 on last quarter's inflation | 0.6 percentage points |
# | **Inflation** | 0.6 | 0.3 on last quarter's output growth | 0.3 percentage points |
#
# The two innovations have correlation 0.3.

# %%
rng = np.random.default_rng(7)
n_quarters = 200
names = ["output_growth", "inflation"]
index = pd.date_range("1975-01-01", periods=n_quarters, freq="QS")
after_break = (index >= "2005-01-01").astype(float)  # s_t

A_true = np.array([
    [0.5, -0.2],  # output growth on its own lag and on lagged inflation
    [0.3, 0.6],  # inflation on lagged output growth and on its own lag
])
sd_true = np.array([0.6, 0.3])
corr_true = np.array([[1.0, 0.3], [0.3, 1.0]])
Sigma_true = np.outer(sd_true, sd_true) * corr_true
mean_before_true = np.array([2.5, 2.0])
shift_true = np.array([-1.0, 1.5])

c_true = (np.eye(2) - A_true) @ mean_before_true
chol_true = np.linalg.cholesky(Sigma_true)
v = mean_before_true.copy()
shift_free_true = np.empty((n_quarters, 2))
for t in range(-100, n_quarters):  # the first 100 quarters are burn-in
    v = c_true + A_true @ v + chol_true @ rng.standard_normal(2)
    if t >= 0:
        shift_free_true[t] = v
observed = shift_free_true + after_break[:, None] * shift_true

# %% mystnb={"image": {"alt": "Simulated quarterly output growth and inflation from 1975 to 2024; output growth steps down and inflation steps up at the first quarter of 2005."}}
fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
for ax, name, column in zip(axes, ["Output growth (%)", "Inflation (%)"], observed.T, strict=True):
    ax.plot(index, column, color=plotting.COLORS.body, linewidth=0.9)
    ax.axvline(pd.Timestamp("2005-01-01"), color=plotting.COLORS.oxblood, linewidth=1.2, linestyle="--")
    ax.set_ylabel(name)
plotting.serif_title("Simulated series; the dashed line marks the level shift", axes[0])
fig.tight_layout()

# %% [markdown]
# ## Compile the VAR once
#
# `VAR.compile_for_numpyro` accepts the arguments of `VAR.build_in_model` except `endog`, which
# the NumPyro model supplies at call time. Without `endog` at compile time, three requirements
# differ from `VAR.fit`:
#
# - `lags` must be an integer, because automatic lag selection requires data.
# - `endog_scales` is required: the Minnesota prior uses these per-series scales to set prior
#   standard deviations on cross-lag coefficients. `VAR.fit` estimates them via
#   `ar1_residual_sd` (the residual standard deviation of a univariate one-lag autoregression
#   per series); here we compute and pass them directly.
# - `exog` (optional contemporaneous external regressors) is fixed at compile time because
#   exogenous coefficient priors scale with each regressor's sample standard deviation; here we
#   pass `exog=None`.
#
# The call builds the PyMC graph and compiles it to JAX once; NumPyro then reuses those JAX
# functions on every trace.
#
# The `VAR` specification matches `VAR.fit`, prior included. A **Minnesota prior** shrinks lag
# coefficients towards a simple benchmark, controlled by `tightness` (see
# [The Minnesota Prior, From Scratch](minnesota-prior.py)). Because the default `tightness` of
# 0.1 would shrink these cross-lag coefficients close to zero, we loosen it to 0.5.

# %%
spec = VAR(lags=1, prior=MinnesotaPrior(tightness=0.5))
block = spec.compile_for_numpyro(exog=None, n_lags=1, endog_names=names, endog_scales=ar1_residual_sd(observed))
block.numpyro_site_names

# %% [markdown]
# The block declares four NumPyro sample sites, one per unconstrained PyMC parameter
# (`sigma_sd_log__`, for example, holds the log innovation standard deviations). Each site
# carries an improper flat prior in NumPyro; the compiled log-density supplies the VAR's
# priors, its likelihood, and PyMC's Jacobian adjustments for unconstrained transforms.
#
# ## Write the NumPyro model
#
# The NumPyro model owns the level shift: it draws $\delta$ from a $\mathcal{N}(0, 2^2)$ prior
# on each series, subtracts $\delta \, s_t$ from the observed data, and passes the shift-free
# series to `block`. Calling `block(shift_free)`:
#
# 1. declares the VAR's four unconstrained sample sites,
# 2. adds the VAR's log-density at `shift_free` via `numpyro.factor`, and
# 3. records the lag coefficients `B`, the `intercept`, and the Cholesky factor `L` of the
#    innovation covariance (the **recorded quantities**) via `numpyro.deterministic`, under the
#    names `VAR.fit` uses (the **posterior schema**).
#
# It returns those quantities for use elsewhere in the model.

# %%
def model(observed, after_break):
    shift = numpyro.sample("shift", dist.Normal(0.0, 2.0).expand([2]).to_event(1))
    shift_free = observed - after_break[:, None] * shift
    block(shift_free)


# %% [markdown]
# ## Sample with NumPyro's NUTS
#
# NumPyro sets starting values on the sampler rather than inside the model. `block.initial_point`
# holds PyMC's starting point by site name, and `init_to_value` initialises the VAR sites
# there; for `shift` (absent from that dictionary), it falls back to NumPyro's default uniform
# draw between −2 and 2. We run 4 chains of 1,000 draws after 1,000 warm-up iterations (2
# chains of 50 draws after 200 warm-up iterations when `IMPULSO_DOCS_CI=1`).

# %%
if ci:
    num_warmup, num_samples, num_chains = 200, 50, 2
else:
    num_warmup, num_samples, num_chains = 1000, 1000, 4

kernel = NUTS(model, init_strategy=init_to_value(values=block.initial_point))
mcmc = MCMC(
    kernel,
    num_warmup=num_warmup,
    num_samples=num_samples,
    num_chains=num_chains,
    chain_method="sequential",
    progress_bar=False,
)
start = time.perf_counter()
mcmc.run(jax.random.key(0), observed, after_break)
print(f"Sampling took {time.perf_counter() - start:.0f} seconds.")
print(f"Divergent transitions: {int(mcmc.get_extra_fields()['diverging'].sum())}")

# %% [markdown]
# ## Hand the posterior to `FittedVAR`
#
# `FittedVAR.from_posterior` checks `B` and `intercept` by dimension name, whereas NumPyro
# arrays carry unnamed axes. Passing chain-grouped samples to `block.posterior_from_samples`
# names the leading axes `chain` and `draw`, attaches PyMC's dimension names and coordinate
# labels to each recorded quantity, and keeps custom sites (here `shift`) under their own
# names.

# %%
samples = mcmc.get_samples(group_by_chain=True)
posterior = block.posterior_from_samples(samples)
az.summary(posterior, var_names=["shift", "B", "intercept"])

# %% [markdown]
# In a full 4-chain run, the posterior of `shift` centres near the true breaks of −1.0 and 1.5
# percentage points, and `B` centres near `A_true` (CI smoke previews run only 50 draws per
# chain and are less precise).
#
# `FittedVAR.from_posterior` also requires a `VARData` matching the block's `endog_names`.
# Because `shift_free` varied with `shift` across draws, we supply the shift-free series at the
# posterior mean of `shift`. Impulse responses use only posterior parameters, whereas forecasts
# and historical decompositions condition on that `VARData` and therefore describe the
# shift-free series.
#
# Pass `error_dist=spec.resolved_error_dist` so `FittedVAR` preserves heavy-tailed error
# settings when present; see
# {py:meth}`CompiledNumPyroBlock.posterior_from_samples <impulso.numpyro_block.CompiledNumPyroBlock.posterior_from_samples>`.

# %%
shift_mean = np.asarray(samples["shift"]).mean(axis=(0, 1))
data = VARData(endog=observed - after_break[:, None] * shift_mean, endog_names=names, index=index)
fitted = FittedVAR.from_posterior(posterior, data, n_lags=1, error_dist=spec.resolved_error_dist)
fitted

# %% [markdown]
# ## Impulse responses
#
# From here, every `FittedVAR` method works identically to `VAR.fit`. Because reduced-form
# innovations $\varepsilon_t$ covary within a quarter, isolating structural shocks requires an
# identification scheme. A **Cholesky factorisation** of $\Sigma$ with output growth ordered
# first lets an output-growth shock move inflation contemporaneously while ruling out
# same-quarter feedback from inflation onto output growth. We plot the **impulse response** of
# each series to a one-standard-deviation shock over 12 quarters: the shaded band shows the 89%
# highest-density interval, and the dashed line shows the simulated truth $A^h P$ at horizon
# $h$, where $P$ is the lower-triangular Cholesky factor of $\Sigma$.

# %% mystnb={"image": {"alt": "Two-by-two grid of impulse responses over 12 quarters for output growth and inflation, with posterior median, 89% band, and the true response as a dashed line."}}
horizon = 12
irf = fitted.set_identification_strategy(Cholesky(ordering=names)).impulse_response(horizon=horizon)
fig = irf.plot()

true_irf = np.stack([np.linalg.matrix_power(A_true, h) @ chol_true for h in range(horizon + 1)])
for i in range(2):  # response
    for j in range(2):  # shock
        fig.axes[2 * i + j].plot(
            range(horizon + 1), true_irf[:, i, j], color=plotting.COLORS.ink, linestyle="--", linewidth=1.0
        )

# %% [markdown]
# ## Latent endogenous series
#
# A **latent endogenous series** has no observed data; the VAR generates it from its own
# equation. Compiled NumPyro blocks support latent series via `latent_names` and
# `latent_init_sigma`, matching `VAR.build_in_model`, with four additions:
#
# - List latent series first in `endog_names`, and pass only the trailing observed columns to
#   `block`.
# - Pass `n_endog_rows` (the row count of `endog`), because JAX requires a static length when
#   compiling generated latent paths; every call must match that length.
# - Initialise the sampler with `init_to_value(values=block.initial_point)`. When the own-lag
#   prior mean of a latent series lies outside the stationary region (where generated paths stay
#   bounded instead of exploding), PyMC's starting point moves the lag coefficients inside it.
#   For a stationary latent deviation, set its own-lag prior mean to 0 via
#   `MinnesotaPrior(own_lag_mean=...)`.
# - Give `FittedVAR.from_posterior` a `VARData` with a plug-in column for each latent series
#   ahead of the observed columns, such as the posterior mean of `latent`.
#
# As in PyMC, the block constrains the latent-on-latent lag coefficients to the stationary
# region. With one latent series and one lag, the latent own lag gets a Normal prior truncated
# to (−1, 1). Otherwise, the `latent_stationarity` PyMC Potential sets the log-density to
# $-\infty$ outside the stationary region via a non-symmetric eigendecomposition, which JAX
# does not support on TPUs; see
# {py:meth}`VAR.compile_for_numpyro <impulso.spec.VAR.compile_for_numpyro>`.
#
# ## What the compiled NumPyro block cannot do
#
# - **Prior predictive sampling of the VAR:** Unconstrained sample sites carry no NumPyro prior
#   distribution, so `numpyro.infer.Predictive` cannot draw VAR parameters from the prior.
# - **`numpyro.handlers.do` on VAR parameters:** `do` ignores deterministic quantities such as
#   `B` and cannot strip a parameter's prior from the compiled log-density.
# - **Varying exogenous regressors:** `exog` is fixed at compile time.
# - **Embedded-path restrictions:** Because `endog` is symbolic at compile time, the VAR
#   requires an integer `lags`, constant volatility, `endog_scales`, and (with latent series)
#   Gaussian errors.
#
# ## Summary
#
# 1. **Compile** the VAR once with `VAR.compile_for_numpyro`, outside the NumPyro model.
# 2. **Call** the compiled block inside NumPyro on observed or model-computed endogenous
#    series.
# 3. **Sample** with NumPyro's NUTS, initialising at `block.initial_point`.
# 4. **Convert** chain-grouped draws with `block.posterior_from_samples` and wrap them via
#    `FittedVAR.from_posterior`, passing `VARData` and `error_dist=spec.resolved_error_dist`.
# 5. **Analyse** with `FittedVAR` tools: impulse responses, forecasts, forecast error variance
#    decompositions, and historical decompositions.
#
# ADR-0018 explains why Impulso compiles the PyMC definition to JAX rather than maintaining a
# second VAR implementation in NumPyro.
