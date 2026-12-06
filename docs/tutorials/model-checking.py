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
# # Model Checks and Validation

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
# Following {cite:t}`gelman2020` and {cite:t}`gabry2019`, checking a Bayesian vector
# autoregression (VAR) has four stages: pretest the series before specifying the model,
# simulate from the prior before sampling, audit the sampler after fitting, and compare
# posterior predictions with observed data. Each stage runs quickly and catches a distinct
# failure, from misspecified trends to slow mixing.
#
# We run all four stages on monthly US macroeconomic data, where unit-root tests conflict and
# default sampler settings fail to mix. Reference guides cover the same APIs in
# [Testing for Stationarity and Cointegration](../how-to/stationarity-testing.md) and
# [Prior and Posterior Predictive Checks](../how-to/predictive-checks.md).
#
# The stationarity pretests require the `diagnostics` extra
# (`pip install "impulso[diagnostics]"`), which installs `statsmodels`.

# %%
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import (
    VAR,
    VARData,
    adf_test,
    integration_order,
    johansen_test,
    kpss_test,
    select_lag_order,
)
from impulso.samplers import NUTSSampler

plotting.use_ledger_style()

# %% [markdown]
# ## The data
#
# We use the three-variable US monetary policy dataset from the
# [Monetary Policy Analysis tutorial](monetary-policy.py): industrial production (`output`)
# and the consumer price index (`prices`), each in $100 \times \log$ units (a 1-unit move is
# approximately 1%), alongside the effective federal funds rate (`rate`) in percentage points.
# The sample holds 516 monthly observations from January 1965 to December 2007 (43 years).

# %% mystnb={"figure": {"caption": "Monthly US monetary policy series, 1965–2007. Output and prices trend upwards, whereas the federal funds rate stays between 0.98% and 19.10% with persistent swings.", "name": "checking-raw-data"}, "image": {"alt": "Three stacked monthly time series, 1965–2007: log industrial production and log CPI trend upwards while the federal funds rate swings between 0.98% and 19.10% with high persistence."}} tags=["remove-input"]
df = pd.read_csv("data/monetary_policy.csv", index_col="date", parse_dates=True)
df = df.loc[:"2007-12"]

fig, axes = plt.subplots(3, 1, figsize=(8, 5.5), sharex=True)
labels = {
    "output": "Log Industrial Production (x100)",
    "prices": "Log CPI (x100)",
    "rate": "Federal Funds Rate (%)",
}
for ax, col in zip(axes, df.columns, strict=True):
    ax.plot(df.index, df[col], linewidth=1, color=plotting.COLORS.body)
    ax.set_ylabel(labels[col], fontsize=9)
_ = plotting.serif_title("U.S. Monetary Policy Data (1965-2007)", axes[0])

# %%
data = VARData.from_df(df, endog=["output", "prices", "rate"])

# %% [markdown]
# ## Step 1: pretest the data
#
# Before specifying a VAR, test whether each series is **stationary** (fluctuating around a
# stable mean or trend) or has a **unit root** (wandering like a random walk, where shocks
# accumulate permanently). A VAR in **levels** models the raw series; a VAR in **differences**
# models month-to-month changes. Pretests diagnose persistence and shared trends so we choose
# deliberately.
#
# ### Unit-root tests
#
# The Augmented Dickey–Fuller (ADF) test ({cite:t}`dickeyFuller1979`) sets a unit root as its
# null hypothesis, so a small p-value supports stationarity. Because `output` and `prices` trend
# upwards, we include a constant and linear trend under the alternative (`regression="ct"`); a
# constant-only benchmark biases trending series towards non-stationarity.

# %%
adf = adf_test(data, regression="ct")
adf.summary()

# %% [markdown]
# At the 5% level, ADF rejects a unit root for `output` ($p = 0.018$) and `rate` ($p = 0.026$),
# but not for `prices` ($p = 0.924$).
#
# The KPSS test ({cite:t}`kwiatkowski1992`) reverses the hypotheses: its null is stationarity,
# so rejection points towards a unit root. Running both tests together guards against ADF's low
# power on persistent stationary series.

# %%
kpss = kpss_test(data, regression="ct")
kpss.summary()

# %% [markdown]
# KPSS rejects stationarity for all three series ($p \le 0.01$); `pvalue_bounded=True` marks
# each value as sitting on the lower boundary of the critical-value table. ADF and KPSS thus
# disagree on `output` and `rate`, as often happens in finite samples when an autoregressive
# root near 0.98 mimics a unit root. See [Stationarity pitfalls](../how-to/climate-pitfalls.md)
# for resolving conflicting tests.
#
# ### Integration order
#
# A series is **integrated of order $d$**, written I($d$), when $d$ rounds of differencing make
# it stationary. `integration_order` automates this difference-and-retest loop, stopping once
# ADF rejects a unit root and recording KPSS as a cross-check:

# %%
orders = integration_order(data, max_order=2, regression="ct")
print(f"order: {orders.order}")
print(f"d_max: {orders.d_max}")
print(f"inconclusive: {orders.inconclusive}")
orders.summary()

# %% [markdown]
# All three variables appear in `inconclusive`:
#
# - `output` and `rate` stop at $d = 0$ (`joint_status = "conflicting"`) because both tests
#   reject.
# - `prices` remains `unit_root` in first differences (ADF $p = 0.062$ at $\alpha = 0.05$,
#   reflecting persistent monthly inflation) and stops at $d = 2$, where KPSS still rejects
#   ($p = 0.042$, `conflicting`). Whether the US price level is I(1) or I(2) remains unsettled
#   in the literature, and 43 years of monthly data leave it open.
#
# In summary, `prices` is non-stationary, while `output` and `rate` are too persistent to
# classify cleanly. Treat `order` as diagnostic evidence paired with domain judgement.
#
# ### Cointegration
#
# Non-stationary series are **cointegrated** when a stationary linear combination links them,
# meaning they share stochastic trends and move together in the long run. Differencing every
# series destroys those long-run ties. The Johansen test ({cite:t}`johansen1991`) estimates the
# **cointegration rank** $r$, the number of long-run relationships. Because it uses lagged
# differences, we first pick a VAR lag order $p$ via information criteria and pass
# `k_ar_diff = p - 1`:

# %%
ic = select_lag_order(data, max_lags=12)
print(f"AIC selects {ic.aic}, BIC selects {ic.bic}, HQ selects {ic.hq}")

p = ic.hq
johansen = johansen_test(data, det_order=0, k_ar_diff=p - 1)
print(
    f"rank (trace): {johansen.rank}, rank (max eigenvalue): {johansen.rank_max_eigen}"
)
johansen.summary()

# %% [markdown]
# The information criteria split as expected: AIC selects 12 lags, BIC selects 2, and
# Hannan–Quinn chooses 3. At $p = 3$ (`k_ar_diff=2`), both Johansen statistics (trace and
# maximum eigenvalue) indicate cointegration rank 2: two long-run relationships link the three
# series, leaving one common stochastic trend.
#
# ### The decision: fit in levels
#
# Three points favour a levels VAR. First, the series are non-stationary or nearly so. Second,
# cointegration means differencing every variable would discard their two long-run ties. Third,
# {cite:t}`simsStockWatson1990` proved Bayesian inference in a levels VAR remains valid with
# unit roots. The **Minnesota prior** ({cite:t}`doan1984`) suits this setting by shrinking each
# variable's own first lag towards 1 (a random walk) and higher or cross-variable lags towards
# 0. We specify a VAR(3) in levels with a Minnesota prior.

# %%
spec = VAR(lags=3, prior="minnesota")

# %% [markdown]
# ## Step 2: check the prior before sampling
#
# A **prior predictive check** simulates data from the prior alone, before seeing the
# likelihood, to verify that the model produces values on a plausible scale
# ({cite:t}`gelmanMengStern1996`; {cite:t}`gabry2019`). `VAR.prior_predictive` samples the exact
# model graph that `fit` uses, ensuring the checked prior matches the fitted model:

# %% mystnb={"image": {"alt": "Prior predictive check for the funds rate: 50 prior draws form a wide band that comfortably contains the observed density."}}
prior = spec.prior_predictive(data, draws=500, random_seed=0)
pc = az.plot_ppc_dist(
    prior,
    group="prior_predictive",
    num_samples=50,
    coords={"var": ["rate"]},
    visuals={"observed_dist": {}},  # ArviZ omits the observed overlay on prior checks by default
)
_ = plt.xlim(-250, 250)  # a few HalfCauchy-scale draws reach the tens of thousands

# %% [markdown]
# The 50 prior draws for `rate` enclose the observed distribution without sprawling across
# unrealistic orders of magnitude. To quantify coverage across all three series, we compute the
# 95% prior predictive interval. We use quantiles rather than means and standard deviations
# because Impulso's default HalfCauchy scale prior has no finite moments (see the
# [predictive-checks how-to](../how-to/predictive-checks.md)).

# %%
prior_draws = prior.prior_predictive["obs"].values[0]  # (draws, time, var)
lower, upper = np.quantile(prior_draws, [0.025, 0.975], axis=0)
observed = prior.observed_data["obs"].values

coverage = ((observed >= lower) & (observed <= upper)).mean()
width = np.median(upper - lower)
print(
    f"95% prior band covers {coverage:.1%} of the data; median band width {width:.0f}"
)

# %% [markdown]
# The 95% prior band covers 100% of the 513 post-lag observations across all three series, with
# a median width of 357 units against observed values from 0.98 to 535.40. That prior contains
# the data without wasting effort in implausible regions. Had the band excluded observed data,
# the prior would fight the likelihood, signalling a need to retune the Minnesota
# hyperparameters before running MCMC (see
# [The Minnesota Prior, From Scratch](minnesota-prior.py) for `tightness`).
#
# ## Step 3: fit, then interrogate the sampler
#
# `fit` samples the posterior with the No-U-Turn Sampler (NUTS), an adaptive variant of
# Hamiltonian Monte Carlo (HMC) ({cite:t}`hoffmanGelman2014`). HMC uses posterior gradients to
# explore high-dimensional spaces efficiently and flags sampling failures through built-in
# diagnostics ({cite:t}`betancourt2017`). After every fit we check four diagnostics in order:
# divergences, $\widehat{R}$, effective sample size (ESS), and energy.
#
# We begin with 4 chains of 1,500 warm-up and 1,500 sampling draws in `nutpie`, using default
# diagonal mass-matrix adaptation:

# %%
if ci:
    sampler = NUTSSampler(
        draws=50, tune=500, chains=2, cores=1, target_accept=0.9, random_seed=123
    )
else:
    sampler = NUTSSampler(
        draws=1500,
        tune=1500,
        chains=4,
        cores=4,
        target_accept=0.9,
        random_seed=123,
        nuts_sampler="nutpie",
    )

fitted = spec.fit(data, sampler=sampler)

# %% [markdown]
# :::{admonition} Smoke renders
# :class: warning
# In CI smoke renders (`IMPULSO_DOCS_CI=1`), this notebook runs 2 chains of 50 draws after 500
# warm-up iterations, so printed diagnostics differ from the full render described in the text.
# :::
#
# ### Divergences
#
# HMC simulates Hamiltonian trajectories in discrete numerical steps (leapfrog integration). A
# **divergence** occurs when a trajectory breaks down in sharp posterior curvature, leaving that
# region under-explored and biasing estimates ({cite:t}`betancourt2017`). We require zero
# divergences:

# %%
print(f"divergences: {int(fitted.idata.sample_stats.diverging.sum())}")

# %% [markdown]
# The sampler records zero divergences. That clears the first gate, though slow mixing and chain
# disagreement can occur without tripping the integrator.
#
# ### $\widehat{R}$ and effective sample size
#
# For each of the 54 model parameters and deterministic entries,
# `az.summary(kind="diagnostics")` reports four quantities:
#
# - **`r_hat`:** rank-normalised split-$\widehat{R}$ ({cite:t}`vehtari2021`, refining
#   {cite:t}`gelmanRubin1992`), comparing within-chain and between-chain variance. At convergence
#   it equals 1; values above 1.01 indicate chain disagreement.
# - **`ess_bulk`:** effective number of independent draws in the posterior bulk, governing the
#   precision of means and medians.
# - **`ess_tail`:** effective number of independent draws at the 5% and 95% quantiles, governing
#   credible-interval endpoints.
# - **`mcse_mean` / `mcse_sd`:** Monte Carlo standard errors of the posterior mean and standard
#   deviation implied by those ESS values.
#
# {cite:t}`vehtari2021` recommend at least 400 effective draws across 4 chains (100 per chain).
# Rather than inspect all 54 rows by hand, we filter for violations:

# %%
summ = az.summary(fitted.idata, kind="diagnostics", round_to="none")
flagged = summ[(summ["r_hat"] > 1.01) | (summ["ess_bulk"] < 400)]
print(f"{len(flagged)} of {len(summ)} parameters flagged")
flagged.sort_values("r_hat", ascending=False).head(8)

# %% [markdown]
# The fit fails. In the full render, $\widehat{R}$ reaches 1.13 with bulk ESS in the low dozens,
# concentrated in the `prices` equation's own lags (`B[prices, L1.prices]`, `L2.prices`, and
# `L3.prices`) and neighbouring lag coefficients. A trace plot exposes the failure: instead of
# overlapping like stationary white noise, the four chains settle at different locations and
# drift slowly across iterations:

# %% mystnb={"image": {"alt": "Trace plots for two prices-equation coefficients: chains disagree on location and wander slowly, the visual signature of poor mixing."}}
az.plot_trace_dist(
    fitted.idata,
    var_names=["B"],
    coords={"var": ["prices"], "coeff": ["L1.prices", "L2.prices"]},
)

# %% [markdown]
# ### The energy diagnostic
#
# `az.plot_energy` compares the marginal Hamiltonian energy distribution with its step-to-step
# transitions. When the two diverge (Bayesian fraction of missing information, BFMI, below 0.3),
# the sampler explores energy levels too slowly to reach the posterior tails
# ({cite:t}`betancourt2017`):

# %% mystnb={"image": {"alt": "Energy diagnostic plot: marginal and transition energy distributions overlap closely, so this check passes."}}
az.plot_energy(fitted.idata)

# %% [markdown]
# The marginal and transition energy distributions overlap closely (BFMI near 1), so this check
# passes. Running all four checks together separates failure modes: clean divergences and energy
# alongside poor $\widehat{R}$ and ESS diagnose slow mixing rather than pathological curvature.
#
# ### Fixing slow mixing
#
# Mixing stalls because a levels VAR uses lagged copies of near-random-walk series: `prices` at
# lags 1, 2, and 3 move almost in lockstep. Their sum is well identified, yet each individual
# coefficient is weakly identified, stretching the posterior into narrow, correlated ridges.
# Default NUTS adapts only a *diagonal* mass matrix, rescaling parameters independently and
# missing those correlations. Enabling `nutpie`'s low-rank modified mass matrix adapts along the
# dominant correlated directions during warm-up:

# %%
if ci:
    sampler = NUTSSampler(
        draws=50,
        tune=500,
        chains=2,
        cores=1,
        target_accept=0.9,
        random_seed=123,
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )
else:
    sampler = NUTSSampler(
        draws=1500,
        tune=1500,
        chains=4,
        cores=4,
        target_accept=0.9,
        random_seed=123,
        nuts_sampler="nutpie",
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )

fitted = spec.fit(data, sampler=sampler)

summ = az.summary(fitted.idata, kind="diagnostics", round_to="none")
flagged = summ[(summ["r_hat"] > 1.01) | (summ["ess_bulk"] < 400)]
print(f"divergences: {int(fitted.idata.sample_stats.diverging.sum())}")
print(f"{len(flagged)} of {len(summ)} parameters flagged")
print(
    f"max r_hat: {summ['r_hat'].max():.3f}, min ess_bulk: {summ['ess_bulk'].min():.0f}"
)

# %% [markdown]
# In the full render every diagnostic clears: zero divergences, $\widehat{R} = 1.00$ across all
# 54 rows, and minimum bulk ESS in the thousands. A **rank plot** ({cite:t}`vehtari2021`)
# verifies mixing on the two worst-performing coefficients from the default fit. When chains mix
# well, ranking all pooled draws distributes each chain uniformly across ranks, so each chain's
# Δ-ECDF line (its rank ECDF minus the uniform CDF) stays near zero, inside the shaded band:

# %% mystnb={"image": {"alt": "Rank Δ-ECDF plots for the previously worst coefficients: every chain's line stays near zero inside the shaded confidence band, confirming the low-rank mass matrix fixed the mixing."}}
az.plot_rank(
    fitted.idata,
    var_names=["B"],
    coords={"var": ["prices"], "coeff": ["L1.prices", "L2.prices"]},
)

# %% [markdown]
# :::{admonition} Going deeper
# :class: note
# These four diagnostics form the essential baseline. For MCSE-aware reporting, chain-splitting
# diagnostics, and folded $\widehat{R}$, see the
# [ArviZ API reference](https://python.arviz.org/en/stable/api.html) ({cite:t}`kumar2019`),
# {cite:t}`vehtari2021`, and {cite:t}`betancourt2017`.
# :::
#
# ## Step 4: check the fit against the data
#
# Convergence confirms that the sampler explored the posterior accurately; next we test whether
# the fitted model reproduces the data. A **posterior predictive check** simulates replicated
# datasets from the posterior and compares them with the observed series
# ({cite:t}`gelmanMengStern1996`). Each replicate predicts one month ahead from observed lags,
# matching the conditional likelihood of the VAR and the format `az.plot_ppc_dist` expects:

# %% mystnb={"image": {"alt": "Posterior predictive check for the funds rate: replicate densities track the observed density closely."}}
ppc = fitted.posterior_predictive(seed=0)
pc = az.plot_ppc_dist(ppc, num_samples=100, coords={"var": ["rate"]})

# %% [markdown]
# The 100 posterior predictive densities closely track the observed `rate` distribution,
# contracting sharply from the wide prior envelope above. Next we compute 95% quantile coverage
# across all three variables:

# %%
rep = ppc.posterior_predictive["obs"].values  # (chain, draw, time, var)
flat = rep.reshape(-1, *rep.shape[2:])  # (chain*draw, time, var)
lower, upper = np.quantile(flat, [0.025, 0.975], axis=0)
observed = ppc.observed_data["obs"].values

pooled = ((observed >= lower) & (observed <= upper)).mean()
per_var = ((observed >= lower) & (observed <= upper)).mean(axis=0)
print(f"95% band covers {pooled:.1%} of observations")
for name, cov in zip(data.endog_names, per_var, strict=True):
    print(f"  {name}: {cov:.1%}")

# %% mystnb={"figure": {"caption": "Observed series against the one-step-ahead 95% posterior predictive band (1965–2007). Because predictions condition on the preceding 3 months, the band tracks each series tightly; well-calibrated intervals leave roughly 5% of points outside.", "name": "checking-ppc-bands"}, "image": {"alt": "Three stacked panels, 1965–2007, showing observed output, prices, and federal funds rate against one-step-ahead 95% posterior predictive bands that track each series closely, with roughly 5% of points falling outside and visible volatility spikes in the funds rate around 1980."}} tags=["remove-input"]
time = df.index[3:]
fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
for i, (ax, name) in enumerate(zip(axes, data.endog_names, strict=True)):
    ax.fill_between(
        time,
        lower[:, i],
        upper[:, i],
        color="C0",
        alpha=0.3,
        label="95% predictive band",
    )
    ax.plot(time, observed[:, i], color=plotting.COLORS.ink, linewidth=0.8, label="observed")
    ax.set_ylabel(labels[name], fontsize=9)
plotting.legend_right(axes[0])
_ = plotting.serif_title("Posterior predictive check, one-step-ahead", axes[0])

# %% [markdown]
# In the full render, the 95% band covers about 95% of observations overall and per variable,
# indicating calibrated uncertainty rather than over-confidence (well below 95%) or
# over-dispersion (near 100%). One limitation stands out in the `rate` panel: this VAR assumes
# constant innovation covariance (homoscedasticity), whereas funds-rate volatility surges during
# the early-1980s Volcker disinflation and pushes points outside the band. The
# [Stochastic Volatility tutorial](stochastic-volatility.py) relaxes that assumption.
#
# For residual diagnostics (subtracting the conditional mean under parameter uncertainty via
# `posterior_predictive(simulate_innovations=False)`) or attaching replicates to `fitted.idata`,
# see the [predictive-checks how-to](../how-to/predictive-checks.md).
#
# ## The checklist
#
# | When | Question | Tool |
# | --- | --- | --- |
# | Before specifying | Levels or differences? Shared trends? | `adf_test`, `kpss_test`, `integration_order`, `johansen_test` |
# | Before sampling | Can the prior produce plausible data? | `VAR.prior_predictive` + `az.plot_ppc_dist(group="prior_predictive")` |
# | After sampling | Did the sampler explore the posterior? | divergences, `az.summary(kind="diagnostics")`, `az.plot_trace_dist`, `az.plot_rank`, `az.plot_energy` |
# | After sampling | Does the model reproduce the sample? | `FittedVAR.posterior_predictive` + `az.plot_ppc_dist`, quantile coverage |
#
# No diagnostic proves a model right, yet each catches a distinct failure quickly. Run all four
# checks before forecasting, identifying structural shocks, or reporting results.
#
# ## What's next
#
# - **Forecasting:** generate multi-step forecasts from a validated model in the
#   [Forecasting tutorial](forecasting.py).
# - **Structural shocks:** identify causal responses in the
#   [Structural Analysis tutorial](structural-analysis.py).
# - **Time-varying volatility:** relax the constant-covariance assumption in the
#   [Stochastic Volatility tutorial](stochastic-volatility.py).
