# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The conjugate VAR: fast Bayesian estimation
#
# Impulso offers two estimators for a reduced-form **vector autoregression** (VAR), a linear
# system predicting each series from past values of all series. Both return a `FittedVAR`,
# so identification, impulse responses, forecast error variance decompositions (FEVDs), and
# forecasts share one downstream interface:
#
# - **The NUTS VAR (`VAR`):** places independent-Normal priors on lag coefficients and
#   samples the full posterior via the No-U-Turn Sampler (NUTS), a Hamiltonian Monte Carlo
#   (HMC) algorithm. It supports equation-specific shrinkage, stochastic volatility,
#   Student-$t$ errors, exogenous regressors, and custom priors, at the cost of sampling
#   every parameter by MCMC.
# - **The conjugate VAR (`ConjugateVAR`):** places a **Normal-Inverse-Wishart** (NIW) prior
#   on coefficients and residual covariance $(\beta, \Sigma)$. Because this prior is
#   conjugate to the Gaussian VAR likelihood, $(\beta, \Sigma)$ has a closed-form posterior.
#   MCMC samples only the Minnesota tightness $\lambda$, chosen from the data by marginal
#   likelihood following {cite:t}`giannoneLenzaPrimiceri2015`.
#
# We fit both estimators to a four-variable monthly Berlin climate system (1980–2024),
# compare speed and impulse responses, and select lag order by marginal likelihood.
#
# :::{admonition} Scope
# :class: note
# This tutorial compares the two constant-volatility estimators. For `ConjugateVAR` with a
# deterministic volatility break (its pandemic application), see
# [Estimating a VAR after March 2020](post-march-2020.py). ADR 0004 explains why
# `ConjugateVAR` is a sibling class to `VAR` rather than a mode of it.
# :::

# %% tags=["remove-cell"]
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["remove-cell"]
import os

# Smoke-render flag: IMPULSO_DOCS_CI=1 shrinks MCMC for fast CI builds.
ci = os.environ.get("IMPULSO_DOCS_CI") == "1"

# %%
import time

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import Cholesky, ConjugateVAR, MinnesotaPrior, NIWPrior, VAR, VARData, compare_evidence
from impulso.samplers import NUTSSampler

plotting.use_ledger_style()

# %% [markdown]
# ## Data: a German climate–energy system
#
# Temperature drives heating and cooling demand, solar radiation and wind set renewable
# supply, and rainfall feeds hydropower and agriculture. We use 540 monthly observations
# (January 1980 to December 2024, 45 years) for Berlin (52.52°N, 13.41°E) from the **ERA5
# reanalysis** of {cite:t}`hersbach2020`, a gridded climate reconstruction blending
# observations with a forecast model, via [Open-Meteo](https://open-meteo.com/).
#
# | Variable | ERA5 series (monthly mean of daily values) | Unit | Economic reading |
# |----------|--------------------------------------------|------|------------------|
# | `temperature` | `temperature_2m_mean` | °C | heating and cooling demand |
# | `radiation` | `shortwave_radiation_sum` | MJ/m² | solar-PV potential |
# | `wind` | `wind_speed_10m_mean` | km/h | wind-power potential |
# | `precipitation` | `precipitation_sum` | mm/day | hydropower and runoff |
#
# `scripts/fetch_berlin_climate.py` fetches this CSV from Open-Meteo's free archive without
# credentials; we read the committed file offline ({numref}`climate-raw`).

# %% mystnb={"figure": {"caption": "Raw monthly ERA5 series for Berlin, 1980–2024. Temperature and radiation follow a strong seasonal cycle; wind and precipitation vary irregularly.", "name": "climate-raw"}, "image": {"alt": "Four raw monthly Berlin climate series, 1980–2024: temperature and radiation follow a strong seasonal cycle; wind and precipitation vary irregularly."}} tags=["remove-input"]
raw = pd.read_csv("data/berlin_climate.csv", index_col="date", parse_dates=True)

fig, axes = plt.subplots(4, 1, figsize=(9, 6), sharex=True)
units = {"temperature": "°C", "radiation": "MJ/m²", "wind": "km/h", "precipitation": "mm/day"}
for ax, col in zip(axes, raw.columns, strict=True):
    ax.plot(raw.index, raw[col], linewidth=0.7, color=plotting.COLORS.body)
    ax.set_ylabel(f"{col}\n({units[col]})", fontsize=8)
_ = plotting.serif_title("Berlin climate — raw monthly means (1980–2024)", axes[0])

# %% [markdown]
# Temperature and radiation in {numref}`climate-raw` follow a strong annual cycle; fitting a
# VAR to raw levels wastes parameters re-learning the calendar. We model **anomalies**
# instead: each month minus its 1980–2024 calendar-month mean (its **climatology**), scaled
# to unit standard deviation. Standardisation yields mean-zero, stationary series
# ({numref}`climate-anomalies`) and expresses impulse responses in standard deviations.

# %%
climatology = raw.groupby(raw.index.month).transform("mean")
anomalies = raw - climatology
anomalies = (anomalies - anomalies.mean()) / anomalies.std()
anomalies.describe().round(2)

# %% mystnb={"figure": {"caption": "Standardised monthly anomalies for Berlin, 1980–2024, after removing calendar-month means.", "name": "climate-anomalies"}, "image": {"alt": "Four standardised monthly Berlin anomaly series, 1980–2024, centred on zero with seasonality removed."}} tags=["remove-input"]
fig, axes = plt.subplots(4, 1, figsize=(9, 6), sharex=True)
for ax, col in zip(axes, anomalies.columns, strict=True):
    ax.plot(anomalies.index, anomalies[col], linewidth=0.6, color=plotting.COLORS.oxblood)
    ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.8)
    ax.set_ylabel(col, fontsize=8)
_ = plotting.serif_title("Berlin climate — standardised anomalies", axes[0])

# %% [markdown]
# ## Fitting the conjugate VAR
#
# We fit 12 monthly lags (one year of dynamics), giving $4 \times 12 = 48$ lag coefficients
# plus 1 intercept per equation across 528 effective observations. The **Minnesota prior**
# of {cite:t}`doan1984` and {cite:t}`litterman1986` curbs overfitting by shrinking distant
# lags towards zero (`decay=2.0` scales prior variance as $1/l^2$ at lag $l$), governed by a
# single tightness $\lambda$. With `select=True`, `NIWPrior` selects $\lambda$ by marginal
# likelihood and samples its posterior by Metropolis following
# {cite:t}`giannoneLenzaPrimiceri2015`.

# %%
LAGS = 12
data = VARData.from_df(anomalies, endog=list(anomalies.columns))

conjugate_prior = NIWPrior(select=True, decay=2.0, cross_shrinkage=1.0)
start = time.perf_counter()
fitted_conjugate = ConjugateVAR(lags=LAGS, prior=conjugate_prior, draws=2000, tune=1000, seed=0).fit(data)
conjugate_seconds = time.perf_counter() - start

lambda_hat = float(fitted_conjugate.idata.posterior["lambda_"].median())
print(f"data-selected Minnesota tightness  lambda = {lambda_hat:.3f}")
print(f"conjugate fit wall-clock                  = {conjugate_seconds:.2f} s")

# %% [markdown]
# Conditional on each posterior draw of $\lambda$, `ConjugateVAR` draws the lag
# coefficients, intercepts, residual covariance, and base Cholesky factor in closed form.
#
# ## The same model by NUTS
#
# To isolate the estimator, we fit `VAR` with `NUTSSampler` at the conjugate median
# (`MinnesotaPrior(tightness=lambda_hat)`). Matching $\lambda$ leaves only the prior family
# (independent-Normal versus conjugate NIW) and the sampler to differ.

# %%
if ci:
    sampler = NUTSSampler(
        draws=50,
        tune=500,
        chains=1,
        cores=1,
        target_accept=0.9,
        random_seed=0,
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )
else:
    sampler = NUTSSampler(draws=1000, tune=1500, chains=2, cores=1, random_seed=0)

start = time.perf_counter()
fitted_nuts = VAR(lags=LAGS, prior=MinnesotaPrior(tightness=lambda_hat)).fit(data, sampler=sampler)
nuts_seconds = time.perf_counter() - start
print(f"NUTS fit wall-clock = {nuts_seconds:.2f} s")
az.summary(fitted_nuts.idata, var_names=["intercept"], kind="diagnostics")

# %% [markdown]
# ### Speed
#
# Both estimators fit the same 4-variable, 12-lag model. `ConjugateVAR` runs Metropolis on 1
# scalar ($\lambda$) and draws the remaining 206 parameters analytically; NUTS samples all
# 206 (192 lag coefficients, 4 intercepts, and 10 covariance parameters) jointly. On a full
# render, the conjugate fit runs at least an order of magnitude faster.

# %%
if ci:
    print("CI smoke mode: NUTS is shrunk to a few draws — these timings are NOT representative.")
else:
    print(
        f"conjugate: {conjugate_seconds:.2f} s | "
        f"NUTS: {nuts_seconds:.2f} s | "
        f"speed-up: {nuts_seconds / conjugate_seconds:.0f}x"
    )

# %% [markdown]
# ## Downstream parity: identical structural machinery
#
# Both estimators return a `FittedVAR`, so structural identification takes the same call.
# **Cholesky identification** factorises the residual covariance $\Sigma$ into a
# lower-triangular matrix under a chosen variable ordering: earlier variables affect later
# ones within the same month, whereas later variables feed back only with a lag.
#
# Ordering `radiation → temperature → wind → precipitation` treats solar radiation as
# unaffected within the month by temperature, wind, or rainfall, and rainfall as most
# responsive (see [Monetary Policy Analysis](monetary-policy.py) for ordering sensitivity).
# Holding this ordering fixed, we compute 24-month **impulse response functions** (IRFs) to
# one-standard-deviation shocks ({numref}`irf-conjugate`).

# %%
ordering = ["radiation", "temperature", "wind", "precipitation"]
irf_conjugate = fitted_conjugate.set_identification_strategy(Cholesky(ordering=ordering)).impulse_response(horizon=24)
irf_nuts = fitted_nuts.set_identification_strategy(Cholesky(ordering=ordering)).impulse_response(horizon=24)

# %% mystnb={"figure": {"caption": "Conjugate-VAR impulse responses (Cholesky) over 24 months: columns show shocks; rows show responses in standard deviations.", "name": "irf-conjugate"}, "image": {"alt": "Four-by-four grid of 24-month conjugate-VAR impulse responses under Cholesky identification, with posterior medians and credible bands for all 16 pairs."}} tags=["remove-input"]
fig = irf_conjugate.plot()
_ = fig.suptitle(
    "Conjugate VAR — impulse responses",
    y=1.02,
    fontfamily=plotting.SERIF_STACK,
    fontweight=600,
)

# %% [markdown]
# {numref}`irf-overlay` overlays both posteriors for two pairs (`radiation` to `temperature`
# and `temperature` to `wind`), showing medians and 90% highest-density intervals (HDIs).

# %%
def irf_band(irf_result, shock, response, prob=0.9):
    """Return (horizons, median, hdi_low, hdi_high) for one shock→response pair."""
    draws = irf_result.idata.posterior_predictive["irf"].sel(shock=shock, response=response)
    median = draws.median(dim=("chain", "draw")).values
    hdi = az.hdi(draws, prob=prob, dim=["chain", "draw"])
    return np.arange(median.shape[0]), median, hdi.sel(ci_bound="lower").values, hdi.sel(ci_bound="upper").values


# %% mystnb={"figure": {"caption": "Conjugate versus NUTS impulse responses at matched tightness: medians (lines) and 90% highest-density intervals (shaded).", "name": "irf-overlay"}, "image": {"alt": "Two panels overlaying conjugate and NUTS impulse responses for radiation-to-temperature and temperature-to-wind shocks: medians track closely and 90% intervals overlap."}} tags=["remove-input"]
pairs = [("radiation", "temperature"), ("temperature", "wind")]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (shock, response) in zip(axes, pairs, strict=True):
    for result, color, label in [(irf_conjugate, "C0", "conjugate"), (irf_nuts, "C1", "NUTS")]:
        horizons, median, low, high = irf_band(result, shock, response)
        ax.plot(horizons, median, color=color, label=label)
        ax.fill_between(horizons, low, high, color=color, alpha=0.2)
    ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.8)
    plotting.serif_title(f"{shock} shock → {response}", ax)
    ax.set_xlabel("months")
    ax.legend()

# %% [markdown]
# Both estimators recover the same dynamics: a positive radiation shock warms temperature,
# and a positive temperature shock precedes calmer winds. Medians track closely and 90%
# intervals overlap. Small differences come from the priors: `NIWPrior` links prior variance
# symmetrically to $\Sigma$ (`cross_shrinkage=1.0`), whereas `MinnesotaPrior` uses
# independent Normal priors per equation (`cross_shrinkage=0.5` by default).

# %%
if not ci:
    correlations = [
        np.corrcoef(irf_band(irf_conjugate, shock, response)[1], irf_band(irf_nuts, shock, response)[1])[0, 1]
        for shock in ordering
        for response in ordering
    ]
    print(f"median-IRF shape correlation across all 16 shock/response pairs: {np.nanmean(correlations):.2f}")

# %% [markdown]
# ## Which lag order do the data prefer?
#
# Closed-form inference also gives each fit's log **marginal likelihood** (`fitted.evidence`),
# the log density of the data with coefficients and covariance integrated out. Integration
# penalises unused parameters automatically, so the ratio of two marginal likelihoods, their
# **Bayes factor**, measures how strongly the data favour one lag order over another.
#
# Comparing lag orders requires an identical response window. A VAR($p$) conditions on its
# first $p$ rows and scores the remaining $T - p$; untrimmed, VAR(1) scores 539 months while
# VAR(12) scores 528. Trimming to `anomalies.iloc[LAGS - p:]` aligns `p1`, `p6`, and `p12`
# on the same 528 months (January 1981 to December 2024), differing only in presample
# length. `compare_evidence` raises a `ValueError` on any mismatch.

# %%
comparison_draws = 50 if ci else 250
candidates = {}
for p in (1, 6, LAGS):
    aligned = VARData.from_df(anomalies.iloc[LAGS - p :], endog=list(anomalies.columns))
    candidates[f"p{p}"] = ConjugateVAR(
        lags=p,
        prior=NIWPrior(select=True, decay=2.0, cross_shrinkage=1.0),
        draws=comparison_draws,
        tune=comparison_draws,
        seed=0,
    ).fit(aligned)

# %%
evidence = compare_evidence(**candidates)
print(f"preferred lag order: {evidence.best}")
evidence.to_dataframe().round(3)

# %% [markdown]
# `log_bayes_factor` compares each model against `p1`, `log10_bayes_factor` converts that
# ratio to base 10 (the Kass and Raftery scale, where magnitudes above 2 signal decisive
# evidence), and `posterior_probability` normalises the evidences under equal prior weights
# (1/3 each). On these deseasonalised anomalies, `p1` leads `p6` by 28.1 log points
# (`log10_bayes_factor` of −12.2) and `p12` by 30.2 log points (`log10_bayes_factor` of
# −13.1): without the seasonal cycle, monthly Berlin weather has short memory, so extra lags
# add parameters faster than they improve fit. (We used 12 lags earlier to benchmark both
# estimators on a 206-parameter model.)
#
# Two caveats apply, both recorded on `ModelEvidence`. Each value conditions on the
# presample before January 1981 (1, 6, or 12 months), and with `select=True` each is
# evaluated at that fit's selected $\lambda$, yielding an empirical-Bayes Bayes factor
# rather than a marginal likelihood integrated over $\lambda$.
#
# ## When to reach for which
#
# Both estimators share the post-fitting pipeline (identification, IRFs, FEVDs, and
# forecasts), so the choice rests on the estimation assumptions you need.
#
# | Use `ConjugateVAR` when | Use `VAR` (NUTS) when |
# |-------------------------|-----------------------|
# | speed matters (hyperparameter selection, model comparison, or repeated refits) | you need per-equation or asymmetric cross-variable shrinkage |
# | you want $\lambda$ selected from the data via marginal likelihood | you need stochastic volatility, Student-$t$ errors, or exogenous regressors |
# | a symmetric NIW prior and constant (or deterministic-break) volatility suffice | you need custom or non-conjugate priors |
# | full MCMC over every parameter is too costly | you want HMC convergence diagnostics on every parameter |
#
# `ConjugateVAR` trades modelling flexibility for closed-form speed, analytical evidence,
# and data-selected shrinkage; `VAR` adds stochastic volatility, heavy-tailed errors,
# exogenous regressors, and equation-specific priors behind the same `FittedVAR` interface.
#
# ## References
#
# Full bibliographic details appear on the [project bibliography](../references.md) page.
