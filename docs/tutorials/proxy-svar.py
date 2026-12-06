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
# ```{eval-rst}
# .. meta::
#    :property=og:image: https://impulso.quantclimate.com/_static/proxy-svar-card.png
#    :property=og:image:alt: Posterior median and 68% band of the month-by-month impact of a one-standard-deviation oil supply news shock on the real oil price, 1974-2017.
#    :property=og:image:width: 2400
#    :property=og:image:height: 1260
#
# .. The width/height let a crawler lay out the large card on its first scrape
#    instead of guessing from a half-downloaded image. They are asserted, not
#    measured, so they must track the ``fig.savefig`` call near the end of this
#    notebook, which fixes the export at 2400 x 1260.
# ```
#
# # Oil supply news with an external instrument
#
# An OPEC announcement can move oil prices immediately without changing current production. On
# 14 December 2006, OPEC announced a cut of 500,000 barrels per day effective the following
# February; the oil price rose about 2% that day as traders priced in tighter future supply.
#
# {cite:t}`kaenzig2021` uses this timing to measure how the macroeconomy responds when
# expectations of future oil supply deteriorate. {cite:t}`kilian2009` shows that oil-price moves
# with different origins produce different macroeconomic effects: a current production shortfall
# forces users to draw down inventories, whereas news of a future shortfall encourages them to
# build inventories while oil remains available. Inventory movements therefore distinguish supply
# news from a current supply disruption.
#
# We reproduce Känzig's six-variable oil-market **vector autoregression (VAR)**, a linear system
# predicting each monthly series from past values of all six, and re-estimate it as a Bayesian
# model in Impulso. Announcement-day changes in oil futures prices serve as an **external
# instrument** (or **proxy**) {cite:p}`stockWatson2012,mertensRavn2013` that isolates a single
# structural shock, news about future oil supply, while leaving the other five shocks
# unidentified.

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
# ## How the announcement surprise identifies one shock
#
# A VAR first strips out movements predictable from past observations, leaving a vector of
# **reduced-form residuals**, $u_t$. Each residual mixes distinct economic forces: an
# unexpectedly high monthly oil price can reflect supply news, demand shifts, geopolitical
# events, or a combination of shocks. A structural VAR writes that mixture as
#
# $$
# u_t = P \varepsilon_t .
# $$
#
# Here $\varepsilon_t$ collects the six unobserved economic shocks, and each column of the
# impact matrix $P$ records how one shock moves all six variables on impact. Let $p_1$ denote
# the first column of $P$, the impact vector for the oil supply news shock $\varepsilon_{1t}$.
#
# Let $z_t$ denote the futures-price change around an OPEC announcement. It isolates
# $\varepsilon_{1t}$ under two assumptions {cite:p}`mertensRavn2013,stockWatson2018`:
#
# - **Relevance:** the announcement surprise moves with oil supply news, so
#   $\mathbb{E}[z_t \varepsilon_{1t}] = \phi \neq 0$.
# - **Exogeneity:** the surprise is uncorrelated with the other five structural shocks, so
#   $\mathbb{E}[z_t \varepsilon_{jt}] = 0$ for $j \neq 1$.
#
# Combining these two assumptions with $u_t = P \varepsilon_t$ yields the moment condition
#
# $$
# \mathbb{E}[z_t u_t] = P\, \mathbb{E}[z_t \varepsilon_t] = \phi\, p_1 .
# $$
#
# Because $\varepsilon_t$ is unobserved, an infinite family of impact matrices $P$ reproduces the
# same residual covariance matrix $\Sigma = P P^\top$. Multiplying $u_t$ by $z_t$ and taking
# expectations resolves that ambiguity for $p_1$: exogeneity eliminates every shock except oil
# supply news, while relevance keeps the remaining term non-zero. The sample covariance between
# the external proxy and the six VAR residuals therefore points along $p_1$, identifying the oil
# supply news direction in residual space.
#
# Because the proportionality constant $\phi$ is unknown, this covariance identifies the
# direction of $p_1$ without pinning down its length, making the shock's scale a normalisation
# choice. Following Känzig, we scale the shock to raise the real oil price by 10% on impact.
# With $p_1$ fixed, the fitted VAR lag coefficients propagate that impact forward month by month
# to produce **impulse response functions (IRFs)**.
#
# This design identifies only $p_1$: it requires no causal ordering among the six variables,
# unlike a recursive (Cholesky) factorisation, and imposes no sign or shape restrictions on any
# response. When inventories rise on impact and production falls only with a delay, the data
# reveal the timing of supply news without restrictions forcing that pattern.

# %%
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import VAR, VARData
from impulso.identification import ProxySVAR
from impulso.samplers import NUTSSampler

plotting.use_ledger_style()

# %% [markdown]
# ## Data: OPEC announcements and monthly macro variables
#
# Känzig constructs the proxy from 119 OPEC announcements across 1983–2017, recording for each
# the change in West Texas Intermediate (WTI) crude oil futures settlement prices from the prior
# trading day to the announcement day. Futures contracts capture expectations of future supply
# because OPEC production decisions typically take effect with a delay. This event-window design
# adapts high-frequency monetary policy identification, which extracts policy surprises from
# federal funds futures around Federal Open Market Committee meetings
# {cite:p}`kuttner2001,gertlerKaradi2015`. Provided the futures risk premium stays constant
# across the one-day window, the price change reflects a revision in the expected future oil
# price.
#
# Because exact OPEC release times are often unavailable and contents can leak ahead of
# publication, a one-day window gives markets time to absorb the statement while still admitting
# unrelated intraday news. High-frequency measurement therefore reduces contamination without
# guaranteeing exogeneity. Känzig tests this assumption with control days and a
# heteroscedasticity-based estimator; here we estimate the baseline external-instrument
# specification.
#
# Both data files come from Känzig's replication repository
# ([dkaenzig/replicationOilSupplyNews](https://github.com/dkaenzig/replicationOilSupplyNews)):
#
# - **VAR data (528 monthly observations, `1974M01–2017M12`):** the real oil price, world oil
#   production, world oil inventories, world industrial production, US industrial production,
#   and the US consumer price index (CPI). All six series enter as $100 \times \log(\cdot)$,
#   with the nominal oil price deflated by US CPI. Conditioning on 12 initial lags leaves 516
#   estimation months (`1975M01–2017M12`).
# - **Proxy (516 monthly observations, `1975M01–2017M12`):** the first principal component of
#   announcement-day changes in WTI futures prices across 1- to 12-month maturities. Futures
#   data begin in 1983. The series sums multiple announcements within a month and records
#   announcement-free months as 0 rather than missing.

# %% mystnb={"image": {"alt": "Time series of oil futures price surprises around OPEC announcements, 1975–2017: long stretches of zeros punctuated by isolated spikes of either sign."}}
data_df = pd.read_csv("data/kaenzig_data.csv", index_col=0, parse_dates=True)
instrument = pd.read_csv("data/kaenzig_instrument.csv", index_col=0, parse_dates=True)[
    "oil_surprise"
]

var_names_paper = [
    "Real oil price",
    "World oil production",
    "World oil inventories",
    "World industrial production",
    "U.S. industrial production",
    "U.S. CPI",
]
data = VARData(
    endog=data_df.values, endog_names=list(data_df.columns), index=data_df.index
)

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(instrument.index, instrument.values, lw=0.8)
ax.set_ylabel("Oil price expectation revision [%]")
plotting.serif_title("Oil futures surprises around OPEC announcements", ax)

# %% [markdown]
# The proxy is zero in 399 of the 516 months and non-zero in 117 (62 positive, 55 negative),
# starting in July 1983. Positive spikes mark announcements that raised futures prices, which
# Känzig interprets as adverse news about future supply: traders marked up expected prices in
# anticipation of tighter supply. Negative spikes mark announcements that raised expectations of
# future supply, pushing futures prices down.
#
# This series is a noisy measure of oil supply news. Announcement windows miss supply news
# arriving between OPEC meetings, such as pipeline outages or conflicts in producing regions,
# and each one-day window absorbs unrelated price movements. The estimator therefore uses the
# proxy solely to identify which linear combination of VAR residuals co-moves with OPEC news;
# the VAR then extracts the shock series and traces its propagation.
#
# ## First recover the published benchmark
#
# We first reproduce Känzig's frequentist benchmark in NumPy as a reference point.
# `_kaenzig_frequentist.py` estimates a 12-lag VAR in log levels by ordinary least squares
# (OLS), instruments the oil-price residual with the announcement surprise, and builds
# confidence bands via a moving-block bootstrap that resamples 24-month blocks of residuals and
# proxy values to preserve serial correlation.

# %%
from _kaenzig_frequentist import first_stage_f, proxy_var_kaenzig, var_ols

nsim = 50 if ci else 1000
freq = proxy_var_kaenzig(
    data_df.values,
    instrument.values,
    p=12,
    horizon=50,
    shock_size=10.0,
    nsim=nsim,
    seed=0,
)

_, U_ols = var_ols(data_df.values, 12)
print(
    f"First stage: F = {first_stage_f(instrument.values, U_ols[:, 0]):.2f}, "
    f"robust F = {first_stage_f(instrument.values, U_ols[:, 0], robust=True):.2f}"
)

# %% [markdown]
# Regressing the OLS oil-price residual on the proxy (the **first stage**) reproduces Känzig's
# published relevance statistics: $F = 22.67$ under constant error variance and $10.55$ under
# White's heteroscedasticity-consistent variance estimator (the second value above). The proxy
# explains 4.22% of the variance in the monthly oil-price residual. The conventional $F > 10$
# rule is only a rough screen against weak instruments, and White's statistic sits just above
# it; a high F-statistic also tests relevance alone, leaving exogeneity untested.
#
# ## What changes in the Bayesian version
#
# The specification stays fixed: six variables, 12 monthly lags, an intercept, and the same
# announcement proxy. Only the estimator for the reduced-form VAR and its uncertainty changes.
#
# | Step | Känzig's benchmark | Impulso version |
# |---|---|---|
# | VAR coefficients | Ordinary least squares | Bayesian posterior with a Minnesota prior |
# | Identification | One impact vector from the external instrument | External-instrument impact vector computed for every posterior draw |
# | Uncertainty | Moving-block bootstrap confidence bands | Posterior credible intervals, conditional on the observed proxy series |
#
# Among these changes, only the prior introduces economic structure. The **Minnesota prior**
# centres each equation on a univariate random walk, setting the first own-lag mean to 1 and
# all remaining lag means to 0, moving away from that centre only where the data warrant. With
# six variables and 12 lags, each equation contains 72 lag coefficients (432 across the system)
# estimated from 516 monthly observations, so shrinkage matters. By contrast, the
# `low_rank_modified_mass_matrix` setting passed to the No-U-Turn Sampler (NUTS) carries no
# economic assumption; it adapts the sampler's geometry to the strong posterior correlations
# among those 432 coefficients.
#
# As in the frequentist benchmark, the proxy enters only identification. Impulso computes the
# impact vector separately for each posterior draw, keeping the instrument outside the
# likelihood so the VAR data alone determine the reduced-form posterior.
# {cite:t}`caldaraHerbst2019` and {cite:t}`ariasRubioRamirezWaggoner2021` develop fully
# Bayesian proxy SVARs that model the instrument jointly with the VAR so it also updates the
# reduced-form posterior.

# %%
if ci:
    sampler = NUTSSampler(
        draws=50,
        tune=500,
        chains=1,
        cores=1,
        target_accept=0.9,
        random_seed=42,
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )
else:
    sampler = NUTSSampler(
        draws=1000,
        tune=1500,
        chains=2,
        cores=1,
        target_accept=0.9,
        random_seed=42,
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )

fitted = VAR(lags=12, prior="minnesota").fit(data, sampler=sampler)

summ = az.summary(fitted.idata, var_names=["B"], kind="diagnostics", round_to="none")
print(
    f"B coefficients: min ESS = {summ['ess_bulk'].min():.0f}, "
    f"median ESS = {summ['ess_bulk'].median():.0f}, "
    f"max r_hat = {summ['r_hat'].max():.3f}"
)
print(f"divergences: {int(fitted.idata.sample_stats['diverging'].sum())}")

# %% [markdown]
# The full run (2 chains of 1,000 draws after 1,500 warm-up iterations) reports 0 divergences,
# a large minimum bulk effective sample size (ESS), and a maximum $\hat{R}$ of 1.01, confirming
# clean chain convergence. See [Model Checks and Validation](model-checking.py) for what each
# diagnostic catches and how the low-rank mass-matrix setting resolves slow mixing in a levels
# VAR.
#
# `ProxySVAR` identifies the shock directly from the fitted posterior. For each draw, it
# reconstructs the monthly residuals, aligns dates via both `DatetimeIndex` objects, and
# computes their covariance with the announcement surprise. It drops months missing from the
# proxy index while keeping all 399 zero-valued months, since each zero records a month without
# an OPEC announcement.
#
# Setting `policy_variable="real_oil_price"` and `scale=10.0` orients adverse supply news to
# raise the real oil price by 10% on impact, matching Känzig's normalisation.

# %%
scheme = ProxySVAR(
    instrument=instrument,
    policy_variable="real_oil_price",
    shock_name="oil_supply_news",
    scale=10.0,
)
ivar = fitted.set_identification_strategy(scheme)
irf = ivar.impulse_response(horizon=50)

# %% [markdown]
# `ivar.shock_matrix()` stores summary first-stage diagnostics in its attributes, and
# `scheme.first_stage` returns the full posterior distribution. Because the instrument stays
# fixed while the reconstructed oil-price residual varies across posterior draws of the VAR
# coefficients, every draw implies its own first-stage F-statistic:

# %%
sm = ivar.shock_matrix()
{k: round(v, 2) for k, v in sm.attrs.items()}

# %% mystnb={"image": {"alt": "Histogram of the posterior first-stage F-statistic: all mass lies above the F=10 rule-of-thumb line, with the posterior median marked."}}
f_draws = scheme.first_stage(fitted.idata.posterior, data, n_lags=12).ravel()

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.hist(f_draws, bins=40, color=plotting.COLORS.oxblood, alpha=0.75)
ax.axvline(
    10,
    color=plotting.COLORS.ink,
    ls="--",
    lw=1,
    label="F = 10 rule of thumb",
)
ax.axvline(
    np.median(f_draws),
    color="C1",
    lw=1.5,
    label=f"posterior median = {np.median(f_draws):.1f}",
)
ax.set_xlabel("First-stage F")
plotting.serif_title("Posterior of instrument relevance", ax)
plotting.legend_below(ax, per_row=2)

# %% [markdown]
# Every posterior draw lies above $F = 10$, supporting instrument relevance. Because the proxy
# stays fixed across draws, this spread measures posterior uncertainty in the VAR coefficients
# alone (it does not resample the announcement series). Checking the full distribution matters
# because Impulso re-estimates the impact vector on every draw and divides by that draw's
# oil-price impact to enforce the 10% normalisation; weak first-stage draws would divide by a
# noisy near-zero denominator and inject extreme outliers into the credible intervals. With all
# draws clear of $F < 10$, the bands below reflect parameter uncertainty free from
# weak-instrument distortion.
#
# ## What follows adverse oil supply news?
#
# Below, the solid curve and shaded bands plot the Impulso posterior median with 68% and 90%
# credible intervals; the dashed curve and dotted lines overlay our NumPy reproduction of
# Känzig's OLS point estimate and moving-block-bootstrap confidence bands, the resampling scheme
# {cite:t}`jentschLunsford2019` recommend for proxy SVARs (1,000 replications here versus 10,000
# in the paper). Because Bayesian credible intervals and frequentist bootstrap bands answer
# different probability questions, the key check is whether both trace the same economic
# dynamics.

# %% mystnb={"image": {"alt": "Six-panel IRF grid: after adverse oil supply news, inventories build while production and output fall only later; Bayesian and OLS paths agree."}}
irf_draws = irf.idata.posterior_predictive["irf"].sel(shock="oil_supply_news")
med = irf_draws.median(dim=("chain", "draw")).values
q = {
    p: irf_draws.quantile(p, dim=("chain", "draw")).values
    for p in (0.05, 0.16, 0.84, 0.95)
}

horizon = np.arange(51)
fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True)
for j, (ax, name) in enumerate(zip(axes.ravel(), var_names_paper)):
    ax.fill_between(
        horizon,
        q[0.05][:, j],
        q[0.95][:, j],
        alpha=0.18,
        color="C0",
        label="Impulso 90%",
    )
    ax.fill_between(
        horizon,
        q[0.16][:, j],
        q[0.84][:, j],
        alpha=0.35,
        color="C0",
        label="Impulso 68%",
    )
    ax.plot(horizon, med[:, j], color="C0", lw=1.8, label="Impulso median")
    ax.plot(horizon, freq.irf[:, j], color="C1", lw=1.5, ls="--", label="Känzig point")
    for lo, hi in (freq.bands68, freq.bands90):
        ax.plot(horizon, lo[:, j], color="C1", lw=0.8, ls=":")
        ax.plot(horizon, hi[:, j], color="C1", lw=0.8, ls=":")
    ax.axhline(0, color=plotting.COLORS.hairline, lw=0.6)
    plotting.serif_title(name, ax, fontsize=11)
    ax.set_xlim(0, 50)
    if j >= 3:
        ax.set_xlabel("Months")
    if j % 3 == 0:
        ax.set_ylabel("%")
axes[0, 0].legend()
fig.suptitle(
    "Response to an oil supply news shock raising the real oil price by 10%",
    y=1.0,
    fontfamily=plotting.SERIF_STACK,
    fontweight=600,
)

# %% [markdown]
# The top row shows the central oil-market result. The real oil price rises 10% on impact by
# construction, yet world oil production barely moves initially and declines only later, while
# world oil inventories rise immediately. That timing matches news of a future shortfall as
# firms accumulate stocks before supply tightens; an unexpected shortfall today would cut
# production immediately and draw down inventories. Because identification imposes no sign
# restrictions on production or inventories, the data themselves confirm the supply-news
# interpretation.
#
# The shock propagates beyond the oil market. World industrial production stays nearly flat
# through the first 12 months before falling; US industrial production declines sooner and more
# sharply, while US CPI rises. In Känzig's estimates, a shock raising the real oil price by 10%
# lowers world oil production by about 0.7%, raises inventories by 1.2%, lowers world and US
# industrial production by 0.6% and 1%, and raises US CPI by about 0.4%. The Impulso medians
# closely reproduce those magnitudes and dynamics.
#
# Band widths diverge by horizon. Over the first 12 to 24 months, the Impulso credible
# intervals are tighter than the bootstrap bands; they widen steadily thereafter and reach
# comparable width by month 50, exceeding the bootstrap bands for world oil production. Each
# bootstrap replicate re-estimates the unregularised OLS system (72 lag coefficients per
# equation) and the first-stage regression on resampled data, introducing estimation and
# instrument noise from month 0. Impulso instead conditions on the observed proxy and shrinks
# lag coefficients towards a random walk, yielding tighter short-horizon estimates; in the
# oil-price panel, the normalisation fixes month 0 across every draw.
#
# The clearest gap appears in US CPI after about 30 months, where Impulso's posterior median
# decays more slowly than Känzig's point estimate, though Känzig's path stays inside the 90%
# credible interval. Random-walk shrinkage on the persistent CPI series is a plausible cause,
# though confirming it requires a prior-sensitivity check; {cite:t}`giannoneLenzaPrimiceri2015`
# show how to infer Minnesota prior tightness from the data.
#
# ## Extension: allow the shock scale to change over time
#
# Känzig's benchmark assumes a constant residual covariance matrix $\Sigma$ across all 516
# months (homoscedasticity). Going beyond the paper, Impulso can replace $\Sigma$ with a
# time-varying sequence $\Sigma_t$ via **stochastic volatility**, letting shock variance expand
# in turbulent markets and contract in calm ones {cite:p}`cogleySargent2005,primiceri2005`. The
# proxy still fixes the residual direction of oil supply news, while $\Sigma_t$ determines how
# large a one-standard-deviation shock is in each month. See the
# [Stochastic Volatility tutorial](stochastic-volatility.py) for details of `volatility="sv"`
# and the `at=` interface used below.
#
# To keep runtime manageable, we fit this stochastic-volatility model to four variables: the
# real oil price, world oil production, US industrial production, and US CPI. The same API
# accepts all six variables, raising latent log-volatility states from 2,064 ($4 \times 516$
# months) to 3,096 ($6 \times 516$). Because this specification omits inventories and world
# industrial production, treat this four-variable fit as an API demonstration, separate from
# the six-variable benchmark.

# %%
core = ["real_oil_price", "world_oil_production", "us_ip", "us_cpi"]
data_sv = VARData(endog=data_df[core].values, endog_names=core, index=data_df.index)

if ci:
    sv_sampler = NUTSSampler(
        draws=50,
        tune=500,
        chains=1,
        cores=1,
        target_accept=0.9,
        random_seed=42,
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )
else:
    # Sized to the docs CI cell budget: nutpie runs chains in parallel, so the
    # cell's wall time tracks one chain's tune+draws. Heavier settings (e.g.
    # tune=2000, draws=1000, chains=4) push this cell past the 1800 s
    # nb_execution_timeout on CI runners; the interrupted sampler then returns
    # a NaN-padded posterior (see NUTSSampler's incomplete-draw guard).
    sv_sampler = NUTSSampler(
        draws=500,
        tune=1000,
        chains=2,
        cores=1,
        target_accept=0.9,
        random_seed=42,
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )

fitted_sv = VAR(lags=12, volatility="sv").fit(data_sv, sampler=sv_sampler)

summ_sv = az.summary(fitted_sv.idata, var_names=["B"], kind="diagnostics", round_to="none")
print(
    f"B coefficients: min ESS = {summ_sv['ess_bulk'].min():.0f}, "
    f"max r_hat = {summ_sv['r_hat'].max():.3f}, "
    f"divergences: {int(fitted_sv.idata.sample_stats['diverging'].sum())}"
)

# %% [markdown]
# This shorter stochastic-volatility run (2 chains of 500 draws after 1,000 warm-up iterations)
# produces noisier diagnostics than the constant-variance baseline: adequate for demonstrating
# how the interfaces compose, though an empirical study should run longer chains and resolve
# divergences before interpreting the time-varying scale.
#
# Under stochastic volatility, `shock_matrix(at="all")` returns an impact matrix for every
# month. We extract the entry linking the oil supply news shock to the real oil price: in month
# $t$, it gives the percentage impact of a one-standard-deviation supply news shock under
# $\Sigma_t$. While the proxy holds the shock's direction in residual space fixed, $\Sigma_t$
# scales variation along that direction over time. Leaving `scale=None` (the default) preserves
# that time variation instead of pinning every month to 10%. The figure plots the posterior
# median alongside its 68% credible interval.

# %% mystnb={"image": {"alt": "Posterior median and 68% band of the monthly oil-price impact of a one-standard-deviation supply news shock, peaking in turbulent episodes like 1986 and 2008."}}
scheme_sd = ProxySVAR(
    instrument=instrument,
    policy_variable="real_oil_price",
    shock_name="oil_supply_news",
)
ivar_sd = fitted_sv.set_identification_strategy(scheme_sd)
sd_path = ivar_sd.shock_matrix(at="all").sel(
    response="real_oil_price", shock="oil_supply_news"
)
sd_med = sd_path.median(dim=("chain", "draw"))
sd_lo = sd_path.quantile(0.16, dim=("chain", "draw"))
sd_hi = sd_path.quantile(0.84, dim=("chain", "draw"))

fig, ax = plt.subplots(figsize=(10, 3.5))
t = sd_path.coords["time"].values
ax.fill_between(t, sd_lo, sd_hi, alpha=0.3, color="C0")
ax.plot(t, sd_med, color="C0", lw=1.2)
ax.set_ylabel("% oil price impact")
plotting.serif_title("One-standard-deviation oil supply news shock, period by period", ax)

# %% tags=["remove-cell"]
# Export the figure above as this page's social-card image (see the meta
# directive in the first cell). It lands in html_static_path, so the deployed
# URL is stable: /_static/proxy-svar-card.png. The rendered copy is committed
# because CI restores the jupyter-cache: on a cache hit this cell never runs,
# and a fresh runner would otherwise deploy without the file. Smoke renders
# skip the export so a low-fidelity figure can never displace the committed
# full-fidelity card.
#
# The card's geometry answers to the link crawlers, not to this page. They
# centre-crop to 1.91:1 and upscale into a ~1200 CSS px slot (2x on retina),
# so exporting the body figure as-is (2.8:1) cost the y-axis, both margins and
# the left edge of the title, and then stretched what was left into a blur.
# Hence the three overrides below:
#   - 10 x 5.25 in at 240 dpi is exactly 2400 x 1260 px, i.e. 1.91:1 at 2x the
#     slot, so nothing is cropped and nothing is upscaled;
#   - `savefig.bbox: standard` keeps that size exact. The ledger style's
#     `tight` default trims to the artists' extent, which drifts with the tick
#     labels and silently reintroduces an off-spec ratio;
#   - `savefig.transparent: False` bakes the background in. A transparent PNG
#     is composited by the crawler, so a dark-mode card would otherwise put
#     this plot's dark ink on black.
if not ci:
    fig.set_size_inches(10, 5.25)
    with plt.rc_context({"savefig.bbox": "standard", "savefig.transparent": False}):
        fig.savefig("../stylesheets/proxy-svar-card.png", dpi=240)

# %% [markdown]
# The shock scale more than doubles between calm and turbulent regimes, peaking during four
# episodes of oil-market stress: the 1979–80 oil crisis, the 1986 price collapse, the 1990–91
# Gulf War, and the 2008–09 financial crisis. At the 1986 and 1990–91 peaks, a
# one-standard-deviation shock moved the real oil price by around 11% on impact, versus closer
# to 5% during the calm mid-1990s. The sample's highest peak arrives in 2008–09, an episode
# driven primarily by collapsing global demand. That peak clarifies what this curve measures: it
# tracks time-varying residual volatility along the supply-news direction, whereas attributing
# individual episodes to supply shocks requires a historical decomposition. A
# constant-$\Sigma$ model compresses this entire trajectory into one sample-wide average.
#
# ## The boundary of the identification
#
# The proxy identifies only one column of the $6 \times 6$ impact matrix. Because downstream
# methods such as `fevd()` and `historical_decomposition()` require a square, invertible
# matrix, Impulso fills the remaining five columns by orthogonal completion and labels them
# `unidentified_*`. These columns act solely as computational placeholders: any orthogonal
# rotation among them leaves both the identified oil supply news shock and the reduced-form
# covariance $\Sigma$ unchanged.
#
# The result methods preserve that boundary:
#
# - **`fevd()` (forecast error variance decomposition):** measures the share of unpredictable
#   forecast variance explained by each shock. It reports the oil supply news share and returns
#   `NaN` for each `unidentified_*` column, since arbitrary rotations change individual
#   unidentified shares. Variance decompositions require unit-variance shocks, so keep
#   `scale=None`.
# - **`historical_decomposition()`:** attributes each series' deviation from its deterministic
#   baseline to cumulative shock contributions over time. Impulso sums the five unidentified
#   columns into a single `unidentified_remainder` series: individual unidentified paths depend
#   on the arbitrary completion, whereas their sum is invariant.
# - **`ProxySVAR` relevance warning:** warns when the posterior-median first-stage F-statistic
#   falls below 10. This check flags weak relevance and leaves exogeneity untested.
#
# ## Reproducing this notebook
#
# Both CSV files (`data/kaenzig_data.csv` and `data/kaenzig_instrument.csv`) ship with the
# documentation. To rebuild them from the original source, clone
# [dkaenzig/replicationOilSupplyNews](https://github.com/dkaenzig/replicationOilSupplyNews) and
# follow `mainAnalysisOilSupplyNews.m`: transform all six series to $100 \times \log(\cdot)$,
# deflate the oil price by US CPI, and take column 15 for the principal-component futures
# surprise. A full render fits both MCMC models and takes about 15 minutes on a laptop (setting
# `IMPULSO_DOCS_CI=1` shrinks both sampler runs for fast smoke builds).
#
# ## References
#
# Full bibliographic details for cited works appear on the
# [project bibliography](../references.md) page.
