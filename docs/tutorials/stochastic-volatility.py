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
# # Stochastic volatility: modelling time-varying uncertainty
#
# ## Why time-varying volatility matters
#
# From 1965 to 2026, US monthly Consumer Price Index (CPI) inflation moves through distinct
# volatility regimes. In the 1970s and early 1980s, oil shocks, wage–price spirals, and an
# uncommitted Federal Reserve drove high, erratic inflation. From the mid-1980s to the early
# 2000s, inflation fell and its month-to-month variability collapsed, a calm stretch known as the
# *Great Moderation*. A constant-variance (**homoscedastic**) model fitted to the full sample
# averages both regimes, overstating noise in calm periods and understating it in crises.
#
# **Stochastic volatility (SV)** models replace a fixed residual variance $\sigma^2$ with an
# unobserved (**latent**) log-variance process. An observation equation centres the series at its
# mean with Gaussian noise scaled by that month's log-volatility; a state equation lets
# log-volatility drift or mean-revert. Inference yields a monthly path of conditional standard
# deviations (SDs) tracking how uncertainty rises and falls. {cite:t}`kimShephardChib1998`
# formalised this framework for financial returns, and {cite:t}`cogleySargent2005` and
# {cite:t}`primiceri2005` brought it into empirical macroeconomics.
#
# We fit two univariate SV models to US inflation: a **random-walk** model (unanchored
# volatility) and a first-order autoregressive, **AR(1)**, model (mean-reverting volatility).
# From the random-walk posterior we generate a 12-month **density forecast** (a full predictive
# distribution) that propagates level and volatility uncertainty, then embed stochastic
# volatility in a three-variable **vector autoregression (VAR)** with time-varying impulse
# responses.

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

# %%
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso.samplers import NUTSSampler
from impulso.sv import AR1, SVData, StochasticVolatility

plotting.use_ledger_style()

# %% [markdown]
# ## Data
#
# We load `data/monetary_policy.csv` from the [monetary-policy tutorial](monetary-policy.py):
# 734 monthly US observations (`1965-01` to `2026-03`) of industrial production (`output`),
# consumer prices (`prices`), and the federal funds rate (`rate`). Taking
# `100.0 * np.log(df["prices"]).diff()` gives a 733-month inflation series (February 1965 to
# March 2026).

# %%
df = pd.read_csv("data/monetary_policy.csv", parse_dates=["date"], index_col="date")
inflation = (100.0 * np.log(df["prices"])).diff().dropna()
inflation.name = "inflation"
print(f"Observations: {len(inflation)}")
print(f"Range: {inflation.index.min():%Y-%m} to {inflation.index.max():%Y-%m}")
print("\nFirst five:")
print(inflation.head())
print("\nLast five:")
print(inflation.tail())

# %% [markdown]
# {numref}`raw-inflation` plots this 733-month series (labelled `Inflation (% m/m)`) alongside
# its trailing 12-month rolling SD.

# %% mystnb={"figure": {"caption": "US monthly CPI inflation (1965–2026) and its 12-month rolling standard deviation.", "name": "raw-inflation"}, "image": {"alt": "Two stacked time-series panels from 1965 to 2026: monthly US CPI inflation on top, and a 12-month rolling standard deviation below that stays high in the 1970s, drops after the mid-1980s, and spikes in 2008–09 and after 2020."}} tags=["remove-input"]
rolling_window = 12
rolling_sd = inflation.rolling(rolling_window).std()

fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
axes[0].plot(inflation.index, inflation.values, linewidth=0.9, color=plotting.COLORS.body)
axes[0].axhline(0.0, color=plotting.COLORS.hairline, linewidth=0.5, linestyle="--")
axes[0].set_ylabel("Inflation (% m/m)")
plotting.serif_title("US CPI inflation since 1965", axes[0])

axes[1].plot(
    rolling_sd.index,
    rolling_sd.values,
    linewidth=1.0,
    color=plotting.COLORS.oxblood,
    label=f"{rolling_window}-month rolling SD",
)
axes[1].set_ylabel("Rolling SD")
axes[1].set_xlabel("Date")
_ = axes[1].legend()


# %% [markdown]
# The rolling SD traces each regime shift: it peaks at 0.119 in September 1973 and 0.095 in April
# 1983, averages 0.035 in 1985–2006, spikes to 0.148 in February 2009, and reaches 0.075 in
# December 2022. As an estimator, a rolling window is crude: it applies flat weights over a fixed
# 12-month window ($t - 11$ to $t$), without smoothing across adjacent months or quantifying
# uncertainty. An SV model delivers a smooth volatility path with posterior uncertainty.
#
# ## Model
#
# The random-walk SV model is a two-equation **state-space system**, pairing an observation
# equation for the data $y_t$ with a state equation for the latent log-volatility $h_t$:
#
# $$
# y_t = \mu + u_t, \qquad u_t \sim N\!\left(0,\, \exp(h_t)\right),
# $$
#
# $$
# h_t = h_{t-1} + \sigma_\eta\, \eta_t, \qquad \eta_t \sim N(0, 1).
# $$
#
# Here $\mu$ is the unconditional mean of $y_t$, $h_t$ is the log conditional variance at month
# $t$, and $\sigma_\eta$ (the volatility-of-volatility) governs monthly step size in $h_t$.
# Because the conditional SD is $\exp(h_t / 2)$, adding 1 to $h_t$ multiplies it by
# $e^{1/2} \approx 1.65$.
#
# Modelling $h_t$ instead of variance or SD brings two advantages. First, $\exp(h_t) > 0$ for all
# real $h_t$, enforcing positive variance without constraints. Second, additive steps in $h_t$
# are multiplicatively symmetric: changes of $+0.5$ and $-0.5$ scale the conditional SD by
# reciprocal factors, matching Gaussian random-walk innovations.
#
# ### State-space structure and what it implies
#
# Because $h_t$ enters the observation *variance* nonlinearly via $\exp(h_t)$ rather than the
# *mean*, standard linear Kalman filtering does not apply. Conditional on $h_{1:T}$, the
# observation likelihood factorises into $T$ independent Gaussian terms:
#
# $$
# p(y_{1:T} \mid h_{1:T}, \mu) \;=\; \prod_{t=1}^{T} N\!\left(y_t;\, \mu,\, \exp(h_t)\right).
# $$
#
# The marginal likelihood of $(\mu, \sigma_\eta)$ alone integrates out the latent path:
#
# $$
# p(y_{1:T} \mid \mu, \sigma_\eta) \;=\; \int p(y_{1:T} \mid h_{1:T}, \mu)\, p(h_{1:T} \mid \sigma_\eta)\, dh_{1:T}.
# $$
#
# This $T$-dimensional integral has no closed form, so estimation uses **Markov chain Monte Carlo
# (MCMC)** or particle methods instead of direct maximum likelihood. MCMC sidesteps the integral
# by drawing from the joint posterior $p(\mu, \sigma_\eta, h_{1:T} \mid y_{1:T})$, yielding any
# marginal summary directly.
#
# Marginally over $h_t$, each observation is a **scale mixture of normals**:
# $y_t = \mu + \exp(h_t / 2)\,\varepsilon_t$ with $\varepsilon_t \sim N(0, 1)$ independent of
# $h_t$. Three empirical properties follow that a homoscedastic model misses:
#
# - **Heavy tails:** mixing across time-varying scales produces thicker tails than a single
#   Gaussian.
# - **Volatility clustering:** squared residuals $(y_t - \mu)^2$ are positively autocorrelated.
# - **Shock persistence:** a large $|y_t|$ implies a high $h_t$, raising the posterior
#   probability of a large $|y_{t+1}|$.
#
# Generalised Autoregressive Conditional Heteroscedasticity (**GARCH**) models reproduce these
# stylised facts without a latent state. In GARCH(1, 1), the conditional variance is a
# deterministic function of past observations,
# $\sigma_t^2 = \omega + \alpha\,(y_{t-1} - \mu)^2 + \beta\,\sigma_{t-1}^2$, so given
# $(y_{1:t-1}, \omega, \alpha, \beta)$ the variance at $t$ is known and the likelihood evaluates
# in closed form. An SV model adds an unobserved shock $\eta_t$ to the variance equation, keeping
# $\exp(h_t)$ random given the full history. That extra shock allows volatility surprises
# (variance jumps unforeseeable from past squared residuals), at the cost of an intractable
# marginal likelihood.
#
# The random-walk state equation is **non-stationary**: conditional on $h_0$,
#
# $$
# h_t \mid h_0, \sigma_\eta \;\sim\; N\!\left(h_0,\, t\,\sigma_\eta^2\right),
# $$
#
# so the prior variance of $h_t$ grows linearly with $t$. This prior leaves volatility
# unanchored, letting the data dictate how far $h_t$ drifts. The AR(1) model below adds mean
# reversion and restores stationarity.
#
# :::{admonition} NUTS on the SV likelihood
# :class: note
#
# Impulso samples the SV model with PyMC's **No-U-Turn Sampler (NUTS)** using a non-centred
# reparameterisation of $h_{1:T}$. Non-centring lets Hamiltonian Monte Carlo navigate the narrow
# funnel geometry created by small $\sigma_\eta$, avoiding the auxiliary-mixture approximation
# that {cite:t}`kimShephardChib1998` used to make the likelihood conditionally Gaussian.
# :::
#
# ## Fitting the random-walk SV model
#
# We wrap `inflation` in `SVData` and fit `StochasticVolatility(dynamics="random_walk")` with
# NUTS (4 chains of 1,500 draws after 1,500 warm-up iterations via `nutpie`; 1 chain of 50 draws
# when `IMPULSO_DOCS_CI=1`).

# %%
data = SVData.from_series(inflation, name="inflation")

if ci:
    sampler = NUTSSampler(
        draws=50,
        tune=500,
        chains=1,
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
        target_accept=0.95,
        random_seed=123,
        nuts_sampler="nutpie",
    )

fitted = StochasticVolatility(dynamics="random_walk").fit(data, sampler=sampler)

# %% [markdown]
# ## The posterior volatility path
#
# `fitted.volatility()` returns a `VolatilityResult` whose `.plot()` method plots the posterior
# median of $\exp(h_t / 2)$ with 68% and 90% **highest-density intervals (HDIs)**, the narrowest
# intervals containing each share of posterior probability ({numref}`vol-path`).

# %% mystnb={"figure": {"caption": "Posterior conditional SD of US CPI inflation from the random-walk SV fit (median with 68% and 90% HDIs).", "name": "vol-path"}, "image": {"alt": "Posterior median conditional standard deviation of US CPI inflation with 68% and 90% credible bands: elevated across the 1970s and collapsing after the mid-1980s Great Moderation."}}
fig = fitted.volatility().plot()

# %% [markdown]
# Overlaying the eight US recessions dated by the National Bureau of Economic Research (NBER)
# Business Cycle Dating Committee since 1965 aligns the volatility path with macroeconomic
# downturns ({numref}`vol-path-nber`).

# %% mystnb={"figure": {"caption": "Posterior conditional SD with the eight NBER recessions since 1965 shaded.", "name": "vol-path-nber"}, "image": {"alt": "Conditional standard deviation path with eight NBER recessions shaded: volatility peaks align with the 1973–75 and 1980–82 recessions, tick up in 2007–09, and rise again after 2020."}}
fig = fitted.volatility().plot()
ax = plt.gcf().axes[0]
nber_recessions = [
    ("1969-12", "1970-11"),
    ("1973-11", "1975-03"),
    ("1980-01", "1980-07"),
    ("1981-07", "1982-11"),
    ("1990-07", "1991-03"),
    ("2001-03", "2001-11"),
    ("2007-12", "2009-06"),
    ("2020-02", "2020-04"),
]
for start, end in nber_recessions:
    ax.axvspan(
        pd.to_datetime(start),
        pd.to_datetime(end),
        alpha=0.75,
        color=plotting.COLORS.oxblood_wash,
    )

# %% [markdown]
# Posterior volatility stays high across the 1970s and peaks in the 1973–75 and 1980–82
# recessions. From the mid-1980s onwards, the conditional SD falls to roughly a third of its
# 1970s level (the Great Moderation shift a constant-variance model misses), with mild bumps in
# the 1990–91 and 2001 recessions. Volatility rises during the 2007–09 financial crisis, and the
# 2020 COVID-19 shock and post-2021 inflation surge push the conditional SD back towards
# early-1980s levels.
#
# ## Posterior SD versus rolling SD
#
# {numref}`vol-vs-rolling` overlays the SV posterior median SD on the 12-month rolling SD.

# %% mystnb={"figure": {"caption": "SV posterior median conditional SD overlaid on the 12-month rolling SD.", "name": "vol-vs-rolling"}, "image": {"alt": "SV posterior median SD overlaid on the 12-month rolling SD: both capture the same broad regimes, while the SV path is smoother and avoids step changes."}}
posterior_sd = fitted.volatility().median()

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(
    rolling_sd.index,
    rolling_sd.values,
    color=plotting.COLORS.muted,
    linewidth=1.0,
    label=f"{rolling_window}-month rolling SD",
)
ax.plot(
    posterior_sd.index,
    posterior_sd["inflation"].values,
    color=plotting.COLORS.oxblood,
    linewidth=1.5,
    label="SV posterior median SD",
)
ax.set_ylabel("Conditional SD")
ax.set_xlabel("Date")
plotting.legend_below(ax, per_row=2)
_ = plotting.serif_title("SV posterior SD vs rolling SD — US CPI inflation", ax)

# %% [markdown]
# Both estimators share the same broad shape: high in the 1970s and early 1980s, low from the
# mid-1980s onwards. The SV posterior is smoother and avoids the step changes triggered when an
# extreme month enters or leaves a 12-month window, because the random-walk prior pools
# information across all 733 months rather than weighting only the trailing 12.
#
# The two curves diverge in the 1970s and early 1980s yet nearly coincide in 2008 and 2020. That
# gap reflects how each estimator treats the *mean*. The rolling SD subtracts a *local* 12-month
# average before squaring, absorbing slow level drift into the moving mean. The SV model centres
# every observation on one *global* $\mu$. Because the inflation series averaged 0.167 across
# 1973–1982 against a full-sample mean of 0.071, those sustained deviations pushed
# $\exp(h_t / 2)$ upwards. The 2008 and 2020 spikes were brief and sat near the long-run mean, so
# local and global demeaned residuals match and the two curves converge.
#
# ## AR(1) dynamics for log-volatility
#
# The random-walk prior leaves log-volatility unanchored: small $\sigma_\eta$ produces slow
# drift, and large $\sigma_\eta$ lets the path wander. An AR(1) state equation adds mean
# reversion:
#
# $$
# h_t = \alpha + \phi\,(h_{t-1} - \alpha) + \sigma_\eta\, \eta_t, \qquad \eta_t \sim N(0, 1),
# $$
#
# with $|\phi| < 1$. The data estimate the long-run level $\alpha$ and persistence $\phi$:
# posterior mass near $\phi = 1$ supports the random walk, while lower values indicate faster
# mean reversion.
#
# Instead of the `"ar1"` shorthand (parallel to `"random_walk"` above), we pass an explicit
# `AR1()` instance. Both forms are equivalent; passing an object extends the library to custom
# dynamics (such as Student-$t$ errors or correlated level and volatility shocks) by
# implementing the `SVDynamics` protocol.

# %% mystnb={"image": {"alt": "Posterior conditional standard deviation from the AR(1) stochastic volatility fit, tracking the random-walk path closely across the sample."}}
if ci:
    sampler_ar1 = NUTSSampler(
        draws=50,
        tune=500,
        chains=1,
        cores=1,
        target_accept=0.9,
        random_seed=321,
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )
else:
    sampler_ar1 = NUTSSampler(
        draws=1500,
        tune=1500,
        chains=4,
        cores=4,
        target_accept=0.95,
        random_seed=321,
        nuts_sampler="nutpie",
    )

fitted_ar1 = StochasticVolatility(dynamics=AR1()).fit(data, sampler=sampler_ar1)
fig_ar1 = fitted_ar1.volatility().plot()

# %% [markdown]
# The AR(1) volatility path closely tracks the random-walk posterior across most of the sample,
# diverging chiefly during extreme episodes where the AR(1) prior pulls $h_t$ towards $\alpha$
# while the random walk drifts. Checking the posterior of $\phi$ tests whether mean reversion
# matters: mass concentrated near 1 leaves both models nearly identical.
#
# ## Density forecasts
#
# Calling `fitted.forecast(steps=12)` builds a 12-month density forecast from the random-walk
# posterior ({numref}`sv-forecast`). For each posterior draw and horizon $k = 1, \dots, 12$,
# Impulso evolves $h_{T+k} = h_T + \sum_{s=1}^{k} \sigma_\eta\,\eta_s$ and draws
# $y_{T+k} = \mu + \exp(h_{T+k} / 2)\,\varepsilon_{T+k}$.

# %% mystnb={"figure": {"caption": "12-month density forecast from the random-walk SV model (posterior median with 68% and 90% HDIs).", "name": "sv-forecast"}, "image": {"alt": "12-month density forecast fan chart for US CPI inflation: posterior median with 68% and 90% credible bands whose modest widening reflects the small posterior volatility-of-volatility."}}
forecast = fitted.forecast(steps=12)
fig_fcst = forecast.plot()

# %% [markdown]
# Because $\mathrm{Var}(h_{T+k} \mid h_T, \sigma_\eta) = k\,\sigma_\eta^2$ grows linearly in
# $k$, the predictive variance $\mathrm{Var}(y_{T+k} \mid \mu, h_T, \sigma_\eta)$ multiplies
# $\exp(h_T)$ by $\exp(0.5\,k\,\sigma_\eta^2)$ (scaling the predictive SD by
# $\exp(0.25\,k\,\sigma_\eta^2)$). For monthly inflation, the posterior $\sigma_\eta$ keeps this
# multiplier close to 1 over 12 months, so posterior uncertainty in the terminal state $h_T$ drives
# most of the fan width. Longer horizons or larger $\sigma_\eta$ expose the geometric widening.
#
# ## Stochastic volatility inside a VAR
#
# The same `monetary_policy.csv` file holds a three-variable panel (`output`, `prices`, and
# `rate`; 734 monthly observations). Passing `volatility="sv"` (or a `StochasticVolatility(...)`
# instance) to `VAR` replaces constant residual covariance with multivariate Clark-style
# stochastic volatility {cite:p}`clark2011,carrieroClarkMarcellino2016`: each series has its own
# latent log-volatility $h_{i,t}$, scaled by a shared lower-triangular mixing matrix
# $R_{\text{chol}}$ so the per-period Cholesky factor is
# $L_t = \operatorname{diag}(\exp(h_t / 2))\,R_{\text{chol}}$ and $\Sigma_t = L_t L_t^\top$.
# Below, we fit a VAR(2) with NUTS (2 chains of 500 draws after 1,000 warm-up iterations; 1 chain
# of 50 draws in CI smoke mode).

# %%
from impulso import VAR, VARData
from impulso.identification import Cholesky

var_data = VARData.from_df(df, endog=["output", "prices", "rate"])

if ci:
    sampler_var = NUTSSampler(
        draws=50,
        tune=500,
        chains=1,
        cores=1,
        target_accept=0.9,
        random_seed=7,
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )
else:
    sampler_var = NUTSSampler(
        draws=500,
        tune=1000,
        chains=2,
        cores=1,  # cores=1 avoids the macOS multiprocessing segfault
        target_accept=0.95,
        random_seed=7,
    )

fitted_var = VAR(lags=2, volatility="sv").fit(var_data, sampler=sampler_var)

# %% [markdown]
# Under constant volatility, `FittedVAR.sigma()` returns one covariance matrix per draw with
# shape `(chains, draws, n_vars, n_vars)`. With `volatility="sv"`, it returns a full path of
# shape `(chains, draws, T_eff, n_vars, n_vars)` (`T_eff = 732` effective months after 2 initial
# lags; `n_vars = 3`):

# %%
sigma_path = fitted_var.sigma()
print(sigma_path.shape)  # (chains, draws, T_eff, n_vars, n_vars)

# %% [markdown]
# The posterior stores the stacked log-volatility paths under `h` with shape
# `(chains, draws, T_eff, n_vars)`:

# %%
h = fitted_var.idata.posterior["h"]
print(h.dims, h.shape)

# %% [markdown]
# ## Time-varying impulse responses with `at=`
#
# In a structural VAR, **Cholesky identification** factors the residual covariance into a
# lower-triangular impact matrix $L_t$ mapping correlated reduced-form residuals to orthogonal
# structural shocks; tracing a one-SD shock forward yields an **impulse response function
# (IRF)**. Ordering `["output", "prices", "rate"]` lets output shocks move all three variables on
# impact while delaying interest-rate effects on output and prices by one month. Because $L_t$
# evolves over time, shock sizes change with the volatility regime. The `at=` argument on
# `impulse_response`, `fevd` (**forecast error variance decomposition**, each shock's share of
# forecast variance), and `historical_decomposition` selects which date's $L_t$ to use:
#
# - `at="last"`: final in-sample month (the default under stochastic volatility).
# - `at=t`: a single integer index into the lag-trimmed sample.
# - `at="all"`: every in-sample month, adding a `time` dimension to the output.
#
# In constant-volatility VARs, $L$ is fixed across dates and `at=` has no effect.

# %%
identified = fitted_var.set_identification_strategy(
    Cholesky(ordering=["output", "prices", "rate"])
)

# %% [markdown]
# Setting `at="last"` evaluates 12-month impulse responses at the final in-sample month
# (`2026-03`):

# %%
irf_latest = identified.impulse_response(horizon=12, at="last")
irf_latest_arr = irf_latest.idata.posterior_predictive["irf"]
print(irf_latest_arr.shape)  # (chains, draws, horizon+1, n_vars, n_vars)

# %% [markdown]
# An integer index selects a historical month. Because the VAR(2) trims 2 initial observations,
# calendar dates resolve against `var_data.index[fitted_var.n_lags :]` (January 1982 sits at
# index 202):

# %%
trimmed_index = var_data.index[fitted_var.n_lags :]
t_1982 = trimmed_index.get_loc("1982-01-01")
irf_1982 = identified.impulse_response(horizon=12, at=t_1982)
print(irf_1982.idata.posterior_predictive["irf"].shape)

# %% [markdown]
# Setting `at="all"` evaluates all 732 effective dates in one call, returning a six-dimensional
# array `(chains, draws, time, horizon+1, n_vars, n_vars)`. Post-process this output directly
# through `irf_all.idata`, as `.median()` and `.plot()` raise on time-indexed results:

# %%
irf_all = identified.impulse_response(horizon=12, at="all")
irf_all_arr = irf_all.idata.posterior_predictive["irf"]
print(irf_all_arr.shape)
print(irf_all_arr.dims)

# %% [markdown]
# Both `fevd` and `historical_decomposition` accept `at=` with the same options.
#
# ## References
#
# See the [project bibliography](../references.md) for full details.
