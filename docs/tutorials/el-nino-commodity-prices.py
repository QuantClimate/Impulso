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
# # Does El Niño Still Raise Food Prices?

# %% tags=["remove-cell"]
# A notebook displays a cell's last expression (B018), imports after this hidden cell (E402) and uses
# typographic en dashes in its text (RUF001, RUF003).
# ruff: noqa: B018, E402, RUF001, RUF003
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
# In April 1998, as one of the strongest El Niños on record subsided, the Federal Reserve
# economist Allan Brunner asked whether El Niño moves world commodity prices or whether the
# claim was "hot air" {cite:p}`brunner1998`. Using quarterly data from 1963 to 1997, he answered
# that warm water drives prices: a one-standard-deviation El Niño shock raised annualised real
# commodity price inflation by 3.5 to 4.0 percentage points 2 quarters later and accounted for
# 19.6% to 23.9% of the variance in real food price inflation.
#
# Experience since 1998 diverges sharply. Real world food prices fell during the two strongest
# El Niños that followed, dropping 7% in 2015–16 and 10% in 2023–24, while the three major
# food-price surges of the past 26 years (2007–08, 2010–11, and 2020–22) all arrived alongside
# the cold opposite phase, La Niña.
#
# We rebuild Brunner's study as a single Bayesian model, fit it to 1963–1997 and 1999–2024, and
# relax two assumptions in turn. After 1998 the aggregate rise vanishes: real food prices stand
# 1.2% lower 4 quarters after an El Niño shock (posterior probability 0.95 that the response
# declined). Pacific weather still moves food markets, however. Allowing warm and cold phases to
# differ and comparing crops grown on opposite sides of the Pacific uncovers a clear post-1998
# shift: an El Niño shock raises palm oil and rice prices by 3.8% relative to soybeans, maize,
# and wheat within 4 quarters (posterior probability 0.99), while La Niña reverses the spread.
# Inside a global food index, those opposing moves largely cancel.
#
# We infer the unobserved state of El Niño from four climate indices measured with error and
# model that latent series jointly with real food price growth in a **vector autoregression**
# (VAR), a linear system predicting each series from recent past values of both. Impulso
# compiles the VAR; a 15-line [NumPyro](https://num.pyro.ai/) wrapper adds the measurement
# layer (see [A VAR Inside a NumPyro Model](var-in-numpyro.py) for the compilation API).
#
# Running this notebook requires JAX and NumPyro: `pip install "impulso[numpyro]"`.

# %%
from functools import partial
from typing import NamedTuple

import arviz as az
import jax
import jax.numpy as jnp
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
# ## El Niño, La Niña, and global food prices
#
# **El Niño** and **La Niña** are the warm and cold phases of the El Niño–Southern Oscillation
# (ENSO), a coupled swing in equatorial Pacific sea-surface temperatures and air pressure that
# recurs every 2 to 7 years and lasts 9 to 12 months. During El Niño, warm surface water spreads
# across the central and eastern Pacific. The winds that normally blow steadily westward along the
# equator weaken, and air pressure falls in the east relative to Indonesia and northern Australia.
# That shift moves global rainfall belts: El Niño brings drought to South and Southeast Asia,
# India, and Australia, whereas La Niña dries major growing regions in the southern United States,
# southern Brazil, and Argentina. Because harvests depend on that rain, Brunner
# {cite:p}`brunner2002` measured how strongly Pacific swings move world food prices.
#
# No single gauge captures both ocean and atmosphere. Climate agencies track sea-surface
# temperature anomalies (departures in °C from a 1991–2020 seasonal baseline) in equatorial
# Pacific regions alongside east–west air-pressure differences. Brunner ran every model twice,
# once with a temperature index and once with a pressure index; we instead combine four monthly
# series from the NOAA Climate Prediction Center ({numref}`tbl-el-nino-climate-indices`). During
# El Niño, the two temperature indices rise and the two pressure indices fall.
#
# :::{table} The four NOAA Climate Prediction Center indices used to infer the latent ENSO factor.
# :name: tbl-el-nino-climate-indices
#
# | Climate index | What it measures | Unit |
# |---------------|------------------|------|
# | **Niño 3** | Sea-surface temperature anomaly in the eastern equatorial Pacific (5°N–5°S, 150°W–90°W) | °C |
# | **Niño 4** | Sea-surface temperature anomaly in the central equatorial Pacific (5°N–5°S, 160°E–150°W) | °C |
# | **Southern Oscillation Index (SOI)** | Standardised sea-level air pressure at Tahiti minus Darwin, Australia | standard deviations |
# | **Equatorial Southern Oscillation Index** | Standardised sea-level air pressure anomaly over the eastern equatorial Pacific minus Indonesia | standard deviations |
# :::
#
# Food prices come from the World Bank's **food price index**, a US-dollar index of wholesale
# export prices for cereals, vegetable oils, and other bulk foods. Dividing by the seasonally
# adjusted US consumer price index (CPI) strips out general inflation to yield the **real food
# price**. Because real prices drift across decades, the VAR models quarterly **price growth**,
# computed as 100 times the quarterly first difference of $\ln(\text{real food price})$
# (approximately the quarter-on-quarter percentage change). The same CSV holds five crop prices
# used in the final section, all averaged from monthly data to quarters by
# `scripts/fetch_el_nino_commodity_prices.py` ([Data sources and licences](#data-sources-and-licences)).
#
# Each sample window in `SAMPLES` starts 6 quarters before its label (`1961Q3` for `1963–1997`
# and `1997Q3` for `1999–2024`) to supply the six initial lags of our VAR(6). The estimated
# likelihood therefore covers `1963Q1–1997Q4` (140 quarters, matching Brunner) and
# `1999Q1–2024Q4` (104 quarters) without overlap.

# %%
INDEX_NAMES = ["nino3", "nino4", "southern_oscillation_index", "equatorial_southern_oscillation_index"]
INDEX_LABELS = ["Niño 3", "Niño 4", "Southern Oscillation Index", "Equatorial Southern Oscillation Index"]
FACTOR_NAME = "el_nino_factor"
PRICE_NAME = "price_growth"
VAR_NAMES = [FACTOR_NAME, PRICE_NAME]
N_LAGS = 6
SAMPLES = {"1963–1997": ("1961-07-01", "1997-10-01"), "1999–2024": ("1997-07-01", "2024-10-01")}

panel = pd.read_csv("data/el_nino_commodity_prices.csv", index_col="quarter_start", parse_dates=True)
real_food_price = 100 * np.log(panel["food_price_index"] / panel["consumer_price_index"])
panel.loc["1961-07-01":, [*INDEX_NAMES, "food_price_index", "consumer_price_index"]].head()

# %% [markdown]
# {numref}`fig-el-nino-data` plots the standardised climate indices (with pressure signs reversed)
# above the real food price from `1961Q3` to `2024Q4`. The four climate lines move closely
# together, confirming a shared Pacific signal plus index-specific noise.

# %% mystnb={"figure": {"caption": "Top: the four climate indices from 1961Q3 to 2024Q4, each standardised to mean 0 and standard deviation 1, with the two pressure indices reversed so positive values denote El Niño. Bottom: the real food price on a logarithmic scale (sample average = 100). Red bands mark El Niño quarters and blue bands mark La Niña quarters (four-index average beyond ±1 standard deviation). The vertical dashed line marks the end of Brunner's sample.", "name": "fig-el-nino-data"}, "image": {"alt": "Two stacked time-series panels from 1961 to 2024. In the top panel, four standardised climate indices move together, peaking during the 1972-73, 1982-83, 1997-98, 2015-16, and 2023-24 El Niños. In the bottom panel, the real food price more than doubles in 1973-74, declines until 2000, surges in 2007-08, 2010-11, and 2020-22 alongside blue La Niña bands, and falls during the red 2015-16 and 2023-24 El Niño bands."}} tags=["remove-input"]
indices = panel.loc["1961-07-01":, INDEX_NAMES]
aligned = (indices - indices.mean()) / indices.std() * [1, 1, -1, -1]  # pressure indices reversed
state = aligned.mean(axis=1)
real_index = (panel["food_price_index"] / panel["consumer_price_index"]).loc["1961-07-01":]
real_index = 100 * real_index / real_index.mean()

fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
for column, label, color in zip(INDEX_NAMES, INDEX_LABELS, plotting.COLORS.cycle, strict=False):
    axes[0].plot(aligned.index, aligned[column], color=color, linewidth=0.8, label=label)
axes[0].axhline(0, color=plotting.COLORS.hairline, linewidth=0.6)
axes[0].set_ylabel("Standard deviations")
axes[1].plot(real_index.index, real_index, color=plotting.COLORS.ink, linewidth=1.1)
axes[1].set_yscale("log")
axes[1].set_yticks([50, 100, 200], labels=["50", "100", "200"])
axes[1].minorticks_off()
axes[1].set_ylabel("Real food price (average = 100)")
for ax in axes:
    for quarters, color in [(state.index[state > 1], plotting.COLORS.cycle[0]), (state.index[state < -1], plotting.COLORS.cycle[1])]:
        for quarter in quarters:
            ax.axvspan(quarter, quarter + pd.offsets.QuarterBegin(startingMonth=1), color=color, alpha=0.18, linewidth=0)
    ax.axvline(pd.Timestamp("1998-01-01"), color=plotting.COLORS.muted, linewidth=0.8, linestyle=(0, (4, 3)))
plotting.serif_title("Four measurements of El Niño, and the real price of food", axes[0])
labels = [*INDEX_LABELS[:2], *(f"{label} (reversed)" for label in INDEX_LABELS[2:])]
_ = plotting.legend_below(axes[1], handles=axes[0].get_lines()[:4], labels=labels, per_row=2, pad=0.2)

# %% [markdown]
# Left of the dashed line, the plot echoes Brunner: real food prices jumped 131% in 1972–74
# alongside the 1972–73 El Niño and firmed after the 1982–83 and 1986–87 events. Right of the
# line, prices fell through the red bands of 2015–16 and 2023–24, while the surges of 2007–08
# (+63%), 2010–11 (+36%), and 2020–22 (+53%) arrived during or beside blue La Niña bands.
#
# Raw co-movement proves little for two reasons. First, food-price spikes coincide with
# non-climatic shocks, including energy costs, global demand booms, and war. Second, ENSO is
# persistent: a warm quarter tends to follow a warm quarter, so markets price in much of an
# ongoing event ahead of time. Measuring ENSO's causal effect requires a model that separates
# **unanticipated shocks** from predictable dynamics and traces food prices over subsequent
# quarters.
#
# ## A latent-factor VAR for El Niño and food prices
#
# ### Measurement layer
#
# Let $f_t$ be the unobserved **El Niño factor** in quarter $t$, and let $x_{kt}$ ($k = 1, \dots,
# 4$) be the four climate indices, each standardised to mean 0 and standard deviation 1 over the
# sample. Each index equals a scaled copy of $f_t$ plus Gaussian noise:
#
# $$
# x_{kt} = \lambda_k \, f_t + e_{kt}, \qquad e_{kt} \sim \mathcal{N}(0, \psi_k^2).
# $$ (el-nino-measurement)
#
# The **loading** $\lambda_k$ scales index $k$ to $f_t$, and $\psi_k$ is its measurement-error
# standard deviation; noisier indices carry less weight in inferring $f_t$. Fixing $\lambda_1 = 1$
# for Niño 3 pins down sign and scale: positive $f_t$ denotes eastern Pacific warming, measured
# in standard deviations of Niño 3 (0.93 °C in each sample window).
#
# ### Dynamic layer
#
# Let $g_t$ be demeaned quarterly real food price growth. Together, $z_t = (f_t, g_t)^\top$
# follows a six-lag VAR, matching Brunner's lag length {cite:p}`brunner1998`:
#
# $$
# z_t = \sum_{l=1}^{6} A_l \, z_{t-l} + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \Sigma).
# $$
#
# Each $2 \times 2$ matrix $A_l$ weights values $l$ quarters earlier, and $\varepsilon_t$ holds
# the reduced-form innovations unexplained by the preceding 6 quarters.
#
# Because $\Sigma$ lets the two innovations covary within a quarter, attributing cause requires
# an identifying restriction. A **Cholesky factorisation** of $\Sigma$ with $f_t$ ordered first
# allows an unexpected Pacific shock to move food prices within the same quarter while ruling out
# contemporaneous feedback from food prices onto Pacific ocean temperatures or air pressure,
# matching Brunner. Throughout this study, an **El Niño shock** (labelled an "El Niño surprise"
# in the tables and figures below) is a positive one-standard-deviation structural innovation to
# $f_t$, and a **La Niña shock** is an equal negative innovation.
#
# ### Bayesian estimation and priors
#
# A two-variable VAR(6) has 24 lag coefficients in $A_1, \dots, A_6$, yet `1963–1997` spans 140
# quarters and contains only 3 El Niños with Niño 3 at or above 1.5 °C. Ordinary least squares
# overfits those three episodes. We therefore apply a **Minnesota prior**, shrinking distant and
# cross-variable lag coefficients towards zero around a simple benchmark (own-lag prior mean 0.7
# for the persistent ENSO factor and 0 for price growth). We fixed all priors before fitting
# `1963–1997` and kept them identical across every fit. Every estimate reports the posterior
# median and its **89% credible interval** (5.5th to 94.5th percentiles).
#
# :::{dropdown} Prior specification and differences from Brunner (1998)
#
# | Model component | Prior |
# |-----------------|-------|
# | VAR lag matrices $A_l$ | Minnesota prior (`tightness=0.2`, `cross_shrinkage=0.5`, harmonic lag decay); own-lag mean 0.7 for $f_t$ and 0 for $g_t$ |
# | Innovation covariance $\Sigma$ | Impulso defaults (HalfCauchy diagonal scales, Normal off-diagonal Cholesky factor) |
# | Niño 3 loading $\lambda_1$ | Fixed at 1 |
# | Free loadings $\lambda_2, \lambda_3, \lambda_4$ | $\mathcal{N}(0, 1)$ |
# | Measurement-error standard deviations $\psi_k$ | $\text{HalfNormal}(1)$ |
# | Latent factor $f_t$ | Improper flat prior; constrained jointly by the VAR likelihood and the four climate indices |
#
# [The Minnesota Prior, From Scratch](minnesota-prior.py) explains the first row. Both series
# have mean 0, so the VAR omits intercepts.
#
# Three choices simplify our model relative to Brunner's: his VARs also contained G-7 inflation
# and G-7 GDP growth; his ENSO equation excluded lagged commodity prices entirely (ours shrinks
# those cross-lags towards 0); and he estimated by least squares without a prior. The price data
# also differ slightly: Brunner deflated an IMF commodity index by G-7 CPI, whereas we deflate
# the World Bank food index by US CPI.
# :::
#
# ## Implementing the model in Impulso and NumPyro
#
# Four helpers assemble and fit the model. First, `prepare` standardises the climate indices and
# demeans price growth for a sample, and `compile_var` compiles the `VAR(lags=6)` priors and
# likelihood via `VAR.compile_for_numpyro` into a reusable NumPyro callable (`block`).

# %%
TIGHTNESS, CROSS_SHRINKAGE = 0.2, 0.5


class Sample(NamedTuple):
    """One sample, ready for the model."""

    quarters: pd.DatetimeIndex
    indices: np.ndarray  # the four climate indices, standardised over the sample: (quarter, index)
    growth: np.ndarray  # growth of the price series in % per quarter, less its mean over the sample


def prepare(sample_name, price):
    """Standardise the climate indices over a sample and take the demeaned growth of a price series."""
    first, last = SAMPLES[sample_name]
    indices = panel.loc[first:last, INDEX_NAMES]
    growth = price.diff().loc[first:last]
    standardised = (indices - indices.mean()) / indices.std()
    return Sample(indices.index, standardised.to_numpy(), (growth - growth.mean()).to_numpy())


def compile_var(sample):
    """Specify the VAR and compile it for NumPyro. Also return the two series' scales."""
    prior = MinnesotaPrior(
        tightness=TIGHTNESS, cross_shrinkage=CROSS_SHRINKAGE, decay="harmonic", own_lag_mean=(0.7, 0.0)
    )
    spec = VAR(lags=N_LAGS, prior=prior)
    # The prior needs a scale for each series. The factor has no data yet, so it gets that of Niño 3.
    endog_scales = ar1_residual_sd(np.column_stack([sample.indices[:, 0], sample.growth]))
    block = spec.compile_for_numpyro(
        exog=None, n_lags=N_LAGS, endog_names=VAR_NAMES, endog_scales=endog_scales, intercept_equations=()
    )
    return spec, block, endog_scales


# %% [markdown]
# Second, `model` writes the joint NumPyro model in 15 lines. It samples the three free
# loadings, the four measurement-error standard deviations, and the quarterly latent factor;
# calls `block` on `(factor, growth)` to evaluate the VAR priors and likelihood; and scores the
# four observed climate indices under {eq}`el-nino-measurement`. Because NUTS redraws `factor`
# at every step, uncertainty about the latent Pacific state propagates into every VAR parameter
# and impulse response.


# %%
def model(indices, growth, block):
    n_quarters, n_indices = indices.shape
    with numpyro.plate("free_indices", n_indices - 1):
        free_loadings = numpyro.sample("free_loadings", dist.Normal(0.0, 1.0))
    error_standard_deviation = numpyro.sample(
        "measurement_error_standard_deviation", dist.HalfNormal(1.0).expand([n_indices]).to_event(1)
    )
    factor = numpyro.sample(FACTOR_NAME, dist.ImproperUniform(dist.constraints.real, (), (n_quarters,)))
    block(jnp.column_stack([factor, growth]))  # the VAR's priors and its density of both series
    loadings = jnp.concatenate([jnp.ones(1), free_loadings])  # the loading of Niño 3 is fixed at 1
    numpyro.sample(
        "climate_indices",
        dist.Normal(jnp.outer(factor, loadings), error_standard_deviation).to_event(2),
        obs=indices,
    )


# %% [markdown]
# Third, `sample_posterior` runs NumPyro's No-U-Turn Sampler (NUTS) for 4 chains of 2,000
# warm-up iterations and 4,000 kept draws (16,000 draws total), while `diagnostics` computes the
# four convergence checks reported in [Model checks](#model-checks).
#
# :::{dropdown} Initialising the sampler
# NumPyro sets starting values on the sampler rather than inside the model. We initialise VAR
# sites at `block.initial_point` via `init_to_value`, the latent factor at standardised Niño 3,
# and the free loadings at 0. Even with Niño 3's loading fixed at 1, the joint posterior has a
# low-probability secondary mode where the other three loadings flip sign and the factor runs
# opposite to Niño 3. Starting chains near Niño 3 keeps them in the primary mode without
# changing the target posterior.
# :::

# %%
if ci:
    NUM_WARMUP, NUM_SAMPLES, NUM_CHAINS = 200, 50, 2
else:
    NUM_WARMUP, NUM_SAMPLES, NUM_CHAINS = 2000, 4000, 4


def sample_posterior(model, block, sample, extra_start=None):
    """Sample a model with NumPyro's NUTS, starting the VAR's parameters at PyMC's initial point."""
    start = dict(block.initial_point)
    start["free_loadings"] = np.zeros(len(INDEX_NAMES) - 1)
    start[FACTOR_NAME] = sample.indices[:, 0]  # standardised Niño 3
    start |= extra_start or {}
    kernel = NUTS(partial(model, block=block), init_strategy=init_to_value(values=start))
    mcmc = MCMC(
        kernel,
        num_warmup=NUM_WARMUP,
        num_samples=NUM_SAMPLES,
        num_chains=NUM_CHAINS,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(jax.random.key(0), sample.indices, sample.growth)
    return mcmc


def diagnostics(mcmc, block):
    """Convergence diagnostics of one run, over every sampled quantity."""
    samples = mcmc.get_samples(group_by_chain=True)
    # ArviZ does not accept the "/" in the names of the VAR's sample sites.
    sampled = {
        name.replace("/", "."): np.asarray(draws) for name, draws in samples.items() if name not in block.recorded_names
    }
    summary = az.summary(sampled, kind="diagnostics", round_to="none")
    loadings = np.asarray(samples["free_loadings"]).mean(axis=1)  # (chain, [Niño 4, the two pressure indices])
    reversed_signs = (loadings[:, 0] < 0) | (loadings[:, 1:] > 0).any(axis=1)
    return {
        "divergent transitions": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
        "largest R-hat": round(float(np.asarray(summary["r_hat"]).max()), 3),
        "smallest bulk effective sample size": round(float(np.asarray(summary["ess_bulk"]).min())),
        "chains with reversed loading signs": int(reversed_signs.sum()),
    }


# %% [markdown]
# Fourth, `identify` passes NumPyro's draws back to Impulso via `block.posterior_from_samples`
# and `FittedVAR.from_posterior`, then imposes `Cholesky(ordering=VAR_NAMES)` with
# `el_nino_factor` first. `fit` chains all four steps for any sample and price series.


# %%
class Fit(NamedTuple):
    """One fit: its sample, its draws grouped by chain, the identified VAR and its diagnostics."""

    sample: Sample
    samples: dict
    identified: object
    diagnostics: dict


def identify(spec, block, samples, sample):
    """Wrap the draws in a `FittedVAR` and order the El Niño factor first."""
    posterior = block.posterior_from_samples(samples)
    # `VARData` wants one column per series. The factor differs at every draw, so pass its posterior mean;
    # the responses below are computed from the VAR's weights and covariance and do not read this column.
    factor_mean = np.asarray(samples[FACTOR_NAME]).mean(axis=(0, 1))
    data = VARData(endog=np.column_stack([factor_mean, sample.growth]), endog_names=VAR_NAMES, index=sample.quarters)
    fitted = FittedVAR.from_posterior(posterior, data, n_lags=N_LAGS, error_dist=spec.resolved_error_dist)
    return fitted.set_identification_strategy(Cholesky(ordering=VAR_NAMES))


def fit(sample_name, price):
    """Compile the VAR for a sample and a price series, sample the model and identify the VAR."""
    sample = prepare(sample_name, price)
    spec, block, _ = compile_var(sample)
    mcmc = sample_posterior(model, block, sample)
    samples = mcmc.get_samples(group_by_chain=True)
    return Fit(sample, samples, identify(spec, block, samples, sample), diagnostics(mcmc, block))


# %% [markdown]
# From here every Impulso post-estimation tool works as after `VAR.fit`. We use two: **impulse
# response functions** (`IdentifiedVAR.impulse_response`), tracing a series' dynamic path after
# a one-standard-deviation shock, and **forecast error variance decompositions**
# (`IdentifiedVAR.fevd`), measuring each shock's share of unpredictable forecast variance. The
# helpers below compute three summaries from those posterior draws:
#
# - **Annualised price growth:** 4 times the quarterly growth response, matching Brunner's rate.
# - **Cumulative price level:** the draw-by-draw sum of quarterly growth responses up to quarter
#   $h$, giving the percentage effect on the price level.
# - **Variance share explained:** the percentage of 16-quarter-ahead variance in price growth due
#   to El Niño shocks.

# %%
HORIZON = 16
QUANTILES = [0.055, 0.5, 0.945]  # the lower end of the 89% interval, the median, the upper end


def response_to_el_nino(identified, series=PRICE_NAME):
    """Draws of a series' response to an El Niño surprise, with axes (chain, draw, quarter)."""
    irf = identified.impulse_response(horizon=HORIZON).idata.posterior_predictive["irf"]
    return irf.sel(shock=FACTOR_NAME, response=series).values


def share_explained(identified):
    """Draws of the share of 16-quarter-ahead movements in price growth due to El Niño surprises, in %."""
    fevd = identified.fevd(horizon=HORIZON).idata.posterior_predictive["fevd"]
    return 100 * fevd.sel(response=PRICE_NAME, shock=FACTOR_NAME, horizon=15).values


def price_level(growth):
    """The response of the price level, in %: the growth responses summed draw by draw."""
    return np.cumsum(growth, axis=-1)


def median_and_interval(draws, digits=1):
    """Posterior median with its 89% interval, as text."""
    low, mid, high = np.quantile(draws, QUANTILES)
    return f"{mid:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def level_rows(growth):
    """Rows of the tables below for one response of growth: the price level after one and two years."""
    level = price_level(growth)
    return {
        "price level 4 quarters after the surprise (%)": median_and_interval(level[..., 4]),
        "price level 8 quarters after the surprise (%)": median_and_interval(level[..., 8]),
        "probability that the price level is higher after 4 quarters": f"{(level[..., 4] > 0).mean():.2f}",
    }


def plot_band(ax, draws, color, label):
    """Plot the posterior median and 89% interval of a response over the quarters after the surprise."""
    low, mid, high = np.quantile(draws, QUANTILES, axis=(0, 1))
    ax.fill_between(range(HORIZON + 1), low, high, color=color, alpha=0.25, linewidth=0)
    ax.plot(range(HORIZON + 1), mid, color=color, linewidth=1.4, label=label)


# %% [markdown]
# ## 1963–1997: replicating Brunner
#
# We first fit the model over Brunner's 1963–1997 sample (140 estimation quarters). The table
# places our posterior medians and 89% credible intervals beside his published benchmarks.

# %%
food = {"1963–1997": fit("1963–1997", real_food_price)}
growth = response_to_el_nino(food["1963–1997"].identified)
pd.DataFrame(
    {
        "this model, food": [
            median_and_interval(4 * growth[..., 0]),
            median_and_interval(4 * growth[..., 2]),
            median_and_interval(price_level(growth)[..., 4]),
            median_and_interval(share_explained(food["1963–1997"].identified)),
        ],
        "Brunner (1998)": [
            "not discussed",
            "3.5 to 4.0 (all primary commodities)",
            "not reported",
            "19.6 and 23.9 (food; his two El Niño measures)",
        ],
    },
    index=[
        "price growth in the quarter of the surprise, annual rate (percentage points)",
        "price growth 2 quarters after the surprise, annual rate (percentage points)",
        "price level 4 quarters after the surprise (%)",
        "share of movements in price growth explained (%)",
    ],
)

# %% [markdown]
# The model reproduces Brunner's main result. At 2 quarters after an El Niño shock, annualised
# real food price growth rises by 3.9 percentage points (1.7 to 6.0), inside his 3.5 to 4.0
# percentage-point range for all primary commodities (he plotted no response for food alone).
# Cumulated to 4 quarters, real food prices stand 1.7% higher (−0.3% to 3.7%; posterior
# probability 0.91 of a rise).
#
# To put that shock in physical units, the next cell converts it to degrees Celsius.

# %%
typical_surprise = np.median(response_to_el_nino(food["1963–1997"].identified, FACTOR_NAME)[..., 0])
nino3_sd = panel.loc[slice(*SAMPLES["1963–1997"]), "nino3"].std()
print(f"A typical El Niño surprise lifts the factor by {typical_surprise:.2f} standard deviations of Niño 3,")
print(f"which is about {typical_surprise * nino3_sd:.1f} °C in the eastern equatorial Pacific.")

# %% [markdown]
# A single quarterly shock is small: 0.45 standard deviations of Niño 3, or 0.4 °C. During the
# 1997–98 El Niño, Niño 3 rose from −0.6 °C in `1997Q1` to 3.2 °C in `1997Q4` (eight times a
# single shock across 3 consecutive quarters), so major events produce proportionally larger
# price moves.
#
# Two details differ from Brunner. First, real food prices dip in quarter 0 (−5.2 percentage
# points annualised, −9.2 to −1.3) before rising; Brunner's text omitted quarter 0, though his
# SOI figure shows a similar dip. Second, El Niño explains 12.4% (4.9% to 22.9%) of 16-quarter
# food-inflation variance, below Brunner's 19.6% and 23.9%. Because variance shares sum squared
# responses, noisy least-squares coefficients bias OLS shares upwards; our Minnesota prior
# shrinks those noisy lags towards zero.
#
# ## 1999–2024: the aggregate rise disappears
#
# We now fit the identical model and priors to the 104 estimation quarters of `1999Q1–2024Q4`
# (using `1997Q3–1998Q4` as the six initial lags).

# %%
food["1999–2024"] = fit("1999–2024", real_food_price)
pd.DataFrame({
    name: {
        "price growth 2 quarters after the surprise, annual rate (percentage points)": median_and_interval(
            4 * response_to_el_nino(f.identified)[..., 2]
        ),
        **level_rows(response_to_el_nino(f.identified)),
        "share of movements in price growth explained (%)": median_and_interval(share_explained(f.identified)),
    }
    for name, f in food.items()
})

# %% mystnb={"figure": {"caption": "Cumulative response of the real food price level to a one-standard-deviation El Niño shock in each sample: posterior median and 89% credible interval.", "name": "fig-el-nino-two-samples"}, "image": {"alt": "Cumulative real food price response over 16 quarters after an El Niño shock: in 1963-1997 the median dips initially then rises to 2.4% by quarter 8, whereas in 1999-2024 it remains negative, at −1.2% after 4 quarters."}}
fig, ax = plt.subplots()
for (name, f), color in zip(food.items(), plotting.COLORS.cycle, strict=False):
    plot_band(ax, price_level(response_to_el_nino(f.identified)), color, name)
ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.6)
ax.set_xlabel("Quarters after the surprise")
ax.set_ylabel("%")
plotting.serif_title("Food prices rise in Brunner's sample, not after it", ax)
_ = plotting.legend_below(ax, pad=0.22)  # below the x-axis label

# %% [markdown]
# After 1998 the aggregate rise disappears ({numref}`fig-el-nino-two-samples`). At 2 quarters,
# annualised price growth is −1.6 percentage points (−3.8 to 0.6); at 4 quarters, the real food
# price stands 1.2% lower (−3.2% to 0.8%; probability 0.17 of a rise), and the 16-quarter
# variance share drops from 12.4% to 3.2% (0.7% to 8.9%).
#
# Both samples carry a 4.0 percentage-point credible interval at 4 quarters, so 1999–2024
# spans everything from a 3.2% decline to a 0.8% rise. The post-1998 data nevertheless reject
# Brunner's positive response, as comparing posterior draws directly shows.

# %%
early, late = (price_level(response_to_el_nino(f.identified))[..., 4].ravel() for f in food.values())
print(f"Probability that the response after 4 quarters is lower in 1999–2024 than in 1963–1997: {(late < early).mean():.2f}")

# %% [markdown]
# The posterior probability that the 4-quarter response fell after 1998 is 0.95. Pacific
# variability did not weaken: Niño 3 keeps a 0.93 °C standard deviation across both sample
# windows (0.81 °C over `1999Q1–2024Q4` alone), and 1999–2024 holds two of the five strongest El
# Niños since 1961 (2015–16 at 2.8 °C and 2023–24 at 2.1 °C). The climate signal stayed intact
# while the aggregate price response changed sign.
#
# ## Separating El Niño from La Niña
#
# Our linear VAR embeds a restrictive symmetry: because $g_t$ is linear in $f_t$, a La Niña
# shock must produce the exact negative of an El Niño shock. A 1.2% fall after El Niño and a
# 1.2% rise after La Niña are mathematically identical under linearity, so the baseline model
# cannot separate the two.
#
# Agronomy challenges that symmetry. Both drought and flooding cut harvests, and each phase
# stresses major exporters: {cite:t}`iizumi2014` show that global yields of maize, rice, wheat,
# and soybeans all tend to fall in La Niña years, whereas El Niño lifts soybean yields while
# reducing or leaving unchanged the other three.
#
# To decouple the two phases, we extend price growth into a **separated model**:
#
# $$
# g_t = \tilde g_t + \mu + \sum_{l=0}^{6} \kappa_l \, \bigl(|f_{t-l}| - c\bigr),
# $$
#
# where $(\,f_t, \tilde g_t\,)$ follows the same VAR(6). The added sum, the **common part**,
# depends only on $|f_{t-l}|$, so warm and cold departures move it identically. Here
# $\kappa_0, \dots, \kappa_6$ are estimated weights, $\mu$ is an intercept, and $c$ is the
# sample mean of standardised $|\text{Niño 3}|$. Combining the odd linear VAR response with the
# even common part separates the phases: $\text{linear} + \text{common}$ for El Niño and
# $-\text{linear} + \text{common}$ for La Niña. Setting every $\kappa_l = 0$ recovers the linear
# VAR, letting the data govern any asymmetry.
#
# Because `block` accepts any computed array, `separated_model` reuses `model` unchanged by
# wrapping `block` to subtract the common part from price growth before evaluating the VAR.
#
# :::{dropdown} Priors and impulse-response calculation for the separated model
# Each $\kappa_l$ takes a zero-mean Normal prior with the same standard deviation that the
# Minnesota prior assigns to lag $l$ of $f_t$ in the growth equation (lag 0 takes the lag-1
# scale), shrinking the common and linear parts equally. The intercept $\mu$ has a
# $\mathcal{N}(0, 1)$ prior, and pre-sample values of $|f_t|$ are set to $c$.
#
# From neutral initial conditions ($f_t = 0$ for $t < 0$) with no later shocks, a
# one-standard-deviation El Niño or La Niña shock moves the factor along $\pm \psi_h$, its
# linear VAR impulse response. The common growth response at horizon $h$ is therefore
# $\sum_{l=0}^{6} \kappa_l \, |\psi_{h-l}|$ (with $\psi_{h-l} = 0$ for $h < l$), evaluated draw
# by draw in `common_part`.
# :::


# %%
def separated_model(indices, growth, block, common_part_sd, centre):
    common_coefficients = numpyro.sample("common_coefficients", dist.Normal(0.0, common_part_sd).to_event(1))
    common_intercept = numpyro.sample("common_intercept", dist.Normal(0.0, 1.0))

    def block_on_the_linear_part(endog):
        factor, growth = endog[:, 0], endog[:, 1]
        size = jnp.concatenate([jnp.zeros(N_LAGS), jnp.abs(factor) - centre])
        lagged_size = jnp.stack([size[N_LAGS - lag : len(size) - lag] for lag in range(N_LAGS + 1)], axis=1)
        return block(jnp.column_stack([factor, growth - common_intercept - lagged_size @ common_coefficients]))

    model(indices, growth, block_on_the_linear_part)


def fit_separated(sample_name, price):
    """As `fit`, for the separated model."""
    sample = prepare(sample_name, price)
    spec, block, endog_scales = compile_var(sample)
    # The Minnesota prior's standard deviations of the weights on the lagged factor in the growth equation.
    lag_sd = TIGHTNESS * CROSS_SHRINKAGE * endog_scales[1] / endog_scales[0] / np.arange(1, N_LAGS + 1)
    separated = partial(
        separated_model,
        common_part_sd=np.concatenate([lag_sd[:1], lag_sd]),
        centre=np.abs(sample.indices[:, 0]).mean(),
    )
    start = {"common_coefficients": np.zeros(N_LAGS + 1), "common_intercept": np.zeros(())}
    mcmc = sample_posterior(separated, block, sample, extra_start=start)
    samples = mcmc.get_samples(group_by_chain=True)
    return Fit(sample, samples, identify(spec, block, samples, sample), diagnostics(mcmc, block))


def common_part(f):
    """Draws of the part of the growth response common to El Niño and La Niña surprises."""
    path = np.abs(response_to_el_nino(f.identified, FACTOR_NAME))
    coefficients = np.asarray(f.samples["common_coefficients"])
    common = np.zeros_like(path)
    for lag in range(N_LAGS + 1):
        common[..., lag:] += coefficients[..., lag, None] * path[..., : HORIZON + 1 - lag]
    return common


separated = {name: fit_separated(name, real_food_price) for name in SAMPLES}
phases = {}
for name, f in separated.items():
    linear, common = response_to_el_nino(f.identified), common_part(f)
    phases[name] = {"El Niño surprise": linear + common, "La Niña surprise": common - linear, "common part": common}
pd.concat({
    name: pd.DataFrame({surprise: level_rows(growth) for surprise, growth in responses.items()}).T
    for name, responses in phases.items()
})

# %% mystnb={"figure": {"caption": "Cumulative response of the real food price level to one-standard-deviation El Niño and La Niña shocks in the separated model, in each sample: posterior medians and 89% credible intervals.", "name": "fig-el-nino-phases"}, "image": {"alt": "Two panels of cumulative real food price responses over 16 quarters. In 1963-1997 the El Niño response rises to 3.4% at quarter 4 and 4.6% at quarter 8 while the La Niña response stays near zero; in 1999-2024 the La Niña response rises to 2.6% at quarter 4 while the El Niño response stays near zero."}}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (name, responses) in zip(axes, phases.items(), strict=True):
    for surprise, color in zip(["El Niño surprise", "La Niña surprise"], plotting.COLORS.cycle, strict=False):
        plot_band(ax, price_level(responses[surprise]), color, surprise)
    ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.6)
    ax.set_xlabel("Quarters after the surprise")
    ax.set_title(name)
axes[0].set_ylabel("%")
_ = axes[0].legend(frameon=False)

# %% [markdown]
# Separating the phases turns the sign flip into two one-sided responses
# ({numref}`fig-el-nino-phases`). In 1963–1997, an El Niño shock lifts real food prices by 3.4%
# (0.3% to 6.5%; probability 0.96) at 4 quarters and 4.6% (0.6% to 8.9%) at 8 quarters, while a
# La Niña shock moves them by 0.1% (−3.5% to 3.8%; probability 0.52). In 1999–2024, the roles
# reverse: a La Niña shock lifts prices by 2.6% (−0.8% to 6.3%; probability 0.89) at 4 quarters,
# while El Niño leaves them flat at 0.2% (−3.0% to 3.5%; probability 0.53).
#
# The baseline linear VAR had reported half the gap between those two paths: $(3.4 - 0.1)/2
# \approx 1.7\%$ before 1998 and $(0.2 - 2.6)/2 = -1.2\%$ after 1998. Its sign flipped because
# price pressure migrated from El Niño to La Niña, not because El Niño started cutting food
# prices. Even so, evidence for aggregate asymmetry remains moderate: the common part leans
# positive in both periods (1.7%, probability 0.85, in 1963–1997; 1.4%, probability 0.80, in
# 1999–2024), yet both 89% intervals include zero.
#
# ## Relative crop prices: what the global index hides
#
# A global food index averages crops grown on opposite sides of the Pacific, where ENSO drives
# weather in opposite directions. Palm oil and rice come primarily from South and Southeast
# Asia, where El Niño causes drought; soybeans and maize are exported mainly from the United
# States, Brazil, and Argentina, where La Niña brings drought, and our wheat price tracks US
# hard red winter wheat. If Pacific weather moves harvests, El Niño should raise the Asian
# basket relative to the American basket, and La Niña should lower it.
#
# Modelling that trans-Pacific spread brings two advantages. First, warm and cold phases should
# act symmetrically on a cross-Pacific ratio, restoring the baseline linear VAR. Second,
# comparing one food basket against another cancels common global shocks (energy costs, global
# demand booms, and dollar swings) that obscured {numref}`fig-el-nino-data`.
#
# We define the **relative crop price** as 100 times the mean log price of palm oil and rice
# minus the mean log price of soybeans, maize, and wheat, grouping crops purely by geography
# before inspecting prices, and pass it to the unchanged `fit` function.

# %%
ASIAN_CROPS = ["palm_oil_price", "rice_price"]
AMERICAN_CROPS = ["soybean_price", "maize_price", "wheat_price"]
relative_crop_price = 100 * (np.log(panel[ASIAN_CROPS]).mean(axis=1) - np.log(panel[AMERICAN_CROPS]).mean(axis=1))
crops = {name: fit(name, relative_crop_price) for name in SAMPLES}
pd.DataFrame({name: level_rows(response_to_el_nino(f.identified)) for name, f in crops.items()})

# %% mystnb={"figure": {"caption": "Cumulative response of palm oil and rice prices relative to soybeans, maize, and wheat following a one-standard-deviation El Niño shock in each sample: posterior median and 89% credible interval.", "name": "fig-el-nino-crops"}, "image": {"alt": "Cumulative relative crop price response over 16 quarters after an El Niño shock: in 1999-2024 the median rises to 3.8% by quarter 4 with its entire 89% interval above zero, whereas in 1963-1997 the median reaches 1.3% at quarter 4 and its interval spans zero."}}
fig, ax = plt.subplots()
for (name, f), color in zip(crops.items(), plotting.COLORS.cycle, strict=False):
    plot_band(ax, price_level(response_to_el_nino(f.identified)), color, name)
ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.6)
ax.set_xlabel("Quarters after the surprise")
ax.set_ylabel("%")
plotting.serif_title("After 1998 El Niño shifts prices between crops", ax)
_ = plotting.legend_below(ax, pad=0.22)  # below the x-axis label

# %% [markdown]
# Stripping out common global shocks exposes a sharp post-1998 signal ({numref}`fig-el-nino-crops`).
# In 1999–2024, an El Niño shock raises palm oil and rice prices by 3.8% (1.4% to 6.4%;
# probability 0.99) relative to soybeans, maize, and wheat at 4 quarters, holding at 3.9% (1.1%
# to 7.4%) at 8 quarters; La Niña produces the opposite shift. In 1963–1997, the 4-quarter shift
# is 1.3% (−1.2% to 3.8%; probability 0.80). Before 1998, El Niño lifted the broad index without
# opening a clear cross-crop wedge; since 1998, it has opened a 3.8% cross-crop wedge while
# leaving the broad index nearly flat.
#
# World Bank index weights link this spread to the separated model. Soybeans (with soybean oil
# and meal), maize, and wheat carry about 45% of the food index, whereas palm oil, rice, and
# coconut oil carry about 22%. Because American crops hold twice the weight of Asian crops, a La
# Niña squeeze in the Americas lifts the headline index more than an El Niño squeeze in Asia,
# matching the post-1998 direction (we leave a formal test of this weighting link for future
# work).
#
# ## Conclusions and limitations
#
# Brunner's aggregate inflation effect describes 1963–1997 and breaks down in 1999–2024. Over
# the past 26 years, ENSO forecasts offer weak guidance for headline food inflation (+2.6% after
# La Niña, 0.2% after El Niño, both intervals crossing zero), while reliably forecasting
# relative prices across the Pacific (+3.8% for palm oil and rice over soybeans, maize, and
# wheat after El Niño; probability 0.99).
#
# Using a different econometric design, {cite:t}`borrallo2024` at the Banco de España reach a
# matching conclusion: a strong El Niño food-price response in 1972–1992 "completely fades away"
# in 1997–2023, while La Niña switches from lowering to raising prices, prompting them to write:
# "We do not have an explanation for that." Our six VAR fits document the same empirical shift
# without isolating its structural cause.
#
# Three limitations qualify these results:
#
# - **Few extreme events:** `1963–1997` contains 3 El Niños with Niño 3 at or above 1.5 °C
#   (1972–73, 1982–83, and 1997–98) and `1999–2024` contains 2 (2015–16 and 2023–24), keeping
#   aggregate credible intervals wide.
# - **Exploratory sequence:** We fixed all priors before fitting `1963–1997`, but added the
#   post-1998 split, separated phase model, and crop spread sequentially to diagnose why the
#   aggregate effect vanished rather than as a single pre-registered test.
# - **Constant innovation volatility:** The VAR assumes constant shock variance
#   (homoscedasticity) within each sample, even though quarterly real food price growth had a
#   standard deviation of 9.9% in the 1970s versus 3.2% in the 1960s and 3.9% to 7.4% in every
#   decade since 1980.
#
# Waiting for new extreme Pacific events to narrow aggregate intervals will take decades. Two
# finer-grained designs can test the mechanism sooner: tracing local ENSO anomalies to national
# harvests and export prices across producing countries, or measuring crop-futures reactions to
# monthly NOAA ENSO forecast revisions (12 updates per year, or 300 events over 25 years).
#
# ## Model checks
#
# ### Measurement validity
#
# The table below reports posterior medians and 89% credible intervals for the loadings and
# measurement-error standard deviations in both baseline food-index fits.

# %%
def measurement(f):
    """Posterior medians and 89% intervals of the loadings and measurement errors of one fit."""
    loadings = np.asarray(f.samples["free_loadings"])
    errors = np.asarray(f.samples["measurement_error_standard_deviation"])
    return pd.DataFrame(
        {
            "loading": ["1 (fixed)", *[median_and_interval(loadings[..., k], 2) for k in range(len(INDEX_NAMES) - 1)]],
            "measurement-error standard deviation": [
                median_and_interval(errors[..., k], 2) for k in range(len(INDEX_NAMES))
            ],
        },
        index=INDEX_LABELS,
    )


pd.concat({name: measurement(f) for name, f in food.items()}, axis=1)

# %% [markdown]
# Niño 4 loads positively (0.84 in 1963–1997; 0.90 in 1999–2024) and both pressure indices load
# negatively (−0.88 to −1.04), matching ENSO physics. Measurement-error standard deviations
# range from 0.17 to 0.59, well below the unit standard deviation of each standardised index, so
# the common factor drives most of the variation in all four series.
#
# ### MCMC convergence
#
# The table below reports four diagnostics across all six fits, covering every sampled parameter
# including the quarterly latent factor:
#
# - **Divergent transitions:** steps where NUTS's numerical integrator loses accuracy in regions
#   of sharp curvature; any non-zero count warrants a sensitivity check.
# - **Largest R-hat:** compares between-chain and within-chain variance (values near 1 indicate
#   convergence); {cite:t}`vehtari2021` recommend staying below 1.01.
# - **Smallest bulk effective sample size:** equivalent independent posterior draws;
#   {cite:t}`vehtari2021` recommend at least 100 per chain (400 across 4 chains).
# - **Chains with reversed loading signs:** chains stuck in the secondary sign-flipped mode
#   noted under "Initialising the sampler".

# %%
pd.DataFrame({
    **{f"food index, {name}": f.diagnostics for name, f in food.items()},
    **{f"food index, phases separated, {name}": f.diagnostics for name, f in separated.items()},
    **{f"relative crop price, {name}": f.diagnostics for name, f in crops.items()},
}).T

# %% [markdown]
# Every fit passes convergence checks: maximum $\hat{R}$ is 1.004, minimum bulk effective sample
# size is 899, and 0 chains flip sign. Five fits record 0 divergent transitions; the 1999–2024
# relative-crop-price fit records 2 out of 16,000 draws. Sampling is tighter after 1998 because
# the Equatorial SOI's measurement-error standard deviation drops from 0.39 (0.34 to 0.44) in
# 1963–1997 to 0.17 (0.11 to 0.23) in 1999–2024, pinning the latent factor close to that index
# and creating narrow curvature that NUTS traverses more slowly. Re-running all six fits with a
# different random key and with `target_accept_prob=0.95` shifted no median or 89% interval
# endpoint of any price response by more than 0.1 percentage points.
#
# In CI smoke-render previews (`IMPULSO_DOCS_CI=1`), the sampler runs only 2 chains of 50 draws
# after 200 warm-up iterations, so preview tables and figures differ from the full-run values
# cited above.
#
# ## Building a similar model with Impulso
#
# Six steps adapt this latent-variable VAR pattern to other problems:
#
# 1. **Compile** the VAR once with `VAR.compile_for_numpyro` outside the NumPyro model.
# 2. **Call** the compiled block inside NumPyro on observed, sampled (`el_nino_factor`), or
#    computed (`growth` minus common part) series.
# 3. **Sample** the joint posterior with NUTS, initialising VAR sites at `block.initial_point`.
# 4. **Convert** draws to a `FittedVAR` via `block.posterior_from_samples` and
#    `FittedVAR.from_posterior`.
# 5. **Identify and analyse** with standard Impulso tools (`Cholesky`, `impulse_response`,
#    `fevd`).
# 6. **Reuse** the block across samples, target series, or outer NumPyro wrappers.
#
# [A VAR Inside a NumPyro Model](var-in-numpyro.py) details each step and the current limits of
# compiled blocks.
#
# ## Data sources and licences
#
# - **Niño 3 and Niño 4:** NOAA Climate Prediction Center, Niño-region sea-surface temperature
#   anomalies from the Extended Reconstructed Sea Surface Temperature, version 5
#   {cite:p}`huang2017`, 1991–2020 base period, file
#   [`ersst5.nino.mth.91-20.ascii`](https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.91-20.ascii).
#   **Southern Oscillation Index:** NOAA Climate Prediction Center, file
#   [`soi`](https://www.cpc.ncep.noaa.gov/data/indices/soi), standardised table. **Equatorial
#   Southern Oscillation Index:** NOAA Climate Prediction Center, file
#   [`reqsoi.for`](https://www.cpc.ncep.noaa.gov/data/indices/reqsoi.for). These series are NOAA
#   National Weather Service material in the public domain and not subject to copyright
#   protection ([National Weather Service disclaimer](https://www.weather.gov/disclaimer)). We
#   averaged all four series to quarters and standardised them.
# - **Food price index and crop prices:** World Bank, Commodity Price Data (the Pink Sheet),
#   monthly Food price index and the prices of palm oil, rice (Thai 5%), soybeans, maize, and
#   wheat (US hard red winter), from
#   [World Bank Commodity Markets](https://www.worldbank.org/en/research/commodity-markets),
#   licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
#   We transformed the series by averaging them to quarters, deflating the food price index by
#   the US consumer price index, computing the log relative crop price, and taking 100 times the
#   quarterly first difference of each logarithm. The index weights cited above come from the
#   same workbook, sheet "Index Weights".
# - **Consumer price index:** US Bureau of Labor Statistics, consumer price index for all urban
#   consumers, all items in U.S. city average, seasonally adjusted (series CUSR0000SA0), in the
#   public domain. Source: Bureau of Labor Statistics.
#
# Full bibliographic details for all cited works appear on the
# [project bibliography](../references.md) page.
