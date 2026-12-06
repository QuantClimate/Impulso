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
# # Probabilistic Forecasts

# %% tags=["remove-cell"]
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% [markdown]
# A classical vector autoregression (VAR), which predicts each variable from past values of the
# whole system, delivers point forecasts. A Bayesian VAR produces a **posterior predictive
# distribution** over future paths, widening intervals where information is thin and narrowing
# them where the data pin down the dynamics.
#
# Two sources drive forecast uncertainty: imprecision in the estimated coefficients and fresh
# random shocks arriving each period. By default, `forecast()` includes both; the
# [section below](#what-the-bands-include) shows how omitting future shocks understates
# uncertainty, most sharply at short horizons.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import VAR, VARData
from impulso.samplers import NUTSSampler

plotting.use_ledger_style()

# %% [markdown]
# ## Setup
#
# We reuse the three-variable VAR(1) data-generating process from the
# [quickstart tutorial](quickstart.py): 200 quarterly observations (`2000Q1–2049Q4`) of GDP
# growth (`gdp_growth`), inflation (`inflation`), and an interest rate (`rate`), driven by
# independent Gaussian shocks with standard deviation 0.1. Fitting `VAR(lags=1, prior="minnesota")`
# shrinks lag coefficients towards a simple benchmark; the No-U-Turn Sampler (NUTS) draws 2
# chains of 500 samples after 500 warm-up iterations (1,000 posterior draws in total).

# %%
rng = np.random.default_rng(42)
T = 200
n_vars = 3

A_true = np.array([
    [0.6, 0.0, -0.1],
    [0.2, 0.5, 0.0],
    [0.0, 0.15, 0.4],
])

y = np.zeros((T, n_vars))
for t in range(1, T):
    y[t] = A_true @ y[t - 1] + rng.standard_normal(n_vars) * 0.1

index = pd.date_range("2000-01-01", periods=T, freq="QS")
data = VARData(endog=y, endog_names=["gdp_growth", "inflation", "rate"], index=index)

sampler = NUTSSampler(draws=500, tune=500, chains=2, cores=1, random_seed=42)
fitted = VAR(lags=1, prior="minnesota").fit(data, sampler=sampler)
fitted

# %% [markdown]
# ## Point forecasts
#
# Calling `.forecast(steps=8)` returns a `ForecastResult` holding 1,000 predictive paths 8
# quarters ahead; `.median()` extracts the posterior median at each horizon.

# %%
fcast = fitted.forecast(steps=8)
fcast.median()

# %% [markdown]
# Rows `0–7` correspond to horizons 1 to 8 quarters ahead. Because this VAR(1) is stationary
# (its lag effects decay over time), the median forecasts converge towards the long-run mean as
# the horizon grows.
#
# ## Credible intervals
#
# `.hdi()` returns the **highest density interval** (HDI): the narrowest interval containing a
# specified share of posterior probability mass. Following ArviZ, we use `prob=0.89` (the
# default) rather than `0.95` to discourage treating a 95% cutoff as exact.

# %%
hdi = fcast.hdi(prob=0.89)

print("Lower bounds:")
print(hdi.lower)
print("\nUpper bounds:")
print(hdi.upper)

# %% [markdown]
# The bands widen with the horizon as two forces compound: fresh shocks accumulate each quarter,
# and coefficient uncertainty propagates forward because every forecast step conditions on the
# previous one.
#
# ## Visualise the forecast
#
# `.plot()` draws a three-panel fan chart showing the posterior median (line) and default 89% HDI
# (shaded band).

# %% mystnb={"image": {"alt": "Fan chart of 8-quarter forecasts for GDP growth, inflation, and the interest rate: posterior median lines with 89% credible bands that widen with horizon."}}
fig = fcast.plot()

# %% [markdown]
# Because this stationary VAR(1) forgets initial conditions quickly, the bands widen over the
# first 3 to 4 quarters before levelling off near each variable's long-run spread. `gdp_growth`
# and `inflation` have the widest bands, matching their higher own-lag persistence in `A_true`
# (0.6 and 0.5, versus 0.4 for `rate`).
#
# ## What the bands include
#
# The forecast above uses the default `include_shock_uncertainty=True` (density mode), combining
# **parameter uncertainty** (posterior spread over the estimated coefficients) with **shock
# uncertainty** (a fresh innovation drawn at each future quarter). Pass `seed` in density mode to
# make simulated shocks reproducible.
#
# Setting `include_shock_uncertainty=False` switches future shocks off, propagating only the
# posterior over conditional-mean paths. That distribution suits scenario comparisons of expected
# paths, yet omits the shocks that drive realised outcomes; reporting it as a predictive interval
# understates forecast uncertainty.

# %%
mean_fcast = fitted.forecast(steps=8, include_shock_uncertainty=False)
density_fcast = fitted.forecast(steps=8, include_shock_uncertainty=True, seed=42)

mean_hdi = mean_fcast.hdi(prob=0.89)
density_hdi = density_fcast.hdi(prob=0.89)

# %% [markdown]
# Plotting both 89% bands together shows the gap: the inner band (`parameter only`) reflects
# parameter uncertainty alone, whereas the wider outer band (`full predictive`) adds future
# shocks.

# %% mystnb={"image": {"alt": "Three-panel comparison of 89% forecast bands for gdp_growth, inflation, and rate across horizons 1 to 8: the outer full predictive band encloses a narrower parameter-only inner band, with the widest relative gap at horizon 1."}}
horizons = range(1, 9)
fig, axes = plt.subplots(1, n_vars, figsize=(12, 4), squeeze=False)

for i, name in enumerate(data.endog_names):
    ax = axes[0][i]
    med = density_fcast.median()[name].values
    ax.fill_between(
        horizons, density_hdi.lower[name], density_hdi.upper[name],
        alpha=0.25, color="C0", label="full predictive",
    )
    ax.fill_between(
        horizons, mean_hdi.lower[name], mean_hdi.upper[name],
        alpha=0.5, color="C1", label="parameter only",
    )
    ax.plot(horizons, med, color=plotting.COLORS.ink, lw=1)
    plotting.serif_title(name, ax)
    ax.set_xlabel("horizon")

_ = plotting.legend_below(axes[0][0], per_row=2)

# %% [markdown]
# The understatement peaks at horizon 1. Because 200 quarterly observations pin down the VAR(1)
# coefficients tightly, the parameter-only band starts narrow while the one-step outcome still
# absorbs a full shock. The ratio of the two 89% band widths quantifies this gap across horizons
# 1 to 8:

# %%
width_mean = mean_hdi.upper - mean_hdi.lower
width_density = density_hdi.upper - density_hdi.lower

ratio = (width_density / width_mean).round(1)
ratio.index = range(1, 9)
ratio.index.name = "horizon"
ratio

# %% [markdown]
# Each entry gives the width multiple of the full predictive band over the parameter-only band.
# The multiple peaks at horizon 1 and declines across horizons 2 to 8 as compounding coefficient
# uncertainty claims a larger share of total variance, overturning the intuition that near-term
# forecasts leave the least room for surprise.
#
# ## Exporting to a DataFrame
#
# `.to_dataframe()` exports the posterior median forecasts as a pandas DataFrame indexed by
# `step` (`0–7`) with one column per variable.

# %%
fcast.to_dataframe()

# %% [markdown]
# ## Summary
#
# A Bayesian VAR's posterior predictive distribution combines coefficient and shock uncertainty
# across every horizon, and leaving shocks out (`include_shock_uncertainty=False`) narrows the
# intervals most sharply at horizon 1. To trace how individual structural shocks propagate
# through the system, such as an unexpected rate rise affecting inflation, see the
# [Structural Analysis tutorial](structural-analysis.py).
#
