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
# # Counterfactuals, conditional forecasts, and structural scenarios
# ## "What if" analysis in the style of Antolín-Díaz, Petrella, and Rubio-Ramírez (2021)
#
# Policy debates turn on three "what if" questions. What would prices have done without a
# past shock? How does the forecast change if a central bank holds rates at 2% for 12
# months? And if only named shocks move the rate, how plausible is that path?
#
# A **vector autoregression (VAR)** predicts each variable from past values of all
# variables. Its **reduced-form** forecast errors correlate across series;
# **identification** decomposes them into independent **structural shocks**. Impulso
# answers all three questions with one stacked-shock engine following
# {cite:t}`antolinDiazPetrellaRubioRamirez2021`:
#
# | Question | Method | Object |
# |----------|--------|--------|
# | What would history have looked like without shock $j$? | `counterfactual()` | `IdentifiedVAR` |
# | What is the forecast if variable $i$ follows path $x$? | `conditional_forecast()` | `FittedVAR` |
# | Same path, absorbed only by named shocks, and how plausible is it? | `structural_scenario()` | `IdentifiedVAR` |
#
# A **conditional forecast**, introduced by {cite:t}`waggonerZha1999`, lets every shock
# adjust to match the path. Because its forecasts are invariant to the identification
# scheme, `conditional_forecast()` lives on `FittedVAR` and needs no identification. A
# **structural scenario** restricts which shocks may adjust, so identification determines
# the result. Each scenario also reports a plausibility statistic following
# {cite:t}`leeperZha2003`'s "modest policy interventions", measuring how far the required
# shocks depart from their unconditional distribution.
#
# :::{admonition} The Lucas critique still applies
# :class: warning
#
# All three methods hold the estimated VAR coefficients fixed while editing or constraining
# shocks, modelling a fixed-path intervention while keeping the policy rule unchanged.
# Under the Lucas critique, large departures from past behaviour can shift private
# expectations and invalidate fixed parameters. As {cite:t}`leeperZha2003` formalise, the
# approximation degrades as interventions grow less modest; view scenarios flagged as
# implausible with scepticism.
# :::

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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import VAR, VARData, ShockPath, VariablePath
from impulso.identification import Cholesky
from impulso.samplers import NUTSSampler

plotting.use_ledger_style()

# %% [markdown]
# ## Data and model
#
# We reuse the three-variable US monetary system from the
# [monetary policy tutorial](monetary-policy.py): 100 times log industrial production
# (`output`) and the log consumer price index (CPI, `prices`), where a 1-unit shift equals
# roughly 1%, alongside the effective federal funds rate in percentage points (`rate`). The
# sample covers 516 monthly observations from January 1965 to December 2007, ending before
# the post-2008 zero lower bound (when rates sat near 0%). We fit a 12-lag VAR (`lags=12`)
# with a **Minnesota prior**, shrinking distant and cross-variable lags towards zero across
# 108 lag coefficients and 504 effective observations.
#
# {cite:t}`antolinDiazPetrellaRubioRamirez2021` study a quarterly system with sign,
# narrative, and long-run restrictions. Here we pair Impulso's full scenario engine with a
# monthly recursive (Cholesky) ordering as a simpler benchmark on the same calibrated
# plausibility scale.

# %%
df = pd.read_csv("data/monetary_policy.csv", index_col="date", parse_dates=True)
df = df.loc[:"2007-12"]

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
        random_seed=123,
        target_accept=0.9,
        nuts_sampler="nutpie",
    )

data = VARData.from_df(df, endog=["output", "prices", "rate"])
fitted = VAR(lags=12, prior="minnesota").fit(data, sampler=sampler)
identified = fitted.set_identification_strategy(Cholesky(ordering=["output", "prices", "rate"]))

# %% [markdown]
# Ordering `rate` last in the **Cholesky factorisation** of the innovation covariance
# restricts the third shock (labelled `rate` below) to move the funds rate on impact
# without moving output or prices within the same month, identifying it as the **monetary
# policy shock**.
#
# ## 1. Historical counterfactual: the Volcker disinflation without the shocks
#
# Between October 1979 and August 1982, Paul Volcker's Federal Reserve pushed the federal
# funds rate from 11.43% in September 1979 to a sample peak of 19.10% in June 1981. In the
# VAR, that 35-month window holds a run of large monetary policy shocks: rate moves beyond
# the systematic response to output and prices.
#
# `counterfactual()` removes those shocks. For each posterior draw, it recovers the
# realised structural shocks, zeroes `rate` over the 35 months (`values=0.0`), and
# propagates the VAR from the observed initial conditions. Because `counterfactual()` edits
# realised shocks without resampling innovations, the 89% highest density interval (HDI)
# reflects posterior parameter and shock-matrix uncertainty alone.

# %% mystnb={"figure": {"caption": "Actual paths versus the counterfactual posterior median with the monetary policy shock zeroed from October 1979 to August 1982 (shown over 1978–1986). The shaded band marks the counterfactual's 89% highest density interval (HDI).", "name": "volcker-counterfactual"}, "image": {"alt": "Actual versus counterfactual paths for output, prices, and the rate over 1978–1986 with 89% HDI bands: without Volcker-era monetary shocks the funds rate path is markedly lower."}}
cf = identified.counterfactual(
    shocks=[ShockPath(shock="rate", values=0.0, start="1979-10-01", end="1982-08-01")],
    start="1978-01-01",
    end="1986-12-01",
)
fig = cf.plot()

# %% [markdown]
# `difference()` returns the posterior median of `actual - counterfactual`: the cumulative
# effect of the Volcker shocks on each series. Zeroing a shock across the full sample
# reproduces its **historical decomposition** (its cumulative historical contribution) draw
# for draw. A windowed edit leaves the gap at zero before October 1979 and lets it persist
# after August 1982, because the counterfactual propagates its own lags forward. Below are
# the first 8 months of 1980 ($100 \times \ln$ units for `output` and `prices`; percentage
# points for `rate`).

# %%
cf.difference().loc["1980-01-01":"1983-01-01"].round(2).head(8)

# %% [markdown]
# ## 2. Conditional forecast: pinning the 2008 easing path
#
# The sample ends in December 2007 with the funds rate at 4.24% (target 4.25%); over 2008,
# the Federal Reserve cut the target to 0.25%. We condition the VAR at December 2007 on
# that 12-month rate path to forecast output and prices.
#
# Following {cite:t}`waggonerZha1999`, `conditional_forecast()` pins chosen future values
# while letting every shock adjust. By default (`path_uncertainty="none"`), every draw hits
# the pins exactly while unpinned variables keep full predictive uncertainty. Insert
# `np.nan` at any step left unconstrained.

# %% mystnb={"figure": {"caption": "Conditional forecast over the 12 months of 2008 with the funds rate pinned to the approximate easing path. Crosses mark the pinned values; shaded bands show the 89% HDI.", "name": "conditional-2008"}, "image": {"alt": "Conditional forecast fan chart over 12 steps of 2008: the funds rate is pinned to the easing path (crosses) while output and prices keep full 89% HDI predictive bands."}}
# The approximate 2008 federal-funds target path (policy meetings, rounded).
easing_path = np.array([3.0, 3.0, 2.25, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 0.25])

cf_2008 = fitted.conditional_forecast(
    steps=12,
    conditions=[VariablePath(variable="rate", values=easing_path)],
    seed=123,
)
fig = cf_2008.plot()

# %% [markdown]
# ## 3. Structural scenario: which shocks adjust, and how plausible is the path?
#
# In a conditional forecast, demand, supply, and policy shocks all combine to deliver the
# pinned rate path. A **structural scenario** restricts which shocks may absorb the pins,
# following {cite:t}`antolinDiazPetrellaRubioRamirez2021`. Setting `adjusting=["rate"]`
# assigns the entire 2008 easing to monetary policy shocks while non-policy shocks keep
# their unconditional distributions: the Federal Reserve chooses this path on its own.
#
# Both methods compute two per-draw plausibility diagnostics, summarised by
# `plausibility()`:
#
# - **`q`:** squared Mahalanobis distance of the pinned values from their unconditional
#   Gaussian distribution ($\chi^2_r$ reference for $r$ restrictions when all shocks
#   adjust), measuring total squared shock size.
# - **`q_cal`:** the calibrated statistic of {cite:t}`antolinDiazPetrellaRubioRamirez2021`
#   on $[0.5, 1]$, mapping the Kullback–Leibler (KL) divergence between conditional and
#   unconditional shock distributions via {cite:t}`mcculloch1989` (labelled
#   `calibrated plausibility q` in figure titles). Values near 0.5 match the unconditional
#   forecast; values near 1 flag implausible departures. Hard pins
#   (`path_uncertainty="none"`) collapse conditional variance to zero, making KL divergence
#   infinite and pushing `q_cal` to 1. Setting `path_uncertainty="unconditional"` constrains
#   only the conditional mean while keeping the unconditional covariance, yielding finite
#   `q_cal` values as in the paper's headline mode.

# %% mystnb={"figure": {"caption": "Structural scenario for 2008: the same easing path absorbed solely by monetary policy shocks, with unconditional forecast uncertainty (path_uncertainty='unconditional') and 89% HDI bands.", "name": "structural-scenario-2008"}, "image": {"alt": "Structural scenario fan chart for 2008: the easing path absorbed solely by monetary policy shocks, shown with unconditional-width 89% HDI bands."}}
scenario = identified.structural_scenario(
    steps=12,
    conditions=[VariablePath(variable="rate", values=easing_path)],
    adjusting=["rate"],
    path_uncertainty="unconditional",
    seed=123,
)
fig = scenario.plot()

# %% [markdown]
# We compare two 12-month policy paths as pure monetary policy choices
# (`path_uncertainty="unconditional"`): the 2008 easing (3.0% down to 0.25%) and a flat
# hold at 4.25%.

# %%
hold_path = np.full(12, 4.25)
rows = {}
for name, path in {"2008 easing": easing_path, "hold at 4.25%": hold_path}.items():
    scn = identified.structural_scenario(
        steps=12,
        conditions=[VariablePath(variable="rate", values=path)],
        adjusting=["rate"],
        path_uncertainty="unconditional",
        seed=123,
    )
    summary = scn.plausibility()
    rows[name] = {
        "q (median)": round(summary["q_median"], 1),
        "calibrated q": round(summary["q_calibrated_median"], 2),
    }
pd.DataFrame(rows).T

# %% [markdown]
# Read `calibrated q` on the Antolín-Díaz, Petrella, and Rubio-Ramírez scale. Their
# empirical benchmarks run from a posterior mode near 0.5 (realistic), through 0.83
# ("unlikely but not completely implausible"), to 0.86 (warranting caution); hard
# restrictions peg the metric at 1, signalling a severe distortion of the shock
# distribution. The paper reports posterior modes; the table above reports medians. A
# scenario requiring sustained same-signed monetary shocks departs from the estimated
# policy rule and produces a higher `q` than a path the rule largely generates on its own.
#
# You can also prescribe future shocks directly via `shocks=[ShockPath(...)]`. Prescribed
# shocks enter `q` through $\lVert v_S \rVert^2$ (with $v_S$ in standard-deviation units),
# so a three-standard-deviation shock adds $q \mathrel{+}= 9$ despite direct substitution.
#
# ## Summary
#
# 1. **`counterfactual()`:** edits realised structural shocks and propagates the VAR
#    forward (an in-sample counterfactual dual to the historical decomposition).
# 2. **`conditional_forecast()`:** pins future observables with every shock free, requiring
#    no identification.
# 3. **`structural_scenario()`:** restricts which shocks adjust or prescribes future shocks
#    directly, reporting plausibility (`q` and `q_cal`).
#
# All three share one engine and vocabulary (`ShockPath`, `VariablePath`), with exact
# equivalences: allowing every shock to adjust reproduces `conditional_forecast()` draw for
# draw (under recursive identification and matched seeds), and zeroing a shock over the
# full sample reproduces the historical decomposition draw for draw.
#
# ## Reproducing this notebook
#
# Full builds sample 4 chains of 1,500 draws after 1,500 warm-up iterations with `nutpie`
# (`random_seed=123`); CI smoke builds (`IMPULSO_DOCS_CI=1`) run 1 chain of 50 draws after
# 500 warm-up iterations, widening bands and adding noise. Given a posterior and `seed`,
# plausibility statistics are reproducible (when only a subset adjusts, `q` also depends on
# non-adjusting shock draws). Because the easing path diverges from the 4.25% hold by up to
# 4 percentage points over 12 months, their table ranking holds across sampling modes.
#
# ## References
#
# The works cited above are collected on the [project bibliography](../references.md) page.

# %% tags=["remove-cell"]
plt.close("all")
