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
# # Nowcasting quarterly climate indicators with a mixed-frequency VAR
#
# Climate and energy monitoring panels rarely arrive on a single, clean calendar.
# Synoptic meteorological stations and satellite reanalyses report surface
# temperature, solar irradiance, and wind speed every month (with occasional
# sensor outages), whereas watershed water-balance inventories, reservoir inflows,
# agricultural soil-moisture accounts, and macroeconomic exposure series are often
# published only **quarterly** — and with a reporting lag that leaves a **ragged
# edge** at the end of the sample.
#
# Standard VAR estimators force an unpleasant compromise: aggregate every monthly
# indicator down to quarterly frequency (discarding two-thirds of the observations
# and every intra-quarter turning point) and truncate the sample to the last
# completed quarter (throwing away the latest monthly readings entirely).
#
# Impulso's `MixedFrequencyVAR` avoids both losses. Following
# {cite:t}`schorfheideSong2015`, it models all variables jointly as a Bayesian VAR
# at the **monthly** (base) frequency and treats unobserved intra-quarter dates,
# sensor gaps, and trailing ragged edges as latent states linked to the published
# data through exact linear temporal-aggregation equations.
#
# In this case study, we construct a realistic mixed-frequency climate monitoring
# problem from 30 years of Berlin ERA5 data ({cite:t}`hersbach2020`, 1995–2024):
#
# - `temperature`, `radiation`, and `wind` are observed **monthly** through
#   November 2024, with a simulated 3-month anemometer outage in spring 2022.
# - `precipitation` is published **only as quarterly averages** (March, June,
#   September, December), with Q4 2024 not yet released — leaving October and
#   November 2024 as a live two-month ragged edge.
#
# Because we hold out the true monthly precipitation and wind series, we can score
# the model's monthly reconstruction, interval calibration, ragged-edge nowcast,
# and structural impulse responses directly against ground truth.

# %% tags=["remove-cell"]
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["remove-cell"]
import os

# Smoke-render flag: IMPULSO_DOCS_CI=1 trims Gibbs draws for fast PR builds.
ci = os.environ.get("IMPULSO_DOCS_CI") == "1"

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import (
    Cholesky,
    ConjugateVAR,
    MixedFrequencyData,
    MixedFrequencyVAR,
    NIWPrior,
    VARData,
)

plotting.use_ledger_style()

# %% [markdown]
# ## The state-space model
#
# Let $y_t \in \mathbb{R}^n$ denote the latent monthly climate vector at month
# $t = 0, \dots, T-1$. It follows a reduced-form Gaussian VAR($p$):
#
# $$
# y_t = c + \sum_{\ell=1}^{p} A_\ell y_{t-\ell} + u_t, \qquad u_t \sim \mathcal{N}(0, \Sigma).
# $$ (mf-var-transition)
#
# Stacking $r = \max(p, m_{\max})$ consecutive months into the companion state
# $s_t = [y_t^\top, y_{t-1}^\top, \dots, y_{t-r+1}^\top]^\top$ turns
# {eq}`mf-var-transition` into a linear-Gaussian state transition. Each observed
# entry at month $t$ supplies a noiseless linear constraint on $s_t$:
#
# $$
# z_{t, j} = \sum_{\ell=0}^{m_j - 1} w_{j, \ell}\, y_{t - \ell, j}.
# $$ (mf-var-obs)
#
# For a monthly point observation (`"point"`), $w_j = (1,)$ pins $y_{t, j}$
# directly; for a quarterly average (`"quarterly_average"`),
# $w_j = (\tfrac{1}{3}, \tfrac{1}{3}, \tfrac{1}{3})$ constrains the three-month
# mean at quarter-end months while leaving intra-quarter months free to move with
# the monthly indicators. Missing entries — intra-quarter dates, sensor outages,
# or the ragged edge — simply omit row $j$ from the measurement matrix at date
# $t$.
#
# Estimation alternates two exact steps in a blocked Gibbs sampler
# ({cite:t}`carterKohn1994`; {cite:t}`schorfheideSong2015`):
#
# 1. **State block:** given $(B, \Sigma)$, draw a complete monthly path
#    $Y^* \sim p(Y \mid Z^{\text{obs}}, B, \Sigma)$ via the exact simulation
#    smoother of {cite:t}`durbinKoopman2002` with univariate sequential updates
#    ({cite:t}`koopmanDurbin2000`), enforcing {eq}`mf-var-obs` to machine
#    precision on every draw.
# 2. **Parameter block:** conditional on $Y^*$, update Minnesota tightness
#    $\lambda$ by Metropolis-within-Gibbs against the closed-form marginal
#    likelihood ({cite:t}`giannoneLenzaPrimiceri2015`) and draw $(B, \Sigma)$
#    from the conjugate Normal-Inverse-Wishart posterior.
#
# ## Data: Berlin climate anomalies under a mixed-frequency calendar
#
# We read the Berlin ERA5 monthly series (1980–2024), remove each variable's
# calendar-month climatology, and standardise to unit variance so anomalies are
# stationary and comparable across units. We then restrict to January 1995 through
# November 2024 (359 months) and impose our mixed-frequency observation schedule:
#
# - `precipitation` reported only as three-month averages at quarter-ends
#   (March, June, September, December), ending in September 2024.
# - `wind` missing for April–June 2022 (a three-month station outage).
# - `temperature` and `radiation` observed every month through November 2024.

# %%
raw = pd.read_csv("data/berlin_climate.csv", index_col="date", parse_dates=True)
climatology = raw.groupby(raw.index.month).transform("mean")
anomalies = raw - climatology
anomalies = (anomalies - anomalies.mean()) / anomalies.std()

truth = anomalies.loc["1995-01":"2024-11"].copy()
mf_df = truth.copy()

# Aggregate precipitation to quarterly averages at quarter-end months (Mar, Jun, Sep, Dec).
quarter_end = np.zeros(len(mf_df), dtype=bool)
quarter_end[2::3] = True
mf_df["precipitation"] = np.where(quarter_end, truth["precipitation"].rolling(3).mean().to_numpy(), np.nan)

# Simulate a 3-month anemometer outage in spring 2022.
mf_df.loc["2022-04":"2022-06", "wind"] = np.nan

mf_data = MixedFrequencyData.from_df(
    mf_df,
    endog=["temperature", "radiation", "wind", "precipitation"],
    aggregations={"precipitation": "quarterly_average"},
)
mf_data.missing_summary()

# %% [markdown]
# Notice the ragged edge reported in the table above: `temperature`, `radiation`,
# and `wind` run through **November 2024**, while the last quarterly
# `precipitation` release is **September 2024** (Q3). `mf_data.ragged_edge_start()`
# flags `2024-10-01` automatically.
#
# Why can monthly weather help reconstruct quarterly precipitation? In the Berlin
# anomalies, cloud cover drives a strong negative contemporaneous correlation
# between `radiation` and `precipitation` ($r \approx -0.52$), while Atlantic
# storm passages link `wind` and `precipitation` positively ($r \approx +0.29$).
# {numref}`mf-calendar` shows the observation pattern over the final three years.

# %% mystnb={"figure": {"caption": "Observation pattern over 2022–2024. Monthly temperature and radiation run to November 2024; wind has a three-month outage in spring 2022; precipitation arrives only as quarterly averages through Q3 2024, leaving a two-month ragged edge (shaded).", "name": "mf-calendar"}, "image": {"alt": "Four stacked time-series panels for 2022–2024 showing monthly observed temperature and radiation, monthly wind with a three-month missing gap in spring 2022, and sparse quarterly precipitation markers ending in September 2024 before a shaded October–November 2024 ragged edge."}} tags=["remove-input"]
window = mf_df.loc["2022-01":]
fig, axes = plt.subplots(4, 1, figsize=(8.5, 5.4), sharex=True)
colors = [
    plotting.COLORS.body,
    plotting.COLORS.cycle[2],
    plotting.COLORS.cycle[1],
    plotting.COLORS.oxblood,
]
ragged_start = mf_data.ragged_edge_start()

for ax, col, color in zip(axes, mf_data.endog_names, colors, strict=True):
    s = window[col]
    if col == "precipitation":
        obs = s.dropna()
        ax.scatter(obs.index, obs.values, color=color, s=26, zorder=4, label="quarterly average")
        ax.vlines(obs.index, 0.0, obs.values, color=color, linewidth=0.9, alpha=0.5)
    else:
        ax.plot(s.index, s.values, color=color, linewidth=1.3)
        ax.scatter(s.index, s.values, color=color, s=12, zorder=4)
    ax.axhline(0.0, color=plotting.COLORS.hairline, linewidth=0.8)
    ax.axvspan(ragged_start, window.index[-1] + pd.offsets.MonthBegin(1), color=plotting.COLORS.oxblood_wash, alpha=0.7)
    if col == "wind":
        ax.axvspan(pd.Timestamp("2022-04-01"), pd.Timestamp("2022-06-30"), color=plotting.COLORS.surface, alpha=0.9)
    ax.set_ylabel(col, fontsize=8.5)

axes[2].annotate("sensor outage", xy=(pd.Timestamp("2022-05-01"), 1.5), fontsize=8, color=plotting.COLORS.muted, ha="center")
axes[3].annotate("ragged edge", xy=(pd.Timestamp("2024-10-15"), 1.2), fontsize=8, color=plotting.COLORS.oxblood, ha="right")
_ = plotting.serif_title("Monthly weather extends past the last quarterly precipitation release", axes[0])

# %% [markdown]
# ## Fitting the mixed-frequency BVAR
#
# Because deseasonalised anomalies are stationary around zero, we centre each
# variable's own first-lag prior mean on zero (`own_lag_mean=0.0`) and let the
# data choose the Minnesota shrinkage tightness (`select=True`) across 4 monthly
# lags. The entire blocked Gibbs sampler runs in pure NumPy/SciPy.

# %%
draws = 150 if ci else 600
tune = 100 if ci else 300

prior = NIWPrior(tightness=0.2, select=True, decay=2.0, own_lag_mean=0.0)
start = time.perf_counter()
fitted = MixedFrequencyVAR(lags=4, prior=prior, draws=draws, tune=tune, seed=0).fit(mf_data)
elapsed = time.perf_counter() - start

lam_med = float(np.median(fitted.idata.posterior["lambda_"].values))
acc_rate = fitted.idata.posterior.attrs["metropolis_acceptance_rate"]
print(f"MF-BVAR fit time              = {elapsed:.2f} s")
print(f"selected Minnesota tightness  = {lam_med:.3f}")
print(f"Metropolis acceptance rate    = {acc_rate:.2f}")

# %% [markdown]
# ## Recovering the hidden monthly trajectory and ragged-edge nowcast
#
# `fitted.latent_series()` returns a `LatentSeriesResult` carrying every posterior
# draw of the monthly panel. We first verify that every draw satisfies the
# published quarterly averages identically, then score the posterior median and
# 89% highest-density interval against the withheld monthly precipitation truth.

# %%
latent = fitted.latent_series()
med = latent.median()
hdi = latent.hdi(prob=0.89)

# Verify exact aggregation identity across all posterior draws and observed quarters.
y_draws = fitted.idata.posterior["y_latent"].values[0]  # (draws, T, n)
obs_q_idx = np.flatnonzero(np.isfinite(mf_df["precipitation"].to_numpy()))
max_agg_err = max(
    float(np.max(np.abs(y_draws[:, t - 2 : t + 1, 3].mean(axis=1) - mf_df["precipitation"].iloc[t])))
    for t in obs_q_idx
)

true_precip = truth["precipitation"].to_numpy()
mf_precip = med["precipitation"].to_numpy()
naive_step = mf_df["precipitation"].bfill().ffill().to_numpy()
naive_linear = mf_df["precipitation"].interpolate().bfill().ffill().to_numpy()

rmse_mf = float(np.sqrt(np.mean((mf_precip - true_precip) ** 2)))
rmse_step = float(np.sqrt(np.mean((naive_step - true_precip) ** 2)))
rmse_linear = float(np.sqrt(np.mean((naive_linear - true_precip) ** 2)))
corr_mf = float(np.corrcoef(mf_precip, true_precip)[0, 1])
coverage_89 = float(
    np.mean((true_precip >= hdi.lower["precipitation"].to_numpy()) & (true_precip <= hdi.upper["precipitation"].to_numpy()))
)

print(f"max quarterly-average constraint error : {max_agg_err:.2e}")
print(f"monthly precip RMSE — MF-BVAR          : {rmse_mf:.3f}")
print(f"monthly precip RMSE — quarterly step   : {rmse_step:.3f}")
print(f"monthly precip RMSE — linear interp.   : {rmse_linear:.3f}")
print(f"monthly precip correlation with truth  : {corr_mf:.3f}")
print(f"89% HDI empirical coverage (full 30yr) : {coverage_89:.1%}")

# %% [markdown]
# Joint smoothing cuts monthly reconstruction error materially relative to both
# step-filled quarters and univariate linear interpolation, while the 89% credible
# interval achieves near-nominal empirical coverage across 30 years of withheld
# monthly readings. {numref}`mf-precip-recovery` inspects 2021–2024 in detail,
# including the live October–November 2024 ragged-edge nowcast.

# %% mystnb={"figure": {"caption": "Reconstructed monthly Berlin precipitation anomalies (2021–2024): posterior median (oxblood) and 89% HDI band (shaded) against the published quarterly averages (dots) and the held-out monthly ground truth (ink dashed). Shaded tail marks the October–November 2024 ragged edge.", "name": "mf-precip-recovery"}, "image": {"alt": "Time-series plot of Berlin monthly precipitation anomalies from 2021 to November 2024 comparing the MF-BVAR posterior median and 89% credible band against quarterly observed dots and held-out monthly truth, showing tight intra-quarter tracking and calibrated bands across the October–November 2024 ragged edge."}} tags=["remove-input"]
sl = slice("2021-01-01", "2024-11-01")
dates_sl = med.loc[sl].index

fig, ax = plt.subplots(figsize=(8.8, 3.6))
ax.fill_between(
    dates_sl,
    hdi.lower.loc[sl, "precipitation"],
    hdi.upper.loc[sl, "precipitation"],
    color=plotting.COLORS.oxblood,
    alpha=0.22,
    label="89% HDI",
)
ax.plot(dates_sl, med.loc[sl, "precipitation"], color=plotting.COLORS.oxblood, linewidth=1.7, label="MF-BVAR median")
ax.plot(
    dates_sl,
    truth.loc[sl, "precipitation"],
    color=plotting.COLORS.ink,
    linewidth=1.1,
    linestyle="--",
    label="held-out monthly truth",
)
q_obs = mf_df.loc[sl, "precipitation"].dropna()
ax.scatter(
    q_obs.index,
    q_obs.values,
    color=plotting.COLORS.cycle[1],
    edgecolors=plotting.COLORS.paper,
    linewidths=0.7,
    s=34,
    zorder=5,
    label="observed quarterly avg",
)
ax.axvspan(ragged_start, dates_sl[-1] + pd.offsets.MonthBegin(1), color=plotting.COLORS.oxblood_wash, alpha=0.65)
ax.axhline(0.0, color=plotting.COLORS.hairline, linewidth=0.8)
ax.set_ylabel("precipitation anomaly (s.d.)")
_ = plotting.serif_title("Monthly radiation and wind recover intra-quarter rainfall swings", ax)
_ = plotting.legend_below(ax, ncol=4)

# %% [markdown]
# `fitted.nowcast("precipitation")` isolates the trailing ragged-edge months
# directly, and `fitted.latent_series(start=..., end=..., variables=...)` inspects
# the reconstructed spring 2022 wind outage:

# %%
nowcast_precip = fitted.nowcast("precipitation")
pd.DataFrame({
    "held_out_truth": truth.loc[nowcast_precip.index, "precipitation"],
    "nowcast_median": nowcast_precip.median()["precipitation"],
    "hdi_low_89": nowcast_precip.hdi(0.89).lower["precipitation"],
    "hdi_high_89": nowcast_precip.hdi(0.89).upper["precipitation"],
}).round(3)

# %%
wind_gap = fitted.latent_series(start="2022-04-01", end="2022-06-01", variables=["wind"])
pd.DataFrame({
    "held_out_truth": truth.loc[wind_gap.index, "wind"],
    "smoothed_median": wind_gap.median()["wind"],
    "hdi_low_89": wind_gap.hdi(0.89).lower["wind"],
    "hdi_high_89": wind_gap.hdi(0.89).upper["wind"],
}).round(3)

# %% [markdown]
# ## Forecasting and structural analysis from a mixed-frequency fit
#
# Because `FittedMixedFrequencyVAR` subclasses `FittedVAR` and emits the exact
# same posterior schema (`B`, `intercept`, `L`), every downstream tool works
# without modification:
#
# - `fitted.forecast(steps=6)` anchors each posterior draw on its *own* smoothed
#   terminal lags $y^*_{T-p:T-1}$, propagating ragged-edge uncertainty honestly
#   into short-horizon forecast bands.
# - `fitted.set_identification_strategy(Cholesky(...))` returns a standard
#   `IdentifiedVAR` for monthly impulse responses, variance decompositions, and
#   historical decompositions — even though precipitation was never observed
#   monthly.
#
# To check how accurately the mixed-frequency fit recovers monthly structural
# transmission, we fit an **oracle** `ConjugateVAR` to the full, unmasked monthly
# dataset and overlay two key Cholesky impulse responses (`radiation → precipitation`
# and `radiation → temperature`) in {numref}`mf-irf-oracle`.

# %%
oracle_data = VARData.from_df(truth, endog=list(mf_data.endog_names))
fitted_oracle = ConjugateVAR(lags=4, prior=prior, draws=draws, tune=tune, seed=0).fit(oracle_data)

ordering = ["radiation", "temperature", "wind", "precipitation"]
irf_mf = fitted.set_identification_strategy(Cholesky(ordering=ordering)).impulse_response(horizon=10)
irf_oracle = fitted_oracle.set_identification_strategy(Cholesky(ordering=ordering)).impulse_response(horizon=10)

fc = fitted.forecast(steps=6, seed=0)
fc_med = fc.median()
fc_hdi = fc.hdi(prob=0.89)
print("6-month precipitation forecast median (Dec 2024 – May 2025):")
print(fc_med["precipitation"].round(3).to_string())

# %% mystnb={"figure": {"caption": "Monthly Cholesky impulse responses recovered by the mixed-frequency VAR (oxblood) compared against the oracle full-monthly ConjugateVAR (ledger blue), medians and 89% HDIs. Even with precipitation observed only quarterly, impact and persistence match closely.", "name": "mf-irf-oracle"}, "image": {"alt": "Two side-by-side impulse-response panels comparing the mixed-frequency VAR against an oracle full-monthly ConjugateVAR for radiation-to-precipitation and radiation-to-temperature shocks: medians and 89% credible bands align closely over horizons 0 to 10 months."}} tags=["remove-input"]
pairs = [("radiation", "precipitation"), ("radiation", "temperature")]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

mf_med_df, mf_hdi = irf_mf.median(), irf_mf.hdi(0.89)
or_med_df, or_hdi = irf_oracle.median(), irf_oracle.hdi(0.89)
horizons = mf_med_df.index.to_numpy()

for ax, (shock, response) in zip(axes, pairs, strict=True):
    col = (response, shock)
    ax.fill_between(horizons, mf_hdi.lower[col], mf_hdi.upper[col], color=plotting.COLORS.oxblood, alpha=0.22)
    ax.plot(horizons, mf_med_df[col], color=plotting.COLORS.oxblood, linewidth=1.8, label="MF-BVAR (quarterly precip)")
    ax.fill_between(horizons, or_hdi.lower[col], or_hdi.upper[col], color=plotting.COLORS.cycle[1], alpha=0.18)
    ax.plot(
        horizons,
        or_med_df[col],
        color=plotting.COLORS.cycle[1],
        linewidth=1.5,
        linestyle="--",
        label="Oracle full-monthly VAR",
    )
    ax.axhline(0.0, color=plotting.COLORS.hairline, linewidth=0.8)
    ax.set_xlabel("months")
    ax.set_ylabel("response (s.d.)")
    _ = plotting.serif_title(f"{shock} shock → {response}", ax)

handles, labels = axes[0].get_legend_handles_labels()
_ = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)

# %% [markdown]
# The mixed-frequency fit recovers both the strong negative impact of a sunny
# (`radiation`) shock on `precipitation` and its positive, persistent warming
# effect on `temperature` — with slightly wider bands on the quarterly series
# honestly reflecting the missing intra-quarter observations.
#
# ## Choosing an aggregation rule
#
# `MixedFrequencyData` ships built-in rules for every common temporal
# aggregation, plus `Aggregation(weights=...)` for arbitrary linear weights:
#
# | Shorthand / constructor | Weights $w$ | Use when |
# |-------------------------|-------------|----------|
# | `"point"` (default) | $(1,)$ | Base-frequency series, end-of-period stocks, or missing-data / ragged-edge series |
# | `"quarterly_average"` | $(\tfrac{1}{3}, \tfrac{1}{3}, \tfrac{1}{3})$ | Quarterly averages of monthly levels or anomalies |
# | `"quarterly_sum"` | $(1, 1, 1)$ | Quarterly cumulative flows (total rainfall mm, total emissions, total energy output) |
# | `"mariano_murasawa"` | $(\tfrac{1}{3}, \tfrac{2}{3}, 1, \tfrac{2}{3}, \tfrac{1}{3})$ | Quarterly log-growth rates from monthly log-growth rates ({cite:t}`marianoMurasawa2003`) |
# | `Aggregation.average(k)` / `.sum(k)` | length $k$ | Any other frequency ratio (e.g., quarterly-to-annual with $k=4$, monthly-to-annual with $k=12$) |
#
# ## References
#
# Full bibliographic details appear on the [project bibliography](../references.md) page.
