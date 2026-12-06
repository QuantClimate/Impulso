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
# # Estimating a VAR after March 2020
#
# In March–May 2020, the US economy recorded its largest post-war monthly swings: unemployment
# jumped from 3.5% in February to 14.8% in April (a monthly change exceeding 68 pre-pandemic
# standard deviations), while real personal consumption expenditures (PCE) fell 16.8% before
# rebounding 8.3% in May. A linear **vector autoregression** (VAR), predicting each variable
# from past values of all variables in the panel, assumes a constant residual covariance
# $\Sigma$ (**homoscedasticity**). Three outlier months inflate $\Sigma$, distorting every
# forecast, impulse response, and credible band (posterior uncertainty interval). Dropping
# March–May 2020 instead discards the strongest co-movement on record between the labour market
# and household spending.
#
# {cite:t}`lenzaPrimiceri2022` keep every observation and scale residual volatility during the
# outbreak. In month $t$, the residual covariance becomes $s_t^2\,\Sigma$: the scalar $s_t$
# equals 1 before March 2020 ($t < t^\ast$), takes free values $\bar s_{\text{Mar}}$,
# $\bar s_{\text{Apr}}$, and $\bar s_{\text{May}}$ across March–May 2020, and decays
# geometrically afterwards, $s_t = 1 + (\bar s_{\text{May}} - 1)\,\rho^{\,t - t^\ast - 2}$ for
# $t \ge t^\ast + 3$. One common scalar lets shock sizes spike and settle while keeping
# cross-variable shock correlations, and thus relative impulse-response shapes, intact.
#
# We fit this model with `ConjugateVAR`, Impulso's closed-form conjugate VAR. Under a
# **natural-conjugate Minnesota prior**, the **marginal likelihood** (data probability averaged
# over all lag coefficients and $\Sigma$) has an analytic form. Maximising it and sampling
# around the mode estimates five hyperparameters jointly: overall **prior tightness** $\lambda$
# (shrinking lag coefficients towards a random-walk benchmark), the three outbreak scales, and
# $\rho$, matching the hierarchical setup of {cite:t}`lenzaPrimiceri2022`.
#
# :::{admonition} What this reproduction does and does not match
# :class: note
#
# We match the paper's design: seven monthly series, 13 lags, the common-volatility break, and
# joint estimation of $\lambda$ with the outbreak parameters. Two inputs differ:
#
# - **Data vintage:** Our bundled Federal Reserve Economic Data (FRED) CSV uses a current
#   download rather than the authors' real-time 2020 release. Revisions shift 2020 readings
#   (April unemployment is 14.8% here versus 14.7% initially), moving posterior scales away from
#   the published modes.
# - **Conditioning path:** A reconstructed unemployment trajectory replaces the proprietary
#   Blue Chip consensus: a slow recovery through December 2021, followed by an exponential
#   extrapolation from January 2022 onwards.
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
from _post_march_2020 import conditional_forecast
from qc_core import plotting

from impulso import Cholesky, ConjugateVAR, NIWPrior, PandemicBreak, VARData

plotting.use_ledger_style()

# %% [markdown]
# ## The data and the model panel
#
# The bundled CSV contains 378 monthly FRED observations (December 1988 to May 2020) across
# seven series: civilian unemployment (`UNRATE`), non-farm payroll employment (`PAYEMS`),
# nominal PCE (`PCE`), nominal services PCE (`PCES`), the PCE price index (`PCEPI`), the PCE
# services price index (`DSERRG3M086SBEA`), and core PCE prices excluding food and energy
# (`PCEPILFE`).
#
# Following {cite:t}`lenzaPrimiceri2022`, unemployment enters in percentage points (`pp` in
# panel titles), while the six other series enter as $100 \times \log$ (a one-unit change is
# approximately 1%): payroll employment and the three price indices directly, and total and
# services consumption after dividing by their respective price indices to remove inflation.
# Ordering unemployment first in `var_names` fixes the recursive order for Cholesky
# identification.

# %%
raw = pd.read_csv("data/post_march_2020.csv", index_col="date", parse_dates=True)

model_df = pd.DataFrame(index=raw.index)
model_df["unemployment"] = raw["unemployment"]
model_df["employment"] = 100 * np.log(raw["employment"])
model_df["pce"] = 100 * np.log(raw["pce"] / raw["pce_price"])
model_df["pce_services"] = 100 * np.log(raw["pce_services"] / raw["pce_services_price"])
model_df["pce_price"] = 100 * np.log(raw["pce_price"])
model_df["pce_services_price"] = 100 * np.log(raw["pce_services_price"])
model_df["core_pce_price"] = 100 * np.log(raw["core_pce_price"])

assert np.isfinite(model_df.to_numpy()).all(), "model panel contains non-finite values"
var_names = list(model_df.columns)

# %% [markdown]
# From January 2015 to May 2020 (March–May 2020 shaded), the break stands out across the four
# real-activity series: unemployment spikes to 14.8%, while payroll employment, real PCE, and
# real PCE services fall 14.4%, 16.8%, and 18.3% from February to April; the three price indices
# dip below trend.

# %% mystnb={"image": {"alt": "3x3 grid of the seven transformed series from January 2015 to May 2020 with March–May 2020 shaded: unemployment spikes to 14.8%; employment, real PCE, and real PCE services drop below their 2015–2020 ranges; and the three price indices dip below their upward trend."}} tags=["remove-input"]
labels = {
    "unemployment": "Unemployment [pp]",
    "employment": "Employment [100·log]",
    "pce": "Real PCE [100·log]",
    "pce_services": "Real PCE services [100·log]",
    "pce_price": "PCE price [100·log]",
    "pce_services_price": "PCE services price [100·log]",
    "core_pce_price": "Core PCE price [100·log]",
}
window = model_df.loc["2015-01-01":]
fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True)
for ax, name in zip(axes.ravel(), var_names):
    ax.plot(window.index, window[name].values, color="C0", lw=1.0)
    ax.axvspan(
        pd.Timestamp("2020-03-01"),
        pd.Timestamp("2020-05-01"),
        color=plotting.COLORS.oxblood_wash,
        alpha=0.75,
    )
    plotting.serif_title(labels[name], ax, fontsize=9)
for k in range(len(var_names), axes.size):
    axes.ravel()[k].axis("off")
fig.suptitle(
    "The seven-variable panel around the COVID-19 outbreak (2015 onward)",
    y=1.0,
    fontfamily=plotting.SERIF_STACK,
    fontweight=600,
)

# %% [markdown]
# ## Fitting the pandemic VAR
#
# Reserving 13 initial lags leaves 365 estimation observations (January 1990 to May 2020),
# placing March 2020 ($t^\ast$) at `start = 362`. Because a seven-variable VAR(13) estimates 92
# parameters per equation (91 lag coefficients plus an intercept), shrinkage prevents
# overfitting.
#
# `NIWPrior(select=True)` applies a natural-conjugate Minnesota prior with a Gamma hyperprior on
# $\lambda$ (mode 0.2, standard deviation 0.4). `PandemicBreak(start=start)` adds Pareto(1, 1)
# priors (support $\ge 1$) on the three outbreak scales and a Beta prior (mode 0.8, standard
# deviation 0.2) on $\rho$. `ConjugateVAR.fit` maximises the marginal likelihood over all five
# hyperparameters and retains 2,000 random-walk Metropolis draws after 2,000 warm-up iterations
# (200 each under `IMPULSO_DOCS_CI=1`).

# %%
start = model_df.index[13:].get_loc(pd.Timestamp("2020-03-01"))

fitted = ConjugateVAR(
    lags=13,
    prior=NIWPrior(select=True),
    volatility=PandemicBreak(start=start),
    draws=200 if ci else 2000,
    tune=200 if ci else 2000,
    seed=0,
).fit(VARData.from_df(model_df, endog=var_names))

# %% [markdown]
# ### Figure 1: estimated volatility break
#
# Figure 1 reproduces the posterior hyperparameter histograms of {cite:t}`lenzaPrimiceri2022`.
# Residual standard deviations in March–May 2020 reach double-digit multiples of pre-pandemic
# levels, near the paper's dashed modes (≈17, ≈70, and ≈20), confirming why a homoscedastic VAR
# distorts $\Sigma$. Because the sample ends in May 2020 ($t^\ast + 2$), no post-May
# observation enters the likelihood; the posterior of $\rho$ tracks its dotted Beta prior and
# governs volatility decay over the forecast horizon.

# %% mystnb={"image": {"alt": "Five histograms showing posteriors for prior tightness lambda, the March, April, and May 2020 volatility scales, and decay rho: the three outbreak scales reach double-digit multiples near the paper's dashed modes (17, 70, and 20), while rho matches its overlaid dotted Beta prior."}} tags=["remove-input"]
post = fitted.idata.posterior
panels = ["lambda_", "s_march", "s_april", "s_may", "rho"]
titles = {
    "lambda_": r"$\lambda$  (prior tightness)",
    "s_march": r"$\bar s_{\mathrm{Mar}}$  (March scale)",
    "s_april": r"$\bar s_{\mathrm{Apr}}$  (April scale)",
    "s_may": r"$\bar s_{\mathrm{May}}$  (May scale)",
    "rho": r"$\rho$  (decay)",
}
scale_modes = {"s_march": 17, "s_april": 70, "s_may": 20}
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, name in zip(axes.ravel(), panels):
    vals = post[name].values.ravel()
    ax.hist(vals, bins=40, density=True, color=plotting.COLORS.oxblood, alpha=0.75)
    ax.axvline(np.median(vals), color="C1", lw=1.5, label=f"median = {np.median(vals):.2f}")
    if name in scale_modes:
        ax.axvline(
            scale_modes[name],
            color=plotting.COLORS.ink,
            ls="--",
            lw=1,
            label=f"paper mode ≈ {scale_modes[name]}",
        )
    plotting.serif_title(titles[name], ax, fontsize=10)
    ax.legend()
# Overlay the Beta prior on rho to show the data barely update it.
rho_prior = PandemicBreak(start=start).hyperparameter_priors()["rho"]
xx = np.linspace(0.01, 0.99, 200)
axes[1, 1].plot(
    xx,
    np.exp([rho_prior.logpdf(float(x)) for x in xx]),
    color=plotting.COLORS.ink,
    ls=":",
    lw=1.2,
    label="prior",
)
axes[1, 1].legend()
axes.ravel()[len(panels)].axis("off")
fig.suptitle(
    "Figure 1 — posteriors of the prior tightness and volatility break",
    y=1.0,
    fontfamily=plotting.SERIF_STACK,
    fontweight=600,
)

# %% [markdown]
# ## The drop-the-pandemic-data baseline
#
# To benchmark the volatility-break model against dropping the outbreak, we refit the same
# seven-variable, 13-lag `ConjugateVAR` with `NIWPrior(select=True)` on the 375 pre-pandemic
# months ending February 2020 (362 lag-trimmed observations) and `volatility=None` for a
# homoscedastic baseline.

# %%
base_df = model_df.loc[:"2020-02-01"]

fitted_base = ConjugateVAR(
    lags=13,
    prior=NIWPrior(select=True),
    volatility=None,
    draws=200 if ci else 2000,
    tune=200 if ci else 2000,
    seed=0,
).fit(VARData.from_df(base_df, endog=var_names))

# %% [markdown]
# ## Impulse responses as a descriptive summary
#
# An **impulse response** traces all seven series over future months after a
# one-standard-deviation surprise (innovation) to one variable. We apply a **Cholesky
# factorisation** of $\Sigma$ in `var_names` order (unemployment first): this lower-triangular
# factor lets an unemployment innovation move downstream variables within the same month while
# delaying feedback to unemployment until the next month. Evaluating the pandemic model's impact
# matrix at `irf_at = 361` (February 2020, where $s_t = 1$) puts both fits on identical
# normal-time units over 60 months (`horizon=60`).
#
# :::{admonition} Interpret Figure 2 as descriptive co-movement
# :class: warning
# Ordering unemployment first summarises historical co-movement across the panel rather than
# identifying a causal shock. Following {cite:t}`lenzaPrimiceri2022`, read Figure 2's pandemic
# medians (with 68% and 95% credible bands) and drop-data medians as typical responses following
# a one-standard-deviation unemployment surprise.
# :::

# %%
chol = Cholesky(ordering=var_names)
irf_at = model_df.index[13:].get_loc(pd.Timestamp("2020-02-01"))

irf_pandemic = fitted.set_identification_strategy(chol).impulse_response(horizon=60, at=irf_at)
irf_baseline = fitted_base.set_identification_strategy(chol).impulse_response(horizon=60)

# %% mystnb={"image": {"alt": "3x3 grid of 60-month impulse responses to a one-standard-deviation unemployment innovation: pandemic-model posterior medians with 68% and 95% credible bands compared with the drop-data baseline's dashed medians."}} tags=["remove-input"]
ip = irf_pandemic.idata.posterior_predictive["irf"].sel(shock="unemployment")
ib = irf_baseline.idata.posterior_predictive["irf"].sel(shock="unemployment")
med_p = ip.median(dim=("chain", "draw")).values
med_b = ib.median(dim=("chain", "draw")).values
q = {p: ip.quantile(p, dim=("chain", "draw")).values for p in (0.025, 0.16, 0.84, 0.975)}

h = np.arange(61)
fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
for j, name in enumerate(var_names):
    ax = axes.ravel()[j]
    ax.fill_between(h, q[0.025][:, j], q[0.975][:, j], color="C0", alpha=0.15, label="pandemic 95%")
    ax.fill_between(h, q[0.16][:, j], q[0.84][:, j], color="C0", alpha=0.30, label="pandemic 68%")
    ax.plot(h, med_p[:, j], color="C0", lw=1.3, label="pandemic median")
    ax.plot(h, med_b[:, j], color="C1", ls="--", lw=1.3, label="drop-data median")
    ax.axhline(0, color=plotting.COLORS.hairline, lw=0.6)
    plotting.serif_title(labels[name], ax, fontsize=9)
for k in range(len(var_names), axes.size):
    axes.ravel()[k].axis("off")
axes.ravel()[0].legend()
fig.suptitle(
    "Figure 2 — responses to a one-standard-deviation unemployment innovation",
    y=1.0,
    fontfamily=plotting.SERIF_STACK,
    fontweight=600,
)

# %% [markdown]
# ## A conditional forecast for the recovery
#
# A **conditional forecast** pins one variable to an imposed path and projects the remaining six
# through the VAR's correlated shocks. Both fits start from the 13 months ending May 2020 and
# share the same 60-month unemployment trajectory (June 2020 to May 2025). Only posterior
# coefficients, base covariance $\Sigma$, and forecast volatility scales $s_t$ differ, so any
# gap between Figures 3 and 4 reflects how each model treats March–May 2020.
#
# From May 2020's 13.2% rate, unemployment falls log-linearly to 9% in December 2020 (month 7)
# and 7% in December 2021 (month 19), echoing the mid-2020 consensus, then glides exponentially
# towards a 4% asymptote from January 2022 onwards (reaching 4.5% in May 2025). Figures 3 and 4
# show history from January 2019 onwards on matched per-panel y-axes, re-basing the six
# `100·log` series to 100 in February 2020 while keeping unemployment in percentage points.

# %%
u_may = float(model_df["unemployment"].loc["2020-05-01"])
forecast_index = pd.date_range("2020-06-01", periods=60, freq="MS")
# Month counter from the May-2020 origin: June 2020 is month 1, May 2025 is month 60.
month = np.arange(1, 61)
m_dec2020, m_dec2021 = 7, 19  # months from May 2020 to those December anchors

unemployment_path = np.empty(60)
seg1 = month <= m_dec2020
unemployment_path[seg1] = u_may * (9.0 / u_may) ** (month[seg1] / m_dec2020)
seg2 = (month > m_dec2020) & (month <= m_dec2021)
unemployment_path[seg2] = 9.0 * (7.0 / 9.0) ** ((month[seg2] - m_dec2020) / (m_dec2021 - m_dec2020))
seg3 = month > m_dec2021  # extrapolation beyond December 2021
r = (3.0 / 5.0) ** (1.0 / 12.0)  # annual factor 3/5; 4 + 5·r^m glides from 9 (Dec-20) toward 4
unemployment_path[seg3] = 4.0 + 5.0 * r ** (month[seg3] - m_dec2020)

i_dec2020 = forecast_index.get_loc(pd.Timestamp("2020-12-01"))
i_dec2021 = forecast_index.get_loc(pd.Timestamp("2021-12-01"))
assert abs(unemployment_path[i_dec2020] - 9.0) < 1e-9, "December 2020 anchor must be 9%"
assert abs(unemployment_path[i_dec2021] - 7.0) < 1e-9, "December 2021 anchor must be 7%"

# %%
history = model_df.to_numpy()[-13:]
cf_pandemic = conditional_forecast(fitted, history, unemployment_path, index=0, seed=0)
cf_baseline = conditional_forecast(fitted_base, history, unemployment_path, index=0, seed=0)

# %% tags=["remove-cell"]
# Shared plotting for the two conditional-forecast fan charts (Figures 3 & 4).
# Logged levels are re-based to 100 at February 2020; unemployment stays in pp.
# Both figures share per-panel y-limits so they can be compared directly.
feb = model_df.loc["2020-02-01"]
context = model_df.loc["2019-01-01":]


def _norm(col_values, name):
    if name == "unemployment":
        return col_values  # already a rate in percentage points
    return col_values - feb[name] + 100.0  # 100·log index, 100 at Feb 2020


def _panel_bands(cf, j, name):
    draws = cf[:, :, :, j].reshape(-1, cf.shape[2])
    if name != "unemployment":
        draws = draws - feb[name] + 100.0
    return {
        "median": np.median(draws, axis=0),
        "lo95": np.quantile(draws, 0.025, axis=0),
        "hi95": np.quantile(draws, 0.975, axis=0),
        "lo68": np.quantile(draws, 0.16, axis=0),
        "hi68": np.quantile(draws, 0.84, axis=0),
    }


# Common y-limits per panel across both models.
_ylims = []
for j, name in enumerate(var_names):
    lo = min(_panel_bands(cf, j, name)["lo95"].min() for cf in (cf_pandemic, cf_baseline))
    hi = max(_panel_bands(cf, j, name)["hi95"].max() for cf in (cf_pandemic, cf_baseline))
    ctx = _norm(context[name].values, name)
    lo, hi = min(lo, ctx.min()), max(hi, ctx.max())
    pad = 0.05 * (hi - lo)
    _ylims.append((lo - pad, hi + pad))


def plot_conditional(cf, suptitle):
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
    for j, name in enumerate(var_names):
        ax = axes.ravel()[j]
        b = _panel_bands(cf, j, name)
        ax.plot(
            context.index,
            _norm(context[name].values, name),
            color=plotting.COLORS.muted,
            lw=1.0,
        )
        ax.fill_between(forecast_index, b["lo95"], b["hi95"], color="C0", alpha=0.15)
        ax.fill_between(forecast_index, b["lo68"], b["hi68"], color="C0", alpha=0.30)
        ax.plot(forecast_index, b["median"], color="C0", lw=1.3)
        ax.axvline(pd.Timestamp("2020-05-01"), color=plotting.COLORS.ink, lw=0.6, ls=":")
        plotting.serif_title(labels[name], ax, fontsize=9)
        ax.set_ylim(_ylims[j])
    for k in range(len(var_names), axes.size):
        axes.ravel()[k].axis("off")
    fig.suptitle(
        suptitle,
        y=1.0,
        fontfamily=plotting.SERIF_STACK,
        fontweight=600,
    )
    return fig


# %% mystnb={"image": {"alt": "Fan chart of the pandemic VAR's 60-month conditional forecast (June 2020 to May 2025): unemployment follows the imposed recovery path, while employment, real consumption, and price series carry 68% and 95% credible bands."}} tags=["remove-input"]
plot_conditional(cf_pandemic, "Figure 3 — conditional forecast, pandemic VAR (common-volatility break)")

# %% mystnb={"image": {"alt": "Fan chart of the drop-the-pandemic-data baseline's conditional forecast on the same axis limits, displaying narrower near-term 68% and 95% credible bands than the pandemic model."}} tags=["remove-input"]
plot_conditional(cf_baseline, "Figure 4 — conditional forecast, drop-the-pandemic-data baseline")

# %% [markdown]
# ## Comparing forecast uncertainty
#
# Below we compute the 95% credible band width for real total PCE 12 months ahead (May 2021,
# index `h12 = 11`) and the pandemic-to-baseline ratio. Retaining March–May 2020 and propagating
# the decaying volatility scale $s_t$ across the forecast horizon keeps the pandemic model's
# near-term band wider than the drop-data baseline's.

# %%
pce_idx = var_names.index("pce")
h12 = 11  # twelfth forecast month: May 2021


def pce_band_width(cf):
    draws = cf[:, :, h12, pce_idx].ravel()
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return hi - lo


w_pandemic = pce_band_width(cf_pandemic)
w_baseline = pce_band_width(cf_baseline)
print(f"12-month real-PCE 95% band width — pandemic: {w_pandemic:.2f}, baseline: {w_baseline:.2f}")
print(f"width ratio (pandemic / baseline): {w_pandemic / w_baseline:.2f}")
if not ci:
    assert w_pandemic > w_baseline, "expected the pandemic model's near-term band to be wider than the drop-data baseline"

# %% [markdown]
# ## What was preserved, adapted, and left open
#
# ### Preserved
#
# Scaling $\Sigma$ by $s_t^2$ absorbs March–May 2020's double-digit volatility spikes within
# the conjugate framework of {cite:t}`lenzaPrimiceri2022`, preserving shock correlations while
# carrying post-outbreak uncertainty into near-term forecasts.
#
# ### Adapted
#
# We use a current FRED vintage instead of the real-time 2020 release and a reconstructed
# unemployment path (extrapolated after December 2021) instead of the proprietary Blue Chip
# consensus.
#
# ### Left open
#
# Causal impulse responses require structural identification (such as sign restrictions or
# external instruments) beyond Figure 2's recursive Cholesky ordering, and pinning down the
# decay rate $\rho$ requires extending the estimation sample beyond May 2020.
#
# ## References
#
# Full bibliographic details for all cited works appear on the
# [project bibliography](../references.md) page.
