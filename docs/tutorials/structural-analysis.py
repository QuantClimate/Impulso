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
# # Structural Shocks in the Atmosphere

# %% tags=["remove-cell"]
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% [markdown]
# A reduced-form **vector autoregression** (VAR) predicts each variable from past values of all
# variables, capturing co-movement while leaving contemporaneous cause unresolved.
# **Structural identification** imposes causal assumptions that decompose reduced-form forecast
# errors into interpretable **structural shocks**. Economists often dispute which macroeconomic
# variables react first within a period; in atmospheric science, physics supplies a clear
# contemporaneous ordering.
#
# We fit a Bayesian VAR to 2,239 daily weather observations from the
# [Cabauw Mast](https://www.knmi.nl/kennis-en-datacentrum/uitleg/meetmast-cabauw), a 213-metre
# research tower in the Netherlands operated by the Royal Netherlands Meteorological Institute
# (KNMI). Using a Cholesky factorisation ordered by physical causation, we isolate four
# structural shocks and trace their effects through impulse response functions (IRFs), forecast
# error variance decomposition (FEVD), and historical decomposition.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import VAR, VARData, select_lag_order
from impulso.identification import Cholesky
from impulso.samplers import NUTSSampler

plotting.use_ledger_style()

# %% [markdown]
# ## Load and rescale
#
# The file `data/cabauw_mast.txt` holds daily mean observations from KNMI station 348 (Cabauw)
# spanning 2 January 2020 to 22 February 2026. KNMI reports sea-level pressure, wind speed, and
# temperature in tenths of their natural units, so we divide those three columns by 10 on load
# and drop 5 days with missing pressure readings, leaving 2,239 complete days.
#
# | Variable | Code | Raw unit | Rescaled |
# |----------|------|----------|----------|
# | Sea-level pressure | PG | 0.1 hPa | hPa |
# | Wind speed | FG | 0.1 m/s | m/s |
# | Temperature | TG | 0.1 °C | °C |
# | Relative humidity | UG | % | % |

# %%
df = pd.read_csv(
    "data/cabauw_mast.txt",
    comment="#",
    skipinitialspace=True,
    usecols=[1, 2, 3, 4, 5],
    names=["date", "wind", "temperature", "pressure", "humidity"],
    header=0,
    dtype={"date": str},
)
df["date"] = pd.to_datetime(df["date"].str.strip(), format="%Y%m%d")
df = df.set_index("date").sort_index()

df["temperature"] = df["temperature"] / 10
df["pressure"] = df["pressure"] / 10
df["wind"] = df["wind"] / 10

df = df[["pressure", "wind", "temperature", "humidity"]].dropna()
df.describe().round(1)

# %% [markdown]
# ## Remove the seasonal cycle
#
# A stationary VAR assumes each series fluctuates around a constant mean with stable variance.
# Solar heating drives strong annual cycles in temperature and relative humidity alongside
# weaker cycles in pressure and wind speed, violating stationarity. We estimate each variable's
# seasonal cycle (its **climatology**) by ordinary least squares using a 5-term harmonic
# regression: an intercept plus annual and semi-annual sine and cosine pairs. Subtracting the
# fitted climatology from each series yields the daily **anomalies** the VAR models.

# %%
doy = df.index.day_of_year.values
omega = 2 * np.pi / 365.25

X_season = np.column_stack([
    np.ones(len(doy)),
    np.sin(omega * doy),
    np.cos(omega * doy),
    np.sin(2 * omega * doy),
    np.cos(2 * omega * doy),
])

anomalies = pd.DataFrame(index=df.index)
climatology = pd.DataFrame(index=df.index)

for col in df.columns:
    y = df[col].values
    beta, *_ = np.linalg.lstsq(X_season, y, rcond=None)
    fitted = X_season @ beta
    climatology[col] = fitted
    anomalies[col] = y - fitted

# %% [markdown]
# Each left panel overlays the fitted seasonal cycle (`climatology`, dark red) on the raw series
# (`observed`); each right panel shows the anomalies. Deseasonalising removes a 14.7 °C
# winter-to-summer temperature swing (4.5 °C to 19.2 °C) and a 17.8-percentage-point humidity
# swing, isolating day-to-day weather fluctuations.

# %% mystnb={"image": {"alt": "Four weather series from the Cabauw Mast: raw data with fitted seasonal cycles on the left, and the deseasonalised anomalies the VAR models on the right."}}
fig, axes = plt.subplots(4, 2, figsize=(10, 7), sharex="col")
units = {"pressure": "hPa", "wind": "m/s", "temperature": "C", "humidity": "%"}

for i, col in enumerate(df.columns):
    axes[i, 0].plot(df.index, df[col], linewidth=0.4, color=plotting.COLORS.body, label="observed")
    axes[i, 0].plot(
        df.index,
        climatology[col],
        color=plotting.COLORS.oxblood,
        linewidth=1.5,
        label="climatology",
    )
    axes[i, 0].set_ylabel(f"{col} ({units[col]})")
    if i == 0:
        axes[i, 0].legend()
        plotting.serif_title("Raw + seasonal fit", axes[i, 0])

    axes[i, 1].plot(df.index, anomalies[col], linewidth=0.4, color=plotting.COLORS.oxblood)
    axes[i, 1].axhline(0, color=plotting.COLORS.hairline, linewidth=0.5, linestyle="--")
    if i == 0:
        plotting.serif_title("Anomalies", axes[i, 1])


# %% [markdown]
# ## Build the VAR dataset
#
# We package the four anomaly series into a `VARData` object with `VARData.from_df()`. Listing
# the endogenous (`endog`) variables in causal order (`pressure`, `wind`, `temperature`, and
# `humidity`) matches the Cholesky ordering applied below.

# %%
data = VARData.from_df(anomalies, endog=["pressure", "wind", "temperature", "humidity"])
data

# %% [markdown]
# ## Select lag order
#
# We test lag orders 1 to 14 using three information criteria that trade off fit against
# parameter count: Akaike (AIC), Bayesian (BIC), and Hannan–Quinn (HQ). A 14-day ceiling spans
# two passages of a synoptic weather system (a large-scale pressure feature crossing the
# Netherlands in 5–7 days).

# %%
ic = select_lag_order(data, max_lags=14)
print(f"AIC selects {ic.aic} lag(s), BIC selects {ic.bic} lag(s), HQ selects {ic.hq} lag(s)")
ic.summary()

# %% [markdown]
# ## Fit the Bayesian VAR
#
# AIC and Hannan–Quinn select 3 lags, whereas BIC selects 2. We use the more parsimonious BIC
# choice: 2 lags capture the primary day-to-day persistence while keeping the parameter count
# compact (4 variables × 2 lags × 4 equations = 32 autoregressive coefficients, plus 4
# intercepts and 10 unique entries in the 4 × 4 innovation covariance matrix).
#
# A **Minnesota prior** regularises the lag matrices by shrinking cross-variable and longer-lag
# coefficients towards zero, encoding the belief that each variable's own recent past is its
# primary predictor while letting the data reveal cross-variable dynamics. Using the No-U-Turn
# Sampler (NUTS) via the `nutpie` backend, we draw 2,500 posterior samples per chain across 4
# chains after 1,000 warm-up (`tune`) iterations (10,000 draws in total).

# %%
sampler = NUTSSampler(draws=2500, tune=1000, chains=4, cores=1, random_seed=123, nuts_sampler="nutpie")
fitted = VAR(lags=ic.bic, prior="minnesota").fit(data, sampler=sampler)
fitted

# %% [markdown]
# ## Cholesky identification
#
# Reduced-form forecast errors correlate across variables within a day. A **Cholesky
# factorisation** of the innovation covariance matrix imposes a lower-triangular (recursive)
# causal ordering: each variable responds contemporaneously only to shocks ordered at or above
# it. Atmospheric physics orders our four variables from most exogenous (driven outside the
# local system) to most endogenous (shaped inside it):
#
# 1. **Pressure:** Synoptic-scale circulation far from Cabauw governs sea-level pressure; local
#    surface conditions do not feed back into it within a day.
# 2. **Wind:** Air accelerates mechanically along the pressure gradient within a day without
#    feeding back into pressure.
# 3. **Temperature:** Synoptic regimes (pressure), horizontal heat transport by wind
#    (advection), and turbulent mixing shift local temperature without same-day feedback onto
#    pressure or wind.
# 4. **Humidity:** Relative humidity responds to temperature via the Clausius–Clapeyron relation
#    (warmer air holds more water vapour before saturating), moisture advection by wind, and
#    frontal systems tied to pressure.

# %%
identified = fitted.set_identification_strategy(Cholesky(ordering=["pressure", "wind", "temperature", "humidity"]))
identified

# %% [markdown]
# ## Impulse response functions
#
# An **impulse response function** (IRF) traces how an isolated one-standard-deviation
# structural shock on day 0 propagates through the system. Each panel (`shock -> response`)
# plots the row variable's response to the column shock over 14 days, spanning a full synoptic
# weather cycle. Solid lines show posterior medians; shaded bands show 89% credible intervals.

# %% mystnb={"image": {"alt": "IRF grid over 14 days with 89% credible bands: a pressure shock lowers wind, temperature, and humidity over 2–5 days, and a warmth shock persistently lowers humidity."}}
irf = identified.impulse_response(horizon=14)
fig = irf.plot()

# %% [markdown]
# Column 1 (pressure shocks) reveals the clearest synoptic mechanism. An unexpected pressure
# rise of about 6 hPa, typical of an arriving high-pressure system, slows wind speed by around
# 0.6 m/s as pressure gradients weaken, initially lowers temperature by roughly 0.7 °C as clearer
# skies increase overnight radiative cooling, and reduces relative humidity by about 1
# percentage point as subsiding air dries the lower atmosphere. All three responses unfold over
# 2–5 days and then decay, matching the transit time of weather systems across the Netherlands.
#
# Column 3 (bottom panel) recovers a direct thermodynamic link: an unexpected temperature rise
# causes a sharp drop in relative humidity of around 1.5 percentage points per °C that persists
# beyond 10 days. Because warmer air holds more water vapour (the Clausius–Clapeyron relation),
# warming air at roughly constant moisture content lowers relative humidity.
#
# Together, the 16 panels form a physical hierarchy: synoptic pressure drives local weather,
# wind mediates between large-scale flow and surface conditions, temperature persists through
# surface heat storage, and humidity absorbs upstream shocks while feeding back little itself.
# Imposing only a physical ordering lets a four-variable VAR recover these atmospheric
# mechanisms from daily observations alone.
#
# ## Forecast error variance decomposition
#
# A **forecast error variance decomposition** (FEVD) partitions each variable's forecast
# uncertainty across the four structural shocks at horizons 0 to 14 days. Each stacked-area
# panel plots the fraction (0 to 1) of one variable's forecast error variance attributable to
# each shock.

# %% mystnb={"image": {"alt": "FEVD panels over 14 days: each variable's forecast errors are predominantly self-driven, with pressure contributing visibly to wind and humidity."}}
fevd = identified.fevd(horizon=14)
fig = fevd.plot()

# %% [markdown]
# Own shocks explain most forecast error variance in every variable, yet cross-variable shares
# expose clear asymmetries. Sea-level pressure is almost 100% self-driven across all 14 days,
# confirming its exogenous position at the top of the ordering. Wind is predominantly self-driven
# alongside a steady pressure share of about 20%, reflecting synoptic pressure gradients driving
# local wind speed. Temperature remains more than 90% self-driven, matching the persistence from
# surface heat storage in the IRFs.
#
# Relative humidity draws the widest mix of external shocks: pressure grows to about a 10% share
# alongside thinner bands from wind and temperature. Subsidence drying under high pressure and
# the Clausius–Clapeyron response to temperature place humidity at the receiving end of the
# causal chain, corroborating the Cholesky ordering from pressure down towards humidity.
#
# ## Historical decomposition
#
# Whereas IRFs and FEVDs summarise average dynamics, a **historical decomposition** splits each
# observed anomaly on every day into a **deterministic baseline** (the path implied by initial
# conditions and intercepts with all shocks set to zero) plus the propagated contribution of
# each structural shock. Because shocks propagate through the 2-day lag structure, each
# disturbance continues to move the series after the day it strikes, and the baseline plus all
# four contributions sum exactly to the observed series. This decomposition attributes specific
# weather episodes, such as a cold snap or a calm week, to the shocks that caused them.
#
# Six years of daily bars would be far narrower than a pixel, so we pass `start` and `end`
# to look at one such cold snap: late January to early March 2021. The window only
# slices the output; contributions are still propagated from the start of the sample.

# %% mystnb={"image": {"alt": "Historical decomposition for late January to early March 2021: stacked per-shock contributions with the posterior median total deviation overlaid; the mid-February cold snap is booked almost entirely to temperature's own shock."}}
hd = identified.historical_decomposition(start=pd.Timestamp("2021-01-25"), end=pd.Timestamp("2021-03-07"))
fig = hd.plot()

# %% [markdown]
# Each panel stacks the posterior median contribution of each structural shock as bars, with the
# black line (`deviation from baseline`) tracing the posterior median of the variable's total
# deviation from its deterministic baseline. Within every posterior draw, the four shock
# contributions sum exactly to that deviation. Because the sum of medians differs from the
# median of a sum, the stacked bars need not meet the black line; any gap reflects posterior
# uncertainty over which shock accounts for that day's anomaly.
#
# The attribution mirrors the FEVD. Own-shock bars dominate every panel: pressure is almost
# purely self-driven, wind carries a recurring pressure contribution from shifting gradients,
# temperature stays largely self-driven through surface heat storage, and humidity is the most
# mixed, with pressure, wind, and temperature each contributing a few percentage points.
#
# The window answers the cold-snap question directly. From 7 February temperature sits about 10°C below normal for a week, and almost all of that deviation is booked to temperature's own shock: the cold arrived as a temperature surprise, not as the downstream effect of a pressure or wind shock, though the pressure contribution adds up to about 2°C of extra cold as a high builds. That high takes pressure from below normal to about 23 hPa above normal on 13 February, again almost entirely its own shock, and while it lasts the pressure contribution pulls wind down by about 2 m/s, largely offset by wind's own shock. Humidity shows the Clausius–Clapeyron effect: the cold temperature shock pushes relative humidity *up* by several points, against a larger negative contribution from humidity's own shock.
#
# Because contributions propagate through the lag dynamics, an event keeps contributing for several days after it strikes rather than being booked to a single day, and reading across panels shows it travelling down the causal chain. The high's drying contribution to humidity peaks on 14 February, a day after pressure itself, and is still visible on the 16th and 17th, after pressure has returned to normal.
#
# ## Summary
#
# Six steps carry a structural VAR analysis from raw weather records to causal attribution:
#
# 1. **Load and rescale** the 2,239 daily observations from KNMI's Cabauw Mast.
# 2. **Remove seasonality** with a 5-term harmonic regression to obtain stationary anomalies.
# 3. **Select lag order** using information criteria (BIC selects 2 lags).
# 4. **Fit** a Bayesian VAR with `VAR(lags=..., prior="minnesota").fit(data, sampler)`.
# 5. **Identify** structural shocks with `Cholesky(ordering=[...])`.
# 6. **Analyse** causal dynamics with `.impulse_response()`, `.fevd()`, and
#    `.historical_decomposition()`.
#
# This workflow applies whenever domain knowledge justifies a contemporaneous recursive
# ordering. When no recursive ordering holds, Impulso supports sign-based identification via
# `SignRestriction`.
