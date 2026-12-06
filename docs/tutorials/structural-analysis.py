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
# A reduced-form VAR tells you that variables move together, but not *why*. Structural
# identification imposes causal assumptions to decompose forecast errors into
# interpretable shocks. In macroeconomics, the ordering of variables is endlessly
# debated. In atmospheric science, the physics gives us a defensible answer.
#
# This tutorial fits a Bayesian VAR to daily weather observations from the
# [Cabauw Mast](https://www.knmi.nl/kennis-en-datacentrum/uitleg/meetmast-cabauw),
# a 213-metre atmospheric research tower in the Netherlands operated by KNMI. We identify
# structural shocks using a Cholesky decomposition ordered by physical causation, then
# trace their effects through impulse response functions, forecast error variance
# decomposition, and historical decomposition.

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
# The data file contains daily observations from KNMI station 348 (Cabauw), covering
# January 2020 to February 2026. KNMI reports temperature, pressure, and wind speed in
# tenths of their natural units, so we rescale on ingestion.
#
# | Variable | Code | Raw unit | Rescaled |
# |----------|------|----------|----------|
# | Sea-level pressure | PG | 0.1 hPa | hPa |
# | Wind speed | FG | 0.1 m/s | m/s |
# | Temperature | TG | 0.1 C | C |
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
# Temperature has a strong annual cycle that violates VAR stationarity assumptions. Pressure and humidity also have weaker seasonal patterns. We remove these by fitting a harmonic regression - two pairs of sine and cosine terms at annual and semi-annual frequencies - to each variable and subtracting the fitted values. The residuals are the *anomalies* we model.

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
# The left column below shows each raw series with its fitted seasonal cycle overlaid in the ledger accent; the
# right column shows the resulting anomalies. Notice how the annual swing in temperature (roughly
# ±10°C) dominates the raw series but is absent from the anomalies, leaving only the day-to-day
# fluctuations driven by passing weather systems.

# %% mystnb={"image": {"alt": "Four weather series from the Cabauw mast: raw data with fitted seasonal cycles on the left, and the deseasonalised anomalies the VAR models on the right."}}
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
# We pass the anomalies to `VARData.from_df()`. The column order --
# pressure, wind, temperature, humidity -- will carry through to the Cholesky
# identification later.

# %%
data = VARData.from_df(anomalies, endog=["pressure", "wind", "temperature", "humidity"])
data

# %% [markdown]
# ## Select lag order
#
# We test lags 1 through 14 using information criteria. Synoptic weather systems take
# roughly 5--7 days to cross the Netherlands, so we expect the optimal lag to fall in
# that range.

# %%
ic = select_lag_order(data, max_lags=14)
print(f"AIC selects {ic.aic} lag(s), BIC selects {ic.bic} lag(s), HQ selects {ic.hq} lag(s)")
ic.summary()

# %% [markdown]
# ## Fit the Bayesian VAR
#
# AIC and Hannan–Quinn both prefer 3 lags, while BIC prefers 2. We proceed with the
# more parsimonious BIC choice - two lags captures the primary day-to-day persistence
# while keeping the parameter space manageable (4 variables × 2 lags × 4 equations =
# 32 autoregressive coefficients plus intercepts and the covariance matrix).
#
# We use a Minnesota prior, which shrinks cross-variable coefficients toward zero and
# higher-lag coefficients toward zero. This is a natural regularisation choice as it
# encodes the belief that each variable's own recent past is its best predictor, while
# allowing the data to reveal cross-variable dynamics where the evidence is strong.
# Sampling uses the NUTS algorithm across 4 chains.

# %%
sampler = NUTSSampler(draws=2500, tune=1000, chains=4, cores=1, random_seed=123, nuts_sampler="nutpie")
fitted = VAR(lags=ic.bic, prior="minnesota").fit(data, sampler=sampler)
fitted

# %% [markdown]
# ## Cholesky identification
#
# A reduced-form VAR captures correlations between forecast errors, but it cannot
# distinguish cause from effect within a single time step. The Cholesky decomposition
# resolves this by imposing a recursive causal ordering: variables higher in the list
# can affect variables below them contemporaneously, but not vice versa. The ordering
# encodes which variables can affect which others within a single day:
#
# 1. **Pressure** is most exogenous. Sea-level pressure at Cabauw is governed by
#    synoptic-scale circulation far from the station; nothing at the local level
#    feeds back into it within a day.
# 2. **Wind** responds mechanically to the pressure gradient within the same day but
#    does not contemporaneously cause pressure changes.
# 3. **Temperature** is affected by the synoptic regime (pressure) and by advection
#    and turbulent mixing (wind), but does not drive either within a day.
# 4. **Humidity** is most endogenous. Relative humidity depends on temperature
#    (Clausius–Clapeyron), moisture advection (wind), and frontal moisture (pressure).
#
# Unlike in macroeconomics, where the ordering of GDP, inflation, and interest rates is
# a matter of ongoing debate, the atmospheric physics provides a principled and
# defensible identification.

# %%
identified = fitted.set_identification_strategy(Cholesky(ordering=["pressure", "wind", "temperature", "humidity"]))
identified

# %% [markdown]
# ## Impulse response functions
#
# An IRF traces how a one-standard-deviation structural shock propagates through the
# system over subsequent time steps. Each panel in the grid below shows the response
# of one variable (row) to a shock in another (column), out to 14 days — enough to
# capture the full lifecycle of a typical synoptic weather event. The shaded band is
# the 94% posterior credible interval.

# %% mystnb={"image": {"alt": "IRF grid over 14 days with 94% bands: a pressure shock lowers wind, temperature, and humidity over 2-5 days, and a warmth shock persistently lowers humidity."}}
irf = identified.impulse_response(horizon=14)
fig = irf.plot()

# %% [markdown]
# Each panel in this grid shows how one weather variable at the Cabauw research tower responds over the following 14 days to an unexpected one-day disturbance in another, after seasonal patterns have been removed. The first column — the effects of a pressure shock — tells the clearest story. An anomalous rise in pressure of about 6 hPa (typical of an unexpected high-pressure system) causes wind speeds to drop by around 0.6 m/s as pressure gradients weaken, temperatures to initially fall by roughly 0.7°C as clear skies allow heat to radiate away overnight, and relative humidity to drop by about 1 percentage point as subsiding air dries out the atmosphere. These effects unfold over 2–5 days and then gradually fade, mirroring the timescale on which weather systems pass through the Netherlands.
#
# The model also recovers a fundamental thermodynamic relationship directly from the data: an unexpected rise in temperature causes a sharp and persistent drop in relative humidity (bottom of column 3). This reflects the Clausius–Clapeyron effect — warmer air can hold more moisture, so if the amount of water vapour stays roughly constant but the air warms, relative humidity falls. The response is large (around 1.5 percentage points per °C) and persists for over 10 days, making it the single cleanest signal in the entire analysis.
#
# Taken together, the impulse responses paint a physically coherent picture: large-scale pressure is a dominant driver of local conditions, wind acts as a mediator between the large-scale flow and surface weather, temperature responds to both but carries its own strong persistence through surface heat storage, and humidity sits at the end of the chain — reacting to everything else but driving relatively little itself. The fact that a purely statistical model, identified only by a plausible ordering of the variables, recovers these well-understood atmospheric mechanisms without any built-in physics is a compelling demonstration of what structural VAR models can do.
#
# ## Forecast error variance decomposition
#
# The FEVD answers a different question: if I try to forecast each variable and get it
# wrong, where did the error come from? Each panel below decomposes forecast uncertainty
# for one variable into contributions from shocks to all four variables, over a 14-day
# horizon.

# %% mystnb={"image": {"alt": "FEVD panels over 14 days: each variable's forecast errors are mostly self-driven, with pressure contributing visibly to wind and humidity."}}
fevd = identified.fevd(horizon=14)
fig = fevd.plot()

# %% [markdown]
# The dominant pattern is that each variable is primarily driven by its own shocks — the diagonal dominates everywhere. But the asymmetries are what matter. Pressure is almost 100% self-driven at all horizons: nothing in the local system feeds back into it, confirming its role as the most exogenous variable. Wind is mostly self-driven but with a steady ~20% contribution from pressure, reflecting the influence of large-scale pressure gradients on local wind speeds. Temperature is overwhelmingly self-driven (~90%+), consistent with the strong persistence from surface heat storage seen in the IRFs.
#
# Humidity is the most interesting panel because it's the only variable where other shocks make a visible contribution — pressure accounts for a growing ~10% share, with thin slivers from wind and temperature. This confirms humidity as the most endogenous variable in the system, absorbing influences from the rest through subsidence drying (pressure) and the Clausius–Clapeyron effect (temperature). The overall picture validates the Cholesky ordering: the causal flow runs predominantly from pressure through to humidity, not the other way around.
#
# ## Historical decomposition
#
# The IRFs and FEVD describe the system's *average* dynamics. The historical
# decomposition goes further: it splits the *actual* observed value of each variable at
# each point in time into a deterministic baseline — the path implied by the initial
# conditions and intercept with every shock switched off — plus the propagated
# contribution of each structural shock, and the pieces sum back to the data exactly.
# Contributions carry forward through the lag dynamics, so a shock keeps contributing
# beyond the day it strikes. This lets you answer narrative questions — for instance,
# which shocks drove a particular cold snap or an unusually calm week?
#
# Six years of daily bars would be far narrower than a pixel, so we pass `start` and `end`
# to look at one such cold snap: late January to early March 2021. The window only
# slices the output; contributions are still propagated from the start of the sample.

# %% mystnb={"image": {"alt": "Historical decomposition for late January to early March 2021: stacked per-shock contributions with the posterior median total deviation overlaid; the mid-February cold snap is booked almost entirely to temperature's own shock."}}
hd = identified.historical_decomposition(start=pd.Timestamp("2021-01-25"), end=pd.Timestamp("2021-03-07"))
fig = hd.plot()

# %% [markdown]
# Each panel shows the propagated median contribution of each structural shock as stacked bars, with the black line marking the posterior median of the variable's total deviation from its deterministic baseline — by construction, the per-draw contributions sum exactly to that deviation. The bars need not visually reach the line: bars are per-shock medians while the line is the median of their sum, so a gap between them signals posterior uncertainty about *which* shock to credit, not a failure of the decomposition. The attribution pattern mirrors the FEVD. Each variable's deviations are dominated by its own colour — pressure almost entirely so, wind with a contrasting undercurrent from pressure (the mechanical link between pressure gradients and wind speed), temperature mostly self-driven through surface heat storage, and humidity the most mixed panel, with pressure, wind, and temperature all contributing a few percentage points.
#
# The window answers the cold-snap question directly. From 7 February temperature sits about 10°C below normal for a week, and almost all of that deviation is booked to temperature's own shock: the cold arrived as a temperature surprise, not as the downstream effect of a pressure or wind shock, though the pressure contribution adds up to about 2°C of extra cold as a high builds. That high takes pressure from below normal to about 23 hPa above normal on 13 February, again almost entirely its own shock, and while it lasts the pressure contribution pulls wind down by about 2 m/s, largely offset by wind's own shock. Humidity shows the Clausius–Clapeyron effect: the cold temperature shock pushes relative humidity *up* by several points, against a larger negative contribution from humidity's own shock.
#
# Because contributions propagate through the lag dynamics, an event keeps contributing for several days after it strikes rather than being booked to a single day, and reading across panels shows it travelling down the causal chain. The high's drying contribution to humidity peaks on 14 February, a day after pressure itself, and is still visible on the 16th and 17th, after pressure has returned to normal.
#
# ## Summary
#
# This tutorial demonstrated the full structural VAR workflow on real atmospheric data:
#
# 1. **Load and clean** daily observations from KNMI's Cabauw Mast
# 2. **Remove seasonality** with harmonic regression to obtain stationary anomalies
# 3. **Select lag order** using information criteria (BIC selected 2 lags)
# 4. **Fit** a Bayesian VAR with `VAR(lags=..., prior="minnesota").fit(data, sampler)`
# 5. **Identify** structural shocks with `Cholesky(ordering=[...])`
# 6. **Analyse** causal dynamics with `.impulse_response()`, `.fevd()`, and
#    `.historical_decomposition()`
#
# The atmospheric setting is particularly well-suited to structural VAR analysis because
# the physics provides an unambiguous causal ordering — something rarely available in
# economics or finance. The same workflow applies to any domain where you can defend a
# contemporaneous causal ordering. For identification schemes that do not rely on a
# recursive ordering, Impulso also supports sign restrictions via `SignRestriction`.
