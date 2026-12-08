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
# # Fitting Your First Bayesian VAR

# %% tags=["remove-cell"]
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% [markdown]
# A **vector autoregression** (VAR) models multiple time series jointly, expressing each
# series as a linear function of its own past values and those of every other series.
# Macroeconomists use VARs because GDP growth, inflation, and interest rates evolve together.
# Bayesian estimation regularises the coefficients through prior distributions and quantifies
# posterior uncertainty over every parameter and forecast (see the
# [Bayesian VAR explanation](../explanation/bayesian-var.md)).

# %%
import arviz as az
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import VAR, VARData, select_lag_order
from impulso.samplers import NUTSSampler

plotting.use_ledger_style()

# %% [markdown]
# ## Simulate a three-variable macroeconomy
#
# We simulate 200 quarters (50 years) of GDP growth, inflation, and a short-term interest
# rate from a VAR(1), where each quarter depends on the preceding quarter plus Gaussian noise
# (standard deviation 0.1). Knowing the data-generating process (DGP) lets us check whether
# the fitted model recovers the coefficient matrix `A_true`:
#
# | Variable | Own lag | Cross-variable effect (lag 1) |
# |----------|---------|-------------------------------|
# | **GDP growth** | Persistent (0.6) | Falls after a higher interest rate (−0.1) |
# | **Inflation** | Persistent (0.5) | Rises after higher GDP growth (0.2) |
# | **Interest rate** | Persistent (0.4) | Rises with inflation (0.15), a simplified Taylor rule |

# %%
rng = np.random.default_rng(42)
T = 200
n_vars = 3

# True VAR(1) coefficient matrix
# Rows: [gdp_growth, inflation, rate]
# Columns: [gdp_growth_lag1, inflation_lag1, rate_lag1]
A_true = np.array([
    [0.6, 0.0, -0.1],  # GDP: persistent, negatively affected by rate
    [0.2, 0.5, 0.0],  # Inflation: follows GDP, persistent
    [0.0, 0.15, 0.4],  # Rate: reacts to inflation (Taylor rule), persistent
])

y = np.zeros((T, n_vars))
for t in range(1, T):
    y[t] = A_true @ y[t - 1] + rng.standard_normal(n_vars) * 0.1

# %% [markdown]
# ## Load data into VARData
#
# `VARData` is Impulso's validated data container. It checks array shapes, rejects `NaN` and
# `Inf` values, and marks the underlying arrays read-only to prevent mutation. The `endog`
# argument holds the **endogenous** variables, the series modelled jointly by the VAR. We
# attach a quarterly date index spanning `2000Q1–2049Q4`.
#
# :::{admonition} Already have a DataFrame?
# :class: tip
# Use `VARData.from_df(df, endog=["col1", "col2"])` to build `VARData` directly from a pandas
# DataFrame.
# :::

# %%
index = pd.date_range("2000-01-01", periods=T, freq="QS")
data = VARData(endog=y, endog_names=["gdp_growth", "inflation", "rate"], index=index)

# %% [markdown]
# ## Select lag order
#
# `select_lag_order` chooses the **lag order** (the number of past quarters entering each
# equation) by fitting ordinary least squares (OLS) VARs for lags 1–8 and scoring each with
# three information criteria that trade fit against parameter count (lower is better):
#
# - **AIC (Akaike):** favours predictive fit and can overfit with excess lags.
# - **BIC (Bayesian, or Schwarz):** imposes the heaviest complexity penalty and favours
#   parsimony.
# - **HQ (Hannan–Quinn):** penalises complexity between AIC and BIC.

# %%
ic = select_lag_order(data, max_lags=8)
print(f"AIC selects {ic.aic} lag(s), BIC selects {ic.bic} lag(s), HQ selects {ic.hq} lag(s)")
ic.summary()

# %% [markdown]
# All three criteria select 1 lag, recovering the true DGP order. When criteria disagree on
# empirical data, BIC offers a conservative default.
#
# ## Specify the model
#
# `VAR(lags=1, prior="minnesota")` specifies the model. The **Minnesota prior**, introduced
# by {cite:t}`doan1984`, centres each variable's first own lag on 1 (a random walk) and
# shrinks cross-variable and deeper lags towards 0. Because a $K$-variable VAR($p$) has
# $K^2 p$ lag coefficients (9 here, rising to 72 at lag 8), prior regularisation limits
# overfitting. See [The Minnesota Prior, From Scratch](minnesota-prior.py) for the derivation
# and tuning guide, or the [Minnesota prior explanation](../explanation/minnesota-prior.md)
# for a concise reference.

# %%
spec = VAR(lags=1, prior="minnesota")
spec

# %% [markdown]
# ## Estimate the model
#
# `spec.fit()` builds a PyMC model, places the Minnesota prior on the coefficient matrix, and
# samples the posterior with NUTS (the No-U-Turn Sampler, a gradient-based Markov chain Monte
# Carlo algorithm). We run 2 chains of 500 warm-up iterations and 500 draws (1,000 posterior
# draws) with a fixed `random_seed` for reproducibility; more draws reduce Monte Carlo error
# at the cost of runtime.

# %%
sampler = NUTSSampler(draws=500, tune=500, chains=2, cores=1, random_seed=42)
fitted = spec.fit(data, sampler=sampler)
fitted

# %% [markdown]
# ## Inspect the posterior
#
# `fitted.idata` stores the posterior in an InferenceData-schema container (an
# `xarray.DataTree`). `az.summary()` reports the posterior mean, standard deviation, and 89%
# **equal-tailed credible interval** (the range between the 5.5th and 94.5th posterior
# percentiles) for the 9 lag coefficients in `B` and the 3 intercepts in `intercept`.

# %%
az.summary(fitted.idata, var_names=["B", "intercept"])

# %% [markdown]
# Posterior means for `B` should lie close to `A_true`, with GDP growth's own lag near 0.6
# and its coefficient on the lagged interest rate near −0.1; 89% intervals covering the true
# entries confirm sound parameter recovery. Because the DGP has no constant term, the three
# intercepts should sit near 0.
#
# ## What's next
#
# From a `FittedVAR`, continue to:
#
# - **Forecast:** generate probabilistic multi-step forecasts in the
#   [Forecasting tutorial](forecasting.py).
# - **Identify structural shocks:** separate correlated residuals into causal shocks via
#   Cholesky or sign-restriction identification and trace their dynamic effects in the
#   [Structural Analysis tutorial](structural-analysis.py).
