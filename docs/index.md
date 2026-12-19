# Impulso

**Bayesian Vector Autoregression in Python.**

```python
import pandas as pd
from qc_core import plotting
from impulso import VAR, VARData
from impulso.identification import Cholesky

plotting.use_ledger_style()

# Load data
df = pd.read_csv("macro_data.csv", index_col="date", parse_dates=True)
data = VARData.from_df(df, endog=["gdp", "inflation", "rate"])

# Estimate
fitted = VAR(lags="bic", prior="minnesota").fit(data)

# Forecast
forecast = fitted.forecast(steps=8)
forecast.median()  # point forecasts
forecast.hdi()  # credible intervals

# Structural analysis
identified = fitted.set_identification_strategy(Cholesky(ordering=["gdp", "inflation", "rate"]))
irf = identified.impulse_response(horizon=20)
irf.plot()
```

## Features

- **Validated data containers** — `VARData` catches shape mismatches, missing values, and type errors at construction time
- **Immutable pipeline** — `VARData` -> `VAR` -> `FittedVAR` -> `IdentifiedVAR`, each stage frozen after creation
- **Economist-friendly API** — think in variables and lags, not tensors and MCMC chains
- **Minnesota prior** — smart defaults with tunable hyperparameters for shrinkage
- **Automatic lag selection** — AIC, BIC, and Hannan-Quinn criteria
- **PyMC backend** — full Bayesian estimation with the No-U-Turn Sampler (NUTS)
- **Probabilistic forecasts** — posterior median, HDI credible intervals, pandas DataFrames
- **Structural identification** — Cholesky and sign restriction schemes
- **Built-in plotting** — IRF, FEVD, forecast, and historical decomposition plots

## Installation

```bash
pip install impulso
```

## Learn more

- [Quickstart tutorial](tutorials/quickstart.py) — fit your first Bayesian VAR
- [Minnesota prior tutorial](tutorials/minnesota-prior.py) — understand and tune the default shrinkage
- [Forecasting tutorial](tutorials/forecasting.py) — produce probabilistic forecasts
- [Structural analysis tutorial](tutorials/structural-analysis.py) — impulse responses and variance decompositions
- [API Reference](reference/index.md) — complete module documentation

<!-- Sidebar grouping. `toctree_maxdepth = 0` in conf.py hands depth control to the
     `:maxdepth:` on each toctree below, and `globaltoc_expand_depth = 1` opens every
     group. `:maxdepth: 1` lists each page as a single sidebar line, which also keeps
     the API pages' autosummary stubs out of the sidebar. Every page must sit directly
     in one of these toctrees: there are no per-section index pages. -->

```{toctree}
:hidden:
:caption: Getting Started
:maxdepth: 1

explanation/bayesian-var
tutorials/quickstart
tutorials/minnesota-prior
tutorials/forecasting
tutorials/structural-analysis
tutorials/model-checking
```

```{toctree}
:hidden:
:caption: Worked Case Studies
:maxdepth: 1

tutorials/monetary-policy
tutorials/proxy-svar
tutorials/post-march-2020
tutorials/scenario-analysis
```

```{toctree}
:hidden:
:caption: Advanced Usage
:maxdepth: 1

tutorials/stochastic-volatility
tutorials/conjugate-var
tutorials/mixed-frequency-var
tutorials/var-in-numpyro
```

```{toctree}
:hidden:
:caption: Reference Guides
:maxdepth: 1

explanation/minnesota-prior
explanation/identification
how-to/data-preparation
how-to/lag-selection
how-to/stationarity-testing
how-to/climate-pitfalls
how-to/custom-priors
how-to/heavy-tailed-errors
how-to/predictive-checks
how-to/granger-causality
how-to/sign-restrictions
how-to/zero-sign-restrictions
how-to/long-run-restrictions
references
```

```{toctree}
:hidden:
:caption: API
:maxdepth: 1

reference/index
reference/data
reference/spec
reference/numpyro
reference/stationarity
reference/causality
reference/priors
reference/conjugate
reference/mixed_frequency
reference/volatility
reference/observation
reference/samplers
reference/fitted
reference/identified
reference/identification
reference/scenario
reference/results
reference/evidence
reference/primitives
reference/protocols
reference/plotting
```
