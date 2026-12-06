# Tutorials

These tutorials cover Impulso's workflow: fitting a Bayesian vector autoregression (VAR),
producing probabilistic forecasts, and identifying structural shocks. They assume
familiarity with regression and autoregressive models, introducing VAR, Bayesian, and
climate concepts on first use.

| Tutorial | Topics covered |
|----------|----------------|
| [Fitting Your First Bayesian VAR](quickstart.py) | Simulated three-variable VAR(1), OLS lag selection, NUTS fitting, and posterior inspection |
| [The Minnesota Prior, From Scratch](minnesota-prior.py) | Parameter proliferation, four-factor scaling, prior predictive checks, and tuning `tightness` |
| [Probabilistic Forecasts](forecasting.py) | Eight-quarter forecasts, parameter versus shock uncertainty, credible intervals, and fan charts |
| [Structural Shocks in the Atmosphere](structural-analysis.py) | Cholesky identification on 2,239 daily Cabauw Mast observations, impulse responses, variance decompositions, and historical decomposition |
| [Model Checks and Validation](model-checking.py) | Stationarity and cointegration pretests, prior and posterior predictive checks, and ArviZ MCMC diagnostics |
| [Identification in structural VARs: Cholesky vs sign restrictions](monetary-policy.py) | 1965–2007 US monetary VAR(12): ordering sensitivity, restriction horizons, and the price puzzle |
| [Stochastic volatility: modelling time-varying uncertainty](stochastic-volatility.py) | Univariate SV on 1965–2026 US CPI inflation, density forecasts, SV in a VAR(2), and time-varying impulse responses |
| [Oil supply news with an external instrument](proxy-svar.py) | `ProxySVAR` identification, Känzig (2021) replication on 1974–2017 oil data, and a stochastic-volatility extension |
| [The conjugate VAR: fast Bayesian estimation](conjugate-var.py) | Closed-form Normal-Inverse-Wishart estimation on 1980–2024 Berlin climate data, marginal-likelihood shrinkage, and NUTS comparison |
| [Estimating a VAR after March 2020](post-march-2020.py) | Seven-variable US VAR(13) with `PandemicBreak` volatility scaling, conditional forecasts, and Lenza and Primiceri (2022) replication |
| [Counterfactuals, conditional forecasts, and structural scenarios](scenario-analysis.py) | Volcker counterfactual, 2008 easing forecast, shock-driven scenarios, and plausibility scores after Antolín-Díaz et al. (2021) |
| [A VAR Inside a NumPyro Model](var-in-numpyro.py) | `VAR.compile_for_numpyro` JAX compilation, NumPyro NUTS sampling, latent series, and `FittedVAR` handoff |

Start with [Fitting Your First Bayesian VAR](quickstart.py) if you are new to Impulso,
then read [The Minnesota Prior, From Scratch](minnesota-prior.py) to see how the default
shrinkage works. [Probabilistic Forecasts](forecasting.py) and
[Structural Shocks in the Atmosphere](structural-analysis.py) build on both.

```{toctree}
:hidden:
:maxdepth: 1

quickstart
minnesota-prior
forecasting
structural-analysis
monetary-policy
model-checking
stochastic-volatility
proxy-svar
conjugate-var
post-march-2020
scenario-analysis
var-in-numpyro
```
