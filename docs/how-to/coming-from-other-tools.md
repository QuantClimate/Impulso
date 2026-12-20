# Coming from BEAR Toolbox, R (`BVAR`/`vars`), or `statsmodels`

Macroeconomists, central-bank risk teams, and applied researchers often arrive at Impulso from MATLAB's ECB **BEAR Toolbox**, R's **`BVAR`** / **`vars`** / **`svars`**, or Python's **`statsmodels`**. This page maps familiar concepts and workflows onto Impulso's immutable pipeline:

```text
VARData / MixedFrequencyData -> VAR / ConjugateVAR / MixedFrequencyVAR -> FittedVAR -> IdentifiedVAR
```

## Quick concept map

| Task | MATLAB BEAR Toolbox | R (`BVAR` / `vars` / `svars`) | Python `statsmodels` | Impulso |
| --- | --- | --- | --- | --- |
| Validated input panel | Excel sheet + `data.xlsx` | `matrix` / `ts` / `data.frame` | `DataFrame` passed to `VAR(df)` | `VARData.from_df(df, endog=..., exog=...)` |
| Mixed-frequency / ragged edge | MF-BVAR module | `mfbvar` | — | `MixedFrequencyData` + `MixedFrequencyVAR` |
| Lag-order selection | Information criteria | `vars::VARselect()` | `model.select_order()` | `select_lag_order(data, max_lags=...)` |
| Unit-root & cointegration pretests | Pre-estimation checks | `urca::ur.df` / `ca.jo` | `adfuller` / `kpss` / `coint_johansen` | `adf_test`, `kpss_test`, `integration_order`, `johansen_test` |
| Conjugate Minnesota BVAR | Normal-Wishart (`prior=2`) | `BVAR::bvar()` (GLP 2015) | — | `ConjugateVAR(lags=p, prior=NIWPrior())` |
| Independent-Normal BVAR (MCMC) | Independent N-IW (`prior=3`) | Custom / Gibbs | — | `VAR(lags=p, prior=MinnesotaPrior())` (NUTS) |
| Stochastic volatility | Clark-style SV (`var_type=5`) | `bvarsv` / `stochvol` | — | `VAR(..., volatility=StochasticVolatility())` |
| Pandemic / regime volatility break | Lenza–Primiceri scaling | `BVAR` / custom | — | `ConjugateVAR(..., volatility=PandemicBreak(start=...))` |
| Heavy-tailed innovations | Student-$t$ SV / BVAR | Custom | — | `VAR(..., error_dist="student_t")` |
| Recursive identification | Cholesky (`IRFt=2`) | `vars::irf(..., ortho=TRUE)` | `results.irf(..., orth=True)` | `Cholesky(ordering=[...])` |
| Sign / zero-and-sign restrictions | `IRFt=4` (ARW) | `BVAR::irf(sign_restr=...)` | — | `SignRestriction` / `ZeroSignRestriction` |
| Long-run restrictions | Blanchard–Quah | `vars::BQ()` | — | `LongRunRestriction` |
| External-instrument SVAR | Proxy-SVAR (`IRFt=5`) | `svars::id.proxy()` | — | `ProxySVAR(instrument=...)` |
| Unconditional forecasts | Density forecasts | `predict(fit, horizon=h)` | `results.forecast()` | `fitted.forecast(steps=h)` |
| Conditional forecasts | Waggoner–Zha (`CF=1`) | `predict(fit, fcast_type=...)` | — | `fitted.conditional_forecast(steps=h, conditions=[...])` |
| Structural scenarios + plausibility | ADPRR scenarios (`CF=2`) | — | — | `identified.structural_scenario(...)` + `.plausibility()` |
| Historical decomposition | `HD=1` | `svars::hd()` | — | `identified.historical_decomposition()` |
| In-sample counterfactuals | Shock-path edits | Custom | — | `identified.counterfactual(shocks=[...])` |
| Exogenous dynamic multipliers | VARX multipliers | — | — | `fitted.dynamic_multiplier(horizon=h)` |
| Granger causality | Block exogeneity | `vars::causality()` | `results.test_causality()` | `fitted.granger_causality(...)` / `toda_yamamoto(...)` |

## Choosing the right estimator

Impulso separates the reduced-form estimator from everything downstream. All three estimators produce a `FittedVAR` (with `MixedFrequencyVAR` returning its subclass `FittedMixedFrequencyVAR`), so forecasting, identification, IRFs, FEVDs, historical decompositions, and scenarios use the same API:

- **Coming from `BVAR::bvar()` (Giannone, Lenza & Primiceri 2015) or BEAR Normal-Wishart:** start with `ConjugateVAR(lags=p, prior=NIWPrior())`. It runs in closed form (no PyMC compilation), selects Minnesota tightness $\lambda$ against the exact marginal likelihood, reports `fitted.evidence` for Bayes factors (`compare_evidence`), and supports deterministic volatility breaks (`PandemicBreak`). See [the conjugate VAR tutorial](../tutorials/conjugate-var.py).
- **Coming from `statsmodels` `VAR` or needing VARX / SV / Student-$t$:** use `VAR(lags=p, prior="minnesota")`. Unlike frequentist OLS, it regularises lag coefficients and carries full posterior uncertainty into forecasts and structural objects; it also accepts exogenous regressors (`exog`), `StochasticVolatility`, `StudentT` errors, and per-variable shrinkage (`own_lag_mean`, `InnovationScalePrior`).
- **Coming from mixed-frequency / nowcasting toolboxes (`mfbvar`, BEAR MF-BVAR):** use `MixedFrequencyData` and `MixedFrequencyVAR` for monthly/quarterly panels, sensor outages, and trailing ragged edges. See [the mixed-frequency tutorial](../tutorials/mixed-frequency-var.py).

## Side-by-side: `statsmodels` to Impulso

In `statsmodels`, frequentist estimation, forecasting, and Cholesky IRFs live on one `VARResults` object:

```python
# statsmodels (frequentist)
from statsmodels.tsa.api import VAR as SMVAR

res = SMVAR(df[["gdp", "inflation", "rate"]]).fit(4)
fc = res.forecast(res.endog[-4:], steps=8)
irf = res.irf(20).orth_irfs
```

In Impulso, data validation, reduced-form estimation, and structural identification are explicit, frozen stages:

```python
# Impulso (Bayesian, closed-form conjugate path)
from impulso import Cholesky, ConjugateVAR, NIWPrior, VARData

data = VARData.from_df(df, endog=["gdp", "inflation", "rate"])
fitted = ConjugateVAR(lags=4, prior=NIWPrior(), seed=42).fit(data)

forecast = fitted.forecast(steps=8, seed=42)
forecast.median()  # posterior median
forecast.hdi(0.89)  # 89% highest density interval

identified = fitted.set_identification_strategy(
    Cholesky(ordering=["gdp", "inflation", "rate"])
)
irf = identified.impulse_response(horizon=20)
irf.plot()
```

Switch `ConjugateVAR(lags=4, prior=NIWPrior())` to `VAR(lags=4, prior="minnesota")` to move from conjugate estimation to full NUTS MCMC with `exog`, `StochasticVolatility`, or `StudentT` errors without changing any downstream line.

## Side-by-side: BEAR / R `BVAR` structural workflows

- **External instruments (`ProxySVAR`):** pass the aligned instrument array directly to `ProxySVAR` — see [Oil supply news with an external instrument](../tutorials/proxy-svar.py).
- **Zero-and-sign restrictions (ARW 2018):** use `ZeroSignRestriction` rather than penalty-function approximations — see [Zero and sign restrictions](zero-sign-restrictions.md) and [Using sign restrictions](sign-restrictions.md).
- **Long-run restrictions (Blanchard–Quah):** use `LongRunRestriction` — see [Long-run restrictions](long-run-restrictions.md).
- **Conditional forecasts vs structural scenarios:** Impulso follows the Waggoner–Zha / Antolín-Díaz–Petrella–Rubio-Ramírez split. When *all* shocks may adjust, call `fitted.conditional_forecast(...)` (identification-free). When only a named subset of shocks may absorb the path — and you want the Leeper–Zha plausibility statistic $q_{\text{cal}}$ — call `identified.structural_scenario(..., adjusting=[...])`. See [Scenario analysis](../tutorials/scenario-analysis.py).
- **Heavy tails & crisis breaks:** instead of dropping crisis observations or hand-coding dummies, use `VAR(..., error_dist="student_t")` ([Heavy-tailed errors](heavy-tailed-errors.md)) or `ConjugateVAR(..., volatility=PandemicBreak(start=...))` ([Estimating a VAR after March 2020](../tutorials/post-march-2020.py)).

## Conventions and deliberate scope differences

A few differences trip up newcomers from MATLAB or R:

1. **Levels vs differences & cointegration:** Impulso does not implement a Vector Error Correction Model (VECM). Following the standard Bayesian practice (Sims, Stock & Watson), fit integrated or cointegrated series in levels under a Minnesota prior (which shrinks each own first lag toward a random walk by default). Use `adf_test`, `kpss_test`, `integration_order`, and `johansen_test` beforehand — see [Stationarity testing](stationarity-testing.md) and [Climate pitfalls](climate-pitfalls.md).
2. **Time-varying parameters & Primiceri correlations:** `StochasticVolatility` implements Clark-style per-variable log-volatility with a constant correlation factor. Full TVP-VARs (time-varying lag coefficients $B_t$) and Primiceri-style time-varying correlations are not currently shipped.
3. **Reduced-form vs structural placement:** quantities that do not depend on identification (`forecast`, `conditional_forecast`, `dynamic_multiplier`, `granger_causality`) live on `FittedVAR`; quantities that require structural shocks (`impulse_response`, `fevd`, `historical_decomposition`, `counterfactual`, `structural_scenario`) live on `IdentifiedVAR`.
4. **Posterior intervals:** Impulso reports **highest density intervals** (`.hdi(prob=0.89)` by default) from posterior draws rather than bootstrap confidence bands or asymptotic standard errors.
