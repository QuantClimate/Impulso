# Stationarity Pitfalls in Climate Data

The unit-root tests in [Testing for stationarity and
cointegration](stationarity-testing.md) assume seasonally adjusted macroeconomic series with a
constant or linear trend. Climate records violate those assumptions simultaneously.

## Why climate series stress the tests

Four properties of climate records push the Augmented Dickey-Fuller (ADF) and
Kwiatkowski-Phillips-Schmidt-Shin (KPSS) tests into low-power or distorted regimes. Treat
`conflicting` and `inconclusive` verdicts in `joint_status` as routine, and inspect the full
test tables.

### Strong deterministic trends

Anthropogenic warming imparts a steep upward slope. With only a constant (`regression="c"`), ADF
cannot separate a deterministic trend plus mean-reverting noise from a stochastic random walk,
so it reports a unit root in both cases.

### Low power against persistent alternatives

Ocean heat content, soil moisture, and multi-decadal oscillation indices are strongly persistent
without necessarily carrying a unit root. For a stationary first-order autoregressive process,
AR(1), with coefficient 0.95, ADF fails to reject a unit root more often than it rejects across
realistic climate record lengths.

### Structural breaks

Volcanic eruptions, observing-system transitions, and instrument upgrades inject abrupt level or
variance shifts. A single level shift makes a stationary series look non-stationary to KPSS
while ADF still rejects a unit root, yielding a `conflicting` verdict.

### Long memory

Climate series with slowly decaying autocorrelations often behave like fractionally integrated
processes rather than stationary I(0) or first-difference stationary I(1) processes. ADF and
KPSS cannot report fractional integration; they answer only the binary question asked.

## Trend stationarity versus difference stationarity

An upward-sloping series can be trend stationary (deterministic trend plus stationary noise) or
difference stationary (stochastic trend, with or without drift). Unit-root tests distinguish
these cases poorly, yet the choice changes what a fitted VAR measures.

Test both specifications with a linear trend before deciding:

```python
from impulso import adf_test, kpss_test

adf_test(data, regression="ct")     # allow a deterministic trend
kpss_test(data, regression="ct")    # test stationarity around that trend
```

Three non-equivalent modelling routes follow:

1. **Fit in levels:** Appropriate for a deterministic trend. The VAR models the trending series
   directly; impulse responses trace the *level* and need not decay to zero.
2. **Difference the series:** Appropriate for a stochastic trend. Impulse responses trace the
   *growth rate* and decay to zero, changing the estimand and scientific question.
3. **Keep levels with an exogenous trend:** `VARData` accepts `exog`, letting a deterministic
   time trend or forcing series enter directly while the endogenous block models internal
   dynamics.

Because external radiative forcing drives anthropogenic warming rather than an accumulation of
random shocks, physical reasoning favours a trend-stationary or exogenous-forcing specification
over differencing. Base the specification on physical theory alongside the test statistics, and
document the choice.

## Anomalies do not make a series stationary

Converting a climate series to anomalies (subtracting a fixed climatological mean for each
calendar month) removes *seasonal* unit roots while leaving the zero-frequency trend intact: a
fixed monthly baseline shifts each month's level without differencing consecutive dates.
Deseasonalised Mauna Loa atmospheric carbon dioxide illustrates the effect: the annual sawtooth
disappears, while the upward I(1) trajectory remains.

Run `integration_order` on the anomaly series before fitting:

```python
from impulso import integration_order

integration_order(anomalies, max_order=2).summary()
```

## Spurious regression

Two independent upward-trending series appear strongly correlated. Regressing one on the other
yields a large slope, high goodness-of-fit, and integrated residuals despite zero causal link.

A VAR fitted in levels on integrated series inherits this risk: estimated coefficients can
reflect shared drift rather than a transmission channel, invalidating frequentist hypothesis
tests. Checking integration order first and cointegration rank second separates a long-run
equilibrium from coincident drift.

## Cointegration and what to do about it

When two non-stationary series share a common stochastic trend, a linear combination of them is
stationary and the pair is **cointegrated**. Cumulative carbon dioxide emissions and global mean
surface temperature form the classic example, linked by a near-linear warming response. Test for
cointegration with the Johansen procedure:

```python
from impulso import select_lag_order, johansen_test

p = select_lag_order(data, max_lags=8).bic
result = johansen_test(data, det_order=0, k_ar_diff=p - 1)
result.rank
```

A cointegration rank of 1 or higher warns against differencing every variable: because the
long-run equilibrium lives in the levels, differencing discards the relationship of interest.
The textbook alternative is a vector error-correction model (VECM), which Impulso does not
implement. Two options remain:

### Fit the VAR in levels

Under the standard Bayesian approach (Sims, Stock, and Watson), a VAR in levels stays consistent
whether or not the series are cointegrated, neither imposing nor discarding cointegrating
relationships. Classical objections target frequentist hypothesis tests on individual
coefficients rather than Bayesian posterior inference. The Minnesota prior shrinks each equation
towards a random walk, matching integrated data by default.

### Difference for short-run dynamics

Differencing suits questions focused on short-run growth-rate dynamics rather than long-run
equilibria. State explicitly that differencing discards any long-run levels relationship so
readers interpret the impulse responses as growth-rate dynamics.

## What to record

Pretests belong to the model specification; record them alongside the lag order:

- **Full summary tables:** Archive `adf.summary()`, `kpss.summary()`,
  `integration_order(...).summary()`, and `johansen_test(...).summary()` alongside any verdict
  strings.
- **Conflicting verdicts:** Record every variable where ADF and KPSS disagreed
  (`IntegrationOrderResult.inconclusive`) and the modelling decision taken.
- **Significance level and deterministic terms:** Record `alpha` and `regression`; without them,
  stationarity verdicts are irreproducible.
- **Maximum integration order (`d_max`):** Carry forward the system's highest integration order
  for lag-augmented Granger causality tests. See [Granger causality and
  Toda-Yamamoto](granger-causality.md) for how `d_max` enters the test and why it stops when
  `inconclusive` is non-empty.
- **Cointegration rank and lag specification:** Record `result.rank` with `k_ar_diff` and
  `det_order`, because the estimated rank depends on both.
