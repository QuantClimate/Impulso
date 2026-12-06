# Testing for Stationarity and Cointegration

Before specifying a vector autoregression (VAR), decide whether to model levels
(raw values) or differences (period-to-period changes), and whether drifting
series share a long-run equilibrium worth preserving. Impulso provides three
standard frequentist pretests (ADF, KPSS, and Johansen) and a sequential
integration-order routine, reporting full tables so you can make that choice.

## Install the extra

These diagnostics depend on `statsmodels`, an optional dependency:

```
pip install "impulso[diagnostics]"
```

or with `uv`:

```
uv add "impulso[diagnostics]"
```

Calling any diagnostic function without `statsmodels` raises an `ImportError`
naming the `diagnostics` extra.

## Unit-root tests

A stationary series fluctuates around a stable mean with bounded variance,
whereas a unit-root series accumulates shocks permanently and drifts without
reverting. `adf_test` runs the Augmented Dickey-Fuller (ADF) test on each
column under the null hypothesis of a unit root, so a p-value below `alpha`
(default `0.05`) supports stationarity.

```python
from impulso import adf_test

result = adf_test(data)          # VARData, DataFrame, or Series
result.summary()                 # one row per variable
result.conclusions               # {"gdp": "non-stationary", ...}
```

`kpss_test` runs the Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test under the
reverse null of stationarity; rejecting it supports a unit root.

```python
from impulso import kpss_test

kpss_test(data).conclusions
```

The `conclusion` column accounts for the flipped null, reporting `"stationary"`
or `"non-stationary"` identically for both tests.

Run both tests together. ADF has low power against persistent stationary series
and often fails to reject a false unit root, while KPSS checks the opposite
null. Agreement gives clear evidence; when they disagree, see
[Stationarity pitfalls in climate data](climate-pitfalls.md).

### Deterministic terms

Specify the deterministic component allowed under stationarity: a constant
(`"c"`, default), a constant plus linear trend (`"ct"`), or no deterministic
term (`"n"`, `adf_test` only). The wrong choice tests the wrong hypothesis:

```python
adf_test(data, regression="ct")    # constant and linear trend
kpss_test(data, regression="ct")   # test trend stationarity
```

Testing a trending series with `regression="c"` almost always flags it as
non-stationary, because the regression cannot represent mean reversion around a
linear trend.

### KPSS p-values are bounded

`statsmodels` interpolates KPSS p-values from Table 1 of Kwiatkowski et al.
(1992) and clips them to `[0.01, 0.10]`.

First, `kpss_test` compares the statistic against the critical value for
`alpha`, because checking `pvalue < alpha` could never reject at `alpha=0.01`.
Both `kpss_test` and `integration_order` (which calls KPSS internally) restrict
`alpha` to the four tabulated levels `0.10`, `0.05`, `0.025`, and `0.01`;
`adf_test` computes unclipped p-values and accepts any `alpha` in `(0, 1)`.

Second, when the clip binds, `pvalue_bounded` is `True` and `pvalue` marks a
boundary (`0.01` or `0.10`) rather than an interpolated estimate:

```python
table = kpss_test(data).summary()
table.loc[table["pvalue_bounded"], ["statistic", "pvalue"]]
```

Impulso captures the `statsmodels` interpolation warning in `pvalue_bounded` to
keep notebooks clean while re-emitting all other warnings unchanged.

## Integration order

A series is integrated of order `d`, written I(d), if it becomes stationary
after `d` differences: stationary levels are I(0), and series stationary after
one difference are I(1). `integration_order` tests each variable in levels,
differences it repeatedly, and stops once ADF rejects a unit root (up to
`max_order`, default `2`).

```python
from impulso import integration_order

orders = integration_order(data, max_order=2)
orders.order        # {"gdp": 1, "rate": 1, "spread": 0}
orders.d_max        # 1: the highest order in the system
orders.inconclusive # variables where the answer is not clean
orders.summary()    # every test at every differencing level
```

- **Stopping rule and cross-check:** ADF controls when differencing stops; KPSS
  runs at each step and populates `joint_status` with `stationary` (ADF rejects
  only), `unit_root` (KPSS rejects only), `conflicting` (both reject), or
  `inconclusive` (neither rejects).
- **Deterministic terms:** `regression` applies only at `d = 0`. Because
  differencing removes a linear trend, every differenced step uses a constant
  (`"c"`).
- **Unsettled variables:** `inconclusive` lists variables still non-stationary
  at `max_order` or conflicting where the search stops. Inspect
  `orders.summary()` before using their recorded `order`.

Record `d_max` even when every series appears I(1); Toda-Yamamoto Granger
causality requires the system's maximum integration order.

## Cointegration rank

Two or more I(1) series are cointegrated when a linear combination of their
levels is stationary, sharing a long-run equilibrium. `johansen_test` estimates
the cointegration rank (the number of independent equilibria) via sequential
trace and maximum-eigenvalue tests.

```python
from impulso import select_lag_order, johansen_test

p = select_lag_order(data, max_lags=8).bic
result = johansen_test(data, det_order=0, k_ar_diff=p - 1)

result.rank             # rank by the trace statistic
result.rank_max_eigen   # rank by the maximum-eigenvalue statistic
result.summary()        # both sequences, statistic against critical value
```

Because `k_ar_diff` counts lagged differences rather than levels, pass `p - 1`
for a VAR(p) in levels. `det_order` selects the deterministic term: `-1` for
none, `0` for a constant (default), or `1` for a linear trend.

For `n` series, read the estimated rank as follows:

| Rank | Meaning |
| --- | --- |
| `0` | No cointegration; the series share no long-run equilibrium. |
| `1` to `n - 1` | Common stochastic trends; differencing every series discards those long-run relationships. |
| `n` | Full rank; the system is already stationary in levels. |

The trace and maximum-eigenvalue tests can disagree. By convention, `rank`
returns `rank_trace` because the trace test performs more reliably in small
samples; compare it against `rank_max_eigen` before acting.

Because Johansen uses tabulated critical values (MacKinnon, Haug, and Michelis,
1996) instead of p-values, `alpha` must be `0.10`, `0.05`, or `0.01`.

## Recording the result

Archive the full diagnostic tables rather than only the binary verdicts:

```python
adf = adf_test(data, regression="ct")
kpss = kpss_test(data, regression="ct")
orders = integration_order(data)
rank = johansen_test(data, k_ar_diff=p - 1)

diagnostics = {
    "adf": adf.summary(),
    "kpss": kpss.summary(),
    "integration_order": orders.summary(),
    "d_max": orders.d_max,
    "cointegration_rank": rank.summary(),
}
```

Readers need the pretests you ran, the significance level, the deterministic
terms, and every series where the tests disagreed.
