# Choosing Lag Order

A vector autoregression of order $p$, or VAR($p$), predicts each series from $p$ past
periods of all endogenous series. Pass $p$ directly or select it by information criterion.

## Fixed lag order

Pass a positive integer for a fixed lag order:

```python
from impulso import VAR

spec = VAR(lags=4, prior="minnesota")
```

## Automatic selection via information criteria

Pass `"aic"` (Akaike), `"bic"` (Bayesian), or `"hq"` (Hannan–Quinn) to minimise that
criterion via ordinary least squares (OLS). Impulso evaluates lags 1 to `max_lags`
(default 12) on the same last `T - max_lags` rows so scores remain comparable:

```python
spec = VAR(lags="bic", prior="minnesota")
```

Set `max_lags` to bound the search (valid only when `lags` is a criterion string):

```python
spec = VAR(lags="aic", max_lags=12, prior="minnesota")
```

## Inspecting the criteria table

Call `select_lag_order` directly to inspect all three criteria before fitting:

```python
from impulso import select_lag_order

ic = select_lag_order(data, max_lags=8)
print(f"AIC selects {ic.aic} lags, BIC selects {ic.bic} lags")
ic.summary()  # Returns a DataFrame with all criteria by lag
```
