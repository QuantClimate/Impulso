# Granger Causality and Toda-Yamamoto

Granger causality asks whether past values of one variable improve forecasts of
another beyond its own history. Impulso estimates the posterior magnitude of
those lag coefficients rather than running a binary hypothesis test, and omits
a probability of exact non-causality (see [Why there is no probability of no
causality](#why-there-is-no-probability-of-no-causality)).

## Query a fitted model

Call `granger_causality` on `FittedVAR` (the reduced-form posterior, before
structural identification) to read the lag coefficients directly:

```python
from impulso import VAR, VARData

data = VARData.from_df(df, endog=["co2", "temperature"])
fitted = VAR(lags=2).fit(data)

result = fitted.granger_causality("co2", "temperature")
result.summary()
```

The `(cause, effect)` pair is ordered: `granger_causality("co2", "temperature")`
evaluates carbon dioxide lags in the temperature equation, whereas swapping
them tests the opposite direction and yields an independent result.

## Read the summary

```
       median  hdi_lower  hdi_upper
term
L1       0.31       0.18       0.44
L2      -0.06      -0.19       0.07
norm     0.32       0.20       0.45
```

The summary table lists one row per tested lag (`L1`, `L2`, ...) followed by
the joint `norm` row. Impulso evaluates the Euclidean norm
`‖b‖ = sqrt(sum_k b_k²)` on each posterior draw, so `norm` summarises the joint
strength of the whole lag block (which differs from the norm of the per-lag
medians). `hdi_lower` and `hdi_upper` bound the narrowest interval containing
89% of the posterior mass (the highest-density interval, HDI); pass
`summary(prob=0.95)` for a different mass.

Inspect the per-lag rows alongside `norm`: a large positive first lag offset by
a negative second lag can match the norm of two moderate positive lags while
implying different dynamics.

By default, Impulso standardises draws by `sd(cause) / sd(effect)` (the sample
standard deviations in the estimation data), reporting standard deviations of
the effect per standard deviation of the cause. `result.scale` stores this
multiplier; pass `standardize=False` for raw coefficient units.

## Put a number on "practically zero"

Supply a region of practical equivalence (ROPE, the magnitude below which an
effect is negligible) to add `p_rope` as an attribute and on the `norm` row of
`summary()`:

```python
result = fitted.granger_causality("co2", "temperature", rope=0.05)
result.p_rope        # P(||b|| < 0.05 | data)
```

Impulso sets no default for `rope`, because domain judgement determines what
counts as negligible. In standardised units, `rope=0.05` treats any joint
lag-block norm below 0.05 standard deviations of the effect per standard
deviation of the cause as practically zero. Report `rope` beside `p_rope`.

## Why there is no probability of no causality

Under Impulso's priors, the posterior probability of exact non-causality,
`P(b = 0 | data)`, is identically zero regardless of the data. Every VAR
coefficient carries a continuous prior: Normal under `MinnesotaPrior` and
Normal-Inverse-Wishart under `NIWPrior`. Because a continuous distribution
assigns probability zero to any point, `P(b = 0) = 0` holds a priori, and
Bayes' rule cannot lift a zero prior probability above zero. A non-zero
posterior probability of exact non-causality requires a prior with discrete
point mass at zero (such as a spike-and-slab or edge-inclusion prior).

`p_rope` reframes the question in practical terms: what is the posterior
probability that the joint effect falls below your threshold? Because that
probability depends on the threshold, report `p_rope` alongside `rope`.

## Toda-Yamamoto for integrated systems

Standard Granger inference assumes stationary series. For integrated series
(drifting with unit roots, such as I(1) variables), standard large-sample
distributions fail; differencing every series avoids that failure, yet shifts
the question to growth rates and discards cointegrating long-run
relationships.

Toda and Yamamoto (1995) preserve the levels specification by fitting `p + d`
lags, where `p` is the target lag order and `d` is the maximum integration
order in the system, and testing only the first `p` lags. The `d` extra lags
sit outside the test block, absorbing unit-root non-stationarity and restoring
standard large-sample behaviour.

```python
from impulso import toda_yamamoto

result = toda_yamamoto(data, "co2", "temperature", lags=2, rope=0.05)

result.n_lags_tested       # 2: what the answer is about
result.n_lags_fitted       # 3: what was estimated
result.augmentation        # 1
result.augmentation_source # "integration_order"
result.integration_order_result.summary()
```

`result` stores `n_lags_tested` and `n_lags_fitted` separately, and `summary()`
reports only the first `n_lags_tested` lags. By default, `toda_yamamoto`
obtains `d` from `integration_order`, which requires the `diagnostics` extra
(`pip install "impulso[diagnostics]"`).

### When diagnostics are inconclusive

`integration_order` adds a variable to `inconclusive` if it stays
non-stationary at `max_order` or if the Augmented Dickey-Fuller (ADF) and
Kwiatkowski-Phillips-Schmidt-Shin (KPSS) tests conflict where differencing
stops. In either case, `d_max` is only a lower bound on the true integration
order, and an under-augmented Toda-Yamamoto fit is invalid.

When `inconclusive` is non-empty, `toda_yamamoto` raises a `ValueError` naming
the unsettled variables. Inspect the full table, choose an augmentation order,
and pass `d` explicitly:

```python
from impulso import integration_order

integration_order(data).summary()          # look at every level, per variable
toda_yamamoto(data, "co2", "temperature", lags=2, d=2)
```

Supplying `d` bypasses `integration_order` (recording
`augmentation_source="user"`) and runs without `statsmodels`. Passing `d=0`
runs an unaugmented levels fit, matching what diagnostics return for a
stationary system.

If you have already run `integration_order`, pass its result directly to avoid
repeating the pretests:

```python
diagnostics = integration_order(data)
toda_yamamoto(data, "co2", "temperature", lags=2, integration_order_result=diagnostics)
```

### The manual route

`toda_yamamoto` fits `ConjugateVAR` with an `NIWPrior`, drawing posterior
samples in closed form so the extra `d` lags stay fast. Because that analytical
estimator omits exogenous regressors, NUTS Markov chain Monte Carlo (MCMC)
sampling, and stochastic volatility, run the three steps manually when you need
those features:

```python
from impulso import VAR, integration_order

d = integration_order(data).d_max          # check .inconclusive first
fitted = VAR(lags=2 + d).fit(data)
fitted.granger_causality("co2", "temperature", test_lags=2)
```

Setting `test_lags=2` fits `2 + d` lags while evaluating only the first 2,
recording the `d` held-back lags in `result.augmentation` with
`augmentation_source="user"`.

## A worked example and its limits

Consider two annual series in levels: deseasonalised atmospheric carbon dioxide
from Mauna Loa and global mean surface temperature.

```python
from impulso import VARData, integration_order, toda_yamamoto

data = VARData.from_df(climate_df, endog=["co2", "temperature"])
integration_order(data).summary()          # both I(1), typically

forward = toda_yamamoto(data, "co2", "temperature", lags=2, rope=0.05)
reverse = toda_yamamoto(data, "temperature", "co2", lags=2, rope=0.05)

forward.median(), forward.p_rope
reverse.median(), reverse.p_rope
```

Suppose the forward direction returns a large norm with `p_rope` near zero,
while the reverse returns a small norm. That result supports one narrow claim:
*past carbon dioxide improves predictions of temperature beyond temperature's
own past, within this two-variable system and lag structure.* Four limits bar
stronger causal conclusions.

### Predictive precedence versus intervention

Granger causality compares forecasting information sets, estimating predictive
precedence rather than the effect of an external intervention. To evaluate how
temperature responds to a counterfactual emissions path, impose a structural
identification scheme and call `IdentifiedVAR.counterfactual` or
`IdentifiedVAR.structural_scenario`.

### Omitted forcings

A two-variable system excludes other climate forcings (external drivers of
Earth's energy balance) and modes of variability, including solar variability,
volcanic and anthropogenic aerosols, and the El Niño–Southern Oscillation
(ENSO). An omitted driver correlated with industrial-era trends can induce
spurious Granger causality between the included variables or mask a real link.

### Bidirectional physical coupling

Carbon dioxide warms surface temperature through radiative forcing, while
warming feeds back on atmospheric carbon dioxide through ocean solubility,
ecosystem respiration, and the terrestrial carbon sink. A larger norm in one
direction reflects how those processes project onto the sampling frequency and
lag order, without ruling out the reverse physical mechanism.

### Temporal aggregation

Annual averaging and the natural smoothing of ice-core and other palaeoclimate
proxy records compress the timescales a VAR can resolve. Any coupling operating
within one year is invisible in annual data, and smoothing can shift apparent
lead-lag relationships across periods.

Because Toda-Yamamoto depends on an integration order, every unit-root caveat
for climate series applies here; see
[Stationarity pitfalls in climate data](climate-pitfalls.md).

## What to record

- **Ordered pair and direction:** Report `cause` and `effect` explicitly,
  listing both directions separately if you test both.
- **ROPE threshold:** Report `rope` alongside every `p_rope`, because the
  probability is defined relative to that threshold.
- **Tested and fitted lag orders:** Record both `n_lags_tested` and
  `n_lags_fitted`, since lag augmentation sets them apart.
- **Augmentation provenance:** Record `augmentation_source`, plus the full
  `integration_order` table whenever diagnostics set `d`.
- **Units and scale:** State whether draws are standardised and report `scale`.
  Because Toda-Yamamoto fits in levels, sample standard deviations carry each
  series' trend, so standardised magnitudes compare best within one fitted
  model.
