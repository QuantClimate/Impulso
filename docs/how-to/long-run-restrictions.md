# Using Long-Run Restrictions

Long-run restrictions identify structural shocks through their cumulative effect across all horizons: each restriction specifies that a shock has zero permanent effect on a variable's level. Impulso implements the recursive Blanchard–Quah scheme.

## Define the restriction

Order the variables from most to least restricted in the long run, and name the shocks:

```python
from impulso.identification import LongRunRestriction

scheme = LongRunRestriction(
    ordering=["output_growth", "unemployment"],
    shock_names=["supply", "demand"],
)
```

That single zero states that a demand shock has no permanent effect on output's level. Shock $j$ has zero long-run effect on every variable ordered before it, so `ordering` encodes all $n(n - 1)/2$ restrictions of an $n$-variable VAR (1 restriction for 2 variables).

To declare zero restrictions directly, use `LongRunRestriction.from_zero_restrictions`. It infers both variable and shock orderings from the pattern (neither list needs sorting) and raises a `ValueError` if no recursive ordering exists:

```python
scheme = LongRunRestriction.from_zero_restrictions(
    restrictions={"output_growth": ["demand"]},
    var_names=["output_growth", "unemployment"],
    shock_names=["supply", "demand"],
)
```

:::{admonition} Difference variables whose levels you want to restrict
:class: warning
`LongRunRestriction` constrains the cumulative impulse response of each variable *as it enters the VAR*. Because summing growth rates recovers the level change, requiring zero permanent effect on output's level means entering output as a growth rate (such as first-differenced log output). Passing output in levels instead forces the sum of future level deviations to zero (or makes $C(1)$ singular under a unit root). Impulso cannot verify whether a series is differenced.
:::

## Apply to a fitted model

```python
identified = fitted.set_identification_strategy(scheme)
irf = identified.impulse_response(horizon=40)
```

`LongRunRestriction` builds the long-run multiplier from the posterior lag coefficients, which `set_identification_strategy()` supplies automatically. Regardless of `ordering`, the structural shock matrix keeps its rows in the data's variable order; only its columns follow `shock_names`.

## Read the diagnostics

Impulso evaluates identification for each posterior draw and attaches summary diagnostics to the shock matrix:

```python
P = identified.shock_matrix()
P.attrs["long_run_singular_draws"]      # draws where C(1) is undefined
P.attrs["long_run_explosive_draws"]     # draws with spectral radius > 1
P.attrs["long_run_condition_q95"]       # conditioning of I - sum_j A_j
P.attrs["long_run_spectral_radius_max"]
```

To inspect per-draw values directly:

```python
diagnostics = scheme.long_run_diagnostics(fitted.idata.posterior)
diagnostics["condition"]         # shape (chains, draws)
diagnostics["spectral_radius"]   # shape (chains, draws)
```

A companion spectral radius (the largest absolute eigenvalue of the VAR lag system) above 1 means the draw is explosive: its moving-average sum diverges, so no finite long-run effect exists. Impulso warns and keeps those draws, because posteriors on persistent series routinely put mass above 1 and dropping them would silently condition the posterior on stability.

## When draws are undefined

The long-run multiplier is $C(1) = (I - \sum_j A_j)^{-1}$, where $A_j$ is the lag-$j$ coefficient matrix. When $I - \sum_j A_j$ is nearly singular (its condition number exceeds `max_condition`, default `1e8`), the inverse is numerically unreliable and Impulso replaces those draws with `NaN`:

```python
scheme = LongRunRestriction(
    ordering=["output_growth", "unemployment"],
    shock_names=["supply", "demand"],
    on_undefined="nan",     # default; "raise" errors instead
    max_condition=1e8,      # condition number above which C(1) is refused
)
```

`NaN` draws propagate: impulse responses and forecast error variance decompositions (FEVDs) retain `NaN` instead of substituting zero, and highest-density intervals across mixed draws can evaluate to `NaN`. Scenario methods (`counterfactual` and `structural_scenario`) reject `NaN` draws. Set `on_undefined="raise"` to catch near-singular draws during identification.

## A climate example

Long-run restrictions apply equally to climate time series. Consider global-mean surface temperature (differenced into period-to-period changes) paired with an El Niño–Southern Oscillation (ENSO) index tracking equatorial Pacific variability:

```python
scheme = LongRunRestriction(
    ordering=["temperature_change", "enso_index"],
    shock_names=["forced", "internal"],
)
identified = fitted.set_identification_strategy(scheme)
```

This restriction states that internal climate variability (ENSO fluctuations) has zero permanent effect on global-mean temperature, whereas external radiative forcing (greenhouse gases or aerosols) may shift temperature permanently. That single assumption carries three commitments:

- Temperature must enter as a first difference (`temperature_change`) so a zero cumulative response implies zero permanent shift in temperature level.
- Two variables impose 1 long-run zero; adding a third variable imposes 3 zeros simultaneously ($n(n - 1)/2$), a stronger joint assumption.
- The zero is exact and permanent: if internal variability leaves any lasting shift in temperature, the scheme attributes that component to the forced shock.
