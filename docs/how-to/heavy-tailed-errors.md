# Heavy-Tailed Observation Errors

Macroeconomic and climate series contain extreme observations that a Gaussian VAR handles
poorly: 2020Q2, the 2008 financial crisis, a currency devaluation, or a data revision. Under
Gaussian errors, one outlier distorts coefficient estimates and inflates the innovation
covariance across the sample. Multivariate Student-t errors carry heavier tails, downweighting
isolated extreme dates inside the likelihood without manual dummy variables.

## When to use heavy-tailed errors

- Gaussian residuals show isolated spikes rather than a uniformly wide spread.
- You want outlier protection without choosing dummy dates by hand.
- The estimated innovation covariance looks implausibly wide relative to typical dates.

When volatility *drifts* across regimes (quiet decades followed by turbulent ones), use
stochastic volatility (`volatility="sv"`) instead. Impulso does not combine both mechanisms (see
[Limitations](#limitations)).

## Fitting

The string shorthand infers the Student-t degrees of freedom (`nu`, governing tail heaviness)
from the data:

```python
from impulso import VAR

fitted = VAR(lags=4, error_dist="student_t").fit(data)
```

On short samples, where the data weakly identify `nu`, fix the degrees of freedom explicitly:

```python
from impulso import VAR, StudentT

fitted = VAR(lags=4, error_dist=StudentT(nu=5.0)).fit(data)
```

`nu` must exceed 2: at or below 2, the Student-t variance is infinite, leaving forecast bands,
variance decompositions, and the innovation covariance undefined. Values of 4–6 downweight
outliers strongly; above 30, the distribution approximates a Gaussian.

## Reading the posterior for nu

Both inferred and fixed specifications store the degrees of freedom as `nu` in the posterior, so
one summary call reads either:

```python
import arviz as az

az.summary(fitted.idata, var_names=["nu"])
```

Under inference, Impulso places a shifted Gamma prior (`nu_excess ~ Gamma(2, 0.1)`) on the
excess degrees of freedom and sets `nu = 2 + nu_excess`. Zero prior density at `nu = 2` keeps
the sampler away from the infinite-variance boundary. A posterior median below 10 indicates
heavy tails; a median near the default prior mean of 22 shows weak tail identification,
favouring a fixed `nu`.

:::{admonition} If you see divergences
:class: tip
`nu` and the innovation scale trade off, creating difficult posterior geometry on short samples.
Raise `target_accept` to 0.9 in `NUTSSampler`, or fix `nu`.
:::

## What changes, and what does not

Under Student-t errors, `Ω = L Lᵀ` is the **scale** matrix; the innovation covariance is
`nu / (nu − 2) · Ω`. This distinction propagates across downstream methods:

| Quantity | Effect |
| --- | --- |
| `fitted.sigma()` | Returns Ω, the scale matrix rather than the covariance |
| `fitted.innovation_covariance()` | Returns `nu/(nu−2)·Ω`, the innovation covariance |
| `fitted.forecast()` | Draws Student-t innovations, producing heavier tails at the same interquartile width |
| `identified.impulse_response()` | A unit shock equals one scale unit, or `sqrt((nu−2)/nu)` unconditional standard deviations |
| `identified.fevd()` | Unchanged: variance shares are ratios, so the scale factor cancels |
| `identified.historical_decomposition()` | Unchanged: inverting and re-propagating realised shocks cancels the scale factor |
| `identified.counterfactual()` | Unchanged for zeroed shocks; non-zero `ShockPath` edits are in scale units |
| `fitted.conditional_forecast()` | Raises `NotImplementedError` |
| `identified.structural_scenario()` | Raises `NotImplementedError` |

To restore the one-standard-deviation shock convention for impulse responses, multiply by
`sqrt(nu/(nu−2))`:

```python
import numpy as np

nu = fitted.idata.posterior["nu"].values          # (chain, draw)
irf = identified.impulse_response(horizon=20)
factor = np.sqrt(nu / (nu - 2.0))[:, :, None, None, None]
sd_units = irf.idata.posterior_predictive["irf"].values * factor
```

## Comparing against a Gaussian fit

Both fits store pointwise log-likelihoods for direct comparison via `az.compare`:

```python
import arviz as az

from impulso import VAR, NUTSSampler

sampler = NUTSSampler(nuts_sampler="pymc")
gaussian = VAR(lags=4).fit(data, sampler=sampler)
student = VAR(lags=4, error_dist="student_t").fit(data, sampler=sampler)

az.compare({"gaussian": gaussian.idata, "student_t": student.idata})
```

:::{admonition} Sampler backend
:class: note
Model comparison requires `nuts_sampler="pymc"`. The nutpie backend ignores `idata_kwargs`,
omitting the `log_likelihood` group `az.compare` reads. This limitation affects all nutpie fits
in Impulso.
:::

(limitations)=
## Limitations

Impulso rejects two combinations explicitly rather than returning silent approximations.

### Stochastic volatility

`VAR(volatility="sv", error_dist="student_t")` raises at construction. Because `nu` and the
log-volatility innovation variance both absorb outliers, they are weakly identified jointly and
hinder No-U-Turn Sampler (NUTS) mixing. Use stochastic volatility with Gaussian errors for
drifting volatility, and constant volatility with Student-t errors for isolated outliers.

### Conditional forecasts and structural scenarios

Both `conditional_forecast()` and `structural_scenario()` raise `NotImplementedError` under
Student-t errors. The Waggoner–Zha constrained draw and the Antolín-Díaz, Petrella, and
Rubio-Ramírez (ADPRR) scenario partition rely on Gaussian conditional laws, and the plausibility
test uses a Gaussian `χ²` reference. Conditioning a multivariate Student-t distribution updates
its degrees of freedom, inflates its scale by the Mahalanobis distance, and changes the
plausibility reference to an F (Hotelling) distribution. Raising an error prevents silent
Gaussian approximations. Unconditional `forecast()` and in-sample `counterfactual()` work under
Student-t errors.

See ADR-0007 for the derivation of which quantities change and which stay invariant.
