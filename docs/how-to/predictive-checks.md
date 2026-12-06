# Prior and Posterior Predictive Checks

Predictive checks test whether a model simulates data resembling the observed sample. Impulso
exposes them at two pipeline stages: `VAR.prior_predictive` before fitting and
`FittedVAR.posterior_predictive` after. Both return an InferenceData-schema container (an
`xarray.DataTree`), so `az.plot_ppc_dist` and other ArviZ diagnostics work directly.

## Checking the prior before you fit

`VAR.prior_predictive` builds the exact PyMC graph `fit` samples and draws from it via
`pymc.sample_prior_predictive`:

```python
import arviz as az
from impulso import VAR

spec = VAR(lags=4, prior="minnesota")
prior = spec.prior_predictive(data, draws=500, random_seed=0)

az.plot_ppc_dist(prior, group="prior_predictive", num_samples=50, visuals={"observed_dist": {}})
```

The returned container holds three groups: `prior` (every latent parameter, including
`prior.prior["B"]` for the lag coefficients), `prior_predictive` (simulated `obs`), and
`observed_data`.

If the prior band misses the data, the prior conflicts with the likelihood. If it spans orders
of magnitude beyond the data, the prior is overly diffuse and slows sampling.

Summarise prior predictive draws with quantiles, because the default HalfCauchy scale prior has
no finite moments and leaves the prior predictive mean and variance undefined.

```python
import numpy as np

draws = prior.prior_predictive["obs"].values[0]   # (draws, time, var)
lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)

observed = prior.observed_data["obs"].values      # already lag-trimmed
covered = ((observed >= lower) & (observed <= upper)).mean()
```

:::{note}
`pymc.sample_prior_predictive` returns a single chain, so `obs` has shape
`(1, draws, T - lags, n_vars)`.
:::

:::{note}
With `volatility="sv"`, Impulso seeds per-variable log-volatility priors from ordinary least
squares (OLS) residuals of `data`, making their scale mildly data-informed. The
constant-volatility prior uses fixed hyperparameters.
:::

## Checking the fit afterwards

`FittedVAR.posterior_predictive` replicates the estimation sample from the posterior:

```python
fitted = spec.fit(data)
ppc = fitted.posterior_predictive(seed=0)

az.plot_ppc_dist(ppc, num_samples=100)
```

Each replicate is **one-step-ahead conditioned on the observed lags**:

$$
y^{rep}_t = c + B x^{obs}_t + B_{exog} z_t + L_t \varepsilon_t, \qquad \varepsilon_t \sim N(0, I)
$$

This one-step conditional distribution is what `az.plot_ppc_dist` expects. To simulate paths
forward from initial conditions by iterating predictions, call `fitted.forecast(steps=...)`.

Because the volatility process supplies the lower-triangular factor `L_t`, replicate spread
varies over `t` under `volatility="sv"`.

### Coverage

Check calibration by computing the fraction of observations inside the 95% predictive band:

```python
import numpy as np

draws = ppc.posterior_predictive["obs"].values          # (chain, draw, time, var)
flat = draws.reshape(-1, *draws.shape[2:])              # (chain*draw, time, var)
lower, upper = np.quantile(flat, [0.025, 0.975], axis=0)

observed = ppc.observed_data["obs"].values
coverage = ((observed >= lower) & (observed <= upper)).mean()
print(f"95% band covers {coverage:.1%} of observations")
```

Coverage well below 95% signals overconfidence; coverage well above 95% signals overdispersion.

### Mean mode for residual diagnostics

`simulate_innovations=False` drops the innovation term and returns the conditional mean per
posterior draw; subtracting it from the data gives the reduced-form residuals:

```python
fit_only = fitted.posterior_predictive(simulate_innovations=False)

residuals = fit_only.observed_data["obs"].values - fit_only.posterior_predictive["obs"].values
```

Mean mode is deterministic: `seed` has no effect, and repeated calls match exactly.

## Attaching the result to the fit

`posterior_predictive` leaves `fitted.idata` untouched and returns a new container. Attach it
to `fitted.idata` to keep one container for downstream ArviZ diagnostics:

```python
fitted.idata.update(ppc)
az.plot_ppc_dist(fitted.idata)
```

`DataTree.update` lets the incoming groups win: if `fitted.idata` already holds a group of the same name (such as `observed_data`), the copy from `ppc` replaces it.

:::{admonition} Memory
:class: warning
The replicate array is dense, holding `chains × draws × T × n_vars` float64 values (19.2 MB for
4 chains, 1,000 draws, 200 dates, and 3 variables) and scaling linearly in each dimension. Thin
the posterior first if memory is tight.
:::

## Which method for which question

| Question | Method |
| --- | --- |
| Is my prior plausible before I see the data? | `VAR.prior_predictive(data)` |
| Can the fitted model reproduce the estimation sample? | `FittedVAR.posterior_predictive()` |
| What happens after the sample ends? | `FittedVAR.forecast(steps=...)` |
| What happens if a variable follows a pinned path? | `FittedVAR.conditional_forecast(...)` |
