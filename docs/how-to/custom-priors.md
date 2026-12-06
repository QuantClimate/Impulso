# Writing a Custom Prior

Impulso uses Python's `typing.Protocol` for custom lag-coefficient priors. Any class
implementing `Prior` works without subclassing.

## The Prior protocol

```python
import numpy as np
from impulso.protocols import Prior


class MyPrior:
    def build_priors(self, n_vars: int, n_lags: int, *, sigma: np.ndarray) -> dict: ...
```

`build_priors` returns a dict mapping `"B_mu"` and `"B_sigma"` to `(n_vars, n_vars * n_lags)`
NumPy arrays, setting independent Normal priors on the lag-coefficient matrix `B`. Rows index
equations; columns run lag-major (lag 1 across all variables, then lag 2, up to `n_lags`):

- **`B_mu`:** prior means.
- **`B_sigma`:** prior standard deviations.

`sigma` is a required keyword-only `(n_vars,)` array. `VAR.fit` computes it once via
`impulso.ar1_residual_sd(data.endog)` (the AR(1) residual standard deviation of each series)
and passes it to `build_priors`. `MinnesotaPrior` scales cross-lag standard deviations by
`sigma[i] / sigma[j]` ([The Minnesota Prior](../explanation/minnesota-prior.md#scope-and-caveats)).
Scale-free priors must still accept `sigma` and may ignore it, as `FlatPrior` does below.

## Example: Flat prior

```python
import numpy as np


class FlatPrior:
    def build_priors(self, n_vars: int, n_lags: int, *, sigma: np.ndarray) -> dict:
        n_coeffs = n_vars * n_lags
        return {
            "B_mu": np.zeros((n_vars, n_coeffs)),
            "B_sigma": np.ones((n_vars, n_coeffs)) * 10.0,
        }
```

## Using your custom prior

```python
from impulso import VAR

spec = VAR(lags=2, prior=FlatPrior())
fitted = spec.fit(data)
```
