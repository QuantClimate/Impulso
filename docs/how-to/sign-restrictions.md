# Using Sign Restrictions

Sign restrictions identify structural shocks by constraining the sign of impact responses rather than imposing a recursive Cholesky ordering. For each posterior draw, `SignRestriction` tests random orthogonal rotations of the residual covariance factor and keeps the first match.

## Define restrictions

Map each variable to its impact signs by shock:

```python
from impulso.identification import SignRestriction

scheme = SignRestriction(
    restrictions={
        "gdp":       {"supply": "+", "demand": "+"},
        "inflation": {"supply": "-", "demand": "+"},
    },
    n_rotations=1000,
    random_seed=42,
)
```

- `"+"`: the variable rises on impact.
- `"-"`: the variable falls on impact.
- Omitted pairs remain unrestricted.

## Apply to a fitted model

```python
identified = fitted.set_identification_strategy(scheme)
irf = identified.impulse_response(horizon=20)
```

:::{admonition} Practical tuning advice
:class: tip
- Tighter restrictions lower the rotation acceptance rate; if draws fail to identify, relax the least certain signs.
- Raise `n_rotations` (default `1000`) when draws exhaust the budget; failed draws become `NaN`, and a warning reports their count and fraction.
- Set `random_seed` for reproducible rotations.
:::
