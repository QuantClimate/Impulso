# Combining Zero and Sign Restrictions

`ZeroSignRestriction` combines exact zeros on the impact matrix (contemporaneous responses) with sign restrictions on impulse responses. Use it when timing or physical lags rule out an immediate response while theory pins down only the sign of others.

## A worked example

Consider a three-variable annual system: temperature anomaly (departure from a baseline), economic activity, and emissions. Activity moves emissions within the year, and emissions drive warming over longer horizons, yet ocean thermal inertia keeps an activity shock from affecting contemporaneous temperature. That lag justifies a zero restriction on impact.

```python
from impulso.identification import ZeroSignRestriction

scheme = ZeroSignRestriction(
    shock_names=["climate", "activity", "emissions"],
    zero_restrictions={
        # An activity shock has no contemporaneous effect on temperature:
        # the physical lag between emissions and warming is far longer
        # than the sampling frequency.
        "temperature": ["activity"],
    },
    sign_restrictions={
        "temperature": {"climate": "+"},
        "activity":    {"climate": "-", "activity": "+"},
        "emissions":   {"activity": "+", "emissions": "+"},
    },
    random_seed=42,
)

identified = fitted.set_identification_strategy(scheme)
irf = identified.impulse_response(horizon=20)
```

## Specifying restrictions

- `shock_names`: sets the column order of the structural impact matrix. Naming fewer than $n$ shocks in an $n$-variable VAR labels the rest `unidentified_1`, `unidentified_2`, ...; because those unrestricted columns are identified only up to rotation, `fevd()` masks their forecast error variance shares.
- `zero_restrictions`: maps each variable to the shocks that leave it unchanged on impact (horizon 0 only); for cumulative long-run zeros, use `LongRunRestriction`.
- `sign_restrictions`: uses the same dictionary format as `SignRestriction` (variable → shock → `"+"` or `"-"`).
- `restriction_horizon=H`: enforces sign restrictions across horizons `0` to `H` (default `0`), while zeros stay at impact.

Assigning both a zero and a sign restriction to the same variable–shock pair contradicts horizon 0 and raises a `ValueError` on construction.

## Admissible zero counts

For an $n$-variable VAR, sort shocks by zero count descending, indexed $j = 1, \dots, n$. Shock $j$ may carry at most $n - j$ zeros. Exceeding that bound leaves no admissible orthogonal matrix, so `identify()` raises a `ValueError` before sampling. At the bound ($n - 1, n - 2, \dots, 0$), the zeros exactly identify the system and reproduce the Cholesky factor up to column signs.

## When draws fail

A draw fails when no candidate satisfies the sign restrictions within `n_rotations` attempts (default `1000`).

:::{admonition} Failed draws become NaN
:class: warning
`ZeroSignRestriction` fills failed draws with `NaN` and warns once with the count and fraction. Neither `ZeroSignRestriction` nor `SignRestriction` (which delegates to it) falls back to the unrotated Cholesky factor, which would silently violate the identifying restrictions.

`NaN` draws propagate into impulse-response and variance-decomposition summaries, and scenario methods reject them. Act on any appreciable failure fraction: raise `n_rotations`, relax the sign restrictions, or set `on_failure="raise"` to halt at the first failure.
:::

## Tuning

- Each shock column's sign is drawn at random, so restricting $k$ shocks accepts roughly 1 in $2^k$ candidates from sign flips alone. Set `n_rotations` well above $2^k$.
- Inspect identification diagnostics on the shock matrix:

  ```python
  attrs = identified.shock_matrix().attrs
  attrs["zero_sign_acceptance_rate"]     # fraction of draws identified
  attrs["zero_sign_mean_attempts"]       # candidates drawn per draw
  attrs["zero_sign_max_zero_violation"]  # largest |zero cell|, expect ~1e-14
  ```

- Set `random_seed` for reproducible rotations.
- Naming a shock without a sign restriction leaves its column sign unidentified, so posterior summaries mix both directions; Impulso warns at construction.

:::{admonition} Draws are unweighted
:class: note
Impulso keeps accepted draws without importance weights for the volume element of the zero-restricted manifold. Under set identification (multiple admissible rotations), the draws therefore differ from the uniform-conditional prior of Arias, Rubio-Ramírez, and Waggoner (2018). See [the identification explanation](../explanation/identification.md) for the regimes affected.
:::
