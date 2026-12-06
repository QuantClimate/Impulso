# ArviZ 0 and ArviZ 1 are bridged by one seam module, not by wrapping `idata`

ArviZ 1.0 removed `arviz.InferenceData` and made `xarray.DataTree` the container for grouped
inference output. PyMC 5 cannot import under ArviZ 1 and PyMC 6 requires it, so the two
libraries move as matched pairs. `pyproject.toml` therefore pins two dependency families by
Python marker:

| Python    | PyMC  | ArviZ | Container             |
| --------- | ----- | ----- | --------------------- |
| 3.11      | 5.x   | 0.x   | `arviz.InferenceData` |
| 3.12–3.14 | 6.x   | 1.x   | `xarray.DataTree`     |

Python 3.11 keeps the legacy family because PyMC 6 and ArviZ 1 both require Python 3.12+. Dropping 3.11 early
would cut off users for a container change they never asked for.

All version branching lives in `src/impulso/_arviz_compat.py`. Nothing else in the library may
test the installed ArviZ version; everything goes through the helpers it exports
(`make_idata`, `get_group_dataset`, `hdi_bounds`, `InferenceDataLike`, `ARVIZ_V1`).

Two boundaries are deliberate:

- **The outer container stays upstream-native.** `FittedVAR.idata`, `IdentifiedVAR.idata` and
  the result objects hold whatever the installed stack produces: `InferenceData` on 3.11,
  `DataTree` elsewhere. Users keep the full upstream API and upstream documentation applies
  unchanged. An Impulso wrapper would have to chase two moving APIs and would still leak
  whenever a user handed `idata` to ArviZ.
- **Everything inside sees `xarray.Dataset`.** Each group is normalised with
  `get_group_dataset` before it reaches an algorithm. `Prior`, `Sampler`,
  `IdentificationScheme`, `ErrorDistribution` and `VolatilityProcess` implementations keep
  receiving `xarray.Dataset` on both stacks, so third-party implementations of those protocols
  did not break when ArviZ 1 arrived.

## Consequences

- Code that mutates `idata` must follow the installed convention: `InferenceData.extend` on
  ArviZ 0, `DataTree.update` on ArviZ 1. They resolve a repeated group name in opposite
  directions (`extend` keeps the existing group by default; `update` lets the incoming one win).
- The tutorials and how-to guides target only the modern stack (ArviZ 1 APIs such as
  `plot_ppc_dist` and `hdi(..., prob=, dim=)`), and the docs CI jobs run on the default
  interpreter. Branching every notebook on the ArviZ version would make them unreadable. The
  API reference is built from the version-agnostic source docstrings, so it is correct on both
  stacks.
- The test suite covers both families (CI runs 3.11 and 3.12+), and tests that touch ArviZ
  directly branch on `ARVIZ_V1`.
- **Removal criterion:** when Python 3.11 support ends, the ArviZ 0 family goes with it. At that
  point delete `_arviz_compat.py`'s legacy branches, inline the helpers or keep them as thin
  `DataTree` utilities, and drop the `ARVIZ_V1` branches in the tests.
