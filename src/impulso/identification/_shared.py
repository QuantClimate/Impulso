"""Helpers shared across identification schemes."""

import numpy as np


def pad_shock_coords(shock_names: list[str], n_vars: int) -> list[str]:
    """Build shock coordinate labels for the structural shock matrix.

    Named shocks occupy their column positions; remaining columns
    are labeled 'unidentified_1', 'unidentified_2', etc.
    """
    if len(shock_names) == n_vars:
        return shock_names
    return shock_names + [f"unidentified_{i}" for i in range(1, n_vars - len(shock_names) + 1)]


def validate_ordering(ordering: list[str]) -> None:
    """Reject an empty causal ordering or one with duplicate names.

    Raises:
        ValueError: If `ordering` is empty or repeats a name.
    """
    if not ordering:
        raise ValueError("ordering must name at least one variable")
    if len(set(ordering)) != len(ordering):
        raise ValueError(f"ordering contains duplicate variable names: {ordering}")


def ordering_permutation(ordering: list[str], var_names: list[str]) -> np.ndarray:
    """Positions of `ordering` within `var_names`, requiring an exact cover.

    Raises:
        ValueError: If `ordering` names a variable absent from `var_names`
            or does not cover every variable.
    """
    missing = [v for v in ordering if v not in var_names]
    if missing:
        raise ValueError(f"ordering names variables absent from the data: {missing}. Data has {list(var_names)}.")
    if len(ordering) != len(var_names):
        raise ValueError(
            f"ordering must cover every variable: got {len(ordering)} names "
            f"for {len(var_names)} variables ({list(var_names)})."
        )
    return np.array([var_names.index(v) for v in ordering])
