"""Centralised numerical, prior, and sampler constants used across Impulso.

Named `Constants` (plural) to avoid colliding with `impulso.Constant` (the
constant-volatility adapter). Import internally as::

    from impulso._constants import Constants as C
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class _Constants:
    """Immutable namespace of library-wide algorithmic and numerical constants."""

    # --- Mixed-frequency Gibbs sampler (`_mf_sampler.py`) ---
    MAX_EXPLOSIVE_RETRIES: int = 10
    MF_TARGET_MH_ACCEPTANCE: float = 0.35
    MF_INITIAL_RW_STEP: float = 0.25
    MF_MIN_RW_STEP: float = 1e-3
    MF_MAX_RW_STEP: float = 2.0

    # --- Simulation smoother (`_simulation_smoother.py`) ---
    SMOOTHER_REL_VAR_TOL: float = 1e-12

    # --- Conjugate NIW & hyperparameter sampler (`_conjugate.py`, `_conjugate_sampler.py`) ---
    CONJUGATE_INTERCEPT_PRIOR_VAR: float = 10e6  # GLP `set_priors` default `Vc`
    CONJUGATE_TARGET_MH_ACCEPTANCE: float = 0.25
    MH_ADAPT_MAX_GAIN: float = 0.1
    MH_ADAPT_DECAY_EXPONENT: float = 0.6
    LAPLACE_MAX_STD: float = 3.0
    LAPLACE_MIN_VAR: float = 1e-4
    HESSIAN_STEP: float = 1e-3

    # --- Pandemic volatility break (`conjugate_volatility.py`, Lenza & Primiceri 2022) ---
    PANDEMIC_RHO_BETA_A: float = 3.03568545
    PANDEMIC_RHO_BETA_B: float = 1.50892136

    # --- Numerical & prior guards (`evidence.py`, `spec.py`) ---
    MAX_LOG_BAYES_FACTOR: float = 709.0
    EXOG_SD_FLOOR_FRACTION: float = 1e-3


Constants: Final[_Constants] = _Constants()
