"""Tests for centralised numerical and sampler constants."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from impulso._constants import Constants as C


def test_constants_is_immutable():
    with pytest.raises(FrozenInstanceError):
        C.MAX_EXPLOSIVE_RETRIES = 99  # type: ignore[misc]


def test_constants_sanity_bounds():
    assert C.MAX_EXPLOSIVE_RETRIES >= 1
    assert 0.0 < C.MF_TARGET_MH_ACCEPTANCE < 1.0
    assert 0.0 < C.CONJUGATE_TARGET_MH_ACCEPTANCE < 1.0
    assert 0.0 < C.MF_MIN_RW_STEP < C.MF_INITIAL_RW_STEP < C.MF_MAX_RW_STEP
    assert 0.0 < C.SMOOTHER_REL_VAR_TOL < 1e-6
    assert C.CONJUGATE_INTERCEPT_PRIOR_VAR > 0.0
    assert C.MAX_LOG_BAYES_FACTOR > 0.0
    assert 0.0 < C.EXOG_SD_FLOOR_FRACTION < 1.0
