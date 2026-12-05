"""Sign-restriction identification (rotation rejection sampling)."""

from typing import TYPE_CHECKING, ClassVar

import numpy as np
import xarray as xr
from pydantic import Field, PrivateAttr, model_validator

from impulso._base import ImpulsoModel
from impulso.identification._shared import pad_shock_coords
from impulso.identification.zero_sign import ZeroSignRestriction

if TYPE_CHECKING:
    from impulso.data import VARData


class SignRestriction(ImpulsoModel):
    """Sign restriction identification scheme.

    Draws rotations `Q` uniformly (Haar) over the orthogonal group and keeps
    the first candidate `P = L Q` whose impulse responses satisfy the sign
    restrictions at horizons `0..restriction_horizon`. This is the sign-only
    case of `ZeroSignRestriction`, which does the sampling.

    Shock names are taken from the restriction dicts, in order of first
    appearance across all variables; any remaining columns are labelled
    `unidentified_1`, ....

    Attributes:
        restrictions: Dict mapping variable -> {shock_name: "+" or "-"}.
        n_rotations: Number of candidate rotations per draw.
        restriction_horizon: Sign restrictions are imposed at horizons
            `0..restriction_horizon`.
        random_seed: Seed for reproducibility.
    """

    restrictions: dict[str, dict[str, str]]
    n_rotations: int = Field(default=1000, ge=1)
    restriction_horizon: int = Field(default=0, ge=0)
    random_seed: int | None = None

    # Rotation-sampling schemes cannot yet pin one rotation per posterior
    # draw across forecast steps; forecast-side scenario machinery checks
    # this capability flag and refuses time-varying volatility.
    _samples_rotations: ClassVar[bool] = True

    # Single-call scratchpad backing `last_diagnostics`: identify() writes
    # the acceptance rate; the pipeline (IdentifiedVAR.shock_matrix) reads
    # it back immediately afterwards and attaches it to the shock-matrix
    # DataArray's attrs. Not reentrant — overwritten on each identify() call.
    _last_diagnostics: dict[str, float] = PrivateAttr(default_factory=dict)

    @property
    def last_diagnostics(self) -> dict[str, float]:
        """Diagnostics from the most recent `identify()` call.

        Scheme-prefixed scalars (see CONTEXT.md "Identification
        diagnostics"), overwritten per call and surfaced onto
        `IdentifiedVAR.shock_matrix().attrs` by the pipeline. Returns a copy.
        """
        return dict(self._last_diagnostics)

    @model_validator(mode="after")
    def _validate_restrictions(self) -> "SignRestriction":
        """Reject malformed restrictions (e.g. a sign token other than `"+"`/`"-"`) at construction."""
        self._zero_sign()
        return self

    def _shock_names(self) -> list[str]:
        """Restricted shocks in order of first appearance across all variables."""
        return list(dict.fromkeys(s for signed in self.restrictions.values() for s in signed))

    def _zero_sign(self) -> ZeroSignRestriction:
        """The equivalent `ZeroSignRestriction` with no zero restrictions."""
        return ZeroSignRestriction(
            shock_names=self._shock_names(),
            sign_restrictions=self.restrictions,
            restriction_horizon=self.restriction_horizon,
            n_rotations=self.n_rotations,
            random_seed=self.random_seed,
        )

    def identify(
        self,
        L: np.ndarray,
        var_names: list[str],
        posterior: "xr.Dataset | None" = None,
        data: "VARData | None" = None,
        n_lags: int | None = None,
    ) -> np.ndarray:
        """Apply sign-restriction identification.

        Args:
            L: Lower-triangular Cholesky factor, shape (chains, draws, n_vars, n_vars).
            var_names: Variable names in the data's natural order.
            posterior: Required when `self.restriction_horizon > 0` because
                the multi-horizon check needs the VAR coefficients `B` from
                the posterior. Ignored for impact-only restrictions
                (`restriction_horizon == 0`).
            data: Unused. Accepted for Protocol uniformity.
            n_lags: Unused. Accepted for Protocol uniformity.

        Returns:
            Structural shock matrix, shape (chains, draws, n_vars, n_vars).
            Draws where no rotation satisfies the restrictions within
            `n_rotations` attempts are NaN (with a warning) rather than
            falling back to `L`, which would mix unrestricted draws into
            sign-identified results. The acceptance rate is available as
            `last_diagnostics["sign_restriction_acceptance_rate"]` and on the
            matching `IdentifiedVAR.shock_matrix()` attr.

        Raises:
            ValueError: If a restriction names an unknown variable, more
                shocks are restricted than there are variables, or
                `restriction_horizon > 0` without a posterior carrying `B`.
        """
        scheme = self._zero_sign()
        P = scheme.identify(L, var_names, posterior=posterior, data=data, n_lags=n_lags)
        self._last_diagnostics = {
            "sign_restriction_acceptance_rate": scheme.last_diagnostics["zero_sign_acceptance_rate"]
        }
        return P

    def shock_coords(self, n_vars: int) -> list[str]:
        """Sign-restriction shock labels: named shocks first, then padding."""
        return pad_shock_coords(self._shock_names(), n_vars)
