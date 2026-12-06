"""Base model classes for Impulso.

Every domain model inherits from one of the two bases here, so the conventions
that bind adapters across every seam are recorded alongside them.

Adapter discriminator convention:
    A concrete adapter declares its registry key as `name: Literal["x"] = "x"`,
    never `name: ClassVar[str] = "x"`. The Literal form is the Pydantic v2
    idiom: it makes `name` a real instance attribute, so a mismatch raises
    `ValidationError` at construction (`Constant(name="other")`) and again on
    post-construction mutation under `frozen=True`, and the key participates in
    `model_dump` / `model_validate` round-trips. The sharp edge is that
    class-level access (`Constant.name`) does *not* work with this pattern — a
    registry needing the key value without an instance must hardcode the
    literal string.

    Only seams whose Protocol declares `name` carry a discriminator:
    `VolatilityProcess`, `ErrorDistribution` and `SVDynamics` (and the
    `ConjugateVolatility` base, for its break adapters). `Prior`, `Sampler` and
    `IdentificationScheme` deliberately declare none, so their adapters carry
    no discriminator and are selected by type or by an estimator-local registry
    instead.

    The one exception is the built-in prior of a field typed `Literal[...] |
    <ConcretePrior> | <PriorProtocol>` (`VAR.prior`, `StochasticVolatility.prior`):
    `MinnesotaPrior` and `SVDefaultPrior` carry a `name` tag so a dumped prior
    records its type, and the field rejects an untagged mapping
    (`reject_untagged_prior`). Without that, `model_validate` would load any
    third-party prior's dump as a default built-in prior, silently.
"""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict


def reject_untagged_prior(value: object) -> object:
    """Reject a prior mapping that has no `name` tag, for use as a `mode="before"` field validator.

    A third-party prior has no tag a registry can resolve, so its dump cannot be
    reloaded; failing here stops it loading as a default built-in prior instead.

    Args:
        value: Raw field input.

    Returns:
        `value` unchanged.

    Raises:
        ValueError: If `value` is a mapping without a `name` key.
    """
    if isinstance(value, Mapping) and "name" not in value:
        raise ValueError(
            f"untagged prior payload {dict(value)!r}: a dumped built-in prior carries a `name` tag, so this is "
            "a third-party prior, a dump from before priors were tagged, or one made with "
            "`exclude_defaults`/`exclude_unset` (which drop the tag), and cannot be reloaded. "
            "Pass the prior instance in its place, e.g. `VAR.model_validate({**payload, 'prior': MyPrior(...)})`."
        )
    return value


class ImpulsoBaseModel(BaseModel):
    """Base model with frozen + arbitrary_types_allowed config.

    Use for models that hold numpy arrays, InferenceData, or
    other non-standard types.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)


class ImpulsoModel(BaseModel):
    """Base model with frozen config only.

    Use for models that only hold standard Python types.
    """

    model_config = ConfigDict(frozen=True)
