"""Settings wire compatibility during the extraction eligibility cutover."""

from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter

CONFIG_FORMAT_HEADER = "Reflexio-Config-Format"
ELIGIBILITY_SELECTOR_FORMAT = "eligibility-selector"


def legacy_eligibility_response(
    payload: dict[str, Any], saved_model: str | None
) -> dict[str, Any]:
    """Project the old switch and editable model from a single saved snapshot."""
    models = payload.get("llm_config")
    if isinstance(models, dict) and models.get("should_run_model_name") is False:
        return {
            **payload,
            "skip_should_run_check": True,
            "llm_config": {**models, "should_run_model_name": saved_model},
        }
    return {**payload, "skip_should_run_check": False}


def canonical_eligibility_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Read either server format without exposing two controls in the SDK."""
    if "skip_should_run_check" not in payload:
        return payload
    converted = dict(payload)
    if converted.pop("skip_should_run_check") is True:
        converted["llm_config"] = {
            **(converted.get("llm_config") or {}),
            "should_run_model_name": False,
        }
    return converted


@dataclass(frozen=True)
class LegacyEligibilityWrite:
    """An explicit dormant model from the legacy settings interface."""

    model: str | None


_BOOLEAN = TypeAdapter(bool)
_LEGACY_MODEL = TypeAdapter(str | None)
_MODEL_BLOCK = TypeAdapter(dict[str, Any] | None)


def decode_legacy_eligibility_write(
    payload: dict[str, Any],
    *,
    saved_models: dict[str, Any] | None = None,
    saved_model: str | None = None,
    patch: bool = False,
) -> tuple[dict[str, Any], LegacyEligibilityWrite | None]:
    """Fold a legacy request using the saved revision that owns the update."""
    has_switch = "skip_should_run_check" in payload
    has_models = "llm_config" in payload
    if not has_switch and not has_models:
        return payload, None

    models = _MODEL_BLOCK.validate_python(payload.get("llm_config"))
    if (
        not has_switch
        and models is not None
        and models.get("should_run_model_name") is False
    ):
        # The canonical bypass cannot be confused with a legacy string or null.
        return payload, None
    saved_selector = (saved_models or {}).get("should_run_model_name")
    skip = (
        _BOOLEAN.validate_python(payload["skip_should_run_check"])
        if has_switch
        else patch and saved_selector is False
    )
    if patch and not has_models:
        models = (
            {**saved_models, "should_run_model_name": saved_model}
            if saved_models is not None and saved_selector is False
            else saved_models
        )

    model = _LEGACY_MODEL.validate_python((models or {}).get("should_run_model_name"))
    result = dict(payload)
    result.pop("skip_should_run_check", None)
    if skip:
        result["llm_config"] = {**(models or {}), "should_run_model_name": False}
        return result, LegacyEligibilityWrite(model or None)

    # A flag-only patch selects the current model. A complete model block keeps
    # the old full-replacement semantics for its other fields.
    result["llm_config"] = {**(models or {}), "should_run_model_name": model}
    return result, None
