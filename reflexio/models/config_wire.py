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


@dataclass(frozen=True)
class LegacyEligibilitySnapshot:
    """Eligibility values read from a server that uses the original format."""

    disabled: bool
    model: str | None

    def encode_save(self, payload: dict[str, Any]) -> dict[str, Any]:
        models = payload.get("llm_config")
        if self.disabled and models is None:
            return {
                **payload,
                "skip_should_run_check": True,
                "llm_config": {
                    "should_run_model_name": self.model,
                    "evaluation_model_name": None,
                },
            }
        if (
            self.disabled
            and isinstance(models, dict)
            and "should_run_model_name" not in models
        ):
            payload = {
                **payload,
                "llm_config": {**models, "should_run_model_name": False},
            }
        return legacy_eligibility_response(payload, self.model)


def canonical_eligibility_response(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], LegacyEligibilitySnapshot | None]:
    """Decode the public selector and keep the legacy format for a later save."""
    if "skip_should_run_check" not in payload:
        return payload, None
    converted = dict(payload)
    disabled = converted.pop("skip_should_run_check") is True
    models = converted.get("llm_config")
    model = models.get("should_run_model_name") if isinstance(models, dict) else None
    if disabled:
        converted["llm_config"] = {**(models or {}), "should_run_model_name": False}
    return converted, LegacyEligibilitySnapshot(disabled, model)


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
    result = dict(payload)
    result.pop("skip_should_run_check", None)
    if patch and not has_models and skip == (saved_selector is False):
        return result, None
    if patch and not has_models:
        models = (
            {**saved_models, "should_run_model_name": saved_model}
            if saved_models is not None and saved_selector is False
            else saved_models
        )

    if models is None:
        if not has_switch and not skip:
            return payload, None
        # A historical null block explicitly clears every override. Keep that
        # instruction when representing it as a block with an eligibility value.
        models = {"evaluation_model_name": None}

    model = _LEGACY_MODEL.validate_python(models.get("should_run_model_name"))
    if skip:
        result["llm_config"] = {**models, "should_run_model_name": False}
        return result, LegacyEligibilityWrite(model or None)

    # A flag-only patch selects the current model. A complete model block keeps
    # the old full-replacement semantics for its other fields.
    result["llm_config"] = {**models, "should_run_model_name": model}
    return result, None
