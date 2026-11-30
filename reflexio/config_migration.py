"""Explicit historical configuration conversion for the canonical runtime.

Current schemas own canonical validation. Historical rewrite rules live here so
explicit upgrades remain usable after runtime compatibility hooks are removed.
"""

from copy import deepcopy
from enum import StrEnum
from typing import Annotated, Any

from pydantic import Field, TypeAdapter, ValidationError

from reflexio.config_env import (
    ConfigurationMigrationError as ConfigurationMigrationError,
)
from reflexio.config_env import StoredConfigurationError as StoredConfigurationError

_LEGACY_POLICY_BOOL = TypeAdapter(bool)
_LEGACY_RETRIEVAL_POOL = TypeAdapter(Annotated[int, Field(gt=0)])
_LEGACY_AUDIT_RETENTION_DAYS = TypeAdapter(Annotated[int, Field(gt=0)])
_LEGACY_PENDING_LIFETIME = TypeAdapter(Annotated[int, Field(gt=0)])
_LEGACY_PROFILE_STRIDE = TypeAdapter(Annotated[int, Field(gt=0)])


def retire_profile_manual_trigger(payload: dict[str, Any]) -> dict[str, Any]:
    """Project a source-qualified old workspace's automatic profile policy.

    The storage owner supplies the historical generation and preserves the
    original. This function never stamps, writes or admits a current document.
    Manual extraction consumes the history width, not automatic cadence. A
    historical manual-only workspace therefore maps to zero cadence, without
    installing a replacement positive value or a hidden re-enable setting.
    """
    if "profile_stride_size" in payload:
        try:
            _LEGACY_PROFILE_STRIDE.validate_python(payload["profile_stride_size"])
        except ValidationError:
            raise ConfigurationMigrationError(
                "Invalid historical profile_stride_size"
            ) from None
    extractor = payload.get("profile_extractor_config")
    if extractor is not None and not isinstance(extractor, dict):
        raise ConfigurationMigrationError("Invalid historical profile_extractor_config")
    result = deepcopy(payload)
    if extractor is None:
        return result
    try:
        manual = _LEGACY_POLICY_BOOL.validate_python(
            extractor.get("manual_trigger", False)
        )
    except ValidationError:
        raise ConfigurationMigrationError(
            "Invalid obsolete profile_extractor_config.manual_trigger"
        ) from None
    result["profile_extractor_config"].pop("manual_trigger", None)
    if manual:
        result["profile_stride_size"] = 0
    return result


def retire_storage_queue_policy(storage: dict[str, Any]) -> dict[str, Any]:
    """Validate historical phase clocks before adopting whole-borrow ownership."""
    if "managed_by" in storage:
        # Redacted references never supported native pool policy. Leave invalid
        # fields intact so normal validation refuses them before publication.
        return dict(storage)
    clock = TypeAdapter(Annotated[float, Field(gt=0, allow_inf_nan=False)])
    for name in ("pool_acquire_timeout", "read_pool_acquire_timeout"):
        if name not in storage or (
            name == "read_pool_acquire_timeout" and storage[name] is None
        ):
            continue
        try:
            clock.validate_python(storage[name])
        except ValidationError:
            raise ConfigurationMigrationError(
                f"Invalid obsolete storage_config.{name}"
            ) from None
    return {
        key: value
        for key, value in storage.items()
        if key not in {"pool_acquire_timeout", "read_pool_acquire_timeout"}
    }


def retire_playbook_consolidation_strategy(data: Any) -> Any:
    """Retire a known method selector during an explicit settings upgrade.

    Preserve independent search policy and opaque metadata. This is an
    intentional method upgrade, not an alias accepted by runtime validation.
    """
    if not isinstance(data, dict):
        return data
    policy = data.get("deduplication_config")
    if not isinstance(policy, dict) or "strategy" not in policy:
        return data
    if policy["strategy"] not in ("legacy", "audited"):
        raise ConfigurationMigrationError(
            "Invalid user_playbook_extractor_config.deduplication_config.strategy"
        )
    return {
        **data,
        "deduplication_config": {
            key: value for key, value in policy.items() if key != "strategy"
        },
    }


def canonicalize_retrieval_floor_policy(data: Any) -> Any:
    """Preserve the old effective gate and capacity during explicit conversion."""
    if not isinstance(data, dict) or not {"enabled", "pool_size"}.intersection(data):
        return data
    try:
        enabled = _LEGACY_POLICY_BOOL.validate_python(data.get("enabled", False))
        pool_size = _LEGACY_RETRIEVAL_POOL.validate_python(data.get("pool_size", 30))
    except ValidationError:
        raise ConfigurationMigrationError(
            "Invalid saved retrieval floor enabled or pool_size setting"
        ) from None
    normalized = {
        key: value for key, value in data.items() if key not in {"enabled", "pool_size"}
    }
    normalized.setdefault("candidate_pool_size", pool_size if enabled else 0)
    return normalized


def canonicalize_pending_creation_policy(data: Any, *, historical: bool = False) -> Any:
    """Fold historical creation consent into its lifetime at an upgrade boundary.

    Validate dormant lifetimes before discarding the old switch. Original saved
    documents retain them for recovery; current execution has one authority.
    """
    if not isinstance(data, dict) or ("enabled" not in data and not historical):
        return data
    try:
        enabled = _LEGACY_POLICY_BOOL.validate_python(data.get("enabled", False))
        # Frozen historical default, never a current runtime lifetime.
        lifetime = _LEGACY_PENDING_LIFETIME.validate_python(
            data.get("pending_ttl_seconds", 86_400)
        )
    except ValidationError:
        raise ConfigurationMigrationError(
            "Invalid saved pending-tool creation enabled or lifetime setting"
        ) from None
    return {
        **{key: value for key, value in data.items() if key != "enabled"},
        "pending_ttl_seconds": lifetime if enabled else 0,
    }


def canonicalize_lineage_retention_policy(
    data: Any, *, historical: bool = False
) -> Any:
    """Convert historical Class A consent only at an explicit upgrade boundary.

    Dormant custom grace remains recoverable in the original saved document,
    not as a second current setting. Validate it even when deletion was held.
    """
    if not isinstance(data, dict) or ("enabled" not in data and not historical):
        return data
    try:
        enabled = _LEGACY_POLICY_BOOL.validate_python(data.get("enabled", True))
        # Frozen historical default, never a replacement for current policy.
        days = _LEGACY_AUDIT_RETENTION_DAYS.validate_python(
            data.get("tombstone_grace_window_days", 90)
        )
    except ValidationError:
        raise ConfigurationMigrationError(
            "Invalid saved lineage reclamation enabled or grace setting"
        ) from None
    if "enabled" not in data:
        return data
    return {
        **{key: value for key, value in data.items() if key != "enabled"},
        "tombstone_grace_window_days": days if enabled else 0,
    }


def canonicalize_audit_retention_policy(data: Any) -> Any:
    """Preserve historical deletion consent, including disabled custom ages."""
    old_fields = {"audit_events_retention_enabled", "audit_events_retention_days"}
    if not isinstance(data, dict) or not old_fields.intersection(data):
        return data
    if "audit_events_max_age_days" in data:
        raise ConfigurationMigrationError(
            "Conflicting current and historical audit retention fields; "
            "explicitly select one policy before conversion"
        )
    try:
        enabled = _LEGACY_POLICY_BOOL.validate_python(
            data.get("audit_events_retention_enabled", False)
        )
        # Historical default only; current runtime defaults to indefinite retention.
        days = _LEGACY_AUDIT_RETENTION_DAYS.validate_python(
            data.get("audit_events_retention_days", 365)
        )
    except ValidationError:
        raise ConfigurationMigrationError(
            "Invalid saved audit retention enabled or days setting"
        ) from None
    return {
        **{key: value for key, value in data.items() if key not in old_fields},
        "audit_events_max_age_days": days if enabled else 0,
    }


class ExtractionPreset(StrEnum):
    """Named extraction presets that bundle window_size and stride_size.

    Each preset targets a specific conversation pattern:
    - quick_chat: Short conversations (support bots, quick Q&A)
    - standard: General-purpose conversational agents (default)
    - long_form: Long conversations (coding assistants, research)
    - high_volume: High-traffic agents (1000+ daily interactions)
    """

    QUICK_CHAT = "quick_chat"
    STANDARD = "standard"
    LONG_FORM = "long_form"
    HIGH_VOLUME = "high_volume"


# Historical preset decoding only; these do not select current execution defaults.
_PRESET_VALUES: dict[ExtractionPreset, tuple[int, int]] = {
    ExtractionPreset.QUICK_CHAT: (5, 3),
    ExtractionPreset.STANDARD: (10, 8),
    ExtractionPreset.LONG_FORM: (25, 10),
    ExtractionPreset.HIGH_VOLUME: (15, 8),
}
_LEGACY_EXTRACTION_PRESET = TypeAdapter(ExtractionPreset | None)


# ---------------------------------------------------------------------------
# Field migration maps (old stored JSON name → new Python attr name)
# ---------------------------------------------------------------------------
_CONFIG_FIELD_MIGRATION: dict[str, str] = {
    "batch_size": "window_size",
    "batch_interval": "stride_size",
    "extraction_window_size": "window_size",
    "extraction_window_stride": "stride_size",
}

_AGGREGATOR_FIELD_MIGRATION: dict[str, str] = {
    "min_feedback_threshold": "min_cluster_size",
    "refresh_count": "reaggregation_trigger_count",
    "similarity_threshold": "clustering_similarity",
}

_EXTRACTOR_OVERRIDE_MIGRATION: dict[str, str] = {
    "batch_size_override": "window_size_override",
    "batch_interval_override": "stride_size_override",
    "extraction_window_size_override": "window_size_override",
    "extraction_window_stride_override": "stride_size_override",
}

_PROFILE_CONFIG_FIELD_MIGRATION: dict[str, str] = {
    "profile_content_definition_prompt": "extraction_definition_prompt",
}

_PLAYBOOK_CONFIG_FIELD_MIGRATION: dict[str, str] = {
    "feedback_definition_prompt": "extraction_definition_prompt",
    "playbook_definition_prompt": "extraction_definition_prompt",
    "feedback_aggregator_config": "aggregation_config",
    "playbook_aggregator_config": "aggregation_config",
    "playbook_name": "extractor_name",
    "feedback_name": "extractor_name",
}


def _migrate_dict(data: Any, mapping: dict[str, str]) -> Any:
    """Rename old field names to new ones in a raw dict before Pydantic validates.

    Creates a shallow copy to avoid mutating the caller's dict.
    """
    if isinstance(data, dict):
        data = dict(data)
        for old, new in mapping.items():
            if old not in data:
                continue
            # New name wins when both are present; always drop the old key so it
            # doesn't survive into validation and trip ``extra="forbid"``.
            if new in data:
                data.pop(old)
            else:
                data[new] = data.pop(old)
    return data


# Retired list-valued config fields and the singular field that replaced them.
# The first configured entry wins when an old list contains multiple items.
_LEGACY_SINGLE_CONFIG_FIELDS: tuple[tuple[str, str], ...] = (
    ("profile_extractor_configs", "profile_extractor_config"),
    ("user_playbook_extractor_configs", "user_playbook_extractor_config"),
    ("playbook_configs", "user_playbook_extractor_config"),
    ("agent_feedback_configs", "user_playbook_extractor_config"),
    ("agent_success_configs", "agent_success_config"),
)


def _first_config_entry(value: Any) -> Any:
    if isinstance(value, list):
        return value[0] if value else None
    return value


def normalize_legacy_config_shape(data: dict[str, Any]) -> dict[str, Any]:
    """Map retired list-valued config fields onto current singular fields.

    This is a stored-data upgrade path applied at storage load boundaries: any
    config persisted before the single-extractor refactor still carries list
    keys (e.g. ``agent_success_configs``) that ``Config`` would otherwise drop
    as unknown fields, silently losing the user's customization. Legacy keys are
    removed from the returned payload and the first configured entry wins.

    Returns a shallow copy; the caller's dict is not mutated.
    """
    normalized = dict(data)
    for legacy_field, current_field in _LEGACY_SINGLE_CONFIG_FIELDS:
        if legacy_field not in normalized:
            continue
        if current_field not in normalized:
            normalized[current_field] = _first_config_entry(normalized[legacy_field])
        del normalized[legacy_field]
    return normalized


def retained_eligibility_route(
    previous: object, selected: object, existing: str | None
) -> str | None:
    """Keep the last explicit route when the new policy bypasses the gate."""
    if selected is not False:
        return None
    return previous if isinstance(previous, str) and previous else existing


def retire_extraction_eligibility_switch(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], str | None]:
    """Convert legacy gate policy and return the model needed by older work.

    The storage owner retains the second result as upgrade evidence, outside
    the writable configuration schema. Validate the legacy spelling before
    resolving the historical effective gateway model.
    """
    if "skip_should_run_check" not in payload:
        return payload, None

    try:
        skip = _LEGACY_POLICY_BOOL.validate_python(payload["skip_should_run_check"])
    except ValidationError:
        raise StoredConfigurationError(
            "Invalid historical eligibility switch"
        ) from None

    raw_llm = payload.get("llm_config")
    if raw_llm is not None and not isinstance(raw_llm, dict):
        raise StoredConfigurationError("Invalid historical eligibility model policy")
    llm = raw_llm or {}
    model = llm.get("should_run_model_name")
    if model is not None and not isinstance(model, str):
        raise StoredConfigurationError("Invalid historical eligibility model policy")

    current = dict(canonicalize_custom_endpoint_policy(payload))
    del current["skip_should_run_check"]
    if not skip:
        return current, None
    models = current.get("llm_config") or {}
    historical_model = models.get("should_run_model_name")
    current["llm_config"] = {**models, "should_run_model_name": False}
    return current, historical_model or None


def canonicalize_custom_endpoint_policy(payload: dict[str, Any]) -> dict[str, Any]:
    """Retain the historical effective text model, not its ignored overrides."""
    keys = payload.get("api_key_config")
    if not isinstance(keys, dict):
        return payload
    endpoint = keys.get("custom_endpoint")
    if not isinstance(endpoint, dict) or "model" not in endpoint:
        return payload
    from reflexio.models.api_schema.validators import NonEmptyStr
    from reflexio.models.config_schema import CustomEndpointConfig, LLMConfig

    transport = {key: value for key, value in endpoint.items() if key != "model"}
    previous = payload.get("llm_config")
    try:
        selected = TypeAdapter(NonEmptyStr).validate_python(endpoint["model"])
        CustomEndpointConfig.model_validate(transport)
        LLMConfig.model_validate(previous if previous is not None else {})
    except ValidationError:
        raise StoredConfigurationError(
            "Invalid historical custom endpoint or model selection"
        ) from None
    return {
        **payload,
        "api_key_config": {**keys, "custom_endpoint": transport},
        "llm_config": {
            **(previous or {}),
            "generation_model_name": selected,
            "should_run_model_name": selected,
            "pre_retrieval_model_name": selected,
        },
    }


def strip_retired_config_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize retired settings without losing custom policies or opaque metadata.

    Copy changed dictionaries so ordinary saves and raw tuner-reset upgrades
    can share this cleanup without mutating a caller's saved configuration.
    """
    # These policy modules import migration errors during their own initialization.
    from reflexio.housekeeping_policy import strip_legacy_housekeeping_fields
    from reflexio.pending_tool_policy import (
        strip_legacy_pending_tool_timing,
        strip_retired_pending_dedup_duration,
        strip_retired_pending_followup_warning,
    )

    payload = canonicalize_custom_endpoint_policy(
        strip_legacy_housekeeping_fields(data)
    )
    if "shadow_comparison_judge_prompt_version" in payload:
        # Bootstrap-only inference images do not package model schemas.
        from reflexio.models.api_schema.validators import NonEmptyStr

        try:
            TypeAdapter(NonEmptyStr).validate_python(
                payload["shadow_comparison_judge_prompt_version"]
            )
        except ValidationError:
            raise ConfigurationMigrationError(
                "Invalid obsolete shadow-comparison rubric label."
            ) from None
        # This label never selected a template. Current provenance comes from
        # the actual template; do not rewrite historical verdicts or metadata.
        payload = {
            key: value
            for key, value in payload.items()
            if key != "shadow_comparison_judge_prompt_version"
        }
    if "extraction_preset" in payload:
        # A preset was an input shortcut, never independent execution policy.
        # Resolve it before raw upgrades can preserve it as opaque metadata.
        payload = _migrate_dict(payload, _CONFIG_FIELD_MIGRATION)
        preset = _LEGACY_EXTRACTION_PRESET.validate_python(
            payload.pop("extraction_preset")
        )
        if preset is not None:
            for name, value in zip(
                ("window_size", "stride_size"), _PRESET_VALUES[preset], strict=True
            ):
                if payload.get(name) is None:
                    payload[name] = value
    api_keys = payload.get("api_key_config")
    openai = api_keys.get("openai") if isinstance(api_keys, dict) else None
    azure = openai.get("azure_config") if isinstance(openai, dict) else None
    if (
        isinstance(api_keys, dict)
        and isinstance(openai, dict)
        and isinstance(azure, dict)
        and "deployment_name" in azure
    ):
        # Azure deployments are selected by the model ID. This field never
        # affected dispatch; raw upgrades must not preserve it as opaque metadata.
        payload["api_key_config"] = {
            **api_keys,
            "openai": {
                **openai,
                "azure_config": {
                    key: value
                    for key, value in azure.items()
                    if key != "deployment_name"
                },
            },
        }
    if "pending_tool_call_config" in payload:
        payload["pending_tool_call_config"] = canonicalize_pending_creation_policy(
            strip_retired_pending_dedup_duration(
                strip_retired_pending_followup_warning(
                    strip_legacy_pending_tool_timing(
                        payload["pending_tool_call_config"]
                    )
                )
            )
        )
    # The GEPA playbook optimizer was retired; its settings no longer exist.
    payload.pop("playbook_optimizer_config", None)
    if "retrieval_floor" in payload:
        payload["retrieval_floor"] = canonicalize_retrieval_floor_policy(
            payload["retrieval_floor"]
        )
    if "lineage_gc" in payload:
        payload["lineage_gc"] = canonicalize_lineage_retention_policy(
            payload["lineage_gc"]
        )
    if "governance_retention" in payload:
        payload["governance_retention"] = canonicalize_audit_retention_policy(
            payload["governance_retention"]
        )
    payload.pop("shadow_mode_enabled", None)
    names = {
        "profile_extractor_config": {"extractor_name"},
        "user_playbook_extractor_config": {
            "extractor_name",
            "playbook_name",
            "feedback_name",
        },
        "agent_success_config": {
            "evaluation_name",
            "window_size_override",
            "stride_size_override",
            *_EXTRACTOR_OVERRIDE_MIGRATION,
        },
    }
    for config_field, current in (
        *((name, name) for name in names),
        *_LEGACY_SINGLE_CONFIG_FIELDS,
    ):
        value = payload.get(config_field)
        retired = names[current]
        if isinstance(value, dict):
            payload[config_field] = {k: v for k, v in value.items() if k not in retired}
        elif isinstance(value, list):
            payload[config_field] = [
                {k: v for k, v in item.items() if k not in retired}
                if isinstance(item, dict)
                else item
                for item in value
            ]
        if current == "user_playbook_extractor_config":
            cleaned = payload.get(config_field)
            for item in cleaned if isinstance(cleaned, list) else [cleaned]:
                if isinstance(item, dict) and isinstance(
                    policy := item.get("deduplication_config"), dict
                ):
                    item["deduplication_config"] = {
                        key: value
                        for key, value in policy.items()
                        if key != "max_unified_content_chars"
                    }
    return payload


def _normalize_storage_backend(data: Any) -> Any:
    """Disambiguate historical native references before union validation.

    Explicit tags and model instances retain authority. Old HTTP-bearing
    references select Supabase even if malformed, so required-DSN validation
    cannot turn a broken tenant reference into another backend.
    """
    if not isinstance(data, dict) or any(
        key in data for key in ("type", "storage_type", "managed_by")
    ):
        return data
    if any(key in data for key in ("url", "key", "read_url", "read_key")):
        return {**data, "type": "supabase"}
    if "db_url" in data:
        return {**data, "type": "postgres"}
    return data


def canonicalize_stored_config_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Rewrite legacy policy names without serializing away opaque metadata.

    This rewrites historical spellings; it does not produce a current Config.
    Complete-document owners use ``canonicalize_config_document`` for the
    remaining policy projections before validation/publication. Explicit
    historical readers retain this raw intermediate and the untouched original.
    Storage identity/credentials retain their separate strict validation path.
    """
    payload = strip_retired_config_fields(normalize_legacy_config_shape(data))
    payload = _migrate_dict(payload, _CONFIG_FIELD_MIGRATION)
    for config_field, mapping in (
        ("profile_extractor_config", _PROFILE_CONFIG_FIELD_MIGRATION),
        ("user_playbook_extractor_config", _PLAYBOOK_CONFIG_FIELD_MIGRATION),
    ):
        value = payload.get(config_field)
        if not isinstance(value, dict):
            continue
        value = _migrate_dict(
            _migrate_dict(value, mapping), _EXTRACTOR_OVERRIDE_MIGRATION
        )
        if config_field == "user_playbook_extractor_config" and isinstance(
            aggregator := value.get("aggregation_config"), dict
        ):
            value["aggregation_config"] = _migrate_dict(
                aggregator, _AGGREGATOR_FIELD_MIGRATION
            )
        if config_field == "user_playbook_extractor_config":
            value = retire_playbook_consolidation_strategy(value)
        payload[config_field] = value
    return payload


def canonicalize_config_document(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert saved JSON names while preserving effective policy and extensions.

    This explicit migration interface does not connect to storage or select a
    new backend. Persist the validated backend tag before dropping historical
    HTTP selectors, whose presence otherwise influences untagged storage.
    Historical custom routes need a versioned storage owner to retain them.
    """
    from reflexio.extraction_window_migration import (
        EXTRACTION_WINDOW_FIELDS,
        convert_canonical_legacy_extraction_windows,
    )
    from reflexio.models.config_schema import validate_stored_config

    try:
        projected, historical_model = retire_extraction_eligibility_switch(payload)
        if historical_model is not None:
            raise ConfigurationMigrationError(
                "Prepare the versioned configuration to preserve the historical "
                "extraction eligibility model."
            )
        converted = canonicalize_stored_config_fields(projected)
        if EXTRACTION_WINDOW_FIELDS.intersection(converted):
            # Storage owners must reject ignored new names in an older physical
            # generation before reaching this logical canonicalizer. Explicit
            # current documents retain their sparse current policy.
            legacy = {"window_size", "stride_size"}.intersection(converted)
            for field in ("profile_extractor_config", "user_playbook_extractor_config"):
                extractor = converted.get(field)
                if isinstance(extractor, dict):
                    legacy |= {
                        "window_size_override",
                        "stride_size_override",
                    }.intersection(extractor)
            if legacy:
                raise ConfigurationMigrationError(
                    "Conflicting current and historical extraction-window policy."
                )
        else:
            converted = convert_canonical_legacy_extraction_windows(converted)
        profile = converted.get("profile_extractor_config")
        if isinstance(profile, dict) and "manual_trigger" in profile:
            converted = retire_profile_manual_trigger(converted)
        raw_storage = converted.get("storage_config")
        if isinstance(raw_storage, dict):
            storage = dict(raw_storage)
            for old, canonical in (("storage_type", "type"), ("schema_name", "schema")):
                if old in storage:
                    # The current storage models forbid both spellings together.
                    # Do not turn a previously invalid document into a valid one.
                    if canonical in storage:
                        raise StoredConfigurationError("Conflicting storage fields")
                    storage[canonical] = storage.pop(old)
            # Capture historical backend identity before removing HTTP selectors.
            # This raw migration is independent of runtime alias acceptance.
            storage = _normalize_storage_backend(storage)
            storage.setdefault(
                "type", "supabase" if "managed_by" in storage else "sqlite"
            )
            if storage["type"] == "supabase":
                for key in ("url", "key", "read_url", "read_key"):
                    storage.pop(key, None)
            if storage["type"] == "postgres":
                storage = retire_storage_queue_policy(storage)
            converted["storage_config"] = storage
        # Runtime validation sees only the converted document. In particular,
        # explicit upgrades must keep working after runtime aliases are removed.
        validate_stored_config(converted)
        return converted
    except ConfigurationMigrationError:
        # These policy errors already contain only known field names and actionable
        # upgrade guidance; retain their fail-closed contract for explicit tools.
        raise
    except ValueError:
        # Legacy validators can include values in ValidationError text. This
        # migration interface must never print configuration contents to a CLI.
        raise StoredConfigurationError(
            "Configuration cannot be converted safely; correct invalid settings before retrying."
        ) from None
