from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel

from reflexio.models.config_schema import (
    Config,
    LLMConfig,
    StorageConfig,
    StorageConfigTest,
)
from reflexio.models.config_wire import (
    decode_legacy_eligibility_write,
    legacy_eligibility_response,
)
from reflexio.server.services.configurator.config_storage import (
    CONFIG_VERSION_PROBE_FAILED,
    ConfigStorage,
    ConfigVersionProbe,
)
from reflexio.server.services.storage.error import StorageError
from reflexio.server.services.storage.storage_base import BaseStorage

logger = logging.getLogger(__name__)


def preserve_omitted_model_settings(
    request: dict[str, Any], saved_models: LLMConfig | dict[str, Any] | None
) -> dict[str, Any]:
    """Preserve model policy that older clients could omit from a settings write."""
    current = (
        saved_models.model_dump(mode="python")
        if isinstance(saved_models, LLMConfig)
        else saved_models
    )
    incoming = request.get("llm_config")
    if isinstance(incoming, LLMConfig):
        selected = incoming.model_dump(mode="python", exclude_unset=True)
        if "evaluation_model_name" in incoming.model_fields_set:
            selected["evaluation_model_name"] = incoming.evaluation_model_name
        request = {**request, "llm_config": selected}
        incoming = selected
    if not isinstance(current, dict):
        return dict(request)
    overrides: dict[str, Any] = {}
    if isinstance(incoming, dict) and current.get("evaluation_model_name") is not None:
        overrides["evaluation_model_name"] = current["evaluation_model_name"]
    # Older clients could update model settings without writing the separate
    # eligibility switch. Carry bypass through the same writes after consolidation.
    if current.get("should_run_model_name") is False and (
        incoming is None or isinstance(incoming, dict)
    ):
        overrides["should_run_model_name"] = False
        if incoming is None:
            # A later normalization must still see the whole-block clear.
            overrides["evaluation_model_name"] = None
    if overrides:
        return {**request, "llm_config": {**overrides, **(incoming or {})}}
    return dict(request)


class BaseConfigurator(ABC):
    """Abstract base for organization configurators.

    Subclasses must:
      - Set ``_STORAGE_FACTORIES`` and ``_STORAGE_READINESS_CHECKS`` class variables.
      - Implement ``_select_config_storage`` to choose the config persistence backend.

    All shared configuration and storage-dispatch logic lives here so that OS
    and enterprise implementations only override what differs.
    """

    _STORAGE_FACTORIES: ClassVar[dict[type[StorageConfig], Callable[..., BaseStorage]]]
    _STORAGE_READINESS_CHECKS: ClassVar[
        dict[type[StorageConfig], Callable[[Any], bool]]
    ]

    _retention_changed: Callable[[], None] | None = None

    def __init__(
        self,
        org_id: str,
        base_dir: str | None = None,
        config: Config | None = None,
    ) -> None:
        self.org_id = org_id
        self.base_dir = base_dir

        self.config_storage = self._select_config_storage(org_id, base_dir)
        self.loaded_config_version: ConfigVersionProbe = None
        if config is None:
            # Probe before loading: a write during construction must never
            # label an older config with its newer durable revision. An older
            # stamp conservatively causes a refresh on the next request.
            try:
                self.loaded_config_version = self.config_storage.get_version()
            except Exception as exc:  # noqa: BLE001 -- load can still succeed.
                logger.warning(
                    "Failed to probe config version before loading org %s: %s",
                    org_id,
                    exc,
                )
                self.loaded_config_version = CONFIG_VERSION_PROBE_FAILED
            self.config = self.config_storage.load_config()
        else:
            self.config = config

        if not self.config:
            raise ValueError(f"Failed to load configuration for organization {org_id}")

    @abstractmethod
    def _select_config_storage(
        self, org_id: str, base_dir: str | None
    ) -> ConfigStorage:
        """Select and return the appropriate ConfigStorage backend.

        This is the primary extension point: OS uses LocalJson only, while
        enterprise uses a multi-tier priority system.
        """

    # ==========================
    # Configuration
    # ==========================

    def get_config(self) -> Config:
        """Return the config callers should read.

        In OSS this is simply the org's persisted config. Enterprise overrides
        it to layer the bound project's overrides on top, which is why every
        caller that is about to write config back must use
        :meth:`get_org_config` instead -- see that method.
        """
        return self.config

    def get_org_config(self) -> Config:
        """Return the org's persisted config, with no per-caller overlay.

        Identical to :meth:`get_config` here, and deliberately a separate
        method anyway: a subclass may make ``get_config`` context-dependent, and
        a read whose result is about to be persisted back to the org document
        must not pick up a narrower scope's overrides. Reading through this
        method is what states which of the two a call site meant.
        """
        return self.config

    def retained_configurations(self) -> tuple[Config, ...]:
        """Expose configurations owned by this context without loading any data."""
        return (self.config,)

    def set_retention_listener(self, listener: Callable[[], None]) -> None:
        """Notify the context owner after an owned configuration changes."""
        self._retention_changed = listener

    def _notify_retention_changed(self) -> None:
        if self._retention_changed is not None:
            self._retention_changed()

    def get_config_for_response(
        self, *, legacy_eligibility: bool = False
    ) -> dict[str, Any]:
        """Return config serialized for the selected wire format."""
        snapshot = self.get_org_config()
        payload = snapshot.model_dump(mode="json")
        if legacy_eligibility:
            return legacy_eligibility_response(
                payload, snapshot._legacy_eligibility_model
            )
        return payload

    def normalize_config_payload(
        self, config: dict[str, Any], *, legacy_eligibility: bool = False
    ) -> Config | dict[str, Any]:
        """Normalize raw API config payloads before Pydantic validation.

        Preserve an omitted evaluator or bypass when older clients write config.
        """
        saved = self.get_org_config()
        write = None
        if legacy_eligibility:
            config, write = decode_legacy_eligibility_write(config)
            if config.get("llm_config") is None:
                # A legacy full replacement with no model block uses the
                # enabled default. Carry the resolved intent through the
                # typed persistence entry point without inventing a block.
                result = Config.model_validate(config)
                result._normalized_full_settings = True
                return result
        normalized = preserve_omitted_model_settings(config, saved.llm_config)
        if write is None:
            return normalized
        result = Config.model_validate(normalized)
        result._legacy_eligibility_write = write
        return result

    def normalize_typed_config_payload(self, config: Config) -> Config:
        """Preserve write intent for embedded callers passing a Config instance."""
        if config._normalized_full_settings:
            config._normalized_full_settings = False
            return config
        models = config.llm_config
        if isinstance(models, dict):
            models = LLMConfig.model_validate(models)
            config = config.model_copy(update={"llm_config": models})
        if self.get_org_config().extraction_eligibility_disabled and (
            models is None or "should_run_model_name" not in models.model_fields_set
        ):
            preserved = (models or LLMConfig()).model_copy(
                update={"should_run_model_name": False}
            )
            config = config.model_copy(update={"llm_config": preserved})
        return config

    def prepare_config_patch(
        self, partial: dict[str, Any], *, legacy_eligibility: bool = False
    ) -> Config:
        """Prepare a top-level PATCH payload for persistence.

        The shared behavior is intentionally shallow: nested config objects are
        replaced wholesale by the caller's partial.
        """
        saved = self.get_org_config()
        existing = saved.model_dump(mode="python")
        write = None
        if legacy_eligibility:
            partial, write = decode_legacy_eligibility_write(
                partial,
                saved_models=existing.get("llm_config"),
                saved_model=saved._legacy_eligibility_model,
                patch=True,
            )
        normalized = self.normalize_config_payload({**existing, **partial})
        config = (
            normalized
            if isinstance(normalized, Config)
            else Config.model_validate(normalized)
        )
        config._legacy_eligibility_write = write
        return config

    def get_prompt_bank_paths(self) -> list[Path]:
        """Return additional prompt banks this configurator contributes."""
        return []

    def get_agent_context(self) -> str:
        context = self.get_config().agent_context_prompt
        if not context:
            return ""
        return context.strip()

    def set_config(self, config: Config) -> None:
        self.config_storage.save_config(config=config)
        self.config = config
        self._notify_retention_changed()

    def set_config_by_name(
        self,
        config_name: str,
        config_value: str | int | float | bool | list | dict | BaseModel | None,
    ) -> None:
        if config_name not in type(self.config).model_fields:
            raise ValueError(f"Invalid config name: {config_name}")
        # Use the same validated publication path as other partial writes.
        # Rejected values must not mutate the currently served policy.
        self.set_config(self.prepare_config_patch({config_name: config_value}))

    # ==========================
    # Storage
    # ==========================

    def get_current_storage_configuration(self) -> StorageConfig:
        """Return the currently configured storage config."""
        return self.get_config().storage_config

    @classmethod
    def validate_storage_upgrade(
        cls,
        document: dict[str, Any],
        *,
        org_id: str,
        base_dir: str | None,
    ) -> None:
        """Require the selected storage adapter's pre-publication admission."""
        raise NotImplementedError(
            "Storage upgrade admission is unavailable for this configurator"
        )

    def create_storage(self, storage_config: StorageConfig) -> BaseStorage | None:
        """Create a storage from the ``_STORAGE_FACTORIES`` registry.

        Returns None when *storage_config* is None (enterprise cloud mode
        where storage is not yet configured).
        """
        if storage_config is None:
            return None
        factory = self._STORAGE_FACTORIES.get(type(storage_config))
        if factory is None:
            raise ValueError(
                f"No storage factory registered for {type(storage_config).__name__}"
            )
        return factory(self, storage_config)

    def is_storage_configured(self) -> bool:
        """Check whether a valid, non-failed storage option is configured."""
        if not self.is_storage_config_ready_to_test(
            storage_config=self.get_current_storage_configuration(),
        ):
            return False
        return self.get_config().storage_config_test != StorageConfigTest.FAILED

    def is_storage_config_ready_to_test(self, storage_config: StorageConfig) -> bool:
        """Check whether *storage_config* is fully filled in and ready for a test connection."""
        check = self._STORAGE_READINESS_CHECKS.get(type(storage_config))
        return check(storage_config) if check else False

    def test_and_init_storage_config(
        self, storage_config: StorageConfig
    ) -> tuple[bool, str]:
        """Test whether *storage_config* is valid and initialise the storage.

        Returns:
            tuple[bool, str]: (success, message)
        """
        if not self.is_storage_config_ready_to_test(storage_config=storage_config):
            return False, "Storage configuration is not ready to test"

        try:
            storage = self.create_storage(storage_config=storage_config)
            if storage is not None:
                storage.migrate()
                return True, "Storage initialized successfully"
            return False, "Failed to create storage"
        except StorageError as e:
            logger.error("Storage initialization failed: %s", e.message)
            return False, e.message
        except Exception as e:
            logger.error("Storage initialization failed: %s", e)
            return False, str(e)
