from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from reflexio.models.config_schema import (
    StorageConfig,
    StorageConfigSQLite,
)
from reflexio.server.services.configurator.base_configurator import BaseConfigurator
from reflexio.server.services.configurator.config_storage import ConfigStorage
from reflexio.server.services.configurator.local_file_config_storage import (
    LocalFileConfigStorage,
)
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.storage.sqlite_storage._dataset_path import (
    resolve_sqlite_db_path,
)
from reflexio.server.services.storage.storage_base import BaseStorage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Storage factory functions — one per StorageConfig type
# ---------------------------------------------------------------------------


def _create_sqlite_storage(
    configurator: BaseConfigurator, config: StorageConfigSQLite
) -> BaseStorage:
    logger.info("Using SQLite storage for org %s", configurator.org_id)
    full_config = configurator.get_config()
    api_key_config = full_config.api_key_config if full_config else None
    llm_config = full_config.llm_config if full_config else None
    enable_document_expansion = (
        full_config.enable_document_expansion if full_config else False
    )
    # When base_dir is explicitly provided (e.g. tests with temp dirs)
    # and no db_path is configured, resolve the SQLite DB under base_dir so the
    # storage is isolated from the shared default database.
    #
    # Resolved by identity, not by base_dir alone: two orgs sharing one base_dir
    # would otherwise land on one file and read each other's rows -- the same defect
    # the default path had. Mirrors the config layer beside it, which already writes
    # ``config_<org_id>.json``.
    db_path = config.db_path
    if db_path is None and configurator.base_dir:
        db_path = resolve_sqlite_db_path(configurator.base_dir, configurator.org_id)
    return SQLiteStorage(
        org_id=configurator.org_id,
        db_path=db_path,
        api_key_config=api_key_config,
        llm_config=llm_config,
        enable_document_expansion=enable_document_expansion,
    )


class DefaultConfigurator(BaseConfigurator):
    """OS configurator with LocalJson config storage and SQLite data storage."""

    _STORAGE_FACTORIES: dict[type[StorageConfig], Callable[..., BaseStorage]] = {
        StorageConfigSQLite: _create_sqlite_storage,
    }

    _STORAGE_READINESS_CHECKS: dict[type[StorageConfig], Callable[[Any], bool]] = {
        StorageConfigSQLite: lambda _: True,  # db_path defaults via env var if None
    }

    #: The switch as last read or saved; loaded on first use.
    _offline_tuner_config: OfflineTunerConfig | None = None

    @classmethod
    def validate_storage_upgrade(
        cls,
        document: dict[str, Any],
        *,
        org_id: str,
        base_dir: str | None,
    ) -> None:
        """Check the real local storage target before incompatible file writes."""
        raw = document.get("storage_config")
        if raw is None:
            return
        if not isinstance(raw, dict) or raw.get("type", "sqlite") != "sqlite":
            raise ValueError(
                "Native storage admission requires its deployment's configurator; original local configuration was not upgraded"
            )
        try:
            config = StorageConfigSQLite.model_validate(raw)
        except ValueError:
            raise ValueError(
                "SQLite storage target is invalid; original local configuration was not upgraded"
            ) from None
        from reflexio.server.services.storage.sqlite_storage._publication_receipts import (
            validate_publication_cutover,
        )

        validate_publication_cutover(org_id, db_path=config.db_path, base_dir=base_dir)

    def _select_config_storage(
        self, org_id: str, base_dir: str | None
    ) -> ConfigStorage:
        if base_dir:
            return LocalFileConfigStorage(org_id=org_id, base_dir=base_dir)
        return LocalFileConfigStorage(org_id=org_id)

    def _offline_tuner_store(self) -> LocalFileConfigStorage:
        storage = self.config_storage
        if not isinstance(storage, LocalFileConfigStorage):
            raise TypeError("the offline tuner switch requires local config storage")
        return storage

    def create_storage(self, storage_config: StorageConfig) -> BaseStorage | None:
        """Create the storage and bind its provisional-profile switch.

        SQLite profile search serves a pending profile-tuner correction only
        while the offline-tuner switch saved in this configurator's local
        sidecar is on. Turning the switch off hides unconfirmed corrections on
        the next search; it never deletes them.
        """
        storage = super().create_storage(storage_config)
        if isinstance(storage, SQLiteStorage) and isinstance(
            self.config_storage, LocalFileConfigStorage
        ):
            storage.profile_tuning_enabled = lambda: (
                self.get_offline_tuner_config(read_saved=True).enabled
            )
        return storage

    def get_offline_tuner_config(
        self, *, read_saved: bool = False
    ) -> OfflineTunerConfig:
        """Return the one on/off switch shared by every offline tuner.

        Args:
            read_saved (bool): Re-read the saved file instead of returning the
                value this configurator last loaded or saved. A run checks the
                saved value before each model dispatch so a switch turned off
                elsewhere stops it.

        Returns:
            OfflineTunerConfig: The switch.
        """
        cached = self._offline_tuner_config
        if read_saved or cached is None:
            cached = self._offline_tuner_store().load_offline_tuner_config()
            self._offline_tuner_config = cached
        return cached

    def set_offline_tuner_config(self, config: OfflineTunerConfig) -> None:
        """Persist the shared offline-tuner switch.

        Args:
            config (OfflineTunerConfig): The switch to save.
        """
        self._offline_tuner_store().save_offline_tuner_config(config)
        self._offline_tuner_config = config


# ---------------------------------------------------------------------------
# Configurator class registry — allows enterprise to swap in its own class
# ---------------------------------------------------------------------------

_configurator_class: type[BaseConfigurator] = DefaultConfigurator


def set_configurator_class(cls: type[BaseConfigurator]) -> None:
    """Register a configurator class to be used by RequestContext."""
    global _configurator_class  # noqa: PLW0603
    _configurator_class = cls


def get_configurator_class() -> type[BaseConfigurator]:
    """Return the currently registered configurator class."""
    return _configurator_class
