import json
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from reflexio.cli.paths import reflexio_home
from reflexio.config_file import LocalConfigFile
from reflexio.models.config_schema import (
    Config,
    PlaybookConfig,
    ProfileExtractorConfig,
    StorageConfigSQLite,
)
from reflexio.server.services.configurator.config_storage import ConfigStorage
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig

logger = logging.getLogger(__name__)


class LocalFileConfigStorage(ConfigStorage):
    """
    Local JSON file-based configuration storage implementation.
    Saves/loads configuration to/from local JSON files.
    """

    def __init__(self, org_id: str, base_dir: str | None = None):
        super().__init__(org_id=org_id)
        self._storage_base_dir = str(Path(base_dir).resolve()) if base_dir else None
        if base_dir:
            # Ensure base_dir is absolute
            base_path = Path(base_dir)
            abs_base_dir = (
                str(base_path.resolve()) if not base_path.is_absolute() else base_dir
            )
            self.base_dir = str(Path(abs_base_dir) / "configs")
            self.config_file = str(Path(self.base_dir) / f"config_{org_id}.json")
            print(
                f"LocalFileConfigStorage will save config for {org_id} to a local file at {self.config_file}"
            )
        else:
            self.base_dir = str(reflexio_home() / "configs")
            self.config_file = str(Path(self.base_dir) / f"config_{org_id}.json")
        # A sidecar, not a field of the org config: clearing learned data or
        # rewriting the org config must not silently switch the tuners off.
        self.offline_tuner_config_file = str(
            Path(self.base_dir) / f"offline_tuner_{org_id}.json"
        )

    def _default_storage_config(self) -> StorageConfigSQLite:
        """Return the default storage config (always SQLite for local file storage)."""
        return StorageConfigSQLite()

    def get_default_config(self) -> Config:
        """
        Returns a default configuration with SQLite storage.

        Returns:
            Config: Default configuration with SQLite storage
        """
        return Config(
            storage_config=self._default_storage_config(),
            profile_extractor_config=ProfileExtractorConfig(
                extraction_definition_prompt="Extract key user information including name, role, preferences, and any other relevant profile details from the conversation.",
            ),
            user_playbook_extractor_config=PlaybookConfig(
                extraction_definition_prompt="Extract playbook rules about agent performance, including areas where the agent was helpful, areas for improvement, and any issues encountered during the interaction.",
            ),
        )

    def _admit_storage_upgrade(self, document: dict[str, Any]) -> None:
        from reflexio.server.services.configurator.configurator import (
            get_configurator_class,
        )

        get_configurator_class().validate_storage_upgrade(
            document,
            org_id=self.org_id,
            base_dir=self._storage_base_dir,
        )

    def prepare_for_startup(
        self,
        *,
        edit: Callable[[dict[str, Any], int], None] | None = None,
        initial_document: dict[str, Any] | None = None,
        verify_storage: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        """Admit the old and selected data target before the atomic file upgrade."""

        def admit(document: dict[str, Any]) -> None:
            if verify_storage is not None:
                verify_storage(document)
            self._admit_storage_upgrade(document)

        return LocalConfigFile(self.config_file).prepare(
            edit=edit,
            initial_document=initial_document,
            admit=admit,
        )

    def load_config(self) -> Config:
        """Read existing policy without rewriting it; initialize only absent files.

        Invalid saved policy and read failures never select another database or
        defaults. Historical conversion belongs to explicit upgrade operations.
        """
        file = LocalConfigFile(self.config_file)
        try:
            return file.read_config()
        except FileNotFoundError:
            config = self.get_default_config()
            if self._publish_config_document(
                config.model_dump_json(), create_only=True
            ):
                return config
            # Another creator won. Never replace its complete document with defaults.
            return file.read_config()

    def save_config(self, config: Config) -> None:
        """
        Saves the configuration to the local JSON file.

        Args:
            config (Config): Configuration object to save
        """
        if self.base_dir and self.config_file:
            self._save_config_to_local_dir(config=config)
        else:
            print(
                f"Cannot save config for org {self.org_id}: no local directory configured"
            )

    def get_version(self) -> tuple[str, Any] | None:
        """Return the on-disk mtime or a supported missing-file stamp.

        The Reflexio cache uses this to detect out-of-band edits to
        ``~/.reflexio/configs/config_<org-id>.json`` (e.g. an operator
        editing the file directly while the server is running). If the
        file is missing, stamp that absence so initialization during loading
        cannot permanently disable version probing.

        Returns:
            tuple[str, float | None]: ``("file", mtime_seconds)`` when the
            file exists, ``("file", None)`` when absent. Other stat failures
            raise and remain retryable.
        """
        try:
            return ("file", Path(self.config_file).stat().st_mtime)
        except FileNotFoundError:
            return ("file", None)

    def _save_config_to_local_dir(self, config: Config) -> None:
        """Publish an explicitly supplied full configuration by atomic replace."""
        if not (self.base_dir and self.config_file):
            raise ValueError("base_dir and config_file must be set")
        LocalConfigFile(self.config_file).publish_document(
            config, admit=self._admit_storage_upgrade
        )

    def _publish_config_document(
        self, document: str, *, create_only: bool = False
    ) -> bool:
        """Atomically publish a complete file; initialization never replaces one.

        The raw-document seam also serves subclasses that own schema overlays.
        Unsupported exclusive publication and other I/O failures propagate.
        Returns False only when another initializer already created the path.
        """
        if not (self.base_dir and self.config_file):
            raise ValueError("base_dir and config_file must be set")
        return LocalConfigFile(self.config_file).publish_document(
            document, create_only=create_only, admit=self._admit_storage_upgrade
        )

    def load_offline_tuner_config(self) -> OfflineTunerConfig:
        """Read the saved offline-tuner switch from its sidecar file.

        A missing file is the default (off). An unreadable or invalid file
        also reads as off, with a warning: the switch gates paid model calls,
        so an unknown value must never enable them.

        Returns:
            OfflineTunerConfig: The saved switch, or the default.
        """
        path = Path(self.offline_tuner_config_file)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return OfflineTunerConfig()
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning(
                "Offline tuner switch at %s is unreadable (%s); treating it as off",
                path,
                type(exc).__name__,
            )
            return OfflineTunerConfig()
        try:
            # Strict: only a JSON boolean may enable paid calls, never "true" or 1.
            return OfflineTunerConfig.model_validate(json.loads(raw), strict=True)
        except (ValueError, ValidationError) as exc:
            logger.warning(
                "Offline tuner switch at %s is invalid (%s); treating it as off",
                path,
                type(exc).__name__,
            )
            return OfflineTunerConfig()

    def save_offline_tuner_config(self, config: OfflineTunerConfig) -> None:
        """Atomically replace the offline-tuner sidecar file.

        Args:
            config (OfflineTunerConfig): The switch to persist.
        """
        path = Path(self.offline_tuner_config_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(config.model_dump_json())
                handle.flush()
                os.fsync(handle.fileno())
            Path(tmp_name).replace(path)
            # Make the rename itself durable, so a disable survives power loss.
            # Windows cannot open a directory for fsync; its rename is durable.
            if os.name != "nt":
                dir_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
