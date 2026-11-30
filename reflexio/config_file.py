"""One persistence owner for strict reads, atomic writes and local file upgrades.

File-generation metadata belongs to this storage format, not Config or its wire
API. Historical conversion runs only through explicit pre-launch preparation.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from filelock import FileLock

from reflexio.config_document import decode_config_document, encode_config_document
from reflexio.config_env import StoredConfigurationError

if TYPE_CHECKING:
    from reflexio.models.config_schema import Config

NATIVE_POOL_AUTHORITY_VERSION = 10
SINGLE_OWNER_EXECUTION_VERSION = 11
LINEAGE_RETENTION_VERSION = 12
PENDING_CREATION_VERSION = 13
STORAGE_QUEUE_BUDGET_VERSION = 14
EXTRACTION_WINDOW_POLICY_VERSION = 15
# Generation 15 was written both before and after evaluator support.
EVALUATION_MODEL_POLICY_VERSION = 16
PROFILE_EXECUTION_POLICY_VERSION = 17
EXTRACTION_ELIGIBILITY_VERSION = 18
FILE_FORMAT_VERSION = EXTRACTION_ELIGIBILITY_VERSION
_METADATA_KEY = "_reflexio_config_file"


def _decode(raw: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        document = decode_config_document(raw.decode("utf-8"))
    except (ValueError, UnicodeError):
        raise StoredConfigurationError(
            "Saved configuration is not finite JSON"
        ) from None
    if _METADATA_KEY not in document:
        return document, {}
    metadata = document.pop(_METADATA_KEY)
    if (
        not isinstance(metadata, dict)
        or set(metadata) - {"version", "original_sha256", "legacy_eligibility_model"}
        or (
            "legacy_eligibility_model" in metadata
            and (
                metadata.get("version") != EXTRACTION_ELIGIBILITY_VERSION
                or not isinstance(metadata["legacy_eligibility_model"], str)
                or not metadata["legacy_eligibility_model"]
            )
        )
        or type(metadata.get("version")) is not int
        or not 1 <= metadata["version"] <= FILE_FORMAT_VERSION
        or (
            "original_sha256" in metadata
            and (
                not isinstance(metadata["original_sha256"], str)
                or re.fullmatch(r"[0-9a-f]{64}", metadata["original_sha256"]) is None
            )
        )
    ):
        raise StoredConfigurationError(
            "Unrecognized local configuration file generation; use the matching SDK "
            "or restore the original file before restarting"
        )
    return document, metadata


def _require_prepared_pending_creation(data: dict[str, Any], version: int) -> None:
    """A strict reader/editor cannot infer new consent from an old duration."""
    if version < PENDING_CREATION_VERSION and isinstance(
        data.get("pending_tool_call_config"), dict
    ):
        raise StoredConfigurationError(
            "Saved pending_tool_call_config requires versioned preparation before "
            "reading or editing; restart through the normal launcher or use "
            "config upgrade-file. No pending policy was selected."
        )


def _reject_ambiguous_output_policy(data: dict[str, Any], version: int) -> None:
    llm = data.get("llm_config")
    if (
        version < 9
        and isinstance(llm, dict)
        and llm.get("generation_max_output_tokens") is not None
    ):
        raise StoredConfigurationError(
            "Older configuration contains generation_max_output_tokens, which "
            "was ignored by its schema. Stop old writers and deliberately "
            "publish this output policy with the current SDK."
        )


def _reject_ignored_extraction_windows(data: dict[str, Any], version: int) -> None:
    from reflexio.extraction_window_migration import EXTRACTION_WINDOW_FIELDS

    if (
        version < EXTRACTION_WINDOW_POLICY_VERSION
        and EXTRACTION_WINDOW_FIELDS.intersection(data)
    ):
        raise StoredConfigurationError(
            "Older configuration contains ignored per-kind extraction-window "
            "fields. Publish explicit current policy after stopping old writers; "
            "file preparation cannot infer that intent."
        )


def _require_prepared_extraction_windows(data: dict[str, Any], version: int) -> None:
    if version < EXTRACTION_WINDOW_POLICY_VERSION:
        raise StoredConfigurationError(
            "Saved extraction-window policy requires file generation15 preparation "
            "with old writers stopped before runtime reads."
        )
    if {"window_size", "stride_size"}.intersection(data) or any(
        isinstance(data.get(field), dict)
        and {"window_size_override", "stride_size_override"}.intersection(data[field])
        for field in ("profile_extractor_config", "user_playbook_extractor_config")
    ):
        raise StoredConfigurationError(
            "Current extraction-window files cannot contain historical selectors."
        )


def _require_prepared_profile_execution(version: int) -> None:
    if version < PROFILE_EXECUTION_POLICY_VERSION:
        raise StoredConfigurationError(
            "Saved automatic-profile policy requires file generation17 preparation "
            "with old writers stopped before runtime reads."
        )


def _reject_ambiguous_evaluation_model(data: dict[str, Any], version: int) -> None:
    llm = data.get("llm_config")
    if (
        version < EVALUATION_MODEL_POLICY_VERSION
        and isinstance(llm, dict)
        and llm.get("evaluation_model_name") not in (None, "")
    ):
        raise StoredConfigurationError(
            "Older configuration contains evaluation_model_name without a known "
            "evaluation-aware file generation. Stop old writers and review the "
            "effective evaluator. Use config upgrade-file to publish an explicit "
            "policy in a separate file."
        )


def _require_current_eligibility_generation(version: int) -> None:
    if version < EXTRACTION_ELIGIBILITY_VERSION:
        raise StoredConfigurationError(
            "Saved extraction eligibility requires generation18 preparation"
        )


def _require_canonical_eligibility(data: dict[str, Any], version: int) -> None:
    llm = data.get("llm_config")
    if "skip_should_run_check" in data or (
        version < EXTRACTION_ELIGIBILITY_VERSION
        and isinstance(llm, dict)
        and llm.get("should_run_model_name") is False
    ):
        raise StoredConfigurationError(
            "Saved extraction eligibility requires generation18 preparation"
        )


def _reject_ambiguous_policy(data: dict[str, Any], version: int) -> None:
    _reject_ignored_extraction_windows(data, version)
    _reject_ambiguous_output_policy(data, version)
    _reject_ambiguous_evaluation_model(data, version)
    retention = data.get("governance_retention")
    if (
        version < 3
        and isinstance(retention, dict)
        and "audit_events_max_age_days" in retention
    ):
        raise StoredConfigurationError(
            "Older configuration contains audit_events_max_age_days, which was "
            "ignored by its schema. Stop old writers and use config upgrade-file "
            "to explicitly select canonical policy."
        )
    floor = data.get("retrieval_floor")
    if version < 2 and isinstance(floor, dict) and "candidate_pool_size" in floor:
        raise StoredConfigurationError(
            "Older configuration contains candidate_pool_size, which was ignored "
            "by its schema. Stop old writers and use config upgrade-file to "
            "explicitly select canonical policy."
        )


def encode_local_config_document(
    data: dict[str, Any], metadata: dict[str, Any] | None = None
) -> str:
    """Encode a deliberate current file, keeping format out of the logical model."""
    return (
        encode_config_document(
            {
                **data,
                _METADATA_KEY: {**(metadata or {}), "version": FILE_FORMAT_VERSION},
            },
            indent=2,
        )
        + "\n"
    )


def _require_prepared_storage_queue(data: dict[str, Any]) -> None:
    """Raw runtime file reads never reinterpret retired storage phase clocks."""
    storage = data.get("storage_config")
    if isinstance(storage, dict) and {
        "pool_acquire_timeout",
        "read_pool_acquire_timeout",
    }.intersection(storage):
        raise StoredConfigurationError(
            "Saved storage queue policy requires file preparation with old "
            "writers stopped; retired clocks must not be loaded at runtime"
        )


def _sync_directory(directory: Path) -> None:
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _publish_bytes(target: Path, raw: bytes, *, create_only: bool = False) -> bool:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if create_only:
            try:
                os.link(temporary, target)
            except FileExistsError:
                return False
        else:
            temporary.replace(target)
        _sync_directory(target.parent)
        return True
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_sdk_document(data: dict[str, Any]) -> None:
    from reflexio.models.config_schema import validate_stored_config

    validate_stored_config(data)


def _prepare_pending_creation(data: dict[str, Any], version: int) -> dict[str, Any]:
    """Resolve unchanged historical lifetime fields before dropping generation."""
    if version >= PENDING_CREATION_VERSION or "pending_tool_call_config" not in data:
        return data
    from reflexio.config_migration import canonicalize_pending_creation_policy

    return {
        **data,
        "pending_tool_call_config": canonicalize_pending_creation_policy(
            data["pending_tool_call_config"], historical=True
        ),
    }


def _prepare_document(
    data: dict[str, Any], version: int
) -> tuple[dict[str, Any], str | None]:
    """Transform only generations older than this artifact, without publishing."""
    from reflexio.config_migration import (
        canonicalize_audit_retention_policy,
        canonicalize_custom_endpoint_policy,
        canonicalize_lineage_retention_policy,
        canonicalize_retrieval_floor_policy,
        retire_extraction_eligibility_switch,
        retire_playbook_consolidation_strategy,
        retire_profile_manual_trigger,
    )

    if version == FILE_FORMAT_VERSION:
        current = deepcopy(data)
        current.pop("playbook_optimizer_config", None)
        return current, None
    _reject_ambiguous_policy(data, version)
    if "skip_should_run_check" not in data:
        _require_canonical_eligibility(data, version)
    if version >= EXTRACTION_WINDOW_POLICY_VERSION:
        _require_prepared_extraction_windows(data, version)
    # Apply only changes introduced after this file's generation.
    # Never replay the broad historical alias converter at startup.
    canonical = deepcopy(data)
    # The retired playbook optimizer block is dropped from every generation.
    canonical.pop("playbook_optimizer_config", None)
    if version < 2 and "retrieval_floor" in canonical:
        canonical["retrieval_floor"] = canonicalize_retrieval_floor_policy(
            canonical["retrieval_floor"]
        )
    if version < 3 and "governance_retention" in canonical:
        canonical["governance_retention"] = canonicalize_audit_retention_policy(
            canonical["governance_retention"]
        )
    if "skip_should_run_check" in canonical:
        canonical, historical_model = retire_extraction_eligibility_switch(canonical)
    else:
        canonical = canonicalize_custom_endpoint_policy(canonical)
        historical_model = None
    if version < 8 and "user_playbook_extractor_config" in canonical:
        canonical["user_playbook_extractor_config"] = (
            retire_playbook_consolidation_strategy(
                canonical["user_playbook_extractor_config"]
            )
        )
    if (
        version < SINGLE_OWNER_EXECUTION_VERSION
        and "pending_tool_call_config" in canonical
    ):
        from reflexio.pending_tool_policy import strip_legacy_pending_tool_timing

        canonical["pending_tool_call_config"] = strip_legacy_pending_tool_timing(
            canonical["pending_tool_call_config"]
        )
    if version < LINEAGE_RETENTION_VERSION and "lineage_gc" in canonical:
        canonical["lineage_gc"] = canonicalize_lineage_retention_policy(
            canonical["lineage_gc"], historical=True
        )
    if version < STORAGE_QUEUE_BUDGET_VERSION:
        storage = canonical.get("storage_config")
        if isinstance(storage, dict) and storage.get("type") == "postgres":
            from reflexio.config_migration import retire_storage_queue_policy

            canonical["storage_config"] = retire_storage_queue_policy(storage)
    canonical = _prepare_pending_creation(canonical, version)
    if version < EXTRACTION_WINDOW_POLICY_VERSION:
        from reflexio.extraction_window_migration import (
            convert_canonical_legacy_extraction_windows,
        )

        canonical = convert_canonical_legacy_extraction_windows(canonical)
    if version < PROFILE_EXECUTION_POLICY_VERSION:
        canonical = retire_profile_manual_trigger(canonical)
    _require_canonical_eligibility(canonical, FILE_FORMAT_VERSION)
    return canonical, historical_model


def _retain_eligibility_route(
    previous: dict[str, Any] | None,
    candidate: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    from reflexio.config_migration import retained_eligibility_route

    previous_llm = previous.get("llm_config") if previous is not None else None
    selected_llm = candidate.get("llm_config")
    route = retained_eligibility_route(
        previous_llm.get("should_run_model_name")
        if isinstance(previous_llm, dict)
        else None,
        selected_llm.get("should_run_model_name")
        if isinstance(selected_llm, dict)
        else None,
        metadata.get("legacy_eligibility_model"),
    )
    if route is None:
        metadata.pop("legacy_eligibility_model", None)
    else:
        metadata["legacy_eligibility_model"] = route


def _retain_config_original(target: Path, original: bytes, digest: str) -> None:
    root = target.parent / ".config-migrations"
    if root.is_symlink():
        raise StoredConfigurationError(
            "Configuration backup directory must not be a link"
        )
    root.mkdir(mode=0o700, exist_ok=True)
    _sync_directory(root.parent)
    directory = root / target.name
    if directory.is_symlink():
        raise StoredConfigurationError(
            "Configuration backup directory must not be a link"
        )
    directory.mkdir(mode=0o700, exist_ok=True)
    _sync_directory(root)
    backup = directory / f"{digest}.json"
    if backup.is_symlink() or (backup.exists() and not backup.is_file()):
        raise StoredConfigurationError("Configuration backup must be a regular file")
    if (
        not _publish_bytes(backup, original, create_only=True)
        and backup.read_bytes() != original
    ):
        raise StoredConfigurationError(
            "Saved configuration original does not match its receipt"
        )


def _admit_storage_transition(
    admit: Callable[[dict[str, Any]], None] | None,
    source: dict[str, Any] | None,
    candidate: dict[str, Any],
    *,
    incompatible: bool,
) -> None:
    """One admission rule for generation upgrades, first publication and retargeting."""
    if admit is None:
        return
    if source is not None:
        if not incompatible and source.get("storage_config") == candidate.get(
            "storage_config"
        ):
            return
        admit(deepcopy(source))
    if source is None or source != candidate:
        admit(deepcopy(candidate))


class LocalConfigFile:
    """Serialize cooperating writers and preserve exact originals on upgrade."""

    def __init__(
        self,
        path: Path | str,
        *,
        validator: Callable[[dict[str, Any]], object] | None = None,
    ):
        self.path = Path(path)
        # A schema owner validates without mutating the raw document. Local
        # enterprise storage has a different implicit-storage contract.
        self._schema_validator = (
            validator if validator is not None else _validate_sdk_document
        )

    def _validate(self, data: dict[str, Any]) -> None:
        # Physical file invariants belong to this owner even when a caller
        # supplies a different logical schema validator.
        _require_prepared_storage_queue(data)
        _require_prepared_extraction_windows(data, FILE_FORMAT_VERSION)
        _require_canonical_eligibility(data, FILE_FORMAT_VERSION)
        self._schema_validator(data)

    def _target(self) -> Path:
        for part in (self.path, *self.path.parents):
            if part.is_symlink() and not part.exists():
                raise StoredConfigurationError(
                    "Saved configuration link has a missing target; restore it before starting"
                )
        return self.path.resolve()

    def _read_snapshot(self) -> tuple[dict[str, Any], dict[str, Any]]:
        target = self._target()
        if target.exists() and not target.is_file():
            raise StoredConfigurationError("Saved configuration must be a regular file")
        return _decode(target.read_bytes())

    def _read_current(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read strict runtime policy and its storage-owned upgrade evidence."""
        document, metadata = self._read_snapshot()
        _require_prepared_pending_creation(document, metadata.get("version", 0))
        _require_prepared_storage_queue(document)
        _reject_ambiguous_output_policy(document, metadata.get("version", 0))
        _reject_ambiguous_evaluation_model(document, metadata.get("version", 0))
        _require_prepared_extraction_windows(document, metadata.get("version", 0))
        _require_prepared_profile_execution(metadata.get("version", 0))
        _require_canonical_eligibility(document, metadata.get("version", 0))
        return document, metadata

    def read_document(self) -> dict[str, Any]:
        """Read the configuration document without exposing file metadata."""
        return self._read_current()[0]

    def read_document_with_eligibility_evidence(
        self,
    ) -> tuple[dict[str, Any], str | None]:
        """Read the document and historical gate route from one snapshot."""
        document, metadata = self._read_current()
        return document, metadata.get("legacy_eligibility_model")

    def read_config(self) -> Config:
        """Load the OSS model with storage-owned historical routing evidence."""
        from reflexio.models.config_schema import validate_stored_config

        document, legacy_model = self.read_document_with_eligibility_evidence()
        return validate_stored_config(document, legacy_eligibility_model=legacy_model)

    def _read_conversion_snapshot(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read historical policy only for an explicitly selected offline conversion.

        Future/foreign formats still refuse; unlike runtime loading, conversion
        may deliberately adopt a formerly ignored canonical spelling. Unchanged
        historical lifetime fields resolve before their generation is discarded.
        """
        document, metadata = self._read_snapshot()
        version = metadata.get("version", 0)
        _reject_ignored_extraction_windows(document, version)
        if version >= EXTRACTION_WINDOW_POLICY_VERSION:
            _require_prepared_extraction_windows(document, version)
        if version == FILE_FORMAT_VERSION:
            self._validate(document)
        if version < PROFILE_EXECUTION_POLICY_VERSION:
            from reflexio.config_migration import retire_profile_manual_trigger

            # Validate dormant historical cadence before losing the physical
            # generation. Logical conversion resolves old geometry before it
            # projects the actual mode; do not install zero before that step.
            retire_profile_manual_trigger(document)
        # Resolve pending creation consent while its physical generation is available.
        return _prepare_pending_creation(document, version), metadata

    def read_document_for_conversion(self) -> dict[str, Any]:
        """Read historical policy for inspection without rewriting the saved file."""
        return self._read_conversion_snapshot()[0]

    def read_conversion_document_with_eligibility_evidence(
        self,
    ) -> tuple[dict[str, Any], str | None]:
        """Prepare a copy for offline conversion, retaining historical route evidence."""
        from reflexio.config_migration import retire_extraction_eligibility_switch

        document, metadata = self._read_conversion_snapshot()
        version = metadata.get("version", 0)

        if "skip_should_run_check" not in document:
            _require_canonical_eligibility(document, version)
        current, historical_model = retire_extraction_eligibility_switch(document)
        return (
            current,
            historical_model or metadata.get("legacy_eligibility_model"),
        )

    def publish_document(
        self,
        document: str | Config,
        *,
        create_only: bool = False,
        admit: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        """Publish a full replacement, attaching committed evidence to typed callers."""
        config = None if isinstance(document, str) else document
        serialized = (
            document if isinstance(document, str) else document.model_dump_json()
        )
        data, supplied_metadata = _decode(serialized.encode("utf-8"))
        # Unmarked full replacements explicitly select current logical policy.
        # An envelope declaring an old physical generation cannot relabel it.
        supplied_version = supplied_metadata.get("version", FILE_FORMAT_VERSION)
        _require_prepared_pending_creation(data, supplied_version)
        _require_prepared_extraction_windows(data, supplied_version)
        _reject_ambiguous_evaluation_model(data, supplied_version)
        _require_prepared_profile_execution(supplied_version)
        _require_current_eligibility_generation(supplied_version)
        _require_canonical_eligibility(data, supplied_version)
        self._validate(data)
        target = self._target()
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with FileLock(f"{target}.lock", timeout=30, mode=0o600):
            if create_only and target.exists():
                return False
            original = target.read_bytes() if target.exists() else None
            metadata: dict[str, Any] = {"version": FILE_FORMAT_VERSION}
            previous = None
            source_version = 0
            if original is not None:
                if not target.is_file():
                    raise StoredConfigurationError(
                        "Saved configuration must be a regular file"
                    )
                previous, metadata = _decode(original)
                source_version = metadata.get("version", 0)
                metadata = {**metadata, "version": FILE_FORMAT_VERSION}
            if admit is not None or (
                previous is not None and "skip_should_run_check" in previous
            ):
                if (
                    previous is not None
                    and source_version < EVALUATION_MODEL_POLICY_VERSION
                    and isinstance(previous_llm := previous.get("llm_config"), dict)
                ):
                    # Storage admission needs the old dataset, not an
                    # ambiguous role value from the replaced document.
                    previous_llm.pop("evaluation_model_name", None)
                prepared, historical_model = (
                    _prepare_document(previous, source_version)
                    if previous is not None
                    else (None, None)
                )
                if historical_model is not None:
                    metadata["legacy_eligibility_model"] = historical_model
                previous = prepared
                _admit_storage_transition(
                    admit,
                    prepared,
                    data,
                    incompatible=source_version < FILE_FORMAT_VERSION,
                )
            _retain_eligibility_route(previous, data, metadata)
            if (
                config is not None
                and config.extraction_eligibility_disabled
                and config._legacy_eligibility_write is not None
            ):
                model = config._legacy_eligibility_write.model
                if model is None:
                    metadata.pop("legacy_eligibility_model", None)
                else:
                    metadata["legacy_eligibility_model"] = model
            if original is not None and source_version < FILE_FORMAT_VERSION:
                digest = hashlib.sha256(original).hexdigest()
                metadata["original_sha256"] = digest
                encoded = encode_local_config_document(data, metadata)
                _retain_config_original(target, original, digest)
            else:
                encoded = encode_local_config_document(data, metadata)
            if (
                self._target() != target
                or (target.read_bytes() if target.exists() else None) != original
            ):
                raise StoredConfigurationError(
                    "Saved configuration changed during publication; retry the write"
                )
            published = _publish_bytes(
                target, encoded.encode(), create_only=create_only
            )
            if published and config is not None:
                config._legacy_eligibility_write = None
                config._legacy_eligibility_model = metadata.get(
                    "legacy_eligibility_model"
                )
            return published

    def edit_document(self, edit: Callable[[dict[str, Any]], None]) -> bool:
        """Apply a storage-only edit to the latest strict raw snapshot.

        Callbacks run synchronously under the publication lock and must not do
        external I/O. Explicit full replacements keep their separate semantics.
        """
        target = self._target()
        if not target.is_file():
            raise StoredConfigurationError("Saved configuration must be a regular file")
        with FileLock(f"{target}.lock", timeout=30, mode=0o600):
            original = target.read_bytes()
            data, metadata = _decode(original)
            version = metadata.get("version", 0)
            _require_prepared_pending_creation(data, version)
            _reject_ambiguous_policy(data, version)
            _require_prepared_extraction_windows(data, version)
            _require_prepared_profile_execution(version)
            _require_current_eligibility_generation(version)
            _require_canonical_eligibility(data, version)
            self._validate(data)
            edit(data)
            self._validate(data)
            previous, _ = _decode(original)
            if data == previous:
                return False
            if self._target() != target or target.read_bytes() != original:
                raise StoredConfigurationError(
                    "Saved configuration changed during editing; retry the write"
                )
            _retain_eligibility_route(previous, data, metadata)
            encoded = encode_local_config_document(data, metadata)
            return _publish_bytes(target, encoded.encode())

    def prepare(
        self,
        *,
        edit: Callable[[dict[str, Any], int], None] | None = None,
        initial_document: dict[str, Any] | None = None,
        admit: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        """Upgrade an older generation before serving, retaining its original bytes.

        The launcher must stop old serving writers first. A pure edit callback
        can select storage from the observed source generation under this same
        lock, before the upgraded file is published. An initial logical document
        is used only for a missing file. Edit callbacks must perform no external I/O.
        The separate admission check may read storage, never write it. It runs
        under this file lock before backups or incompatible metadata publication.
        The lock serializes current product writers; observed source/link edits
        still refuse publication, including an otherwise unchanged callback.
        """
        target = self._target()
        if not target.exists() and initial_document is None:
            if edit is not None:
                raise StoredConfigurationError(
                    "Saved configuration disappeared before editing; retry startup"
                )
            return False
        if target.exists() and not target.is_file():
            raise StoredConfigurationError("Saved configuration must be a regular file")
        if initial_document is not None:
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with FileLock(f"{target}.lock", timeout=30, mode=0o600):
            original = target.read_bytes() if target.exists() else None
            metadata: dict[str, Any]
            if original is None:
                if initial_document is None:
                    raise StoredConfigurationError(
                        "Saved configuration disappeared during preparation; retry startup"
                    )
                data, _ = _decode(encode_config_document(initial_document).encode())
                metadata = {"version": FILE_FORMAT_VERSION}
            else:
                data, metadata = _decode(original)
            version = metadata.get("version", 0)
            if version == FILE_FORMAT_VERSION:
                self._validate(data)
            canonical, historical_model = _prepare_document(data, version)
            if historical_model is not None:
                metadata["legacy_eligibility_model"] = historical_model
            source = deepcopy(canonical)
            if edit is not None:
                edit(canonical, version)
            self._validate(canonical)
            _retain_eligibility_route(source, canonical, metadata)
            _admit_storage_transition(
                admit,
                source if original is not None else None,
                canonical,
                # Every new generation must admit the retained dataset before
                # publishing, even if its storage settings have not changed.
                incompatible=version < FILE_FORMAT_VERSION,
            )
            # A current-generation file that still carries the retired optimizer
            # block is rewritten through the backup path, so its saved policy
            # stays recoverable for rollback to the previous SDK.
            retired_block = "playbook_optimizer_config" in data
            if (version == FILE_FORMAT_VERSION and not retired_block) or (
                original is None
            ):
                if (
                    self._target() != target
                    or (target.read_bytes() if target.exists() else None) != original
                ):
                    raise StoredConfigurationError(
                        "Saved configuration changed during preparation; retry startup"
                    )
                if original is not None and canonical == data:
                    return False
                encoded = encode_local_config_document(canonical, metadata).encode()
                if not _publish_bytes(target, encoded, create_only=original is None):
                    raise StoredConfigurationError(
                        "Saved configuration changed during preparation; retry startup"
                    )
                return True
            digest = hashlib.sha256(original).hexdigest()
            encoded = encode_local_config_document(
                canonical, {**metadata, "original_sha256": digest}
            ).encode()
            _retain_config_original(target, original, digest)
            if self._target() != target or target.read_bytes() != original:
                raise StoredConfigurationError(
                    "Saved configuration changed during preparation; retry startup"
                )
            _publish_bytes(target, encoded)
            return True
