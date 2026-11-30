"""Explicit offline JSON conversion; never discovers an operator config path."""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path
from typing import Any

from reflexio.config_file import LocalConfigFile, encode_local_config_document
from reflexio.config_migration import canonicalize_config_document


def convert_config_file(source: Path, destination: Path) -> None:
    """Write a canonical copy atomically, retaining source bytes and metadata.

    The output records its current local-file generation; pure logical
    canonicalize_config_document remains independent of this storage format.
    The caller explicitly selects both paths. An existing destination is
    replaced; using the input itself, including a symlink to it, is rejected.
    The temporary output uses tempfile's restrictive permissions.
    """
    if source.resolve() == destination.resolve():
        raise ValueError(
            "Input and output paths must differ; keep the original configuration."
        )
    try:
        payload, historical_model = LocalConfigFile(
            source
        ).read_document_for_conversion()
        converted = canonicalize_config_document(payload)
        metadata = (
            {"legacy_eligibility_model": historical_model} if historical_model else None
        )
        encoded = encode_local_config_document(converted, metadata)
    except ValueError:
        raise ValueError(
            "Input is not a valid configuration for safe conversion."
        ) from None
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)


def _require_sqlite(document: dict[str, Any], _version: int) -> None:
    from reflexio.models.config_schema import (
        StorageConfigSQLite,
        validate_stored_config,
    )

    if not isinstance(
        validate_stored_config(document).storage_config, StorageConfigSQLite
    ):
        raise ValueError("The embedded backend requires its local SQLite instance.")


def prepare_local_config(
    org_id: str | None = None,
    *,
    base_dir: str | None = None,
    require_sqlite: bool = False,
) -> bool:
    """Prepare only the selected local org before strict startup readers.

    The serving launcher owns stopping its predecessor first. Runtime reads
    never call this method, and enterprise auth rows use their migration owner.
    """
    from reflexio.cli.bootstrap_config import default_org_id
    from reflexio.local_instance import (
        DEFAULT_ORG_ID,
        LocalInstanceError,
        bound_local_org_id_for_preparation,
        verify_bound_sqlite_storage,
    )
    from reflexio.server.services.configurator.local_file_config_storage import (
        LocalFileConfigStorage,
    )

    if not require_sqlite:
        return LocalFileConfigStorage(
            org_id or default_org_id(), base_dir=base_dir
        ).prepare_for_startup()

    bound = bound_local_org_id_for_preparation() if org_id is None else None
    storage = LocalFileConfigStorage(
        org_id or bound or DEFAULT_ORG_ID, base_dir=base_dir
    )
    initial = (
        storage.get_default_config().model_dump(mode="json")
        if bound is None and not Path(storage.config_file).exists()
        else None
    )

    def verify_storage(document: dict[str, Any]) -> None:
        if bound is not None:
            target = document.get("storage_config")
            db_path = target.get("db_path") if isinstance(target, dict) else None
            verify_bound_sqlite_storage(bound, db_path)

    updated = storage.prepare_for_startup(
        edit=_require_sqlite, initial_document=initial, verify_storage=verify_storage
    )
    if bound is not None and default_org_id() != bound:
        raise LocalInstanceError("The local instance changed during preparation.")
    return updated
