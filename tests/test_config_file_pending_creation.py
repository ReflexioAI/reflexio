"""Skipped-generation preparation preserves consent and exact recovery bytes."""

import hashlib
import json

import pytest

from reflexio.config_env import StoredConfigurationError
from reflexio.config_file import (
    EXTRACTION_WINDOW_POLICY_VERSION,
    FILE_FORMAT_VERSION,
    PROFILE_EXECUTION_POLICY_VERSION,
    LocalConfigFile,
)
from reflexio.models.config_schema import validate_stored_config

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("version", range(EXTRACTION_WINDOW_POLICY_VERSION))
@pytest.mark.parametrize(
    "operation", ["raw", "storage", "configurator", "bootstrap", "edit"]
)
def test_unprepared_history_cannot_be_read_or_stamped_by_unrelated_edit(
    tmp_path, version, operation
):
    from reflexio.cli.bootstrap_config import load_storage_from_config
    from reflexio.server.services.configurator.configurator import DefaultConfigurator
    from reflexio.server.services.configurator.local_file_config_storage import (
        LocalFileConfigStorage,
    )

    storage = LocalFileConfigStorage("consent", base_dir=str(tmp_path))
    path = tmp_path / "configs/config_consent.json"
    path.parent.mkdir()
    document = {
        "storage_config": {"type": "sqlite", "db_path": None},
        "pending_tool_call_config": {"pending_ttl_seconds": 37},
    }
    if version:
        document["_reflexio_config_file"] = {"version": version}
    original = json.dumps(document).encode()
    path.write_bytes(original)
    owner = LocalConfigFile(path)
    edits = []

    def change_storage(data):
        edits.append(True)
        data["storage_config"]["db_path"] = "selected.sqlite"

    def invoke():
        if operation == "raw":
            return owner.read_document()
        if operation == "storage":
            return storage.load_config()
        if operation == "configurator":
            return DefaultConfigurator("consent", base_dir=str(tmp_path))
        if operation == "bootstrap":
            return load_storage_from_config("consent", base_dir=str(tmp_path))
        return owner.edit_document(change_storage)

    if version < 13:
        with pytest.raises(StoredConfigurationError, match="pending_tool_call_config"):
            invoke()
        assert path.read_bytes() == original and edits == []
        assert not (tmp_path / "configs/.config-migrations").exists()
    else:
        with pytest.raises(StoredConfigurationError, match="generation15"):
            invoke()
        assert path.read_bytes() == original and edits == []
        assert owner.prepare()
        prepared = path.read_bytes()
        invoke()
        assert (
            owner.read_document()["pending_tool_call_config"]["pending_ttl_seconds"]
            == 37
        )
        if operation != "edit":
            assert path.read_bytes() == prepared


@pytest.mark.parametrize("version", range(1, FILE_FORMAT_VERSION + 1))
def test_full_replacement_cannot_silently_relabel_supplied_historical_envelope(
    tmp_path, version
):
    path = tmp_path / "config.json"
    original = b'{"storage_config":null}'
    path.write_bytes(original)
    document = json.dumps(
        {
            "storage_config": None,
            "pending_tool_call_config": {"pending_ttl_seconds": 37},
            "_reflexio_config_file": {"version": version},
        }
    )
    owner = LocalConfigFile(path)
    if version < 13:
        with pytest.raises(StoredConfigurationError, match="pending_tool_call_config"):
            owner.publish_document(document)
        assert path.read_bytes() == original
    elif version < EXTRACTION_WINDOW_POLICY_VERSION:
        with pytest.raises(StoredConfigurationError, match="generation15"):
            owner.publish_document(document)
        assert path.read_bytes() == original
    elif version < PROFILE_EXECUTION_POLICY_VERSION:
        with pytest.raises(StoredConfigurationError, match="generation17"):
            owner.publish_document(document)
        assert path.read_bytes() == original
    elif version < FILE_FORMAT_VERSION:
        with pytest.raises(StoredConfigurationError, match="generation18"):
            owner.publish_document(document)
        assert path.read_bytes() == original
    else:
        assert owner.publish_document(document)
        assert (
            owner.read_document()["pending_tool_call_config"]["pending_ttl_seconds"]
            == 37
        )


@pytest.mark.parametrize("version", range(14))
def test_offline_copy_preserves_generation_owned_creation_consent(tmp_path, version):
    from typer.testing import CliRunner

    from reflexio.cli.app import create_app

    source, destination = tmp_path / "source.json", tmp_path / "current.json"
    document = {
        "storage_config": None,
        "pending_tool_call_config": {"pending_ttl_seconds": 37},
    }
    if version:
        document["_reflexio_config_file"] = {"version": version}
    original = json.dumps(document).encode()
    source.write_bytes(original)
    result = CliRunner().invoke(
        create_app(),
        ["config", "upgrade-file", str(source), "--output", str(destination)],
    )
    assert result.exit_code == 0, result.output
    assert source.read_bytes() == original
    converted = LocalConfigFile(destination).read_document()
    assert converted["pending_tool_call_config"]["pending_ttl_seconds"] == (
        37 if version == 13 else 0
    )
    assert (
        json.loads(destination.read_bytes())["_reflexio_config_file"]["version"]
        == FILE_FORMAT_VERSION
    )
    assert LocalConfigFile(destination).prepare() is False


@pytest.mark.parametrize("version", range(13))
@pytest.mark.parametrize("enabled,expected", [(False, 0), (True, 37)])
def test_historical_creation_prepares_once_and_preserves_original(
    tmp_path, version, enabled, expected
):
    path = tmp_path / "config.json"
    source = {
        "storage_config": None,
        "pending_tool_call_config": {
            "enabled": enabled,
            "pending_ttl_seconds": 37,
            "tool_overrides": {"ask_human": {"pending_ttl_seconds": 53}},
        },
        "opaque": {"keep": [17, False]},
    }
    if version:
        source["_reflexio_config_file"] = {"version": version}
    original = json.dumps(source).encode()
    path.write_bytes(original)
    owner = LocalConfigFile(path)
    assert owner.prepare() is True
    document = owner.read_document()
    assert document["pending_tool_call_config"]["pending_ttl_seconds"] == expected
    assert "enabled" not in document["pending_tool_call_config"]
    assert document["opaque"] == source["opaque"]
    assert validate_stored_config(document).pending_tool_call_config.for_tool(
        "ask_human"
    ).pending_ttl_seconds == (53 if enabled else 0)
    digest = hashlib.sha256(original).hexdigest()
    assert (
        tmp_path / ".config-migrations/config.json" / f"{digest}.json"
    ).read_bytes() == original
    prepared = path.read_bytes()
    assert (
        json.loads(prepared)["_reflexio_config_file"]["version"] == FILE_FORMAT_VERSION
    )
    assert owner.prepare() is False and path.read_bytes() == prepared


@pytest.mark.parametrize(
    "policy",
    [
        {"enabled": False, "pending_ttl_seconds": 0},
        {"enabled": True, "pending_ttl_seconds": -1},
        {"pending_ttl_seconds": 0},
        {"enabled": "PRIVATE_INVALID_SWITCH", "pending_ttl_seconds": 37},
    ],
)
def test_invalid_old_creation_keeps_original_without_backup(tmp_path, policy):
    path = tmp_path / "config.json"
    original = json.dumps(
        {"storage_config": None, "pending_tool_call_config": policy}
    ).encode()
    path.write_bytes(original)
    with pytest.raises(StoredConfigurationError) as error:
        LocalConfigFile(path).prepare()
    assert "PRIVATE_INVALID_SWITCH" not in str(error.value)
    assert path.read_bytes() == original
    assert not (tmp_path / ".config-migrations").exists()


def test_current_format_does_not_replay_old_implicit_opt_out(tmp_path):
    from reflexio.config_file import encode_local_config_document

    path = tmp_path / "config.json"
    original = encode_local_config_document(
        {
            "storage_config": None,
            "pending_tool_call_config": {"pending_ttl_seconds": 37},
        }
    ).encode()
    path.write_bytes(original)
    assert LocalConfigFile(path).prepare() is False
    assert path.read_bytes() == original
    assert (
        LocalConfigFile(path).read_document()["pending_tool_call_config"][
            "pending_ttl_seconds"
        ]
        == 37
    )


def test_actual_generation_12_reader_refuses_new_creation_format(tmp_path):
    import re
    import runpy
    from pathlib import Path

    from reflexio.config_document import decode_config_document

    old_decode = runpy.run_path(
        str(Path(__file__).parent / "fixtures/config_file_v12_reader.txt"),
        init_globals={
            "FILE_FORMAT_VERSION": 12,
            "_METADATA_KEY": "_reflexio_config_file",
            "decode_config_document": decode_config_document,
            "StoredConfigurationError": StoredConfigurationError,
            "re": re,
        },
    )["_decode"]
    path = tmp_path / "config.json"
    original = b'{"_reflexio_config_file":{"version":12},"storage_config":null,"pending_tool_call_config":{"enabled":true,"pending_ttl_seconds":37}}'
    assert old_decode(original)[1]["version"] == 12
    path.write_bytes(original)
    assert LocalConfigFile(path).prepare() is True
    with pytest.raises(
        StoredConfigurationError,
        match="Unrecognized local configuration file generation",
    ):
        old_decode(path.read_bytes())
