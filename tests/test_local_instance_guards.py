"""Local-instance records and SQLite paths fail closed on anything unexpected."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from reflexio import local_instance
from reflexio.local_instance import LocalInstanceError

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")


@pytest.fixture
def home(monkeypatch, tmp_path) -> Path:
    monkeypatch.setenv("REFLEXIO_LOG_DIR", str(tmp_path))
    return tmp_path / ".reflexio"


@pytest.mark.parametrize(
    ("org_id", "valid"),
    [
        ("self-host-org", True),
        ("A1.b_c-d", True),
        ("a" * 64, True),
        ("a" * 65, False),
        ("-leading", False),
        ("../escape", False),
        ("", False),
    ],
)
def test_org_ids_must_be_safe_filename_components(org_id, valid):
    assert local_instance.is_valid_local_org_id(org_id) is valid


# --- binding records -----------------------------------------------------------


def _record(tmp_path: Path, content: bytes | str) -> Path:
    path = tmp_path / "instances" / "binding.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def test_valid_binding_record_names_its_organization(tmp_path):
    path = _record(tmp_path, json.dumps({"org_id": "acme"}))

    assert local_instance._read_binding(path) == "acme"


def test_absent_binding_record_means_unbound(tmp_path):
    assert local_instance._read_binding(tmp_path / "instances" / "none.json") is None


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"org_id": "acme", "extra": 1}),
        json.dumps({"org_id": 7}),
        json.dumps({"org_id": "../escape"}),
        json.dumps(["acme"]),
    ],
)
def test_binding_record_with_unexpected_shape_is_refused(tmp_path, content):
    with pytest.raises(LocalInstanceError, match="invalid organization"):
        local_instance._read_binding(_record(tmp_path, content))


def test_unreadable_binding_record_is_refused(tmp_path):
    with pytest.raises(LocalInstanceError, match="Could not read"):
        local_instance._read_binding(_record(tmp_path, b"{not json"))


def test_linked_binding_record_or_directory_is_refused(tmp_path):
    target = _record(tmp_path, json.dumps({"org_id": "acme"}))
    linked_record = target.with_name("linked.json")
    linked_record.symlink_to(target)
    linked_directory = tmp_path / "linked-instances"
    linked_directory.symlink_to(target.parent)

    for path in (linked_record, linked_directory / target.name):
        with pytest.raises(LocalInstanceError, match="must not be linked"):
            local_instance._read_binding(path)


def test_binding_record_that_is_a_directory_is_refused(tmp_path):
    path = tmp_path / "instances" / "binding.json"
    path.mkdir(parents=True)

    # Refused either way; LocalInstanceError subclasses ValueError, so the
    # "regular file" refusal is reported through the unreadable-record path.
    with pytest.raises(LocalInstanceError):
        local_instance._read_binding(path)


# --- saved configuration path ----------------------------------------------------


def test_config_path_requires_a_valid_org_and_an_existing_regular_file(home):
    configs = home / "configs"
    configs.mkdir(parents=True)
    saved = configs / "config_acme.json"
    saved.write_text("{}")

    assert local_instance._config_file("acme") == saved.resolve()
    with pytest.raises(LocalInstanceError, match="invalid organization"):
        local_instance._config_file("../acme")
    with pytest.raises(LocalInstanceError, match="existing saved"):
        local_instance._config_file("missing")
    expected = (configs / "config_fresh.json").resolve()
    assert local_instance._config_file("fresh", require_exists=False) == expected

    (configs / "config_folder.json").mkdir()
    with pytest.raises(LocalInstanceError, match="existing saved"):
        local_instance._config_file("folder", require_exists=False)


# --- SQLite paths ----------------------------------------------------------------


@pytest.mark.parametrize("db_path", [None, "relative/reflexio.db"])
def test_bound_sqlite_requires_its_saved_absolute_path(db_path):
    with pytest.raises(LocalInstanceError, match="absolute path"):
        local_instance.verify_bound_sqlite_storage("acme", db_path)


def test_bound_sqlite_owned_by_another_org_is_refused(tmp_path, monkeypatch):
    from reflexio.server.services.storage.sqlite_storage import _dataset_path

    def foreign_owner(path, org_id):
        raise _dataset_path.DatasetIdentityError("dataset belongs to another org")

    monkeypatch.setattr(_dataset_path, "verify_existing_dataset_owner", foreign_owner)

    with pytest.raises(LocalInstanceError, match="another org"):
        local_instance.verify_bound_sqlite_storage("acme", str(tmp_path / "x.db"))


def test_unclaimed_dataset_is_claimed_only_when_asked(tmp_path, monkeypatch):
    from reflexio.server.services.storage.sqlite_storage import (
        _dataset_path,
        _learning_policy_authority,
    )

    claimed = []

    def unclaimed(path, org_id):
        raise _dataset_path.UnclaimedDatasetError("no owner yet")

    monkeypatch.setattr(_dataset_path, "verify_existing_dataset_owner", unclaimed)
    monkeypatch.setattr(
        _learning_policy_authority,
        "claim_existing_first_dataset",
        lambda path, org_id: claimed.append((path, org_id)),
    )
    db_path = tmp_path / "x.db"

    with pytest.raises(LocalInstanceError, match="no owner yet"):
        local_instance.verify_bound_sqlite_storage("acme", str(db_path))
    assert claimed == []

    local_instance.verify_bound_sqlite_storage(
        "acme", str(db_path), establish_claim=True
    )
    assert claimed == [(db_path, "acme")]


def test_prepared_document_without_storage_needs_no_sqlite_check():
    local_instance.verify_bound_config_storage("acme", {})
    local_instance.verify_bound_config_storage("acme", {"storage_config": None})


def test_first_install_sqlite_path_must_be_absolute_and_unlinked(tmp_path):
    config = tmp_path / "config_acme.json"
    real = tmp_path / "real.db"
    real.touch()
    linked = tmp_path / "linked.db"
    linked.symlink_to(real)

    with pytest.raises(LocalInstanceError, match="absolute name"):
        local_instance._prepare_first_sqlite_config("acme", config, Path("relative.db"))
    with pytest.raises(LocalInstanceError, match="must not be a link"):
        local_instance._prepare_first_sqlite_config("acme", config, linked)
    assert not config.exists()


def test_prepared_sqlite_document_with_a_relative_path_is_refused():
    with pytest.raises(LocalInstanceError, match="absolute path"):
        local_instance.verify_bound_config_storage(
            "acme", {"storage_config": {"db_path": "relative/reflexio.db"}}
        )
