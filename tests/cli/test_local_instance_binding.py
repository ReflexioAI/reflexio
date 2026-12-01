"""Local binding preserves existing installation and storage ownership."""

import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from fastapi import APIRouter, Depends
from fastapi.testclient import TestClient

from reflexio.cli.bootstrap_config import default_config_path
from reflexio.config_file import encode_local_config_document
from reflexio.local_instance import (
    LocalInstanceError,
    bind_local_instance,
    configured_local_org_id,
    prepare_local_sqlite_instance,
)
from reflexio.server import api, auth
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage


@pytest.fixture
def installation(monkeypatch, tmp_path):
    monkeypatch.setenv("REFLEXIO_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("REFLEXIO_ENV_FILE", str(tmp_path / "plugin.env"))
    return tmp_path / ".reflexio"


def _config(root, org, storage):
    path = root / "configs" / f"config_{org}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encode_local_config_document({"storage_config": storage}))
    return path


def _dataset(path, org):
    path.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteStorage(org_id=org, db_path=str(path))
    store.conn.close()
    # Explicit historical SQLite paths do not claim themselves. Use the
    # real storage ownership writer when seeding an already admitted store.
    from reflexio.server.services.storage.sqlite_storage._dataset_path import (
        claim_or_read_identity,
    )

    assert claim_or_read_identity(path, org) == org
    return path


def test_saved_binding_reopens_dataset_in_cli_and_app(installation, monkeypatch):
    db = _dataset(installation / "data" / "reflexio.db", "plugin")
    original = _config(installation, "plugin", {"type": "sqlite", "db_path": str(db)})
    before_cfg, before_db = original.read_bytes(), db.read_bytes()

    assert bind_local_instance("plugin") == "plugin"
    assert configured_local_org_id() == bind_local_instance() == "plugin"
    assert default_config_path() == original
    assert original.read_bytes() == before_cfg
    assert db.read_bytes() == before_db

    routes = APIRouter()

    @routes.get("/test-bound-instance")
    def identity(org_id: str = Depends(auth.default_get_org_id)) -> str:
        return org_id

    app = api.create_app(additional_routers=[routes], mount_data_plane=False)
    assert TestClient(app).get("/test-bound-instance").json() == "plugin"

    monkeypatch.setenv("REFLEXIO_DEFAULT_ORG_ID", "unrelated")
    with pytest.raises(ValueError, match="Removed env.*REFLEXIO_DEFAULT_ORG_ID"):
        api.create_app()
    api.create_app(get_org_id=lambda: "authenticated")


def test_implicit_legacy_file_stays_selected_if_a_derived_file_appears_later(
    installation, monkeypatch
):
    import reflexio.server as runtime

    root = installation / "data"
    monkeypatch.setattr(runtime, "LOCAL_STORAGE_PATH", str(root))
    legacy = _dataset(root / "reflexio.db", "plugin")
    original = _config(installation, "plugin", {"type": "sqlite"})
    before_db = legacy.read_bytes()

    assert bind_local_instance("plugin") == "plugin"
    assert str(legacy) in original.read_text()
    _dataset(root / "reflexio_plugin.db", "plugin")
    assert configured_local_org_id() == "plugin"
    assert legacy.read_bytes() == before_db

    legacy.rename(root / "retained.db")
    with pytest.raises(LocalInstanceError, match="file is missing"):
        configured_local_org_id()


@pytest.mark.parametrize("ownership", ["foreign", "unclaimed"])
def test_binding_refuses_an_unverified_sqlite_file(installation, ownership):
    db = installation / "data" / "reflexio.db"
    if ownership == "foreign":
        _dataset(db, "other")
    else:
        db.parent.mkdir(parents=True)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE existing_data (body TEXT)")
    original = _config(installation, "plugin", {"type": "sqlite", "db_path": str(db)})
    before_cfg, before_db = original.read_bytes(), db.read_bytes()

    with pytest.raises(
        LocalInstanceError, match="different organization|no matching creation proof"
    ):
        bind_local_instance("plugin")
    assert not list((installation / "instances").glob("*.json"))
    assert original.read_bytes() == before_cfg
    assert db.read_bytes() == before_db


@pytest.mark.parametrize(
    "case", ["original", "copy", "foreign creator", "foreign rows"]
)
def test_explicit_file_claim_requires_untouched_creation_scope(installation, case):
    db = installation / "data" / "original.db"
    store = SQLiteStorage(
        org_id="other" if case == "foreign creator" else "plugin", db_path=str(db)
    )
    with store.conn:
        store.conn.execute("CREATE TABLE retained (org_id TEXT NOT NULL, body TEXT)")
        store.conn.execute(
            "INSERT INTO retained VALUES (?, 'existing content')",
            ("other" if case == "foreign rows" else "plugin",),
        )
    store.conn.close()
    if case == "copy":
        copied = db.with_name("copied.db")
        shutil.copyfile(db, copied)
        db = copied
    config = _config(installation, "plugin", {"type": "sqlite", "db_path": str(db)})
    before_config, before_db = config.read_bytes(), db.read_bytes()

    def snapshot():
        with closing(sqlite3.connect(db)) as conn:
            return (
                conn.execute("SELECT org_id, body FROM retained").fetchall(),
                conn.execute(
                    "SELECT authority FROM _learning_policy_authority"
                ).fetchall(),
                conn.execute(
                    "SELECT name, sql FROM sqlite_schema "
                    "WHERE tbl_name <> '_dataset_identity' ORDER BY name"
                ).fetchall(),
            )

    before_data = snapshot()
    if case == "original":
        assert bind_local_instance("plugin") == "plugin"
        assert snapshot() == before_data
        with closing(sqlite3.connect(db)) as conn:
            assert conn.execute("SELECT org_id FROM _dataset_identity").fetchall() == [
                ("plugin",)
            ]
            assert configured_local_org_id() == "plugin"
        claimed = db.read_bytes()
        assert bind_local_instance() == "plugin"
        assert db.read_bytes() == claimed
    else:
        with pytest.raises(
            LocalInstanceError,
            match="no matching creation proof|different organization",
        ):
            bind_local_instance("plugin")
        assert not list((installation / "instances").glob("*.json"))
        assert snapshot() == before_data
        assert db.read_bytes() == before_db
    assert config.read_bytes() == before_config


def test_two_env_addresses_keep_separate_instances_in_one_home(
    installation, monkeypatch
):
    policy = {"type": "postgres", "db_url": "postgresql://local:fixture@localhost/db"}
    _config(installation, "plugin", policy)
    _config(installation, "standalone", policy)
    first = installation.parent / "plugin.env"
    second = installation.parent / "standalone.env"
    assert bind_local_instance("plugin") == "plugin"
    monkeypatch.setenv("REFLEXIO_ENV_FILE", str(second))
    assert bind_local_instance("standalone") == "standalone"
    assert configured_local_org_id() == "standalone"
    monkeypatch.setenv("REFLEXIO_ENV_FILE", str(first))
    assert configured_local_org_id() == "plugin"


def test_worker_keeps_project_dotenv_and_its_bound_dataset_together(installation):
    database = _dataset(installation / "data" / "project.db", "project")
    _config(installation, "project", {"type": "sqlite", "db_path": str(database)})
    projects = [installation.parent / name for name in ("first", "second")]
    for project in projects:
        project.mkdir()
        (project / ".env").write_text(f"REFLEXIO_PROJECT_TEST_MARKER={project.name}\n")

    env = dict(os.environ)
    env.pop("PYTHON_DOTENV_DISABLED", None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "true"
    env.pop("REFLEXIO_PROJECT_TEST_MARKER", None)

    def run(project, script):
        return subprocess.run(  # noqa: S603 -- Isolated local worker startup.
            [sys.executable, "-c", script],
            cwd=project,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.splitlines()[-1]

    run(
        projects[0],
        "from reflexio.cli.env_loader import load_existing_reflexio_env; "
        "from reflexio.local_instance import bind_local_instance; "
        "load_existing_reflexio_env(); print(bind_local_instance('project'))",
    )
    worker = (
        "import os; from reflexio.server import api, auth; "
        "app = api.create_app(mount_data_plane=False); "
        "print(os.environ['REFLEXIO_PROJECT_TEST_MARKER'], "
        "app.dependency_overrides[auth.default_get_org_id]())"
    )
    assert run(projects[0], worker) == "first project"
    assert run(projects[1], worker) == "second self-host-org"


def test_worker_inherits_the_parent_binding_when_project_dotenv_reappears(
    installation, monkeypatch
):
    from reflexio.cli.env_loader import load_local_launch_env
    from reflexio.cli.run_services import build_backend_service, build_embedding_service

    monkeypatch.chdir(installation.parent)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    policy = {"type": "postgres", "db_url": "postgresql://local:fixture@localhost/db"}
    for org in ("project", "user"):
        _config(installation, org, policy)
    assert bind_local_instance("user") == "user"
    dotenv = installation.parent / ".env"
    dotenv.write_text("REFLEXIO_PROJECT_TEST_MARKER=project\n")
    assert bind_local_instance("project") == "project"
    dotenv.unlink()
    load_local_launch_env(provision=False)

    # The project source returns before the parent finishes preparing workers.
    dotenv.write_text("REFLEXIO_PROJECT_TEST_MARKER=replacement\n")
    load_local_launch_env()
    assert configured_local_org_id() == "user"
    backend = build_backend_service({"backend": 8061}, workers=2, reload=False)
    assert backend.env is not None
    assert build_embedding_service({"embedding": 8069}).env == backend.env
    result = subprocess.run(  # noqa: S603 -- isolated worker and fixture settings.
        [
            sys.executable,
            "-c",
            "import os; from reflexio.server import api, auth; "
            "app = api.create_app(mount_data_plane=False); "
            "print(os.environ['REFLEXIO_PROJECT_TEST_MARKER'], "
            "app.dependency_overrides[auth.default_get_org_id]())",
        ],
        cwd=installation.parent,
        env={
            **os.environ,
            **backend.env,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "REFLEXIO_PROJECT_TEST_MARKER": "inherited",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert result.stdout.splitlines()[-1] == "inherited user"


def test_project_with_a_legacy_user_binding_requires_explicit_selection(
    installation, monkeypatch
):
    monkeypatch.chdir(installation.parent)
    policy = {"type": "postgres", "db_url": "postgresql://local:fixture@localhost/db"}
    _config(installation, "plugin", policy)
    _config(installation, "self-host-org", policy)
    assert bind_local_instance("plugin") == "plugin"

    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    (installation.parent / ".env").touch()
    with pytest.raises(
        LocalInstanceError, match="needs its own local instance binding"
    ):
        configured_local_org_id()
    with pytest.raises(
        LocalInstanceError, match="needs its own local instance binding"
    ):
        bind_local_instance()
    assert bind_local_instance("plugin") == "plugin"
    assert configured_local_org_id() == "plugin"


def test_user_setup_uses_its_own_credentials_and_saved_configuration(
    installation, monkeypatch
):
    monkeypatch.chdir(installation.parent)
    # Both the parent-side bindings and the setup child select the project
    # dotenv by address, so neither may inherit a disabled loader.
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    script = """
from unittest.mock import patch
from reflexio.cli.__main__ import main

with (
    patch("sys.stdin.isatty", return_value=True),
    patch("typer.prompt", side_effect=[1, 1, "owned-setup-key"]),
    patch(
        "reflexio.cli.commands.setup_cmd._build_embedding_choices",
        return_value=[("openai", "OPENAI_API_KEY", "OpenAI")],
    ),
):
    main(["--server-url", "setup", "setup", "--", "init", "--skip-llm"])
"""

    def sqlite_config(org):
        database = _dataset(installation / "data" / f"{org}.db", org)
        return _config(installation, org, {"type": "sqlite", "db_path": str(database)})

    user = sqlite_config("user")
    project = sqlite_config("project")
    assert bind_local_instance("user") == "user"
    dotenv = installation.parent / ".env"
    project_settings = "OPENAI_API_KEY=owned-project-key\n"
    dotenv.write_text(project_settings)
    assert bind_local_instance("project") == "project"
    project_before = project.read_bytes()
    env = dict(os.environ)
    for name in ("OPENAI_API_KEY", "PYTHON_DOTENV_DISABLED", "REFLEXIO_NONINTERACTIVE"):
        env.pop(name, None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    result = subprocess.run(  # noqa: S603 -- isolated setup and fixture settings.
        [sys.executable, "-c", script],
        cwd=installation.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "text-embedding-3-small" in user.read_text()
    assert (
        'OPENAI_API_KEY="owned-setup-key"' in Path(env["REFLEXIO_ENV_FILE"]).read_text()
    )
    assert project.read_bytes() == project_before
    assert dotenv.read_text() == project_settings


def test_competing_processes_keep_the_first_binding(installation):
    policy = {"type": "postgres", "db_url": "postgresql://local:fixture@localhost/db"}
    for org in ("plugin", "standalone"):
        _config(installation, org, policy)

    argv = [
        sys.executable,
        "-m",
        "reflexio.cli",
        "--json",
        "config",
        "bind-local",
    ]
    env = {**os.environ, "PYTHON_DOTENV_DISABLED": "1"}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    # The two migrations name different organizations for the same binding.
    with (
        subprocess.Popen(  # noqa: S603 -- Fixed local CLI command and isolated fixture.
            [*argv, "plugin"],
            cwd=installation.parent,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as first,
        subprocess.Popen(  # noqa: S603 -- Fixed local CLI command and isolated fixture.
            [*argv, "standalone"],
            cwd=installation.parent,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as second,
    ):
        outcomes = [
            (*process.communicate(timeout=25), process.returncode)
            for process in (first, second)
        ]
    assert [code == 0 for _, _, code in outcomes].count(True) == 1, outcomes
    winner = "plugin" if first.returncode == 0 else "standalone"
    loser = outcomes[1 if winner == "plugin" else 0]
    assert "different organization" in loser[1]
    assert [
        record.read_text().strip()
        for record in (installation / "instances").glob("*.json")
    ] == [f'{{"org_id": "{winner}"}}']


def test_first_install_resumes_its_reservation_after_config_publication_failure(
    installation, monkeypatch
):
    from reflexio.config_file import LocalConfigFile

    db = installation / "data" / "first.db"
    original_publisher = LocalConfigFile.publish_document

    def interrupted(*_args, **_kwargs):
        raise OSError("simulated interruption before config publication")

    monkeypatch.setattr(LocalConfigFile, "publish_document", interrupted)
    with pytest.raises(LocalInstanceError, match="fresh SQLite installation"):
        prepare_local_sqlite_instance("plugin", db)
    assert not list((installation / "configs").glob("config_*.json"))
    assert not list((installation / "instances").glob("*.json"))
    inode = db.stat().st_ino

    monkeypatch.setattr(LocalConfigFile, "publish_document", original_publisher)
    assert prepare_local_sqlite_instance("plugin", db) == "plugin"
    assert configured_local_org_id() == "plugin"
    assert str(db) in default_config_path().read_text()
    assert db.stat().st_ino == inode

    # First storage open consumes the sealed reservation on the same file.
    storage = SQLiteStorage(org_id="plugin", db_path=str(db))
    try:
        assert (
            storage.conn.execute("SELECT org_id FROM _dataset_identity").fetchone()[0]
            == "plugin"
        )
    finally:
        storage.conn.close()
    assert db.stat().st_ino == inode

    db.rename(db.with_name("retained.db"))
    with pytest.raises(LocalInstanceError, match="file is missing"):
        prepare_local_sqlite_instance("plugin", db)
    assert not db.exists()


def test_first_install_never_attaches_an_unproven_existing_database(installation):
    db = _dataset(installation / "data" / "existing.db", "plugin")
    before = db.read_bytes()
    with pytest.raises(LocalInstanceError, match="fresh SQLite installation"):
        prepare_local_sqlite_instance("plugin", db)

    assert db.read_bytes() == before
    assert not list((installation / "instances").glob("*.json"))


def test_host_preparation_keeps_the_existing_saved_target(installation):
    db = _dataset(installation / "data" / "saved.db", "plugin")
    original = _config(installation, "plugin", {"type": "sqlite", "db_path": str(db)})
    before = original.read_bytes()
    unused = db.with_name("new-default.db")

    assert prepare_local_sqlite_instance("plugin", unused) == "plugin"
    assert default_config_path().read_bytes() == before
    assert not unused.exists()


def test_host_can_bind_saved_non_sqlite_config_without_a_fresh_target(installation):
    original = _config(
        installation,
        "plugin",
        {"type": "postgres", "db_url": "postgresql://local:fixture@localhost/db"},
    )
    before = original.read_bytes()
    assert prepare_local_sqlite_instance("plugin") == "plugin"
    assert default_config_path().read_bytes() == before
    assert not (installation / "data").exists()
