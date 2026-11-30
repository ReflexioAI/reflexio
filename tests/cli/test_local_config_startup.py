"""Run the real startup preparation before strict discovery and process launch."""

import asyncio
import json
import os
import socket
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from reflexio.cli import run_services
from reflexio.cli.bootstrap_config import default_config_path
from reflexio.config_document import decode_config_document
from reflexio.config_file import (
    PROFILE_EXECUTION_POLICY_VERSION,
    LocalConfigFile,
    encode_local_config_document,
)
from reflexio.models.config_schema import StorageConfigSQLite


@pytest.fixture
def saved_local_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env_file = tmp_path / "launch.env"
    env_file.touch()
    monkeypatch.setenv("REFLEXIO_ENV_FILE", str(env_file))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("REFLEXIO_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("REFLEXIO_STORAGE", raising=False)
    monkeypatch.setattr(run_services, "load_local_launch_env", lambda: None)
    fixture = Path(__file__).parents[1] / "fixtures/local_config_generation0.json"
    data = json.loads(fixture.read_text())
    data["storage_config"]["db_path"] = str(tmp_path / "owned.sqlite")
    path = default_config_path()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data))
    return path


def test_embedded_stop_during_preparation_prevents_child_launch(
    saved_local_config, monkeypatch, tmp_path
):
    from reflexio.cli import utils

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    marker = tmp_path / "backend.stop"
    marker.touch()
    startup = []

    def observe(starting):
        startup.append(starting)
        if starting:
            assert not marker.exists()
            marker.touch()

    monkeypatch.setattr(
        utils,
        "get_stop_request_path",
        lambda role, _port: tmp_path / f"{role}.stop",
    )
    monkeypatch.setattr(
        utils, "get_pidfile_path", lambda _ports: tmp_path / "services.pid"
    )
    monkeypatch.setattr(
        utils, "ensure_requested_ports_available", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        utils._ServiceSupervisor,
        "start_service",
        lambda *_a: pytest.fail("must cancel"),
    )

    run_services.start_embedded_backend(
        host="127.0.0.1", port=port, on_starting=observe
    )

    assert startup == [True, False]
    assert not marker.exists()


def test_embedded_launch_upgrades_the_saved_sqlite_before_discovery(
    saved_local_config, monkeypatch
):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    original = saved_local_config.read_text()
    captured = []
    startup = []
    observer = startup.append

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "cloud")
    monkeypatch.delenv("REFLEXIO_EMBEDDING_SERVICE_URL")
    monkeypatch.setattr(
        run_services,
        "run_services",
        lambda services, ports, *, required_service, on_starting, startup_message: (
            captured.append(
                (services, ports, required_service, on_starting, startup_message)
            )
        ),
    )

    run_services.start_embedded_backend(
        host="127.0.0.1",
        port=port,
        on_starting=observer,
    )

    assert startup == [True, False]
    ((services, ports, required_service, callback, startup_message),) = captured
    assert "NEW REFLEXIO SERVER START" in startup_message
    assert startup_message.endswith("Starting services: embedding, backend")
    assert required_service == "backend"
    assert callback is observer
    embedding, backend = services
    assert embedding.name == "embedding"
    assert backend.ready_marker == "Uvicorn running on"
    assert backend.command[1:] == [
        "-m",
        "reflexio.server._embedded",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    assert ports["backend"] == port
    assert (
        LocalConfigFile(saved_local_config).read_document()["storage_config"]
        == (decode_config_document(original)["storage_config"])
    )


def test_embedded_launch_rejects_a_native_saved_dataset_even_with_sqlite_env(
    saved_local_config, monkeypatch
):
    original = encode_local_config_document(
        {
            "storage_config": {
                "type": "postgres",
                "db_url": "postgresql://127.0.0.1:9/unused",
            },
        }
    )
    saved_local_config.write_text(original)
    monkeypatch.setenv("REFLEXIO_STORAGE", "sqlite")
    monkeypatch.setattr(
        run_services, "run_services", lambda *_args: pytest.fail("must refuse launch")
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    with pytest.raises(ValueError, match="requires its local SQLite instance"):
        run_services.start_embedded_backend(host="127.0.0.1", port=port)

    assert saved_local_config.read_text() == original


def test_embedded_first_launch_initializes_a_missing_sqlite_config(
    saved_local_config, monkeypatch
):
    saved_local_config.unlink()
    launches = []
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setattr(
        run_services, "run_services", lambda *args, **_kwargs: launches.append(args)
    )

    run_services.start_embedded_backend(host="127.0.0.1", port=port)

    assert len(launches) == 1
    config = LocalConfigFile(saved_local_config).read_document()
    assert config["storage_config"]["type"] == "sqlite"


@pytest.mark.parametrize("web_concurrency", [None, ""])
@pytest.mark.parametrize("supervised", [False, True])
def test_embedded_worker_treats_failed_lifespan_as_unsuccessful(
    monkeypatch, web_concurrency, supervised
):
    from reflexio.server import _embedded
    from reflexio.server.llm import _litellm_text_generation

    if web_concurrency is None:
        monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    else:
        monkeypatch.setenv("WEB_CONCURRENCY", web_concurrency)
    arguments = ["embedded", "--host", "127.0.0.1", "--port", "15087"]
    if supervised:
        arguments.extend(("--supervisor-heartbeat", "15088", "00"))
    monkeypatch.setattr("sys.argv", arguments)
    selected = []
    monkeypatch.setattr(
        _litellm_text_generation,
        "configure_embedded_completion_workers",
        lambda: selected.append(True),
    )
    monkeypatch.setattr(_embedded, "initialize_server_runtime", lambda: None)
    monkeypatch.setattr(
        _embedded, "_prepare_local_backend", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        _embedded,
        "_EmbeddedServer",
        lambda _config: SimpleNamespace(started=False, run=lambda: None),
    )

    with pytest.raises(SystemExit) as exc:
        _embedded.main()

    assert exc.value.code == 1
    assert selected == ([True] if supervised else [])


def test_embedded_shutdown_reports_responsive_drain(monkeypatch):
    from reflexio.server import _embedded
    from reflexio.startup_signals import (
        EMBEDDED_BACKEND_DRAINING,
        EMBEDDED_BACKEND_PROGRESS,
    )

    reports = []

    async def verify():
        received = asyncio.Event()

        async def draining(_server, sockets=None):
            await received.wait()

        def report(message: bytes) -> None:
            reports.append(message)
            if message == EMBEDDED_BACKEND_PROGRESS:
                received.set()

        monkeypatch.setattr(_embedded.uvicorn.Server, "shutdown", draining)
        server = _embedded._EmbeddedServer(_embedded.uvicorn.Config("unused"))
        server.report_progress = report
        await asyncio.wait_for(server.shutdown(), timeout=3)

    asyncio.run(verify())
    assert reports == [EMBEDDED_BACKEND_DRAINING, EMBEDDED_BACKEND_PROGRESS]


def test_embedded_startup_reports_sqlite_work_on_other_threads(monkeypatch, capsys):
    from reflexio.server import _embedded
    from reflexio.startup_signals import (
        SQLITE_MIGRATION_FINISHED,
        SQLITE_MIGRATION_STARTED,
        observe_sqlite_recovery,
    )

    def recover():
        with observe_sqlite_recovery():
            print("recovery thread")

    async def fake_startup(_server, sockets=None):
        await asyncio.to_thread(recover)
        with observe_sqlite_recovery():
            await asyncio.to_thread(recover)
        _server.started = True

    monkeypatch.setattr(_embedded.uvicorn.Server, "startup", fake_startup)
    server = _embedded._EmbeddedServer(_embedded.uvicorn.Config("unused"))
    asyncio.run(server.startup())

    recover()
    assert capsys.readouterr().out.splitlines() == [
        SQLITE_MIGRATION_STARTED,
        "recovery thread",
        SQLITE_MIGRATION_FINISHED,
        SQLITE_MIGRATION_STARTED,
        "recovery thread",
        SQLITE_MIGRATION_FINISHED,
        "recovery thread",
    ]


def test_sqlite_startup_work_includes_replaying_pending_vectors(monkeypatch, capsys):
    from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
    from reflexio.server.services.storage.sqlite_storage.migrations import _steps
    from reflexio.startup_signals import (
        SQLITE_MIGRATION_FINISHED,
        SQLITE_MIGRATION_STARTED,
        report_sqlite_startup,
    )

    storage = object.__new__(SQLiteStorage)
    storage._has_sqlite_vec = True
    monkeypatch.setattr(
        _steps, "run_pending_migrations", lambda _storage: print("schema")
    )
    monkeypatch.setattr(storage, "_repair_pending_vectors", lambda: print("vectors"))
    monkeypatch.setattr(storage, "_retire_unfinished_gepa_jobs", lambda: None)

    with report_sqlite_startup():
        assert storage.migrate()

    assert capsys.readouterr().out.splitlines() == [
        SQLITE_MIGRATION_STARTED,
        "schema",
        "vectors",
        SQLITE_MIGRATION_FINISHED,
    ]


def test_default_sqlite_path_scan_is_startup_recovery(monkeypatch, tmp_path, capsys):
    from reflexio.server.services.storage.sqlite_storage import _dataset_path
    from reflexio.startup_signals import (
        SQLITE_MIGRATION_FINISHED,
        SQLITE_MIGRATION_STARTED,
        report_sqlite_startup,
    )

    legacy = tmp_path / _dataset_path.LEGACY_DB_FILENAME
    legacy.touch()

    def scan(_filename):
        print("legacy scan")
        return {"claude-smart"}

    monkeypatch.setattr(_dataset_path, "stored_identity_labels", scan)
    monkeypatch.setattr(_dataset_path, "claim_or_read_identity", lambda _, name: name)

    with report_sqlite_startup():
        assert _dataset_path.resolve_sqlite_db_path(tmp_path, "claude-smart") == str(
            legacy
        )

    assert capsys.readouterr().out.splitlines() == [
        SQLITE_MIGRATION_STARTED,
        "legacy scan",
        SQLITE_MIGRATION_FINISHED,
    ]


@pytest.mark.parametrize("database_present", [True, False])
@pytest.mark.parametrize("launcher", ["embedded", "cli", "cli-explicit", "module"])
@pytest.mark.parametrize("tagged", [True, False])
def test_preparation_preserves_an_existing_sqlite_binding(
    saved_local_config, monkeypatch, database_present, launcher, tagged
):
    from reflexio.local_instance import (
        LocalInstanceError,
        prepare_local_sqlite_instance,
    )
    from reflexio.server.services.storage.sqlite_storage import SQLiteStorage

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-no-network")
    db_path = saved_local_config.parent.parent / "plugin.db"
    assert prepare_local_sqlite_instance("claude-smart", db_path) == "claude-smart"
    with closing(SQLiteStorage(org_id="claude-smart", db_path=str(db_path)).conn):
        pass
    config_path = default_config_path()
    original = json.loads(config_path.read_text())
    original["_reflexio_config_file"]["version"] = PROFILE_EXECUTION_POLICY_VERSION
    original["skip_should_run_check"] = True
    original["llm_config"] = {"should_run_model_name": "openai/retained"}
    if not tagged:
        original["storage_config"].pop("type")
    historical = json.dumps(original)
    config_path.write_text(historical)
    inode = db_path.stat().st_ino
    if not database_present:
        db_path.unlink()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    launches = []
    monkeypatch.setattr(
        run_services, "run_services", lambda *args, **_kwargs: launches.append(args)
    )

    def launch():
        if launcher == "embedded":
            run_services.start_embedded_backend(host="127.0.0.1", port=port)
        elif launcher == "module":
            from reflexio.server import __main__ as server_main

            monkeypatch.setattr(
                server_main.uvicorn,
                "run",
                lambda *args, **_kwargs: launches.append(args),
            )
            server_main.main(["--host", "127.0.0.1", "--port", str(port)])
        else:
            args = [
                "--only",
                "backend",
                "--backend-host",
                "127.0.0.1",
                "--backend-port",
                str(port),
                "--no-reload",
                "--workers",
                "1",
            ]
            run_services.execute(
                run_services._build_run_services_parser().parse_args(args),
                storage="sqlite" if launcher == "cli-explicit" else None,
            )

    if not database_present:
        with pytest.raises(LocalInstanceError):
            launch()
        assert config_path.read_text() == historical
        assert not (config_path.parent / ".config-migrations").exists()
        assert not launches
        return

    launch()
    assert len(launches) == 1
    assert db_path.stat().st_ino == inode
    config = LocalConfigFile(config_path).read_config()
    assert isinstance(config.storage_config, StorageConfigSQLite)
    assert config.storage_config.db_path == str(db_path)
    assert config.extraction_eligibility_disabled
    assert config._legacy_eligibility_model == "openai/retained"


@pytest.mark.parametrize(
    "listener_host,requested_host",
    [
        ("127.0.0.1", "127.0.0.1"),
        ("0.0.0.0", "0.0.0.0"),  # noqa: S104 - short-lived owned socket, no accepts
        ("127.0.0.1", "localhost"),
    ],
)
@pytest.mark.parametrize("launcher", ["cli", "module", "embedded"])
def test_occupied_backend_never_prepares_when_pid_tools_cannot_see_it(
    saved_local_config, monkeypatch, listener_host, requested_host, launcher
):
    original = saved_local_config.read_bytes()
    monkeypatch.setattr("reflexio.cli.utils.find_pids_on_port", lambda _port: [])
    monkeypatch.setattr(
        run_services, "run_services", lambda *_args: pytest.fail("must refuse launch")
    )
    with socket.socket() as listener:
        listener.bind((listener_host, 0))
        listener.listen()
        args = run_services._build_run_services_parser().parse_args(
            [
                "--only",
                "backend",
                "--backend-host",
                requested_host,
                "--backend-port",
                str(listener.getsockname()[1]),
                "--no-reload",
                "--workers",
                "1",
            ]
        )
        with pytest.raises(SystemExit):
            if launcher == "cli":
                run_services.execute(args)
            elif launcher == "embedded":
                run_services.start_embedded_backend(
                    host=requested_host,
                    port=listener.getsockname()[1],
                )
            else:
                from reflexio.server.__main__ import main

                monkeypatch.setattr(
                    "reflexio.server.__main__.uvicorn.run",
                    lambda *_args, **_kwargs: pytest.fail("must refuse launch"),
                )
                main(
                    ["--host", requested_host, "--port", str(listener.getsockname()[1])]
                )
    assert saved_local_config.read_bytes() == original
    assert not (saved_local_config.parent / ".config-migrations").exists()


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("tagged_sqlite", [False, True])
@pytest.mark.parametrize("explicit_storage", [None, "sqlite"])
def test_ordinary_restart_preserves_database_and_unrelated_raw_fields(
    saved_local_config,
    monkeypatch,
    explicit_storage,
    tagged_sqlite,
    manual,
):
    original = json.loads(saved_local_config.read_text())
    # Keep the frozen generation-zero corpus literal; exercise its old mode
    # through the real CLI owner before the process-launch stub.
    original["profile_extractor_config"]["manual_trigger"] = manual
    if not tagged_sqlite:
        original["storage_config"].pop("type")
    saved_local_config.write_text(json.dumps(original))
    before = decode_config_document(saved_local_config.read_text())
    launches = []
    monkeypatch.setattr(
        run_services, "run_services", lambda *args: launches.append(args)
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    args = run_services._build_run_services_parser().parse_args(
        [
            "--only",
            "backend",
            "--backend-port",
            str(port),
            "--no-reload",
            "--workers",
            "1",
        ]
    )
    run_services.execute(args, storage=explicit_storage)
    logical = LocalConfigFile(saved_local_config).read_document()
    assert logical["storage_config"] == before["storage_config"]
    expected = dict(before)
    expected.pop("playbook_optimizer_config")
    assert expected.pop("skip_should_run_check") is False
    floor = dict(expected["retrieval_floor"])
    assert floor.pop("enabled") is False
    assert floor.pop("pool_size") == 30
    floor["candidate_pool_size"] = 0
    expected["retrieval_floor"] = floor
    # Generation-zero disabled audit retention must remain disabled after its
    # explicit age-owned policy conversion, just like the other retired fields.
    audit = dict(expected["governance_retention"])
    assert audit.pop("audit_events_retention_enabled") is False
    assert audit.pop("audit_events_retention_days") == 365
    audit["audit_events_max_age_days"] = 0
    expected["governance_retention"] = audit
    # Keep the frozen generation-zero witness literal. Its historical default
    # enabled policy becomes the same positive grace without a second switch.
    lineage = dict(expected["lineage_gc"])
    assert lineage.pop("enabled") is True
    assert lineage["tombstone_grace_window_days"] == 90
    expected["lineage_gc"] = lineage
    pending = dict(expected["pending_tool_call_config"])
    assert pending.pop("enabled") is False
    assert pending["pending_ttl_seconds"] == 86_400
    pending["pending_ttl_seconds"] = 0
    expected["pending_tool_call_config"] = pending
    assert expected.pop("window_size") == 11
    assert expected.pop("stride_size") == 3
    for kind in ("profile_extractor_config", "user_playbook_extractor_config"):
        extractor = dict(expected[kind])
        assert extractor.pop("window_size_override") is None
        assert extractor.pop("stride_size_override") is None
        expected[kind] = extractor
    assert expected["profile_extractor_config"].pop("manual_trigger") is manual
    expected.update(
        profile_window_size=11,
        profile_stride_size=0 if manual else 3,
        playbook_window_size=11,
        playbook_stride_size=3,
    )
    assert logical == expected
    first = saved_local_config.read_bytes()
    run_services.execute(args, storage=explicit_storage)
    assert saved_local_config.read_bytes() == first
    assert len(launches) == 2


def test_explicit_storage_writes_only_to_the_selected_project_dotenv(
    saved_local_config, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    project = tmp_path / ".env"
    project.write_text("PROJECT_SETTING=project\n")
    user = tmp_path / "user.env"
    original = "USER_SETTING=user\n"
    user.write_text(original)
    monkeypatch.setenv("REFLEXIO_ENV_FILE", str(user))
    monkeypatch.setattr(run_services, "run_services", lambda *_: None)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    args = run_services._build_run_services_parser().parse_args(
        ["--only", "backend", "--backend-port", str(port), "--no-reload"]
    )

    run_services.execute(args, storage="sqlite")

    assert 'REFLEXIO_STORAGE="sqlite"' in project.read_text()
    assert user.read_text() == original


def test_real_server_upgrades_before_serving_and_keeps_owned_dataset(
    saved_local_config,
    tmp_path,
):
    """Exercise the installed entrypoint, strict reader and real HTTP response."""
    import os
    import sqlite3
    import subprocess
    import sys
    import time
    import urllib.request

    from cryptography.fernet import Fernet

    original = saved_local_config.read_bytes()
    document = decode_config_document(original.decode())
    database = document["storage_config"]["db_path"]
    from reflexio.server.services.storage.sqlite_storage import SQLiteStorage

    # This test upgrades saved settings around an already qualified dataset.
    # Historical data without authority requires explicit maintenance first.
    storage = SQLiteStorage(org_id="self-host-org", db_path=database)
    storage.conn.close()
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE upgrade_identity (value TEXT)")
        connection.execute("INSERT INTO upgrade_identity VALUES ('same-owned-dataset')")
    empty_env = tmp_path / "empty.env"
    empty_env.touch()
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        in {
            "PATH",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "SYSTEMROOT",
            # The network-denying child needs its parent's tokenizer cache.
            "TIKTOKEN_CACHE_DIR",
            "DATA_GYM_CACHE_DIR",
        }
    }
    env.update(
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        REFLEXIO_LOG_DIR=str(tmp_path),
        REFLEXIO_ENV_FILE=str(empty_env),
        LOCAL_STORAGE_PATH=str(tmp_path / "sqlite"),
        REFLEXIO_STORAGE="sqlite",
        PYTHONPATH=str(Path(__file__).parents[2]),
        FERNET_KEYS=Fernet.generate_key().decode(),
        FERNET_REQUIRED="true",
        REFLEXIO_NATIVE_COMPUTE_THREADS="2",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OPENAI_API_KEY="synthetic-no-provider-access",
        LITELLM_LOCAL_MODEL_COST_MAP="true",
        HF_HUB_OFFLINE="1",
        REFLEXIO_EMBEDDING_SERVICE_URL="http://127.0.0.1:9",
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # No provider call or model download may escape the isolated server.
    wrapper = """import sys, runpy, ipaddress

def audit(event, args):
    if event == "socket.connect":
        address = args[1]
        if isinstance(address, tuple) and not ipaddress.ip_address(address[0]).is_loopback:
            raise RuntimeError("Upgrade regression refuses non-loopback network")

sys.addaudithook(audit)
sys.argv = ["reflexio.server", "--port", sys.argv[1], "--workers", "1"]
runpy.run_module("reflexio.server", run_name="__main__")
"""
    log = tmp_path / "server.log"
    with log.open("w") as output:
        process = subprocess.Popen(  # noqa: S603 - fixed interpreter and source, isolated env
            [sys.executable, "-c", wrapper, str(port)],
            env=env,
            cwd=tmp_path,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                assert process.poll() is None, log.read_text()[-8000:]
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=1
                    ) as response:
                        assert response.status == 200
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                pytest.fail(f"Server readiness timed out: {log.read_text()[-8000:]}")
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/get_config", timeout=10
            ) as response:
                config = json.load(response)
            assert "playbook_optimizer_config" not in config
            assert config["storage_config"]["db_path"] == database
            assert "_reflexio_config_file" not in config
            with sqlite3.connect(database) as connection:
                assert connection.execute(
                    "SELECT value FROM upgrade_identity"
                ).fetchone() == ("same-owned-dataset",)
            backups = list(
                (
                    saved_local_config.parent
                    / ".config-migrations"
                    / saved_local_config.name
                ).glob("*.json")
            )
            assert len(backups) == 1
            assert backups[0].read_bytes() == original
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX reuse semantics; Windows requires exclusive address ownership",
)
def test_recently_closed_connections_do_not_block_a_valid_restart(monkeypatch):
    from reflexio.cli.utils import ensure_requested_ports_available

    monkeypatch.setattr("reflexio.cli.utils.find_pids_on_port", lambda _port: [])
    with socket.socket() as previous:
        previous.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        previous.bind(("127.0.0.1", 0))
        previous.listen()
        port = previous.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port)) as client:
            accepted, _address = previous.accept()
            # The server actively closes first, retaining TIME_WAIT on its port.
            accepted.shutdown(socket.SHUT_WR)
            assert client.recv(1) == b""
            accepted.close()
    # Uvicorn's ordinary address reuse can actually bind and listen again.
    with socket.socket() as replacement:
        replacement.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        replacement.bind(("127.0.0.1", port))
        replacement.listen()
    ensure_requested_ports_available({"backend": port})


@pytest.mark.parametrize(
    "host,ipv4,available",
    [("localhost", True, True), ("localhost", False, False), ("::1", False, False)],
)
def test_unavailable_ipv6_requires_a_verified_applicable_address(
    host, ipv4, available, monkeypatch
):
    import errno

    from reflexio.cli import utils

    original_socket = socket.socket
    addresses: list[
        tuple[int, int, int, str, tuple[str, int] | tuple[str, int, int, int]]
    ] = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 0, 0, 0))]
    if ipv4:
        addresses.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)))

    def socket_with_disabled_ipv6(family, *args):
        if family == socket.AF_INET6:
            raise OSError(errno.EAFNOSUPPORT, "IPv6 disabled")
        return original_socket(family, *args)

    monkeypatch.setattr(socket, "getaddrinfo", lambda *_args, **_kwargs: addresses)
    monkeypatch.setattr(socket, "socket", socket_with_disabled_ipv6)
    monkeypatch.setattr(utils, "find_pids_on_port", lambda _port: [])
    assert (
        bool(utils.get_requested_port_conflicts({"backend": 0}, host=host))
        is not available
    )
