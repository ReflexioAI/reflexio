"""Tests for run_services build_backend_service argument forwarding."""

from __future__ import annotations

import os
from typing import Any

import pytest

from reflexio.cli.run_services import build_backend_service


def _cmd(reload: bool, **kwargs: Any) -> list[str]:
    """Helper: build the backend command and return the spawn argv.

    Args:
        reload (bool): Whether reload mode is enabled.
        **kwargs (Any): Additional kwargs to forward to build_backend_service.

    Returns:
        list[str]: The fully constructed spawn argv.
    """
    svc = build_backend_service({"backend": 8081}, reload=reload, **kwargs)
    return svc.command


def test_dev_mode_includes_reload_and_workers_1() -> None:
    # Dev mode requires workers=1 explicitly; the CLI dispatcher coerces this
    # automatically, but build_backend_service expects the resolved value.
    cmd = _cmd(reload=True, workers=1)
    assert "--reload" in cmd
    assert "--workers" in cmd
    assert cmd[cmd.index("--workers") + 1] == "1"


def test_daemon_mode_forwards_workers() -> None:
    cmd = _cmd(reload=False, workers=2)
    assert "--reload" not in cmd
    assert "--workers" in cmd
    assert cmd[cmd.index("--workers") + 1] == "2"


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0", "::1"])  # noqa: S104
def test_backend_bind_host_reaches_spawned_command(host: str, monkeypatch) -> None:
    import reflexio.cli.run_services as run_services_module

    args = run_services_module._build_run_services_parser().parse_args(
        ["--only", "backend", "--no-reload", "--workers", "1", "--backend-host", host]
    )
    captured = []
    monkeypatch.setattr(run_services_module, "load_local_launch_env", lambda: None)
    monkeypatch.setattr(
        run_services_module,
        "run_services",
        lambda services, _ports: captured.extend(services),
    )
    run_services_module.execute(args)
    backend = next(service for service in captured if service.name == "backend")
    assert backend.command[backend.command.index("--host") + 1] == host


def test_daemon_mode_forwards_max_requests_and_jitter() -> None:
    cmd = _cmd(reload=False, workers=2, max_requests=5000, max_requests_jitter=500)
    assert "--max-requests" in cmd
    assert cmd[cmd.index("--max-requests") + 1] == "5000"
    assert "--max-requests-jitter" in cmd
    assert cmd[cmd.index("--max-requests-jitter") + 1] == "500"


def test_daemon_mode_forwards_graceful_shutdown_sec() -> None:
    cmd = _cmd(reload=False, workers=2, graceful_shutdown_sec=20)
    assert "--graceful-shutdown-sec" in cmd
    assert cmd[cmd.index("--graceful-shutdown-sec") + 1] == "20"


def test_daemon_mode_defaults_to_workers_2() -> None:
    """Daemon mode defaults to 2 workers."""
    cmd = _cmd(reload=False)
    assert "--workers" in cmd
    assert cmd[cmd.index("--workers") + 1] == "2"


def test_reload_plus_workers_gt_1_rejected() -> None:
    with pytest.raises(ValueError, match="incompatible with --reload"):
        _cmd(reload=True, workers=2)


def test_run_services_parser_accepts_new_flags() -> None:
    from reflexio.cli.run_services import _build_run_services_parser

    parser = _build_run_services_parser()
    args = parser.parse_args(
        [
            "--no-reload",
            "--workers",
            "2",
            "--max-requests",
            "5000",
            "--max-requests-jitter",
            "500",
            "--graceful-shutdown-sec",
            "20",
        ]
    )
    assert args.no_reload is True
    assert args.workers == 2
    assert args.max_requests == 5000
    assert args.max_requests_jitter == 500
    assert args.graceful_shutdown_sec == 20


def test_sqlite_plus_multi_worker_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When storage backend is SQLite and workers > 1, log a warning."""
    import logging

    from reflexio.cli.run_services import _warn_if_sqlite_multi_worker

    with caplog.at_level(logging.WARNING):
        _warn_if_sqlite_multi_worker(storage_backend="sqlite", workers=2)
    assert any(
        "SQLite has limited concurrent write throughput" in rec.message
        for rec in caplog.records
    )


def test_sqlite_plus_single_worker_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    from reflexio.cli.run_services import _warn_if_sqlite_multi_worker

    with caplog.at_level(logging.WARNING):
        _warn_if_sqlite_multi_worker(storage_backend="sqlite", workers=1)
    assert not any("SQLite has limited" in rec.message for rec in caplog.records)


def test_postgres_plus_multi_worker_no_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from reflexio.cli.run_services import _warn_if_sqlite_multi_worker

    with caplog.at_level(logging.WARNING):
        _warn_if_sqlite_multi_worker(storage_backend="postgres", workers=2)
    assert not any("SQLite has limited" in rec.message for rec in caplog.records)


def test_backend_starts_shared_service_for_cloud_embeddings(monkeypatch) -> None:
    """Cloud embeddings still need the local shared service for reranking."""
    import reflexio.cli.run_services as run_services_module

    args = run_services_module._build_run_services_parser().parse_args(
        ["--only", "backend", "--no-reload", "--workers", "1"]
    )
    captured = []
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "cloud")
    monkeypatch.delenv("REFLEXIO_EMBEDDING_SERVICE_URL", raising=False)
    monkeypatch.setattr(run_services_module, "load_local_launch_env", lambda: None)
    monkeypatch.setattr(
        run_services_module,
        "run_services",
        lambda services, _ports: captured.extend(services),
    )

    run_services_module.execute(args)

    assert [service.name for service in captured] == ["embedding", "backend"]
    assert "REFLEXIO_EMBEDDING_SERVICE_URL" not in os.environ


def test_embedded_backend_supervises_one_application_with_local_inference(
    monkeypatch, tmp_path
) -> None:
    import reflexio.cli.run_services as run_services_module

    captured = {}
    monkeypatch.setenv("REFLEXIO_STORAGE", "sqlite")
    monkeypatch.setenv("REFLEXIO_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("REFLEXIO_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "cloud")
    monkeypatch.delenv("REFLEXIO_EMBEDDING_SERVICE_URL", raising=False)
    monkeypatch.setattr(run_services_module, "load_local_launch_env", lambda: None)
    monkeypatch.setattr(
        run_services_module,
        "run_services",
        lambda services, ports: captured.update(services=services, ports=ports),
    )

    run_services_module.start_embedded_backend(host="127.0.0.1", port=15087)

    embedding, backend = captured["services"]
    assert embedding.name == "embedding"
    assert backend.name == "backend"
    assert backend.command[1:] == [
        "-m",
        "reflexio.server._embedded",
        "--host",
        "127.0.0.1",
        "--port",
        "15087",
    ]
    assert captured["ports"]["backend"] == 15087


def test_services_cli_forwards_backend_host(monkeypatch, runner, app) -> None:
    import reflexio.cli.commands.services as services_module
    from reflexio.cli import bootstrap_config, env_loader

    captured = []
    monkeypatch.setattr(env_loader, "load_local_launch_env", lambda: None)
    monkeypatch.setattr(bootstrap_config, "resolve_storage", lambda _: "sqlite")
    monkeypatch.setattr(services_module, "_ensure_llm_configured", lambda _: None)

    def capture_execute(args, *, storage):
        captured.append((args, storage))

    monkeypatch.setattr(services_module.run_mod, "execute", capture_execute)
    result = runner.invoke(
        app, ["services", "start", "--only", "backend", "--backend-host", "127.0.0.1"]
    )
    assert result.exit_code == 0, result.output
    assert captured[0][0].backend_host == "127.0.0.1"
    assert captured[0][1] is None
