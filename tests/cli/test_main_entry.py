"""Routing in the ``reflexio`` console entry point (``reflexio.cli.__main__``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from reflexio.cli import __main__ as entry


@pytest.fixture
def calls(monkeypatch):
    """Record the entry point's steps without loading env files or apps."""
    recorded: list[tuple] = []
    monkeypatch.setattr(
        "reflexio.cli.offline.dispatch_offline",
        lambda args, **_: recorded.append(("offline", tuple(args))) or False,
    )
    monkeypatch.setattr(
        "reflexio.cli.env_loader.block_implicit_dotenv_walkup",
        lambda: recorded.append(("block_walkup",)),
    )
    monkeypatch.setattr(
        "reflexio.cli.env_loader.load_local_launch_env",
        lambda: recorded.append(("load_env",)),
    )

    def default_app():
        return lambda args, standalone_mode: recorded.append(
            ("default_app", tuple(args), standalone_mode)
        )

    monkeypatch.setattr("reflexio.cli.app.create_app", default_app)
    monkeypatch.setattr("importlib.metadata.entry_points", lambda **_: [])
    return recorded


def test_default_app_runs_after_env_isolation_and_loading(calls):
    entry.main(["interactions", "list"])

    assert calls == [
        ("offline", ("interactions", "list")),
        ("block_walkup",),
        ("load_env",),
        ("default_app", ("interactions", "list"), True),
    ]


@pytest.mark.parametrize("args", [["setup", "init"], ["setup", "openclaw"]])
def test_setup_commands_run_without_loading_the_launch_env(calls, args):
    entry.main(args)

    assert ("load_env",) not in calls
    assert ("block_walkup",) in calls
    assert calls[-1] == ("default_app", tuple(args), True)


def test_offline_command_returns_before_loading_anything(calls, monkeypatch):
    monkeypatch.setattr(
        "reflexio.cli.offline.dispatch_offline",
        lambda args, **_: calls.append(("offline", tuple(args))) or True,
    )

    entry.main(["--version"])

    assert calls == [("offline", ("--version",))]


def test_registered_extension_replaces_the_default_app(calls, monkeypatch):
    def extension_app():
        return lambda args, **_: calls.append(("extension", tuple(args)))

    extension = SimpleNamespace(load=lambda: extension_app)
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group: [extension] * (group == "reflexio.cli"),
    )

    entry.main(["status", "check"])

    assert calls[-1] == ("extension", ("status", "check"))
    assert not any(call[0] == "default_app" for call in calls)


def test_arguments_default_to_the_process_argv(calls, monkeypatch):
    monkeypatch.setattr(entry.sys, "argv", ["reflexio", "doctor", "check"])

    entry.main()

    assert calls[-1] == ("default_app", ("doctor", "check"), True)
