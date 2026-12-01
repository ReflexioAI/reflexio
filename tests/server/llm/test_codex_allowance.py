"""Reading the Codex allowance through a stand-in ``codex app-server``.

The stand-in speaks the app server's stdio JSON-RPC: it answers
``account/rateLimits/read`` with a canned result, and exits when stdin closes
(as the real app server does, which is why the reader must keep stdin open).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from reflexio.server.llm import _codex_allowance
from reflexio.server.llm._native_model_ref import ENV_NATIVE_MODEL
from tests.server.llm.test_native_launch_identity import (
    own_launch_environment,
    set_home,
)

ROUTE = "local-cli/codex"

_SERVER = """#!{python}
import json, sys
mode = {mode!r}
result = {result!r}
if mode == "exit":
    sys.exit(0)
if mode == "orphan":
    import subprocess
    # Inherits stdout and outlives us.
    subprocess.Popen(["{python}", "-c", "import time; time.sleep(30)"])
    sys.exit(0)
for line in sys.stdin:
    message = json.loads(line)
    if message.get("method") == "account/rateLimits/read":
        if mode == "silent":
            continue
        print(json.dumps({{"jsonrpc": "2.0", "id": message["id"], "result": result}}), flush=True)
    elif "id" in message:
        print(json.dumps({{"jsonrpc": "2.0", "id": message["id"], "result": {{}}}}), flush=True)
"""


def _codex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    result: Any,
    mode: str = "answer",
) -> None:
    own_launch_environment(monkeypatch)
    monkeypatch.setenv(ENV_NATIVE_MODEL, ROUTE)
    set_home(monkeypatch, tmp_path / "home")
    binary = tmp_path / "bin" / "codex"
    binary.parent.mkdir(parents=True)
    binary.write_text(
        _SERVER.format(python=sys.executable, mode=mode, result=result),
        encoding="utf-8",
    )
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(binary.parent))


def _window(used: int) -> dict[str, Any]:
    return {"usedPercent": used, "windowDurationMins": 300, "resetsAt": 1}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shebang stand-in")
def test_the_tightest_window_decides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _codex(
        tmp_path,
        monkeypatch,
        result={
            "ordinaryUsageAllowed": True,
            "rateLimits": {"primary": _window(40), "secondary": _window(70)},
        },
    )

    assert _codex_allowance.read_codex_remaining_percent(ROUTE, timeout=10) == 30.0


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shebang stand-in")
@pytest.mark.parametrize("mode", ["silent", "exit"])
def test_no_answer_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _codex(tmp_path, monkeypatch, result={}, mode=mode)

    assert _codex_allowance.read_codex_remaining_percent(ROUTE, timeout=1) is None


def test_no_codex_executable_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own_launch_environment(monkeypatch)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))

    assert _codex_allowance.read_codex_remaining_percent(ROUTE, timeout=1) is None


@pytest.mark.parametrize(
    ("result", "remaining"),
    [
        ({"rateLimits": {"primary": _window(70), "secondary": None}}, 30.0),
        ({"rateLimits": {"primary": _window(120)}}, 0.0),
        (
            {"ordinaryUsageAllowed": False, "rateLimits": {"primary": _window(1)}},
            0.0,
        ),
        ({"rateLimits": {"primary": None, "secondary": None}}, None),
        ({"rateLimits": {"primary": {"usedPercent": "70"}}}, None),
        ({"rateLimits": {"primary": {"usedPercent": True}}}, None),
        ({"rateLimits": {"primary": {"usedPercent": -5}}}, None),
        ({"rateLimits": {"primary": {"usedPercent": float("-inf")}}}, None),
        ({"rateLimits": {"primary": {"usedPercent": float("nan")}}}, None),
        ({"rateLimits": None}, None),
        (
            {"ordinaryUsageAllowed": None, "rateLimits": {"primary": _window(1)}},
            None,
        ),
        (None, None),
        (json.loads('{"rateLimits": {}}'), None),
        (
            {
                "rateLimits": {"primary": _window(10)},
                "rateLimitsByLimitId": {
                    "codex": {"primary": _window(10)},
                    "other-model": {"primary": _window(90)},
                },
            },
            10.0,
        ),
        (
            {
                "rateLimits": {"primary": _window(10)},
                "rateLimitsByLimitId": {"other": {"primary": "bad"}},
            },
            None,
        ),
        ({"rateLimits": {"primary": _window(10)}, "rateLimitsByLimitId": []}, None),
    ],
)
def test_remaining_percent_reads_only_well_formed_windows(
    result: Any, remaining: float | None
) -> None:
    assert _codex_allowance.remaining_percent(result) == remaining


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shebang stand-in")
@pytest.mark.parametrize(
    ("configured", "requested"),
    [
        (None, ROUTE),  # No native target configured.
        ("local-cli/claude-code", ROUTE),  # Another target configured.
        (ROUTE, "local-cli/codex/other-model"),  # Not the configured target.
        ("local-cli/opencode", "local-cli/opencode"),  # Not the Codex host.
    ],
)
def test_an_unauthorized_route_launches_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured: str | None,
    requested: str,
) -> None:
    _codex(
        tmp_path,
        monkeypatch,
        result={"rateLimits": {"primary": _window(0)}},
    )
    if configured is None:
        monkeypatch.delenv(ENV_NATIVE_MODEL, raising=False)
    else:
        monkeypatch.setenv(ENV_NATIVE_MODEL, configured)
    launched: list[Any] = []
    monkeypatch.setattr(
        _codex_allowance.subprocess,
        "Popen",
        lambda *a, **_k: launched.append(a) or (_ for _ in ()).throw(OSError()),
    )

    assert _codex_allowance.read_codex_remaining_percent(requested, timeout=1) is None
    assert launched == [], "the Codex CLI was launched for an unauthorized route"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_a_child_holding_stdout_does_not_strand_the_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    _codex(tmp_path, monkeypatch, result={}, mode="orphan")

    started = time.monotonic()
    assert _codex_allowance.read_codex_remaining_percent(ROUTE, timeout=1) is None
    assert time.monotonic() - started < 10

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and any(
        thread.name == "codex-allowance-reader" for thread in threading.enumerate()
    ):
        time.sleep(0.05)
    assert not any(
        thread.name == "codex-allowance-reader" for thread in threading.enumerate()
    ), "the reader thread is stuck on a pipe a child still holds"
