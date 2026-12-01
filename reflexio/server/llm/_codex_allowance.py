"""Read how much of a Codex subscription allowance is left, without spending it.

The Codex CLI reports its account's usage windows through its app server
(``codex app-server``, JSON-RPC over stdio). The request is
``account/rateLimits/read``; its result's ``rateLimits`` snapshot carries a
``primary`` and an optional ``secondary`` window, each with a required
``usedPercent``, and ``ordinaryUsageAllowed`` is the backend's own permission
for ordinary included usage. That schema is what
``codex app-server generate-json-schema`` emits (``GetAccountRateLimitsResponse``)
for the CLI this was written against (codex-cli 0.170.0).

The read sends no prompt and spends no allowance. It launches nothing unless
the route is the operator-configured native target
(``authorize_native_model``) on the Codex host and passes the native
provider's own selection checks (``validate_native_selection``), exactly as a
completion on that route would. It then launches the same executable the
native route dispatches to, with the same account-directory environment, from
a private empty working directory, so the account it reads is the account the
tuner's calls would be billed to.

The app server exits as soon as its stdin closes, before answering an
asynchronous read, so the probe keeps stdin open until the response arrives
or its deadline passes, then stops the process.

Every failure answers ``None`` ("unknown"); the caller decides what unknown
means. Nothing here logs or returns account identifiers.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import queue
import signal
import subprocess
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_CODEX_HOST = "codex"
#: How long one read may take, start to finish.
CODEX_ALLOWANCE_READ_TIMEOUT_SECONDS = 20.0

_READ_ID = 2
_REQUESTS = (
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"clientInfo": {"name": "reflexio-offline-tuner", "version": "1"}},
    },
    {"jsonrpc": "2.0", "method": "initialized"},
    {
        "jsonrpc": "2.0",
        "id": _READ_ID,
        "method": "account/rateLimits/read",
        "params": {"excludeResetCreditDetails": True},
    },
)


def _snapshot_used(snapshot: Any) -> list[float] | None:
    """``usedPercent`` of a snapshot's windows; ``None`` when any is malformed."""
    if not isinstance(snapshot, dict):
        return None
    used: list[float] = []
    for name in ("primary", "secondary"):
        window = snapshot.get(name)
        if window is None:
            continue
        value = window.get("usedPercent") if isinstance(window, dict) else None
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value < 0
        ):
            return None
        used.append(float(value))
    return used


def remaining_percent(result: Any) -> float | None:
    """The share of the allowance left, from one ``account/rateLimits/read`` result.

    The tightest window decides, across the default ``rateLimits`` snapshot
    and every bucket in ``rateLimitsByLimitId``: the read does not say which
    bucket a model draws on, so every bucket must clear the floor. A backend
    that says ordinary usage is not allowed leaves 0.

    Args:
        result (Any): The JSON-RPC ``result`` object.

    Returns:
        float | None: Percent remaining in ``[0, 100]``, or ``None`` when the
        result carries no usable window or any malformed one.
    """
    if not isinstance(result, dict):
        return None
    permission = result.get("ordinaryUsageAllowed", True)
    if permission is False:
        return 0.0
    if permission is None:
        # "Null means unavailable; clients must not infer recovery from
        # percentages or reset times" (the response schema).
        return None
    snapshots = [result.get("rateLimits")]
    buckets = result.get("rateLimitsByLimitId")
    if isinstance(buckets, dict):
        snapshots.extend(buckets.values())
    elif buckets is not None:
        return None
    used: list[float] = []
    for snapshot in snapshots:
        windows = _snapshot_used(snapshot)
        if windows is None:
            return None
        used.extend(windows)
    if not used:
        return None
    return min(100.0, max(0.0, 100.0 - max(used)))


def _stop(process: subprocess.Popen[str]) -> None:
    """Kill the app server and everything in its group, then reap it."""
    if os.name != "nt":
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    else:
        # The whole tree, so a child holding stdout cannot block the reader.
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(  # noqa: S603 - fixed argv, our own child's pid
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],  # noqa: S607
                capture_output=True,
                timeout=5,
                check=False,
            )
    with contextlib.suppress(OSError):
        process.kill()
    process.wait(timeout=5)
    for stream in (process.stdin, process.stdout):
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()


def _read_lines(stream: Any, lines: queue.Queue[str | None]) -> None:
    try:
        for line in stream:
            lines.put(line)
    except (OSError, ValueError):
        pass
    finally:
        lines.put(None)


def _await_result(lines: queue.Queue[str | None], deadline: float) -> Any:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty:
            return None
        if line is None:
            return None
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("id") == _READ_ID:
            return message.get("result")


def _authorized_codex_executable(route: str) -> str | None:
    """The executable a completion on ``route`` would launch, or ``None``.

    ``None`` unless the route is the operator-configured native target, on the
    Codex host, and passes the native provider's selection checks.
    """
    from reflexio.server.llm._native_model_ref import authorize_native_model
    from reflexio.server.llm.providers.native_cli_provider import (
        _resolve_cli_path,  # noqa: PLC2701 - the resolver dispatch launches with
        validate_native_selection,
    )

    try:
        target = authorize_native_model(route)
        if target is None or target.host != _CODEX_HOST:
            return None
        validate_native_selection(target.host)
    except Exception:  # noqa: BLE001 - any refusal means no launch
        return None
    return _resolve_cli_path(target.host)


def read_codex_remaining_percent(
    route: str, *, timeout: float = CODEX_ALLOWANCE_READ_TIMEOUT_SECONDS
) -> float | None:
    """Ask the Codex CLI behind ``route`` how much of its allowance is left.

    Args:
        route (str): The ``local-cli/codex[/model]`` route the call would use.
        timeout (float): Seconds the whole read may take.

    Returns:
        float | None: Percent remaining, or ``None`` when it cannot be read
        (the route is not the configured native Codex target, no Codex
        executable, an older CLI without the read, an API-key login without a
        subscription window, a timeout or any other failure).
    """
    from reflexio.server.llm._native_cli import private_cli_directory
    from reflexio.server.llm._native_model_ref import native_child_path_environment

    executable = _authorized_codex_executable(route)
    if executable is None:
        return None
    deadline = time.monotonic() + timeout
    env = {**os.environ, **native_child_path_environment()}
    try:
        with private_cli_directory("codex-allowance-") as workdir:
            env["PWD"] = str(workdir)
            process = subprocess.Popen(  # noqa: S603 - the resolved native executable, fixed argv
                [executable, "app-server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=str(workdir),
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                # Its own process group, so cleanup reaches any child that
                # inherited stdout and the reader always sees end of file.
                start_new_session=os.name != "nt",
            )
            try:
                lines: queue.Queue[str | None] = queue.Queue()
                threading.Thread(
                    target=_read_lines,
                    args=(process.stdout, lines),
                    name="codex-allowance-reader",
                    daemon=True,
                ).start()
                stdin = process.stdin
                if stdin is None:
                    return None
                stdin.write("".join(json.dumps(r) + "\n" for r in _REQUESTS))
                stdin.flush()
                result = _await_result(lines, deadline)
            finally:
                _stop(process)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.warning(
            "event=codex_allowance_unreadable error_class=%s", type(exc).__name__
        )
        return None
    return remaining_percent(result)


__all__ = [
    "CODEX_ALLOWANCE_READ_TIMEOUT_SECONDS",
    "read_codex_remaining_percent",
    "remaining_percent",
]
