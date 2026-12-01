"""Read how much of a Codex subscription allowance is left, without spending it.

The Codex CLI reports its account's usage windows through its app server
(``codex app-server``, JSON-RPC over stdio). The request is
``account/rateLimits/read``; its result's ``rateLimits`` snapshot carries a
``primary`` and an optional ``secondary`` window, each with a required
``usedPercent``, and ``ordinaryUsageAllowed`` is the backend's own permission
for ordinary included usage. That schema is what
``codex app-server generate-json-schema`` emits (``GetAccountRateLimitsResponse``)
for the CLI this was written against (codex-cli 0.170.0).

The read sends no prompt and spends no allowance. It launches the same
executable the native ``local-cli/codex`` route dispatches to, with the same
account-directory environment, from a private empty working directory, so the
account it reads is the account the tuner's calls would be billed to.

The app server exits as soon as its stdin closes, before answering an
asynchronous read, so the probe keeps stdin open until the response arrives
or its deadline passes, then stops the process.

Every failure answers ``None`` ("unknown"); the caller decides what unknown
means. Nothing here logs or returns account identifiers.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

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


def remaining_percent(result: Any) -> float | None:
    """The share of the allowance left, from one ``account/rateLimits/read`` result.

    The tightest window decides: the larger ``usedPercent`` of ``primary`` and
    ``secondary``. A backend that says ordinary usage is not allowed leaves 0.

    Args:
        result (Any): The JSON-RPC ``result`` object.

    Returns:
        float | None: Percent remaining in ``[0, 100]``, or ``None`` when the
        result carries no usable window.
    """
    if not isinstance(result, dict):
        return None
    if result.get("ordinaryUsageAllowed") is False:
        return 0.0
    snapshot = result.get("rateLimits")
    if not isinstance(snapshot, dict):
        return None
    used: list[float] = []
    for name in ("primary", "secondary"):
        window = snapshot.get(name)
        if window is None:
            continue
        value = window.get("usedPercent") if isinstance(window, dict) else None
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        used.append(float(value))
    if not used:
        return None
    return min(100.0, max(0.0, 100.0 - max(used)))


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


def read_codex_remaining_percent(
    *, timeout: float = CODEX_ALLOWANCE_READ_TIMEOUT_SECONDS
) -> float | None:
    """Ask the configured Codex CLI how much of its allowance is left.

    Args:
        timeout (float): Seconds the whole read may take.

    Returns:
        float | None: Percent remaining, or ``None`` when it cannot be read
        (no Codex executable, an older CLI without the read, an API-key login
        without a subscription window, a timeout or any other failure).
    """
    from reflexio.server.llm._native_cli import private_cli_directory
    from reflexio.server.llm._native_model_ref import native_child_path_environment
    from reflexio.server.llm.providers.native_cli_provider import (
        _resolve_cli_path,  # noqa: PLC2701 - the resolver dispatch launches with
    )

    executable = _resolve_cli_path("codex")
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
                process.kill()
                process.wait(timeout=5)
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
