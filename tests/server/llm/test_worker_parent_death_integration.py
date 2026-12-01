"""Invariant: no completion worker or its children outlive the launching process.

A parent process that dies mid-call (crash, OOM kill, SIGKILL) cannot run its
hard-timeout cleanup. Its completion worker, a host-CLI launch owner, the CLI
and anything that CLI started must then stop on their own, so nothing keeps
sending the call's data to a provider after its owner is gone.
"""

import contextlib
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_STOP_BOUND_SECONDS = 10.0


class _FakeProvider(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.arrivals: list[tuple[float, str]] = []
        self.lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def roles_seen(self) -> set[str]:
        with self.lock:
            return {role for _, role in self.arrivals}

    def arrivals_after(self, moment: float) -> list[tuple[float, str]]:
        with self.lock:
            return [arrival for arrival in self.arrivals if arrival[0] > moment]


class _Handler(BaseHTTPRequestHandler):
    server: _FakeProvider

    def do_POST(self) -> None:  # noqa: N802 - http.server hook name
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        role = self.path.strip("/").split("/")[0]
        with self.server.lock:
            self.server.arrivals.append((time.monotonic(), role))
        if role == "sdk":
            # Retryable for every vendor SDK: ask for an immediate retry.
            body = b'{"error": {"message": "busy", "type": "server_error"}}'
            self.send_response(503)
            self.send_header("retry-after-ms", "20")
            self.send_header("x-should-retry", "true")
        else:
            body = b"ok"
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


def _stopped(process: psutil.Process) -> bool:
    try:
        return process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@pytest.mark.parametrize(
    ("mode", "senders"),
    [("sdk", {"sdk"}), ("cli", {"cli", "grandchild"})],
    ids=["api-key-provider", "host-cli-with-descendant"],
)
def test_completion_tree_stops_when_launching_process_is_killed(
    tmp_path, mode, senders
):
    provider = _FakeProvider()
    serving = threading.Thread(target=provider.serve_forever, daemon=True)
    serving.start()
    env = {
        **os.environ,
        "PYTHONPATH": str(_REPO_ROOT),
        "PYTHON_DOTENV_DISABLED": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "true",
        "NO_PROXY": "127.0.0.1",
        "no_proxy": "127.0.0.1",
    }
    parent = subprocess.Popen(  # noqa: S603 - this test's own launching process
        [
            sys.executable,
            "-c",
            "from tests.server.llm._parent_death_helpers import main; main()",
            mode,
            provider.url,
        ],
        cwd=_REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    tree: list[psutil.Process] = []
    try:
        end = time.monotonic() + 60
        while not senders <= provider.roles_seen() and time.monotonic() < end:
            assert parent.poll() is None, parent.communicate()[0].decode()[-3000:]
            time.sleep(0.05)
        assert senders <= provider.roles_seen(), "The call never reached the provider"
        tree = psutil.Process(parent.pid).children(recursive=True)
        assert tree, "The completion did not run in a worker subprocess"

        parent.kill()  # SIGKILL on POSIX, TerminateProcess on Windows.
        parent.wait(timeout=10)
        killed_at = time.monotonic()

        while (
            not all(_stopped(process) for process in tree)
            and time.monotonic() < killed_at + _STOP_BOUND_SECONDS
        ):
            time.sleep(0.05)
        survivors = [
            (process.pid, process.cmdline()[:3])
            for process in tree
            if not _stopped(process)
        ]
        assert not survivors, f"Outlived the launching process: {survivors}"
        stopped_at = time.monotonic()
        time.sleep(1.0)
        assert provider.arrivals_after(stopped_at) == []
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=10)
        for process in tree:
            with contextlib.suppress(psutil.NoSuchProcess):
                process.kill()
        provider.shutdown()
        provider.server_close()
