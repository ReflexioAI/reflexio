"""Tests for service process utility helpers."""

from __future__ import annotations

import io
import os
import select
import shutil
import signal
import socket
import sys
import tempfile
import threading
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from reflexio.cli import utils


class _FakeProcess:
    def __init__(
        self, *, pid: int, polls_to_exit: int | None, returncode: int = 0
    ) -> None:
        self.pid = pid
        self.stdout = io.BytesIO()
        self._polls_to_exit = polls_to_exit
        self._returncode = returncode
        self._poll_count = 0
        self.terminated = False

    def poll(self) -> int | None:
        self._poll_count += 1
        if self._polls_to_exit is not None and self._poll_count >= self._polls_to_exit:
            return self._returncode
        return None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return self._returncode

    def kill(self) -> None:
        self.terminated = True


def _patch_run_services_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    pidfile = tmp_path / "services.json"
    monkeypatch.setattr(utils, "ensure_requested_ports_available", lambda _ports: None)
    monkeypatch.setattr(utils, "get_pidfile_path", lambda _ports: pidfile)
    monkeypatch.setattr(
        utils,
        "get_stop_request_path",
        lambda name, port: tmp_path / f"{name}_{port}.stop",
    )
    monkeypatch.setattr(utils.signal, "signal", lambda *_args: None)
    clock = [0.0]
    monkeypatch.setattr(utils.time, "monotonic", lambda: clock[0])

    def advance_time(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(
        utils.time,
        "sleep",
        advance_time,
    )
    return pidfile


def test_pidfile_path_uses_platform_temp_dir() -> None:
    path = utils.get_pidfile_path({"backend": 8071})

    assert path.parent == Path(tempfile.gettempdir())
    assert str(path).startswith(tempfile.gettempdir())
    assert path.name.startswith("reflexio_services_")


def test_find_pids_on_port_reports_bound_sockets_not_clients(monkeypatch) -> None:
    calls: list[list[str]] = []
    # One listener (123), one orphaned bound-but-not-listening socket (456),
    # and one client merely connected to the port (789) which must be excluded.
    lsof_output = (
        "p123\n"
        "f13\n"
        "n*:8090\n"
        "p456\n"
        "f3\n"
        "n127.0.0.1:8090\n"
        "p789\n"
        "f91\n"
        "n127.0.0.1:55006->127.0.0.1:8090\n"
    )

    def fake_run(
        cmd: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> CompletedProcess[str]:
        calls.append(cmd)
        assert capture_output is True
        assert text is True
        assert check is False
        return CompletedProcess(cmd, 0, stdout=lsof_output)

    monkeypatch.setattr(utils.subprocess, "run", fake_run)

    assert utils.find_pids_on_port(8090) == [123, 456]
    assert calls == [["lsof", "-nP", "-Fpn", "-iTCP:8090"]]


def test_find_pids_on_port_ignores_other_ports_with_same_suffix(monkeypatch) -> None:
    def fake_run(cmd: list[str], **_kwargs) -> CompletedProcess[str]:
        return CompletedProcess(cmd, 0, stdout="p123\nn*:18090\n")

    monkeypatch.setattr(utils.subprocess, "run", fake_run)

    assert utils.find_pids_on_port(8090) == []


def test_find_pids_on_port_falls_back_to_ss(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs) -> CompletedProcess[str]:
        calls.append(cmd)
        if cmd[0] == "lsof":
            return CompletedProcess(cmd, 1, stdout="")
        return CompletedProcess(
            cmd,
            0,
            stdout=(
                "CLOSE 0 0 127.0.0.1:8090 0.0.0.0:* "
                'users:(("python",pid=456,fd=7),("python",pid=456,fd=8))\n'
                "ESTAB 0 0 127.0.0.1:8090 127.0.0.1:55006 "
                'users:(("client",pid=789,fd=9))\n'
            ),
        )

    monkeypatch.setattr(utils.subprocess, "run", fake_run)

    assert utils.find_pids_on_port(8090) == [456]
    assert calls == [
        ["lsof", "-nP", "-Fpn", "-iTCP:8090"],
        ["ss", "-tanpH", "sport", "=", ":8090"],
    ]


@pytest.mark.skipif(
    shutil.which("ss" if sys.platform.startswith("linux") else "lsof") is None,
    reason="the platform's bound-socket inspection tool is unavailable",
)
def test_find_pids_on_port_detects_bound_socket_without_listen() -> None:
    # Regression: an orphaned process can hold a port bound without listening
    # (e.g. a leaked uvicorn --reload worker); it must still be detected.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

        detected = utils.find_pids_on_port(port)
        if sys.platform.startswith("linux") and os.getpid() not in detected:
            probe = utils.subprocess.run(
                ["ss", "-tanpH", "sport", "=", f":{port}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if f"pid={os.getpid()}" not in probe.stdout:
                pytest.skip("ss cannot expose process metadata for this socket")

        assert os.getpid() in detected


def test_requested_port_conflicts_detect_duplicate_service_ports(
    monkeypatch,
) -> None:
    monkeypatch.setattr(utils, "find_pids_on_port", lambda _port: [])

    conflicts = utils.get_requested_port_conflicts(
        {"frontend": 8090, "docs": 8090, "backend": 8091}
    )

    assert conflicts == ["port 8090 is assigned to multiple services: docs, frontend"]


def test_requested_port_conflicts_detect_occupied_ports(monkeypatch) -> None:
    monkeypatch.setattr(
        utils,
        "find_pids_on_port",
        lambda port: [123, 456] if port == 8090 else [],
    )

    conflicts = utils.get_requested_port_conflicts({"frontend": 8090, "docs": 8092})

    assert conflicts == ["frontend port 8090 is already in use by PID(s): 123, 456"]


@pytest.mark.unit
def test_run_services_respawns_unexpected_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Respawn a service after an unexpected non-zero exit."""
    pidfile = _patch_run_services_environment(monkeypatch, tmp_path)
    pidfile_writes: list[tuple[Path, dict[str, int]]] = []
    original_write_pidfile = utils.write_pidfile

    def record_pidfile(path: Path, pids: dict[str, int]) -> None:
        original_write_pidfile(path, pids)
        pidfile_writes.append((path, pids.copy()))

    monkeypatch.setattr(utils, "write_pidfile", record_pidfile)
    started: list[_FakeProcess] = []

    def fake_popen(*_args, **_kwargs) -> _FakeProcess:
        proc = _FakeProcess(
            pid=1000 + len(started),
            polls_to_exit=1,
            returncode=1 if not started else 0,
        )
        started.append(proc)
        return proc

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)

    utils.run_services(
        [utils.ServiceConfig(name="backend", command=["fake-backend"])],
        {"backend": 8071},
    )

    assert len(started) == 2
    assert started[0].pid != started[1].pid
    assert (pidfile, {"backend": started[1].pid}) in pidfile_writes


@pytest.mark.unit
def test_run_services_cleans_up_when_initial_service_start_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Terminate earlier children when a later initial launch fails."""
    pidfile = _patch_run_services_environment(monkeypatch, tmp_path)
    started: list[_FakeProcess] = []

    def fake_popen(*_args, **_kwargs) -> _FakeProcess:
        if started:
            raise OSError("simulated initial spawn failure")
        proc = _FakeProcess(pid=1000, polls_to_exit=None)
        started.append(proc)
        return proc

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(utils, "_wait_for_all_ready", lambda *_args, **_kwargs: True)

    with pytest.raises(OSError, match="simulated initial spawn failure"):
        utils.run_services(
            [
                utils.ServiceConfig(name="backend", command=["backend"]),
                utils.ServiceConfig(name="embedding", command=["embedding"]),
            ],
            {"backend": 8071, "embedding": 8072},
        )

    assert started[0].terminated is True
    assert pidfile.exists() is False


@pytest.mark.unit
def test_wait_for_all_ready_returns_when_process_exits() -> None:
    """Do not wait for the full readiness timeout after a child exits."""
    ready_event = threading.Event()
    process = _FakeProcess(pid=1000, polls_to_exit=1, returncode=1)

    assert (
        utils._wait_for_all_ready({"backend": ready_event}, {"backend": process})
        is False
    )
    assert process._poll_count == 1


@pytest.mark.unit
def test_run_services_calls_on_all_ready_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Invoke the readiness callback once after all services are ready."""
    _patch_run_services_environment(monkeypatch, tmp_path)
    monkeypatch.setattr(utils, "_wait_for_all_ready", lambda _events, _processes: True)
    started: list[_FakeProcess] = []
    ready_calls: list[dict[str, int]] = []

    def fake_popen(*_args, **_kwargs) -> _FakeProcess:
        proc = _FakeProcess(pid=1000 + len(started), polls_to_exit=1, returncode=0)
        started.append(proc)
        return proc

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)

    utils.run_services(
        [utils.ServiceConfig(name="backend", command=["backend"])],
        {"backend": 8071},
        on_all_ready=lambda ports: ready_calls.append(ports),
    )

    assert ready_calls == [{"backend": 8071}]


@pytest.mark.unit
def test_run_services_waits_for_local_embedding_before_starting_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Do not start backend lifespan work before local inference is ready."""
    _patch_run_services_environment(monkeypatch, tmp_path)
    lifecycle: list[str] = []

    def fake_popen(command, **_kwargs) -> _FakeProcess:
        lifecycle.append(f"start:{command[0]}")
        return _FakeProcess(pid=1000 + len(lifecycle), polls_to_exit=1)

    def fake_wait_for_ready(ready_events, processes, *, timeout, stop_request) -> bool:
        assert set(ready_events) == {"embedding"}
        assert set(processes) == {"embedding"}
        assert timeout == utils._LOCAL_INFERENCE_READY_TIMEOUT_SECS
        lifecycle.append("ready:embedding")
        return True

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(utils, "_wait_for_all_ready", fake_wait_for_ready)

    utils.run_services(
        [
            utils.ServiceConfig(name="embedding", command=["embedding"]),
            utils.ServiceConfig(name="backend", command=["backend"]),
        ],
        {"embedding": 8072, "backend": 8071},
    )

    assert lifecycle[:3] == [
        "start:embedding",
        "ready:embedding",
        "start:backend",
    ]


@pytest.mark.unit
def test_run_services_aborts_when_local_embedding_is_not_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Clean up local inference and never start backend when readiness fails."""
    _patch_run_services_environment(monkeypatch, tmp_path)
    started: list[tuple[str, _FakeProcess]] = []

    def fake_popen(command, **_kwargs) -> _FakeProcess:
        proc = _FakeProcess(pid=1000 + len(started), polls_to_exit=1)
        started.append((command[0], proc))
        return proc

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(utils, "_wait_for_all_ready", lambda *_args, **_kwargs: False)

    with pytest.raises(RuntimeError, match=r"embedding.*ready"):
        utils.run_services(
            [
                utils.ServiceConfig(name="embedding", command=["embedding"]),
                utils.ServiceConfig(name="backend", command=["backend"]),
            ],
            {"embedding": 8072, "backend": 8071},
        )

    assert [name for name, _proc in started] == ["embedding"]
    assert started[0][1].terminated is True


@pytest.mark.unit
def test_run_services_does_not_respawn_an_explicitly_stopped_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Honor a stop request written by a separate stop-services command."""
    _patch_run_services_environment(monkeypatch, tmp_path)
    monkeypatch.setattr(utils, "_wait_for_all_ready", lambda _events, _processes: True)
    started: list[_FakeProcess] = []

    def fake_popen(*_args, **_kwargs) -> _FakeProcess:
        proc = _FakeProcess(pid=1000 + len(started), polls_to_exit=1, returncode=1)
        started.append(proc)
        return proc

    def request_stop(_ports: dict[str, int]) -> None:
        utils.get_stop_request_path("backend", 8071).touch()

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)

    utils.run_services(
        [utils.ServiceConfig(name="backend", command=["backend"])],
        {"backend": 8071},
        on_all_ready=request_stop,
    )

    assert len(started) == 1


def test_stop_services_writes_intent_before_killing_saved_pids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pidfile = tmp_path / "services.json"
    pidfile.write_text('{"backend": 1234}')
    stop_requests: list[list[int]] = []
    stop_request_path = tmp_path / "backend_8071.stop"
    monkeypatch.setattr(utils, "get_pidfile_path", lambda _ports: pidfile)
    monkeypatch.setattr(
        utils,
        "get_stop_request_path",
        lambda _name, _port: stop_request_path,
    )
    monkeypatch.setattr(utils, "find_pids_on_port", lambda _port: [])
    monkeypatch.setattr(utils, "find_pids_by_pattern", lambda _pattern: [])

    def record_stop(pids: list[int], **_kwargs: object) -> None:
        assert stop_request_path.exists()
        stop_requests.append(pids)

    monkeypatch.setattr(
        utils,
        "kill_processes",
        record_stop,
    )

    utils.stop_services({"backend": 8071}, {"backend": "backend"})

    assert stop_requests == [[1234]]
    assert stop_request_path.exists()
    utils.remove_pidfile(stop_request_path)


@pytest.mark.unit
def test_run_services_gives_up_on_crash_loop_and_keeps_sibling_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Give up on one crash-looping service while supervising its sibling."""
    _patch_run_services_environment(monkeypatch, tmp_path)
    started: list[tuple[str, _FakeProcess]] = []

    def fake_popen(command, **_kwargs) -> _FakeProcess:
        name = command[0]
        proc = _FakeProcess(
            pid=1000 + len(started),
            polls_to_exit=1 if name == "crash" else 10,
            returncode=1 if name == "crash" else 0,
        )
        started.append((name, proc))
        return proc

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)

    utils.run_services(
        [
            utils.ServiceConfig(name="crash", command=["crash"]),
            utils.ServiceConfig(name="sibling", command=["sibling"]),
        ],
        {"crash": 8071, "sibling": 8072},
    )

    assert [name for name, _proc in started] == [
        "crash",
        "sibling",
        "crash",
        "crash",
        "crash",
        "crash",
    ]
    sibling = next(proc for name, proc in started if name == "sibling")
    assert sibling._poll_count == 10
    assert sibling.terminated is False
    assert "marked degraded after 5 rapid failures" in capsys.readouterr().out


@pytest.mark.unit
@pytest.mark.parametrize(
    ("exit_code", "spawn_fails", "polls_to_exit", "expected_attempts"),
    [
        (0, False, 1, 1),
        (1, False, 1, 5),
        (1, True, 1, 2),
        # At a half-second poll interval, each attempt lasts 40 seconds.
        # It outlives the rapid-crash window without ever becoming ready.
        (1, False, 81, 5),
        # A still-running backend can spend longer than the old shell
        # grace interval in a SQLite migration before it reports readiness.
        (1, False, 201, 5),
    ],
)
def test_run_services_reaps_sibling_when_required_child_cannot_return(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exit_code: int,
    spawn_fails: bool,
    polls_to_exit: int | None,
    expected_attempts: int,
) -> None:
    pidfile = _patch_run_services_environment(monkeypatch, tmp_path)
    sibling = _FakeProcess(pid=1001, polls_to_exit=None)
    attempts = []
    startup: list[bool] = []

    def fake_popen(command, **_kwargs):
        if command[0] == "sibling":
            return sibling
        attempts.append(command)
        if spawn_fails and len(attempts) == 2:
            raise OSError("backend binary unavailable")
        return _FakeProcess(
            pid=1100 + len(attempts),
            polls_to_exit=polls_to_exit,
            returncode=exit_code,
        )

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)

    with pytest.raises(RuntimeError, match="Required service backend stopped"):
        utils.run_services(
            [
                utils.ServiceConfig(name="backend", command=["backend"]),
                utils.ServiceConfig(name="sibling", command=["sibling"]),
            ],
            {"backend": 8071, "sibling": 8072},
            required_service="backend",
            on_starting=startup.append,
        )

    assert len(attempts) == expected_attempts
    assert startup == [True, False]
    assert sibling.terminated
    assert not pidfile.exists()


@pytest.mark.parametrize(
    ("message", "should_be_ready"),
    [(b"Application startup complete", False), (b"Uvicorn running on", True)],
)
def test_embedded_readiness_requires_the_listener(message, should_be_ready) -> None:
    process = _FakeProcess(pid=1000, polls_to_exit=None)
    process.stdout = io.BytesIO(message + b"\n")
    ready = threading.Event()
    utils._stream_output(process.stdout, "backend", print, ready, "Uvicorn running on")
    assert ready.is_set() is should_be_ready


@pytest.mark.parametrize("scenario", ["single", "exhausted", "healthy_exit"])
def test_ready_embedded_child_without_event_loop_progress_is_replaced(
    monkeypatch, tmp_path, scenario
):
    pidfile = _patch_run_services_environment(monkeypatch, tmp_path)
    monkeypatch.setattr(utils, "_SERVICE_HEALTHY_WINDOW_SECS", 2.0)
    attempts = []

    class InlineReader:
        def __init__(self, *, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

        def join(self, timeout):
            pass

    real_thread = utils.threading.Thread

    def reader_thread(*, target, args=(), daemon):
        if target is utils._stream_output:
            return InlineReader(target=target, args=args, daemon=daemon)
        return real_thread(target=target, args=args, daemon=daemon)

    monkeypatch.setattr(utils.threading, "Thread", reader_thread)

    channels = []
    open_channel = utils._ListenerLiveness.open

    def record_channel():
        channel = open_channel()
        channels.append(channel)
        return channel

    monkeypatch.setattr(utils._ListenerLiveness, "open", record_channel)

    class Listener(_FakeProcess):
        generation: bytes
        endpoint: tuple[str, int]
        spawned_at: float
        receiver: socket.socket

        def kill(self) -> None:
            assert not self.terminated, "the same listener was killed twice"
            self._returncode = -1
            self._polls_to_exit = self._poll_count + 9
            super().kill()

        def report_progress(self):
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                sender.sendto(
                    self.generation + utils.EMBEDDED_BACKEND_PROGRESS, self.endpoint
                )
            assert select.select([self.receiver], [], [], 1)[0]

    from reflexio.server.llm import _native_cli_process as scratch

    def retire_empty_generation(root):
        # Listener processes and the clock in this test are synthetic.
        (root / scratch._SCRATCH_OWNER).unlink()
        root.rmdir()
        return True

    monkeypatch.setattr(scratch, "retire_embedded_scratch", retire_empty_generation)
    monkeypatch.setattr(utils.tempfile, "tempdir", str(tmp_path))

    def fake_popen(command, **_kwargs):
        assert command[1] == "--supervisor-heartbeat"
        process = Listener(pid=1000 + len(attempts), polls_to_exit=None)
        process.endpoint = ("127.0.0.1", int(command[2]))
        process.generation = bytes.fromhex(command[3])
        process.receiver = channels[-1].transport
        process.spawned_at = utils.time.monotonic()
        process.stdout = io.BytesIO(b"Uvicorn running on\n")
        attempts.append(process)
        process.report_progress()
        return process

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)
    real_sleep = utils.time.sleep

    def limit_test(seconds):
        real_sleep(seconds)
        if scenario == "healthy_exit" and len(attempts) == 5:
            child = attempts[-1]
            if child._polls_to_exit is None:
                elapsed = utils.time.monotonic() - child.spawned_at
                child.report_progress()
                if elapsed > 3:
                    child._returncode = 1
                    child._polls_to_exit = 0
        if (scenario, len(attempts)) in {("single", 2), ("healthy_exit", 7)}:
            (tmp_path / "backend_8071.stop").touch()
        if utils.time.monotonic() > 70:
            pytest.fail("watchdog never completed recovery")

    monkeypatch.setattr(utils.time, "sleep", limit_test)

    def supervise():
        utils.run_services(
            [
                utils.ServiceConfig(
                    name="backend",
                    command=["backend"],
                    ready_marker="Uvicorn running on",
                    watch_listener_startup=True,
                )
            ],
            {"backend": 8071},
            required_service="backend",
        )

    if scenario == "exhausted":
        with pytest.raises(RuntimeError, match="Required service backend stopped"):
            supervise()
        assert len(attempts) == utils._SERVICE_MAX_RAPID_FAILURES
    else:
        supervise()
        assert len(attempts) == (2 if scenario == "single" else 7)
    assert attempts[0].terminated
    assert not pidfile.exists()


def test_embedded_output_does_not_wait_for_a_blocked_sink(monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    class Sink(io.StringIO):
        def write(self, message):
            entered.set()
            assert release.wait(timeout=5)
            return super().write(message)

    monkeypatch.setattr(utils.sys, "stdout", Sink())
    output = utils._EmbeddedServiceOutput()
    try:
        output.submit("first")
        assert entered.wait(timeout=1)
        record = "x" * (16 * 1024 - 1)
        for _ in range(output._MAX_PENDING_RECORDS + 1):
            output.submit(record)
        assert output.pending_bytes == output._MAX_PENDING_BYTES
        assert len(output.messages) < output._MAX_PENDING_RECORDS
        output.close()
        assert output.thread.is_alive()
    finally:
        release.set()
        output.close()
    assert not output.thread.is_alive()


@pytest.mark.skipif(os.name == "nt", reason="POSIX nonblocking pipe regression")
def test_embedded_output_resumes_after_a_nonblocking_pipe_fills(monkeypatch):
    reader, writer = os.pipe()
    os.set_blocking(reader, False)
    os.set_blocking(writer, False)

    class Sink:
        encoding = "utf-8"

        def fileno(self):
            return writer

        def isatty(self):
            return False

    attempted = threading.Event()
    real_write = os.write

    def observe_write(fd, data):
        try:
            return real_write(fd, data)
        except BlockingIOError:
            attempted.set()
            raise

    try:
        with pytest.raises(BlockingIOError):
            while True:
                real_write(writer, b"x" * 4096)
        monkeypatch.setattr(utils.sys, "stdout", Sink())
        monkeypatch.setattr(utils.os, "write", observe_write)
        output = utils._EmbeddedServiceOutput()
        try:
            output.submit("first recovered record")
            assert attempted.wait(timeout=1)
            received = bytearray()
            deadline = utils.time.monotonic() + 2
            while b"first recovered record\n" not in received:
                remaining = deadline - utils.time.monotonic()
                assert remaining > 0 and select.select([reader], [], [], remaining)[0]
                received.extend(os.read(reader, 8192))
            assert output.thread.is_alive()
        finally:
            output.close()
    finally:
        os.close(reader)
        os.close(writer)


@pytest.mark.parametrize("buffered", [True, False])
def test_embedded_output_uses_the_raw_console_adapter(monkeypatch, buffered):
    raw = io.BytesIO()

    class Buffer:
        def __init__(self):
            self.raw = raw

    class Console:
        encoding = "utf-8"
        buffer = Buffer() if buffered else raw

        def isatty(self):
            return True

        def fileno(self):
            pytest.fail("the raw console adapter already owns the descriptor")

    sink = Console()
    monkeypatch.setattr(utils.sys, "stdout", sink)
    output = utils._EmbeddedServiceOutput()
    try:
        output.submit("Ready — 日本語")
    finally:
        output.close()
    assert raw.getvalue().decode("utf-8") == "Ready — 日本語\n"


def test_embedded_output_keeps_complete_long_records(monkeypatch):
    sink = io.StringIO()
    monkeypatch.setattr(utils.sys, "stdout", sink)
    output = utils._EmbeddedServiceOutput()
    ordinary = "x" * 12_000 + "diagnostic tail"
    try:
        output.submit("startup banner")
        output.submit(ordinary)
        output.submit("x" * (output._MAX_PENDING_BYTES + 1))
    finally:
        output.close()
    logs = sink.getvalue().splitlines()
    assert logs[:2] == ["startup banner", ordinary]
    assert logs[2].startswith("[embedded] Omitted an oversized log record")


def test_listener_progress_ignores_other_generations_and_tolerates_pauses(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(utils.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(utils, "_SERVICE_HEALTHY_WINDOW_SECS", 2.0)
    listener = utils._ListenerLiveness.open()
    with listener.transport, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        endpoint = listener.transport.getsockname()

        def report(packet):
            sender.sendto(packet, endpoint)
            assert select.select([listener.transport], [], [], 1)[0]

        report(listener.generation + utils.EMBEDDED_BACKEND_PROGRESS)
        assert not listener.poll()
        clock[0] += 600
        assert not listener.poll()
        for _ in range(3):
            clock[0] += 0.5
            report(b"previous-child" + utils.EMBEDDED_BACKEND_DRAINING)
            expired = listener.poll()
        assert expired and not listener.stable_progress

        for _ in range(5):
            clock[0] += 0.5
            report(listener.generation + utils.EMBEDDED_BACKEND_PROGRESS)
            assert not listener.poll()
        assert listener.stable_progress
        report(listener.generation + utils.EMBEDDED_BACKEND_DRAINING)
        assert not listener.poll()
        for _ in range(3):
            clock[0] += 0.5
            report(listener.generation + utils.EMBEDDED_BACKEND_DRAINING)
            assert not listener.poll()
        clock[0] += 0.5
        report(listener.generation + utils.EMBEDDED_BACKEND_PROGRESS)
        assert not listener.poll()
        for _ in range(3):
            clock[0] += 0.5
            assert not listener.poll()
        clock[0] += 0.5
        assert listener.poll()


def test_supervisor_reaps_children_if_startup_observer_raises(monkeypatch, tmp_path):
    pidfile = _patch_run_services_environment(monkeypatch, tmp_path)
    backend = _FakeProcess(pid=1001, polls_to_exit=None)
    monkeypatch.setattr(utils.subprocess, "Popen", lambda *_a, **_k: backend)

    def observe(starting):
        if starting:
            raise OSError("status file unavailable")

    with pytest.raises(OSError, match="status file unavailable"):
        utils.run_services(
            [utils.ServiceConfig(name="backend", command=["backend"])],
            {"backend": 8071},
            on_starting=observe,
            required_service="backend",
        )

    assert backend.terminated
    assert not pidfile.exists()


def test_listener_watchdog_counts_only_time_outside_sqlite_migration(monkeypatch):
    now = 4.0
    monkeypatch.setattr(utils.time, "monotonic", lambda: now)
    startup = utils._ListenerStartup(deadline=10.0)

    startup.observe(utils.SQLITE_MIGRATION_STARTED)
    now = 100.0
    assert not startup.timed_out()
    startup.observe(utils.SQLITE_MIGRATION_FINISHED)
    now = 105.0
    assert not startup.timed_out()
    now = 106.0
    assert startup.timed_out()


def test_listener_readiness_is_visible_even_while_the_log_is_forwarded(monkeypatch):
    process = _FakeProcess(pid=1000, polls_to_exit=None)
    process.stdout = io.BytesIO(b"Uvicorn running on\n")
    startup = utils._ListenerStartup(deadline=0.0)

    class Output(io.StringIO):
        def write(self, message):
            assert "Uvicorn running on" in message
            assert startup.ready.is_set()
            assert not startup.timed_out()
            return super().write(message)

    monkeypatch.setattr(utils.sys, "stdout", Output())

    def write(message: str) -> None:
        utils.sys.stdout.write(message + "\n")

    utils._stream_output(
        process.stdout,
        "backend",
        write,
        startup.ready,
        "Uvicorn running on",
        startup,
    )


@pytest.mark.parametrize("phase", ["bound", "before_bind", "retry", "inference"])
def test_stopping_required_child_reaps_owned_services(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, phase: str
) -> None:
    pidfile = _patch_run_services_environment(monkeypatch, tmp_path)
    sibling = _FakeProcess(pid=1001, polls_to_exit=None)
    stop = utils.get_stop_request_path("backend", 8071)
    attempts: list[int] = []

    def fake_popen(command, **_kwargs):
        if command[0] != "backend":
            return sibling
        attempts.append(1)
        if phase == "bound":
            stop.touch()
        return _FakeProcess(
            pid=1002,
            polls_to_exit=None if phase == "before_bind" else 1,
            returncode=-15,
        )

    sleep = utils.time.sleep

    def stop_while_waiting(seconds):
        if phase != "bound":
            stop.touch()
        sleep(seconds)

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(utils.time, "sleep", stop_while_waiting)
    companion = "embedding" if phase == "inference" else "sibling"
    utils.run_services(
        [
            utils.ServiceConfig(name="backend", command=["backend"]),
            utils.ServiceConfig(name=companion, command=[companion]),
        ],
        {"backend": 8071, companion: 8072},
        required_service="backend",
    )

    assert len(attempts) == (0 if phase == "inference" else 1)
    assert sibling.terminated
    assert not pidfile.exists()
    assert not stop.exists()


@pytest.mark.unit
def test_run_services_does_not_respawn_during_shutdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Do not restart children after the supervisor receives SIGTERM."""
    _patch_run_services_environment(monkeypatch, tmp_path)
    handlers: dict[signal.Signals, object] = {}
    started: list[_FakeProcess] = []

    def capture_signal(signum, handler) -> None:
        handlers[signum] = handler

    def fake_popen(*_args, **_kwargs) -> _FakeProcess:
        proc = _FakeProcess(pid=1000 + len(started), polls_to_exit=None)
        started.append(proc)
        return proc

    def request_shutdown(_seconds: float) -> None:
        handler = handlers[signal.SIGTERM]
        assert callable(handler)
        handler(signal.SIGTERM, None)

    monkeypatch.setattr(utils.signal, "signal", capture_signal)
    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(utils.time, "sleep", request_shutdown)

    with pytest.raises(SystemExit):
        utils.run_services(
            [utils.ServiceConfig(name="backend", command=["backend"])],
            {"backend": 8071},
        )

    assert len(started) == 1
    assert started[0].terminated is True


@pytest.mark.unit
def test_run_services_does_not_respawn_clean_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Treat a clean exit as intentional and do not restart the service."""
    _patch_run_services_environment(monkeypatch, tmp_path)
    started: list[_FakeProcess] = []

    def fake_popen(*_args, **_kwargs) -> _FakeProcess:
        proc = _FakeProcess(pid=1000 + len(started), polls_to_exit=1, returncode=0)
        started.append(proc)
        return proc

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)

    utils.run_services(
        [utils.ServiceConfig(name="backend", command=["backend"])],
        {"backend": 8071},
    )

    assert len(started) == 1


@pytest.mark.unit
def test_run_services_drops_failed_respawn_without_stopping_sibling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Drop a child when respawn fails while keeping its sibling supervised."""
    _patch_run_services_environment(monkeypatch, tmp_path)
    started: list[tuple[str, _FakeProcess]] = []
    popen_calls = 0

    def fake_popen(command, **_kwargs) -> _FakeProcess:
        nonlocal popen_calls
        popen_calls += 1
        if popen_calls == 3:
            raise OSError("simulated spawn failure")
        name = command[0]
        proc = _FakeProcess(
            pid=1000 + len(started),
            polls_to_exit=1 if name == "crash" else 3,
            returncode=1 if name == "crash" else 0,
        )
        started.append((name, proc))
        return proc

    monkeypatch.setattr(utils.subprocess, "Popen", fake_popen)

    utils.run_services(
        [
            utils.ServiceConfig(name="crash", command=["crash"]),
            utils.ServiceConfig(name="sibling", command=["sibling"]),
        ],
        {"crash": 8071, "sibling": 8072},
    )

    assert popen_calls == 3
    assert [name for name, _proc in started] == ["crash", "sibling"]
    sibling = next(proc for name, proc in started if name == "sibling")
    assert sibling._poll_count == 3
    assert sibling.terminated is False
    assert "respawn failed; marked degraded: simulated spawn failure" in (
        capsys.readouterr().out
    )


@pytest.mark.unit
def test_cold_model_readiness_can_cross_the_ordinary_startup_deadline(monkeypatch):
    clock = [0.0]
    ready = threading.Event()
    process = _FakeProcess(pid=1000, polls_to_exit=None)
    monkeypatch.setattr(utils.time, "monotonic", lambda: clock[0])

    def advance(seconds):
        clock[0] += seconds
        if clock[0] >= 65:
            ready.set()

    monkeypatch.setattr(utils.time, "sleep", advance)
    assert utils._wait_for_all_ready(
        {"embedding": ready},
        {"embedding": process},
        timeout=utils._LOCAL_INFERENCE_READY_TIMEOUT_SECS,
    )
    assert 65 <= clock[0] < 66


@pytest.mark.unit
def test_model_readiness_still_has_a_bounded_timeout(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(utils.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        utils.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    assert not utils._wait_for_all_ready(
        {"embedding": threading.Event()},
        {"embedding": _FakeProcess(pid=1000, polls_to_exit=None)},
        timeout=utils._LOCAL_INFERENCE_READY_TIMEOUT_SECS,
    )
    assert clock[0] == utils._LOCAL_INFERENCE_READY_TIMEOUT_SECS


@pytest.mark.unit
@pytest.mark.parametrize(
    "exit_code,expected",
    [(1, "process exited with code 1"), (None, "timed out after 300s")],
)
def test_model_readiness_failure_names_exit_or_timeout(
    monkeypatch, tmp_path, exit_code, expected
):
    _patch_run_services_environment(monkeypatch, tmp_path)
    process = _FakeProcess(
        pid=1000,
        polls_to_exit=1 if exit_code is not None else None,
        returncode=exit_code or 0,
    )
    monkeypatch.setattr(utils.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(utils, "_wait_for_all_ready", lambda *_args, **_kwargs: False)
    with pytest.raises(RuntimeError, match=expected):
        utils.run_services(
            [
                utils.ServiceConfig(name="embedding", command=["embedding"]),
                utils.ServiceConfig(name="backend", command=["backend"]),
            ],
            {"embedding": 8072, "backend": 8071},
        )
    assert process.terminated


def test_supervisor_waits_for_delayed_model_process_before_launching_backend(
    monkeypatch, tmp_path
):
    """Real child output/thread readiness, with scaled deadlines and no model I/O."""
    marker = tmp_path / "model-ready"
    early_start = tmp_path / "backend-started-early"
    pidfile = tmp_path / "services.json"
    monkeypatch.setattr(utils, "ensure_requested_ports_available", lambda _: None)
    monkeypatch.setattr(utils, "get_pidfile_path", lambda _: pidfile)
    monkeypatch.setattr(
        utils,
        "get_stop_request_path",
        lambda name, port: tmp_path / f"{name}-{port}.stop",
    )
    monkeypatch.setattr(utils.signal, "signal", lambda *_: None)
    monkeypatch.setattr(utils, "_SERVICE_READY_TIMEOUT_SECS", 0.05)
    monkeypatch.setattr(utils, "_LOCAL_INFERENCE_READY_TIMEOUT_SECS", 2.0)
    monkeypatch.setattr(utils, "_SERVICE_READY_POLL_INTERVAL_SECS", 0.01)
    monkeypatch.setattr(utils, "_SERVICE_MONITOR_POLL_INTERVAL_SECS", 0.01)
    embedding_code = (
        "import time; from pathlib import Path; time.sleep(0.2); "
        f"Path({str(marker)!r}).write_text('ready'); "
        "print('Application startup complete.', flush=True); time.sleep(0.5)"
    )
    backend_code = (
        "from pathlib import Path; "
        f"ready = Path({str(marker)!r}).exists(); "
        f"None if ready else Path({str(early_start)!r}).write_text('started before model readiness'); "
        "assert ready; print('Application startup complete.', flush=True)"
    )
    utils.run_services(
        [
            utils.ServiceConfig(
                name="embedding", command=[sys.executable, "-u", "-c", embedding_code]
            ),
            utils.ServiceConfig(
                name="backend", command=[sys.executable, "-u", "-c", backend_code]
            ),
        ],
        {"embedding": 8072, "backend": 8071},
    )
    assert marker.read_text() == "ready"
    assert not early_start.exists(), (
        "The first backend launch must wait for model readiness"
    )
    assert not pidfile.exists()


@pytest.mark.unit
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="os.kill(SIGTERM) is TerminateProcess on Windows; no handler runs",
)
@pytest.mark.parametrize("phase", ["output", "ready"])
def test_shutdown_signal_unwinds_before_cleanup(tmp_path: Path, phase: str) -> None:
    """Signals must release interrupted locks and reap children during startup."""
    script = r"""import os,signal,sys
from pathlib import Path
from reflexio.cli import utils
home=Path(sys.argv[1])
phase=sys.argv[2]
utils.get_pidfile_path=lambda ports: home/'services.json'
utils.get_stop_request_path=lambda name,port: home/'backend.stop'
utils.ensure_requested_ports_available=lambda ports: None
children=[]
original_popen=utils.subprocess.Popen
def spawn(*args,**kwargs):
    child=original_popen(*args,**kwargs)
    children.append(child)
    return child
utils.subprocess.Popen=spawn
original_write=utils._ServiceSupervisor.write_output
fired=False
def interrupt_output(self,message):
    global fired
    if phase=='output' and 'started (PID' in message and not fired:
        fired=True
        with self.output_lock:
            os.kill(os.getpid(),signal.SIGTERM)
    original_write(self,message)
utils._ServiceSupervisor.write_output=interrupt_output
def ready(ports):
    os.kill(os.getpid(),signal.SIGTERM)
# Deliver a second signal during cleanup: it must not reenter logging or reap.
original_stop=utils._ServiceSupervisor.stop_started_services
def stop(self):
    os.kill(os.getpid(),signal.SIGTERM)
    original_stop(self)
utils._ServiceSupervisor.stop_started_services=stop
try:
    utils.run_services([utils.ServiceConfig(name='backend',command=[sys.executable,'-u','-c',"import time;print('Application startup complete.');time.sleep(60)"])],{'backend':8071},on_all_ready=ready)
except SystemExit as exc:
    assert exc.code==0
else:
    raise AssertionError('shutdown did not exit')
assert len(children)==1 and all(child.poll() is not None for child in children)
assert not (home/'services.json').exists()
print('clean shutdown')
"""
    with utils.subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path), phase],
        stdout=utils.subprocess.PIPE,
        stderr=utils.subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=12)
        except utils.subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate(timeout=5)
            raise
    assert process.returncode == 0, stderr
    assert "clean shutdown" in stdout
