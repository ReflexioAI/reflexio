"""Shared utilities for service process management."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import hashlib
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import Literal, Protocol

from reflexio.cli.log_format import format_service_line
from reflexio.native_compute import native_compute_env
from reflexio.startup_signals import (
    EMBEDDED_BACKEND_DRAINING,
    EMBEDDED_BACKEND_PROGRESS,
    SQLITE_MIGRATION_FINISHED,
    SQLITE_MIGRATION_STARTED,
)


@dataclasses.dataclass
class ServiceConfig:
    """Configuration for a single service to launch."""

    name: str
    command: list[str]
    cwd: str | None = None
    env: dict[str, str] | None = None
    ready_marker: str | None = None
    watch_listener_startup: bool = False


def get_env_port(name: str, default: int) -> int:
    """Read a port from an environment variable, falling back to default."""
    val = os.environ.get(name)
    if val is not None:
        try:
            return int(val)
        except ValueError:
            print(f"Warning: invalid {name}={val!r}, using default {default}")
    return default


def find_pids_on_port(port: int) -> list[int]:
    """
    Find process IDs with a TCP socket bound to the given port using lsof.

    Matches listeners and bound-but-not-listening sockets (e.g. an orphaned
    uvicorn --reload worker holding the port in CLOSED state, which blocks
    rebinding but is invisible to a LISTEN-only check). Client connections to
    the port (sockets with a peer address) are excluded so unrelated processes
    that merely connected to the service are never reported or killed.

    Args:
        port (int): TCP port to inspect

    Returns:
        list[int]: Sorted, de-duplicated PIDs holding a socket bound to the port
    """
    return _pids_from_lsof(port) or _pids_from_ss(port)


def _pids_from_lsof(port: int) -> list[int]:
    """Find port holders via ``lsof`` (the only option on macOS)."""
    try:
        result = subprocess.run(
            ["lsof", "-nP", "-Fpn", f"-iTCP:{port}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        result = None

    pids: set[int] = set()
    if result is not None and result.returncode == 0:
        current_pid: int | None = None
        suffix = f":{port}"
        for line in result.stdout.splitlines():
            if line.startswith("p") and line[1:].isdigit():
                current_pid = int(line[1:])
            elif line.startswith("n") and current_pid is not None:
                name = line[1:]
                if "->" not in name and name.endswith(suffix):
                    pids.add(current_pid)
    if pids:
        return sorted(pids)

    return []


def _pids_from_ss(port: int) -> list[int]:
    """Find port holders via ``ss`` — the Linux half of the CLOSED-socket case.

    On Linux ``lsof -iTCP:<port>`` reports nothing for a socket that is bound
    but never ``listen()``ed, even though the kernel still rejects a competing
    bind with EADDRINUSE. ``ss`` shows it as ``UNCONN``, so without this the
    orphaned-worker case ``find_pids_on_port`` exists to diagnose is invisible
    on exactly the platform the servers run on. Absent on macOS, where ``lsof``
    already covers it.
    """
    try:
        result = subprocess.run(
            ["ss", "-tanpH", "sport", "=", f":{port}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return []
    if result.returncode != 0:
        return []

    pids: set[int] = set()
    for line in result.stdout.splitlines():
        fields = line.split()
        # State Recv-Q Send-Q Local:Port Peer:Port users:((...)). A concrete
        # peer means the row is a connection that merely happens to use this
        # port as its source, not a holder of it — same exclusion as the
        # ``->`` check on the lsof path.
        if len(fields) < 5 or not fields[4].endswith(":*"):
            continue
        pids.update(int(pid) for pid in re.findall(r"pid=(\d+)", line))
    return sorted(pids)


def find_pids_by_pattern(pattern: str) -> list[int]:
    """Find process IDs matching a command pattern using pgrep."""
    try:
        result = subprocess.run(
            ["pgrep", "-f", pattern],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return [
                int(p) for p in result.stdout.strip().split("\n") if p.strip().isdigit()
            ]
    except FileNotFoundError:
        pass
    return []


def _port_bind_error(port: int, host: str) -> str | None:
    """Check the actual server bind address using its restart semantics.

    This is not proof that writers on other addresses or ports have stopped.
    """
    checked = False
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        for family, kind, protocol, _name, address in addresses:
            try:
                with socket.socket(family, kind, protocol) as probe:
                    if os.name == "nt":
                        # Windows reuse can steal a live listener's address.
                        probe.setsockopt(
                            socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1
                        )
                    else:
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    probe.bind(address)
                    probe.listen(1)
                    checked = True
            except OSError as exc:
                if (
                    family == socket.AF_INET6
                    and ":" not in host
                    and exc.errno
                    in {
                        errno.EAFNOSUPPORT,
                        errno.EPROTONOSUPPORT,
                        errno.EADDRNOTAVAIL,
                    }
                ):
                    # A hostname can resolve unavailable IPv6 alongside usable
                    # IPv4. An explicit IPv6 address must still fail closed.
                    continue
                raise
    except OSError as exc:
        return str(exc)
    return None if checked else "No usable bind address could be verified"


def get_requested_port_conflicts(
    ports: dict[str, int], *, host: str = "127.0.0.1"
) -> list[str]:
    """Return startup-blocking conflicts for requested service ports."""
    conflicts: list[str] = []
    services_by_port: dict[int, list[str]] = {}
    for name, port in ports.items():
        services_by_port.setdefault(port, []).append(name)

    for port, names in sorted(services_by_port.items()):
        if len(names) > 1:
            conflicts.append(
                f"port {port} is assigned to multiple services: {', '.join(sorted(names))}"
            )

    for name, port in sorted(ports.items()):
        pids = find_pids_on_port(port)
        if pids:
            pid_list = ", ".join(str(pid) for pid in sorted(set(pids)))
            conflicts.append(
                f"{name} port {port} is already in use by PID(s): {pid_list}"
            )
        elif error := _port_bind_error(port, host):
            conflicts.append(f"{name} port {port} cannot be bound: {error}")

    return conflicts


def ensure_requested_ports_available(
    ports: dict[str, int], *, host: str = "127.0.0.1"
) -> None:
    """Exit with a clear message when requested service ports are unavailable."""
    conflicts = get_requested_port_conflicts(ports, host=host)
    if not conflicts:
        return

    sys.stdout.write("Error: cannot start Reflexio services because ports conflict.\n")
    for conflict in conflicts:
        sys.stdout.write(f"  - {conflict}\n")
    sys.stdout.write(
        "Stop the existing service with `uv run reflexio services stop` or choose "
        "different BACKEND_PORT/FRONTEND_PORT/DOCS_PORT values.\n"
    )
    sys.stdout.flush()
    sys.exit(1)


def kill_processes(
    pids: list[int], graceful_timeout: float = 2.0, force: bool = False
) -> None:
    """Kill processes: SIGTERM first, then SIGKILL survivors after timeout."""
    if not pids:
        return

    unique_pids = list(set(pids))
    my_pid = os.getpid()
    unique_pids = [p for p in unique_pids if p != my_pid]

    if not unique_pids:
        return

    sig = signal.SIGKILL if force else signal.SIGTERM
    for pid in unique_pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            print(f"Warning: no permission to kill PID {pid}")

    if force:
        return

    time.sleep(graceful_timeout)

    for pid in unique_pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass


def get_pidfile_path(ports: dict[str, int]) -> Path:
    """Get a unique pidfile path based on the port combination."""
    port_str = json.dumps(ports, sort_keys=True)
    port_hash = hashlib.md5(port_str.encode()).hexdigest()[:8]  # noqa: S324
    return Path(tempfile.gettempdir()) / f"reflexio_services_{port_hash}.json"


def write_pidfile(pidfile: Path, service_pids: dict[str, int]) -> None:
    """Write service PIDs to the pidfile."""
    pidfile.write_text(json.dumps(service_pids, indent=2))


def read_pidfile(pidfile: Path) -> dict[str, int]:
    """Read service PIDs from the pidfile. Returns empty dict if not found."""
    if not pidfile.exists():
        return {}
    try:
        return json.loads(pidfile.read_text())
    except (json.JSONDecodeError, OSError):  # fmt: skip
        return {}


def remove_pidfile(pidfile: Path) -> None:
    """Remove the pidfile if it exists."""
    with contextlib.suppress(OSError):
        pidfile.unlink(missing_ok=True)


def get_stop_request_path(service_name: str, port: int) -> Path:
    """Get the marker path used to communicate an intentional child stop."""
    return Path(tempfile.gettempdir()) / f"reflexio_service_{service_name}_{port}.stop"


# Patterns that indicate a service is ready to accept requests
_READY_PATTERNS: dict[str, list[str]] = {
    "backend": ["Application startup complete"],
    "embedding": ["Application startup complete"],
    "frontend": ["Ready in"],
    "docs": ["Ready in"],
}

# Extra env vars to suppress noise from subprocesses at source
_NOISE_SUPPRESSION_ENV: dict[str, dict[str, str]] = {
    "backend": {"LITELLM_LOG": "ERROR"},
    "embedding": {"LITELLM_LOG": "ERROR"},
    "frontend": {"NODE_NO_WARNINGS": "1"},
    "docs": {"NODE_NO_WARNINGS": "1"},
}

# Keep supervisor tuning internal until operational evidence justifies exposing it.
_SERVICE_READY_TIMEOUT_SECS = 60.0
# First launch downloads and initializes embedding/reranker artifacts.
_LOCAL_INFERENCE_READY_TIMEOUT_SECS = 300.0
_SERVICE_READY_POLL_INTERVAL_SECS = 0.1
_SERVICE_MONITOR_POLL_INTERVAL_SECS = 0.5
_SCRATCH_REAP_MAX_RETRY_SECS = 30.0
_SERVICE_HEALTHY_WINDOW_SECS = 30.0
_SERVICE_MAX_RAPID_FAILURES = 5
_SERVICE_RESPAWN_DELAY_SECS = 2.0


class _PollableProcess(Protocol):
    def poll(self) -> int | None: ...


@dataclasses.dataclass
class _ListenerStartup:
    deadline: float
    ready: threading.Event = dataclasses.field(default_factory=threading.Event)
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    migration_started: float | None = None

    def observe(self, line: str, *, ready: bool = False) -> None:
        with self.lock:
            if ready:
                self.ready.set()
            if line == SQLITE_MIGRATION_STARTED and self.migration_started is None:
                self.migration_started = time.monotonic()
            elif (
                line == SQLITE_MIGRATION_FINISHED and self.migration_started is not None
            ):
                self.deadline += time.monotonic() - self.migration_started
                self.migration_started = None

    def timed_out(self) -> bool:
        with self.lock:
            return (
                not self.ready.is_set()
                and self.migration_started is None
                and time.monotonic() >= self.deadline
            )


@dataclasses.dataclass
class _ListenerLiveness:
    transport: socket.socket
    generation: bytes
    last_poll: float | None = None
    observed_silence: float = 0.0
    first_progress: float | None = None
    latest_progress: float | None = None
    stable_progress: bool = False
    draining: bool = False
    kill_requested: bool = False

    scratch_root: Path | None = None
    scratch_identity: tuple[int, int] | None = None

    @classmethod
    def open(cls) -> _ListenerLiveness:
        transport = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            transport.bind(("127.0.0.1", 0))
            transport.setblocking(False)
            return cls(transport, secrets.token_bytes(16))
        except BaseException:
            transport.close()
            raise

    def arguments(self) -> list[str]:
        if self.scratch_root is None:
            from reflexio.server.llm._native_cli_process import (
                record_scratch_generation,
            )

            self.scratch_root = Path(tempfile.mkdtemp(prefix="reflexio-embedded-"))
            identity = record_scratch_generation(self.scratch_root)
            self.scratch_identity = (identity.st_dev, identity.st_ino)
        if self.scratch_identity is None:
            raise RuntimeError("Embedded scratch identity was not recorded")
        return [
            "--supervisor-heartbeat",
            str(self.transport.getsockname()[1]),
            self.generation.hex(),
            "--supervisor-native-scratch",
            str(self.scratch_root),
            str(self.scratch_identity[0]),
            str(self.scratch_identity[1]),
        ]

    def poll(self) -> bool:
        """Drain a bounded batch and count only silence observed by the supervisor."""
        now = time.monotonic()
        progressed = False
        for _ in range(32):
            try:
                # An oversized datagram must also be readable on Windows.
                packet = self.transport.recv(65535)
            except BlockingIOError:
                break
            if packet == self.generation + EMBEDDED_BACKEND_DRAINING:
                if not self.draining:
                    self.draining = True
                    self.observed_silence = 0.0
                    self.last_poll = now
            elif packet == self.generation + EMBEDDED_BACKEND_PROGRESS:
                progressed = True
        if progressed:
            self.observed_silence = 0.0
            if not self.draining:
                if (
                    self.first_progress is None
                    or self.latest_progress is None
                    or now - self.latest_progress >= _SERVICE_HEALTHY_WINDOW_SECS
                ):
                    self.first_progress = now
                self.latest_progress = now
                self.stable_progress |= (
                    now - self.first_progress >= _SERVICE_HEALTHY_WINDOW_SECS
                )
        elif self.last_poll is not None:
            # Time asleep or blocked is not continuous observation of the child.
            self.observed_silence += min(
                now - self.last_poll, _SERVICE_MONITOR_POLL_INTERVAL_SECS
            )
        self.last_poll = now
        return self.observed_silence >= _SERVICE_HEALTHY_WINDOW_SECS


class _EmbeddedServiceOutput:
    """Keep the embedded supervisor and pipe readers independent of the log sink."""

    _MAX_PENDING_BYTES = 2 * 1024 * 1024
    _MAX_PENDING_RECORDS = 256

    def __init__(self) -> None:
        self.messages: deque[bytes] = deque()
        self.pending_bytes = 0
        self.changed = threading.Condition()
        self.finished = False
        self.stream = sys.stdout
        self.encoding = getattr(self.stream, "encoding", None) or "utf-8"
        # Avoid Python's buffered stdout lock in the daemon. Keep the raw
        # console adapter when present, including Windows Unicode output.
        buffer = getattr(self.stream, "buffer", None) if self.stream.isatty() else None
        self.console = getattr(buffer, "raw", buffer)
        self.fd: int | None = None
        if self.console is None:
            with contextlib.suppress(AttributeError, OSError):
                self.fd = os.dup(self.stream.fileno())
        self.thread = threading.Thread(target=self._forward, daemon=True)
        try:
            self.thread.start()
        except BaseException:
            if self.fd is not None:
                os.close(self.fd)
            raise

    def submit(self, message: str) -> None:
        record = (message + "\n").encode(self.encoding, errors="backslashreplace")
        if len(record) > self._MAX_PENDING_BYTES:
            record = (
                f"[embedded] Omitted an oversized log record ({len(record)} bytes).\n"
            ).encode(self.encoding)
        with self.changed:
            if (
                self.finished
                or len(self.messages) >= self._MAX_PENDING_RECORDS
                or self.pending_bytes + len(record) > self._MAX_PENDING_BYTES
            ):
                return
            self.messages.append(record)
            self.pending_bytes += len(record)
            self.changed.notify()

    def _take(self) -> bytes | None:
        with self.changed:
            self.changed.wait_for(lambda: self.finished or bool(self.messages))
            if not self.messages:
                return None
            record = self.messages.popleft()
            self.pending_bytes -= len(record)
            return record

    def _write_record(self, record: bytes) -> None:
        write_binary: Callable[[memoryview], int | None]
        if self.fd is not None:
            write_binary = partial(os.write, self.fd)
        elif self.console is not None:
            write_binary = self.console.write
        else:
            self.stream.write(record.decode(self.encoding))
            self.stream.flush()
            return

        remaining = memoryview(record)
        while remaining:
            try:
                sent = write_binary(remaining)
            except BlockingIOError:
                sent = None
            if sent:
                remaining = remaining[sent:]
            else:
                with self.changed:
                    # Keep this record in order if the pipe becomes writable,
                    # without spinning or making shutdown wait on the reader.
                    if self.changed.wait_for(lambda: self.finished, timeout=0.05):
                        return

    def _forward(self) -> None:
        try:
            while (record := self._take()) is not None:
                self._write_record(record)
        except OSError:
            # The child and its supervisor can continue without a log sink.
            pass
        finally:
            if self.fd is not None:
                os.close(self.fd)

    def close(self) -> None:
        with self.changed:
            self.finished = True
            self.changed.notify()
        self.thread.join(timeout=0.2)


def _stream_output(
    stream: Iterable[bytes],
    service_name: str,
    write: Callable[[str], None],
    ready_event: threading.Event,
    ready_marker: str | None = None,
    listener_startup: _ListenerStartup | None = None,
) -> None:
    """Read subprocess stdout line by line, prefix, and write to stdout.

    Args:
        stream: Output pipe of the child process.
        service_name: Name of the service for prefixing.
        write: Deliver one formatted log line to the supervisor's output.
        ready_event: Event to set when the service is ready.
        ready_marker: Specific readiness line expected from this child.
    """
    ready_patterns = (
        [ready_marker] if ready_marker else _READY_PATTERNS.get(service_name, [])
    )
    for raw_line in stream:
        line = raw_line.decode("utf-8", errors="replace").rstrip()
        if not line:
            continue
        ready = any(marker in line for marker in ready_patterns)
        if listener_startup is not None:
            listener_startup.observe(line, ready=ready)
        elif ready:
            ready_event.set()
        write(format_service_line(service_name, line))


def _wait_for_all_ready(
    ready_events: dict[str, threading.Event],
    processes: Mapping[str, _PollableProcess],
    *,
    timeout: float | None = None,
    stop_request: Path | None = None,
) -> bool:
    """Wait for readiness until exit, timeout, or an explicit stop."""
    deadline = time.monotonic() + (
        _SERVICE_READY_TIMEOUT_SECS if timeout is None else timeout
    )
    while time.monotonic() < deadline:
        if stop_request is not None and stop_request.exists():
            return False
        if any(proc.poll() is not None for proc in processes.values()):
            return False
        if all(event.is_set() for event in ready_events.values()):
            return True
        remaining = deadline - time.monotonic()
        time.sleep(min(_SERVICE_READY_POLL_INTERVAL_SECS, remaining))
    return all(event.is_set() for event in ready_events.values())


@dataclasses.dataclass
class _ServiceSupervisor:
    service_configs: dict[str, ServiceConfig]
    pidfile: Path
    stop_request_paths: dict[str, Path]
    required_service: str | None = None
    on_starting: Callable[[bool], None] | None = None
    processes: dict[str, subprocess.Popen[bytes]] = dataclasses.field(
        default_factory=dict
    )
    threads: dict[str, threading.Thread] = dataclasses.field(default_factory=dict)
    ready_events: dict[str, threading.Event] = dataclasses.field(default_factory=dict)
    recent_failures: dict[str, list[float]] = dataclasses.field(default_factory=dict)
    pending_respawns: dict[str, float] = dataclasses.field(default_factory=dict)
    output_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    shutting_down: bool = False
    required_service_exit: Literal["stopped", "failed"] | None = None
    required_service_unready_failures: int = 0
    required_service_stalls: int = 0
    required_service_starting: bool = False
    listener_startup: _ListenerStartup | None = None
    listener_liveness: _ListenerLiveness | None = None
    retired_scratch: set[Path] = dataclasses.field(default_factory=set)
    settled_scratch: set[Path] = dataclasses.field(default_factory=set)
    scratch_reaper: threading.Thread | None = None
    scratch_retry: dict[Path, tuple[float, float]] = dataclasses.field(
        default_factory=dict
    )
    embedded_output: _EmbeddedServiceOutput | None = None

    def report_starting(self, starting: bool) -> None:
        if self.required_service_starting == starting:
            return
        self.required_service_starting = starting
        if self.on_starting is not None:
            self.on_starting(starting)

    def record_terminal_exit(self, name: str, *, stopped: bool = False) -> None:
        if name == self.required_service:
            self.required_service_exit = "stopped" if stopped else "failed"

    def prepare_output(self, startup_message: str | None) -> None:
        service = self.service_configs.get(self.required_service or "")
        if service is not None and service.watch_listener_startup:
            self.embedded_output = _EmbeddedServiceOutput()
        if startup_message is not None:
            self.write_output(startup_message)

    def finish(self) -> None:
        try:
            self.report_starting(False)
        finally:
            if self.embedded_output is not None:
                self.embedded_output.close()

    def write_output(self, message: str) -> None:
        if self.embedded_output is not None:
            self.embedded_output.submit(message)
            return
        with self.output_lock:
            sys.stdout.write(message + "\n")
            sys.stdout.flush()

    def write_current_pidfile(self) -> None:
        write_pidfile(
            self.pidfile, {name: proc.pid for name, proc in self.processes.items()}
        )

    def start_service(self, svc: ServiceConfig, *, respawn: bool = False) -> None:
        noise_env = _NOISE_SUPPRESSION_ENV.get(svc.name, {})
        merged_env = {**os.environ, **(svc.env or {}), **noise_env}
        if svc.name == "embedding":
            # Prepare only the owned inference child; keep direct Popen ownership
            # on every platform, including Windows where exec creates a process.
            merged_env = native_compute_env(merged_env)
        action = "Respawning" if respawn else "Starting"
        self.write_output(f"{action} {svc.name}...")
        liveness = (
            _ListenerLiveness.open()
            if svc.name == self.required_service and svc.watch_listener_startup
            else None
        )
        proc = None
        try:
            proc = subprocess.Popen(
                [*svc.command, *liveness.arguments()]
                if liveness is not None
                else svc.command,
                cwd=svc.cwd,
                env=merged_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.processes[svc.name] = proc
            ready_event = threading.Event()
            self.ready_events[svc.name] = ready_event
            startup = (
                _ListenerStartup(
                    time.monotonic() + _SERVICE_READY_TIMEOUT_SECS, ready_event
                )
                if svc.watch_listener_startup
                else None
            )
            if svc.name == self.required_service:
                self.listener_startup = startup
                self.listener_liveness = liveness
            assert proc.stdout is not None  # noqa: S101
            thread = threading.Thread(
                target=_stream_output,
                args=(
                    proc.stdout,
                    svc.name,
                    self.write_output,
                    ready_event,
                    svc.ready_marker,
                    startup,
                ),
                daemon=True,
            )
            thread.start()
            self.threads[svc.name] = thread
        except (OSError, RuntimeError):
            if liveness is not None and proc is not None:
                # Shutdown owns the exact child and its scratch after Popen.
                raise
            self.processes.pop(svc.name, None)
            self.ready_events.pop(svc.name, None)
            if liveness is not None:
                liveness.transport.close()
                self.listener_liveness = None
                if proc is None and liveness.scratch_root is not None:
                    self.retired_scratch.add(liveness.scratch_root)
                    self.reap_retired_scratch()
            if proc is not None:
                with contextlib.suppress(OSError):
                    proc.terminate()
            raise
        self.write_output(f"  {svc.name} started (PID {proc.pid})")
        if svc.name == self.required_service:
            self.report_starting(True)

    def check_required_listener(self) -> None:
        name = self.required_service
        if name is None:
            return
        event = self.ready_events.get(name)
        if event is None:
            return
        listener = self.listener_startup
        if not self.required_service_starting:
            liveness = self.listener_liveness
            if (
                liveness is None
                or liveness.kill_requested
                or self.stop_request_paths[name].exists()
            ):
                return
            stalled = liveness.poll()
            if liveness.stable_progress:
                self.required_service_stalls = 0
            if stalled:
                # Charge this child once, even if it stays in poll after kill().
                liveness.kill_requested = True
                self.required_service_stalls += 1
                if self.required_service_stalls >= _SERVICE_MAX_RAPID_FAILURES:
                    self.write_output(
                        format_service_line(
                            name, "repeated listener stalls; will not respawn"
                        )
                    )
                    self.record_terminal_exit(name)
                    return

                # This handle belongs to the exact direct child being monitored.
                # The ordinary exit path owns reaping and respawning.
                with contextlib.suppress(ProcessLookupError):
                    self.processes[name].kill()
                self.write_output(
                    format_service_line(name, "listener stopped making progress")
                )
        elif event.is_set():
            self.required_service_unready_failures = 0
            self.report_starting(False)
        elif listener is not None and listener.timed_out():
            self.write_output(format_service_line(name, "listener startup timed out"))
            self.record_terminal_exit(name)

    def reap_retired_scratch(self, *, shutdown: bool = False) -> None:
        if self.scratch_reaper is not None and self.scratch_reaper.is_alive():
            return
        self.retired_scratch.difference_update(self.settled_scratch)
        self.settled_scratch.clear()
        now = time.monotonic()
        roots = tuple(
            root
            for root in self.retired_scratch
            if shutdown or now >= self.scratch_retry.get(root, (0.0, 0.0))[0]
        )
        if not roots:
            return

        from reflexio.server.llm._native_cli_process import retire_embedded_scratch

        def reap() -> None:
            for root in roots:
                if retire_embedded_scratch(root):
                    self.settled_scratch.add(root)
                    self.scratch_retry.pop(root, None)
                elif not shutdown:
                    _, previous = self.scratch_retry.get(root, (0.0, 0.0))
                    delay = min(
                        max(_SERVICE_MONITOR_POLL_INTERVAL_SECS, previous * 2),
                        _SCRATCH_REAP_MAX_RETRY_SECS,
                    )
                    self.scratch_retry[root] = (time.monotonic() + delay, delay)

        worker = threading.Thread(target=reap, daemon=True)
        try:
            worker.start()
        except RuntimeError:
            # Cleanup is opportunistic. Keep the roots for the next attempt.
            return
        self.scratch_reaper = worker

    def stop_started_services(self) -> None:
        liveness = self.listener_liveness
        if liveness is not None:
            liveness.transport.close()
            self.listener_liveness = None
        for proc in self.processes.values():
            with contextlib.suppress(OSError):
                proc.terminate()
        deadline = time.monotonic() + 3.0
        child_deadline = deadline
        if liveness is not None and liveness.scratch_root is not None:
            # Keep one existing monitor interval for cleanup after a forced stop.
            child_deadline -= _SERVICE_MONITOR_POLL_INTERVAL_SECS
        for proc in self.processes.values():
            remaining = max(0, child_deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait(timeout=max(0, deadline - time.monotonic()))
        listener = self.processes.get(self.required_service or "")
        if (
            liveness is not None
            and liveness.scratch_root is not None
            and listener is not None
            and listener.poll() is not None
        ):
            self.retired_scratch.add(liveness.scratch_root)
        if self.scratch_reaper is not None:
            self.scratch_reaper.join(timeout=max(0, deadline - time.monotonic()))
        self.reap_retired_scratch(shutdown=True)
        while self.retired_scratch:
            remaining = max(0, deadline - time.monotonic())
            if self.scratch_reaper is not None:
                self.scratch_reaper.join(timeout=remaining)
                if self.scratch_reaper.is_alive():
                    break
            if self.retired_scratch <= self.settled_scratch:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(remaining, _SERVICE_READY_POLL_INTERVAL_SECS))
            if time.monotonic() >= deadline:
                break
            self.reap_retired_scratch(shutdown=True)
        for thread in self.threads.values():
            thread.join(timeout=1.0)

    def request_shutdown(self, _signum: int, _frame: object = None) -> None:
        # A handler may interrupt write_output while its non-reentrant lock is
        # held. Unwind that frame before logging or touching child processes.
        if not self.shutting_down:
            self.shutting_down = True
            raise KeyboardInterrupt

    def clear_process_records(self) -> None:
        remove_pidfile(self.pidfile)
        for path in self.stop_request_paths.values():
            remove_pidfile(path)

    def handle_service_exit(self, name: str, ret: int) -> None:
        if name == self.required_service and self.listener_liveness is not None:
            liveness = self.listener_liveness
            if not liveness.kill_requested and self.ready_events[name].is_set():
                liveness.poll()
                if liveness.stable_progress:
                    self.required_service_stalls = 0
            liveness.transport.close()
            self.listener_liveness = None
            if liveness.scratch_root is not None:
                self.retired_scratch.add(liveness.scratch_root)
        self.write_output(format_service_line(name, f"exited with code {ret}"))
        del self.processes[name]
        self.threads.pop(name, None)
        ready = self.ready_events.pop(name).is_set()
        self.write_current_pidfile()

        stop_requested = self.stop_request_paths[name].exists()
        self.pending_respawns.pop(name, None)
        if ret == 0 or self.shutting_down or stop_requested:
            self.recent_failures.pop(name, None)
            remove_pidfile(self.stop_request_paths[name])
            if not self.shutting_down:
                self.record_terminal_exit(name, stopped=stop_requested)
            return

        now = time.monotonic()
        failures = [
            timestamp
            for timestamp in self.recent_failures.get(name, [])
            if now - timestamp <= _SERVICE_HEALTHY_WINDOW_SECS
        ]
        failures.append(now)
        self.recent_failures[name] = failures
        failure_count = len(failures)
        failure_reason = "rapid failures"
        if name == self.required_service:
            self.required_service_unready_failures = (
                0 if ready else self.required_service_unready_failures + 1
            )
            if self.required_service_unready_failures > failure_count:
                failure_count = self.required_service_unready_failures
                failure_reason = "attempts that failed to reach readiness"
        if failure_count >= _SERVICE_MAX_RAPID_FAILURES:
            self.write_output(
                format_service_line(
                    name,
                    f"marked degraded after {failure_count} "
                    f"{failure_reason}; will not respawn",
                )
            )
            self.record_terminal_exit(name)
            return

        self.pending_respawns[name] = now + _SERVICE_RESPAWN_DELAY_SECS
        if name == self.required_service:
            self.report_starting(True)

    def respawn_due_services(self) -> None:
        if self.shutting_down:
            self.pending_respawns.clear()
            return
        now = time.monotonic()
        for name, respawn_at in list(self.pending_respawns.items()):
            if respawn_at > now:
                continue
            self.pending_respawns.pop(name)
            if self.stop_request_paths[name].exists():
                remove_pidfile(self.stop_request_paths[name])
                self.record_terminal_exit(name, stopped=True)
                continue
            try:
                self.start_service(self.service_configs[name], respawn=True)
                self.write_current_pidfile()
            except (OSError, RuntimeError) as exc:
                if name != self.required_service or self.listener_liveness is None:
                    self.ready_events.pop(name, None)
                    proc = self.processes.pop(name, None)
                    if proc is not None:
                        with contextlib.suppress(OSError):
                            proc.terminate()
                self.write_output(
                    format_service_line(name, f"respawn failed; marked degraded: {exc}")
                )
                self.record_terminal_exit(name)


def run_services(
    services: list[ServiceConfig],
    ports: dict[str, int],
    *,
    on_all_ready: Callable[[dict[str, int]], None] | None = None,
    required_service: str | None = None,
    on_starting: Callable[[bool], None] | None = None,
    startup_message: str | None = None,
) -> None:
    """Launch services, pipe output with prefixes, and manage lifecycle.

    Each service's stdout/stderr is captured and prefixed with a colored
    service tag (e.g., [backend]). Unexpected exits are respawned after a
    bounded delay; failure history expires outside the healthy window, and a
    service is marked degraded after reaching the rapid-failure limit. Clean
    exits, shutdowns, and explicitly requested stops are not respawned. A
    callback is invoked when all services report ready (or after a timeout).

    Args:
        services: List of service configurations to launch.
        ports: Port mapping for pidfile identification.
        on_all_ready: Optional callback invoked with ports when all services are ready.
        required_service: Finish with this child after a terminal exit or stop request.
            Its launcher owns clearing stale stop requests before preparation.
        on_starting: Observe whether the required service is starting or
            retrying. The observer must handle its own errors and return
            without blocking.
        startup_message: First message to send through service logging.
    """
    pidfile = get_pidfile_path(ports)
    supervisor = _ServiceSupervisor(
        service_configs={svc.name: svc for svc in services},
        pidfile=pidfile,
        stop_request_paths={
            name: get_stop_request_path(name, ports[name]) for name in ports
        },
        required_service=required_service,
        on_starting=on_starting,
    )

    required_stop = supervisor.stop_request_paths.get(required_service or "")
    handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    owns_records = False
    try:
        for signum in handlers:
            signal.signal(signum, supervisor.request_shutdown)
        if required_stop is not None and required_stop.exists():
            remove_pidfile(required_stop)
            return
        ensure_requested_ports_available(ports)
        owns_records = True
        supervisor.prepare_output(startup_message)
        for path in set(supervisor.stop_request_paths.values()).difference(
            (required_stop,)
        ):
            remove_pidfile(path)

        service_names = {svc.name for svc in services}
        gate_local_embedding = {"embedding", "backend"}.issubset(service_names)

        if gate_local_embedding:
            embedding = next(svc for svc in services if svc.name == "embedding")
            supervisor.start_service(embedding)
            supervisor.write_output(
                f"Waiting up to {_LOCAL_INFERENCE_READY_TIMEOUT_SECS:g}s for "
                "local inference readiness; first launch "
                "may download and initialize embedding and reranker models."
            )
            if not _wait_for_all_ready(
                {"embedding": supervisor.ready_events["embedding"]},
                {"embedding": supervisor.processes["embedding"]},
                timeout=_LOCAL_INFERENCE_READY_TIMEOUT_SECS,
                stop_request=required_stop,
            ):
                if required_stop is not None and required_stop.exists():
                    return
                exit_code = supervisor.processes["embedding"].poll()
                reason = (
                    f"process exited with code {exit_code}"
                    if exit_code is not None
                    else f"model download/warmup timed out after {_LOCAL_INFERENCE_READY_TIMEOUT_SECS:g}s"
                )
                raise RuntimeError(
                    "embedding service did not become ready before backend startup: "
                    f"{reason}. See the embedding logs above for the failing stage."
                )

        for svc in services:
            if gate_local_embedding and svc.name == "embedding":
                continue
            supervisor.start_service(svc)
        supervisor.write_current_pidfile()

        # Wait for all services to be ready (or timeout with shared deadline)
        if on_all_ready and _wait_for_all_ready(
            supervisor.ready_events, supervisor.processes
        ):
            on_all_ready(ports)

        # Wait for any child to exit
        while supervisor.processes or supervisor.pending_respawns:
            if required_stop is not None and required_stop.exists():
                break
            supervisor.respawn_due_services()
            for name, proc in list(supervisor.processes.items()):
                ret = proc.poll()
                if ret is not None:
                    supervisor.handle_service_exit(name, ret)
            supervisor.check_required_listener()
            supervisor.reap_retired_scratch()
            if supervisor.required_service_exit is not None:
                break
            if supervisor.processes or supervisor.pending_respawns:
                time.sleep(_SERVICE_MONITOR_POLL_INTERVAL_SECS)

        if supervisor.required_service_exit == "failed":
            raise RuntimeError(f"Required service {required_service} stopped.")
    except KeyboardInterrupt:
        supervisor.write_output("\nShutting down services...")
        raise SystemExit(0) from None
    finally:
        supervisor.shutting_down = True
        try:
            if owns_records:
                supervisor.stop_started_services()
                supervisor.clear_process_records()
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
            supervisor.finish()


def stop_services(
    port_map: dict[str, int],
    process_patterns: dict[str, str],
    force: bool = False,
) -> None:
    """Stop services by port and process pattern.

    Args:
        port_map: Mapping of service name to port number.
        process_patterns: Mapping of service name to pgrep pattern.
        force: If True, send SIGKILL immediately instead of graceful shutdown.
    """
    pidfile = get_pidfile_path(port_map)
    saved_pids = read_pidfile(pidfile)

    for name, port in port_map.items():
        stop_request_path = get_stop_request_path(name, port)
        stop_request_path.touch()
        pids_from_port = find_pids_on_port(port)
        pids_from_pattern = (
            find_pids_by_pattern(process_patterns[name])
            if name in process_patterns
            else []
        )
        pids_from_saved = [saved_pids[name]] if name in saved_pids else []

        all_pids = list(set(pids_from_port + pids_from_pattern + pids_from_saved))

        if all_pids:
            kill_processes(all_pids, force=force)
            print(f"Stopped {name} (port {port})")
        else:
            print(f"{name} (port {port}) not running")

    remove_pidfile(pidfile)
