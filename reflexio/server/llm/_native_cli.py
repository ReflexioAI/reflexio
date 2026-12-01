"""Parent-owned immediate CLI processes for isolated completion workers.

Only launch/communication/reaping crosses this seam; provider SDK code stays in
its isolated worker. This is not containment of arbitrary CLI descendants.
"""

from __future__ import annotations

import hashlib
import locale
import logging
import math
import multiprocessing
import os
import pickle
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any

from reflexio.server.llm._litellm_types import LLMHardTimeoutError
from reflexio.server.llm._native_cli_process import (
    NATIVE_SCRATCH_PREFIX,
    PRELAUNCH_REJECTED,
    _publish,
    ensure_scratch_generation,
    prepare_embedded_scratch,
    private_scratch_root,
    reject_invalid_launch_strings,
    remove_embedded_scratch,
    stop_with_parent,
)
from reflexio.server.llm._provider_concurrency import retain_current_provider_slot

logger = logging.getLogger(__name__)
NATIVE_CLI_REQUEST = "native_cli"
_NATIVE_OWNER_SCRIPT = Path(__file__).with_name("_native_cli_process.py")
_embedded_scratch: _EmbeddedScratch | None = None


class _EmbeddedScratch:
    def __init__(self, root: Path, identity: tuple[int, int] | None = None):
        self.root = root
        self.identity = identity
        self.lock = threading.Lock()

    def prepare(self, deadline: float) -> Path:
        if not self.lock.acquire(
            timeout=min(remaining_native_time(deadline), threading.TIMEOUT_MAX)
        ):
            raise LLMHardTimeoutError("Native CLI request deadline expired")
        try:
            try:
                self.root.mkdir(mode=0o700)
            except FileExistsError:
                pass
            else:
                created = private_scratch_root(self.root)
                self.identity = (created.st_dev, created.st_ino)
            identity = ensure_scratch_generation(self.root, self.identity)
            self.identity = (identity.st_dev, identity.st_ino)
        finally:
            self.lock.release()
        return prepare_embedded_scratch(self.root, identity)


def use_embedded_scratch(root: Path, identity: tuple[int, int] | None = None) -> None:
    global _embedded_scratch
    _embedded_scratch = _EmbeddedScratch(root, identity)


def native_owner_identity() -> dict[str, str]:
    """Bind the exact script executed by the fresh owner, not cached imports."""
    return {"sha256": hashlib.sha256(_NATIVE_OWNER_SCRIPT.read_bytes()).hexdigest()}


_bound_to_parent = False


def bind_worker_to_parent(launcher: int | None = None) -> None:
    """Stop this completion worker and its process group when its parent dies.

    The worker becomes a session leader so the stop also reaches anything it
    started. A new session, unlike a new process group, keeps job control from
    stopping a worker that writes to the launching terminal.
    """
    global _bound_to_parent
    if _bound_to_parent:
        return
    parent = multiprocessing.parent_process()
    if parent is None:
        raise RuntimeError("A completion worker requires a launching process")
    _bound_to_parent = True
    leader = False
    if os.name != "nt":
        with suppress(OSError):
            os.setsid()
            leader = True

    def stop() -> None:
        if leader:
            os.killpg(0, signal.SIGKILL)
        os._exit(1)

    sentinel = parent.sentinel
    stop_with_parent(lambda timeout: bool(wait([sentinel], timeout)), stop, launcher)


def run_bound_to_parent(launcher: int | None, target: Any, *args: Any) -> None:
    """Completion worker entry point: no worker outlives its launching process.

    ``launcher`` is the creating process when it is also the OS parent
    (``fork``/``spawn``); a ``forkserver`` worker relies on its sentinel alone.
    """
    bind_worker_to_parent(launcher)
    target(*args)


@dataclass(frozen=True)
class NativeCLIContext:
    directory: str
    response_socket: socket.socket
    supervised: bool = False


@dataclass
class _WorkerContext:
    context: NativeCLIContext
    queue: Any
    deadline: float
    lock: Any
    counter: int = 0


_worker_context: _WorkerContext | None = None
# Retain resources until worker and native exit are confirmed, even if a reaper
# fails and all caller threads return. This is ownership, not another capacity.
_live_owners: set[NativeCLIOwner] = set()
_live_owners_lock = threading.Lock()


def native_cli_worker(
    context: NativeCLIContext | None, queue: Any, deadline: float
) -> None:
    """Install delegation for the entire worker lifetime, including SDK threads."""
    global _worker_context
    _worker_context = (
        _WorkerContext(context, queue, deadline, threading.Lock()) if context else None
    )


def native_cli_directory() -> str | None:
    """Keep provider output files alive after their isolated worker is killed."""
    return _worker_context.context.directory if _worker_context else None


def make_private_cli_directory(prefix: str) -> Path:
    """Create a fresh, empty working directory for one native CLI call.

    A native CLI loads project configuration from its working directory
    (Codex: `.codex/config.toml` from cwd up to the nearest `.git`; Claude
    Code: `.claude/settings*.json`; OpenCode: `.opencode/`), so a call never
    inherits the daemon's directory. Delegated calls create it inside the
    parent-owned native scratch directory, which outlives a killed worker;
    otherwise it lives in the system temporary directory. Neither is a
    project directory, so no project configuration applies.
    """
    return Path(tempfile.mkdtemp(prefix=prefix, dir=native_cli_directory())).resolve()


def release_private_cli_directory(directory: Path) -> None:
    """Remove a call's directory unless its parent owner retires it later.

    Worker death cannot delete a running delegated CLI's cwd, so a delegated
    directory belongs to the parent until its native retirement receipt.
    """
    if native_cli_directory() is None:
        shutil.rmtree(directory)


@contextmanager
def private_cli_directory(prefix: str) -> Iterator[Path]:
    """Own one native call's private working directory for its lifetime."""
    directory = make_private_cli_directory(prefix)
    try:
        yield directory
    finally:
        release_private_cli_directory(directory)


def request_timeout_seconds(value: Any) -> float:
    """Validate a caller-owned allowance without installing a provider default."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Native CLI completion requires a finite positive timeout")
    try:
        timeout = float(value)
    except OverflowError as exc:
        raise ValueError(
            "Native CLI completion requires a finite positive timeout"
        ) from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Native CLI completion requires a finite positive timeout")
    return timeout


def remaining_native_time(deadline: float) -> float:
    """Validate and spend the original native operation deadline."""
    remaining = deadline - time.monotonic()
    if not math.isfinite(remaining) or remaining <= 0:
        raise LLMHardTimeoutError("Native CLI request deadline expired")
    return remaining


def run_native_cli(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """Run the providers' captured-text commands, delegated inside a worker."""
    if (
        kwargs.get("capture_output") is not True
        or kwargs.get("text") is not True
        or kwargs.get("check") is not False
    ):
        raise ValueError("Native CLI launcher requires captured text and check=False")
    worker = _worker_context
    if worker is None:
        return subprocess.run(argv, **kwargs)  # noqa: S603
    timeout = float(kwargs["timeout"])
    if not math.isfinite(timeout) or timeout <= 0:
        raise subprocess.TimeoutExpired(argv, timeout)
    deadline = min(worker.deadline, time.monotonic() + timeout)
    # Fail here, as Popen would, before a launch owner or its capacity is taken.
    reject_invalid_launch_strings(argv, kwargs.get("cwd"), kwargs.get("env"))
    if not worker.lock.acquire(timeout=remaining_native_time(deadline)):
        raise LLMHardTimeoutError("Native CLI request expired waiting for its launcher")
    try:
        remaining_native_time(deadline)
        worker.counter += 1
        counter = worker.counter
        directory = Path(worker.context.directory)
        encoding = kwargs.get("encoding")
        if encoding is None:
            encoding = "utf-8" if sys.flags.utf8_mode else locale.getencoding()
        elif encoding == "locale":
            encoding = locale.getencoding()
        request = {
            "counter": counter,
            "argv": argv,
            "kwargs": {
                **kwargs,
                "encoding": encoding,
                "cwd": str(Path.cwd()) if kwargs.get("cwd") is None else kwargs["cwd"],
                "env": dict(os.environ) if kwargs.get("env") is None else kwargs["env"],
            },
            "deadline": deadline,
        }
        _publish(directory / f"request-{counter}.pickle", request)
        worker.queue.put((NATIVE_CLI_REQUEST, counter))
        notification = bytearray()
        while len(notification) < 8:
            worker.context.response_socket.settimeout(
                remaining_native_time(worker.deadline)
            )
            try:
                part = worker.context.response_socket.recv(8 - len(notification))
            except TimeoutError as exc:
                raise LLMHardTimeoutError(
                    "Native CLI response exceeded hard timeout"
                ) from exc
            if not part:
                raise LLMHardTimeoutError(
                    "Native CLI owner closed before returning a result"
                )
            notification.extend(part)
        if int.from_bytes(notification, "big") != counter:
            raise RuntimeError("Native CLI response identity mismatch")
        with (directory / f"response-{counter}.pickle").open("rb") as stream:
            identity, status, result = pickle.load(stream)  # noqa: S301 — private attempt files
        if identity != counter:
            raise RuntimeError("Native CLI response file identity mismatch")
        (directory / f"response-{counter}.pickle").unlink()
        if status == "error":
            raise result
        if status != "ok" or not isinstance(result, subprocess.CompletedProcess):
            raise RuntimeError("Native CLI response kind mismatch")
        return result
    finally:
        worker.lock.release()


@dataclass
class _NativeTask:
    release: Any
    state: str = "created"
    exit_confirmed: bool = True
    process: subprocess.Popen[bytes] | None = None


class NativeCLIOwner:
    """Own worker scratch storage and native calls until their actual retirement."""

    def __init__(self, deadline: float):
        self.deadline = deadline
        embedded = _embedded_scratch
        if embedded is None:
            scratch = tempfile.TemporaryDirectory(prefix=NATIVE_SCRATCH_PREFIX)
            attempt = Path(scratch.name)
            self._remove_scratch = scratch.cleanup
        else:
            try:
                attempt = embedded.prepare(deadline)
            except FileNotFoundError:
                attempt = embedded.prepare(deadline)
            self._remove_scratch = lambda: remove_embedded_scratch(attempt)
        try:
            self._sender, receiver = socket.socketpair()
        except BaseException:
            self._remove_scratch()
            raise
        self.context = NativeCLIContext(str(attempt), receiver, embedded is not None)
        self._lock = threading.Lock()
        self._closed = False
        self._worker_exited = False
        self._counter = 0
        self._cleaned = False
        self._tasks: dict[int, _NativeTask] = {}
        with _live_owners_lock:
            _live_owners.add(self)

    def create_embedded_worker(self, context: Any) -> tuple[Any, Any]:
        from reflexio.server.llm._embedded_completion import run_embedded_completion

        return self._create_worker(
            context,
            run_embedded_completion,
            self.context.directory,
            self.context.response_socket,
            self.context.supervised,
        )

    def send_embedded_input(self, payload: bytes) -> None:
        """Send bulk input once the spawned process can be retired."""
        try:
            for part in (len(payload).to_bytes(8, "big"), payload):
                self._sender.settimeout(remaining_native_time(self.deadline))
                self._sender.sendall(part)
        except TimeoutError as exc:
            raise LLMHardTimeoutError(
                "LLM input exceeded the completion deadline"
            ) from exc
        except OSError:
            remaining_native_time(self.deadline)
            raise

    def create_worker(
        self, context: Any, target: Any, params: dict[str, Any]
    ) -> tuple[Any, Any]:
        """Create the isolated worker and retire all resources on factory failure."""
        return self._create_worker(context, target, params, self.context)

    def _create_worker(
        self, context: Any, target: Any, payload: Any, *native: Any
    ) -> tuple[Any, Any]:
        result_queue = None
        try:
            result_queue = context.Queue(maxsize=1)
            # An unknown context relies on its sentinel alone.
            start_method = getattr(context, "get_start_method", None)
            direct = callable(start_method) and start_method() in ("fork", "spawn")
            process = context.Process(
                target=run_bound_to_parent,
                args=(
                    os.getpid() if direct else None,
                    target,
                    payload,
                    result_queue,
                    self.deadline,
                    *native,
                ),
                daemon=True,
            )
            return process, result_queue
        except BaseException:
            self.close()
            self.worker_exited()
            if result_queue is not None:
                result_queue.close()
            raise

    def worker_started(self) -> None:
        self.context.response_socket.close()

    def close(self) -> None:
        """Revoke launch admission without waiting for native startup or cleanup."""
        with self._lock:
            self._closed = True
        # Already retired attempts have no native process left to cancel.
        with suppress(OSError):
            (Path(self.context.directory) / "cancelled").touch(
                mode=0o600, exist_ok=True
            )

    def worker_exited(self) -> None:
        with self._lock:
            self._worker_exited = True
        self._cleanup_if_finished()

    def _cleanup_if_finished(self) -> None:
        with self._lock:
            finished = self._worker_exited and not self._tasks and not self._cleaned
            if finished:
                self._cleaned = True
        if finished:
            self._sender.close()
            self.context.response_socket.close()
            try:
                self._remove_scratch()
            except OSError:
                logger.exception("Native CLI scratch cleanup failed; owner retained")
            else:
                with _live_owners_lock:
                    _live_owners.discard(self)

    def dispatch(self, counter: int) -> None:
        remaining_native_time(self.deadline)
        with self._lock:
            if self._closed:
                raise LLMHardTimeoutError("Native CLI owner is closed")
            if type(counter) is not int or counter != self._counter + 1:
                raise RuntimeError("Native CLI request identity mismatch")
            self._counter = counter
            # The caller owns the ContextVar-held lease; a new thread does not.
            task = _NativeTask(retain_current_provider_slot())
            self._tasks[counter] = task
        try:
            thread = threading.Thread(
                target=self._execute,
                args=(counter, task),
                name="reflexio-native-cli",
                daemon=True,
            )
            thread.start()
        except BaseException:
            with self._lock:
                cancelled = task.state == "created"
                if cancelled:
                    task.state = "cancelled"
            if cancelled:
                self._finish(counter, task)
            raise

    def _finish(self, counter: int, task: _NativeTask) -> None:
        with self._lock:
            self._tasks.pop(counter)
        try:
            task.release()
        finally:
            self._cleanup_if_finished()

    def _execute(self, counter: int, task: _NativeTask) -> None:
        with self._lock:
            if task.state == "cancelled":
                return
            task.state = "running"
        try:
            directory = Path(self.context.directory)
            try:
                result, status = self._run(counter, task)
            except Exception as exc:
                result, status = exc, "error"
            if not task.exit_confirmed:
                logger.error(
                    "Native CLI exit could not be confirmed; admission retained"
                )
                return
            with self._lock:
                closed = self._closed
            if not closed:
                _publish(
                    directory / f"response-{counter}.pickle", (counter, status, result)
                )
                self._sender.settimeout(remaining_native_time(self.deadline))
                self._sender.sendall(counter.to_bytes(8, "big"))
        except (OSError, LLMHardTimeoutError):
            # The caller can already have expired or killed its worker. Native
            # exit, rather than delivery of the reply, determines its ownership.
            logger.debug(
                "Native CLI reply outlived its completion worker", exc_info=True
            )
        finally:
            if task.exit_confirmed:
                self._finish(counter, task)

    def _run(self, counter: int, task: _NativeTask) -> tuple[Any, str]:
        """Retain the fresh launch owner until its terminal cleanup receipt."""
        task.exit_confirmed = False
        try:
            # The helper needs only stdlib: use the underlying interpreter, not
            # a venv redirector, and never re-execute an embedding app's main.
            python = vars(sys).get("_base_executable") or sys.executable
            command = [
                python,
                "-I",
                "-S",
                str(_NATIVE_OWNER_SCRIPT),
                self.context.directory,
                str(counter),
                repr(self.deadline),
                str(os.getpid()),
            ]
            if self.context.supervised:
                command.append("supervised")
            # The owner stops its CLI tree once this stdin reaches EOF, which
            # also happens when this process dies without cleaning up.
            broker = subprocess.Popen(  # noqa: S603 — owned stdlib-only helper
                command,
                stdin=subprocess.PIPE,
                close_fds=True,
            )
        except OSError:
            task.exit_confirmed = True
            raise
        task.process = broker
        try:
            returncode = broker.wait()
        finally:
            if broker.stdin is not None:
                broker.stdin.close()
        if self.context.supervised and returncode == PRELAUNCH_REJECTED:
            task.exit_confirmed = True
            raise RuntimeError("Native launch owner rejected the request before launch")
        receipt = Path(self.context.directory) / f"retired-{counter}.pickle"
        if not receipt.is_file():
            raise RuntimeError(
                "Native launch owner exited without a cleanup receipt; admission retained"
            )
        with receipt.open("rb") as stream:
            identity, status, result = pickle.load(stream)  # noqa: S301 — private attempt files
        if identity != counter or status not in {"ok", "error"}:
            raise RuntimeError("Native cleanup receipt identity mismatch")
        task.exit_confirmed = True
        receipt.unlink()
        return result, status
