"""Fresh native-launch owner; deliberately imports only the standard library.

SDK hooks remain in their existing completion worker. Native pipes live here so
an unrelated forked SDK worker cannot inherit their writers.
"""

from __future__ import annotations

import logging
import os
import pickle
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, BinaryIO
from uuid import uuid4

logger = logging.getLogger(__name__)


_SCRATCH_OWNER = ".generation"
NATIVE_SCRATCH_PREFIX = "reflexio-native-cli-"
_BROKER_RETIRED = b"R"
_BROKER_UNCONFIRMED = b"U"
PRELAUNCH_REJECTED = 75
_REAP_EMPTY = 0
_REAP_RETRY = 1
_REAP_RETAINED = 2


_PARENT_POLL_SECONDS = 0.2


def stop_with_parent(
    parent_exited: Callable[[float | None], bool],
    stop: Callable[[], None],
    launcher: int | None = None,
) -> None:
    """Invariant: no completion worker or its children outlive the launching process.

    A launching process that dies cannot enforce its hard timeout, so each
    child it starts for a completion watches it and calls ``stop`` once it is
    gone. ``parent_exited`` waits up to its timeout for a portable signal
    (a pipe at EOF, or the parent's process handle on Windows). On POSIX a
    forked sibling can hold a copy of that pipe, so a child whose parent is
    its ``launcher`` also stops once it is reparented, including when that
    happened before this watch started. ``PR_SET_PDEATHSIG`` is not used:
    Linux sends it when the forking THREAD exits, and workers are forked from
    short-lived request threads.
    """
    timeout = None if os.name == "nt" else _PARENT_POLL_SECONDS

    def reparented() -> bool:
        return launcher is not None and os.name != "nt" and os.getppid() != launcher

    def gone(wait_for: float | None) -> bool:
        try:
            return reparented() or parent_exited(wait_for)
        except BaseException:  # noqa: BLE001 - an unreadable signal means gone
            return True

    # Decide synchronously first, so no work starts after the launcher died.
    if gone(0):
        stop()
        return

    def watch() -> None:
        while not gone(timeout):
            pass
        stop()

    threading.Thread(target=watch, name="reflexio-parent-watch", daemon=True).start()


_bound_to_parent = False


def bind_worker_to_parent(launcher: int | None = None) -> None:
    """Stop this completion worker and its process group when its parent dies.

    The worker becomes a session leader so the stop also reaches anything it
    started. A new session, unlike a new process group, keeps job control from
    stopping a worker that writes to the launching terminal. Standard library
    only: a fresh worker binds before it imports any provider SDK.
    """
    global _bound_to_parent
    if _bound_to_parent:
        return
    import multiprocessing
    from multiprocessing.connection import wait

    parent = multiprocessing.parent_process()
    if parent is None:
        raise RuntimeError("A completion worker requires a launching process")
    _bound_to_parent = True
    leader = False
    if os.name != "nt":
        with suppress(OSError):
            os.setsid()
            leader = True
    job = _contain_self_in_job()

    def stop() -> None:
        if leader:
            os.killpg(0, signal.SIGKILL)
        if job is not None:
            _terminate_job(job)
        elif os.name == "nt":
            _taskkill_tree(os.getpid())  # Ends this worker too.
        os._exit(1)

    sentinel = parent.sentinel
    stop_with_parent(lambda timeout: bool(wait([sentinel], timeout)), stop, launcher)


def importable_reference(target: Any) -> Any:
    """Name a module-level worker target so a spawned worker imports it late."""
    import importlib

    module, name = (
        getattr(target, "__module__", None),
        getattr(target, "__qualname__", ""),
    )
    if module is None or "." in name or "<" in name:
        return target
    try:
        resolved = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        return target
    return f"{module}:{name}" if resolved is target else target


def run_bound_to_parent(launcher: int | None, target: Any, *args: Any) -> None:
    """Completion worker entry point: no worker outlives its launching process.

    ``launcher`` is the creating process when it is also the OS parent
    (``fork``/``spawn``); a ``forkserver`` worker relies on its sentinel alone.
    A ``module:name`` target is imported only after binding, so a provider
    SDK's import-time work cannot run before the parent watch exists.
    """
    bind_worker_to_parent(launcher)
    if isinstance(target, str):
        import importlib

        module, name = target.split(":", 1)
        target = getattr(importlib.import_module(module), name)
    target(*args)


def _taskkill_tree(pid: int) -> None:
    """Windows without a job: end ``pid`` and the children it started.

    TerminateProcess does not end children: "When the system is terminating
    a process, it does not terminate any child processes".
    """
    taskkill = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32")
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(  # noqa: S603 - fixed system tool, numeric pid
            [str(taskkill / "taskkill.exe"), "/F", "/T", "/PID", str(pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )


def kill_process_tree(process: subprocess.Popen[Any]) -> bool:
    """Kill a child started by ``popen_tree_options`` and all its descendants.

    Returns whether the tree's retirement is confirmed (a Windows job could
    not be emptied otherwise).
    """
    confirmed = True
    if os.name == "nt" and _owner_job is not None:
        # The job still holds descendants whose own parent already exited.
        confirmed = _terminate_other_job_members(_owner_job, last_resort=False)
    elif os.name == "nt":
        _taskkill_tree(process.pid)
    elif process.returncode is None:
        # The unreaped leader keeps its process-group id from being reused.
        with suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    with suppress(OSError):
        process.kill()
    return confirmed


def kill_worker_group(pid: int) -> None:
    """POSIX: stop what a retired completion worker started in its session.

    Call before the worker is reaped, or while members remain: the group id is
    reserved by its leader or any member. A worker that is not a session
    leader has no group with its pid, so this then does nothing.
    """
    if os.name != "nt":
        with suppress(OSError):
            os.killpg(pid, signal.SIGKILL)


def popen_tree_options() -> dict[str, Any]:
    """Start a child in its own process group so its whole tree can be killed."""
    return {} if os.name == "nt" else {"start_new_session": True}


def _stdin_closed(timeout: float | None) -> bool:
    """Whether the launching process closed (or lost) this owner's stdin."""
    descriptor = sys.stdin.fileno()
    if os.name != "nt":
        import select

        if not select.select([descriptor], [], [], timeout)[0]:
            return False
    elif timeout == 0:
        import _winapi
        import msvcrt

        try:
            _winapi.PeekNamedPipe(msvcrt.get_osfhandle(descriptor), 0)
        except OSError:
            return True  # ERROR_BROKEN_PIPE: every write handle is closed.
        return False
    # Windows pipes are not selectable; a blocking read returns on EOF.
    return not os.read(descriptor, 1)


_parent_exited = threading.Event()
_parent_cleanup_done = threading.Event()
_launch_lock = threading.Lock()
_launched: list[subprocess.Popen[str]] = []
_owner_job: int | None = None


def _contain_self_in_job() -> int | None:
    """Windows: put this process in a new job, so every process it starts joins it.

    "By default, all child processes are associated with the immediate job"
    (AssignProcessToJobObject), so the job still reaches descendants after
    their own parent has exited, which ``taskkill /T`` cannot.
    """
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    class BasicLimits(ctypes.Structure):
        _fields_ = (
            ("per_process_user_time", ctypes.c_int64),
            ("per_job_user_time", ctypes.c_int64),
            ("limit_flags", wintypes.DWORD),
            ("minimum_working_set", ctypes.c_size_t),
            ("maximum_working_set", ctypes.c_size_t),
            ("active_process_limit", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority_class", wintypes.DWORD),
            ("scheduling_class", wintypes.DWORD),
        )

    class ExtendedLimits(ctypes.Structure):
        _fields_ = (
            ("basic", BasicLimits),
            ("io_counters", ctypes.c_uint64 * 6),
            ("process_memory_limit", ctypes.c_size_t),
            ("job_memory_limit", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t),
            ("peak_job_memory", ctypes.c_size_t),
        )

    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    )
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    limits = ExtendedLimits()
    # "Causes all processes associated with the job to terminate when the
    # last handle to the job is closed": this process holds the only handle,
    # so however it exits, its descendants go with it.
    limits.basic.limit_flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    job = kernel32.CreateJobObjectW(None, None)
    if (
        job
        and kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        )
        and kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
    ):
        return job
    logger.warning("Process job unavailable on Windows")
    return None


def _terminate_job(job: int) -> None:
    """Windows: end every process in ``job``, the caller included."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel32.TerminateJobObject(job, 1)


def _terminate_other_job_members(job: int, *, last_resort: bool) -> bool:
    """Windows: end every process in the owner's job except the owner itself.

    The owner then sees its CLI exit, publishes the retirement receipt and
    marks its lease retired, so scratch cleanup is not fenced forever.
    Membership is checked on each opened handle, so a reused PID is spared.
    Returns whether the job was confirmed empty apart from this owner.
    """
    if sys.platform != "win32":
        return True
    import ctypes
    from ctypes import wintypes

    class ProcessIdList(ctypes.Structure):
        _fields_ = (
            ("assigned", wintypes.DWORD),
            ("listed", wintypes.DWORD),
            ("ids", ctypes.c_size_t * 4096),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPVOID,
    )
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.IsProcessInJob.argtypes = (
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.BOOL),
    )
    kernel32.IsProcessInJob.restype = wintypes.BOOL
    access, basic_process_id_list = 0x0001 | 0x1000, 3  # TERMINATE | QUERY_LIMITED
    end = time.monotonic() + 10
    while time.monotonic() < end:
        members = ProcessIdList()
        if not kernel32.QueryInformationJobObject(
            job,
            basic_process_id_list,
            ctypes.byref(members),
            ctypes.sizeof(members),
            None,
        ):
            break
        others = [pid for pid in members.ids[: members.listed] if pid != os.getpid()]
        if not others and members.assigned <= 1:
            return True
        for pid in others:
            handle = kernel32.OpenProcess(access, False, pid)
            if not handle:
                continue
            member = wintypes.BOOL()
            if kernel32.IsProcessInJob(handle, job, ctypes.byref(member)) and member:
                kernel32.TerminateProcess(handle, 1)
            kernel32.CloseHandle(handle)
        time.sleep(0.05)
    if last_resort:
        # End the whole job, this owner included. Its scratch then stays
        # fenced, which is safer than a CLI that keeps sending.
        _terminate_job(job)
    return False


def _retire_cli_tree(process: subprocess.Popen[str]) -> bool:
    """After the CLI exits, stop anything it left running in its containment.

    A helper that redirected its output does not hold the CLI's pipes, so the
    CLI's exit does not prove the call's processes are gone. Returns whether
    retirement is confirmed; an unconfirmed tree keeps its receipt withheld.
    """
    if os.name == "nt":
        if _owner_job is None:
            return False  # Unreachable: a launch requires the job.
        return _terminate_other_job_members(_owner_job, last_resort=False)
    # SIGKILL cannot be caught, and the group id stays reserved while any
    # member is alive; a member left as a zombie is no longer running.
    with suppress(OSError):
        os.killpg(process.pid, signal.SIGKILL)
    return True


def _stop_cli_after_parent_exit() -> None:
    with _launch_lock:
        _parent_exited.set()
        launched = list(_launched)
    if _owner_job is not None:
        _terminate_other_job_members(_owner_job, last_resort=True)
    for process in launched:
        kill_process_tree(process)
    _parent_cleanup_done.set()


def private_scratch_root(root: Path) -> os.stat_result:
    metadata = root.lstat()
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or root.is_junction()
        or (
            os.name != "nt"
            and (metadata.st_uid != os.getuid() or metadata.st_mode & 0o077)
        )
    ):
        raise PermissionError("Embedded native scratch is not private")
    return metadata


def _scratch_lease_path(attempt: Path, role: str) -> Path:
    return attempt.with_name(f"{attempt.name}.{role}.lease")


def prepare_scratch_leases(attempt: Path) -> None:
    for role in ("completion", "broker"):
        path = _scratch_lease_path(attempt, role)
        with path.open("xb") as lease:
            path.chmod(0o600)
            if role == "broker":
                lease.write(_BROKER_RETIRED)


def _read_broker_state(lease: BinaryIO) -> bytes:
    lease.seek(0)
    return lease.read(1)


def _write_broker_state(lease: BinaryIO, state: bytes) -> None:
    lease.seek(0)
    lease.write(state)
    lease.flush()


def try_scratch_lease(attempt: Path, role: str) -> BinaryIO | None:
    """A lease lives beside its attempt so the data directory can be retired."""
    try:
        handle = _scratch_lease_path(attempt, role).open("r+b")
    except OSError:
        return None
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def remove_scratch_leases(attempt: Path) -> None:
    for role in ("completion", "broker"):
        _scratch_lease_path(attempt, role).unlink(missing_ok=True)


def _scratch_entry_exists(path: Path) -> bool:
    """Treat only definite absence as safe to skip during retirement."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def record_scratch_generation(root: Path) -> os.stat_result:
    """Publish the cleanup record atomically in a caller-owned directory."""
    identity = private_scratch_root(root)
    descriptor, pending_name = tempfile.mkstemp(prefix=".scratch-owner-", dir=root)
    pending = Path(pending_name)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as owner:
            owner.write(root.name)
        if not os.path.samestat(identity, private_scratch_root(root)):
            raise FileNotFoundError("Embedded native scratch generation changed")
        pending.replace(root / _SCRATCH_OWNER)
    finally:
        pending.unlink(missing_ok=True)
    return identity


def ensure_scratch_generation(
    root: Path, expected: tuple[int, int] | None
) -> os.stat_result:
    """Validate ownership or repair an incomplete record on a known directory."""
    identity = private_scratch_root(root)
    marker = root / _SCRATCH_OWNER
    try:
        owner = marker.read_text(encoding="ascii")
    except FileNotFoundError:
        if (identity.st_dev, identity.st_ino) != expected:
            raise
        record_scratch_generation(root)
    else:
        if owner != root.name:
            raise PermissionError("Embedded native scratch generation changed")
    return identity


def prepare_embedded_scratch(root: Path, identity: os.stat_result) -> Path:
    """Publish an attempt only after its complete retirement record exists."""
    attempt = root / f"{NATIVE_SCRATCH_PREFIX}{uuid4().hex}"
    published = False
    try:
        prepare_scratch_leases(attempt)
        attempt.mkdir(mode=0o700)
        published = True
        if not os.path.samestat(identity, private_scratch_root(root)):
            raise FileNotFoundError("Embedded native scratch generation changed")
        for role in ("completion", "broker"):
            _scratch_lease_path(attempt, role).lstat()
        if not stat.S_ISDIR(attempt.lstat().st_mode) or attempt.is_junction():
            raise PermissionError("Embedded native attempt is not private")
    except FileExistsError:
        # Do not remove a pre-existing entry on a name collision.
        raise
    except BaseException:
        try:
            if os.path.samestat(identity, private_scratch_root(root)):
                if published:
                    remove_embedded_scratch(attempt)
                else:
                    remove_scratch_leases(attempt)
        except OSError:
            # The original error still determines the setup retry.
            pass
        raise
    return attempt


def remove_embedded_scratch(attempt: Path) -> None:
    if _scratch_entry_exists(attempt):
        shutil.rmtree(attempt)
    remove_scratch_leases(attempt)


def retire_embedded_scratch(root: Path) -> bool:
    """Run filesystem operations outside the supervisor's cleanup thread."""
    python = vars(sys).get("_base_executable") or sys.executable
    try:
        helper = subprocess.Popen(  # noqa: S603 — isolated stdlib reaper
            [python, "-I", "-S", __file__, "--retire-scratch", str(root)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
    except OSError:
        return False
    try:
        return helper.wait(timeout=1.0) in (_REAP_EMPTY, _REAP_RETAINED)
    except subprocess.TimeoutExpired:
        try:
            helper.kill()
            helper.wait(timeout=0.05)
        except (OSError, subprocess.TimeoutExpired):
            # A kernel can keep an I/O-blocked helper alive after a kill.
            # Leave its generation fenced and let later generations proceed.
            return True
        return False


def _retire_scratch_entries(root: Path) -> int:
    """Reap entries relative to the reaper's verified working directory."""
    retry = False
    retained = False
    try:
        for attempt in root.iterdir():
            if (
                not attempt.name.startswith(NATIVE_SCRATCH_PREFIX)
                or not attempt.is_dir()
            ):
                continue
            try:
                with ExitStack() as leases:
                    for role in ("completion", "broker"):
                        # A missing lease could still be locked on an unlinked inode.
                        if not _scratch_entry_exists(
                            _scratch_lease_path(attempt, role)
                        ):
                            retained = True
                            break
                        lease = try_scratch_lease(attempt, role)
                        if lease is None:
                            retry = True
                            break
                        leases.enter_context(lease)
                        if (
                            role == "broker"
                            and _read_broker_state(lease) != _BROKER_RETIRED
                        ):
                            retained = True
                            break
                    else:
                        shutil.rmtree(attempt)
                        # Close the guards before removing their files on Windows.
                        leases.close()
                        remove_scratch_leases(attempt)
            except OSError:
                retry = True
        # The listener may have retired the attempt before deleting its guards.
        for role in ("completion", "broker"):
            suffix = f".{role}.lease"
            for guard in root.iterdir():
                if not fnmatchcase(guard.name, f"{NATIVE_SCRATCH_PREFIX}*{suffix}"):
                    continue
                attempt = guard.with_name(guard.name.removesuffix(suffix))
                try:
                    if not _scratch_entry_exists(attempt):
                        guard.unlink(missing_ok=True)
                except OSError:
                    retry = True
        if retry:
            return _REAP_RETRY
        if retained:
            return _REAP_RETAINED
        return (
            _REAP_RETRY
            if any(entry.name != _SCRATCH_OWNER for entry in root.iterdir())
            else _REAP_EMPTY
        )
    except OSError:
        return _REAP_RETRY


def _retire_current_generation(path: Path) -> int:
    root = Path()
    try:
        initial = private_scratch_root(path)
        os.chdir(path)
        if not os.path.samestat(initial, private_scratch_root(root)):
            return _REAP_RETAINED
        if (root / _SCRATCH_OWNER).read_text(encoding="ascii") != path.name:
            return _REAP_RETAINED

        outcome = _retire_scratch_entries(root)
        if outcome == _REAP_EMPTY:
            (root / _SCRATCH_OWNER).unlink()
            # Windows requires leaving the directory before removing it.
            os.chdir(path.parent)
            if os.path.samestat(initial, private_scratch_root(path)):
                path.rmdir()
        return outcome
    except FileNotFoundError:
        return _REAP_RETAINED
    except (OSError, UnicodeError):
        return _REAP_RETRY


def _publish(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("xb") as stream:
        temporary.chmod(0o600)
        pickle.dump(value, stream)
    temporary.replace(path)


def _remaining(request: dict[str, Any]) -> float:
    remaining = request["deadline"] - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(request["argv"], request["kwargs"]["timeout"])
    return remaining


def reject_invalid_launch_strings(
    argv: list[Any],
    cwd: Any = None,
    env: dict[Any, Any] | None = None,
    *,
    encode: bool = False,
) -> None:
    """Raise the ``Popen`` error for OS strings no native launch can carry.

    OpenClaw carries user prompt text in argv, including potentially NUL. The
    completion worker checks before dispatch, so a rejected request never
    takes a launch owner; the owner checks again before its own ``Popen``.
    The worker inspects values as given: it and the ``-I`` owner can resolve
    different filesystem encodings. The owner passes ``encode=True`` so an
    unencodable string fails here, before child ownership becomes uncertain,
    rather than inside ``Popen``.
    """

    def contains(value: Any, char: str) -> bool:
        path = os.fsencode(value) if encode else os.fspath(value)
        if isinstance(path, bytes):
            return char.encode() in path
        return char in path

    os_strings = list(argv)
    if cwd is not None:
        os_strings.append(cwd)
    for key, value in (env or {}).items():
        if os.name != "nt" and contains(key, "="):
            raise ValueError("illegal environment variable name")
        os_strings.extend((key, value))
    if any(contains(value, "\x00") for value in os_strings):
        raise ValueError("embedded null byte")


@dataclass
class _NativeExecution:
    process: subprocess.Popen[str] | None = None
    exit_confirmed: bool = True


def _run(
    request: dict[str, Any], directory: Path, execution: _NativeExecution
) -> subprocess.CompletedProcess[str]:
    _remaining(request)
    if (directory / "cancelled").exists():
        raise RuntimeError("Native CLI launch cancelled")
    kwargs = dict(request["kwargs"])
    argv = request["argv"]
    input_text = kwargs.pop("input", None)
    timeout = kwargs.pop("timeout")
    kwargs.pop("check", None)
    kwargs.pop("capture_output", None)
    # Reject malformed OS strings before entering uncertain child ownership.
    reject_invalid_launch_strings(
        argv, kwargs.get("cwd"), kwargs.get("env"), encode=True
    )
    execution.exit_confirmed = False
    try:
        with _launch_lock:
            if _parent_exited.is_set():
                raise OSError("Native CLI launching process exited")
            if os.name == "nt" and _owner_job is None:
                raise OSError("Native CLI containment (Windows job) is unavailable")
            process = subprocess.Popen(  # noqa: S603 — constructed provider argv
                argv,
                stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **popen_tree_options(),
                **kwargs,
            )
            _launched.append(process)
    except OSError:
        # Popen reports failed OS creation/exec after collecting its failed child.
        execution.exit_confirmed = True
        raise
    execution.process = process
    try:
        if (directory / "cancelled").exists():
            raise RuntimeError("Native CLI launch completed after cancellation")
        stdout, stderr = process.communicate(input_text, timeout=_remaining(request))
    except BaseException as exc:
        retired = kill_process_tree(process)
        process.wait()
        execution.exit_confirmed = retired
        if isinstance(exc, subprocess.TimeoutExpired):
            exc.timeout = timeout
        raise
    finally:
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
    execution.exit_confirmed = _retire_cli_tree(process)
    if not execution.exit_confirmed:
        raise RuntimeError("Native CLI descendants could not be retired")
    return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def native_cli_main(
    directory_name: str, counter: int, deadline: float, supervised: bool = False
) -> int | None:
    """Publish a terminal receipt only after native exit and stream retirement."""
    global _owner_job
    # Windows contains every process this owner starts in its job; without
    # one, ``_run`` refuses to launch rather than report unverified cleanup.
    _owner_job = _contain_self_in_job()
    directory = Path(directory_name)
    if supervised:
        lease = try_scratch_lease(directory, "broker")
        if lease is None:
            return PRELAUNCH_REJECTED
        with lease:
            return _execute_cli_request(
                directory, counter, deadline, broker_lease=lease
            )
    return _execute_cli_request(directory, counter, deadline)


def _execute_cli_request(
    directory: Path,
    counter: int,
    deadline: float,
    *,
    broker_lease: BinaryIO | None = None,
) -> int | None:
    previous = None
    if broker_lease is not None:
        try:
            previous = _read_broker_state(broker_lease)
            if previous not in (_BROKER_RETIRED, _BROKER_UNCONFIRMED):
                return PRELAUNCH_REJECTED
            _write_broker_state(broker_lease, _BROKER_UNCONFIRMED)
        except OSError:
            return PRELAUNCH_REJECTED
    execution = _NativeExecution()
    try:
        with (directory / f"request-{counter}.pickle").open("rb") as stream:
            request = pickle.load(stream)  # noqa: S301 — private attempt files
        (directory / f"request-{counter}.pickle").unlink()
        if request["counter"] != counter:
            raise RuntimeError("Native CLI request file identity mismatch")
        request["deadline"] = min(request["deadline"], deadline)
        result, status = _run(request, directory, execution), "ok"
    except BaseException as exc:
        result, status = exc, "error"
    if not execution.exit_confirmed:
        logger.error(
            "Native CLI exit unconfirmed; retaining launch owner (%s)",
            type(result).__name__,
        )
        # Keep the real handle reachable. Interrupting this wait exits without
        # a terminal receipt, so the parent still retains admission and files.
        # Once the launcher is gone and its tree was stopped, nothing can
        # read a receipt, so the owner exits and leaves its scratch fenced.
        _parent_cleanup_done.wait()
        return None
    _publish(directory / f"retired-{counter}.pickle", (counter, status, result))
    # A later call cannot confirm the retirement of an earlier uncertain launch.
    if broker_lease is not None and previous == _BROKER_RETIRED:
        _write_broker_state(broker_lease, _BROKER_RETIRED)
    return None


if __name__ == "__main__":
    if sys.argv[1] == "--retire-scratch":
        sys.exit(_retire_current_generation(Path(sys.argv[2])))
    # The launching process holds this owner's stdin open until it collects
    # the owner. EOF means it died: stop the CLI and everything it started.
    stop_with_parent(_stdin_closed, _stop_cli_after_parent_exit, int(sys.argv[4]))
    sys.exit(
        native_cli_main(
            sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), len(sys.argv) == 6
        )
    )
