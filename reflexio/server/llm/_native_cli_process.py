"""Fresh native-launch owner; deliberately imports only the standard library.

SDK hooks remain in their existing completion worker. Native pipes live here so
an unrelated forked SDK worker cannot inherit their writers.
"""

from __future__ import annotations

import logging
import os
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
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
        process = subprocess.Popen(  # noqa: S603 — constructed provider argv
            argv,
            stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **kwargs,
        )
    except OSError:
        # Popen reports failed OS creation/exec after collecting its failed child.
        execution.exit_confirmed = True
        raise
    execution.process = process
    try:
        if (directory / "cancelled").exists():
            raise RuntimeError("Native CLI launch completed after cancellation")
        stdout, stderr = process.communicate(input_text, timeout=_remaining(request))
        execution.exit_confirmed = True
        return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)
    except BaseException as exc:
        process.kill()
        process.wait()
        execution.exit_confirmed = True
        if isinstance(exc, subprocess.TimeoutExpired):
            exc.timeout = timeout
        raise
    finally:
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()


def native_cli_main(
    directory_name: str, counter: int, deadline: float, supervised: bool = False
) -> int | None:
    """Publish a terminal receipt only after native exit and stream retirement."""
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
        threading.Event().wait()
        return None
    _publish(directory / f"retired-{counter}.pickle", (counter, status, result))
    # A later call cannot confirm the retirement of an earlier uncertain launch.
    if broker_lease is not None and previous == _BROKER_RETIRED:
        _write_broker_state(broker_lease, _BROKER_RETIRED)
    return None


if __name__ == "__main__":
    if sys.argv[1] == "--retire-scratch":
        sys.exit(_retire_current_generation(Path(sys.argv[2])))
    sys.exit(
        native_cli_main(
            sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), len(sys.argv) == 5
        )
    )
