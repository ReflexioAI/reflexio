"""In-process contract of the native CLI launch owner (``_native_cli_process``).

The owner normally runs as ``python -I -S _native_cli_process.py``, where these
paths are invisible to the parent's tests. Calling them in-process with real
child processes pins the receipt contract: a terminal receipt is published only
once the CLI and everything it started are known to be gone.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reflexio.server.llm import _native_cli_process as owner

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")


@pytest.fixture(autouse=True)
def _fresh_owner_state(monkeypatch):
    """Each test gets its own launch registry and parent-exit events."""
    monkeypatch.setattr(owner, "_launched", [])
    monkeypatch.setattr(owner, "_parent_exited", threading.Event())
    monkeypatch.setattr(owner, "_parent_cleanup_done", threading.Event())
    monkeypatch.setattr(owner, "_owner_job", None)


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _write_request(directory: Path, counter: int, argv, *, deadline=30.0, **kwargs):
    kwargs.setdefault("timeout", deadline)
    request = {
        "counter": counter,
        "argv": argv,
        "deadline": time.monotonic() + deadline,
        "kwargs": kwargs,
    }
    (directory / f"request-{counter}.pickle").write_bytes(pickle.dumps(request))


def _receipt(directory: Path, counter: int):
    return pickle.loads((directory / f"retired-{counter}.pickle").read_bytes())  # noqa: S301


def _running(pid: int) -> bool:
    """Whether ``pid`` is alive and not a zombie (Linux /proc, else signal 0)."""
    stat_file = Path(f"/proc/{pid}/stat")
    if stat_file.parent.parent.is_dir():
        try:
            state = stat_file.read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return False
        return state not in {"Z", "X"}
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _is_helper(pid: int, marker: str) -> bool:
    """Whether ``pid`` is still the helper launched with ``marker`` in its argv."""
    try:
        return marker.encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def _wait_gone(pid: int, seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _running(pid):
            return True
        time.sleep(0.02)
    return False


# --- launch and receipt -----------------------------------------------------


def test_successful_launch_publishes_ok_receipt_and_consumes_request(tmp_path):
    _write_request(
        tmp_path,
        1,
        _python("import sys; print(sys.stdin.read().upper())"),
        input="native",
        text=True,
        check=True,
        capture_output=True,
    )

    assert owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30) is None

    counter, status, result = _receipt(tmp_path, 1)
    assert (counter, status) == (1, "ok")
    assert result.returncode == 0
    assert result.stdout == "NATIVE\n"
    assert not (tmp_path / "request-1.pickle").exists()
    # The launch stays registered so a parent exit could still reach it.
    (process,) = owner._launched
    assert process.returncode == 0


def test_nonzero_exit_is_still_an_ok_receipt_with_its_status(tmp_path):
    _write_request(
        tmp_path,
        1,
        _python("import sys; sys.stderr.write('bad'); sys.exit(3)"),
        text=True,
    )

    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30)

    _, status, result = _receipt(tmp_path, 1)
    assert status == "ok"
    assert (result.returncode, result.stderr) == (3, "bad")


def test_timeout_kills_cli_and_reports_the_requested_timeout(tmp_path):
    _write_request(
        tmp_path,
        1,
        _python("import time; time.sleep(60)"),
        deadline=0.5,
        timeout=7,
        text=True,
    )

    started = time.monotonic()
    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30)

    _, status, error = _receipt(tmp_path, 1)
    assert status == "error"
    assert isinstance(error, subprocess.TimeoutExpired)
    # The caller's timeout is reported, not the shorter remaining budget.
    assert error.timeout == 7
    assert time.monotonic() - started < 20
    (process,) = owner._launched
    assert process.returncode is not None


def test_owner_deadline_caps_the_request_deadline(tmp_path):
    # Finishes well inside the request's 30s deadline, but not the owner's.
    _write_request(tmp_path, 1, _python("import time; time.sleep(3)"), text=True)

    started = time.monotonic()
    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 0.5)

    _, status, error = _receipt(tmp_path, 1)
    assert status == "error"
    assert isinstance(error, subprocess.TimeoutExpired)
    assert time.monotonic() - started < 2.5


def test_helper_left_running_by_the_cli_is_retired_with_it(tmp_path):
    """The CLI's exit does not prove a helper that redirected its output is gone."""
    marker = f"reflexio-test-helper-{uuid.uuid4().hex}"
    spawn = (
        "import subprocess, sys;"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)',"
        f" {marker!r}], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,"
        " stderr=subprocess.DEVNULL);"
        "print(p.pid)"
    )
    _write_request(tmp_path, 1, _python(spawn), text=True)

    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30)

    _, status, result = _receipt(tmp_path, 1)
    helper = int(result.stdout)
    retired = _wait_gone(helper)
    if not retired and _is_helper(helper, marker):
        # Only a confirmed-live helper is signalled: a reaped PID may be reused.
        with contextlib.suppress(ProcessLookupError):
            os.kill(helper, signal.SIGKILL)
    assert status == "ok"
    assert retired, "helper outlived the CLI's retirement"


@pytest.mark.parametrize(
    ("argv", "env", "message"),
    [
        (_python("print(1)") + ["nul\x00byte"], None, "embedded null byte"),
        (_python("print(1)"), {"BAD=NAME": "x"}, "illegal environment variable"),
        (_python("print(1)"), {"OK": "nul\x00"}, "embedded null byte"),
    ],
)
def test_malformed_os_strings_are_rejected_before_launch(tmp_path, argv, env, message):
    _write_request(tmp_path, 1, argv, env=env, text=True)

    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30)

    _, status, error = _receipt(tmp_path, 1)
    assert status == "error"
    assert isinstance(error, ValueError)
    assert message in str(error)
    assert owner._launched == []


def test_cancelled_attempt_never_launches(tmp_path):
    (tmp_path / "cancelled").touch()
    _write_request(tmp_path, 1, _python("print(1)"), text=True)

    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30)

    _, status, error = _receipt(tmp_path, 1)
    assert status == "error"
    assert "cancelled" in str(error)
    assert owner._launched == []


def test_expired_deadline_fails_before_launch(tmp_path):
    _write_request(tmp_path, 1, _python("print(1)"), deadline=-1, timeout=5, text=True)

    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30)

    _, status, error = _receipt(tmp_path, 1)
    assert status == "error"
    assert isinstance(error, subprocess.TimeoutExpired)
    assert owner._launched == []


def test_request_for_another_counter_is_refused(tmp_path):
    _write_request(tmp_path, 2, _python("print(1)"), text=True)
    (tmp_path / "request-2.pickle").rename(tmp_path / "request-1.pickle")

    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30)

    _, status, error = _receipt(tmp_path, 1)
    assert status == "error"
    assert "identity mismatch" in str(error)


def test_no_launch_after_the_parent_exited(tmp_path):
    owner._parent_exited.set()
    _write_request(tmp_path, 1, _python("print(1)"), text=True)

    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30)

    _, status, error = _receipt(tmp_path, 1)
    assert status == "error"
    assert isinstance(error, OSError)
    assert owner._launched == []


def test_exec_failure_is_a_confirmed_error_receipt(tmp_path):
    _write_request(tmp_path, 1, [str(tmp_path / "no-such-cli")], text=True)

    owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30)

    _, status, error = _receipt(tmp_path, 1)
    assert status == "error"
    assert isinstance(error, FileNotFoundError)


def test_unconfirmed_retirement_withholds_the_receipt(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(owner, "_retire_cli_tree", lambda _process: False)
    owner._parent_cleanup_done.set()  # Otherwise the owner waits for its parent.
    _write_request(tmp_path, 1, _python("print(1)"), text=True)

    assert owner.native_cli_main(str(tmp_path), 1, time.monotonic() + 30) is None

    assert not (tmp_path / "retired-1.pickle").exists()
    assert "exit unconfirmed" in caplog.text


# --- supervised (broker lease) ----------------------------------------------


def _supervised_attempt(tmp_path: Path) -> Path:
    attempt = tmp_path / f"{owner.NATIVE_SCRATCH_PREFIX}supervised"
    owner.prepare_scratch_leases(attempt)
    attempt.mkdir(mode=0o700)
    return attempt


def _broker_state(attempt: Path) -> bytes:
    return owner._scratch_lease_path(attempt, "broker").read_bytes()


def test_supervised_success_marks_the_broker_retired_again(tmp_path):
    attempt = _supervised_attempt(tmp_path)
    _write_request(attempt, 1, _python("print('ok')"), text=True)

    assert owner.native_cli_main(str(attempt), 1, time.monotonic() + 30, True) is None

    assert _receipt(attempt, 1)[1] == "ok"
    assert _broker_state(attempt) == owner._BROKER_RETIRED


def test_supervised_unconfirmed_broker_stays_unconfirmed(tmp_path):
    """A later call cannot confirm an earlier uncertain launch's retirement."""
    attempt = _supervised_attempt(tmp_path)
    owner._scratch_lease_path(attempt, "broker").write_bytes(owner._BROKER_UNCONFIRMED)
    _write_request(attempt, 1, _python("print('ok')"), text=True)

    owner.native_cli_main(str(attempt), 1, time.monotonic() + 30, True)

    assert _receipt(attempt, 1)[1] == "ok"
    assert _broker_state(attempt) == owner._BROKER_UNCONFIRMED


def test_supervised_launch_rejected_while_broker_lease_is_held(tmp_path):
    attempt = _supervised_attempt(tmp_path)
    _write_request(attempt, 1, _python("print('ok')"), text=True)
    held = owner.try_scratch_lease(attempt, "broker")
    assert held is not None

    with held:
        assert (
            owner.native_cli_main(str(attempt), 1, time.monotonic() + 30, True)
            == owner.PRELAUNCH_REJECTED
        )

    assert (attempt / "request-1.pickle").exists()
    assert not (attempt / "retired-1.pickle").exists()


@pytest.mark.parametrize("state", [b"", b"?"])
def test_supervised_launch_rejected_for_unknown_broker_state(tmp_path, state):
    attempt = _supervised_attempt(tmp_path)
    owner._scratch_lease_path(attempt, "broker").write_bytes(state)
    _write_request(attempt, 1, _python("print('ok')"), text=True)

    assert (
        owner.native_cli_main(str(attempt), 1, time.monotonic() + 30, True)
        == owner.PRELAUNCH_REJECTED
    )
    assert owner._launched == []


# --- process-tree helpers ---------------------------------------------------


def _session_sleeper() -> subprocess.Popen[str]:
    return subprocess.Popen(  # noqa: S603 - fixed test argv
        _python("import time; time.sleep(60)"),
        text=True,
        **owner.popen_tree_options(),
    )


def test_parent_exit_stops_every_launched_cli(monkeypatch):
    process = _session_sleeper()
    owner._launched.append(process)

    owner._stop_cli_after_parent_exit()

    assert process.wait(timeout=10) == -signal.SIGKILL
    assert owner._parent_exited.is_set()
    assert owner._parent_cleanup_done.is_set()


def test_kill_process_tree_on_an_exited_process_is_confirmed():
    process = subprocess.Popen(_python("pass"))  # noqa: S603 - fixed test argv
    process.wait(timeout=10)

    assert owner.kill_process_tree(process) is True


def test_kill_worker_group_stops_a_session_leader():
    process = _session_sleeper()

    owner.kill_worker_group(process.pid)

    assert process.wait(timeout=10) == -signal.SIGKILL


def test_stdin_closed_reports_open_data_and_eof(monkeypatch):
    read, write = os.pipe()
    stdin = Mock()
    stdin.fileno.return_value = read
    monkeypatch.setattr(owner.sys, "stdin", stdin)
    try:
        assert owner._stdin_closed(0) is False
        os.write(write, b"x")
        assert owner._stdin_closed(0) is False
        os.close(write)
        write = None
        assert owner._stdin_closed(0) is True
    finally:
        os.close(read)
        if write is not None:
            os.close(write)


# --- parent watch -----------------------------------------------------------


def test_unreadable_parent_signal_counts_as_gone():
    stop = Mock()

    def broken(timeout):
        raise OSError("handle closed")

    owner.stop_with_parent(broken, stop)

    stop.assert_called_once_with()


def test_reparented_worker_stops_synchronously():
    stop = Mock()

    owner.stop_with_parent(lambda _timeout: False, stop, launcher=os.getppid() + 1)

    stop.assert_called_once_with()


def test_watch_thread_stops_once_parent_exits(monkeypatch):
    monkeypatch.setattr(owner, "_PARENT_POLL_SECONDS", 0.01)
    exited = threading.Event()
    stopped = threading.Event()

    owner.stop_with_parent(exited.wait, stopped.set)
    assert not stopped.is_set()
    exited.set()

    assert stopped.wait(5)


def test_bind_requires_a_launching_process(monkeypatch):
    import multiprocessing

    monkeypatch.setattr(owner, "_bound_to_parent", False)
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: None)

    with pytest.raises(RuntimeError, match="launching process"):
        owner.bind_worker_to_parent()
    assert owner._bound_to_parent is False


def test_bind_watches_the_parent_sentinel_once(monkeypatch):
    import multiprocessing

    read, write = os.pipe()
    parent = Mock(sentinel=read)
    watched = []
    monkeypatch.setattr(owner, "_bound_to_parent", False)
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: parent)
    monkeypatch.setattr(owner, "_contain_self_in_job", lambda: None)
    # Never make the test process a session leader.
    monkeypatch.setattr(owner.os, "setsid", Mock(side_effect=OSError("denied")))
    monkeypatch.setattr(
        owner,
        "stop_with_parent",
        lambda exited, _stop, launcher: watched.append((exited, launcher)),
    )
    try:
        owner.bind_worker_to_parent(launcher=1234)
        owner.bind_worker_to_parent(launcher=1234)  # Already bound: no second watch.

        ((exited, launcher),) = watched
        assert launcher == 1234
        assert exited(0) is False
        os.close(write)
        write = None
        assert exited(0) is True
    finally:
        os.close(read)
        if write is not None:
            os.close(write)


def test_run_bound_to_parent_imports_a_named_target_after_binding(
    tmp_path, monkeypatch
):
    import importlib

    order = []
    real_import = importlib.import_module
    target = tmp_path / "made"

    def bind(launcher):
        assert not target.exists()
        order.append(("bind", launcher))

    def import_module(name, *args):
        order.append(("import", name))
        return real_import(name, *args)

    monkeypatch.setattr(owner, "bind_worker_to_parent", bind)
    monkeypatch.setattr(importlib, "import_module", import_module)

    owner.run_bound_to_parent(7, "os:makedirs", str(target))

    assert order == [("bind", 7), ("import", "os")]
    assert target.is_dir()


def test_importable_reference_names_only_resolvable_module_targets():
    def nested():
        pass

    foreign = SimpleNamespace(__module__="reflexio_no_such_module", __qualname__="f")
    shadowed = SimpleNamespace(__module__="os", __qualname__="getcwd")

    assert owner.importable_reference(os.makedirs) == "os:makedirs"
    assert owner.importable_reference(nested) is nested
    assert owner.importable_reference(foreign) is foreign
    assert owner.importable_reference(shadowed) is shadowed


# --- scratch retirement -----------------------------------------------------


def _generation(tmp_path: Path) -> Path:
    root = tmp_path / "generation"
    root.mkdir(mode=0o700)
    owner.record_scratch_generation(root)
    return root


def _attempt(root: Path, name: str = "a") -> Path:
    attempt = root / f"{owner.NATIVE_SCRATCH_PREFIX}{name}"
    owner.prepare_scratch_leases(attempt)
    attempt.mkdir()
    return attempt


def test_reaper_retains_attempt_with_missing_lease(tmp_path):
    root = _generation(tmp_path)
    attempt = _attempt(root)
    owner._scratch_lease_path(attempt, "completion").unlink()

    assert owner._retire_scratch_entries(root) == owner._REAP_RETAINED
    assert attempt.is_dir()


def test_reaper_retries_attempt_whose_lease_is_held(tmp_path):
    root = _generation(tmp_path)
    attempt = _attempt(root)
    held = owner.try_scratch_lease(attempt, "completion")
    assert held is not None

    with held:
        assert owner.try_scratch_lease(attempt, "completion") is None
        assert owner._retire_scratch_entries(root) == owner._REAP_RETRY
    assert attempt.is_dir()


def test_reaper_retains_attempt_with_unconfirmed_broker(tmp_path):
    root = _generation(tmp_path)
    attempt = _attempt(root)
    owner._scratch_lease_path(attempt, "broker").write_bytes(owner._BROKER_UNCONFIRMED)

    assert owner._retire_scratch_entries(root) == owner._REAP_RETAINED
    assert attempt.is_dir()


def test_reaper_retries_while_foreign_entries_remain(tmp_path):
    root = _generation(tmp_path)
    _attempt(root)
    (root / "unrelated").touch()

    assert owner._retire_scratch_entries(root) == owner._REAP_RETRY
    assert set(root.iterdir()) == {root / "unrelated", root / owner._SCRATCH_OWNER}


def test_reaper_retries_unreadable_generation(tmp_path):
    assert owner._retire_scratch_entries(tmp_path / "missing") == owner._REAP_RETRY


def test_reaper_retries_when_a_stale_guard_cannot_be_removed(tmp_path, monkeypatch):
    root = _generation(tmp_path)
    guard = root / f"{owner.NATIVE_SCRATCH_PREFIX}gone.broker.lease"
    guard.touch()
    real = owner._scratch_entry_exists

    def unreadable(path):
        if path.name == f"{owner.NATIVE_SCRATCH_PREFIX}gone":
            raise PermissionError("denied")
        return real(path)

    monkeypatch.setattr(owner, "_scratch_entry_exists", unreadable)

    assert owner._retire_scratch_entries(root) == owner._REAP_RETRY
    assert guard.exists()


def test_current_generation_is_removed_once_empty(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = _generation(tmp_path)
    _attempt(root)

    assert owner._retire_current_generation(root) == owner._REAP_EMPTY
    assert not root.exists()


def test_generation_with_a_foreign_owner_record_is_retained(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = _generation(tmp_path)
    attempt = _attempt(root)
    (root / owner._SCRATCH_OWNER).write_text("another", encoding="ascii")

    assert owner._retire_current_generation(root) == owner._REAP_RETAINED
    assert attempt.is_dir()


def test_missing_generation_is_retained_and_public_one_retried(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    public = tmp_path / "public"
    public.mkdir()
    public.chmod(0o755)  # Independent of the test process umask.

    assert owner._retire_current_generation(tmp_path / "gone") == owner._REAP_RETAINED
    assert owner._retire_current_generation(public) == owner._REAP_RETRY
    assert public.is_dir()


def test_retire_helper_launch_failure_is_not_success(tmp_path, monkeypatch):
    monkeypatch.setattr(owner.subprocess, "Popen", Mock(side_effect=OSError("no exec")))

    assert owner.retire_embedded_scratch(tmp_path) is False


@pytest.mark.parametrize(
    ("second_wait", "expected"),
    [
        (None, False),  # Killed and collected: retry later.
        (subprocess.TimeoutExpired("reaper", 0.05), True),  # Stuck in I/O: fence it.
    ],
)
def test_stuck_retire_helper(tmp_path, monkeypatch, second_wait, expected):
    helper = Mock()
    helper.wait.side_effect = [subprocess.TimeoutExpired("reaper", 1.0), second_wait]
    monkeypatch.setattr(owner.subprocess, "Popen", Mock(return_value=helper))

    assert owner.retire_embedded_scratch(tmp_path) is expected
    helper.kill.assert_called_once_with()


def test_generation_change_during_publication_is_refused(tmp_path, monkeypatch):
    root = tmp_path / "generation"
    root.mkdir(mode=0o700)
    other = tmp_path / "other"
    other.mkdir(mode=0o700)
    real = owner.private_scratch_root
    calls = iter([root, other])
    monkeypatch.setattr(owner, "private_scratch_root", lambda _path: real(next(calls)))

    with pytest.raises(FileNotFoundError, match="generation changed"):
        owner.record_scratch_generation(root)
    assert list(root.iterdir()) == []


def test_attempt_published_into_a_replaced_generation_is_removed(tmp_path, monkeypatch):
    root = _generation(tmp_path)
    identity = owner.private_scratch_root(root)
    replaced = tmp_path / "replaced"
    replaced.mkdir(mode=0o700)
    real = owner.private_scratch_root
    calls = iter([replaced, root])
    monkeypatch.setattr(owner, "private_scratch_root", lambda _path: real(next(calls)))

    with pytest.raises(FileNotFoundError, match="generation changed"):
        owner.prepare_embedded_scratch(root, identity)
    assert set(root.iterdir()) == {root / owner._SCRATCH_OWNER}


def test_attempt_setup_failure_removes_only_its_leases(tmp_path, monkeypatch):
    root = _generation(tmp_path)
    identity = owner.private_scratch_root(root)
    monkeypatch.setattr(Path, "mkdir", Mock(side_effect=PermissionError("denied")))

    with pytest.raises(PermissionError):
        owner.prepare_embedded_scratch(root, identity)
    assert set(root.iterdir()) == {root / owner._SCRATCH_OWNER}


def test_attempt_name_collision_keeps_the_existing_entry(tmp_path, monkeypatch):
    root = _generation(tmp_path)
    identity = owner.private_scratch_root(root)
    monkeypatch.setattr(owner, "uuid4", lambda: Mock(hex="fixed"))
    existing = owner._scratch_lease_path(
        root / f"{owner.NATIVE_SCRATCH_PREFIX}fixed", "completion"
    )
    existing.write_bytes(b"keep")

    with pytest.raises(FileExistsError):
        owner.prepare_embedded_scratch(root, identity)
    assert existing.read_bytes() == b"keep"
