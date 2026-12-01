"""An isolated SDK worker must not own the lifetime of a native provider CLI."""

import contextlib
import json
import multiprocessing
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from textwrap import dedent
from typing import Any
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from reflexio.server.llm import _litellm_subprocess as worker_module
from reflexio.server.llm import _litellm_text_generation as generation
from reflexio.server.llm import _provider_concurrency as admission
from reflexio.server.llm._litellm_text_generation import _run_isolated_completion
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.llm.providers import native_cli_provider


def test_watchdog_scratch_cleanup_requires_retired_native_output(tmp_path):
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "generation"
    attempt = root / (scratch.NATIVE_SCRATCH_PREFIX + "attempt")
    root.mkdir(mode=0o700)
    scratch.record_scratch_generation(root)
    attempt.mkdir()
    scratch.prepare_scratch_leases(attempt)
    output = attempt / "output"
    output.write_text("synthetic", encoding="utf-8")

    broker = scratch.try_scratch_lease(attempt, "broker")
    assert broker is not None
    with broker:
        assert not scratch.retire_embedded_scratch(root)
        assert output.is_file()

    guard = scratch._scratch_lease_path(attempt, "broker")
    guard.write_bytes(scratch._BROKER_UNCONFIRMED)
    assert scratch.retire_embedded_scratch(root)
    assert output.is_file()

    guard.write_bytes(scratch._BROKER_RETIRED)
    assert scratch.retire_embedded_scratch(root)
    assert not root.exists()
    assert scratch.try_scratch_lease(attempt, "broker") is None


def test_recovery_reaps_guards_left_after_listener_removed_attempt(tmp_path):
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "retired"
    root.mkdir(mode=0o700)
    scratch.record_scratch_generation(root)
    attempt = root / f"{scratch.NATIVE_SCRATCH_PREFIX}interrupted"
    attempt.mkdir()
    scratch.prepare_scratch_leases(attempt)
    attempt.rmdir()
    unrelated = root / "other.broker.lease"
    unrelated.touch()

    assert not scratch.retire_embedded_scratch(root)
    assert set(root.iterdir()) == {unrelated, root / scratch._SCRATCH_OWNER}

    unrelated.unlink()
    assert scratch.retire_embedded_scratch(root)
    assert not root.exists()


def test_supervised_scratch_survives_python_exit(tmp_path):
    proc = subprocess.run(  # noqa: S603 — launches the owned Python test.
        [
            sys.executable,
            "-c",
            "import sys, time; from pathlib import Path;"
            "from reflexio.server.llm._native_cli import NativeCLIOwner, use_embedded_scratch;"
            "use_embedded_scratch(Path(sys.argv[1]));"
            "owner = NativeCLIOwner(time.monotonic() + 1);"
            "(Path(owner.context.directory) / 'still-owned').touch()",
            str(tmp_path / "generation"),
        ],
        timeout=20,
        capture_output=True,
        check=True,
    )
    assert proc.returncode == 0
    assert len(list(tmp_path.glob("generation/*/still-owned"))) == 1


def test_scratch_continues_reaping_after_one_attempt_fails(tmp_path, monkeypatch):
    from reflexio.server.llm import _native_cli_process as scratch

    first = tmp_path / f"{scratch.NATIVE_SCRATCH_PREFIX}first"
    second = tmp_path / f"{scratch.NATIVE_SCRATCH_PREFIX}second"
    for attempt in (first, second):
        attempt.mkdir()
        scratch.prepare_scratch_leases(attempt)

    rmtree = scratch.shutil.rmtree
    tried = []

    def remove(directory):
        tried.append(directory)
        if len(tried) == 1:
            raise PermissionError("simulated filesystem refusal")
        rmtree(directory)

    monkeypatch.setattr(scratch.shutil, "rmtree", remove)
    assert scratch._retire_scratch_entries(tmp_path) == scratch._REAP_RETRY
    assert set(tried) == {first, second}
    assert tried[0].exists()
    assert not tried[1].exists()


def test_failed_receipt_stays_fenced_without_blocking_next_call(tmp_path, monkeypatch):
    from reflexio.server.llm import _native_cli_process as scratch

    published = []
    scratch.prepare_scratch_leases(tmp_path)
    lease = scratch.try_scratch_lease(tmp_path, "broker")
    assert lease is not None

    def publish(receipt, result):
        assert scratch._read_broker_state(lease) == scratch._BROKER_UNCONFIRMED
        if receipt.name == "retired-1.pickle":
            raise OSError("synthetic receipt publication failure")
        published.append(receipt.name)

    monkeypatch.setattr(scratch, "_publish", publish)
    # A missing request fails before launching a CLI and can retire safely.
    with lease:
        with pytest.raises(OSError, match="synthetic receipt"):
            scratch._execute_cli_request(
                tmp_path, 1, time.monotonic() + 1, broker_lease=lease
            )
        assert scratch._read_broker_state(lease) == scratch._BROKER_UNCONFIRMED
        scratch._execute_cli_request(
            tmp_path, 2, time.monotonic() + 1, broker_lease=lease
        )
        assert published == ["retired-2.pickle"]
        assert scratch._read_broker_state(lease) == scratch._BROKER_UNCONFIRMED


@pytest.mark.skipif(os.name == "nt", reason="symlink creation needs Windows privilege")
def test_reaper_refuses_redirected_generation(tmp_path):
    from reflexio.server.llm import _native_cli_process as scratch

    unrelated = tmp_path / "foreign"
    unrelated.mkdir(mode=0o700)
    attempt = unrelated / f"{scratch.NATIVE_SCRATCH_PREFIX}protected"
    attempt.mkdir()
    (attempt / "data").touch()
    scratch.prepare_scratch_leases(attempt)
    root = tmp_path / "generation"
    root.symlink_to(unrelated, target_is_directory=True)

    assert not scratch.retire_embedded_scratch(root)
    assert (attempt / "data").is_file()


@pytest.mark.skipif(
    os.name == "nt", reason="Windows locks a process's working directory"
)
def test_reaper_keeps_its_generation_when_path_is_replaced(tmp_path, monkeypatch):
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "generation"
    replacement = tmp_path / "replacement"
    moved = tmp_path / "moved"
    name = f"{scratch.NATIVE_SCRATCH_PREFIX}attempt"
    for generation_root in (root, replacement):
        generation_root.mkdir(mode=0o700)
        attempt = generation_root / name
        attempt.mkdir()
        (attempt / "data").touch()
        scratch.prepare_scratch_leases(attempt)
    scratch.record_scratch_generation(root)
    helper = tmp_path / "replace_after_verification.py"
    helper.write_text(
        dedent(f"""
        import runpy
        import sys
        from pathlib import Path

        run = runpy.run_path({scratch.__file__!r})["_retire_current_generation"]
        reap = run.__globals__["_retire_scratch_entries"]

        def replace_then_reap(anchored):
            Path({str(root)!r}).rename({str(moved)!r})
            Path({str(replacement)!r}).rename({str(root)!r})
            return reap(anchored)

        run.__globals__["_retire_scratch_entries"] = replace_then_reap
        sys.exit(run(Path(sys.argv[2])))
    """)
    )
    monkeypatch.setattr(scratch, "__file__", str(helper))

    assert scratch.retire_embedded_scratch(root)
    assert not (moved / name).exists()
    assert (root / name / "data").is_file()


def test_isolated_scratch_reaper_times_out_without_capturing_launcher_streams(
    tmp_path, monkeypatch
):
    from reflexio.server.llm import _native_cli_process as scratch

    script = tmp_path / "stalled-reaper.py"
    script.write_text("import time; time.sleep(20)\n")
    root = tmp_path / "retired"
    root.mkdir(mode=0o700)
    monkeypatch.setattr(scratch, "__file__", str(script))
    popen = scratch.subprocess.Popen

    def observe_popen(command, **kwargs):
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        assert "cwd" not in kwargs
        return popen(command, **kwargs)

    monkeypatch.setattr(scratch.subprocess, "Popen", observe_popen)
    started = time.monotonic()
    assert not scratch.retire_embedded_scratch(root)
    assert time.monotonic() - started < 8
    assert root.exists()


def test_reaper_refuses_private_replacement_before_lookup(tmp_path):
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "generation"
    root.mkdir(mode=0o700)
    attempt = scratch.prepare_embedded_scratch(
        root, scratch.record_scratch_generation(root)
    )
    root.rename(tmp_path / "moved")
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir(mode=0o700)
    foreign_attempt = scratch.prepare_embedded_scratch(
        unrelated, scratch.record_scratch_generation(unrelated)
    )
    unrelated.rename(root)

    assert scratch.retire_embedded_scratch(root)
    assert (root / foreign_attempt.name).is_dir()
    assert (tmp_path / "moved" / attempt.name).is_dir()
    with pytest.raises(PermissionError, match="generation changed"):
        scratch.prepare_embedded_scratch(
            root, scratch.ensure_scratch_generation(root, None)
        )


def test_reaper_does_not_wait_unbounded_for_killed_helper(tmp_path, monkeypatch):
    from reflexio.server.llm import _native_cli_process as scratch

    process = Mock(spec=subprocess.Popen)
    process.wait.side_effect = subprocess.TimeoutExpired("reaper", 1)
    monkeypatch.setattr(scratch.subprocess, "Popen", lambda *_args, **_kwargs: process)

    assert scratch.retire_embedded_scratch(tmp_path / "wedged")
    process.kill.assert_called_once()
    assert [call.kwargs["timeout"] for call in process.wait.call_args_list] == [1, 0.05]


def test_live_listener_recreates_only_a_private_scratch_root(tmp_path, monkeypatch):
    from reflexio.server.llm import _native_cli

    root = tmp_path / "reclaimed-generation"
    monkeypatch.setattr(
        _native_cli, "_embedded_scratch", _native_cli._EmbeddedScratch(root)
    )
    owner = _native_cli.NativeCLIOwner(time.monotonic() + 1)
    try:
        assert root.is_dir()
        assert Path(owner.context.directory).parent == root
    finally:
        owner.close()
        owner.worker_exited()

    if os.name != "nt":
        root.chmod(0o755)
        with pytest.raises(PermissionError, match="not private"):
            _native_cli.NativeCLIOwner(time.monotonic() + 1)
        root.chmod(0o700)


def test_listener_recovers_marker_only_for_its_owned_directory(tmp_path):
    from reflexio.server.llm import _native_cli
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "generation"
    root.mkdir(mode=0o700)
    identity = scratch.record_scratch_generation(root)
    embedded = _native_cli._EmbeddedScratch(root, (identity.st_dev, identity.st_ino))
    (root / scratch._SCRATCH_OWNER).unlink()
    attempt = embedded.prepare(time.monotonic() + 5)
    assert (root / scratch._SCRATCH_OWNER).is_file()
    assert attempt.is_dir()

    moved = tmp_path / "moved"
    root.rename(moved)
    root.mkdir(mode=0o700)
    with pytest.raises(FileNotFoundError):
        embedded.prepare(time.monotonic() + 5)
    assert list(root.iterdir()) == []
    assert (moved / attempt.name).is_dir()


def test_marker_publication_failure_leaves_recreated_directory_recoverable(
    tmp_path, monkeypatch
):
    from reflexio.server.llm import _native_cli
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "generation"
    embedded = _native_cli._EmbeddedScratch(root)
    replace = Path.replace

    def failed_replace(path, target):
        if target == root / scratch._SCRATCH_OWNER:
            raise OSError("synthetic atomic publication failure")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", failed_replace)
        with pytest.raises(OSError, match="synthetic atomic publication failure"):
            embedded.prepare(time.monotonic() + 5)

    assert root.is_dir()
    assert list(root.iterdir()) == []
    assert embedded.prepare(time.monotonic() + 5).is_dir()
    assert (root / scratch._SCRATCH_OWNER).read_text() == root.name


def test_concurrent_completions_share_scratch_recreation(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from reflexio.server.llm import _native_cli
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "generation"
    embedded = _native_cli._EmbeddedScratch(root)
    creating = threading.Event()
    finish = threading.Event()
    started_second = threading.Event()
    record = scratch.record_scratch_generation

    def record_after_barrier(directory):
        creating.set()
        assert finish.wait(5)
        return record(directory)

    def start_second():
        started_second.set()
        return embedded.prepare(time.monotonic() + 8)

    monkeypatch.setattr(scratch, "record_scratch_generation", record_after_barrier)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(embedded.prepare, time.monotonic() + 8)
        try:
            assert creating.wait(5)
            with pytest.raises(
                _native_cli.LLMHardTimeoutError, match="deadline expired"
            ):
                embedded.prepare(time.monotonic() + 0.1)
            second = workers.submit(start_second)
            assert started_second.wait(5)
            assert not second.done()
        finally:
            finish.set()
        attempts = {first.result(timeout=5), second.result(timeout=5)}
    assert len(attempts) == 2
    assert all(attempt.parent == root and attempt.is_dir() for attempt in attempts)


@pytest.mark.parametrize("failure", ["broker_read", "lease_stat"])
def test_reaper_preserves_scratch_when_ownership_check_fails(
    tmp_path, monkeypatch, failure
):
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "retired"
    root.mkdir(mode=0o700)
    attempt = root / f"{scratch.NATIVE_SCRATCH_PREFIX}call"
    attempt.mkdir()
    output = attempt / "synthetic-output"
    output.touch()
    scratch.prepare_scratch_leases(attempt)

    def fail_broker_read(lease):
        raise PermissionError("synthetic broker state failure")

    if failure == "broker_read":
        monkeypatch.setattr(scratch, "_read_broker_state", fail_broker_read)
    else:
        guard = scratch._scratch_lease_path(attempt, "completion")
        real_lstat = Path.lstat

        def fail_guard_stat(path):
            if path == guard:
                raise PermissionError("synthetic lease metadata failure")
            return real_lstat(path)

        monkeypatch.setattr(Path, "lstat", fail_guard_stat)
    assert scratch._retire_scratch_entries(root) == scratch._REAP_RETRY
    assert output.is_file()


@pytest.mark.skipif(os.name == "nt", reason="POSIX allows unlinking a held lease")
def test_reaper_preserves_scratch_after_temp_cleaner_unlinks_held_lease(tmp_path):
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "retired"
    root.mkdir(mode=0o700)
    scratch.record_scratch_generation(root)
    attempt = root / f"{scratch.NATIVE_SCRATCH_PREFIX}call"
    attempt.mkdir()
    output = attempt / "synthetic-output"
    output.touch()
    scratch.prepare_scratch_leases(attempt)
    held = scratch.try_scratch_lease(attempt, "broker")
    assert held is not None
    with held:
        scratch._scratch_lease_path(attempt, "broker").unlink()
        assert scratch.retire_embedded_scratch(root)
        assert output.is_file()


@pytest.mark.parametrize("failure", ["guard", "invalid_state"])
def test_known_prelaunch_rejection_releases_native_admission(
    tmp_path, monkeypatch, failure
):
    from reflexio.server.llm import _native_cli
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "generation"
    monkeypatch.setattr(
        _native_cli, "_embedded_scratch", _native_cli._EmbeddedScratch(root)
    )
    owner = _native_cli.NativeCLIOwner(time.monotonic() + 5)
    attempt = Path(owner.context.directory)
    if failure == "guard":
        scratch._scratch_lease_path(attempt, "broker").unlink()
    else:
        scratch._scratch_lease_path(attempt, "broker").write_bytes(b"?")

    task = _native_cli._NativeTask(release=lambda: None)
    try:
        with pytest.raises(RuntimeError, match="rejected the request before launch"):
            owner._run(1, task)
        assert task.exit_confirmed
        assert not (attempt / "retired-1.pickle").exists()
    finally:
        owner.close()
        owner.worker_exited()


@pytest.mark.parametrize("cleanup_phase", ["root", "attempt"])
def test_scratch_allocation_retries_if_temp_cleaner_wins(
    tmp_path, monkeypatch, cleanup_phase
):
    from reflexio.server.llm import _native_cli
    from reflexio.server.llm import _native_cli_process as scratch

    root = tmp_path / "reclaimed-generation"
    monkeypatch.setattr(
        _native_cli, "_embedded_scratch", _native_cli._EmbeddedScratch(root)
    )
    mkdir = Path.mkdir
    cleaner_ran = False

    def mkdir_with_cleanup(path, *args, **kwargs):
        nonlocal cleaner_ran
        if path.parent == root:
            # Both guards must exist before the attempt can become visible.
            for role in ("completion", "broker"):
                assert scratch._scratch_lease_path(path, role).is_file()
            assert not path.exists()
        mkdir(path, *args, **kwargs)
        if not cleaner_ran and (
            path == root if cleanup_phase == "root" else path.parent == root
        ):
            cleaner_ran = True
            scratch.shutil.rmtree(path)

    monkeypatch.setattr(Path, "mkdir", mkdir_with_cleanup)
    owner = _native_cli.NativeCLIOwner(time.monotonic() + 5)
    try:
        attempt = Path(owner.context.directory)
        assert cleaner_ran
        assert attempt.parent == root and attempt.is_dir()
    finally:
        owner.close()
        owner.worker_exited()


def test_missing_completion_scratch_is_reported_on_result_queue(tmp_path, monkeypatch):
    from reflexio.server.llm._native_cli import NativeCLIContext

    monkeypatch.setattr(
        worker_module, "_reset_llm_client_state_after_fork", lambda: None
    )
    complete = Mock()
    monkeypatch.setattr(worker_module, "model_completion", complete)
    results = Mock()
    sender, receiver = socket.socketpair()
    with sender, receiver:
        worker_module._litellm_completion_worker(
            {"model": "synthetic"},
            results,
            time.monotonic() + 5,
            NativeCLIContext(str(tmp_path / "missing"), receiver, supervised=True),
        )
    status, error = results.put.call_args.args[0]
    assert status == "error"
    assert "scratch lease is unavailable" in error.message
    complete.assert_not_called()


def _synthetic_completion(params):
    os.environ["SDK_WORKER_PID"] = str(os.getpid())
    return native_cli_provider._run_claude_stream(
        cli_path=params["native_cli_script"],
        system_prompt="",
        dialogue="synthetic local CLI only",
        timeout_seconds=30,
        model=None,
    )


def _synthetic_worker(params, result_queue, deadline, *native_context):
    worker_module.model_completion = _synthetic_completion
    worker_module._register_local_cli_providers = lambda: None
    worker_module._litellm_completion_worker(
        params, result_queue, deadline, *native_context
    )


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable baseline repro")
def test_native_cli_is_parent_owned_and_reaped_after_worker_expiry(
    monkeypatch, tmp_path
):
    brokers = _capture_brokers(monkeypatch)
    pid_file = tmp_path / "native-pid"
    release_file = tmp_path / "release-native"
    script = tmp_path / "synthetic-cli"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os,time\n"
        "from pathlib import Path\n"
        "worker_pid=os.environ['SDK_WORKER_PID']\n"
        f"Path({str(pid_file)!r}).write_text(f'{{os.getpid()}} {{os.getppid()}} {{worker_pid}}')\n"
        "end=time.monotonic()+5\n"
        f"while not Path({str(release_file)!r}).exists() and time.monotonic()<end: time.sleep(.02)\n"
    )
    script.chmod(0o700)
    context = multiprocessing.get_context("fork")
    monkeypatch.setattr(generation.multiprocessing, "get_context", lambda: context)
    monkeypatch.setattr(generation, "_litellm_completion_worker", _synthetic_worker)
    client = LiteLLMClient(LiteLLMConfig(model="openai/gpt-4o"))
    monkeypatch.setattr(client, "_run_completion", _run_isolated_completion)
    semaphore = threading.BoundedSemaphore(1)
    released = threading.Event()
    original_release = semaphore.release

    def release():
        original_release()
        released.set()

    monkeypatch.setattr(semaphore, "release", release)
    monkeypatch.setattr(admission, "_provider_key", lambda _: "native-cli-test")
    monkeypatch.setattr(admission, "_get_semaphore", lambda _: semaphore)
    started = time.monotonic()
    try:
        with (
            admission.provider_slot("openai/gpt-4o"),
            pytest.raises(Exception, match="hard timeout|timed out"),
        ):
            client._completion_with_hard_timeout(
                {"model": "openai/gpt-4o", "native_cli_script": str(script)}, 1.0
            )
        assert time.monotonic() - started < 3
        assert released.wait(3), "Native process ownership was never retired"
        pid, parent_pid, worker_pid = map(int, pid_file.read_text().split())
        assert parent_pid not in {os.getpid(), worker_pid}
        assert any(b.pid == parent_pid and b.returncode == 0 for b in brokers)
        assert pid != worker_pid
    finally:
        release_file.touch()


def _broker_completion(params):
    from reflexio.server.llm._native_cli import native_cli_directory, run_native_cli

    if params.get("native_cwd"):
        os.chdir(params["native_cwd"])
    environment = params.get(
        "native_env", {**os.environ, "SDK_WORKER_PID": str(os.getpid())}
    )
    if params.get("native_opencode"):
        from reflexio.server.llm.providers._opencode_cli import run_opencode

        os.environ.update(environment)
        return run_opencode(
            cli_path=getattr(sys, "_base_executable", sys.executable),
            system_prompt="",
            dialogue="synthetic native ownership",
            model=None,
            deadline=time.monotonic() + params["native_timeout"],
        )
    output = (
        native_cli_provider._temporary_output_path()
        if params.get("native_codex_temp")
        else None
    )
    if output is not None:
        environment["NATIVE_OUTPUT_FILE"] = str(output)
    try:
        results = []
        for index in range(params.get("native_calls", 1)):
            result = run_native_cli(
                # Exercise one actual native executable, not Windows' venv
                # redirector plus a descendant. The synthetic CLI speaks UTF-8
                # independently of the host console's default encoding.
                [
                    vars(sys)["_base_executable"],
                    "-X",
                    "utf8",
                    "-c",
                    params["native_code"],
                ],
                input=params.get("native_input", str(index)),
                env=environment,
                cwd=params.get("native_launch_cwd"),
                timeout=params.get("native_timeout", 10),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            results.append(result.stdout)
        return "".join(results)
    finally:
        if output is not None and native_cli_directory() is None:
            output.unlink(missing_ok=True)


def _broker_worker(params, result_queue, deadline, native_context=None):
    worker_module.model_completion = _broker_completion
    worker_module._register_local_cli_providers = lambda: None
    worker_module._litellm_completion_worker(
        params, result_queue, deadline, native_context
    )


def _early_deadline_worker(params, result_queue, deadline, native_context=None):
    # Make the worker's real socket expiry win the parent queue-read race.
    _broker_worker(params, result_queue, deadline - 0.5, native_context)


def _broker_client(monkeypatch, method):
    context = multiprocessing.get_context(method)
    monkeypatch.setattr(generation.multiprocessing, "get_context", lambda: context)
    monkeypatch.setattr(generation, "_litellm_completion_worker", _broker_worker)
    client = LiteLLMClient(LiteLLMConfig(model="openai/gpt-4o"))
    monkeypatch.setattr(client, "_run_completion", _run_isolated_completion)
    return client


def _permit(monkeypatch):
    semaphore = threading.BoundedSemaphore(1)
    released = threading.Event()
    release = semaphore.release

    def note_release():
        release()
        released.set()

    monkeypatch.setattr(semaphore, "release", note_release)
    monkeypatch.setattr(admission, "_provider_key", lambda _: "native-cli-test")
    monkeypatch.setattr(admission, "_get_semaphore", lambda _: semaphore)
    return semaphore, released


def _capture_brokers(monkeypatch):
    import subprocess

    brokers = []
    popen = subprocess.Popen

    def capture(*args, **kwargs):
        process = popen(*args, **kwargs)
        brokers.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", capture)
    return brokers


@pytest.mark.parametrize("method", ["spawn", "fork"])
def test_broker_preserves_large_output_input_and_parent_identity(monkeypatch, method):

    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{method} is not supported on this platform")
    client = _broker_client(monkeypatch, method)
    processes = _capture_brokers(monkeypatch)
    _, released = _permit(monkeypatch)
    text = "input-λ" * 10000
    code = "import os,sys,json;print(json.dumps({'parent':os.getppid(),'input':sys.stdin.read(),'output':'x'*200000}))"
    with admission.provider_slot("openai/gpt-4o"):
        response = client._completion_with_hard_timeout(
            {"model": "openai/gpt-4o", "native_code": code, "native_input": text}, 30
        )
    payload = json.loads(response)
    assert released.wait(5)
    assert payload == {
        "parent": processes[0].pid,
        "input": text,
        "output": "x" * 200000,
    }
    assert payload["parent"] != os.getpid()
    assert released.wait(5)
    assert len(processes) == 1 and processes[0].returncode == 0


def test_broker_serial_requests_do_not_reuse_a_previous_reply(monkeypatch):
    client = _broker_client(monkeypatch, "spawn")
    response = client._completion_with_hard_timeout(
        {
            "model": "openai/gpt-4o",
            "native_code": "import sys;print(sys.stdin.read())",
            "native_calls": 3,
        },
        30,
    )
    assert response == "0\n1\n2\n"


def test_native_shorter_cap_preserves_timeout_error_and_reaps_child(monkeypatch):
    from reflexio.server.llm.litellm_client import LiteLLMClientError

    client = _broker_client(monkeypatch, "spawn")
    processes = _capture_brokers(monkeypatch)
    _, released = _permit(monkeypatch)
    with (
        admission.provider_slot("openai/gpt-4o"),
        pytest.raises(LiteLLMClientError) as caught,
    ):
        client._completion_with_hard_timeout(
            {
                "model": "openai/gpt-4o",
                "native_code": "import time;time.sleep(5)",
                "native_timeout": 0.1,
            },
            30,
        )
    assert caught.value.upstream_error_type == "TimeoutExpired"
    assert released.wait(5)
    assert len(processes) == 1 and processes[0].returncode is not None


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="Controlled startup race uses a fast forked worker",
)
@pytest.mark.parametrize("interrupt_after_start", [False, True])
def test_inflight_native_startup_keeps_capacity_after_caller_finishes(
    monkeypatch, interrupt_after_start
):
    client = _broker_client(monkeypatch, "fork")
    processes = _capture_brokers(monkeypatch)
    semaphore, released = _permit(monkeypatch)
    native_started, return_handle = threading.Event(), threading.Event()
    import subprocess

    popen = subprocess.Popen

    def delayed_handle(*args, **kwargs):
        process = popen(*args, **kwargs)
        native_started.set()
        assert return_handle.wait(5), "Test did not release launch owner startup"
        return process

    monkeypatch.setattr(subprocess, "Popen", delayed_handle)
    if interrupt_after_start:
        start = threading.Thread.start

        def interrupted_start(thread):
            start(thread)
            if thread.name == "reflexio-native-cli":
                assert native_started.wait(3)
                raise KeyboardInterrupt("Synthetic interruption after thread startup")

        monkeypatch.setattr(threading.Thread, "start", interrupted_start)
    try:
        expected = KeyboardInterrupt if interrupt_after_start else Exception
        with admission.provider_slot("openai/gpt-4o"), pytest.raises(expected):
            client._completion_with_hard_timeout(
                {"model": "openai/gpt-4o", "native_code": "import time;time.sleep(5)"},
                1,
            )
        assert native_started.is_set()
        assert not released.is_set(), "Worker exit released an unretired native process"
        assert not semaphore.acquire(blocking=False)
    finally:
        return_handle.set()
    assert released.wait(5)
    assert len(processes) == 1 and processes[0].returncode is not None


def test_native_thread_start_failure_releases_admission(monkeypatch):
    client = _broker_client(monkeypatch, "spawn")
    processes = _capture_brokers(monkeypatch)
    _, released = _permit(monkeypatch)
    start = threading.Thread.start

    def fail_native_start(thread):
        if thread.name == "reflexio-native-cli":
            raise RuntimeError("Synthetic native-thread start failure")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_native_start)
    with (
        admission.provider_slot("openai/gpt-4o"),
        pytest.raises(RuntimeError, match="native-thread start failure"),
    ):
        client._completion_with_hard_timeout(
            {"model": "openai/gpt-4o", "native_code": "print('must not start')"}, 30
        )
    assert released.wait(5)
    assert processes == []


def test_worker_death_does_not_abandon_its_running_cli(monkeypatch):
    client = _broker_client(monkeypatch, "spawn")
    processes = _capture_brokers(monkeypatch)
    _, released = _permit(monkeypatch)
    code = "import os,signal,time;os.kill(int(os.environ['SDK_WORKER_PID']),signal.SIGTERM);time.sleep(5)"
    with (
        admission.provider_slot("openai/gpt-4o"),
        pytest.raises(Exception, match="exited without returning"),
    ):
        client._completion_with_hard_timeout(
            {"model": "openai/gpt-4o", "native_code": code, "native_timeout": 0.5}, 30
        )
    assert released.wait(5)
    assert len(processes) == 1 and processes[0].returncode is not None


def test_worker_environment_and_cwd_are_preserved(monkeypatch, tmp_path):

    monkeypatch.setenv("NATIVE_PARENT_MARKER", "must not leak into empty child env")
    client = _broker_client(monkeypatch, "spawn")
    response = client._completion_with_hard_timeout(
        {
            "model": "openai/gpt-4o",
            "native_code": "import os,json;print(json.dumps([os.getcwd(),os.environ.get('NATIVE_PARENT_MARKER')]))",
            "native_cwd": str(tmp_path),
            "native_env": {},
        },
        30,
    )
    assert json.loads(response) == [str(tmp_path), None]


def _fault_owner_script(monkeypatch, tmp_path, mode):
    from reflexio.server.llm import _native_cli

    real_script = _native_cli._NATIVE_OWNER_SCRIPT
    script = tmp_path / "fault-owner.py"
    script.write_text(
        "import os,pickle,runpy,subprocess,sys,time\n"
        "from pathlib import Path\n"
        f"api=runpy.run_path({str(real_script)!r})\n"
        "directory,counter,deadline=sys.argv[1],int(sys.argv[2]),float(sys.argv[3])\n"
        + (
            "os._exit(3)\n"
            if mode == "crash"
            else "api['_publish'](Path(directory)/f'retired-{counter}.pickle',(counter+1,'error',RuntimeError('foreign')))\n"
            if mode == "foreign"
            else "with (Path(directory)/f'request-{counter}.pickle').open('rb') as f: environment=pickle.load(f)['kwargs']['env']\n"
            "marker=Path(environment['TEST_REAP_MARKER']); release=Path(environment['TEST_REAP_RELEASE']); wait=subprocess.Popen.wait\n"
            "def controlled_wait(process,*args,**kwargs):\n"
            " if kwargs.get('timeout') is None:\n"
            "  if environment.get('TEST_REAP_FAIL'):\n"
            "   wait(process,*args,**kwargs); marker.write_text('real native exit confirmed by test'); raise OSError('Synthetic loss of native exit evidence')\n"
            "  marker.touch(); end=time.monotonic()+25\n"
            "  while not release.exists() and time.monotonic()<end:time.sleep(.01)\n"
            " return wait(process,*args,**kwargs)\n"
            "subprocess.Popen.wait=controlled_wait\n"
            "api['native_cli_main'](directory,counter,deadline)\n"
        )
    )
    monkeypatch.setattr(_native_cli, "_NATIVE_OWNER_SCRIPT", script)


@pytest.mark.parametrize("native_protocol", ["codex", "opencode"])
def test_codex_scratch_and_permit_survive_until_native_reaping(
    monkeypatch, tmp_path, native_protocol
):
    from reflexio.server.llm._litellm_types import LLMHardTimeoutError

    method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    client = _broker_client(monkeypatch, method)
    _, released = _permit(monkeypatch)
    monkeypatch.setattr(
        generation, "_litellm_completion_worker", _early_deadline_worker
    )
    _fault_owner_script(monkeypatch, tmp_path, "reap")
    reaping, allow_reap = tmp_path / "reaping", tmp_path / "allow-reap"
    record = tmp_path / "codex-path"
    output_source = (
        "Path.cwd()/'native-output'"
        if native_protocol == "opencode"
        else "Path(os.environ['NATIVE_OUTPUT_FILE'])"
    )
    code = (
        "import os,time;from pathlib import Path;"
        f"p={output_source};p.write_text('native output');"
        f"Path({str(record)!r}).write_text(str(p));time.sleep(30)"
    )
    environment = {
        **os.environ,
        "TEST_REAP_MARKER": str(reaping),
        "TEST_REAP_RELEASE": str(allow_reap),
    }
    if native_protocol == "opencode":
        hook = tmp_path / "native-hooks"
        hook.mkdir()
        (hook / "sitecustomize.py").write_text(
            "import sys,os\nif sys.argv[0] == 'run':\n"
            " if '--help' in sys.argv: print('  --model\\n  --agent\\n  --format\\n  --title\\n  --standalone',flush=True);os._exit(0)\n"
            + f" exec({code!r})\n",
            encoding="utf-8",
        )
        environment["PYTHONPATH"] = (
            str(hook) + os.pathsep + environment.get("PYTHONPATH", "")
        )
    try:
        with (
            admission.provider_slot("openai/gpt-4o"),
            pytest.raises(LLMHardTimeoutError, match="hard timeout"),
        ):
            client._completion_with_hard_timeout(
                {
                    "model": "openai/gpt-4o",
                    "native_code": code,
                    "native_timeout": 1,
                    "native_codex_temp": native_protocol == "codex",
                    "native_opencode": native_protocol == "opencode",
                    "native_env": environment,
                },
                3 if method == "fork" else 15,
            )
        assert reaping.exists()
        output = Path(record.read_text())
        assert output.read_text() == "native output"
        assert not released.is_set()
    finally:
        allow_reap.touch()
    assert released.wait(10)
    end = time.monotonic() + 5
    while output.parent.exists() and time.monotonic() < end:
        time.sleep(0.01)
    assert not output.parent.exists()


@pytest.mark.integration
@pytest.mark.parametrize("contract", ["modern", "released_legacy"])
def test_real_native_opencode_dispatch_and_owner_in_fresh_interpreter(
    tmp_path, monkeypatch, contract
):
    """Also collected by Windows diagnostics: actual native exe, no batch shell."""
    monkeypatch.setenv("BRAINTRUST_API_KEY", "private-parent-telemetry-canary")
    monkeypatch.setenv("PRIVATE_PARENT_CANARY", "parent-only")
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "TMPDIR",
            "TMP",
            "TEMP",
            "SystemRoot",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PATHEXT",
            "LANG",
            "LC_ALL",
        )
        if key in os.environ
    }
    home = tmp_path / "home"
    home.mkdir()
    empty = home / "empty.env"
    empty.touch()
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        APPDATA=str(home / "appdata"),
        LOCALAPPDATA=str(home / "localappdata"),
        REFLEXIO_ENV_FILE=str(empty),
        PYTHON_DOTENV_DISABLED="1",
        PYTHONNOUSERSITE="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[3]),
        LITELLM_LOCAL_MODEL_COST_MAP="true",
        OPENAI_API_KEY="sk-test-not-real",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    result = subprocess.run(  # noqa: S603 — owned interpreter/test script, no installed provider CLI.
        [
            sys.executable,
            str(Path(__file__).resolve()),
            str(tmp_path),
            contract,
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
    assert "OWNED_NATIVE_OPENCODE_OK" in result.stdout


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="Controlled unknown-owner GC test uses a fast forked SDK worker",
)
@pytest.mark.parametrize("foreign_receipt", [False, True])
def test_unexpected_launch_owner_exit_retains_admission_and_scratch(
    monkeypatch, tmp_path, foreign_receipt
):
    import gc
    import weakref

    client = _broker_client(monkeypatch, "fork")
    semaphore, released = _permit(monkeypatch)
    owner_refs = []
    run_finished = threading.Event()
    owner_class = generation.NativeCLIOwner
    run = owner_class._execute

    def capture_owner(deadline):
        owner = owner_class(deadline)
        owner_refs.append(weakref.ref(owner))
        return owner

    def note_run_finished(owner, counter, task):
        try:
            return run(owner, counter, task)
        finally:
            run_finished.set()

    monkeypatch.setattr(generation, "NativeCLIOwner", capture_owner)
    monkeypatch.setattr(owner_class, "_execute", note_run_finished)
    _fault_owner_script(
        monkeypatch, tmp_path, "foreign" if foreign_receipt else "crash"
    )
    owner = None
    try:
        with admission.provider_slot("openai/gpt-4o"), pytest.raises(TimeoutError):
            client._completion_with_hard_timeout(
                {
                    "model": "openai/gpt-4o",
                    "native_code": "raise AssertionError('must not launch')",
                },
                1,
            )
        assert run_finished.wait(10)
        gc.collect()
        owner = owner_refs[0]()
        assert owner is not None, "Unresolved launch owner was garbage collected"
        assert Path(owner.context.directory).is_dir()
        assert not released.is_set()
        assert not semaphore.acquire(blocking=False)
        task = next(iter(owner._tasks.values()))
        assert task.process.returncode == (0 if foreign_receipt else 3)
    finally:
        if owner is not None:
            for counter, task in list(owner._tasks.items()):
                # This exact synthetic target never launches a native process.
                task.exit_confirmed = True
                owner._finish(counter, task)
    assert released.wait(5)
    assert owner is not None
    end = time.monotonic() + 5
    while Path(owner.context.directory).exists() and time.monotonic() < end:
        time.sleep(0.01)
    assert not Path(owner.context.directory).exists()


def test_delegated_no_input_uses_null_stdin(monkeypatch):
    client = _broker_client(monkeypatch, "spawn")
    response = client._completion_with_hard_timeout(
        {
            "model": "openai/gpt-4o",
            "native_code": "import sys;print(repr(sys.stdin.read()))",
            "native_input": None,
        },
        30,
    )
    assert response == "''\n"


def test_real_response_socket_expiry_is_a_typed_hard_timeout(monkeypatch, tmp_path):
    import queue
    import socket

    from reflexio.server.llm import _native_cli
    from reflexio.server.llm._litellm_types import LLMHardTimeoutError

    monkeypatch.setattr(_native_cli, "_worker_context", None)
    sender, receiver = socket.socketpair()
    try:
        _native_cli.native_cli_worker(
            _native_cli.NativeCLIContext(str(tmp_path), receiver),
            queue.SimpleQueue(),
            time.monotonic() + 0.5,
        )
        with pytest.raises(LLMHardTimeoutError, match="hard timeout"):
            _native_cli.run_native_cli(
                [vars(sys)["_base_executable"], "-c", "print('never launched')"],
                timeout=10,
                capture_output=True,
                text=True,
                check=False,
            )
    finally:
        sender.close()
        receiver.close()


def _hold_unrelated_worker(params, result_queue, deadline, native_context):
    release = Path(params["release"])
    while not release.exists() and time.monotonic() < deadline:
        time.sleep(0.01)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="Regression requires a second forked SDK worker",
)
def test_concurrent_worker_cannot_inherit_native_stdin_writer(monkeypatch, tmp_path):
    from reflexio.server.llm import _native_cli

    other_context = multiprocessing.get_context("fork")
    client = _broker_client(monkeypatch, "fork")
    created = tmp_path / "native-ready"
    consume = tmp_path / "consume-input"
    release_other = tmp_path / "release-other-worker"
    text = "payload-λ" * 300000  # Exceeds native pipe capacity before reads begin.
    code = (
        "import sys,time;from pathlib import Path;"
        f"Path({str(created)!r}).touch();"
        f"release=Path({str(consume)!r});end=time.monotonic()+15\n"
        "while not release.exists() and time.monotonic()<end:time.sleep(.01)\n"
        "print(len(sys.stdin.read()))"
    )
    results = []

    def complete():
        try:
            results.append(
                client._completion_with_hard_timeout(
                    {
                        "model": "openai/gpt-4o",
                        "native_code": code,
                        "native_input": text,
                        "native_timeout": 20,
                    },
                    25,
                )
            )
        except BaseException as exc:
            results.append(exc)

    call = threading.Thread(target=complete)
    other_owner = _native_cli.NativeCLIOwner(time.monotonic() + 25)
    other = result_queue = None
    try:
        call.start()
        end = time.monotonic() + 10
        while not created.exists() and time.monotonic() < end:
            time.sleep(0.01)
        assert created.exists(), repr(results)
        other, result_queue = other_owner.create_worker(
            other_context,
            _hold_unrelated_worker,
            {"release": str(release_other)},
        )
        other.start()
        other_owner.worker_started()
        consume.touch()
        call.join(3)
        assert not call.is_alive(), "Unrelated SDK worker kept native stdin open"
        assert results == [f"{len(text)}\n"]
        assert other.is_alive(), "Regression did not overlap the two workers"
    finally:
        consume.touch()
        release_other.touch()
        call.join(25)
        if other is not None:
            other.join(5)
            if other.is_alive():
                other.terminate()
                other.join(5)
            other.close()
        if result_queue is not None:
            result_queue.close()
        other_owner.close()
        other_owner.worker_exited()


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="Controlled reaping-evidence failure uses a fast SDK worker",
)
def test_unknown_native_exit_keeps_launch_owner_alive(monkeypatch, tmp_path):
    import weakref

    client = _broker_client(monkeypatch, "fork")
    semaphore, released = _permit(monkeypatch)
    owner_refs = []
    owner_class = generation.NativeCLIOwner
    run_finished = threading.Event()
    run = owner_class._execute

    def capture_owner(deadline):
        owner = owner_class(deadline)
        owner_refs.append(weakref.ref(owner))
        return owner

    def note_finished(owner, counter, task):
        try:
            return run(owner, counter, task)
        finally:
            run_finished.set()

    monkeypatch.setattr(generation, "NativeCLIOwner", capture_owner)
    monkeypatch.setattr(owner_class, "_execute", note_finished)
    _fault_owner_script(monkeypatch, tmp_path, "reap")
    marker = tmp_path / "native-really-reaped"
    owner = None
    try:
        with admission.provider_slot("openai/gpt-4o"), pytest.raises(TimeoutError):
            client._completion_with_hard_timeout(
                {
                    "model": "openai/gpt-4o",
                    "native_code": "import time;time.sleep(30)",
                    "native_timeout": 1,
                    "native_env": {
                        **os.environ,
                        "TEST_REAP_MARKER": str(marker),
                        "TEST_REAP_RELEASE": str(tmp_path / "unused-release"),
                        "TEST_REAP_FAIL": "1",
                    },
                },
                3,
            )
        owner = owner_refs[0]()
        assert marker.exists(), "Synthetic failure did not establish safe teardown"
        task = next(iter(owner._tasks.values()))
        assert task.process.poll() is None, "Owner abandoned unconfirmed native exit"
        assert not (Path(owner.context.directory) / "retired-1.pickle").exists()
        assert not released.is_set()
        assert not semaphore.acquire(blocking=False)
    finally:
        if owner is not None and marker.exists():
            for counter, task in list(owner._tasks.items()):
                # Our synthetic target confirmed the real child exited before
                # raising. Only that evidence permits terminating this test owner.
                task.process.terminate()
                assert run_finished.wait(10)
                task.exit_confirmed = True
                owner._finish(counter, task)
    assert released.wait(5)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="Compatibility contract exercises inherited programmatic SDK hooks",
)
def test_native_owner_preserves_programmatic_sdk_state_and_local_schema(monkeypatch):
    import litellm
    from pydantic import BaseModel

    from reflexio.server.llm._native_cli import run_native_cli

    class LocalSchema(BaseModel):
        answer: str

    handler = object()
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [{"provider": "programmatic", "custom_handler": handler}],
    )
    monkeypatch.setattr(litellm, "callbacks", ["inherited-observability"])
    context = multiprocessing.get_context("fork")
    monkeypatch.setattr(generation.multiprocessing, "get_context", lambda: context)
    captured = "local provider hook"

    def completion(params):
        assert params["response_format"] is LocalSchema
        assert litellm.custom_provider_map[0]["custom_handler"] is handler
        assert litellm.callbacks == ["inherited-observability"]
        result = run_native_cli(
            [vars(sys)["_base_executable"], "-c", "print('native result')"],
            input="",
            timeout=20,
            text=True,
            capture_output=True,
            check=False,
        )
        return {"hook": captured, "native": result.stdout}

    monkeypatch.setattr(worker_module, "model_completion", completion)
    client = LiteLLMClient(LiteLLMConfig(model="openai/gpt-4o"))
    monkeypatch.setattr(client, "_run_completion", _run_isolated_completion)
    result = client._completion_with_hard_timeout(
        {"model": "programmatic/example", "response_format": LocalSchema}, 25
    )
    assert result == {"hook": captured, "native": "native result\n"}


@pytest.mark.skipif(os.name == "nt", reason="POSIX live fork worker regression")
def test_cancellation_marker_failure_still_retires_live_sdk_worker(monkeypatch):
    from reflexio.server.llm import _native_cli as native

    context = multiprocessing.get_context("fork")
    processes = []
    retired = []
    real_factory = context.Process

    def factory(*args, **kwargs):
        process = real_factory(*args, **kwargs)
        original_close = process.close

        def close():
            retired.append((process.is_alive(), process.exitcode))
            original_close()

        process.close = close
        processes.append(process)
        return process

    monkeypatch.setattr(context, "Process", factory)
    monkeypatch.setattr(generation.multiprocessing, "get_context", lambda: context)

    def blocked_worker(*_args):
        time.sleep(10)

    monkeypatch.setattr(generation, "_litellm_completion_worker", blocked_worker)
    real_touch = Path.touch

    def fail_marker(path, *args, **kwargs):
        if path.name == "cancelled":
            raise OSError("synthetic disk failure")
        return real_touch(path, *args, **kwargs)

    monkeypatch.setattr(Path, "touch", fail_marker)
    client = LiteLLMClient(LiteLLMConfig(model="openai/gpt-4o"))
    monkeypatch.setattr(client, "_run_completion", _run_isolated_completion)
    owners = set(native._live_owners)
    try:
        with pytest.raises(Exception, match="hard timeout|timed out"):
            client._completion_with_hard_timeout({"model": "openai/gpt-4o"}, 0.2)
        deadline = time.monotonic() + 3
        while not native._live_owners.issubset(owners) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert retired and all(
            not alive and code is not None for alive, code in retired
        )
        assert native._live_owners.issubset(owners)
    finally:
        for process in processes:
            try:
                if process.is_alive():
                    process.kill()
                    process.join()
            except ValueError:
                pass  # Retirement already closed this owned handle.


@pytest.mark.parametrize("invalid_field", ["argv", "env", "cwd"])
def test_invalid_native_launch_retires_without_holding_capacity(
    monkeypatch, invalid_field
):
    method = "spawn" if os.name == "nt" else "fork"
    client = _broker_client(monkeypatch, method)
    brokers = _capture_brokers(monkeypatch)
    _, released = _permit(monkeypatch)
    params: dict[str, Any] = {
        "model": "openai/gpt-4o",
        "native_code": "print('must not launch')",
    }
    if invalid_field == "argv":
        params["native_code"] += "\x00"
    elif invalid_field == "env":
        params["native_env"] = {"INVALID_NATIVE_TEST": "nul\x00value"}
    else:
        params["native_launch_cwd"] = "nul\x00directory"
    with (
        admission.provider_slot("openai/gpt-4o"),
        pytest.raises(Exception, match="embedded null byte"),
    ):
        # A harness backstop only; a cold spawn worker alone can use ~5 s.
        client._completion_with_hard_timeout(params, 30)
    assert released.wait(3), "Rejected input retained provider admission"
    # The worker rejects it before dispatch: no launch owner is ever started.
    assert brokers == []


@pytest.mark.parametrize("invalid_field", ["argv", "env", "cwd"])
def test_launch_owner_rejects_invalid_strings_before_popen(
    monkeypatch, tmp_path, invalid_field
):
    """The owner keeps its own check for a request that bypassed the worker."""
    from reflexio.server.llm import _native_cli_process as process_module

    def never_launch(*_args, **_kwargs):
        raise AssertionError("invalid launch reached Popen")

    monkeypatch.setattr(process_module.subprocess, "Popen", never_launch)
    kwargs: dict[str, Any] = {"timeout": 5, "env": {}, "cwd": str(tmp_path)}
    argv = [sys.executable, "-c", "pass"]
    if invalid_field == "argv":
        argv[-1] += "\x00"
    elif invalid_field == "env":
        kwargs["env"] = {"INVALID_NATIVE_TEST": "nul\x00value"}
    else:
        kwargs["cwd"] = "nul\x00directory"
    execution = process_module._NativeExecution()
    request = {"argv": argv, "kwargs": kwargs, "deadline": time.monotonic() + 5}
    with pytest.raises(ValueError, match="embedded null byte"):
        process_module._run(request, tmp_path, execution)
    assert execution.exit_confirmed and execution.process is None


@pytest.mark.skipif(os.name == "nt", reason="Windows encodes lone surrogates")
def test_launch_owner_rejects_unencodable_strings_before_popen(monkeypatch, tmp_path):
    """Popen's encoding failure must not happen after ownership turns uncertain."""
    from reflexio.server.llm import _native_cli_process as process_module

    def never_launch(*_args, **_kwargs):
        raise AssertionError("unencodable launch reached Popen")

    monkeypatch.setattr(process_module.subprocess, "Popen", never_launch)
    execution = process_module._NativeExecution()
    request = {
        "argv": [sys.executable, "-c", "pass", "lone\ud800surrogate"],
        "kwargs": {"timeout": 5, "env": {}, "cwd": str(tmp_path)},
        "deadline": time.monotonic() + 5,
    }
    with pytest.raises(UnicodeEncodeError):
        process_module._run(request, tmp_path, execution)
    assert execution.exit_confirmed and execution.process is None


def test_launch_string_check_does_not_depend_on_filesystem_encoding(monkeypatch):
    """A worker in an ASCII locale must still pass text its owner can encode."""
    from reflexio.server.llm import _native_cli_process as process_module

    def ascii_only(value):
        return os.fspath(value).encode("ascii")

    monkeypatch.setattr(process_module.os, "fsencode", ascii_only)
    process_module.reject_invalid_launch_strings(
        ["cli", "café"], "répertoire", {"PROMPT": "naïve"}
    )
    with pytest.raises(ValueError, match="embedded null byte"):
        process_module.reject_invalid_launch_strings([b"cli\x00"])


class NativeProbeAnswer(BaseModel):
    answer: str


def _physical_probe(root: Path, contract: str):
    """A fresh interpreter avoids paid-provider mocks; the owned CLI is Python itself."""
    import litellm

    from reflexio.server.llm._litellm_types import ToolCallingChatResponse
    from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
    from reflexio.server.llm.providers import _opencode_cli as native
    from reflexio.server.llm.providers import native_cli_provider as provider

    assert (
        "BRAINTRUST_API_KEY" not in os.environ
        and "PRIVATE_PARENT_CANARY" not in os.environ
    )
    executable = str(Path(getattr(sys, "_base_executable", sys.executable)).resolve())
    hooks = root / "native hooks"
    hooks.mkdir()
    record = root / "native-calls.jsonl"
    response_file = root / "response.txt"
    # Captured from the digest-verified official 1.19.6 binary: successful help
    # is on stderr, and its model variant is a separate --variant argument.
    help_text = (
        "  --model\n  --agent\n  --format\n  --title\n  --standalone"
        if contract == "modern"
        else (
            Path(__file__).parents[2] / "fixtures/opencode_v1_19_6_run_help.txt"
        ).read_text()
    )
    help_stream = "sys.stdout" if contract == "modern" else "sys.stderr"
    (hooks / "sitecustomize.py").write_text(
        "import sys,os,json,time\nfrom pathlib import Path\n"
        "if Path(sys.argv[0]).name == 'exec':\n"
        " data={'pid':os.getpid(),'ppid':os.getppid(),'argv':sys.argv,'stdin':sys.stdin.read()}\n"
        f" with Path({str(record)!r}).open('a',encoding='utf-8') as out: out.write(json.dumps(data)+'\\n')\n"
        " time.sleep(float(os.environ.get('NATIVE_TEST_SLEEP','0')))\n"
        " Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text('native codex λ',encoding='utf-8')\n"
        " os._exit(0)\n"
        "if Path(sys.argv[0]).name == 'run':\n"
        f" if '--help' in sys.argv: print({help_text!r},file={help_stream},flush=True);os._exit(0)\n"
        " data={'pid':os.getpid(),'ppid':os.getppid(),'argv':sys.argv,'cwd':os.getcwd(),'stdin':sys.stdin.read()}\n"
        " data['config']=json.loads((Path.cwd()/'.opencode'/'opencode.json').read_text(encoding='utf-8'))\n"
        " data['env']={key:os.environ.get(key) for key in ('PWD','OPENCODE_PURE','CLAUDE_SMART_HOST','CLAUDE_SMART_INTERNAL','CLAUDE_CODE_ENTRYPOINT')}\n"
        f" with Path({str(record)!r}).open('a',encoding='utf-8') as out: out.write(json.dumps(data)+'\\n')\n"
        " time.sleep(float(os.environ.get('NATIVE_TEST_SLEEP','0')))\n"
        f" print(Path({str(response_file)!r}).read_text(encoding='utf-8'),flush=True)\n"
        " os._exit(0)\n",
        encoding="utf-8",
    )
    os.environ.update(
        CLAUDE_SMART_HOST="opencode",
        REFLEXIO_NATIVE_CLI_MODEL="local-cli/opencode/owned/model#low",
        CLAUDE_SMART_CLI_PATH=executable,
        PYTHONPATH=str(hooks) + os.pathsep + str(Path(__file__).resolve().parents[3]),
        PYTHONNOUSERSITE="1",
        PYTHONIOENCODING="utf-8",
    )
    os.environ.pop("CLAUDE_SMART_CLI_TIMEOUT", None)
    provider.register_native_provider()
    response_file.write_text(
        '{"type":"text","part":{"type":"text","text":"native λ"}}', encoding="utf-8"
    )
    pids = []
    popen = subprocess.Popen

    def observed(*args, **kwargs):
        child = popen(*args, **kwargs)
        pids.append(child.pid)
        return child

    subprocess.Popen = observed
    try:
        output = litellm.completion(
            model=os.environ["REFLEXIO_NATIVE_CLI_MODEL"],
            messages=[{"role": "user", "content": "synthetic private λ"}],
            timeout=2.5,
            num_retries=0,
        )
        assert isinstance(output, litellm.ModelResponse)
        assert output.choices[0].message.content == "native λ"
        entry = json.loads(record.read_text().splitlines()[-1])
        assert entry["pid"] in pids and entry["ppid"] == os.getpid(), (
            "Native executable is not immediate child"
        )
        assert entry["argv"][1:5] == [
            "--format",
            "json",
            "--agent",
            "claude-smart-extractor",
        ]
        if contract == "modern":
            assert entry["argv"][-1] == "--model=owned/model#low"
            assert "--standalone" in entry["argv"]
        else:
            assert entry["argv"][-2:] == ["--model=owned/model", "--variant=low"]
            assert "--standalone" not in entry["argv"]
        assert "synthetic private λ" in entry[
            "stdin"
        ] and "synthetic private λ" not in repr(entry["argv"])
        assert (
            entry["config"]["agent"]["claude-smart-extractor"]["permission"] == "deny"
        )
        assert entry["env"]["PWD"] == entry["cwd"]
        assert (
            entry["env"]["CLAUDE_SMART_INTERNAL"] == "1"
            and entry["env"]["OPENCODE_PURE"] == "1"
        )
        assert not Path(entry["cwd"]).exists()
        os.environ["REFLEXIO_NATIVE_CLI_MODEL"] = "local-cli/opencode"
        handler = provider.NativeCLILLM(cli_path=executable)
        handler.completion(
            model=os.environ["REFLEXIO_NATIVE_CLI_MODEL"],
            messages=[{"role": "user", "content": "default synthetic"}],
            timeout=1,
        )
        default_argv = json.loads(record.read_text().splitlines()[-1])["argv"]
        assert not any(arg.startswith(("--model", "--variant")) for arg in default_argv)

        client = LiteLLMClient(
            LiteLLMConfig(
                model="local-cli/opencode",
                max_tokens=32,
                timeout=20,
                fallback_models=[],
            )
        )

        def local_only(params, *_args):
            assert params["model"].startswith("local-cli/") and not params.get(
                "api_base"
            ), "Unowned route"

        response_file.write_text(
            json.dumps({"type": "text", "text": '{"answer":"ok"}'}), encoding="utf-8"
        )
        import multiprocessing

        multiprocessing.set_start_method("spawn", force=True)
        answer = client.generate_chat_response(
            [{"role": "user", "content": "structured synthetic"}],
            response_format=NativeProbeAnswer,
            provider_request_guard=local_only,
        )
        assert isinstance(answer, NativeProbeAnswer)
        assert answer.answer == "ok"
        delegated = json.loads(record.read_text().splitlines()[-1])
        assert delegated["ppid"] in pids and delegated["ppid"] != os.getpid(), (
            "Native owner was bypassed"
        )
        end = time.monotonic() + 5
        while Path(delegated["cwd"]).exists() and time.monotonic() < end:
            time.sleep(0.02)
        assert not Path(delegated["cwd"]).exists()
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "finish_test",
                    "description": "Synthetic finish",
                    "parameters": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    },
                },
            }
        ]
        response_file.write_text(
            json.dumps(
                {
                    "type": "text",
                    "text": json.dumps(
                        {"tool": "finish_test", "args": {"answer": "ok"}}
                    ),
                }
            ),
            encoding="utf-8",
        )
        output = client.generate_chat_response_with_provenance(
            [{"role": "user", "content": "tool synthetic"}],
            tools=tools,
            provider_request_guard=local_only,
        )
        assert isinstance(output.value, ToolCallingChatResponse)
        assert output.value.tool_calls is not None
        assert output.value.tool_calls[0].function.name == "finish_test"
        assert (
            output.provenance.model_name is None and output.provenance.provider is None
        )
        if os.name == "nt":
            shim = root / "opencode.cmd"
            shim.write_text("@exit /b 99\n")
            with pytest.raises(native.OpenCodeCLIError, match="requires an .exe"):
                native.run_opencode(
                    cli_path=str(shim),
                    system_prompt="",
                    dialogue="",
                    model=None,
                    deadline=time.monotonic() + 1,
                )
        os.environ["NATIVE_TEST_SLEEP"] = "30"
        started = time.monotonic()
        with pytest.raises(provider.ClaudeCodeCLIError, match="timed out"):
            handler.completion(
                model=os.environ["REFLEXIO_NATIVE_CLI_MODEL"],
                messages=[{"role": "user", "content": "timeout synthetic"}],
                timeout=0.3,
            )
        assert time.monotonic() - started < 2
        last = json.loads(record.read_text().splitlines()[-1])
        assert not Path(last["cwd"]).exists()
        # Actual executable records its own process, so this also rejects a
        # Windows venv redirector/launcher standing between owner and CLI.
        if os.name != "nt":
            with pytest.raises(ProcessLookupError):
                os.kill(last["pid"], 0)
        # Same real LiteLLM/provider path and executable owner, with no user CLI.
        # Codex must preserve the plugin bridge's explicit model selection.
        os.environ.pop("NATIVE_TEST_SLEEP")
        os.environ["CLAUDE_SMART_HOST"] = "codex"
        for selected in (None, "", " \t", " opaque/model#variant "):
            physical_model = selected.strip() if selected and selected.strip() else None
            reference = "local-cli/codex" + (
                f"/{physical_model}" if physical_model else ""
            )
            os.environ["REFLEXIO_NATIVE_CLI_MODEL"] = reference
            output = litellm.completion(
                model=reference,
                messages=[{"role": "user", "content": "codex private synthetic λ"}],
                timeout=2.5,
                num_retries=0,
            )
            assert isinstance(output, litellm.ModelResponse)
            assert output.choices[0].message.content == "native codex λ"
            entry = json.loads(record.read_text().splitlines()[-1])
            assert entry["pid"] in pids and entry["ppid"] == os.getpid()
            assert entry["argv"][0] == "exec" and entry["argv"][-1] == "-"
            assert entry["argv"][entry["argv"].index("--sandbox") + 1] == "read-only"
            if selected and selected.strip():
                assert (
                    entry["argv"][entry["argv"].index("--model") + 1]
                    == selected.strip()
                )
            else:
                assert "--model" not in entry["argv"]
            assert "codex private synthetic λ" in entry["stdin"]
            assert "codex private synthetic λ" not in repr(entry["argv"])
            assert "not-a-physical-model" not in repr(entry["argv"])
            assert not Path(
                entry["argv"][entry["argv"].index("--output-last-message") + 1]
            ).exists()
            assert output._hidden_params.get("reflexio_served_model") is None
            assert output._hidden_params.get("reflexio_served_provider") is None
        # The caller's shorter allowance must stop actual Codex, rather than
        # the provider cap. Both clocks are bounded in this regression.
        os.environ["CLAUDE_SMART_CLI_TIMEOUT"] = "3"
        os.environ["NATIVE_TEST_SLEEP"] = "30"
        started = time.monotonic()
        with pytest.raises(provider.ClaudeCodeCLIError, match="timed out"):
            provider.NativeCLILLM(cli_path=executable).completion(
                model=os.environ["REFLEXIO_NATIVE_CLI_MODEL"],
                messages=[{"role": "user", "content": "bounded codex"}],
                timeout=0.3,
            )
        assert time.monotonic() - started < 2
        entry = json.loads(record.read_text().splitlines()[-1])
        assert entry["pid"] in pids
        assert not Path(
            entry["argv"][entry["argv"].index("--output-last-message") + 1]
        ).exists()
        if os.name != "nt":
            with pytest.raises(ProcessLookupError):
                os.kill(entry["pid"], 0)
    finally:
        subprocess.Popen = popen
    print("OWNED_NATIVE_OPENCODE_OK")


if __name__ == "__main__":
    _physical_probe(Path(sys.argv[1]), sys.argv[2])


# Invariant: no completion worker or its children outlive the launching process.
# A launcher that dies mid-call (crash, OOM kill, SIGKILL) cannot run its
# hard-timeout cleanup, so its completion worker, the native launch owner, the
# CLI and everything that CLI started must stop on their own, and nothing may
# keep sending the call's data to a provider. Collected by Windows diagnostics.
_PARENT_DEATH_STOP_BOUND_SECONDS = 10.0


class _FakeProvider:
    """Record every request; ask API-key clients to retry immediately."""

    def __init__(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.arrivals: list[tuple[float, str, int | None]] = []
        self.lock = threading.Lock()
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server hook name
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                parts = self.path.strip("/").split("/")
                role = parts[0]
                pid = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
                with provider.lock:
                    provider.arrivals.append((time.monotonic(), role, pid))
                if role == "sdk":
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

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def senders(self) -> tuple[set[str], set[int]]:
        with self.lock:
            return (
                {role for _, role, _ in self.arrivals},
                {pid for _, _, pid in self.arrivals if pid is not None},
            )

    def arrivals_after(self, moment: float) -> list[tuple[float, str, int | None]]:
        with self.lock:
            return [arrival for arrival in self.arrivals if arrival[0] > moment]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _start_launcher(mode: str, url: str, log: Path) -> subprocess.Popen[bytes]:
    repo_root = Path(__file__).resolve().parents[3]
    with log.open("wb") as output:
        return subprocess.Popen(  # noqa: S603 - this test's own launching process
            [
                sys.executable,
                "-c",
                "from tests.server.llm._parent_death_helpers import main; main()",
                mode,
                url,
            ],
            cwd=repo_root,
            env={
                **os.environ,
                "PYTHONPATH": str(repo_root),
                "PYTHON_DOTENV_DISABLED": "1",
                "LITELLM_LOCAL_MODEL_COST_MAP": "true",
                "NO_PROXY": "127.0.0.1",
                "no_proxy": "127.0.0.1",
            },
            stdout=output,
            stderr=subprocess.STDOUT,
        )


def _stopped(process: Any) -> bool:
    import psutil

    try:
        return process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@pytest.mark.integration
@pytest.mark.parametrize(
    ("mode", "role"),
    [("detached", "grandchild"), ("worker-child-retired", "workerchild")],
    ids=["cli-helper-redirected-output", "provider-child-of-timed-out-worker"],
)
def test_call_processes_stop_when_the_call_retires(tmp_path, mode, role):
    """A finished or timed-out call leaves nothing running that it started.

    A CLI helper that redirected its output does not hold the CLI's pipes,
    and a child that provider code started outlives its killed worker.
    """
    import psutil

    provider = _FakeProvider()
    log = tmp_path / "launcher.log"
    parent = _start_launcher(mode, provider.url, log)
    helpers: list[psutil.Process] = []
    try:
        # The call completes while its launcher stays alive, so only the
        # call's retirement (not launcher loss) can stop its processes.
        end = time.monotonic() + 60
        while b"CALL RETIRED" not in log.read_bytes() and time.monotonic() < end:
            assert parent.poll() is None, log.read_text(errors="replace")[-3000:]
            time.sleep(0.05)
        assert b"CALL RETIRED" in log.read_bytes(), "The call never finished"
        done_at = time.monotonic()
        for pid in provider.senders()[1]:
            with contextlib.suppress(psutil.NoSuchProcess):
                helpers.append(psutil.Process(pid))
        assert provider.senders()[0] == {role}, "The call's child never sent"
        while not all(_stopped(helper) for helper in helpers) and (
            time.monotonic() < done_at + _PARENT_DEATH_STOP_BOUND_SECONDS
        ):
            time.sleep(0.05)
        assert all(_stopped(helper) for helper in helpers), "Helper outlived its call"
        stopped_at = time.monotonic()
        time.sleep(1.0)
        assert provider.arrivals_after(stopped_at) == []
        assert parent.poll() is None, "The launcher exited before the checks"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=10)
        for helper in helpers:
            with contextlib.suppress(psutil.NoSuchProcess):
                helper.kill()
        provider.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("mode", "roles"),
    [
        ("sdk", {"sdk"}),
        ("cli", {"cli", "grandchild"}),
        ("wrapper", {"grandchild"}),
        ("worker-child", {"workerchild"}),
    ],
    ids=[
        "api-key-provider",
        "host-cli-with-descendant",
        "host-cli-exited-first",
        "provider-started-child",
    ],
)
def test_completion_tree_stops_when_launching_process_is_killed(tmp_path, mode, roles):
    import psutil

    stopped = _stopped
    provider = _FakeProvider()
    log = tmp_path / "launcher.log"
    tracked: dict[int, psutil.Process] = {}

    def track(pid: int) -> None:
        if pid not in tracked:
            with contextlib.suppress(psutil.NoSuchProcess):
                tracked[pid] = psutil.Process(pid)

    parent = _start_launcher(mode, provider.url, log)
    try:
        end = time.monotonic() + 60
        while True:
            seen, pids = provider.senders()
            for pid in pids:
                track(pid)
            with contextlib.suppress(psutil.NoSuchProcess):
                for child in psutil.Process(parent.pid).children(recursive=True):
                    track(child.pid)
            if roles <= seen or time.monotonic() >= end:
                break
            assert parent.poll() is None, log.read_text(errors="replace")[-3000:]
            time.sleep(0.05)
        assert roles <= seen, "The call never reached the provider"
        assert tracked, "The completion did not run in a worker subprocess"

        parent.kill()  # SIGKILL on POSIX, TerminateProcess on Windows.
        parent.wait(timeout=10)
        killed_at = time.monotonic()
        while (
            not all(stopped(process) for process in tracked.values())
            and time.monotonic() < killed_at + _PARENT_DEATH_STOP_BOUND_SECONDS
        ):
            time.sleep(0.05)
        survivors = [pid for pid, process in tracked.items() if not stopped(process)]
        assert not survivors, f"Outlived the launching process: {survivors}"
        stopped_at = time.monotonic()
        time.sleep(1.0)
        assert provider.arrivals_after(stopped_at) == []
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=10)
        for process in tracked.values():
            with contextlib.suppress(psutil.NoSuchProcess):
                process.kill()
        provider.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX reparenting check")
def test_watch_stops_when_launcher_died_before_it_started():
    """A forked sibling can hold the pipe open; the launcher PID still decides."""
    from reflexio.server.llm._native_cli_process import stop_with_parent

    def never_signalled(timeout: float | None) -> bool:
        # Like a pipe whose writer a sibling still holds: wait, see nothing.
        time.sleep(timeout or 0.05)
        return False

    # Decided on the caller's thread before returning, so no work can start.
    stopped_on: list[threading.Thread] = []

    def stop() -> None:
        stopped_on.append(threading.current_thread())

    stop_with_parent(never_signalled, stop, launcher=os.getppid() + 1)
    assert stopped_on == [threading.current_thread()], "A reparented child ran on"

    stopped_on.clear()
    stop_with_parent(lambda _timeout: True, stop)
    assert stopped_on == [threading.current_thread()], "A closed pipe did not stop"

    alive = threading.Event()
    stop_with_parent(never_signalled, alive.set, launcher=os.getppid())
    assert not alive.wait(0.5), "A child of a live launcher was stopped"
