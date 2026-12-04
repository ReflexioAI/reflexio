"""Completion callers and live isolated workers share one provider permit."""

import multiprocessing
import os
import pickle
import queue
import socket
import subprocess
import sys
import threading
import time
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reflexio.server.llm import _litellm_text_generation as generation
from reflexio.server.llm import _provider_concurrency as admission
from reflexio.server.llm import call_deadline
from reflexio.server.llm._litellm_text_generation import _run_isolated_completion
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig


def test_embedded_worker_exits_when_listener_dies_with_unread_result(tmp_path):
    script = tmp_path / "listener.py"
    script.write_text(
        dedent("""
            import multiprocessing
            import socket
            import sys

            from reflexio.server.llm._embedded_completion import watch_embedded_listener

            def finish_with_large_result(port, result):
                watch_embedded_listener()
                # Keep the probe open through multiprocessing's queue-feeder
                # shutdown, where flushing requires the listener to read.
                global probe
                probe = socket.create_connection(("127.0.0.1", port), timeout=10)
                result.put(b"x" * (4 * 1024 * 1024))
                probe.sendall(b"queued")

            if __name__ == "__main__":
                spawn = multiprocessing.get_context("spawn")
                result = spawn.Queue()
                worker = spawn.Process(
                    target=finish_with_large_result,
                    args=(int(sys.argv[1]), result),
                )
                worker.start()
                sys.stdin.read()
        """),
        encoding="utf-8",
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        probe.listen()
        probe.settimeout(30)
        with subprocess.Popen(  # noqa: S603 - execute this test’s own script
            [sys.executable, str(script), str(probe.getsockname()[1])],
            stdin=subprocess.PIPE,
        ) as listener:
            try:
                connection, _ = probe.accept()
                with connection:
                    connection.settimeout(10)
                    with connection.makefile("rb") as stream:
                        assert stream.read(6) == b"queued"
                        listener.kill()
                        listener.wait(timeout=10)
                        assert stream.read(1) == b""
            finally:
                if listener.poll() is None:
                    listener.kill()
                listener.wait(timeout=10)


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("native_catalog", [False, True])
def test_embedded_completion_installs_accepted_model_and_tracing(
    tmp_path, monkeypatch, private, native_catalog
):
    from litellm.litellm_core_utils import fallback_generalizations as generalizations
    from litellm.litellm_core_utils import get_model_cost_map as catalog

    from reflexio.server.llm import _embedded_completion as embedded
    from reflexio.server.llm import _litellm_subprocess as process

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "false")
    monkeypatch.setenv("BRAINTRUST_API_KEY", "synthetic")
    monkeypatch.setattr(process.litellm, "callbacks", [])
    monkeypatch.setattr(
        process.litellm, "model_cost", {"openai/gpt-4o": {"max_input_tokens": 1}}
    )
    monkeypatch.setattr(embedded, "watch_embedded_listener", lambda: None)
    adopt_model_cost_map = Mock(
        side_effect=lambda snapshot: setattr(process.litellm, "model_cost", snapshot)
    )
    monkeypatch.setattr(catalog, "adopt_model_cost_map", adopt_model_cost_map)
    transfer = Mock()
    catalog_inputs = Mock()

    class NativeRejected:
        pass

    if native_catalog:
        native = Mock()
        native.bundled.return_value = transfer
        monkeypatch.setattr(catalog, "NativeModelCostMap", native, raising=False)
        monkeypatch.setattr(catalog, "NativeRejected", NativeRejected, raising=False)
        monkeypatch.setattr(catalog, "model_cost_inputs", catalog_inputs, raising=False)
    else:
        monkeypatch.delattr(catalog, "NativeModelCostMap", raising=False)
    snapshot_loaded = Mock()
    monkeypatch.setattr(
        catalog.GetModelCostMap,
        "_snapshot_loaded_catalog",
        snapshot_loaded,
        raising=False,
    )
    install_rules = Mock()
    monkeypatch.setattr(generalizations, "set_fallback_generalizations", install_rules)

    params = {"model": "openai/gpt-4o", "reflexio_private_provider_io": private}
    snapshot = {"gpt-4o": {"litellm_provider": "openai", "max_input_tokens": 123}}
    loaded = {"gpt-4o": {"litellm_provider": "openai", "max_input_tokens": 321}}
    rules = [{"pattern": "^local-rule-", "model_info": {"litellm_provider": "openai"}}]
    monkeypatch.setattr(process.litellm, "models_by_provider", {})
    monkeypatch.setattr(process.litellm, "open_ai_chat_completion_models", {"gpt-4o"})
    memberships = {"open_ai_chat_completion_models": set()}
    providers = {"anthropic": {"gpt-4o"}}
    result_queue = object()
    expected_deadline = time.monotonic() + 5
    caller, worker = socket.socketpair()
    with caller, worker:

        def verify_dispatch(request, result, deadline, native_context):
            assert request == params
            assert result is result_queue and deadline == expected_deadline
            assert native_context.directory == str(tmp_path)
            assert native_context.response_socket is worker
            assert native_context.supervised
            assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "false"
            assert process.litellm.callbacks == ([] if private else ["braintrust"])
            assert "openai/gpt-4o" not in process.litellm.model_cost
            assert "gpt-4o" not in process.litellm.open_ai_chat_completion_models
            assert process.litellm.models_by_provider == providers

        monkeypatch.setattr(process, "_litellm_completion_worker", verify_dispatch)
        payload = pickle.dumps(
            (params, loaded, snapshot, rules, memberships, providers)
        )
        caller.sendall(len(payload).to_bytes(8, "big") + payload)
        embedded.run_embedded_completion(
            str(tmp_path), result_queue, expected_deadline, worker, True
        )
    adopt_model_cost_map.assert_called_once_with(snapshot)
    if native_catalog:
        native.bundled.assert_called_once_with(min_model_count=0, max_shrink_ratio=0.0)
        transfer.install.assert_called_once()
        catalog_inputs.restore.assert_called_once_with(transfer.snapshot.return_value)
        snapshot_loaded.assert_not_called()
    else:
        snapshot_loaded.assert_called_once_with(loaded)
        transfer.install.assert_not_called()
    install_rules.assert_called_once_with(rules)


def test_embedded_input_expiry_reports_hard_timeout(monkeypatch, tmp_path):
    from reflexio.server.llm import _embedded_completion as embedded
    from reflexio.server.llm._litellm_types import LLMHardTimeoutError

    native = Mock()
    results = queue.SimpleQueue()
    native.create_embedded_worker.return_value = (Mock(), results)
    monkeypatch.setattr(generation, "_embedded_completion_workers", True)
    monkeypatch.setattr(generation, "NativeCLIOwner", Mock(return_value=native))
    monkeypatch.setattr(generation, "start_completion_worker", Mock())
    monkeypatch.setattr(generation, "retire_completion_worker", Mock())
    monkeypatch.setattr(embedded, "watch_embedded_listener", Mock())
    monkeypatch.setattr(embedded, "capture_embedded_call", Mock(return_value=b"input"))

    def expire_input(_payload):
        sender, receiver = socket.socketpair()
        with sender, receiver:
            embedded.run_embedded_completion(
                str(tmp_path), results, time.monotonic() - 1, receiver, False
            )

    native.send_embedded_input.side_effect = expire_input
    with pytest.raises(LLMHardTimeoutError, match="input exceeded"):
        _run_isolated_completion({"model": "unused"}, time.monotonic() + 5)


def test_embedded_catalog_capture_handles_lazy_namespace_insert(monkeypatch):
    import litellm

    from reflexio.server.llm import _embedded_completion as embedded

    class LazyMembership(set):
        def copy(self):
            monkeypatch.setattr(litellm, "_new_lazy_attribute", object(), raising=False)
            return super().copy()

    monkeypatch.setattr(
        litellm, "test_only_models", LazyMembership({"test-model"}), raising=False
    )
    payload = embedded.capture_embedded_call(
        {"model": "test-model"}, time.monotonic() + 5
    )
    restored = pickle.loads(payload)  # noqa: S301 — captured test transport
    assert restored[4]["test_only_models"] == {"test-model"}


def test_embedded_catalog_preserves_provider_rows_and_rules(monkeypatch):
    from litellm.litellm_core_utils import fallback_generalizations as generalizations
    from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap

    from reflexio.server.llm._litellm_subprocess import litellm

    model = "gpt-5.4-pro-2026-05-07"
    provider_key = "azure/gpt-5.4-pro"
    live_record = {"litellm_provider": "azure", "max_input_tokens": 123}
    monkeypatch.setattr(litellm, "model_cost", {provider_key: live_record})
    loaded = {provider_key: {**live_record, "max_input_tokens": 321}}
    rules = [{"pattern": "^local-rule-", "model_info": {"litellm_provider": "openai"}}]
    monkeypatch.setattr(GetModelCostMap, "loaded_model_cost_map", lambda: loaded)
    monkeypatch.setattr(
        generalizations, "get_fallback_generalization_rules", lambda: rules
    )
    monkeypatch.setattr(generation, "_embedded_completion_workers", True)
    native = Mock()
    from reflexio.server.llm import _embedded_completion as embedded

    capture = Mock(wraps=embedded.capture_embedded_call)
    monkeypatch.setattr(embedded, "capture_embedded_call", capture)
    native.create_embedded_worker.side_effect = RuntimeError("capture transport")
    monkeypatch.setattr(generation, "NativeCLIOwner", Mock(return_value=native))

    params = {"model": model, "custom_llm_provider": "azure"}
    with pytest.raises(RuntimeError, match="capture transport"):
        _run_isolated_completion(params, time.monotonic() + 5)

    (context,) = native.create_embedded_worker.call_args.args
    payload = capture(params, time.monotonic() + 5)
    assert context.get_start_method() == "spawn"
    restored = pickle.loads(payload)  # noqa: S301 — captured test transport
    assert restored[:4] == (params, loaded, {provider_key: live_record}, rules)
    assert (
        restored[4]["open_ai_chat_completion_models"]
        == litellm.open_ai_chat_completion_models
    )
    assert restored[5] == litellm.models_by_provider
    assert restored[4]["model_list_set"] == litellm.model_list_set


def test_embedded_catalog_retries_across_a_concurrent_publication(monkeypatch):
    from litellm.litellm_core_utils import fallback_generalizations as generalizations
    from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap

    from reflexio.server.llm._embedded_completion import capture_embedded_call
    from reflexio.server.llm._litellm_subprocess import litellm

    before = {"gpt-4o": {"max_input_tokens": 100}}
    after = {"gpt-4o": {"max_input_tokens": 200}}
    initial_rules: list[dict] = []
    updated_rules = [
        {"pattern": "^probe-", "model_info": {"litellm_provider": "openai"}}
    ]
    current = SimpleNamespace(loaded=before, rules=initial_rules)
    capturing_rules = threading.Event()
    updated = threading.Event()
    monkeypatch.setattr(litellm, "model_cost", before)
    monkeypatch.setattr(
        GetModelCostMap, "loaded_model_cost_map", lambda: current.loaded
    )

    def capture_rules():
        if not capturing_rules.is_set():
            capturing_rules.set()
            assert updated.wait(2)
        return current.rules

    monkeypatch.setattr(
        generalizations, "get_fallback_generalization_rules", capture_rules
    )

    def publish():
        if capturing_rules.wait(2):
            current.loaded = after
            litellm.model_cost = after
            current.rules = updated_rules
            updated.set()

    loader = threading.Thread(target=publish)
    loader.start()
    try:
        payload = capture_embedded_call({"model": "gpt-4o"}, time.monotonic() + 5)
    finally:
        loader.join(timeout=3)
    assert not loader.is_alive()
    snapshot = pickle.loads(payload)  # noqa: S301 — captured test transport
    assert snapshot[1:4] == (after, after, updated_rules)


def test_embedded_catalog_capture_respects_the_attempt_deadline(monkeypatch):
    from litellm.litellm_core_utils import fallback_generalizations as generalizations

    from reflexio.server.llm import _embedded_completion as embedded
    from reflexio.server.llm._litellm_types import LLMHardTimeoutError

    clock = iter((0.0, 5.0))
    monkeypatch.setattr(
        embedded,
        "time",
        SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None),
    )
    monkeypatch.setattr(
        generalizations, "get_fallback_generalization_rules", lambda: []
    )
    with pytest.raises(LLMHardTimeoutError, match="capturing its catalog"):
        embedded.capture_embedded_call({"model": "gpt-4o"}, 5.0)


def test_spawn_handshake_carries_only_completion_ownership_handles():
    from reflexio.server.llm._embedded_completion import run_embedded_completion
    from reflexio.server.llm._native_cli import NativeCLIOwner
    from reflexio.server.llm._native_cli_process import run_bound_to_parent

    native = NativeCLIOwner(time.monotonic() + 5)
    context = Mock()
    try:
        native.create_embedded_worker(context)
        process = context.Process.call_args.kwargs
        assert process["target"] is run_bound_to_parent
        assert process["args"] == (
            None,  # A context that is not fork/spawn relies on its sentinel.
            f"{run_embedded_completion.__module__}:run_embedded_completion",
            native.context.directory,
            context.Queue.return_value,
            native.deadline,
            native.context.response_socket,
            native.context.supervised,
        )
    finally:
        native.close()
        native.worker_exited()


def test_embedded_worker_entry_imports_no_provider_sdk():
    """A fresh worker binds to its parent before LiteLLM can fetch a catalog."""
    from reflexio.server.llm._native_cli import NativeCLIOwner

    native = NativeCLIOwner(time.monotonic() + 5)
    context = Mock()
    try:
        native.create_embedded_worker(context)
        process = context.Process.call_args.kwargs
        modules = [process["target"].__module__, process["args"][1].split(":")[0]]
    finally:
        native.close()
        native.worker_exited()
    code = (
        "import importlib, sys\n"
        "for name in sys.argv[1:]: importlib.import_module(name)\n"
        "assert 'litellm' not in sys.modules, 'worker entry imported litellm'\n"
    )
    result = subprocess.run(  # noqa: S603 - fresh interpreter, test-owned code
        [sys.executable, "-c", code, *modules],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.fixture
def provider_permit(monkeypatch):
    semaphore = threading.BoundedSemaphore(1)
    released = threading.Event()
    release = semaphore.release

    def release_and_note():
        release()
        released.set()

    monkeypatch.setattr(semaphore, "release", release_and_note)
    monkeypatch.setattr(admission, "_provider_key", lambda _model: "owned-worker")
    monkeypatch.setattr(admission, "_get_semaphore", lambda _provider: semaphore)
    return released


class LingeringWorker:
    """Even after kill, capacity stays held until the OS reports process exit."""

    def __init__(self, *, fail_start=False):
        self.pid = None
        self.exitcode = None
        self.fail_start = fail_start
        self.killed = threading.Event()
        self.allow_exit = threading.Event()
        self.reaping = threading.Event()
        self.closed = threading.Event()
        self.join_timeouts = []

    def start(self):
        if self.fail_start:
            raise RuntimeError("synthetic start failure")
        self.pid = 123

    def is_alive(self):
        return self.pid is not None and self.exitcode is None

    def terminate(self):
        pass

    def kill(self):
        self.killed.set()

    def join(self, timeout=None):
        self.join_timeouts.append(timeout)
        if timeout is None:
            self.reaping.set()
            assert self.allow_exit.wait(5), "test did not release its owned worker"
            self.exitcode = -9

    def close(self):
        assert not self.is_alive()
        self.closed.set()


@pytest.mark.parametrize("outcome", ["success", "receive-error"])
def test_live_worker_retains_permit_after_caller_finishes(
    monkeypatch, provider_permit, outcome
):
    worker = LingeringWorker()
    result_queue = Mock()
    if outcome == "success":
        result_queue.get.return_value = ("ok", "ready")
    else:
        result_queue.get.side_effect = RuntimeError("synthetic receiver failure")
    context = SimpleNamespace(
        Queue=lambda **_kwargs: result_queue,
        Process=lambda **_kwargs: worker,
    )
    monkeypatch.setattr(generation.multiprocessing, "get_context", lambda: context)
    client = LiteLLMClient(LiteLLMConfig(model="gpt-4o"))
    monkeypatch.setattr(client, "_run_completion", _run_isolated_completion)
    try:
        with admission.provider_slot("gpt-4o"):
            if outcome == "success":
                assert (
                    client._completion_with_hard_timeout({"model": "gpt-4o"}, 30)
                    == "ready"
                )
            else:
                with pytest.raises(RuntimeError, match="synthetic receiver failure"):
                    client._completion_with_hard_timeout({"model": "gpt-4o"}, 30)
        assert worker.killed.is_set()
        assert worker.reaping.wait(2)
        assert not provider_permit.is_set()
        assert not worker.closed.is_set()
        assert not result_queue.close.called
        with (
            pytest.raises(admission.ProviderCapSaturatedError),
            admission.provider_slot("gpt-4o", max_wait=0),
        ):
            pytest.fail("live worker's provider capacity was reused")
    finally:
        worker.allow_exit.set()
    assert provider_permit.wait(2)
    assert worker.closed.is_set()
    assert worker.join_timeouts == [None]
    result_queue.close.assert_called_once()
    result_queue.join_thread.assert_called_once()
    with admission.provider_slot("gpt-4o", max_wait=0):
        pass


def test_start_failure_closes_unstarted_worker_and_queue(monkeypatch, provider_permit):
    worker = LingeringWorker(fail_start=True)
    result_queue = Mock()
    context = SimpleNamespace(
        Queue=lambda **_kwargs: result_queue,
        Process=lambda **_kwargs: worker,
    )
    monkeypatch.setattr(generation.multiprocessing, "get_context", lambda: context)
    client = LiteLLMClient(LiteLLMConfig(model="gpt-4o"))
    monkeypatch.setattr(client, "_run_completion", _run_isolated_completion)
    with (
        pytest.raises(RuntimeError, match="synthetic start failure"),
        admission.provider_slot("gpt-4o"),
    ):
        client._completion_with_hard_timeout({"model": "gpt-4o"}, 30)
    assert provider_permit.is_set()
    assert worker.closed.is_set()
    assert not worker.killed.is_set()
    assert worker.join_timeouts == []
    result_queue.close.assert_called_once()
    result_queue.join_thread.assert_called_once()


def _publish_then_linger(_params, result_queue, _deadline, _native_context=None):
    result_queue.put(("ok", {"pid": os.getpid(), "value": "ready"}))
    time.sleep(10)


def test_rejected_late_public_result_keeps_live_worker_permit(
    monkeypatch, provider_permit
):
    clock = [1000.0]
    monkeypatch.setattr(
        generation,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter),
    )
    monkeypatch.setattr(call_deadline, "monotonic", lambda: clock[0])
    worker = LingeringWorker()
    result_queue = Mock()

    def receive(**_kwargs):
        clock[0] += 0.075
        return "ok", SimpleNamespace(usage=None)

    result_queue.get.side_effect = receive
    context = SimpleNamespace(
        Queue=lambda **_: result_queue, Process=lambda **_: worker
    )
    monkeypatch.setattr(generation.multiprocessing, "get_context", lambda: context)
    client = LiteLLMClient(LiteLLMConfig(model="gpt-4o"))
    monkeypatch.setattr(client, "_run_completion", _run_isolated_completion)
    try:
        with (
            call_deadline.model_deadline(1000.03),
            pytest.raises(generation.LiteLLMClientError, match="attempt deadline"),
        ):
            client.generate_response("synthetic")
        assert worker.reaping.wait(2)
        assert not provider_permit.is_set()
        with (
            pytest.raises(admission.ProviderCapSaturatedError),
            admission.provider_slot("gpt-4o", max_wait=0),
        ):
            pytest.fail("late result freed a still-live worker's capacity")
    finally:
        worker.allow_exit.set()
    assert provider_permit.wait(2)


def test_multiple_retained_owners_release_capacity_only_after_last_exit(
    provider_permit,
):
    with admission.provider_slot("gpt-4o"):
        first = admission.retain_current_provider_slot()
        second = admission.retain_current_provider_slot()
    first()
    assert not provider_permit.is_set()
    with (
        pytest.raises(admission.ProviderCapSaturatedError),
        admission.provider_slot("gpt-4o", max_wait=0),
    ):
        pytest.fail("another owner is still using this permit")
    second()
    assert provider_permit.is_set()


def test_unknown_nested_provider_does_not_retain_enclosing_permit(
    monkeypatch, provider_permit
):
    monkeypatch.setattr(
        admission,
        "_provider_key",
        lambda model: None if model == "unknown" else "owned-worker",
    )
    with admission.provider_slot("gpt-4o"), admission.provider_slot("unknown"):
        release_unknown = admission.retain_current_provider_slot()
    assert provider_permit.is_set()
    # The unknown context's callback must not release or retain the outer slot.
    with admission.provider_slot("gpt-4o", max_wait=0):
        release_unknown()


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="synthetic worker fixture requires fork",
)
def test_actual_lingering_worker_is_reaped_without_blocking_caller(
    monkeypatch, provider_permit
):
    context = multiprocessing.get_context("fork")
    monkeypatch.setattr(generation.multiprocessing, "get_context", lambda: context)
    monkeypatch.setattr(generation, "_litellm_completion_worker", _publish_then_linger)
    client = LiteLLMClient(LiteLLMConfig(model="gpt-4o"))
    monkeypatch.setattr(client, "_run_completion", _run_isolated_completion)
    started = time.monotonic()
    with admission.provider_slot("gpt-4o"):
        result = client._completion_with_hard_timeout({"model": "gpt-4o"}, 30)
    elapsed = time.monotonic() - started
    assert result["value"] == "ready"
    assert provider_permit.wait(3)
    with pytest.raises(ProcessLookupError):
        os.kill(result["pid"], 0)
    assert elapsed < 1.5


class StatusCollectedElsewhereWorker(LingeringWorker):
    """join() returns but another poller consumed the exit status."""

    def join(self, timeout=None):
        self.join_timeouts.append(timeout)
        if timeout is None:
            self.reaping.set()
            assert self.allow_exit.wait(5), "test did not release its owned worker"

    def close(self):
        raise ValueError("Cannot close a process while it is still running.")


def test_reaper_releases_permit_when_exit_status_was_collected_elsewhere(
    monkeypatch, provider_permit
):
    worker = StatusCollectedElsewhereWorker()
    result_queue = Mock()
    result_queue.get.return_value = ("ok", "ready")
    context = SimpleNamespace(
        Queue=lambda **_kwargs: result_queue,
        Process=lambda **_kwargs: worker,
    )
    monkeypatch.setattr(generation.multiprocessing, "get_context", lambda: context)
    thread_errors = []
    monkeypatch.setattr(threading, "excepthook", thread_errors.append)
    client = LiteLLMClient(LiteLLMConfig(model="gpt-4o"))
    monkeypatch.setattr(client, "_run_completion", _run_isolated_completion)
    try:
        with admission.provider_slot("gpt-4o"):
            assert client._completion_with_hard_timeout({"model": "gpt-4o"}, 30) == (
                "ready"
            )
        assert worker.reaping.wait(2)
    finally:
        worker.allow_exit.set()
    assert provider_permit.wait(2)
    result_queue.close.assert_called_once()
    assert thread_errors == []
