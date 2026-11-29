from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import psutil
import pytest
from fastapi import status

import reflexio.server.operation_limiter as operation_limiter_module
from reflexio.server.operation_limiter import (
    available_memory_for_optional_work,
    limiter_http_exception,
    operation_limit,
    publish_hardware_capacity_snapshot,
    reset_operation_limiters_for_tests,
)
from reflexio.server.tracing import configure_tracer
from reflexio.server.usage_metrics import UsageEvent, configure_usage_event_recorder


@pytest.fixture(autouse=True)
def _reset_limiters_and_metrics():
    reset_operation_limiters_for_tests()
    configure_tracer(None)
    configure_usage_event_recorder(None)
    yield
    reset_operation_limiters_for_tests()
    configure_tracer(None)
    configure_usage_event_recorder(None)


class _RecordingSpan:
    def __init__(self) -> None:
        self.data: dict[str, object] = {}

    def set_data(self, key: str, value: object) -> None:
        self.data[key] = value


class _RecordingTracer:
    def __init__(self) -> None:
        self.started: list[tuple[str, dict[str, object]]] = []
        self.spans: list[_RecordingSpan] = []

    @contextmanager
    def span(self, name: str, **data: object):
        span = _RecordingSpan()
        self.started.append((name, data))
        self.spans.append(span)
        yield span


def test_operation_limiter_records_success_and_timeout(monkeypatch):
    monkeypatch.setenv("REFLEXIO_SEARCH_CONCURRENCY_LIMIT", "1")
    events: list[UsageEvent] = []
    configure_usage_event_recorder(events.append)
    ready = threading.Event()
    release = threading.Event()

    def _hold_limit() -> None:
        with operation_limit("org_1", "search", timeout_seconds=0.1):
            ready.set()
            release.wait(timeout=5)

    holder = threading.Thread(target=_hold_limit)
    holder.start()
    try:
        assert ready.wait(timeout=5)
        with (
            pytest.raises(TimeoutError),
            operation_limit("org_1", "search", timeout_seconds=0.01),
        ):
            pass
    finally:
        release.set()
        holder.join(timeout=5)

    event_names = [event.event_name for event in events]
    assert "limiter_acquired" in event_names
    assert "limiter_acquire_timeout" in event_names
    timeout_event = next(e for e in events if e.event_name == "limiter_acquire_timeout")
    assert timeout_event.event_category == "limiter"
    assert timeout_event.pipeline == "search"
    assert timeout_event.metadata["operation"] == "search"


def test_operation_limiter_emits_acquire_span(monkeypatch):
    monkeypatch.setenv("REFLEXIO_SEARCH_CONCURRENCY_LIMIT", "3")
    tracer = _RecordingTracer()
    configure_tracer(tracer)

    with operation_limit("org_1", "search", timeout_seconds=0.1):
        pass

    assert tracer.started == [
        (
            "search.operation_limit.acquire",
            {"limit": 3, "waiting": 1, "wait_forever": False},
        )
    ]
    assert tracer.spans[0].data["acquired"] is True
    assert isinstance(tracer.spans[0].data["wait_ms"], int)


def test_operation_limiter_wait_forever_queues_until_slot_available(monkeypatch):
    monkeypatch.setenv("REFLEXIO_PUBLISH_CONCURRENCY_LIMIT", "1")
    events: list[UsageEvent] = []
    configure_usage_event_recorder(events.append)
    ready = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def _hold_limit() -> None:
        with operation_limit("org_1", "publish", timeout_seconds=0.1):
            ready.set()
            release.wait(timeout=5)

    def _wait_for_limit() -> None:
        with operation_limit("org_1", "publish", wait_forever=True):
            finished.set()

    holder = threading.Thread(target=_hold_limit)
    waiter = threading.Thread(target=_wait_for_limit)
    holder.start()
    try:
        assert ready.wait(timeout=5)
        waiter.start()
        assert not finished.wait(timeout=0.05)
    finally:
        release.set()
        holder.join(timeout=5)
        waiter.join(timeout=5)

    assert finished.is_set()
    assert [event.event_name for event in events].count("limiter_acquired") == 2
    assert all(
        event.metadata["active"] == 1
        for event in events
        if event.event_name == "limiter_acquired"
    )


def test_operation_limiter_can_suppress_publish_timeout_log(monkeypatch, caplog):
    monkeypatch.setenv("REFLEXIO_PUBLISH_CONCURRENCY_LIMIT", "1")
    events: list[UsageEvent] = []
    configure_usage_event_recorder(events.append)
    ready = threading.Event()
    release = threading.Event()

    def _hold_limit() -> None:
        with operation_limit("org_1", "publish", timeout_seconds=0.1):
            ready.set()
            release.wait(timeout=5)

    holder = threading.Thread(target=_hold_limit)
    holder.start()
    try:
        assert ready.wait(timeout=5)
        with (
            caplog.at_level(
                logging.WARNING, logger="reflexio.server.operation_limiter"
            ),
            pytest.raises(TimeoutError),
            operation_limit(
                "org_1",
                "publish",
                timeout_seconds=0.01,
                log_timeout=False,
            ),
        ):
            pass
    finally:
        release.set()
        holder.join(timeout=5)

    assert "publish_limiter_timeout" not in caplog.text
    assert any(event.event_name == "limiter_acquire_timeout" for event in events)


def test_publish_hardware_capacity_snapshot_reports_hardware_guidance(monkeypatch):
    monkeypatch.setenv("REFLEXIO_PUBLISH_CONCURRENCY_LIMIT", "7")
    monkeypatch.setattr(operation_limiter_module.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(operation_limiter_module, "_cgroup_cpu_count", lambda: None)
    monkeypatch.setattr(
        operation_limiter_module, "_cgroup_memory_limit_bytes", lambda: None
    )
    monkeypatch.setattr(
        operation_limiter_module, "_cgroup_memory_current_bytes", lambda: None
    )
    monkeypatch.setattr(
        operation_limiter_module, "_cgroup_memory_headroom_bytes", lambda: None
    )
    monkeypatch.setattr(operation_limiter_module, "_cgroup_pids_limit", lambda: None)
    monkeypatch.setattr(operation_limiter_module, "_cgroup_pids_current", lambda: None)
    monkeypatch.setattr(
        operation_limiter_module, "_process_os_thread_count", lambda: 10
    )
    monkeypatch.setattr(operation_limiter_module, "_resource_limit_nproc", lambda: 100)
    monkeypatch.setattr(operation_limiter_module, "_linux_threads_max", lambda: 1000)
    monkeypatch.setattr(operation_limiter_module, "_available_memory_bytes", lambda: 42)
    monkeypatch.setattr(
        operation_limiter_module,
        "_anyio_threadpool_stats",
        lambda: {
            "anyio_threadpool_total": 40,
            "anyio_threadpool_borrowed": 3,
            "anyio_threadpool_waiting": 2,
        },
    )

    snapshot = publish_hardware_capacity_snapshot()

    assert snapshot["configured_publish_limit"] == 7
    assert snapshot["estimated_threads_per_publish"] == 3
    assert snapshot["hardware_guidance_publish_limit"] == 30
    assert snapshot["effective_cpu_count"] == 64
    assert snapshot["logical_cpu_count"] == 64
    assert snapshot["cgroup_cpu_count"] is None
    assert snapshot["process_os_threads"] == 10
    assert snapshot["rlimit_nproc_soft"] == 100
    assert snapshot["linux_threads_max"] == 1000
    assert snapshot["cgroup_pids_limit"] is None
    assert snapshot["cgroup_pids_current"] is None
    assert snapshot["cgroup_memory_limit_bytes"] is None
    assert snapshot["cgroup_memory_current_bytes"] is None
    assert snapshot["available_memory_bytes"] == 42
    assert snapshot["anyio_threadpool_total"] == 40
    assert snapshot["anyio_threadpool_borrowed"] == 3
    assert snapshot["anyio_threadpool_waiting"] == 2


def test_publish_hardware_capacity_snapshot_prefers_cgroup_v2(monkeypatch, tmp_path):
    (tmp_path / "cpu.max").write_text("200000 100000")
    (tmp_path / "memory.max").write_text("1000")
    (tmp_path / "memory.current").write_text("600")
    (tmp_path / "pids.max").write_text("20")
    (tmp_path / "pids.current").write_text("5")
    monkeypatch.setattr(operation_limiter_module, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(
        operation_limiter_module, "_PROC_SELF_CGROUP", tmp_path / "missing"
    )
    monkeypatch.setattr(operation_limiter_module.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(
        operation_limiter_module, "_process_os_thread_count", lambda: 10
    )
    monkeypatch.setattr(operation_limiter_module, "_resource_limit_nproc", lambda: 100)
    monkeypatch.setattr(operation_limiter_module, "_linux_threads_max", lambda: 1000)
    monkeypatch.setattr(
        operation_limiter_module,
        "_anyio_threadpool_stats",
        lambda: {
            "anyio_threadpool_total": 40,
            "anyio_threadpool_borrowed": 3,
            "anyio_threadpool_waiting": 2,
        },
    )

    snapshot = publish_hardware_capacity_snapshot()

    assert snapshot["effective_cpu_count"] == 2.0
    assert snapshot["cgroup_cpu_count"] == 2.0
    assert snapshot["cgroup_pids_limit"] == 20
    assert snapshot["cgroup_pids_current"] == 5
    assert snapshot["cgroup_memory_limit_bytes"] == 1000
    assert snapshot["cgroup_memory_current_bytes"] == 600
    assert snapshot["available_memory_bytes"] == 400
    assert snapshot["hardware_guidance_publish_limit"] == 4


def test_optional_memory_uses_tightest_visible_scope_and_host(monkeypatch, tmp_path):
    membership = tmp_path / "membership"
    membership.write_text("0::/container/worker\n")
    container = tmp_path / "container"
    worker = container / "worker"
    worker.mkdir(parents=True)
    monkeypatch.setattr(operation_limiter_module, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(operation_limiter_module, "_PROC_SELF_CGROUP", membership)
    host_available = [128]
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=host_available[0])
    )

    (tmp_path / "memory.max").write_text("max")
    (tmp_path / "memory.current").write_text("500")
    (container / "memory.max").write_text("256")
    (container / "memory.current").write_text("255")
    (worker / "memory.max").write_text("128")
    (worker / "memory.current").write_text("110")
    assert available_memory_for_optional_work() == 1
    assert publish_hardware_capacity_snapshot()["available_memory_bytes"] == 1

    (container / "memory.stat").write_text("active_file 80\ninactive_file 64\n")
    (worker / "memory.stat").write_text("inactive_file 10\n")
    assert available_memory_for_optional_work() == 28
    (container / "memory.stat").write_text("inactive_file invalid\n")
    assert available_memory_for_optional_work() == 1

    (container / "memory.current").write_text("250")
    host_available[0] = 4
    assert available_memory_for_optional_work() == 4
    (worker / "memory.current").unlink()
    assert available_memory_for_optional_work() == 0


def test_descriptor_pressure_distinguishes_refusal_from_missing_telemetry(monkeypatch):
    import errno

    resource = pytest.importorskip("resource")
    monkeypatch.setattr(resource, "getrlimit", lambda _resource: (100, 100))

    def denied(_process):
        raise psutil.AccessDenied()

    monkeypatch.setattr(psutil.Process, "num_fds", denied, raising=False)
    assert operation_limiter_module.available_file_descriptors() is None
    assert operation_limiter_module.available_file_descriptors(for_retention=True) == 0

    def exhausted(_process):
        raise OSError(errno.EMFILE, "descriptor audit could not open its directory")

    monkeypatch.setattr(psutil.Process, "num_fds", exhausted)
    assert operation_limiter_module.available_file_descriptors() == 0


def test_publish_hardware_capacity_snapshot_reads_cgroup_v1(monkeypatch, tmp_path):
    (tmp_path / "self.cgroup").write_text(
        """2:cpu,cpuacct:/ecs/task
3:memory:/ecs/task
4:pids:/ecs/task"""
    )
    cpu_dir = tmp_path / "cpu" / "ecs" / "task"
    memory_dir = tmp_path / "memory" / "ecs" / "task"
    pids_dir = tmp_path / "pids" / "ecs" / "task"
    cpu_dir.mkdir(parents=True)
    memory_dir.mkdir(parents=True)
    pids_dir.mkdir(parents=True)
    (cpu_dir / "cpu.cfs_quota_us").write_text("150000")
    (cpu_dir / "cpu.cfs_period_us").write_text("100000")
    (memory_dir / "memory.limit_in_bytes").write_text("1000")
    (memory_dir / "memory.usage_in_bytes").write_text("250")
    (pids_dir / "pids.max").write_text("13")
    (pids_dir / "pids.current").write_text("4")
    monkeypatch.setattr(operation_limiter_module, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(
        operation_limiter_module, "_PROC_SELF_CGROUP", tmp_path / "self.cgroup"
    )
    monkeypatch.setattr(operation_limiter_module.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(
        operation_limiter_module, "_process_os_thread_count", lambda: 10
    )
    monkeypatch.setattr(operation_limiter_module, "_resource_limit_nproc", lambda: 100)
    monkeypatch.setattr(operation_limiter_module, "_linux_threads_max", lambda: 1000)
    monkeypatch.setattr(
        operation_limiter_module,
        "_anyio_threadpool_stats",
        lambda: {
            "anyio_threadpool_total": 40,
            "anyio_threadpool_borrowed": 3,
            "anyio_threadpool_waiting": 2,
        },
    )

    snapshot = publish_hardware_capacity_snapshot()

    assert snapshot["effective_cpu_count"] == 1.5
    assert snapshot["cgroup_cpu_count"] == 1.5
    assert snapshot["cgroup_pids_limit"] == 13
    assert snapshot["cgroup_pids_current"] == 4
    assert snapshot["cgroup_memory_limit_bytes"] == 1000
    assert snapshot["cgroup_memory_current_bytes"] == 250
    assert snapshot["available_memory_bytes"] == 750
    assert snapshot["hardware_guidance_publish_limit"] == 3


def test_publish_limiter_timeout_logs_hardware_pressure(monkeypatch, caplog):
    monkeypatch.setenv("REFLEXIO_PUBLISH_CONCURRENCY_LIMIT", "1")
    monkeypatch.setattr(
        operation_limiter_module,
        "publish_hardware_capacity_snapshot",
        lambda: {"hardware_guidance_publish_limit": 10},
    )
    ready = threading.Event()
    release = threading.Event()

    def _hold_limit() -> None:
        with operation_limit("org_1", "publish", timeout_seconds=0.1):
            ready.set()
            release.wait(timeout=5)

    holder = threading.Thread(target=_hold_limit)
    holder.start()
    try:
        assert ready.wait(timeout=5)
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(TimeoutError),
            operation_limit("org_1", "publish", timeout_seconds=0.01),
        ):
            pass
    finally:
        release.set()
        holder.join(timeout=5)

    assert "publish_limiter_timeout org_id=org_1 limit=1 active=1" in caplog.text
    assert "hardware_guidance_publish_limit" in caplog.text


def test_limiter_http_exception_maps_search_to_429():
    exc = limiter_http_exception("search")

    assert exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
    assert exc.headers is None


def test_search_limiter_wait_uses_remaining_http_deadline(monkeypatch):
    import time

    from reflexio.server import search_runtime
    from reflexio.server.routes._common import _run_limited_api

    monkeypatch.setenv("REFLEXIO_SEARCH_CONCURRENCY_LIMIT", "1")
    state = operation_limiter_module._state_for("deadline-org", "search")
    state.semaphore.acquire()
    scope = search_runtime.SearchScope(deadline=time.monotonic() + 0.03)
    token = search_runtime._scope.set(scope)
    called = []
    start = time.monotonic()
    try:
        with pytest.raises(search_runtime.SearchDeadlineError):
            _run_limited_api("deadline-org", "search", lambda: called.append(True))
        assert time.monotonic() - start < 0.5
        assert not called
        assert state.waiting == 0
    finally:
        search_runtime._scope.reset(token)
        state.semaphore.release()


def test_search_limiter_expiry_after_acquire_releases_without_retrieval(monkeypatch):
    import time

    from reflexio.server import search_runtime
    from reflexio.server.routes._common import _run_limited_api

    scope = search_runtime.SearchScope(deadline=time.monotonic() + 10)
    state = operation_limiter_module._state_for("deadline-org", "search")
    real_acquire = state.semaphore.acquire

    def expire_after_acquire(*args, **kwargs):
        acquired = real_acquire(*args, **kwargs)
        scope.cancel("timeout")
        return acquired

    monkeypatch.setattr(state.semaphore, "acquire", expire_after_acquire)
    token = search_runtime._scope.set(scope)
    called = []
    try:
        with pytest.raises(search_runtime.SearchDeadlineError):
            _run_limited_api("deadline-org", "search", lambda: called.append(True))
        assert not called
        assert state.active == state.waiting == 0
        assert real_acquire(blocking=False)
        state.semaphore.release()
    finally:
        search_runtime._scope.reset(token)


@pytest.mark.parametrize("retired_value", ["0", "999", "invalid"])
def test_retired_publish_timeout_cannot_change_legacy_wait(monkeypatch, retired_value):
    monkeypatch.setenv("REFLEXIO_PUBLISH_CONCURRENCY_TIMEOUT_SECONDS", retired_value)
    assert operation_limiter_module._timeout_for("publish") == 5.0
    assert "publish_timeout_seconds" not in publish_hardware_capacity_snapshot()


@pytest.mark.parametrize("retired_value", ["0", "999", "invalid"])
def test_retired_aggregation_timeout_cannot_change_admission(
    monkeypatch, retired_value
):
    monkeypatch.setenv(
        "REFLEXIO_AGGREGATION_CONCURRENCY_TIMEOUT_SECONDS", retired_value
    )
    with operation_limiter_module.try_aggregation_capacity("retired-clock") as admitted:
        assert admitted
        with operation_limiter_module.try_aggregation_capacity("retired-clock") as busy:
            assert not busy
        refusal = operation_limiter_module.limiter_http_exception("aggregation")
        assert refusal.status_code == 503
        assert refusal.headers is None


def test_aggregation_admission_is_nonblocking_and_never_registers_waiters(monkeypatch):
    state = operation_limiter_module._state_for("queue-free", "aggregation")
    semaphore = MagicMock()
    semaphore.acquire.side_effect = [True, False]
    monkeypatch.setattr(state, "semaphore", semaphore)
    with operation_limiter_module.try_aggregation_capacity("queue-free") as admitted:
        assert admitted
        with operation_limiter_module.try_aggregation_capacity("queue-free") as busy:
            assert busy is False
            assert state.active == 1 and state.waiting == 0
        semaphore.release.assert_not_called()
    assert semaphore.acquire.call_args_list == [
        call(blocking=False),
        call(blocking=False),
    ]
    semaphore.release.assert_called_once_with()
    assert state.active == state.waiting == 0


def test_aggregation_capacity_is_released_when_execution_raises():
    with (
        pytest.raises(TimeoutError, match="provider"),
        operation_limiter_module.try_aggregation_capacity("failed") as admitted,
    ):
        assert admitted
        raise TimeoutError("provider")
    with operation_limiter_module.try_aggregation_capacity("failed") as admitted:
        assert admitted
