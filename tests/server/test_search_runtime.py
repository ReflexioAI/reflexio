"""Search HTTP deadline and ownership regressions (real worker threads)."""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

import pytest
from fastapi import FastAPI, HTTPException

from reflexio.server import search_runtime as runtime
from reflexio.server.tracing import profile_step


async def call(
    app,
    *,
    disconnect=None,
    receive_input=None,
    messages=None,
    path="/api/search",
    method="POST",
    state=None,
):
    messages = [] if messages is None else messages
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": b"", "more_body": False}
        if disconnect is not None:
            await disconnect.wait()
            return {"type": "http.disconnect"}
        return await asyncio.Future()

    async def send(message):
        messages.append(message)

    await app(
        {
            "type": "http",
            "method": method,
            "path": path,
            "root_path": "",
            "headers": [],
            "query_string": b"",
            "scheme": "http",
            "server": ("test", 80),
            "client": ("test", 1),
            "http_version": "1.1",
            "state": {} if state is None else state,
        },
        receive_input or receive,
        send,
    )
    return messages


@pytest.mark.asyncio
async def test_timeout_does_not_release_worker_capacity_or_send_late_success(
    monkeypatch,
):
    app = FastAPI()
    entered, release, ended = threading.Event(), threading.Event(), threading.Event()
    deadline_observed = threading.Event()
    side_effects = []
    wait_for = asyncio.wait_for

    async def expire_after_worker_entry(awaitable, timeout):
        # Coordinate the response-wait deadline with actual worker entry. CI
        # scheduling must not turn this running-worker test into a queued test.
        if getattr(awaitable, "__qualname__", "") == "Event.wait":
            assert await wait_for(asyncio.to_thread(entered.wait, 5), timeout=5)
            state = runtime.current()
            assert state is not None
            state.deadline = time.monotonic()
            timeout = 0
        return await wait_for(awaitable, timeout)

    monkeypatch.setattr(runtime.asyncio, "wait_for", expire_after_worker_entry)

    @app.post("/api/search")
    def search():
        entered.set()
        try:
            release.wait()  # The test always releases this worker in finally.
            runtime.checkpoint()
            side_effects.append("exposure")
            return {"success": True}
        except runtime.SearchDeadlineError:
            deadline_observed.set()
            raise
        finally:
            ended.set()

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=5, capacity=1)
    try:
        messages = await call(middleware)
        assert entered.is_set() and not ended.is_set()
        assert messages[0]["status"] == 504
        assert json.loads(messages[1]["body"])["reason"] == "search_deadline"
        assert len(middleware.tasks) == 1
        rejected = await call(middleware)
        assert rejected[0]["status"] == 503
    finally:
        release.set()
        await asyncio.gather(*middleware.tasks, return_exceptions=True)
    assert ended.is_set()
    assert deadline_observed.is_set()
    assert side_effects == []
    assert len(messages) == 2
    await asyncio.sleep(0)
    assert not middleware.tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 503])
async def test_business_failure_is_preserved_in_metrics(monkeypatch, caplog, status):
    events = []
    monkeypatch.setattr(
        runtime, "record_health", lambda name, *_args, **kw: events.append((name, kw))
    )
    app = FastAPI()

    @app.post("/api/search")
    def search():
        with profile_step("search.embedding"):
            runtime.set_outcome(False)
        if status == 503:
            raise HTTPException(status_code=503, detail="Search storage unavailable")
        return {"success": False}

    messages = await call(runtime.SearchRuntimeMiddleware(app))
    assert messages[0]["status"] == status
    assert (
        "search.requests",
        {"outcome": "application_failure", "status": str(status)},
    ) in events
    timing = next(
        record.message
        for record in caplog.records
        if "event=search_timing " in record.message
    )
    assert json.loads(timing.split("event=search_timing ", 1)[1])["outcome"] == (
        "application_failure"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [403, 500])
@pytest.mark.parametrize("declared_success", [False, True])
async def test_http_error_infers_failure_without_application_failure(
    monkeypatch, status, declared_success
):
    events = []
    monkeypatch.setattr(
        runtime, "record_health", lambda name, *_args, **kw: events.append((name, kw))
    )

    async def app(scope, receive, send):
        if declared_success:
            runtime.set_outcome(True)
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    assert (await call(runtime.SearchRuntimeMiddleware(app)))[0]["status"] == status
    assert (
        "search.requests",
        {"outcome": "http_failure", "status": str(status)},
    ) in events


@pytest.mark.asyncio
async def test_disconnect_stops_followup_work():
    disconnect, started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    effects = []

    async def app(scope, receive, send):
        await receive()
        started.set()
        await release.wait()
        runtime.checkpoint()
        effects.append("late")

    middleware = runtime.SearchRuntimeMiddleware(app)
    request = asyncio.create_task(call(middleware, disconnect=disconnect))
    await started.wait()
    disconnect.set()
    assert await request == []
    release.set()
    await asyncio.gather(*middleware.tasks, return_exceptions=True)
    assert effects == []


def test_nested_timing_uses_union_without_tracing():
    scope = runtime.SearchScope(started=10)
    scope.intervals = [("search.endpoint", 10, 20), ("a", 11, 15), ("b", 12, 16)]
    result = scope.snapshot(20)
    assert result["unattributed_ms"] == 5000
    assert result["phases_ms"] == {"search.endpoint": 10000, "a": 4000, "b": 4000}


def test_retrieval_shape_never_records_query_or_identity():
    scope = runtime.SearchScope()
    token = runtime._scope.set(scope)
    try:
        runtime.record_retrieval_shape(
            query="private user question 中文",
            entity_types={"profiles", "user_playbooks", "unknown"},
            top_k=12,
            has_user_filter=True,
            has_agent_filter=False,
            has_tags_filter=True,
            has_source_filter=False,
            has_time_window=False,
            recency_on=True,
        )
        runtime.record_retrieval_results(
            profiles=2, agent_playbooks=0, user_playbooks=1
        )
        shape = scope.snapshot(time.monotonic())["retrieval_shape"]
    finally:
        runtime._scope.reset(token)
    assert shape == {
        "entity_types": ["profiles", "user_playbooks"],
        "query_length_bucket": "1-32",
        "query_non_ascii": True,
        "top_k_bucket": "11-30",
        "has_user_filter": True,
        "has_agent_filter": False,
        "has_tags_filter": True,
        "has_source_filter": False,
        "has_time_window": False,
        "recency_on": True,
        "profiles_count": 2,
        "agent_playbooks_count": 0,
        "user_playbooks_count": 1,
    }
    assert "private" not in str(shape)


def test_queue_cancellation_does_not_run_queued_job():
    scope = runtime.SearchScope()
    token = runtime._scope.set(scope)
    release = threading.Event()
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            active = executor.submit(release.wait, 1)
            future = executor.submit(lambda: pytest.fail("cancelled work ran"))
            runtime.track(future)
            scope.cancel("timeout")
            assert future.cancelled()
            release.set()
            active.result()
    finally:
        release.set()
        runtime._scope.reset(token)


def test_cancellation_cannot_reach_released_connection():
    called = threading.Event()
    lease = runtime.ConnectionLease(called.set)
    lease.release()
    lease.interrupt()
    assert not called.wait(0.05)


def test_shared_retry_budget_is_atomic():
    scope = runtime.SearchScope()
    with ThreadPoolExecutor(max_workers=4) as executor:
        outcomes = list(executor.map(lambda _: scope.claim_retry(), range(8)))
    assert outcomes.count(True) == 1


@pytest.mark.asyncio
async def test_inherited_http_budget_preserves_measurement(monkeypatch):
    monkeypatch.setenv("REFLEXIO_SEARCH_TIMEOUT_SECONDS", "0")

    async def app(scope, receive, send):
        await asyncio.sleep(0.02)
        runtime.set_outcome(True)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    messages = await call(runtime.SearchRuntimeMiddleware(app, timeout=0))
    assert messages[0]["status"] == 200


def test_embedded_calls_have_no_deadline():
    assert runtime.current() is None
    assert runtime.remaining(30) == 30


@pytest.mark.asyncio
async def test_body_wait_is_woken_on_timeout():
    ended = asyncio.Event()

    async def app(scope, receive, send):
        await receive()
        assert (await receive())["type"] == "http.disconnect"
        ended.set()

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=0.01)
    assert (await call(middleware))[0]["status"] == 504
    await asyncio.wait_for(ended.wait(), 0.2)
    await asyncio.gather(*middleware.tasks)
    await asyncio.sleep(0)
    assert not middleware.tasks


@pytest.mark.asyncio
async def test_queue_timeout_stays_owned_and_attributed():
    from reflexio.server.services.unified_search_service import (
        _submit_with_current_context,
    )

    release = threading.Event()
    states = []
    executed = []
    with ThreadPoolExecutor(max_workers=1) as executor:
        blocker = executor.submit(release.wait, 2)

        async def app(scope, receive, send):
            states.append(runtime.current())
            _submit_with_current_context(executor.submit, lambda: executed.append(True))
            await asyncio.sleep(0.04)

        middleware = runtime.SearchRuntimeMiddleware(app, timeout=0.01, capacity=1)
        try:
            assert (await call(middleware))[0]["status"] == 504
            await asyncio.sleep(0.05)
            assert len(middleware.tasks) == 1
            snapshot = states[0].snapshot(time.monotonic())
            assert snapshot["phases_ms"]["search.worker_queue"] >= 10
            assert "search.worker_queue" in snapshot["active_phases"]
            assert (await call(middleware))[0]["status"] == 503
        finally:
            release.set()
            blocker.result()
            await asyncio.gather(*middleware.tasks)
    assert not executed


@pytest.mark.asyncio
async def test_downstream_failure_overrides_success(monkeypatch):
    events = []
    monkeypatch.setattr(
        runtime, "record_health", lambda name, *_args, **kw: events.append((name, kw))
    )

    async def app(scope, receive, send):
        runtime.set_outcome(True)
        raise ValueError("serialization failed")

    with pytest.raises(ValueError):
        await call(runtime.SearchRuntimeMiddleware(app))
    assert ("search.requests", {"outcome": "http_failure", "status": "500"}) in events


def test_config_version_memo_is_only_per_request():
    from unittest.mock import Mock

    from reflexio.server.cache.reflexio_cache import _probe_version_safe

    reflexio = Mock()
    reflexio.current_config_version.side_effect = [("db", 1), ("db", 2)]
    for version in [1, 2]:
        token = runtime._scope.set(runtime.SearchScope())
        try:
            assert _probe_version_safe(reflexio) == ("db", version)
            assert _probe_version_safe(reflexio) == ("db", version)
        finally:
            runtime._scope.reset(token)
    assert reflexio.current_config_version.call_count == 2


def test_http_timeout_hook_is_request_local_and_preserves_stricter_policy():
    import httpx

    observed = []

    def transport(request):
        observed.append(dict(request.extensions["timeout"]))
        return httpx.Response(200, json={})

    with httpx.Client(
        transport=httpx.MockTransport(transport),
        timeout=30,
        event_hooks={"request": [runtime.http_request_deadline]},
    ) as client:
        client.get("https://example.test")
        assert observed[-1]["read"] == 30
        state = runtime.SearchScope(deadline=time.monotonic() + 1)
        token = runtime._scope.set(state)
        try:
            client.get(
                "https://example.test", timeout=httpx.Timeout(30, connect=0, pool=0.01)
            )
            assert observed[-1]["connect"] == 0
            assert observed[-1]["pool"] == 0.01
            assert 0 < observed[-1]["read"] <= 1
            assert client.timeout.read == 30
            state.deadline = None
            client.get("https://example.test")
            assert observed[-1]["read"] == 30
            state.cancel("timeout")
            with pytest.raises(runtime.SearchDeadlineError):
                client.get("https://example.test")
            assert len(observed) == 3
        finally:
            runtime._scope.reset(token)
        client.get("https://example.test")
        assert observed[-1]["read"] == 30


@pytest.mark.asyncio
async def test_stalled_auth_http_call_is_bounded_and_releases_admission():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from typing import Annotated

    import httpx
    from fastapi import Depends

    release, entered = threading.Event(), threading.Event()

    class StalledAuth(BaseHTTPRequestHandler):
        def do_GET(self):
            entered.set()
            release.wait(5)

    server = ThreadingHTTPServer(("127.0.0.1", 0), StalledAuth)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    client = httpx.Client(
        timeout=30, event_hooks={"request": [runtime.http_request_deadline]}
    )
    app = FastAPI()
    reached = []

    def authenticate():
        client.get(f"http://127.0.0.1:{server.server_port}/auth")

    @app.post("/api/search")
    def search(_auth: Annotated[None, Depends(authenticate)]):
        reached.append(True)
        return {"success": True}

    # Leave scheduling headroom for real local HTTP under the parallel suite;
    # the upstream stall still outlives this request budget.
    middleware = runtime.SearchRuntimeMiddleware(app, timeout=0.5)
    try:
        start = time.monotonic()
        messages = await call(middleware)
        assert entered.is_set()
        assert messages[0]["status"] == 504
        assert time.monotonic() - start < 1.5
        await asyncio.wait_for(
            asyncio.gather(*middleware.tasks, return_exceptions=True), 1.5
        )
        await asyncio.sleep(0)
        assert not middleware.tasks
        assert not reached
        assert client.timeout.read == 30
    finally:
        release.set()
        client.close()
        server.shutdown()
        server.server_close()
        serving.join(1)


def test_parallel_phase_wall_time_does_not_double_count_work():
    state = runtime.SearchScope(started=10)
    state.intervals = [("storage.query", 11, 15), ("storage.query", 12, 16)]
    snapshot = state.snapshot(20)
    assert snapshot["phases_ms"]["storage.query"] == 5000
    assert snapshot["phase_work_ms"]["storage.query"] == 8000
    assert snapshot["unattributed_ms"] == 5000


def test_cancellation_does_not_skip_transaction_cleanup():
    state = runtime.SearchScope()
    token = runtime._scope.set(state)
    cleaned = []
    try:
        state.cancel("timeout")
        with runtime.phase("storage.rollback", cleanup=True):
            cleaned.append(True)
        with pytest.raises(runtime.SearchDeadlineError), runtime.phase("storage.query"):
            pytest.fail("new query after cancellation")
    finally:
        runtime._scope.reset(token)
    assert cleaned == [True]
    assert "storage.rollback" in state.snapshot(time.monotonic())["phases_ms"]


def test_concurrent_version_reads_coalesce_and_failures_are_not_cached():
    from unittest.mock import Mock

    scope = runtime.SearchScope()
    owner = object()
    entered, release = threading.Event(), threading.Event()

    def load():
        entered.set()
        assert release.wait(2)
        return 7

    loader = Mock(side_effect=load)
    second_attempt = threading.Event()

    class ObservedLock:
        def __init__(self):
            self.inner = threading.Lock()
            self.attempts = 0

        def acquire(self, *, timeout):
            self.attempts += 1
            if self.attempts == 2:
                second_attempt.set()
            return self.inner.acquire(timeout=timeout)

        def release(self):
            self.inner.release()

    scope.config_locks[("organization", id(owner), 1)] = ObservedLock()

    def read():
        token = runtime._scope.set(scope)
        try:
            return runtime.config_version("organization", owner, 1, loader)
        finally:
            runtime._scope.reset(token)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(read)
        assert entered.wait(1)
        second = executor.submit(read)
        assert second_attempt.wait(1)
        assert loader.call_count == 1
        release.set()
        assert first.result(timeout=2) == second.result(timeout=2) == 7
    assert loader.call_count == 1
    assert scope.counters["config.organization.reuse"] == 1
    token = runtime._scope.set(scope)
    try:
        assert runtime.config_version("organization", owner, 2, lambda: 8) == 8
        assert runtime.config_version("organization", object(), 1, lambda: 9) == 9
        failing = Mock(side_effect=[RuntimeError("unavailable"), None, 10])
        with pytest.raises(RuntimeError):
            runtime.config_version("organization", owner, 3, failing)
        assert runtime.config_version("organization", owner, 3, failing) is None
        assert runtime.config_version("organization", owner, 3, failing) == 10
        assert failing.call_count == 3
    finally:
        runtime._scope.reset(token)


def test_fast_search_logs_complete_counts_without_trace_sampling(caplog):
    scope = runtime.SearchScope()
    token = runtime._scope.set(scope)
    try:
        with runtime.phase("storage.pool.hold", cleanup=True):
            with runtime.phase("storage.query"):
                pass
            with runtime.phase("storage.query"):
                pass
        runtime.set_outcome(True)
        with caplog.at_level("INFO"):
            previous = runtime.logger.level
            runtime.logger.setLevel("WARNING")
            try:
                runtime._emit(scope, time.monotonic(), 200)
            finally:
                runtime.logger.setLevel(previous)
    finally:
        runtime._scope.reset(token)
    records = [r for r in caplog.records if "event=search_timing " in r.message]
    assert len(records) == 1
    fields = json.loads(records[0].message.split("event=search_timing ")[1])
    assert fields["total_ms"] < 2000
    assert fields["phase_counts"]["storage.query"] == 2
    assert fields["outcome"] == "success"
    assert fields["trace_id"] is None


def _emitted_timing(caplog, state: runtime.SearchScope, end: float) -> str:
    with caplog.at_level("INFO"):
        runtime._emit(state, end, 200)
    records = [r for r in caplog.records if "event=search_timing " in r.message]
    assert len(records) == 1
    return records[0].message.split("event=search_timing ", 1)[1]


def test_search_timing_record_omits_values_its_reader_can_reconstruct(caplog):
    state = runtime.SearchScope(started=10)
    state.intervals = [
        ("storage.query", 11, 12),
        ("search.rerank", 12, 13),
        ("search.rerank", 14, 15),
    ]
    state.phase_counts = {"storage.query": 1, "search.rerank": 2, "orphan": 1}
    raw = _emitted_timing(caplog, state, 20)
    fields = json.loads(raw)
    assert fields["phases_ms"] == {"storage.query": 1000, "search.rerank": 2000}
    # Disjoint runs of a phase: work equals wall time, so nothing is repeated.
    assert fields["phase_work_ms"] == {}
    # A phase in phases_ms that ran once is implied; a count without
    # wall time keeps its entry because nothing else records it.
    assert fields["phase_counts"] == {"search.rerank": 2, "orphan": 1}
    assert ", " not in raw and ": " not in raw
    # The in-memory snapshot is still complete for its consumers.
    snapshot = state.snapshot(20)
    assert snapshot["phase_counts"]["storage.query"] == 1
    assert snapshot["phase_work_ms"]["storage.query"] == 1000


def test_search_timing_record_keeps_overlapping_phase_work(caplog):
    state = runtime.SearchScope(started=10)
    state.intervals = [("storage.query", 11, 15), ("storage.query", 12, 16)]
    state.phase_counts = {"storage.query": 2}
    fields = json.loads(_emitted_timing(caplog, state, 20))
    assert fields["phases_ms"]["storage.query"] == 5000
    assert fields["phase_work_ms"] == {"storage.query": 8000}
    assert fields["phase_counts"] == {"storage.query": 2}


def test_config_waiter_obeys_original_deadline_without_releasing_owner_lock():
    from unittest.mock import Mock

    scope = runtime.SearchScope(deadline=time.monotonic() + 0.03)
    owner = object()
    lock = threading.Lock()
    lock.acquire()
    scope.config_locks[("organization", id(owner), 1)] = lock
    loader = Mock(return_value=1)
    token = runtime._scope.set(scope)
    try:
        started = time.monotonic()
        with pytest.raises(runtime.SearchDeadlineError):
            runtime.config_version("organization", owner, 1, loader)
        assert time.monotonic() - started < 0.5
        loader.assert_not_called()
        assert lock.locked()
    finally:
        lock.release()
        runtime._scope.reset(token)
    assert runtime.config_version("organization", owner, 1, loader) == 1


def test_failed_worker_submission_closes_queue_interval():
    from reflexio.server.services.unified_search_service import (
        _submit_with_current_context,
    )

    executor = ThreadPoolExecutor(max_workers=1)
    executor.shutdown()
    scope = runtime.SearchScope()
    token = runtime._scope.set(scope)
    try:
        with pytest.raises(RuntimeError):
            _submit_with_current_context(executor.submit, lambda: None)
    finally:
        runtime._scope.reset(token)
    assert not scope.active
    assert scope.phase_counts["search.worker_queue"] == 1
    assert scope.snapshot(time.monotonic())["phases_ms"]["search.worker_queue"] >= 0


def test_search_openapi_describes_deadline_and_unavailable_responses():
    from reflexio.server.routes.search import router

    app = FastAPI()
    app.include_router(router)
    responses = app.openapi()["paths"]["/api/search"]["post"]["responses"]
    assert "503" in responses
    schema = responses["504"]["content"]["application/json"]["schema"]
    assert set(schema["required"]) == {"detail", "reason", "correlation_id"}
    assert schema["properties"]["reason"]["enum"] == [
        "search_deadline",
        "backstop_timeout",
    ]


@pytest.mark.asyncio
async def test_expired_searches_leave_workers_for_unrelated_routes(monkeypatch):
    from anyio.to_thread import current_default_thread_limiter
    from httpx import ASGITransport, AsyncClient

    limiter = current_default_thread_limiter()
    original_tokens = limiter.total_tokens
    limiter.total_tokens = 4
    release = threading.Event()
    workers_entered = threading.Event()
    entered_lock = threading.Lock()
    entered_count = 0
    rejected = asyncio.Event()
    rejected_count = 0
    wait_for = asyncio.wait_for
    app = FastAPI()

    async def expire_after_admission(awaitable, timeout):
        # Admission and real worker ownership are the invariant. Do not let a
        # busy CI host spend a 40ms deadline buffering the request body first.
        if getattr(awaitable, "__qualname__", "") == "Event.wait":
            assert await wait_for(asyncio.to_thread(workers_entered.wait, 5), 5)
            await wait_for(rejected.wait(), 5)
            state = runtime.current()
            assert state is not None
            state.deadline = time.monotonic()
            timeout = 0
        return await wait_for(awaitable, timeout)

    monkeypatch.setattr(runtime.asyncio, "wait_for", expire_after_admission)

    @app.post("/api/search")
    def search():
        nonlocal entered_count
        with entered_lock:
            entered_count += 1
            if entered_count == 2:
                workers_entered.set()
        release.wait()  # Always released below, even if an assertion fails.
        return {"ok": True}

    @app.get("/unrelated")
    def unrelated():
        return {"ok": True}

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=5)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=middleware), base_url="http://test"
        ) as client:

            async def search_request():
                nonlocal rejected_count
                response = await client.post("/api/search")
                if response.status_code == 503:
                    rejected_count += 1
                    if rejected_count == 2:
                        rejected.set()
                return response

            responses = await asyncio.gather(*(search_request() for _ in range(4)))
            assert sorted(r.status_code for r in responses) == [503, 503, 504, 504]
            assert limiter.borrowed_tokens == 2
            response = await asyncio.wait_for(client.get("/unrelated"), timeout=0.5)
            assert response.status_code == 200
    finally:
        release.set()
        await asyncio.gather(*middleware.tasks, return_exceptions=True)
        limiter.total_tokens = original_tokens


@pytest.mark.asyncio
async def test_factory_deadline_and_capacity_responses_keep_browser_headers():
    from httpx import ASGITransport, AsyncClient

    from reflexio.server.api import create_app

    app = create_app(mount_data_plane=False)
    release = threading.Event()
    for middleware in app.user_middleware:
        if middleware.cls is runtime.SearchRuntimeMiddleware:
            middleware.kwargs.update(timeout=0.04, capacity=1)

    @app.post("/api/search")
    def search():
        release.wait(3)
        return {"ok": True}

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Origin": "https://browser.test"},
        ) as client:
            timed_out = await client.post("/api/search")
            rejected = await client.post("/api/search")
            assert timed_out.status_code == 504
            assert rejected.status_code == 503
            for response in (timed_out, rejected):
                assert response.headers["access-control-allow-origin"] == "*"
                assert response.headers["x-content-type-options"] == "nosniff"
                assert response.headers["x-frame-options"] == "DENY"
                assert response.headers["x-correlation-id"]
            assert (
                timed_out.json()["correlation_id"]
                == timed_out.headers["x-correlation-id"]
            )
    finally:
        release.set()
        middleware = app.middleware_stack
        while middleware is not None and not isinstance(
            middleware, runtime.SearchRuntimeMiddleware
        ):
            middleware = getattr(middleware, "app", None)
        assert middleware is not None
        await asyncio.gather(*middleware.tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", ["5", "0"])
@pytest.mark.parametrize("worker_tokens", [1, float("inf")])
async def test_host_worker_configuration_still_admits_search(
    monkeypatch, budget, worker_tokens
):
    from anyio.to_thread import current_default_thread_limiter

    monkeypatch.setenv("REFLEXIO_SEARCH_TIMEOUT_SECONDS", budget)
    limiter = current_default_thread_limiter()
    original_tokens = limiter.total_tokens
    limiter.total_tokens = worker_tokens
    app = FastAPI()

    @app.post("/api/search")
    def search():
        return {"ok": True}

    middleware = runtime.SearchRuntimeMiddleware(app)
    try:
        response = await call(middleware)
        assert response[0]["status"] == 200
    finally:
        await asyncio.gather(*middleware.tasks, return_exceptions=True)
        limiter.total_tokens = original_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", ["5", "0"])
async def test_slow_unauthenticated_body_does_not_take_search_worker_slot(
    monkeypatch, budget
):
    from fastapi import Depends, HTTPException, Request
    from httpx import ASGITransport, AsyncClient

    from reflexio.server import middleware as middleware_module

    monkeypatch.setenv("REFLEXIO_SEARCH_TIMEOUT_SECONDS", budget)
    monkeypatch.setattr(middleware_module, "REQUEST_TIMEOUT_SECONDS", 0.1)
    app = FastAPI()
    authenticating = []

    def authenticate(request: Request):
        authenticating.append(request.headers.get("authorization"))
        if request.headers.get("authorization") != "Bearer valid":
            raise HTTPException(401)

    @app.post("/api/search", dependencies=[Depends(authenticate)])
    def search(payload: dict):
        return payload

    middleware = runtime.SearchRuntimeMiddleware(
        app, timeout=0 if budget == "0" else 0.1, capacity=1
    )
    waiting, release = asyncio.Event(), asyncio.Event()

    async def slow_body():
        waiting.set()
        await release.wait()
        yield b"{}"

    async with AsyncClient(
        transport=ASGITransport(app=middleware), base_url="http://test"
    ) as client:
        # Keep request construction outside the deadline-sensitive body phase.
        # Building this request wraps the iterator without consuming its body.
        slow_request = client.build_request("POST", "/api/search", content=slow_body())
        valid_request = client.build_request(
            "POST",
            "/api/search",
            json={"ok": True},
            headers={"Authorization": "Bearer valid"},
        )
        slow = asyncio.create_task(client.send(slow_request))
        try:
            await asyncio.wait_for(waiting.wait(), 0.5)
            assert not middleware.tasks
            assert not authenticating
            valid = await client.send(valid_request)
            assert valid.status_code == 200
            assert valid.json() == {"ok": True}
            rejected = await asyncio.wait_for(slow, 0.5)
            assert rejected.status_code == 504
            assert rejected.json()["reason"] == (
                "search_deadline" if budget != "0" else "backstop_timeout"
            )
            assert authenticating == ["Bearer valid"]
        finally:
            release.set()
            await asyncio.gather(slow, *middleware.tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False])
async def test_search_ingress_rejects_oversize_before_starting_auth(
    monkeypatch, declared
):
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setenv("REFLEXIO_MAX_BODY_BYTES", "4")
    called = []

    async def app(scope, receive, send):
        called.append(True)

    async def body():
        yield b"12"
        yield b"345"

    middleware = runtime.SearchRuntimeMiddleware(app)
    async with AsyncClient(
        transport=ASGITransport(app=middleware), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/search",
            content=body(),
            headers={"Content-Length": "5"} if declared else {},
        )
    assert response.status_code == 413
    assert not called
    assert not middleware.tasks


@pytest.mark.asyncio
async def test_disconnect_during_body_does_not_start_application(monkeypatch, caplog):
    called = []
    events = []
    monkeypatch.setattr(
        runtime, "record_health", lambda name, *_args, **kw: events.append((name, kw))
    )

    async def app(scope, receive, send):
        called.append(True)

    async def disconnected():
        return {"type": "http.disconnect"}

    middleware = runtime.SearchRuntimeMiddleware(app)
    assert await call(middleware, receive_input=disconnected) == []
    assert not called
    assert not middleware.tasks
    timing = next(
        json.loads(record.message.split("event=search_timing ", 1)[1])
        for record in caplog.records
        if "event=search_timing " in record.message
    )
    assert timing["outcome"] == "disconnected"
    assert timing["status_code"] is None
    assert (
        "search.requests",
        {"outcome": "disconnected", "status": "no_response"},
    ) in (events)


@pytest.mark.asyncio
async def test_expiry_between_body_and_application_start_skips_auth(monkeypatch):
    called = []
    create_task = asyncio.create_task

    def expire_application(coro, **kwargs):
        if coro.cr_code.co_name == "run":
            scope = runtime.current()
            assert scope is not None
            scope.cancel("timeout")
        return create_task(coro, **kwargs)

    monkeypatch.setattr(asyncio, "create_task", expire_application)

    async def app(scope, receive, send):
        called.append(True)

    middleware = runtime.SearchRuntimeMiddleware(app)
    response = await call(middleware)
    await asyncio.gather(*middleware.tasks, return_exceptions=True)
    assert response[0]["status"] == 504
    assert not called


@pytest.mark.asyncio
async def test_accepted_response_finishes_durable_exposure_before_release():
    from contextvars import ContextVar

    tenant = ContextVar("finalization_test_tenant", default="outside")
    entered, release = threading.Event(), threading.Event()
    events = []

    def exposure():
        entered.set()
        release.wait(2)
        events.append(("exposure", tenant.get()))

    async def app(scope, receive, send):
        token = tenant.set("tenant-a")
        try:
            # Register out of order: durable exposure must precede dedup.
            runtime.on_response_accepted(
                "dedup", lambda: events.append(("dedup", tenant.get()))
            )
            runtime.on_response_accepted("exposure", exposure, order=0)
        finally:
            tenant.reset(token)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=0.1, capacity=1)
    request = asyncio.create_task(call(middleware))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        await asyncio.sleep(0.15)
        assert not request.done()
        assert len(middleware.tasks) == 1
        assert (await call(middleware))[0]["status"] == 503
        release.set()
        messages = await asyncio.wait_for(request, 1)
        assert messages[0]["status"] == 200
        assert events == [("exposure", "tenant-a"), ("dedup", "tenant-a")]
        assert tenant.get() == "outside"
    finally:
        release.set()
        await asyncio.gather(request, *middleware.tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_finalizer_queue_expiry_returns_504_without_served_state():
    import anyio.to_thread

    entered, release = threading.Event(), threading.Event()
    effects = []
    limiter = anyio.to_thread.current_default_thread_limiter()
    previous_tokens = limiter.total_tokens
    limiter.total_tokens = 1

    def occupy_worker():
        entered.set()
        release.wait(2)

    async def app(scope, receive, send):
        runtime.on_response_accepted("exposure", lambda: effects.append("recorded"))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=0.1, capacity=1)
    blocker = asyncio.create_task(anyio.to_thread.run_sync(occupy_worker))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        result = await asyncio.wait_for(call(middleware), 1)
        await asyncio.gather(*middleware.tasks, return_exceptions=True)
        assert result[0]["status"] == 504
        assert not effects
        assert not middleware.tasks
        assert limiter.borrowed_tokens == 1
    finally:
        release.set()
        await blocker
        limiter.total_tokens = previous_tokens
    assert not effects


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect_kind", ["asgi_disconnect", "task_cancel"])
async def test_cancellation_while_finalizer_queued_preserves_disconnect(
    disconnect_kind,
):
    import anyio.to_thread

    entered, release = threading.Event(), threading.Event()
    disconnected = asyncio.Event()
    effects, sent = [], []
    limiter = anyio.to_thread.current_default_thread_limiter()
    previous_tokens = limiter.total_tokens
    limiter.total_tokens = 1

    def occupy_worker():
        entered.set()
        release.wait(2)

    async def app(scope, receive, send):
        runtime.on_response_accepted("exposure", lambda: effects.append("recorded"))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=5, capacity=1)
    blocker = asyncio.create_task(anyio.to_thread.run_sync(occupy_worker))
    request = None
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        request = asyncio.create_task(
            call(middleware, messages=sent, disconnect=disconnected)
        )
        async with asyncio.timeout(1):
            while limiter.statistics().tasks_waiting != 1:
                await asyncio.sleep(0)
        if disconnect_kind == "task_cancel":
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(request, 0.5)
        else:
            disconnected.set()
            assert await asyncio.wait_for(request, 0.5) == []
        await asyncio.gather(*middleware.tasks, return_exceptions=True)
        await asyncio.sleep(0)  # Run task-done callbacks that remove admission.
        assert not effects
        assert not sent
        assert not middleware.tasks
        assert limiter.borrowed_tokens == 1
    finally:
        release.set()
        await blocker
        if request is not None:
            await asyncio.gather(request, return_exceptions=True)
        limiter.total_tokens = previous_tokens
    assert not effects


@pytest.mark.asyncio
async def test_accepted_exposure_has_commit_budget_after_original_expiry(monkeypatch):
    from reflexio.server import middleware as http_middleware

    monkeypatch.setattr(http_middleware, "backstop_for", lambda *_args: 2.0)
    effects = []
    budgets = []

    def exposure():
        time.sleep(0.15)
        with runtime.phase("search.exposure"):
            budgets.append(runtime.remaining(30))
            effects.append("recorded")

    async def app(scope, receive, send):
        runtime.on_response_accepted("exposure", exposure, order=0)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    result = await call(runtime.SearchRuntimeMiddleware(app, timeout=0.1))
    assert result[0]["status"] == 200
    assert effects == ["recorded"]
    assert 1 < budgets[0] <= 2


@pytest.mark.asyncio
async def test_timeout_before_response_acceptance_discards_served_state():
    effects = []
    release = asyncio.Event()

    async def app(scope, receive, send):
        runtime.on_response_accepted("exposure", lambda: effects.append("exposure"))
        runtime.on_response_accepted("dedup", lambda: effects.append("dedup"))
        await release.wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=0.04)
    try:
        assert (await call(middleware))[0]["status"] == 504
        assert effects == []
    finally:
        release.set()
        await asyncio.gather(*middleware.tasks, return_exceptions=True)
    assert effects == []


@pytest.mark.asyncio
async def test_response_validation_failure_discards_served_state():
    from fastapi.exceptions import ResponseValidationError

    effects = []
    app = FastAPI()

    @app.post("/api/search", response_model=dict[str, int])
    def search():
        runtime.on_response_accepted("exposure", lambda: effects.append("exposure"))
        return {"invalid": object()}

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=1)
    with pytest.raises(ResponseValidationError):
        await call(middleware)
    await asyncio.gather(*middleware.tasks, return_exceptions=True)
    assert effects == []


def test_unscoped_served_state_callbacks_remain_synchronous():
    effects = []
    runtime.on_response_accepted("embedded", lambda: effects.append("recorded"))
    assert effects == ["recorded"]


@pytest.mark.asyncio
async def test_repeated_cancellation_retains_finalization_worker_admission():
    entered, release = threading.Event(), threading.Event()

    def exposure():
        entered.set()
        release.wait(2)

    async def app(scope, receive, send):
        runtime.on_response_accepted("exposure", exposure, order=0)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=1, capacity=1)
    request = asyncio.create_task(call(middleware))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        for _ in range(2):
            request.cancel()
            await asyncio.sleep(0)
        assert not request.done()
        assert len(middleware.tasks) == 1
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await request
    finally:
        release.set()
        await asyncio.gather(request, *middleware.tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_app_cleanup_completes_before_acceptance_and_finalization():
    cleanup_started = asyncio.Event()
    cleanup_release = asyncio.Event()
    effects = []

    async def app(scope, receive, send):
        runtime.on_response_accepted("exposure", lambda: effects.append("recorded"))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})
        cleanup_started.set()
        await cleanup_release.wait()

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=0.04)
    try:
        result = await call(middleware)
        assert cleanup_started.is_set()
        assert result[0]["status"] == 504
        assert effects == []
        assert len(middleware.tasks) == 1
    finally:
        cleanup_release.set()
        await asyncio.gather(*middleware.tasks, return_exceptions=True)
    assert effects == []


@pytest.mark.asyncio
async def test_inherited_deadline_finalization_uses_remaining_http_backstop(
    monkeypatch,
):
    from reflexio.server import middleware as http_middleware

    monkeypatch.setenv("REFLEXIO_SEARCH_TIMEOUT_SECONDS", "0")
    monkeypatch.setattr(http_middleware, "backstop_for", lambda *_args: 19.0)
    budgets = []

    async def app(scope, receive, send):
        runtime.on_response_accepted(
            "exposure", lambda: budgets.append(runtime.remaining(30))
        )
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    result = await call(runtime.SearchRuntimeMiddleware(app))
    assert result[0]["status"] == 200
    assert len(budgets) == 1
    assert 15 < budgets[0] <= 19


@pytest.mark.asyncio
async def test_finalization_preserves_phase_breakdown_and_peak_counters(monkeypatch):
    snapshots = []
    monkeypatch.setattr(
        runtime,
        "_emit",
        lambda state, ended, _status: snapshots.append(state.snapshot(ended)),
    )

    def exposure():
        with runtime.phase("search.exposure"):
            runtime.increment("pool.checked_out_peak", 4, maximum=True)
            runtime.increment("storage.reads", 2)

    async def app(scope, receive, send):
        runtime.increment("pool.checked_out_peak", 7, maximum=True)
        runtime.increment("storage.reads", 3)
        runtime.on_response_accepted("exposure", exposure, order=0)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    assert (await call(runtime.SearchRuntimeMiddleware(app)))[0]["status"] == 200
    assert snapshots[0]["counters"]["pool.checked_out_peak"] == 7
    assert snapshots[0]["counters"]["storage.reads"] == 5
    assert "search.exposure" in snapshots[0]["phases_ms"]
    assert "search.finalization" in snapshots[0]["phases_ms"]


@pytest.mark.asyncio
@pytest.mark.parametrize("finalizer_first", [True, False])
async def test_finalization_and_remaining_retrieval_share_one_retry(finalizer_first):
    claims = []

    async def app(scope, receive, send):
        original = runtime.current()
        assert original is not None

        def finalize():
            current = runtime.current()
            assert current is not None
            scopes = (current, original) if finalizer_first else (original, current)
            claims.extend(owner.claim_retry() for owner in scopes)

        runtime.on_response_accepted("exposure", finalize)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    assert (await call(runtime.SearchRuntimeMiddleware(app)))[0]["status"] == 200
    assert claims == [True, False]


@pytest.mark.asyncio
async def test_finalization_reuses_only_own_request_configuration():
    owner = object()
    other_owner = object()
    reads = []
    observed = []

    def load(key):
        reads.append(key)
        return len(reads)

    async def app(scope, receive, send):
        version = runtime.config_version(
            "organization", owner, "org-a", lambda: load("org-a")
        )

        def exposure():
            observed.append(
                runtime.config_version(
                    "organization", owner, "org-a", lambda: load("org-a")
                )
            )
            # A different organization still needs its own validated lookup.
            runtime.config_version(
                "organization", owner, "org-b", lambda: load("org-b")
            )
            runtime.config_version(
                "organization", other_owner, "org-a", lambda: load("other-authority")
            )

        runtime.on_response_accepted("exposure", exposure)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": str(version).encode()})

    middleware = runtime.SearchRuntimeMiddleware(app)
    await call(middleware)
    await call(middleware)
    assert reads == ["org-a", "org-b", "other-authority"] * 2
    assert observed == [1, 4]


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_finalization_reloads_missing_or_failed_configuration(failed):
    owner = object()
    observed = []

    def unavailable():
        if failed:
            raise RuntimeError("unavailable")

    async def app(scope, receive, send):
        with suppress(RuntimeError):
            runtime.config_version("organization", owner, "org-a", unavailable)

        def exposure():
            observed.append(
                runtime.config_version("organization", owner, "org-a", lambda: 42)
            )

        runtime.on_response_accepted("exposure", exposure)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    await call(runtime.SearchRuntimeMiddleware(app))
    assert observed == [42]


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect_first", [True, False])
async def test_finalizer_claim_is_ordered_with_disconnect(
    monkeypatch, disconnect_first
):
    entered, release = threading.Event(), threading.Event()
    disconnected = asyncio.Event()
    effects, scopes = [], []
    original_claim = runtime.SearchScope.claim_finalizer

    def paused_claim(state, name):
        if disconnect_first:
            entered.set()
            release.wait(2)
            return original_claim(state, name)
        claimed = original_claim(state, name)
        entered.set()
        release.wait(2)
        return claimed

    monkeypatch.setattr(runtime.SearchScope, "claim_finalizer", paused_claim)

    async def app(scope, receive, send):
        scopes.append(runtime.current())
        runtime.on_response_accepted("dedup", lambda: effects.append("dedup"))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = runtime.SearchRuntimeMiddleware(app, capacity=1)
    request = asyncio.create_task(call(middleware, disconnect=disconnected))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        assert scopes[0].active_finalizer == (None if disconnect_first else "dedup")
        disconnected.set()
        async with asyncio.timeout(1):
            while not scopes[0].cancelled:
                await asyncio.sleep(0)
        assert not request.done()
        assert len(middleware.tasks) == 1
        release.set()
        assert await asyncio.wait_for(request, 1) == []
        assert effects == ([] if disconnect_first else ["dedup"])
        assert scopes[0].active_finalizer is None
    finally:
        release.set()
        await asyncio.gather(request, *middleware.tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect_kind", ["asgi_disconnect", "task_cancel"])
async def test_disconnect_skips_pending_served_state_and_response(disconnect_kind):
    entered, release = threading.Event(), threading.Event()
    disconnected = asyncio.Event()
    effects = []
    scopes = []

    def exposure():
        effects.append("durable_exposure")
        entered.set()
        release.wait(2)

    async def app(scope, receive, send):
        state = runtime.current()
        assert state is not None
        scopes.append(state)
        runtime.on_response_accepted("exposure", exposure, order=0)
        for name in ("dedup", "metering", "observer"):
            runtime.on_response_accepted(name, lambda name=name: effects.append(name))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = runtime.SearchRuntimeMiddleware(app, timeout=1, capacity=1)
    request = asyncio.create_task(call(middleware, disconnect=disconnected))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        if disconnect_kind == "asgi_disconnect":
            disconnected.set()
        else:
            request.cancel()

        async def cancellation_observed():
            while not scopes[0].cancelled:
                await asyncio.sleep(0)

        await asyncio.wait_for(cancellation_observed(), 1)
        assert not request.done()
        assert len(middleware.tasks) == 1
        assert (await call(middleware))[0]["status"] == 503
        release.set()
        if disconnect_kind == "asgi_disconnect":
            assert await asyncio.wait_for(request, 1) == []
        else:
            with pytest.raises(asyncio.CancelledError):
                await request
        assert effects == ["durable_exposure"]
    finally:
        release.set()
        await asyncio.gather(request, *middleware.tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_bounded_operation_expiry_preserves_accepted_response_and_metering():
    effects, scopes = [], []

    def exposure():
        parent = runtime.current()
        assert parent is not None
        scopes.append(parent)
        with pytest.raises(runtime.SearchDeadlineError), runtime.bounded_operation(1):
            child = runtime.current()
            assert child is not None and child is not parent
            with runtime.phase("search.exposure.query"):
                child.deadline = time.monotonic() - 1
            runtime.checkpoint()
        assert runtime.current() is parent
        assert not parent.cancelled
        effects.append("exposure_failed")

    async def app(scope, receive, send):
        runtime.remember_search_storage("org-1", object())
        runtime.on_response_accepted("exposure", exposure, order=0)
        runtime.on_response_accepted("metering", lambda: effects.append("metered"))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    messages = await call(runtime.SearchRuntimeMiddleware(app))
    assert messages[0]["status"] == 200
    assert effects == ["exposure_failed", "metered"]


def test_bounded_operation_links_parent_disconnect_and_keeps_storage(monkeypatch):
    parent = runtime.SearchScope(deadline=time.monotonic() + 5)
    token = runtime._scope.set(parent)
    interrupted = threading.Event()
    store = object()
    try:
        runtime.remember_search_storage("org-1", store)
        with pytest.raises(runtime.SearchDeadlineError), runtime.bounded_operation(1):
            child = runtime.current()
            assert child is not None and child.deadline is not None
            assert runtime.search_storage("org-1") is store
            assert child.retry_owner is parent
            assert child.deadline <= time.monotonic() + 1
            with runtime.connection(interrupted.set):
                parent.cancel("disconnected")
                assert interrupted.wait(2)
                assert child.cancelled
        assert runtime.current() is parent
        assert not parent.leases
    finally:
        runtime._scope.reset(token)


def test_request_storage_requires_exact_org_project_and_survives_child(monkeypatch):
    from reflexio.server.work_scope import WorkScope

    state = runtime.SearchScope(deadline=time.monotonic() + 5)
    token = runtime._scope.set(state)
    active = WorkScope("org-a", "project-a")
    monkeypatch.setattr(runtime, "current_work_scope", lambda: active)
    monkeypatch.setattr(runtime, "current_project_id", lambda: active.project_id)
    storage = object()
    try:
        runtime.remember_search_storage("org-a", storage)
        with runtime.bounded_operation(1), runtime.phase("search.exposure.query"):
            assert runtime.search_storage("org-a") is storage
            assert runtime.search_storage("org-b") is None
        assert "search.exposure.query" in state.phase_counts
        active = WorkScope("org-a", "project-b")
        assert runtime.search_storage("org-a") is None
        active = WorkScope("org-b", "project-a")
        assert runtime.search_storage("org-a") is None
        with pytest.raises(ValueError, match="organization"):
            runtime.remember_search_storage("org-a", storage)
    finally:
        runtime._scope.reset(token)


def test_direct_exposure_scope_bounds_only_recording_and_resets():
    store = object()
    assert runtime.current() is None
    with runtime.search_exposure_scope("org-direct", store):
        parent = runtime.current()
        assert parent is not None
        assert parent.deadline is None
        assert runtime.search_storage("org-direct") is store
        with pytest.raises(runtime.SearchDeadlineError), runtime.bounded_operation(1):
            child = runtime.current()
            assert child is not None
            child.cancel("timeout")
            runtime.checkpoint()
        assert not parent.cancelled
    assert runtime.current() is None


def test_child_cancellation_does_not_consume_an_extra_executor_slot(monkeypatch):
    monkeypatch.setattr(runtime, "_cancel_slots", threading.BoundedSemaphore(1))
    parent = runtime.SearchScope(deadline=time.monotonic() + 5)
    token = runtime._scope.set(parent)
    interrupted = threading.Event()
    try:
        with (
            pytest.raises(runtime.SearchDeadlineError),
            runtime.bounded_operation(1),
            runtime.connection(interrupted.set),
        ):
            parent.cancel("disconnected")
            assert interrupted.wait(0.5)
    finally:
        runtime._scope.reset(token)


def test_child_future_remains_owned_until_its_worker_exits():
    from contextvars import copy_context

    parent = runtime.SearchScope(deadline=time.monotonic() + 5)
    token = runtime._scope.set(parent)
    entered, release, drained = threading.Event(), threading.Event(), threading.Event()

    def work():
        entered.set()
        release.wait(2)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                with runtime.bounded_operation(1):
                    child = runtime.current()
                    future = executor.submit(copy_context().run, work)
                    runtime.track(future, cancel_queued=False)
                    future.add_done_callback(lambda _f: drained.set())
                    assert entered.wait(1)
                assert future in parent.futures
                assert child in parent.children.values()
                release.set()
                future.result(1)
                assert drained.wait(1)
                assert not parent.futures
                assert not parent.children
            finally:
                release.set()
    finally:
        runtime._scope.reset(token)


@pytest.mark.asyncio
async def test_child_descendant_drain_retains_admission_and_response_timings(
    monkeypatch,
):
    from contextvars import copy_context

    first_release, last_release = threading.Event(), threading.Event()
    descendant_entered = threading.Event()
    drain_started = asyncio.Event()
    snapshots, states = [], []
    original_drain = runtime._drain_workers

    async def observed_drain(state, response_at):
        drain_started.set()
        await original_drain(state, response_at)

    monkeypatch.setattr(runtime, "_drain_workers", observed_drain)
    monkeypatch.setattr(
        runtime,
        "_emit",
        lambda state, end, _status: snapshots.append(state.snapshot(end)),
    )
    executor = ThreadPoolExecutor(max_workers=1)

    def descendant():
        with runtime.phase("search.child.descendant"):
            descendant_entered.set()
            last_release.wait(3)

    def first():
        with runtime.phase("search.child.first"):
            first_release.wait(3)
            pending = executor.submit(copy_context().run, descendant)
            runtime.track(pending, cancel_queued=False)

    def exposure():
        with runtime.bounded_operation(1):
            with runtime.phase("search.child.finished"):
                pass
            pending = executor.submit(copy_context().run, first)
            runtime.track(pending, cancel_queued=False)

    async def app(scope, receive, send):
        states.append(runtime.current())
        runtime.on_response_accepted("exposure", exposure)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = runtime.SearchRuntimeMiddleware(app, capacity=1)
    try:
        assert (await call(middleware))[0]["status"] == 200
        await asyncio.wait_for(drain_started.wait(), 1)
        assert snapshots[0]["phase_counts"]["search.child.finished"] == 1
        first_release.set()
        assert await asyncio.to_thread(descendant_entered.wait, 1)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(middleware.tasks) == 1
        assert (await call(middleware))[0]["status"] == 503
        last_release.set()
        await asyncio.gather(*middleware.tasks)
        await asyncio.sleep(0)
        assert not middleware.tasks
        final = states[0].snapshot(time.monotonic())
        assert final["phase_counts"]["search.child.finished"] == 1
        assert final["phase_counts"]["search.child.descendant"] == 1
    finally:
        first_release.set()
        last_release.set()
        await asyncio.gather(*middleware.tasks, return_exceptions=True)
        executor.shutdown()


def _scope_probe(seen):
    async def app(scope, receive, send):
        await receive()
        state = runtime.current()
        seen.append(state)
        runtime.checkpoint()
        runtime.on_response_accepted("probe", lambda: seen.append("accepted"))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    return app


def _inherited(**fields):
    return runtime.SearchScope(deadline=time.monotonic() + 30, **fields)


def _expired(**fields):
    return runtime.SearchScope(deadline=time.monotonic() - 1, **fields)


def _cancelled(**fields):
    state = _inherited(**fields)
    state.cancel("timeout")
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make",
    [
        lambda: _inherited(http_owned=True),
        lambda: _expired(http_owned=True),
        _expired,
        _cancelled,
    ],
    ids=["http_owned", "http_owned_expired", "expired", "cancelled"],
)
async def test_search_replaces_a_scope_left_by_an_earlier_request(make):
    """A leaked scope must not stand in for this request's own (#140947)."""
    seen = []
    leaked = make()
    token = runtime._scope.set(leaked)
    try:
        messages = await call(runtime.SearchRuntimeMiddleware(_scope_probe(seen)))
        assert runtime.current() is leaked
    finally:
        runtime._scope.reset(token)
    assert messages[0]["status"] == 200
    state = seen[0]
    assert state is not leaked and state.http_owned
    # The fresh scope owns this request's accepted-response work.
    assert seen[1:] == ["accepted"]
    assert not leaked.success_callbacks


@pytest.mark.asyncio
async def test_search_still_runs_under_a_live_in_process_parent_scope():
    seen = []
    parent = _inherited()
    token = runtime._scope.set(parent)
    try:
        messages = await call(runtime.SearchRuntimeMiddleware(_scope_probe(seen)))
    finally:
        runtime._scope.reset(token)
    assert messages[0]["status"] == 200
    assert seen[0] is parent
    assert len(parent.success_callbacks) == 1


@pytest.mark.asyncio
async def test_other_routes_drop_a_scope_left_by_an_earlier_search():
    seen = []
    leaked = _expired(http_owned=True)
    token = runtime._scope.set(leaked)
    try:
        messages = await call(
            runtime.SearchRuntimeMiddleware(_scope_probe(seen)),
            path="/api/publish_interaction",
        )
    finally:
        runtime._scope.reset(token)
    assert messages[0]["status"] == 200
    # No scope: the deadline check passes and the callback runs at once.
    assert seen == [None, "accepted"]


@pytest.mark.asyncio
async def test_inner_layer_keeps_the_scope_its_own_request_owns():
    """A second middleware layer on one request joins the outer scope."""
    seen = []
    outer = _inherited(http_owned=True)
    token = runtime._scope.set(outer)
    try:
        await call(
            runtime.SearchRuntimeMiddleware(_scope_probe(seen)),
            state={"search_scope": outer},
        )
    finally:
        runtime._scope.reset(token)
    assert seen[0] is outer


@pytest.mark.asyncio
async def test_correlation_id_is_not_taken_from_an_earlier_request():
    from reflexio.server.middleware import CorrelationIdMiddleware

    seen = []
    app = CorrelationIdMiddleware(runtime.SearchRuntimeMiddleware(_scope_probe(seen)))
    leaked = _inherited(http_owned=True)
    token = runtime._scope.set(leaked)
    try:
        messages = await call(app)
        owned = await call(app, state={"search_scope": leaked})
    finally:
        runtime._scope.reset(token)

    def correlation_id(sent):
        return dict(sent[0]["headers"])[b"x-correlation-id"].decode()

    assert correlation_id(messages) not in {"", leaked.timing_id}
    assert seen[0].timing_id == correlation_id(messages)
    # The request that owns the scope keeps its identifier.
    assert correlation_id(owned) == leaked.timing_id


@pytest.mark.asyncio
async def test_stacked_middleware_layers_share_one_request_scope(monkeypatch):
    emitted = []
    monkeypatch.setattr(runtime, "_emit", lambda state, *_: emitted.append(state))
    seen = []
    app = runtime.SearchRuntimeMiddleware(
        runtime.SearchRuntimeMiddleware(_scope_probe(seen))
    )
    asgi_state = {}
    messages = await call(app, state=asgi_state)
    assert messages[0]["status"] == 200
    # The owner marker is released with the request.
    assert "search_scope" not in asgi_state
    assert emitted == [seen[0]]
    assert seen[1:] == ["accepted"]
