"""Bounded HTTP search shares the existing SQLite connection with writers."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from threading import Event
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from reflexio.models.api_schema.domain.enums import ProfileTimeToLive
from reflexio.models.api_schema.service_schemas import (
    AgentPlaybook,
    PlaybookStatus,
    UserPlaybook,
    UserProfile,
)
from reflexio.server import search_runtime
from reflexio.server.api import create_app
from reflexio.server.services import unified_search_service
from reflexio.server.services.storage.error import StorageError
from reflexio.server.services.storage.sqlite_storage import (
    SQLiteStorage,
    _search_ranking,
)
from reflexio.server.services.storage.sqlite_storage.profiles import _search


@pytest.fixture
def search_client(tmp_path, monkeypatch, request):
    embedding = [1.0, *([0.0] * 511)]
    monkeypatch.setattr(SQLiteStorage, "_get_embedding", lambda *_: embedding)
    monkeypatch.setattr(
        unified_search_service,
        "_get_cached_query_embedding",
        lambda *_, **__: embedding,
    )
    monkeypatch.setenv(
        "REFLEXIO_SEARCH_TIMEOUT_SECONDS", getattr(request, "param", "10")
    )
    storage = SQLiteStorage(
        org_id="bounded-sqlite", db_path=str(tmp_path / "search.db")
    )
    storage.add_user_profile(
        "owner",
        [
            UserProfile(
                user_id="owner",
                profile_id="p1",
                content="refund procedure",
                last_modified_timestamp=int(datetime.now(UTC).timestamp()),
                generated_from_request_id="r1",
                profile_time_to_live=ProfileTimeToLive.INFINITY,
            )
        ],
    )
    storage.save_agent_playbooks(
        [
            AgentPlaybook(
                agent_version="v1",
                content="refund for approved accounts",
                trigger="refund requested",
                playbook_status=PlaybookStatus.APPROVED,
            )
        ],
    )
    storage.save_user_playbooks(
        [
            UserPlaybook(
                user_id="owner",
                agent_version="v1",
                request_id="r1",
                playbook_name="refund",
                content="refund steps",
                trigger="refund requested",
            )
        ]
    )
    sdk = Mock(
        get_storage=Mock(return_value=storage),
        unified_search=lambda request, org_id: (
            unified_search_service.run_unified_search(
                request, org_id, storage, llm_client=Mock(), prompt_manager=Mock()
            )
        ),
    )
    monkeypatch.setattr(
        "reflexio.server.routes.search.reflexio_cache.get_reflexio", lambda **_: sdk
    )
    monkeypatch.setattr(
        unified_search_service._SEARCH_FANOUT_EXECUTOR,
        "submit",
        Mock(side_effect=AssertionError("SQLite used the process fanout pool")),
    )
    app = create_app(
        get_org_id=lambda: "bounded-sqlite", get_caller_type=lambda: "dashboard"
    )
    try:
        yield TestClient(app), storage
    finally:
        storage.conn.close()


def _search_refund(client, mode):
    return client.post(
        "/api/search",
        json={
            "query": "refund",
            "user_id": "owner",
            "agent_version": "v1",
            "search_mode": mode,
        },
    )


def _assert_refund_results(response):
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["success"]
    assert [p["content"] for p in result["profiles"]] == ["refund procedure"]
    assert [p["content"] for p in result["agent_playbooks"]] == [
        "refund for approved accounts"
    ]
    assert [p["content"] for p in result["user_playbooks"]] == ["refund steps"]


@pytest.mark.parametrize("search_client", ["1"], indirect=True)
def test_locked_sqlite_search_returns_deadline_and_recovers(search_client, monkeypatch):
    client, storage = search_client
    entered, finished = Event(), Event()
    search_profiles = storage.search_user_profile

    def observed_search(*args, **kwargs):
        entered.set()
        try:
            return search_profiles(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(storage, "search_user_profile", observed_search)
    with ThreadPoolExecutor(max_workers=1) as caller, storage._lock:
        response = caller.submit(_search_refund, client, "fts").result(timeout=3)
        assert response.status_code == 504, response.text
        assert response.json()["reason"] == "search_deadline"
        assert entered.is_set()
        assert finished.wait(1), "The reader remained blocked on the SQLite connection"
    _assert_refund_results(_search_refund(client, "fts"))


def test_sqlite_writer_can_commit_during_python_ranking(search_client, monkeypatch):
    client, storage = search_client
    storage._execute("CREATE TABLE probe_write(label TEXT)")
    pause_ranking, resume_ranking = Event(), Event()
    original_rank = _search._vector_rank_rows

    def pause_then_rank(*args, **kwargs):
        pause_ranking.set()
        assert resume_ranking.wait(2)
        return original_rank(*args, **kwargs)

    monkeypatch.setattr(_search, "_vector_rank_rows", pause_then_rank)
    with ThreadPoolExecutor(max_workers=2) as callers:
        pending = callers.submit(_search_refund, client, "hybrid")
        try:
            assert pause_ranking.wait(1)
            callers.submit(
                storage._execute, "INSERT INTO probe_write VALUES ('committed')"
            ).result(timeout=1)
        finally:
            resume_ranking.set()
        _assert_refund_results(pending.result(timeout=2))


def test_sqlite_search_does_not_start_later_arms_after_fatal_failure(
    search_client, monkeypatch
):
    client, storage = search_client
    monkeypatch.setattr(
        storage,
        "search_agent_playbooks",
        Mock(side_effect=StorageError("simulated storage failure")),
    )
    user_arm = Mock()
    monkeypatch.setattr(storage, "search_user_playbooks", user_arm)
    response = _search_refund(client, "fts")
    assert response.status_code == 503, response.text
    user_arm.assert_not_called()


@pytest.mark.parametrize("search_client", ["1"], indirect=True)
def test_expired_sqlite_request_stops_vector_ranking(search_client, monkeypatch):
    client, storage = search_client
    storage.add_user_profile(
        "owner",
        [
            UserProfile(
                user_id="owner",
                profile_id="p2",
                content="second refund procedure",
                last_modified_timestamp=int(datetime.now(UTC).timestamp()),
                generated_from_request_id="r2",
                profile_time_to_live=ProfileTimeToLive.INFINITY,
            )
        ],
    )
    first_row, allow_ranking, exit_ranking = Event(), Event(), Event()
    original_rank = _search._vector_rank_rows
    similarity = Mock()

    def hold_similarity(*_):
        first_row.set()
        assert allow_ranking.wait(3)
        return 1.0

    def observe_ranking(*args, **kwargs):
        try:
            return original_rank(*args, **kwargs)
        except search_runtime.SearchDeadlineError:
            exit_ranking.set()
            raise

    similarity.side_effect = hold_similarity
    monkeypatch.setattr(_search, "_vector_rank_rows", observe_ranking)
    monkeypatch.setattr(_search_ranking, "_cosine_similarity", similarity)
    with ThreadPoolExecutor(max_workers=1) as caller:
        pending = caller.submit(_search_refund, client, "vector")
        try:
            assert first_row.wait(1)
            response = pending.result(timeout=3)
            assert response.status_code == 504, response.text
        finally:
            allow_ranking.set()
        assert exit_ranking.wait(1)
    assert similarity.call_count == 1


@pytest.mark.parametrize("search_client", ["1"], indirect=True)
def test_expired_sqlite_request_interrupts_active_select(search_client, monkeypatch):
    client, storage = search_client
    statement_started, reader_stopped = Event(), Event()
    original_search = storage.search_user_profile
    long_select = """
        WITH RECURSIVE ticks(n) AS (
            VALUES (1) UNION ALL SELECT n+1 FROM ticks WHERE n < 50000000
        )
        SELECT SUM(n) FROM ticks
    """

    def trace(statement):
        if statement == long_select:
            statement_started.set()

    def slow_search(*_args, **_kwargs):
        try:
            storage._fetchall(long_select)
        except search_runtime.SearchDeadlineError:
            reader_stopped.set()
            raise
        raise AssertionError("The active SELECT finished without cancellation")

    # An active SELECT must honor the deadline even when the generic
    # cancellation executor cannot allocate a slot.
    cancel_slots = Mock()
    cancel_slots.acquire.return_value = False
    monkeypatch.setattr(search_runtime, "_cancel_slots", cancel_slots)
    monkeypatch.setattr(storage, "search_user_profile", slow_search)
    storage.conn.set_trace_callback(trace)
    try:
        with ThreadPoolExecutor(max_workers=1) as caller:
            pending = caller.submit(_search_refund, client, "fts")
            assert statement_started.wait(1)
            response = pending.result(timeout=3)
            assert response.status_code == 504, response.text
            assert reader_stopped.wait(1)
    finally:
        storage.conn.set_trace_callback(None)
    monkeypatch.setattr(storage, "search_user_profile", original_search)
    _assert_refund_results(_search_refund(client, "fts"))


@pytest.mark.parametrize("search_client", ["1"], indirect=True)
def test_expired_sqlite_request_releases_file_lock_wait(search_client, monkeypatch):
    client, storage = search_client
    storage.conn.execute("PRAGMA journal_mode=DELETE")
    storage.conn.execute("PRAGMA busy_timeout=4200")
    original_search = storage.search_user_profile
    stopped = Event()

    def observed_search(*args, **kwargs):
        try:
            return original_search(*args, **kwargs)
        finally:
            stopped.set()

    monkeypatch.setattr(storage, "search_user_profile", observed_search)
    with (
        closing(sqlite3.connect(storage.db_path)) as another_connection,
        ThreadPoolExecutor(max_workers=1) as caller,
    ):
        another_connection.execute("BEGIN EXCLUSIVE")
        try:
            response = caller.submit(_search_refund, client, "fts").result(timeout=3)
            assert response.status_code == 504, response.text
            assert stopped.wait(1), "SQLite remained in its file-lock busy wait"
        finally:
            another_connection.rollback()
    assert storage.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 4200
    _assert_refund_results(_search_refund(client, "fts"))
