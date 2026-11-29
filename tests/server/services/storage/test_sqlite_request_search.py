"""Bounded HTTP search shares the existing SQLite connection with writers."""

from concurrent.futures import ThreadPoolExecutor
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
from reflexio.server.api import create_app
from reflexio.server.services import unified_search_service
from reflexio.server.services.storage.error import StorageError
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.storage.sqlite_storage.profiles import _search


@pytest.fixture
def search_client(tmp_path, monkeypatch):
    embedding = [1.0, *([0.0] * 511)]
    monkeypatch.setattr(SQLiteStorage, "_get_embedding", lambda *_: embedding)
    monkeypatch.setattr(
        unified_search_service,
        "_get_cached_query_embedding",
        lambda *_, **__: embedding,
    )
    monkeypatch.setenv("REFLEXIO_SEARCH_TIMEOUT_SECONDS", "1")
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
