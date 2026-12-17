"""Query-vector reuse preserves the storage owner and the exact model input."""

import gc
import weakref
from typing import cast

import pytest

from reflexio.server.services.retrieval import query_embedding as search
from reflexio.server.services.storage.storage_base import BaseStorage
from reflexio.server.services.storage.storage_base._base import BaseStorageCore


class RecordingStorage(BaseStorageCore):
    embedding_model_name = "custom/model"
    embedding_dimensions = 2

    def __init__(self, result):
        super().__init__("same-org", base_dir="unused")
        self.result = result
        self.calls = []

    def _get_embedding(self, query, *, purpose):
        self.calls.append((query, purpose))
        return list(self.result)


def embed(storage, query):
    return search.embed_query(cast(BaseStorage, storage), query, admit=_no_pool)


def _no_pool(_embed):
    pytest.fail("Without a search deadline the embedding runs inline")


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch):
    search._embedding_cache.clear()
    monkeypatch.setattr(search, "_embedding_cache_next_pressure_check", 0.0)
    monkeypatch.setattr(search, "_embedding_cache_check_running", False)
    monkeypatch.setattr(search, "_embedding_cache_applied_observation", 0)
    monkeypatch.setattr(search, "_EMBEDDING_CACHE_TTL_SECONDS", 300)
    monkeypatch.setattr(search, "available_memory_for_optional_work", lambda: 1_000_000)
    yield
    search._embedding_cache.clear()


@pytest.fixture
def pressure_checked(monkeypatch):
    from threading import Event

    done = Event()
    owner = search._check_query_cache_pressure

    def check():
        try:
            owner()
        finally:
            done.set()

    monkeypatch.setattr(search, "_check_query_cache_pressure", check)
    return done


def test_storage_instances_with_same_model_and_org_do_not_share_vectors():
    first = RecordingStorage([1.0, 0.0])
    second = RecordingStorage([0.0, 1.0])
    assert embed(first, "query") == [1.0, 0.0]
    assert embed(second, "query") == [0.0, 1.0]
    assert second.calls == [("query", "query")]
    assert embed(first, "query") == [1.0, 0.0]
    assert len(first.calls) == 1


@pytest.mark.parametrize("other", ["US", " us", "us ", "uS", "us\n"])
def test_distinct_raw_model_inputs_are_not_equivalent(other):
    storage = RecordingStorage([1.0, 0.0])
    assert embed(storage, "us") == [1.0, 0.0]
    storage.result = [0.0, 1.0]
    assert embed(storage, other) == [0.0, 1.0]
    assert storage.calls == [("us", "query"), (other, "query")]


def test_cache_does_not_retain_storage_or_share_mutable_results():
    storage = RecordingStorage([1.0, 0.0])
    reference = weakref.ref(storage)
    first = embed(storage, "query")
    first[0] = 99.0
    second = embed(storage, "query")
    assert second == [1.0, 0.0]
    second[0] = 88.0
    assert embed(storage, "query") == [1.0, 0.0]
    del storage
    gc.collect()
    assert reference() is None
    assert len(search._embedding_cache) == 1


def test_cache_does_not_retain_the_callers_raw_query():
    class Query(str):
        pass

    storage = RecordingStorage([1.0, 0.0])
    query = Query("private query " * 1000)
    reference = weakref.ref(query)
    embed(storage, query)
    storage.calls.clear()
    del query
    gc.collect()
    assert reference() is None
    assert len(search._embedding_cache) == 1


def test_expiry_and_disabled_reuse_still_follow_operator_policy(
    monkeypatch, pressure_checked
):
    from types import SimpleNamespace

    clock = [0.0]
    monkeypatch.setattr(search, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(search, "_EMBEDDING_CACHE_TTL_SECONDS", 8)
    storage = RecordingStorage([1.0, 0.0])
    embed(storage, "query")
    clock[0] = 7.0
    embed(storage, "query")
    assert pressure_checked.wait(2)
    assert len(storage.calls) == 1
    clock[0] = 9.0
    embed(storage, "query")
    assert len(storage.calls) == 2
    monkeypatch.setattr(search, "_EMBEDDING_CACHE_TTL_SECONDS", 0)
    embed(storage, "query")
    embed(storage, "query")
    assert len(storage.calls) == 4


def test_expired_vectors_are_released_if_the_next_embedding_is_empty(monkeypatch):
    from types import SimpleNamespace

    from cachetools import Cache

    clock = [0.0]
    monkeypatch.setattr(search, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    storage = RecordingStorage([1.0, 0.0])
    embed(storage, "warm")
    assert Cache.currsize.__get__(search._embedding_cache) > 0
    clock[0] = 301.0
    storage.result = []
    assert embed(storage, "outage") == []
    assert Cache.currsize.__get__(search._embedding_cache) == 0


def test_byte_budget_preserves_lru_order_across_storage_owners(monkeypatch):
    first = RecordingStorage([1.0, 0.0])
    second = RecordingStorage([0.0, 1.0])
    embed(first, "a")
    room = search._embedding_cache.currsize * 2
    monkeypatch.setattr(search, "available_memory_for_optional_work", lambda: room)
    embed(second, "b")
    embed(first, "a")  # b is now least recently used.
    embed(second, "c")
    assert len(search._embedding_cache) == 2
    embed(first, "a")
    assert len(first.calls) == 1
    embed(second, "b")
    assert len(second.calls) == 3


def test_pressure_releases_cached_vectors_and_serves_uncached(monkeypatch):
    owner = RecordingStorage([1.0, 0.0])
    assert embed(owner, "warm") == [1.0, 0.0]
    monkeypatch.setattr(search, "available_memory_for_optional_work", lambda: 0)
    assert embed(owner, "cold") == [1.0, 0.0]
    assert not search._embedding_cache
    assert embed(owner, "warm") == [1.0, 0.0]
    assert owner.calls == [("warm", "query"), ("cold", "query"), ("warm", "query")]


@pytest.mark.parametrize("response", ["hit", "empty"])
def test_pressure_reclaims_without_successful_admission(
    monkeypatch, response, pressure_checked
):
    from types import SimpleNamespace

    clock = [0.0]
    samples = []
    room = [1_000_000]

    def sample():
        samples.append(clock[0])
        return room[0]

    monkeypatch.setattr(search, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(search, "available_memory_for_optional_work", sample)
    storage = RecordingStorage([1.0, 0.0])
    assert embed(storage, "warm") == [1.0, 0.0]
    for _ in range(10):
        assert embed(storage, "warm") == [1.0, 0.0]
    assert samples == [0.0]

    room[0] = 0
    clock[0] = 2.0
    storage.result = []
    if response == "hit":
        assert embed(storage, "warm") == [1.0, 0.0]
        assert storage.calls == [("warm", "query")]
    else:
        assert embed(storage, "missing") == []
    assert pressure_checked.wait(2.0)
    assert not search._embedding_cache
    assert samples == [0.0, 2.0]


@pytest.mark.parametrize("concurrent_admission", [False, True])
def test_initiating_hit_does_not_wait_for_or_apply_superseded_pressure(
    monkeypatch, concurrent_admission, pressure_checked
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    clock = [0.0]
    started, release = Event(), Event()
    warm = RecordingStorage([1.0, 0.0])
    monkeypatch.setattr(search, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    assert embed(warm, "warm") == [1.0, 0.0]
    clock[0] = 2.0
    samples = []

    def sample():
        samples.append(clock[0])
        if len(samples) == 1:
            started.set()
            assert release.wait(5)
            return 0
        return 1_000_000

    monkeypatch.setattr(search, "available_memory_for_optional_work", sample)
    with ThreadPoolExecutor(max_workers=1) as executor:
        trigger = executor.submit(embed, warm, "warm")
        try:
            assert started.wait(2)
            assert trigger.result(timeout=1) == [1.0, 0.0]
            clock[0] = 4.0
            assert embed(warm, "warm") == [1.0, 0.0]
            assert samples == [2.0]
            if concurrent_admission:
                assert embed(warm, "newly admitted") == [1.0, 0.0]
                assert samples == [2.0, 4.0]
        finally:
            release.set()

    assert pressure_checked.wait(2)
    assert len(search._embedding_cache) == (2 if concurrent_admission else 0)
    if concurrent_admission:
        assert embed(warm, "newly admitted") == [1.0, 0.0]
        assert warm.calls == [("warm", "query"), ("newly admitted", "query")]


def test_delayed_worker_samples_after_a_concurrent_admission(
    monkeypatch, pressure_checked
):
    from threading import Event
    from types import SimpleNamespace

    clock = [0.0]
    parked, release = Event(), Event()
    room = [1_000_000]
    monkeypatch.setattr(search, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(search, "available_memory_for_optional_work", lambda: room[0])
    storage = RecordingStorage([1.0, 0.0])
    assert embed(storage, "warm") == [1.0, 0.0]
    owner = search._check_query_cache_pressure

    def delayed_check():
        parked.set()
        assert release.wait(2.0)
        owner()

    monkeypatch.setattr(search, "_check_query_cache_pressure", delayed_check)
    clock[0] = 2.0
    assert embed(storage, "warm") == [1.0, 0.0]
    try:
        assert parked.wait(2.0)
        assert embed(storage, "admission") == [1.0, 0.0]
        room[0] = 0
    finally:
        release.set()
    assert pressure_checked.wait(2.0)
    assert not search._embedding_cache


@pytest.mark.parametrize("pressure_finishes_first", [False, True])
def test_later_memory_observation_wins_regardless_of_completion_order(
    monkeypatch, pressure_checked, pressure_finishes_first
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    clock = [0.0]
    old_started, new_started = Event(), Event()
    release_old, release_new = Event(), Event()
    storage = RecordingStorage([1.0, 0.0])
    monkeypatch.setattr(search, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    assert embed(storage, "warm") == [1.0, 0.0]
    clock[0] = 2.0

    def sample():
        if not old_started.is_set():
            old_started.set()
            assert release_old.wait(3)
            return 1_000_000
        new_started.set()
        assert release_new.wait(3)
        return 0

    monkeypatch.setattr(search, "available_memory_for_optional_work", sample)
    with ThreadPoolExecutor(max_workers=1) as executor:
        admission = executor.submit(embed, storage, "miss")
        try:
            assert old_started.wait(2)
            assert embed(storage, "warm") == [1.0, 0.0]
            assert new_started.wait(2)
            if pressure_finishes_first:
                release_new.set()
                assert pressure_checked.wait(2)
                assert not search._embedding_cache
            else:
                release_old.set()
                assert admission.result(timeout=2) == [1.0, 0.0]
        finally:
            release_old.set()
            release_new.set()
        assert admission.result(timeout=2) == [1.0, 0.0]
    assert pressure_checked.wait(2)
    assert not search._embedding_cache


def test_oversize_vector_does_not_evict_a_useful_entry(monkeypatch):
    small = RecordingStorage([1.0, 0.0])
    large = RecordingStorage([0.0] * 512)
    embed(small, "warm")
    room = search._embedding_cache.currsize
    monkeypatch.setattr(search, "available_memory_for_optional_work", lambda: room)

    def unexpected_pack(*_args):
        pytest.fail("An oversize vector should not be packed")

    monkeypatch.setattr(search, "array", unexpected_pack)
    assert embed(large, "cold") == [0.0] * 512
    assert embed(small, "warm") == [1.0, 0.0]
    assert small.calls == [("warm", "query")]


def test_sqlite_adapters_use_their_own_embedding_client(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from reflexio.models.config_schema import LLMConfig
    from reflexio.server.services.storage.sqlite_storage import SQLiteStorage

    stores = [
        SQLiteStorage(
            "same-org",
            db_path=str(tmp_path / f"{index}.db"),
            llm_config=LLMConfig(embedding_model_name="text-embedding-3-small"),
        )
        for index in range(2)
    ]
    try:
        clients = []
        for index, storage in enumerate(stores):
            vector = [float(index), 1.0] + [0.0] * (storage.embedding_dimensions - 2)
            client = Mock(return_value=vector)
            monkeypatch.setattr(storage.llm_client, "get_embedding", client)
            clients.append(client)
        assert embed(stores[0], "query")[:2] == [0.0, 1.0]
        assert embed(stores[1], "query")[:2] == [1.0, 1.0]
        assert embed(stores[0], "query")[:2] == [0.0, 1.0]
        from reflexio.models.api_schema.retriever_schema import UnifiedSearchRequest
        from reflexio.models.config_schema import SearchMode
        from reflexio.server.services.unified_search_service import (
            run_unified_search,
        )

        for storage in stores:
            result = run_unified_search(
                request=UnifiedSearchRequest(
                    query="query",
                    entity_types=["profiles"],
                    search_mode=SearchMode.VECTOR,
                    enable_reformulation=False,
                ),
                org_id="same-org",
                storage=storage,
                llm_client=storage.llm_client,
                prompt_manager=Mock(),
            )
            assert result.success
        for client in clients:
            client.assert_called_once()
    finally:
        for storage in stores:
            storage.conn.close()
