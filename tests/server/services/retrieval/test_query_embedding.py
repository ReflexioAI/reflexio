"""``embed_query`` at its interface: cache scope, key identity, deadline and admission."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, cast

import pytest

from reflexio.server import search_runtime
from reflexio.server.llm.call_deadline import (
    CallDeadlineExceededError,
    model_deadline,
)
from reflexio.server.services.retrieval import query_embedding
from reflexio.server.services.retrieval.query_embedding import (
    QueryEmbeddingCapacityError,
    embed_query,
)
from reflexio.server.services.storage.storage_base import BaseStorage
from reflexio.server.services.storage.storage_base._base import BaseStorageCore


class _Storage(BaseStorageCore):
    embedding_model_name = "custom/model"
    embedding_dimensions: int | None = 2

    def __init__(self, org_id: str, result: list[float]) -> None:
        super().__init__(org_id, base_dir="unused")
        self.result = result
        self.calls: list[tuple[str, str]] = []

    def _get_embedding(self, query: str, *, purpose: str) -> list[float]:
        self.calls.append((query, purpose))
        return list(self.result)


def _inline_only(_embed: Callable[[], object]) -> Future[Any] | None:
    pytest.fail("Without a search deadline the embedding runs inline")


def _embed(
    storage: _Storage,
    query: str,
    admit: Callable[[Callable[[], object]], Future[Any] | None] = _inline_only,
) -> list[float]:
    return embed_query(cast(BaseStorage, storage), query, admit=admit)


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    query_embedding._embedding_cache.clear()
    monkeypatch.setattr(query_embedding, "_embedding_cache_next_pressure_check", 0.0)
    monkeypatch.setattr(query_embedding, "_embedding_cache_check_running", False)
    monkeypatch.setattr(query_embedding, "_embedding_cache_applied_observation", 0)
    monkeypatch.setattr(query_embedding, "_EMBEDDING_CACHE_TTL_SECONDS", 300)
    monkeypatch.setattr(
        query_embedding, "available_memory_for_optional_work", lambda: 1_000_000
    )
    yield
    query_embedding._embedding_cache.clear()


@contextmanager
def _search_deadline(seconds_from_now: float) -> Iterator[None]:
    """Install a request search deadline and the matching model-call deadline."""
    scope = search_runtime.SearchScope()
    deadline = time.monotonic() + seconds_from_now
    scope.deadline = deadline
    token = search_runtime._scope.set(scope)
    try:
        with model_deadline(deadline):
            yield
    finally:
        search_runtime._scope.reset(token)


# --- cache scope -------------------------------------------------------------


def test_each_tenant_and_project_store_misses_once_then_hits() -> None:
    tenant_a = _Storage("org-a", [1.0, 0.0])
    tenant_b = _Storage("org-b", [0.0, 1.0])
    # Another project of tenant A is served by its own storage instance.
    tenant_a_other_project = _Storage("org-a", [0.5, 0.5])

    assert _embed(tenant_a, "q") == [1.0, 0.0]
    assert _embed(tenant_b, "q") == [0.0, 1.0]
    assert _embed(tenant_a_other_project, "q") == [0.5, 0.5]
    assert _embed(tenant_a, "q") == [1.0, 0.0]
    assert _embed(tenant_b, "q") == [0.0, 1.0]
    assert _embed(tenant_a_other_project, "q") == [0.5, 0.5]

    assert tenant_a.calls == [("q", "query")]
    assert tenant_b.calls == [("q", "query")]
    assert tenant_a_other_project.calls == [("q", "query")]
    assert len(query_embedding._embedding_cache) == 3


# --- key identity ------------------------------------------------------------


@pytest.mark.parametrize("query", ["what did we decide", "Ünïcode \ud800 tail"])
def test_cache_key_is_the_pre_move_format(query: str) -> None:
    """The key is byte-identical to the one unified search built before the move.

    ``(storage identity token, model name, int(dimensions), sha256(query
    encoded utf-8 with surrogatepass))``. The token scopes vectors to one
    storage instance, so this is the tenancy boundary of the cache.
    """
    storage = _Storage("org-key", [1.0, 0.0])
    _embed(storage, query)

    expected = (
        storage._query_embedding_cache_identity,
        "custom/model",
        2,
        hashlib.sha256(query.encode("utf-8", errors="surrogatepass")).digest(),
    )
    assert list(query_embedding._embedding_cache.keys()) == [expected]
    (key,) = query_embedding._embedding_cache.keys()
    assert key[0] is storage._query_embedding_cache_identity
    assert type(key[2]) is int
    assert type(key[3]) is bytes


def test_missing_dimensions_key_as_zero_and_dimensions_split_the_cache() -> None:
    storage = _Storage("org-dims", [1.0, 0.0])
    storage.embedding_dimensions = None
    _embed(storage, "q")
    storage.embedding_dimensions = 2
    _embed(storage, "q")

    assert [key[2] for key in query_embedding._embedding_cache] == [0, 2]
    assert len(storage.calls) == 2


# --- deadline ----------------------------------------------------------------


def test_expired_model_deadline_spends_no_worker_and_no_provider_call() -> None:
    storage = _Storage("org-expired", [1.0, 0.0])
    admitted: list[object] = []

    def admit(fn: Callable[[], object]) -> Future[Any] | None:
        admitted.append(fn)
        return None

    with (
        _search_deadline(10.0),
        model_deadline(time.monotonic() - 1),
        pytest.raises(CallDeadlineExceededError),
    ):
        _embed(storage, "q", admit=admit)

    assert admitted == []
    assert storage.calls == []
    assert not query_embedding._embedding_cache


def test_expired_search_deadline_raises_before_admission() -> None:
    storage = _Storage("org-expired-search", [1.0, 0.0])
    admitted: list[object] = []

    def admit(fn: Callable[[], object]) -> Future[Any] | None:
        admitted.append(fn)
        return None

    with _search_deadline(-1.0), pytest.raises(search_runtime.SearchDeadlineError):
        _embed(storage, "q", admit=admit)

    assert admitted == []
    assert storage.calls == []


# --- budget and executor path -----------------------------------------------


def test_under_a_deadline_the_call_runs_through_admit_and_is_cached() -> None:
    storage = _Storage("org-admit", [1.0, 0.0])
    admitted: list[object] = []

    with ThreadPoolExecutor(max_workers=1) as pool, _search_deadline(5.0):

        def admit(fn: Callable[[], object]) -> Future[Any] | None:
            admitted.append(fn)
            return pool.submit(fn)

        assert _embed(storage, "q", admit=admit) == [1.0, 0.0]
        # A hit is served from the cache without spending a worker.
        assert _embed(storage, "q", admit=admit) == [1.0, 0.0]

    assert len(admitted) == 1
    assert storage.calls == [("q", "query")]


def test_full_share_refuses_without_calling_the_provider() -> None:
    storage = _Storage("org-full", [1.0, 0.0])

    with _search_deadline(5.0), pytest.raises(QueryEmbeddingCapacityError):
        _embed(storage, "q", admit=lambda _fn: None)

    assert storage.calls == []
    assert not query_embedding._embedding_cache


def test_wait_stops_at_the_model_deadline_and_leaves_the_worker_running() -> None:
    storage = _Storage("org-hang", [1.0, 0.0])
    release = threading.Event()

    def hang(*_args: Any, **_kwargs: Any) -> list[float]:
        release.wait(5)
        return [1.0, 0.0]

    storage._get_embedding = hang  # type: ignore[method-assign]
    futures: list[Future[Any]] = []
    with ThreadPoolExecutor(max_workers=1) as pool:

        def admit(fn: Callable[[], object]) -> Future[Any] | None:
            futures.append(pool.submit(fn))
            return futures[-1]

        started = time.monotonic()
        try:
            with (
                _search_deadline(0.3),
                pytest.raises(CallDeadlineExceededError) as raised,
            ):
                _embed(storage, "q", admit=admit)
            assert time.monotonic() - started < 2
            assert raised.value.__cause__ is None
            assert not futures[0].done()
        finally:
            release.set()
    assert not query_embedding._embedding_cache


def test_a_timeout_raised_by_the_embedder_is_reraised_unchanged() -> None:
    storage = _Storage("org-own-timeout", [1.0, 0.0])
    own = TimeoutError("provider timed out")

    def fail(*_args: Any, **_kwargs: Any) -> list[float]:
        raise own

    storage._get_embedding = fail  # type: ignore[method-assign]
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        _search_deadline(5.0),
        pytest.raises(TimeoutError) as raised,
    ):
        _embed(storage, "q", admit=pool.submit)

    assert raised.value is own


def test_empty_embedding_is_returned_and_not_cached() -> None:
    storage = _Storage("org-empty", [])

    assert _embed(storage, "q") == []
    assert _embed(storage, "q") == []

    assert len(storage.calls) == 2
    assert not query_embedding._embedding_cache
