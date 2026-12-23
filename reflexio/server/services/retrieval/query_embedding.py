"""Query embedding for search: the process-wide query-vector cache and the
deadline-bounded call to the storage embedder.

``embed_query`` is the single entry point. It owns the cache key (tenancy
sensitive: it is scoped to one storage instance), the TTL and memory-pressure
eviction, and waiting on the embedder within the request's model-call budget.
The caller supplies how the call is admitted to its worker pool, and handles
failures (unified search degrades to FTS).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from array import array
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from functools import partial
from itertools import count
from math import inf
from struct import calcsize
from sys import getsizeof
from typing import TYPE_CHECKING, Any, cast

from cachetools import TLRUCache

from reflexio.server import search_runtime
from reflexio.server.llm.call_deadline import (
    CallDeadlineExceededError,
    remaining_call_time,
)
from reflexio.server.operation_limiter import available_memory_for_optional_work

if TYPE_CHECKING:
    from reflexio.server.services.storage.storage_base import BaseStorage

logger = logging.getLogger(__name__)

#: Submits a query-embedding call to the search worker pool; returns None,
#: submitting nothing, when query embeddings already hold their share.
QueryEmbeddingAdmission = Callable[[Callable[[], object]], "Future[Any] | None"]


class QueryEmbeddingCapacityError(RuntimeError):
    """Query embeddings already hold every search worker they may use."""


_EMBEDDING_CACHE_TTL_SECONDS = max(
    0, int(os.getenv("REFLEXIO_QUERY_EMBEDDING_CACHE_TTL_SECONDS", "300") or "300")
)


_QueryVectorKey = tuple[object, str, int, bytes]


@dataclass(frozen=True, slots=True)
class _QueryVector:
    payload: bytes
    expires_at: float
    retained_bytes: int


_QUERY_VECTOR_OVERHEAD = getsizeof(_QueryVector(b"", 0, 0)) + getsizeof(b"")
_VECTOR_VALUE_BYTES = calcsize("d")
# Amortize pressure reads on traffic that does not admit a vector. Admissions
# already take a fresh sample and do not rely on the periodic check.
_QUERY_CACHE_PRESSURE_CHECK_SECONDS = 1.0
_embedding_cache_next_pressure_check = 0.0
_embedding_cache_check_running = False
_embedding_cache_observations = count(1)
_embedding_cache_applied_observation = 0
_embedding_cache_lock = threading.Lock()
_embedding_cache: TLRUCache[_QueryVectorKey, _QueryVector] = TLRUCache(
    maxsize=inf,
    ttu=lambda _key, entry, _now: entry.expires_at,
    timer=lambda: time.monotonic(),
    getsizeof=lambda entry: entry.retained_bytes,
)


def embed_query(
    storage: BaseStorage,
    query: str,
    *,
    admit: QueryEmbeddingAdmission,
) -> list[float]:
    """Return the query vector for ``query``, reusing a cached one when available.

    The cache key is ``(storage._query_embedding_cache_identity,
    storage.embedding_model_name, embedding_dimensions, sha256(query))``: a
    vector is reused only within one storage instance's lifetime, for the exact
    raw query text (no case folding or whitespace collapsing). Neither the
    storage nor the raw query is retained. Vectors expire after
    ``REFLEXIO_QUERY_EMBEDDING_CACHE_TTL_SECONDS`` (0 disables reuse) and are
    bounded in bytes by the memory left for optional work.

    On a miss the call goes to ``storage._get_embedding(query, purpose="query")``.
    Without a request search deadline it runs inline; under one it runs through
    ``admit`` and the caller waits only until the model-call deadline.

    Args:
        storage (BaseStorage): Storage whose embedder produces the vector.
        query (str): The (possibly reformulated) query text to embed.
        admit (QueryEmbeddingAdmission): Submits the call to the search worker
            pool, or returns None when query embeddings hold their share.

    Returns:
        list[float]: The query embedding, a fresh list the caller may mutate.
            An empty result from the embedder is returned and never cached.

    Raises:
        CallDeadlineExceededError: The model-call deadline has passed, or the
            embedding did not answer within it.
        QueryEmbeddingCapacityError: Query embeddings already hold their share
            of the search workers.
    """
    global _embedding_cache_next_pressure_check

    if _EMBEDDING_CACHE_TTL_SECONDS == 0:
        return _embed_within_budget(storage, query, admit)

    input_digest = hashlib.sha256(
        query.encode("utf-8", errors="surrogatepass")
    ).digest()
    # A model name is not a provider or tenant identity. Keep the exact query
    # digest and the owner's token, which does not retain the store.
    key = (
        storage._query_embedding_cache_identity,
        storage.embedding_model_name,
        int(getattr(storage, "embedding_dimensions", 0) or 0),
        input_digest,
    )
    expires_at = time.monotonic() + _EMBEDDING_CACHE_TTL_SECONDS
    with _embedding_cache_lock, _embedding_cache.timer as now:
        _embedding_cache.expire()
        cached = _embedding_cache.get(key)
        pressure_check_due = now >= _embedding_cache_next_pressure_check
    if cached is not None:
        if pressure_check_due:
            _schedule_query_cache_pressure_check()
        return list(memoryview(cached.payload).cast("d"))

    embedding = _embed_within_budget(storage, query, admit)
    if not embedding:
        _schedule_query_cache_pressure_check()
        return embedding

    observation, room = _observe_query_cache_budget()
    cost = (
        _QUERY_VECTOR_OVERHEAD
        + getsizeof(key)
        + getsizeof(input_digest)
        + len(embedding) * _VECTOR_VALUE_BYTES
    )
    with _embedding_cache_lock, _embedding_cache.timer as now:
        keep = cost <= room and now < expires_at and key not in _embedding_cache
        if not _apply_query_cache_budget(observation, room - cost if keep else room):
            return embedding
        _embedding_cache_next_pressure_check = now + _QUERY_CACHE_PRESSURE_CHECK_SECONDS
        if keep:
            _embedding_cache[key] = _QueryVector(
                array("d", embedding).tobytes(), expires_at, cost
            )
    return embedding


def _embed_within_budget(
    storage: BaseStorage, query: str, admit: QueryEmbeddingAdmission
) -> list[float]:
    """Embed a search query, waiting no longer than Phase A's budget allows.

    The provider's own timeouts are per transport phase (an HTTP client bounds
    connect and read separately), so a slow connect followed by a stalled read
    can outlast the budget they were each given. Under a search deadline the
    call therefore runs on the search worker pool and the request waits for it
    only until the model-call deadline (unified search's ``_phase_a_model_budget``). A worker
    that has not answered by then is left running but stays tracked by the
    request scope, which keeps admission until it exits; the search proceeds to
    the FTS fallback. Such a worker is held until the provider returns, so
    ``admit`` admits query embeddings only within their share of the pool,
    keeping workers for retrieval. Query reformulation needs no such wrapper:
    its completion already runs in a child process killed at the same deadline.

    Args:
        query (str): The (possibly reformulated) query text to embed.
        storage (BaseStorage): Storage whose embedder produces the vector.
        admit (QueryEmbeddingAdmission): Submits the call to the search worker
            pool, or returns None when query embeddings hold their share.

    Returns:
        list[float]: The query embedding.

    Raises:
        CallDeadlineExceededError: The embedding did not answer within the budget.
        QueryEmbeddingCapacityError: Query embeddings already hold their share
            of the search workers (``admit`` returned None).
    """
    embed = partial(storage._get_embedding, query, purpose="query")  # type: ignore[reportAttributeAccessIssue]
    scope = search_runtime.current()
    if scope is None or scope.deadline is None:
        return embed()
    # Spend no worker on an already-expired Phase A budget.
    remaining_call_time(search_runtime.remaining(inf))
    future = admit(embed)
    if future is None:
        raise QueryEmbeddingCapacityError(
            "Query embeddings hold their share of the search workers"
        )
    try:
        return cast(
            "list[float]",
            future.result(timeout=remaining_call_time(search_runtime.remaining(inf))),
        )
    except FuturesTimeoutError as error:
        # ``concurrent.futures.TimeoutError`` is the builtin ``TimeoutError``:
        # re-raise a timeout the embedder itself raised unchanged. The wait's
        # own timeout stays a budget expiry even if the work finished since.
        if future.done() and not future.cancelled() and future.exception() is error:
            raise
        raise CallDeadlineExceededError(
            "Query embedding did not answer within the Phase A budget"
        ) from None


def _observe_query_cache_budget() -> tuple[int, int]:
    """Order the observation before reading host memory outside the cache lock."""
    with _embedding_cache_lock:
        observation = next(_embedding_cache_observations)
    return observation, available_memory_for_optional_work() or 0


def _apply_query_cache_budget(observation: int, remaining: int) -> bool:
    """Trim to a new budget while holding the cache lock."""
    global _embedding_cache_applied_observation

    if observation <= _embedding_cache_applied_observation:
        return False
    _embedding_cache_applied_observation = observation
    while _embedding_cache.currsize > remaining:
        _embedding_cache.popitem()
    return True


def _check_query_cache_pressure() -> None:
    global _embedding_cache_check_running

    try:
        observation, room = _observe_query_cache_budget()
        with _embedding_cache_lock, _embedding_cache.timer:
            _apply_query_cache_budget(observation, room)
    finally:
        with _embedding_cache_lock:
            _embedding_cache_check_running = False


def _schedule_query_cache_pressure_check() -> None:
    """Schedule at most one optional pressure read without waiting on the request."""
    global _embedding_cache_next_pressure_check, _embedding_cache_check_running

    if time.monotonic() < _embedding_cache_next_pressure_check:
        return
    with _embedding_cache_lock, _embedding_cache.timer as now:
        if (
            _embedding_cache_check_running
            or now < _embedding_cache_next_pressure_check
            or not _embedding_cache
        ):
            return
        _embedding_cache_check_running = True
        _embedding_cache_next_pressure_check = now + _QUERY_CACHE_PRESSURE_CHECK_SECONDS

    try:
        threading.Thread(
            target=_check_query_cache_pressure,
            name="reflexio-query-cache-pressure",
            daemon=True,
        ).start()
    except RuntimeError:
        with _embedding_cache_lock:
            _embedding_cache_check_running = False
        logger.debug(
            "Could not schedule optional query cache pressure check", exc_info=True
        )
