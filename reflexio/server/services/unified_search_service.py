"""
Unified search service that searches across all entity types in parallel.

Executes in two phases:
  Phase A: Query reformulation + embedding generation (sequential)
  Phase B: Entity searches across profiles, agent playbooks, user playbooks (parallel)
"""

from __future__ import annotations

import contextvars
import hashlib
import logging
import os
import threading
import time
from array import array
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from itertools import count
from math import inf
from struct import calcsize
from sys import getsizeof
from typing import TYPE_CHECKING, Any, cast

from cachetools import TLRUCache

from reflexio.models.api_schema.retriever_schema import (
    ConversationTurn,
    ReformulationResult,
    SearchAgentPlaybookRequest,
    SearchUserPlaybookRequest,
    SearchUserProfileRequest,
    UnifiedSearchRequest,
    UnifiedSearchResponse,
)
from reflexio.models.api_schema.service_schemas import (
    AgentPlaybook,
    PlaybookStatus,
    UserPlaybook,
    UserProfile,
)
from reflexio.models.config_schema import (
    RetrievalFloorConfig,
    SearchMode,
    SearchOptions,
)
from reflexio.server import search_runtime
from reflexio.server.llm.call_deadline import (
    CallDeadlineExceededError,
    model_deadline,
    remaining_call_time,
)
from reflexio.server.llm.embedding_policy import is_multilingual_e5_model
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.llm.rerank.common import reranker_enabled
from reflexio.server.operation_limiter import available_memory_for_optional_work
from reflexio.server.ops_log import get_ops_logger
from reflexio.server.prompt.prompt_manager import PromptManager
from reflexio.server.services.embedding_text import resolve_retrieval_threshold
from reflexio.server.services.offline_tuner.profile.records import (
    PROVISIONAL_PROFILE_FEATURE,
)
from reflexio.server.services.pre_retrieval import QueryReformulator
from reflexio.server.services.profile.attention import (
    candidate_attention,
    record_accepted_profiles,
    storage_snapshot,
)
from reflexio.server.services.retrieval.agent_selection import select_agent_playbooks
from reflexio.server.services.retrieval.judge_client import call_jev, judge_mode
from reflexio.server.services.retrieval.native_selection import NativePlan, select
from reflexio.server.services.retrieval.profile_selection import select_profiles
from reflexio.server.services.retrieval.recency import (
    RecencyConfig,
    ScoredItem,
    additive_penalty,
    decay_for_item,
    multiplicative_factor,
)
from reflexio.server.services.retrieval.relevance_floor import apply_relevance_floors
from reflexio.server.services.retrieval.session_dedup import (
    EntityKey,
    session_seen_cache,
)
from reflexio.server.services.retrieval.temporal import (
    freshness_collapse,
    sort_by_recency,
    window_bounds,
)
from reflexio.server.services.retrieval.user_context_guard import (
    should_suppress_user_context,
)
from reflexio.server.services.retrieval.user_selection import select_user_playbooks
from reflexio.server.services.storage.error import ReadinessUnavailableError
from reflexio.server.services.storage.storage_base import (
    BaseStorage,
    storage_backend_name,
)
from reflexio.server.tracing import profile_step, set_span_data

if TYPE_CHECKING:
    from reflexio.server.api_endpoints.request_context import RequestContext

logger = logging.getLogger(__name__)
_ops_logger = get_ops_logger("search")
_DEFAULT_ENTITY_TYPES = frozenset({"profiles", "agent_playbooks", "user_playbooks"})
# Phase A's provider calls (query reformulation, query embedding) must stop this
# many seconds before the request's search deadline, so a hanging provider still
# leaves Phase B time to serve its fail-open answer (the original query, or FTS
# when the embedding failed) instead of a 504. FTS answers in ~150 ms in
# production; the rest is headroom for the remaining Phase B work. When less than
# this is left on arrival, Phase A makes no provider call and search goes straight
# to the fallback. This is the only Phase A sub-budget; see ``_phase_a_model_budget``.
SEARCH_FALLBACK_RESERVE_SECONDS = 1.0
# The same guarantee in worker capacity: a query embedding the request stopped
# waiting for keeps its search worker until the provider returns, so query
# embeddings together may hold all but this many workers, one Phase B fan-out
# (one per entity arm). A hanging provider therefore cannot starve the FTS
# fallback; an embedding that finds its share full is refused and the search
# degrades to FTS. See ``_embed_query_within_budget``.
_SEARCH_FALLBACK_RESERVE_WORKERS = len(_DEFAULT_ENTITY_TYPES)
_SOURCE_USER_PLAYBOOK_IDS_KEY = "_source_user_playbook_ids"
# Statuses returned for agent_playbooks when the caller does not pass an
# explicit ``agent_playbook_status_filter``. Excludes REJECTED so that a
# rejection in the dashboard immediately suppresses the playbook from search
# results — every consumer benefits without opting in. Callers that genuinely
# want REJECTED items (e.g. admin views) must pass the full list explicitly.
_DEFAULT_AGENT_PLAYBOOK_STATUSES: tuple[PlaybookStatus, ...] = (
    PlaybookStatus.APPROVED,
    PlaybookStatus.PENDING,
)


class QueryEmbeddingCapacityError(RuntimeError):
    """Query embeddings already hold every search worker they may use."""


class _SearchWorkerPool:
    """Keep speculative work out of the queue behind accepted work."""

    def __init__(self, max_workers: int, *, thread_name_prefix: str) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=thread_name_prefix
        )
        self._capacity = max_workers
        self._outstanding = 0
        self._reserved_outstanding = 0
        self._work_lock = threading.Lock()

    def submit[T](self, fn: Callable[[], T]) -> Future[T]:
        with self._work_lock:
            future = self._executor.submit(fn)
            self._outstanding += 1
        future.add_done_callback(self._release_work)
        return future

    def submit_if_idle[T](self, fn: Callable[[], T]) -> Future[T] | None:
        with self._work_lock:
            if self._outstanding >= self._capacity:
                return None
            future = self._executor.submit(fn)
            self._outstanding += 1
        future.add_done_callback(self._release_work)
        return future

    def submit_leaving_reserve[T](
        self, fn: Callable[[], T], *, reserve: int
    ) -> Future[T] | None:
        """Admit work that may outlive its caller's wait, keeping ``reserve`` free.

        Work admitted here (and still running, waited on or not) never holds
        more than ``capacity - reserve`` workers, so that many always remain
        for retrieval. Returns None, submitting nothing, when the share is full.

        Args:
            fn (Callable[[], T]): The work to run.
            reserve (int): Workers this class of work must leave to others.

        Returns:
            Future[T] | None: The submitted work, or None when refused.
        """
        with self._work_lock:
            if self._reserved_outstanding >= self._capacity - reserve:
                return None
            future = self._executor.submit(fn)
            self._outstanding += 1
            self._reserved_outstanding += 1
        future.add_done_callback(self._release_reserved_work)
        return future

    def _release_work(self, _future: Future[Any]) -> None:
        with self._work_lock:
            self._outstanding -= 1

    def _release_reserved_work(self, _future: Future[Any]) -> None:
        with self._work_lock:
            self._outstanding -= 1
            self._reserved_outstanding -= 1


_SEARCH_FANOUT_MAX_WORKERS = max(
    1, int(os.getenv("REFLEXIO_SEARCH_FANOUT_WORKERS", "16") or "16")
)
_SEARCH_FANOUT_EXECUTOR = _SearchWorkerPool(
    max_workers=_SEARCH_FANOUT_MAX_WORKERS,
    thread_name_prefix="reflexio-search",
)
_ENV_SINGLE_RPC = "REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC"
# Working-pool floor for temporal reordering (freshness collapse / recency
# sort): matches the RecencyConfig default pool so the fresh version of a
# fact can be promoted even when it ranks below top_k on text relevance.
_TEMPORAL_POOL_SIZE = 20
# Session dedup widens the fetch pool so filtered-out (already served) items
# can be backfilled, but never by more than this many extra candidates.
_SESSION_DEDUP_FETCH_BUMP_CAP = 50
# Singular dedup kinds (session_dedup EntityKey vocabulary) — deliberately
# distinct from the plural request-level ``entity_types`` values.
_ENTITY_ID_ATTRS = {
    "profile": "profile_id",
    "user_playbook": "user_playbook_id",
    "agent_playbook": "agent_playbook_id",
}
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


def run_unified_search(
    request: UnifiedSearchRequest,
    org_id: str,
    storage: BaseStorage,
    llm_client: LiteLLMClient,
    prompt_manager: PromptManager,
    pre_retrieval_model_name: str | None = None,
    retrieval_floor: RetrievalFloorConfig | None = None,
    recency: RecencyConfig | None = None,
) -> UnifiedSearchResponse:
    with storage_snapshot(storage, request.user_id):
        return _run_unified_search(
            request=request,
            org_id=org_id,
            storage=storage,
            llm_client=llm_client,
            prompt_manager=prompt_manager,
            pre_retrieval_model_name=pre_retrieval_model_name,
            retrieval_floor=retrieval_floor,
            recency=recency,
        )


def _run_unified_search(
    request: UnifiedSearchRequest,
    org_id: str,
    storage: BaseStorage,
    llm_client: LiteLLMClient,
    prompt_manager: PromptManager,
    pre_retrieval_model_name: str | None = None,
    retrieval_floor: RetrievalFloorConfig | None = None,
    recency: RecencyConfig | None = None,
) -> UnifiedSearchResponse:
    """
    Search across all entity types (profiles, agent playbooks, user playbooks) in parallel.

    Phase A runs query reformulation and embedding generation sequentially.
    Phase B runs all entity searches in parallel using the results from Phase A.

    Args:
        request (UnifiedSearchRequest): The unified search request
        org_id (str): Organization ID (used for feature flag checks)
        storage: Storage instance (BaseStorage implementation)
        llm_client (LiteLLMClient): Shared LLM client instance
        prompt_manager (PromptManager): Prompt manager for query reformulator
        pre_retrieval_model_name (str, optional): Model name override for query reformulation.
            Caller should resolve this from organization configuration or provider defaults.

    Returns:
        UnifiedSearchResponse: Combined results from all entity types
    """
    scope = search_runtime.current()
    if scope is not None:
        with scope.lock:
            scope.requested_search_mode = request.search_mode.value
    if not request.query:
        return UnifiedSearchResponse(success=True, msg="No query provided")

    with profile_step("search.user_context_guard", entity_type="all") as span:
        suppress_user_context = should_suppress_user_context(request.query)
        span.set_data("suppressed", suppress_user_context)
    if suppress_user_context:
        requested_entity_types = set(request.entity_types or _DEFAULT_ENTITY_TYPES)
        effective_entity_types = requested_entity_types - {
            "profiles",
            "user_playbooks",
        }
        if not effective_entity_types:
            return UnifiedSearchResponse(success=True)
        request = request.model_copy(
            update={"entity_types": sorted(effective_entity_types)}
        )

    top_k = request.top_k if request.top_k is not None else 5
    threshold = resolve_retrieval_threshold(
        request.threshold,
        model_name=storage.embedding_model_name,
    )

    floor_cfg = retrieval_floor or RetrievalFloorConfig()
    floor_on = floor_cfg.candidate_pool_size > 0 and reranker_enabled()
    recency_on = bool(recency and recency.enabled)

    # --- Phase A: query reformulation (+ temporal signals) + embedding ---
    reformulation, embedding, embedding_failed = _run_phase_a(
        query=request.query,
        storage=storage,
        llm_client=llm_client,
        prompt_manager=prompt_manager,
        supports_embedding=storage.supports_embedding,
        conversation_history=request.conversation_history,
        enable_reformulation=bool(request.enable_reformulation),
        pre_retrieval_model_name=pre_retrieval_model_name,
        search_mode=request.search_mode,
    )
    reformulated_query = reformulation.standalone_query

    # Degrade-to-FTS: when embedding GENERATION failed (distinct from the
    # benign None cases), force the effective mode to FTS for the entire
    # Phase B fan-out. Storage then takes the zero-placeholder branch and
    # never re-embeds — closing the historical second-embed leak where a
    # None embedding + a vector/hybrid mode caused the storage layer to retry
    # the embed and raise unguarded. Benign None (FTS-only, unsupported)
    # leaves the requested mode untouched.
    effective_search_mode = request.search_mode
    if embedding_failed:
        effective_search_mode = SearchMode.FTS
        logger.warning(
            "event=search_degraded_to_fts reason=embedding_generation_failed "
            "backend=%s requested_mode=%s",
            storage_backend_name(storage),
            request.search_mode.value,
        )
    window_start, window_end = window_bounds(
        reformulation.start_days_ago, reformulation.end_days_ago
    )

    # Temporal reordering (freshness collapse / recency sort) happens after
    # relevance ranking, so it needs a wider working pool: the fresh version
    # of a fact may rank below top_k on text relevance alone. When signals
    # are present, fetch and rank a larger pool and cut to top_k only after
    # the temporal pass.
    temporal_reorder = reformulation.wants_current or reformulation.recency_dominant
    fetch_k = max(
        top_k,
        floor_cfg.candidate_pool_size if floor_on else 0,
        recency.pool_size if recency_on and recency is not None else 0,
        _TEMPORAL_POOL_SIZE if temporal_reorder else 0,
    )

    # Session dedup: a request that carries a session_id skips items already
    # served to that (org, session) and backfills from a widened pool.
    # ``reset_session_seen`` first forgets what the session was served, so a
    # client whose context was compacted can receive those items again.
    session_id = (request.session_id or "").strip()
    if session_id and request.reset_session_seen:
        session_seen_cache.reset(org_id, session_id)
    seen_keys = (
        session_seen_cache.seen(org_id, session_id) if session_id else frozenset()
    )
    session_fetch_bump = min(len(seen_keys), _SESSION_DEDUP_FETCH_BUMP_CAP)
    fetch_k += session_fetch_bump

    # Temporal ordering must see the full admitted working pool, including
    # configured rerank/recency candidates and session backfill. Cutting to the
    # default temporal floor here would discard fresh candidates already fetched.
    result_cap = fetch_k if temporal_reorder else top_k
    # Preserve every admitted temporal candidate until freshness/recency has
    # ordered the working pool. The joint selector's twenty-item limit applies
    # only after that native post-processing.
    playbook_cap = result_cap
    playbook_fetch_k = fetch_k
    # Capture only the qualified working pool already admitted by native
    # retrieval. Unsupported caller shapes keep their complete native contract.
    enhance = judge_mode() == "jev" and _judge_applicable(
        request,
        storage=storage,
        floor_cfg=floor_cfg,
        recency=recency,
        temporal_reorder=temporal_reorder,
        query=reformulated_query,
        embedding=embedding,
        embedding_failed=embedding_failed,
    )

    # --- Phase B: parallel searches across all entity types ---
    profiles, agent_playbooks, user_playbooks = _run_phase_b(
        request=request,
        org_id=org_id,
        storage=storage,
        embedding=embedding,
        query=reformulated_query,
        top_k=fetch_k,
        playbook_top_k=playbook_fetch_k,
        threshold=threshold,
        recency_on=recency_on,
        start_time=window_start,
        end_time=window_end,
        search_mode=effective_search_mode,
    )

    # A failure is TOTAL when nothing the caller ASKED FOR answered, and PARTIAL
    # when something did. An arm that was not requested reports ``[]`` rather
    # than None, so "did every arm return None?" is the wrong question: for
    # ``entity_types=["profiles"]`` the two unrequested playbook arms report
    # ``[]``, and a failed profiles arm -- the only one asked -- then read as a
    # PARTIAL failure and answered 200 with an empty, apparently successful
    # result. That is the original bug in a caller-selectable configuration, so
    # membership of ``arms_requested`` decides it. ``request`` is the
    # model_copy'd one, so this is the EFFECTIVE set, after any
    # user-context suppression.
    arms_requested = set(request.entity_types or _DEFAULT_ENTITY_TYPES)
    playbooks_answered = (
        "agent_playbooks" in arms_requested and agent_playbooks is not None
    ) or ("user_playbooks" in arms_requested and user_playbooks is not None)
    if profiles is None and not playbooks_answered:
        # TOTAL failure -- the route turns this into a 503. Covers the
        # all-three-None timeout as well, since a None playbook arm cannot be
        # an answer.
        return UnifiedSearchResponse(success=False, msg="Search failed")

    # Unrequested native arms are empty lists, never missing measurements.
    if enhance and (
        profiles is None or agent_playbooks is None or user_playbooks is None
    ):
        raise ReadinessUnavailableError("Search judge requires complete native results")

    # PARTIAL failure: the profiles arm failed while a requested playbook arm
    # answered. Serve what we have, but say so, rather than letting a storage
    # outage read as "this user has no profile".
    profiles_degraded = profiles is None
    if profiles_degraded:
        logger.warning(
            "event=search_degraded_profiles_arm_failed org_id=%s"
            " -- a requested playbook arm answered, profiles did not;"
            " serving a degraded result",
            org_id,
        )
        profiles = []

    if seen_keys:
        # Drop before the floors so seen items spend no cross-encoder budget.
        profiles = _drop_seen_items(profiles or [], "profile", seen_keys)
        agent_playbooks = _drop_seen_items(
            agent_playbooks or [], "agent_playbook", seen_keys
        )
        user_playbooks = _drop_seen_items(
            user_playbooks or [], "user_playbook", seen_keys
        )

    raw_pools = None
    if floor_on:
        profiles, agent_playbooks, user_playbooks = _apply_floors(
            query=reformulated_query,
            profiles=profiles,
            agent_playbooks=agent_playbooks,  # type: ignore[arg-type]
            user_playbooks=user_playbooks,  # type: ignore[arg-type]
            top_k=result_cap,
            cfg=floor_cfg,
            recency=recency if recency_on else None,
            playbook_top_k=playbook_cap,
        )
    elif recency_on and recency is not None:
        # Ranking once to twenty preserves the exact native top-five prefix,
        # including profile attention, without a second retrieval/scoring pass.
        rank_cap = 20 if enhance else result_cap
        profiles = _apply_combined_score_recency(
            profiles or [], entity_type="profiles", top_k=rank_cap, cfg=recency
        )
        agent_playbooks = _apply_combined_score_recency(
            agent_playbooks or [],
            entity_type="agent_playbooks",
            top_k=rank_cap,
            cfg=recency,
        )
        user_playbooks = _apply_combined_score_recency(
            user_playbooks or [],
            entity_type="user_playbooks",
            top_k=rank_cap,
            cfg=recency,
        )
        if enhance:
            raw_pools = (profiles, agent_playbooks, user_playbooks)
            profiles = profiles[:result_cap]
            agent_playbooks = agent_playbooks[:playbook_cap]
            user_playbooks = user_playbooks[:playbook_cap]
    else:
        profiles = _unwrap_items(profiles or [])[:result_cap]
        agent_playbooks = _unwrap_items(agent_playbooks or [])[:playbook_cap]
        user_playbooks = _unwrap_items(user_playbooks or [])[:playbook_cap]

    # --- Temporal post-processing from query-derived signals ---
    if temporal_reorder:
        arms = [profiles or [], agent_playbooks or [], user_playbooks or []]
        if reformulation.wants_current:
            arms = [freshness_collapse(arm) for arm in arms]
        if reformulation.recency_dominant:
            arms = [sort_by_recency(arm) for arm in arms]
        # Final cut to top_k only after the temporal pass, so items promoted
        # from the wider pool can take the top slots.
        temporal_playbook_cap = top_k
        profiles = arms[0][:top_k]
        agent_playbooks = arms[1][:temporal_playbook_cap]
        user_playbooks = arms[2][:temporal_playbook_cap]

    # Reranking can fail open after consuming the request budget. Do not enter
    # a fresh storage lookup after that; transport guards are the final barrier.
    search_runtime.checkpoint()
    user_playbooks, raw_pools = _native_user_candidates(
        storage=storage,
        agent_playbooks=agent_playbooks or [],
        user_playbooks=user_playbooks or [],
        raw=raw_pools,
    )

    # Selection sees the exact vector used by native retrieval, after all native
    # source suppression, before constructing a response or recording acceptance.
    degraded = embedding_failed or profiles_degraded
    search_runtime.checkpoint()
    with profile_step("search.agent_selection") as selection_span:
        native_agents = agent_playbooks or []
        agent_playbooks = select_agent_playbooks(
            items=native_agents,
            query_embedding=embedding,
            storage=storage,
            request=request,
            org_id=org_id,
            degraded=degraded,
        )
        selection_span.set_data("input_count", len(native_agents))
        selection_span.set_data("returned_count", len(agent_playbooks))
    # The joint judge owns selection for its already-admitted native snapshot.
    # A legacy USER ranking prepass would redefine the anchors it must preserve.
    with profile_step("search.user_selection") as selection_span:
        native_users = user_playbooks or []
        user_playbooks = (
            native_users
            if enhance
            else select_user_playbooks(
                items=native_users,
                storage=storage,
                request=request,
                org_id=org_id,
                degraded=degraded,
                created_after=window_start,
                created_before=window_end,
                excluded_ids=frozenset(
                    int(key) for kind, key in seen_keys if kind == "user_playbook"
                ),
            )
        )
        selection_span.set_data("input_count", len(native_users))
        selection_span.set_data("returned_count", len(user_playbooks))
    # The qualified source/threshold contract is multilingual E5. Other model
    # policies retain their existing profile behavior.
    if is_multilingual_e5_model(storage.embedding_model_name):
        with profile_step("search.profile_selection") as selection_span:
            native_profiles = profiles or []
            profiles = select_profiles(
                items=native_profiles,
                request=request,
                query=reformulated_query,
                effective_mode=effective_search_mode,
                query_embedding=embedding,
                degraded=degraded,
                floor_on=floor_on,
                temporal_reorder=temporal_reorder,
                # A retained USER anchor supports one bounded sparse-profile
                # lookup for this exact mixed joint-selection policy only.
                recover_empty_for_joint_user=(
                    enhance
                    and set(request.entity_types or _DEFAULT_ENTITY_TYPES)
                    == {"profiles", "user_playbooks"}
                    and bool(user_playbooks)
                ),
                retrieve=lambda **kwargs: _retrieve_profile_selection(
                    **kwargs,
                    request=request,
                    org_id=org_id,
                    storage=storage,
                    embedding=embedding,
                    seen_keys=seen_keys,
                    recency_on=recency_on,
                    recency=recency,
                    start_time=window_start,
                    end_time=window_end,
                ),
            )
            selection_span.set_data("input_count", len(native_profiles))
            selection_span.set_data("returned_count", len(profiles))
    profiles, agent_playbooks, user_playbooks = _apply_optional_judge(
        query=request.query,
        raw=raw_pools,
        anchors=(profiles or [], agent_playbooks, user_playbooks),
        storage=storage,
    )
    response = UnifiedSearchResponse(
        success=True,
        profiles=profiles,
        agent_playbooks=agent_playbooks,
        user_playbooks=user_playbooks,
        reformulated_query=reformulated_query
        if reformulated_query != request.query
        else None,
        degraded=degraded,
        search_mode_effective=effective_search_mode.value if embedding_failed else None,
    )
    # Post-processing may perform a remote lookup. Expired results were never
    # served and must remain available to a retry in the same session.
    search_runtime.checkpoint()
    if response.success:
        record_accepted_profiles(
            storage, response.profiles or [], user_id=request.user_id
        )
    if session_id:
        keys = _served_entity_keys(response)
        search_runtime.on_response_accepted(
            "session_dedup",
            lambda: session_seen_cache.record(org_id, session_id, keys),
        )
    return response


def _judge_applicable(
    request: UnifiedSearchRequest,
    *,
    storage: BaseStorage,
    floor_cfg: RetrievalFloorConfig,
    recency: RecencyConfig | None,
    temporal_reorder: bool,
    query: str,
    embedding: list[float] | None,
    embedding_failed: bool,
) -> bool:
    """Qualified default native view, not a fallback after a judge failure."""
    return (
        bool(
            {"agent_playbooks", "user_playbooks"}.intersection(
                request.entity_types or _DEFAULT_ENTITY_TYPES
            )
        )
        and request.top_k in (None, 5)
        and request.threshold is None
        and not (request.session_id or "").strip()
        and not request.conversation_history
        and request.enable_reformulation is False
        and request.search_mode == SearchMode.HYBRID
        and storage.embedding_model_name == "local/multilingual-e5-small"
        and floor_cfg.candidate_pool_size == 0
        and recency == RecencyConfig()
        and not temporal_reorder
        and query == request.query
        and embedding is not None
        and not embedding_failed
    )


_NativeResults = tuple[list[UserProfile], list[AgentPlaybook], list[UserPlaybook]]
_NATIVE_KINDS = ("profiles", "agent_playbooks", "user_playbooks")
_NATIVE_ID_FIELDS = ("profile_id", "agent_playbook_id", "user_playbook_id")


def _native_user_candidates(
    *,
    storage: BaseStorage,
    agent_playbooks: list[AgentPlaybook],
    user_playbooks: list[UserPlaybook],
    raw: _NativeResults | None,
) -> tuple[list[UserPlaybook], _NativeResults | None]:
    """Filter the working pool without backfilling native USER anchors."""
    if raw is None:
        return (
            _suppress_source_user_playbooks(
                storage=storage,
                agent_playbooks=agent_playbooks,
                user_playbooks=user_playbooks,
            ),
            None,
        )
    allowed = _suppress_source_user_playbooks(
        storage=storage,
        agent_playbooks=agent_playbooks,
        user_playbooks=raw[2],
        strict=True,
    )
    ids = {item.user_playbook_id for item in allowed}
    return (
        [item for item in user_playbooks if item.user_playbook_id in ids],
        (raw[0], raw[1], allowed),
    )


def _apply_optional_judge(
    *,
    query: str,
    raw: _NativeResults | None,
    anchors: _NativeResults,
    storage: BaseStorage,
) -> _NativeResults:
    """One bounded immutable decision over original native object instances."""
    if raw is None:
        return anchors
    try:
        unions: dict[str, list[Any]] = {}
        projections: dict[str, list[dict[str, Any]]] = {}
        preferred: dict[str, list[str | int]] = {}
        fingerprints: dict[str, list[tuple[Any, ...]]] = {}
        for kind, field, first, rest in zip(
            _NATIVE_KINDS, _NATIVE_ID_FIELDS, anchors, raw, strict=True
        ):
            if len(first) > 5 or len(rest) > 20:
                raise ValueError("Native decision pool exceeds qualified bounds")
            by_id: dict[str | int, tuple[Any, ...]] = {}
            union: list[Any] = []
            for bank in (first, rest):
                local: set[str | int] = set()
                for item in bank:
                    identity = getattr(item, field)
                    if type(identity) not in (str, int):
                        raise ValueError("Original native identity required")
                    fingerprint = (
                        identity,
                        item.content,
                        None
                        if kind == "profiles"
                        else cast(AgentPlaybook | UserPlaybook, item).trigger,
                    )
                    if identity in local or (
                        identity in by_id and by_id[identity] != fingerprint
                    ):
                        raise ValueError("Duplicate or changed native source")
                    local.add(identity)
                    if identity not in by_id and len(union) < 20:
                        union.append(item)
                    by_id[identity] = fingerprint
            unions[kind] = union
            preferred[kind] = [getattr(item, field) for item in first]
            projections[kind] = [
                {
                    "id": getattr(item, field),
                    "text" if kind == "profiles" else "trigger": (
                        item.content
                        if kind == "profiles"
                        else cast(AgentPlaybook | UserPlaybook, item).trigger
                    ),
                }
                for item in union
            ]
            fingerprints[kind] = [by_id[getattr(item, field)] for item in union]
        plan = NativePlan(query, pools=projections, anchors=preferred)
        search_runtime.checkpoint()
        with profile_step("search.judge_selection") as span:
            decision = select(plan, judge=call_jev)
            span.set_data("mode", decision.mode)
        search_runtime.checkpoint()
        output: list[list[Any]] = []
        for kind, field in zip(_NATIVE_KINDS, _NATIVE_ID_FIELDS, strict=True):
            items = unions[kind]
            actual = [
                (
                    getattr(item, field),
                    item.content,
                    None
                    if kind == "profiles"
                    else cast(AgentPlaybook | UserPlaybook, item).trigger,
                )
                for item in items
            ]
            if actual != fingerprints[kind]:
                raise ValueError("Native source changed during judgment")
            available = {getattr(item, field): item for item in items}
            output.append([available[identity] for identity in decision.ids[kind]])
        profiles, agents, users = cast(_NativeResults, tuple(output))
        # A promoted AGENT may represent a USER outside the old anchor set.
        users = _suppress_source_user_playbooks(
            storage=storage,
            agent_playbooks=agents,
            user_playbooks=users,
            strict=True,
        )
        return profiles, agents, users
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ReadinessUnavailableError(
            "Search judge evidence is unavailable"
        ) from error


def _retrieve_profile_selection(
    *,
    query: str,
    top_k: int,
    search_mode: SearchMode,
    request: UnifiedSearchRequest,
    org_id: str,
    storage: BaseStorage,
    embedding: list[float] | None,
    seen_keys: frozenset[EntityKey],
    recency_on: bool,
    recency: RecencyConfig | None,
    start_time: datetime | None,
    end_time: datetime | None,
) -> list[UserProfile]:
    """Keep secondary profile retrieval inside the original native owners."""
    fetch_k = max(top_k, recency.pool_size if recency_on and recency is not None else 0)
    if seen_keys:
        fetch_k += min(len(seen_keys), _SESSION_DEDUP_FETCH_BUMP_CAP)
    search_runtime.checkpoint()
    profiles, _, _ = _run_phase_b(
        request=request.model_copy(update={"entity_types": ["profiles"]}),
        org_id=org_id,
        storage=storage,
        embedding=embedding,
        query=query,
        top_k=fetch_k,
        threshold=0.0,
        recency_on=recency_on,
        start_time=start_time,
        end_time=end_time,
        search_mode=search_mode,
        record_request_diagnostics=False,
    )
    search_runtime.checkpoint()
    if profiles is None:
        raise ReadinessUnavailableError("Secondary profile retrieval failed")
    if seen_keys:
        profiles = _drop_seen_items(profiles, "profile", seen_keys)
    if recency_on and recency is not None:
        return _apply_combined_score_recency(
            profiles, entity_type="profiles", top_k=top_k, cfg=recency
        )
    return _unwrap_items(profiles)[:top_k]


def _run_phase_a(
    query: str,
    storage: BaseStorage,
    llm_client: LiteLLMClient,
    prompt_manager: PromptManager,
    supports_embedding: bool = True,
    conversation_history: list[ConversationTurn] | None = None,
    enable_reformulation: bool = False,
    pre_retrieval_model_name: str | None = None,
    search_mode: SearchMode = SearchMode.HYBRID,
) -> tuple[ReformulationResult, list[float] | None, bool]:
    """Run query reformulation and embedding generation sequentially.

    Their provider calls share one sub-budget that ends
    ``SEARCH_FALLBACK_RESERVE_SECONDS`` before the request's search deadline,
    so a failing or hanging provider leaves Phase B time to answer.

    Args:
        query (str): The original search query
        storage (BaseStorage): Storage instance
        llm_client (LiteLLMClient): Shared LLM client instance
        prompt_manager (PromptManager): Prompt manager instance
        supports_embedding (bool): Whether the storage backend supports embedding generation.
            When False, skips embedding and returns None (local/self-host storage).
        conversation_history (list, optional): Prior conversation turns for context-aware query reformulation
        enable_reformulation (bool): Whether query reformulation is enabled for this request
        pre_retrieval_model_name (str, optional): Model name override for query reformulation
        search_mode (SearchMode): Search mode; FTS-only mode skips embedding generation entirely

    Returns:
        tuple[ReformulationResult, Optional[list[float]], bool]: The
            reformulation result (standalone query + temporal signals;
            signal-free pass-through of the original query when reformulation
            is disabled), the query embedding (None when unsupported, when the
            mode is FTS-only, or when generation failed), and
            ``embedding_failed`` — True *only* when an embedding attempt was
            made and raised. The benign None cases (FTS-only mode,
            ``supports_embedding`` False) leave ``embedding_failed`` False so
            callers can distinguish a real failure from a mode that never
            needed an embedding.
    """
    with _phase_a_model_budget():
        return _run_phase_a_calls(
            query,
            storage,
            llm_client,
            prompt_manager,
            supports_embedding=supports_embedding,
            conversation_history=conversation_history,
            enable_reformulation=enable_reformulation,
            pre_retrieval_model_name=pre_retrieval_model_name,
            search_mode=search_mode,
        )


@contextmanager
def _phase_a_model_budget() -> Iterator[None]:
    """Bound Phase A's model calls to the search deadline minus the fallback reserve.

    Reuses the shared model-call deadline (``call_deadline.model_deadline``) that
    LLM ladder walks, provider admission, cloud embedding and the inference
    service already honor, so every provider call in Phase A gives up by
    ``deadline - SEARCH_FALLBACK_RESERVE_SECONDS``. Without a request deadline
    (embedded library calls) the calls keep their own timeouts.

    Yields:
        None
    """
    scope = search_runtime.current()
    if scope is None or scope.deadline is None:
        yield
        return
    with model_deadline(scope.deadline - SEARCH_FALLBACK_RESERVE_SECONDS):
        yield


def _run_phase_a_calls(
    query: str,
    storage: BaseStorage,
    llm_client: LiteLLMClient,
    prompt_manager: PromptManager,
    *,
    supports_embedding: bool,
    conversation_history: list[ConversationTurn] | None,
    enable_reformulation: bool,
    pre_retrieval_model_name: str | None,
    search_mode: SearchMode,
) -> tuple[ReformulationResult, list[float] | None, bool]:
    """Run Phase A's reformulation and embedding; see ``_run_phase_a``."""
    # Query reformulation (rewrite() handles all exceptions internally)
    with profile_step(
        "search.reformulate",
        enabled=enable_reformulation,
        has_conversation_history=bool(conversation_history),
    ):
        if enable_reformulation:
            reformulator = QueryReformulator(
                llm_client=llm_client,
                prompt_manager=prompt_manager,
                model_name=pre_retrieval_model_name,
            )
            reformulation = reformulator.rewrite(query, conversation_history)
        else:
            reformulation = ReformulationResult(standalone_query=query)

    # Embedding generation (uses reformulated query for semantic accuracy).
    # FTS-only search has no use for an embedding, so skip the call entirely.
    embedding = None
    embedding_failed = False
    if supports_embedding and search_mode != SearchMode.FTS:
        with profile_step(
            "search.embedding",
            backend=storage_backend_name(storage),
            purpose="query",
        ) as span:
            try:
                embedding = _get_cached_query_embedding(
                    storage, reformulation.standalone_query
                )
                # A falsy result (None or []) means the embedder produced no
                # usable query vector — e.g. a storage backend that swallows
                # EmbeddingUnavailableError and returns [] on a provider outage.
                # Treat it the same as a raised failure: degrade to FTS rather
                # than run a vector search with an empty embedding.
                if not embedding:
                    embedding = None
                    embedding_failed = True
                span.set_data("embedding_generated", embedding is not None)
            except (
                search_runtime.SearchDeadlineError,
                CallDeadlineExceededError,
                QueryEmbeddingCapacityError,
                ReadinessUnavailableError,
            ) as e:
                # Expected, handled outcomes: the request's own deadline (or
                # Phase A's share of it, in time or in search workers) ran
                # out, or the tenant's vector index is not qualified yet. Search degrades to FTS (or to the
                # deadline answer), so these are not application faults. The WARNING for this request is the
                # single ``search_degraded_to_fts`` line in Phase B (it feeds
                # the search-degraded alarm), so this cause line goes to the
                # ops channel at INFO -- still emitted in production, with a
                # stable event name. Anything else below remains an ERROR.
                span.set_data("embedding_generated", False)
                embedding_failed = True
                _ops_logger.info(
                    "event=search_query_embedding_unavailable error_type=%s",
                    type(e).__name__,
                )
            except Exception as e:
                span.set_data("embedding_generated", False)
                embedding_failed = True
                logger.exception("Embedding generation failed: %s", e)

    return reformulation, embedding, embedding_failed


def _run_phase_b(
    request: UnifiedSearchRequest,
    org_id: str,  # noqa: ARG001
    storage: BaseStorage,
    embedding: list[float] | None,
    query: str,
    top_k: int,
    threshold: float,
    recency_on: bool = False,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    search_mode: SearchMode = SearchMode.HYBRID,
    record_request_diagnostics: bool = True,
    playbook_top_k: int | None = None,
) -> tuple[
    list[Any] | None,
    list[Any] | None,
    list[Any] | None,
]:
    """Run parallel searches across all entity types by delegating to storage methods.

    Args:
        request (UnifiedSearchRequest): The search request (for filters)
        org_id (str): Organization ID
        storage (BaseStorage): Storage instance
        embedding (Optional[list[float]]): Pre-computed query embedding, or None for text-only search
        query (str): Query string (possibly rewritten) for FTS
        top_k (int): Maximum results per entity type
        threshold (float): Minimum match threshold
        start_time (Optional[datetime]): Query-derived time-window lower bound
            (from reformulation temporal signals); forces the per-arm fan-out
            path since the combined single RPC has no time parameters.
        end_time (Optional[datetime]): Query-derived time-window upper bound.
        record_request_diagnostics: False for a selector lookup; physical spans
            and counters still record that lookup without replacing primary shape.
        search_mode (SearchMode): The EFFECTIVE search mode for this fan-out —
            equal to ``request.search_mode`` normally, but forced to FTS by the
            caller when embedding generation failed (degrade-to-FTS). Threaded
            into every arm so storage never re-embeds a failed query.

    Returns:
        tuple: (profiles, agent_playbooks, user_playbooks).

            ``None`` means "this did not answer", and the ARITY of the Nones is
            what distinguishes the two failure modes:

            * ALL THREE None  -> a TOTAL failure (timeout, or an arm that does
              not swallow). The caller turns this into a 503.
            * ``profiles`` None, the playbook arms lists -> a PARTIAL failure:
              the profiles arm failed while the rest answered. The caller turns
              this into a 200 marked ``degraded``.

            The playbook arms are never individually None because neither has a
            swallow of its own -- their failures propagate to the outer handler
            and become the all-three case.
    """
    scope = search_runtime.current()
    if record_request_diagnostics and scope is not None:
        with scope.lock:
            scope.search_mode = search_mode.value
    options = SearchOptions(query_embedding=embedding, search_mode=search_mode)

    entity_types = set(request.entity_types or _DEFAULT_ENTITY_TYPES)
    if record_request_diagnostics:
        search_runtime.record_retrieval_shape(
            query=query,
            entity_types=entity_types,
            top_k=top_k,
            has_user_filter=bool(request.user_id),
            has_agent_filter=bool(request.agent_version or request.playbook_name),
            has_tags_filter=bool(request.tags),
            has_source_filter=bool(request.source),
            has_time_window=start_time is not None or end_time is not None,
            recency_on=recency_on,
        )
    allowed_agent_statuses = request.agent_playbook_status_filter
    playbook_top_k = top_k if playbook_top_k is None else playbook_top_k
    try:
        with profile_step(
            "search.phase_b",
            backend=storage_backend_name(storage),
            entity_types=sorted(entity_types),
            top_k=top_k,
        ) as span:
            # Recency needs the per-row ``combined_score``, which only the scored
            # single-RPC method threads back. Backends that don't advertise
            # ``supports_unified_hybrid_search`` (e.g. native Postgres, which still
            # inherits ``unified_hybrid_search_scored`` and runs it via the same
            # ``_rpc`` it already uses for ``hybrid_match_*``) opt into the scored
            # path only when recency is on, so non-recency routing is unchanged.
            wants_scored_single_rpc = recency_on and callable(
                getattr(storage, "unified_hybrid_search_scored", None)
            )
            # A query-derived time window forces the per-arm fan-out: the
            # combined single RPC has no time parameters.
            has_time_window = start_time is not None or end_time is not None
            if (
                not has_time_window
                and (playbook_top_k == top_k or recency_on)
                and _unified_single_rpc_enabled()
                and (
                    getattr(storage, "supports_unified_hybrid_search", False)
                    or wants_scored_single_rpc
                )
            ):
                search_runtime.increment("retrieval.combined_attempts")
                combined = _run_phase_b_single_rpc(
                    request=request,
                    storage=storage,
                    embedding=embedding,
                    query=query,
                    top_k=top_k,
                    playbook_top_k=playbook_top_k,
                    threshold=threshold,
                    entity_types=entity_types,
                    allowed_agent_statuses=allowed_agent_statuses,
                    recency_on=recency_on,
                    search_mode=search_mode,
                )
                if combined is not None:
                    profiles, agent_playbooks, user_playbooks = combined
                    if record_request_diagnostics:
                        search_runtime.record_retrieval_results(
                            profiles=len(profiles),
                            agent_playbooks=len(agent_playbooks),
                            user_playbooks=len(user_playbooks),
                        )
                    set_span_data(
                        span,
                        {
                            "single_rpc": True,
                            "profiles_count": len(profiles),
                            "agent_playbooks_count": len(agent_playbooks),
                            "user_playbooks_count": len(user_playbooks),
                        },
                    )
                    return profiles, agent_playbooks, user_playbooks
                span.set_data("single_rpc_fallback", True)
            search_runtime.increment("retrieval.fanout_attempts")
            profiles_future = (
                _submit_with_current_context(
                    _SEARCH_FANOUT_EXECUTOR.submit,
                    _search_profiles_via_storage,
                    storage,
                    query,
                    top_k,
                    threshold,
                    request.user_id,
                    embedding,
                    search_mode,
                    start_time,
                    end_time,
                    tags=request.tags,
                    source=request.source,
                )
                if "profiles" in entity_types
                else None
            )
            agent_playbooks_future = (
                _submit_with_current_context(
                    _SEARCH_FANOUT_EXECUTOR.submit,
                    _search_agent_playbooks_via_storage,
                    storage,
                    query,
                    playbook_top_k,
                    threshold,
                    request.agent_version,
                    request.playbook_name,
                    allowed_agent_statuses,
                    options,
                    start_time,
                    end_time,
                    tags=request.tags,
                    source=request.source,
                )
                if "agent_playbooks" in entity_types
                else None
            )
            if "user_playbooks" in entity_types:
                rf_request = SearchUserPlaybookRequest(
                    query=query,
                    user_id=request.user_id,
                    agent_version=request.agent_version,
                    playbook_name=request.playbook_name,
                    source=request.source,
                    tags=request.tags,
                    status_filter=None,
                    threshold=threshold,
                    top_k=playbook_top_k,
                    search_mode=search_mode,
                    start_time=start_time,
                    end_time=end_time,
                )
                user_playbooks_future = _submit_with_current_context(
                    _SEARCH_FANOUT_EXECUTOR.submit,
                    _search_user_playbooks_via_storage,
                    storage,
                    rf_request,
                    options,
                )
            else:
                user_playbooks_future = None

            # Passed through UNCONVERTED: the arm returns None only when it
            # FAILED ([] covers "no user_id" and "no matches"), and the caller
            # needs that apart from an empty answer. See this function's
            # Returns section for how the two failure modes are told apart.
            profiles = search_runtime.result(profiles_future) if profiles_future else []
            agent_playbooks = (
                search_runtime.result(agent_playbooks_future)
                if agent_playbooks_future
                else []
            )
            user_playbooks = (
                search_runtime.result(user_playbooks_future)
                if user_playbooks_future
                else []
            )
            if record_request_diagnostics:
                search_runtime.record_retrieval_results(
                    profiles=len(profiles) if profiles is not None else None,
                    agent_playbooks=len(agent_playbooks),
                    user_playbooks=len(user_playbooks),
                )
            set_span_data(
                span,
                {
                    # ``len(profiles)`` would raise TypeError on the PARTIAL
                    # failure this function's contract exists to express, and
                    # the broad ``except Exception`` below would then convert
                    # it to the all-three-None TOTAL failure -- silently making
                    # the partial path unreachable. ``set_span_data`` cannot
                    # save it either: the dict is built before the call, so the
                    # ``len`` runs outside its try. Report the failed arm as a
                    # None count instead of pretending it returned zero rows.
                    "profiles_count": (len(profiles) if profiles is not None else None),
                    "profiles_arm_failed": profiles is None,
                    "agent_playbooks_count": len(agent_playbooks),
                    "user_playbooks_count": len(user_playbooks),
                },
            )
    except (FuturesTimeoutError, search_runtime.SearchDeadlineError) as e:
        # The request's own deadline expiring is a bounded, expected outcome
        # (the caller degrades to an empty answer), not an application fault.
        # Keep a stable event name so the rate stays countable.
        logger.warning(
            "event=unified_search_deadline_exceeded error_type=%s", type(e).__name__
        )
        return None, None, None
    except Exception as e:
        logger.error("Unified search failed: %s", e)
        return None, None, None

    return profiles, agent_playbooks, user_playbooks


def _unified_single_rpc_enabled() -> bool:
    """Kill switch for the combined Phase B RPC (default on)."""
    return os.getenv(_ENV_SINGLE_RPC, "1").strip().lower() not in {"0", "false", "off"}


def _run_phase_b_single_rpc(
    *,
    request: UnifiedSearchRequest,
    storage: BaseStorage,
    embedding: list[float] | None,
    query: str,
    top_k: int,
    threshold: float,
    entity_types: set[str],
    allowed_agent_statuses: list[PlaybookStatus] | None,
    recency_on: bool = False,
    search_mode: SearchMode = SearchMode.HYBRID,
    playbook_top_k: int | None = None,
) -> tuple[list[Any], list[Any], list[Any]] | None:
    """Run all Phase B arms through one combined storage round trip.

    Trades the per-arm round-trip overhead for serialized execution of the
    three queries inside one database session — a win when round-trip
    overhead dominates per-arm query time (toggle via
    ``REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC`` to compare).

    Returns:
        The three result lists, or None when the combined call fails so the
        caller can fall back to the per-arm fan-out (e.g. the SQL function
        is not yet migrated on this deployment). Timeouts propagate like the
        fan-out path so a hung database is not retried.
    """
    # Keep the original profile RRF population when playbooks need a wider
    # scored pool. A larger common SQL match count can change profile ranking
    # before any application-level slice, so each count uses its native RPC.
    if playbook_top_k is not None and playbook_top_k != top_k:
        if "profiles" not in entity_types:
            top_k = playbook_top_k
        else:
            common: dict[str, Any] = {
                "request": request,
                "storage": storage,
                "embedding": embedding,
                "query": query,
                "threshold": threshold,
                "allowed_agent_statuses": allowed_agent_statuses,
                "recency_on": recency_on,
                "search_mode": search_mode,
            }
            profiles = _run_phase_b_single_rpc(
                **common, top_k=top_k, entity_types={"profiles"}
            )
            if profiles is None:
                return None
            search_runtime.checkpoint()
            playbooks = _run_phase_b_single_rpc(
                **common,
                top_k=playbook_top_k,
                entity_types=entity_types - {"profiles"},
            )
            if playbooks is None:
                return None
            return profiles[0], playbooks[1], playbooks[2]

    statuses = (
        list(allowed_agent_statuses)
        if allowed_agent_statuses
        else list(_DEFAULT_AGENT_PLAYBOOK_STATUSES)
    )
    # Resolve storage.unified_hybrid_search before submit so missing or stale
    # capability flags can fall back to the fan-out path.
    method_name = (
        "unified_hybrid_search_scored" if recency_on else "unified_hybrid_search"
    )
    unified_hybrid_search = getattr(storage, method_name, None)
    if not callable(unified_hybrid_search):
        if recency_on:
            logger.warning(
                "event=search_recency_missing_scores source=single_rpc method=%s",
                method_name,
            )
        search_runtime.increment("retrieval.compatibility_fallbacks")
        return None

    run = partial(
        unified_hybrid_search,
        query=query,
        query_embedding=embedding,
        top_k=top_k,
        threshold=threshold,
        user_id=request.user_id,
        agent_version=request.agent_version,
        playbook_name=request.playbook_name,
        source=request.source,
        tags=request.tags,
        agent_playbook_statuses=statuses,
        search_mode=search_mode,
        include_profiles="profiles" in entity_types and bool(request.user_id),
        include_agent_playbooks="agent_playbooks" in entity_types,
        include_user_playbooks="user_playbooks" in entity_types,
    )
    scope = search_runtime.current()
    bounded = getattr(type(storage), "_can_run_bounded_combined_search", None)
    inline = (
        scope is not None
        and scope.deadline is not None
        and bounded is not None
        and bounded(storage)
    )
    future = (
        None
        if inline
        else _submit_with_current_context(_SEARCH_FANOUT_EXECUTOR.submit, run)
    )
    try:
        if future is None:
            search_runtime.checkpoint()
            profiles, agent_playbooks, user_playbooks = cast(
                tuple[list[Any], list[Any], list[Any]],
                contextvars.copy_context().run(run),
            )
            search_runtime.checkpoint()
        else:
            profiles, agent_playbooks, user_playbooks = search_runtime.result(future)
    except FuturesTimeoutError:
        raise
    except Exception as exc:
        if search_runtime.current() is not None and not _combined_rpc_unavailable(exc):
            raise
        search_runtime.increment("retrieval.compatibility_fallbacks")
        logger.warning(
            "Unified single-RPC search failed; falling back to per-arm fan-out",
            exc_info=True,
        )
        return None

    # Mirror _search_agent_playbooks_via_storage: dedupe by id, cap at top_k.
    deduped: list[Any] = []
    seen_ids: set[str] = set()
    for candidate in agent_playbooks:
        playbook = _unwrap_item(candidate)
        playbook_id = str(getattr(playbook, "agent_playbook_id", ""))
        if playbook_id and playbook_id not in seen_ids:
            seen_ids.add(playbook_id)
            deduped.append(candidate)
            if len(deduped) >= top_k:
                break
    return profiles, deduped, user_playbooks


def _apply_floors(
    query: str,
    profiles: list[UserProfile],
    agent_playbooks: list[AgentPlaybook],
    user_playbooks: list[UserPlaybook],
    top_k: int,
    cfg: RetrievalFloorConfig,
    recency: RecencyConfig | None = None,
    playbook_top_k: int | None = None,
) -> tuple[list[UserProfile], list[AgentPlaybook], list[UserPlaybook]]:
    """Apply the per-arm relevance floor with one batched cross-encoder call."""
    playbook_top_k = top_k if playbook_top_k is None else playbook_top_k
    floored_profiles, floored_agent, floored_user = apply_relevance_floors(
        query,
        [
            ("profiles", profiles, cfg.profile_floor),
            ("agent_playbooks", agent_playbooks, cfg.agent_playbook_floor),
            ("user_playbooks", user_playbooks, cfg.user_playbook_floor),
        ],
        top_k,
        content_of=lambda item: _unwrap_item(item).content,
    )
    return (
        _finalize_floor_arm(
            floored_profiles, entity_type="profiles", top_k=top_k, recency=recency
        ),
        _finalize_floor_arm(
            floored_agent,
            entity_type="agent_playbooks",
            top_k=playbook_top_k,
            recency=recency,
        ),
        _finalize_floor_arm(
            floored_user,
            entity_type="user_playbooks",
            top_k=playbook_top_k,
            recency=recency,
        ),
    )


def _finalize_floor_arm(
    result: Any,
    *,
    entity_type: str,
    top_k: int,
    recency: RecencyConfig | None,
) -> list[Any]:
    if (
        entity_type == "profiles"
        and recency
        and recency.enabled
        and (
            result.scores is not None
            or all(
                isinstance(item, ScoredItem) and item.score is not None
                for item in result.items
            )
        )
    ):
        with candidate_attention(result.items):
            return _score_floor_arm(
                result, entity_type=entity_type, top_k=top_k, recency=recency
            )
    return _score_floor_arm(
        result, entity_type=entity_type, top_k=top_k, recency=recency
    )


def _score_floor_arm(
    result: Any,
    *,
    entity_type: str,
    top_k: int,
    recency: RecencyConfig | None,
) -> list[Any]:
    if not recency or not recency.enabled:
        return _unwrap_items(result.items)[:top_k]
    if result.scores is None:
        return _apply_combined_score_recency(
            result.items, entity_type=entity_type, top_k=top_k, cfg=recency
        )
    now = int(datetime.now(UTC).timestamp())
    rescored = []
    for item, score in zip(result.items, result.scores, strict=True):
        unwrapped = _unwrap_item(item)
        freshness = decay_for_item(unwrapped, entity_type=entity_type, now=now)
        rescored.append(
            (unwrapped, score - additive_penalty(freshness, recency.max_penalty_logit))
        )
    rescored.sort(key=lambda pair: pair[1], reverse=True)
    return [item for item, _score in rescored[:top_k]]


def _apply_combined_score_recency(
    items: list[Any],
    *,
    entity_type: str,
    top_k: int,
    cfg: RecencyConfig,
) -> list[Any]:
    if entity_type == "profiles" and all(
        isinstance(item, ScoredItem) and item.score is not None for item in items
    ):
        with candidate_attention(items):
            return _score_combined_recency(
                items, entity_type=entity_type, top_k=top_k, cfg=cfg
            )
    return _score_combined_recency(items, entity_type=entity_type, top_k=top_k, cfg=cfg)


def _score_combined_recency(
    items: list[Any],
    *,
    entity_type: str,
    top_k: int,
    cfg: RecencyConfig,
) -> list[Any]:
    if not items:
        return []
    scored_items: list[tuple[Any, float]] = []
    for item in items:
        if not isinstance(item, ScoredItem) or item.score is None:
            logger.warning(
                "event=search_recency_missing_scores entity_type=%s items=%d",
                entity_type,
                len(items),
            )
            return _unwrap_items(items)[:top_k]
        scored_items.append((item.item, item.score))
    now = int(datetime.now(UTC).timestamp())
    rescored = []
    for item, score in scored_items:
        freshness = decay_for_item(item, entity_type=entity_type, now=now)
        rescored.append(
            (
                item,
                score * multiplicative_factor(freshness, cfg.max_penalty_frac),
            )
        )
    rescored.sort(key=lambda pair: pair[1], reverse=True)
    return [item for item, _score in rescored[:top_k]]


def _unwrap_item(item: Any) -> Any:
    return item.item if isinstance(item, ScoredItem) else item


def _unwrap_items(items: list[Any]) -> list[Any]:
    return [_unwrap_item(item) for item in items]


def _entity_key(kind: str, item: Any) -> EntityKey | None:
    """Return the session-dedup key for a (possibly score-wrapped) item.

    A provisional profile (a pending correction served under its
    predecessor's ``profile_id``) is keyed under its own kind by its proposal
    and that ``profile_id``. A session already shown the predecessor is shown
    the corrected text once, the same proposal is not shown twice, no
    canonical profile ID can collide with it, and a marker on one profile can
    never suppress another.
    """
    entity = _unwrap_item(item)
    raw_id = getattr(entity, _ENTITY_ID_ATTRS[kind], None)
    if raw_id in (None, "", 0):
        return None
    if kind == "profile" and (proposal_id := _provisional_proposal_id(entity)):
        return ("profile_correction", f"{proposal_id}:{raw_id}")
    return (kind, str(raw_id))


def _provisional_proposal_id(profile: Any) -> str | None:
    """The proposal a served profile's provisional marker names, if any."""
    features = getattr(profile, "custom_features", None)
    marker = (
        features.get(PROVISIONAL_PROFILE_FEATURE)
        if isinstance(features, dict)
        else None
    )
    if not isinstance(marker, dict) or marker.get("status") != "provisional":
        return None
    proposal_id = marker.get("proposal_id")
    return str(proposal_id) if proposal_id else None


def _drop_seen_items(
    items: list[Any], kind: str, seen: frozenset[EntityKey]
) -> list[Any]:
    return [item for item in items if _entity_key(kind, item) not in seen]


def _served_entity_keys(response: UnifiedSearchResponse) -> list[EntityKey]:
    arms: tuple[tuple[str, list[Any]], ...] = (
        ("profile", response.profiles or []),
        ("user_playbook", response.user_playbooks or []),
        ("agent_playbook", response.agent_playbooks or []),
    )
    return [
        key
        for kind, items in arms
        for item in items
        if (key := _entity_key(kind, item)) is not None
    ]


def _suppress_source_user_playbooks(
    *,
    storage: BaseStorage,
    agent_playbooks: list[AgentPlaybook],
    user_playbooks: list[UserPlaybook],
    strict: bool = False,
) -> list[UserPlaybook]:
    """Drop user playbooks already represented by returned agent playbooks."""
    if not agent_playbooks or not user_playbooks:
        return user_playbooks

    source_user_playbook_ids: set[int] = set()
    agent_ids_needing_lookup: list[int] = []
    for playbook in agent_playbooks:
        source_ids = getattr(playbook, _SOURCE_USER_PLAYBOOK_IDS_KEY, None)
        if source_ids is None:
            agent_playbook_id = int(getattr(playbook, "agent_playbook_id", 0) or 0)
            if agent_playbook_id:
                agent_ids_needing_lookup.append(agent_playbook_id)
            continue
        source_user_playbook_ids.update(int(source_id) for source_id in source_ids)

    if agent_ids_needing_lookup:
        lookup = getattr(
            storage, "get_source_user_playbook_ids_for_agent_playbooks", None
        )
        if strict and not callable(lookup):
            raise ReadinessUnavailableError("Playbook source linkage is unavailable")
        if callable(lookup):
            try:
                source_ids_by_agent = cast(
                    dict[int, list[int]], lookup(agent_ids_needing_lookup)
                )
                for source_ids in source_ids_by_agent.values():
                    source_user_playbook_ids.update(
                        int(source_id) for source_id in source_ids
                    )
            except search_runtime.SearchDeadlineError:
                raise
            except Exception as exc:
                if strict:
                    raise ReadinessUnavailableError(
                        "Playbook source linkage is unavailable"
                    ) from exc
                logger.warning(
                    "Failed to resolve source user playbooks for unified search suppression",
                    exc_info=True,
                )

    if not source_user_playbook_ids:
        return user_playbooks

    filtered = [
        playbook
        for playbook in user_playbooks
        if int(getattr(playbook, "user_playbook_id", 0) or 0)
        not in source_user_playbook_ids
    ]
    suppressed_count = len(user_playbooks) - len(filtered)
    if suppressed_count:
        with profile_step(
            "search.suppress_source_user_playbooks",
            suppressed_count=suppressed_count,
            source_user_playbook_count=len(source_user_playbook_ids),
        ):
            pass
    return filtered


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


def _embed_query_within_budget(storage: BaseStorage, query: str) -> list[float]:
    """Embed a search query, waiting no longer than Phase A's budget allows.

    The provider's own timeouts are per transport phase (an HTTP client bounds
    connect and read separately), so a slow connect followed by a stalled read
    can outlast the budget they were each given. Under a search deadline the
    call therefore runs on the search worker pool and the request waits for it
    only until the model-call deadline (``_phase_a_model_budget``). A worker
    that has not answered by then is left running but stays tracked by the
    request scope, which keeps admission until it exits; the search proceeds to
    the FTS fallback. Such a worker is held until the provider returns, so the
    pool admits query embeddings only within its share after
    ``_SEARCH_FALLBACK_RESERVE_WORKERS``, keeping workers for retrieval. Query reformulation needs no such wrapper: its completion
    already runs in a child process killed at the same deadline.

    Args:
        query (str): The (possibly reformulated) query text to embed.
        storage (BaseStorage): Storage whose embedder produces the vector.

    Returns:
        list[float]: The query embedding.

    Raises:
        CallDeadlineExceededError: The embedding did not answer within the budget.
        QueryEmbeddingCapacityError: Query embeddings already hold their share
            of the search workers (``_SEARCH_FALLBACK_RESERVE_WORKERS``).
    """
    embed = partial(storage._get_embedding, query, purpose="query")  # type: ignore[reportAttributeAccessIssue]
    scope = search_runtime.current()
    if scope is None or scope.deadline is None:
        return embed()
    # Spend no worker on an already-expired Phase A budget.
    remaining_call_time(search_runtime.remaining(inf))
    future = _submit_with_current_context(
        partial(
            _SEARCH_FANOUT_EXECUTOR.submit_leaving_reserve,
            reserve=_SEARCH_FALLBACK_RESERVE_WORKERS,
        ),
        embed,
    )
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


def _get_cached_query_embedding(
    storage: BaseStorage,
    query: str,
) -> list[float]:
    """Return a cached query embedding when available."""
    global _embedding_cache_next_pressure_check

    if _EMBEDDING_CACHE_TTL_SECONDS == 0:
        return _embed_query_within_budget(storage, query)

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

    embedding = _embed_query_within_budget(storage, query)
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


def _search_agent_playbooks_via_storage(
    storage: BaseStorage,
    query: str,
    top_k: int,
    threshold: float,
    agent_version: str | None,
    playbook_name: str | None,
    allowed_statuses: list[PlaybookStatus] | None,
    options: SearchOptions,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    tags: list[str] | None = None,
    source: str | None = None,
) -> list[AgentPlaybook]:
    """Search agent playbooks, restricted to one or more approval statuses.

    When ``allowed_statuses`` is None or empty, falls back to
    ``_DEFAULT_AGENT_PLAYBOOK_STATUSES`` (APPROVED + PENDING). Callers that
    genuinely want REJECTED playbooks must opt in by passing the full list.
    ``start_time``/``end_time`` bound ``created_at`` (query-derived time
    windows from reformulation temporal signals; unset when the query names
    no window). ``tags`` matches playbooks having any requested tag (OR
    semantics); None or an empty list disables tag filtering.
    """
    with profile_step(
        "search.branch.agent_playbooks",
        backend=storage_backend_name(storage),
        top_k=top_k,
    ) as span:
        statuses = (
            list(allowed_statuses)
            if allowed_statuses
            else list(_DEFAULT_AGENT_PLAYBOOK_STATUSES)
        )
        request = SearchAgentPlaybookRequest(
            query=query,
            agent_version=agent_version,
            playbook_name=playbook_name,
            source=source,
            tags=tags,
            status_filter=[None],
            playbook_status_filter=statuses,
            threshold=threshold,
            top_k=top_k,
            search_mode=options.search_mode,
            start_time=start_time,
            end_time=end_time,
        )
        results: list[AgentPlaybook] = []
        seen_ids: set[str] = set()
        for playbook in storage.search_agent_playbooks(request, options):
            playbook_id = str(getattr(playbook, "agent_playbook_id", ""))
            if playbook_id and playbook_id not in seen_ids:
                seen_ids.add(playbook_id)
                results.append(playbook)
                if len(results) >= top_k:
                    break
        span.set_data("result_count", len(results))
        return results


def _search_profiles_via_storage(
    storage: BaseStorage,
    query: str,
    top_k: int,
    threshold: float,
    user_id: str | None,
    embedding: list[float] | None,
    search_mode: SearchMode,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    tags: list[str] | None = None,
    source: str | None = None,
) -> list[UserProfile] | None:
    """Search profiles via storage.search_user_profile.

    Returns ``None`` -- not ``[]`` -- when the search FAILED, so a storage
    outage is distinguishable from "this user genuinely has no matching
    profile". Collapsing the two lets a dead pooled connection surface to an
    agent as an empty, successful answer.

    Args:
        storage (BaseStorage): Storage instance
        query (str): Search query text
        top_k (int): Maximum results
        threshold (float): Minimum match threshold
        user_id (Optional[str]): User ID filter (required for profile search)
        tags (Optional[list[str]]): Match profiles having any requested tag
        embedding (Optional[list[float]]): Pre-computed query embedding, or None for text-only search
        search_mode (SearchMode): Search mode (hybrid/vector/fts)
        start_time (Optional[datetime]): Lower bound on last_modified_timestamp
            (query-derived time window from reformulation temporal signals;
            unset when the query names no window)
        end_time (Optional[datetime]): Upper bound on last_modified_timestamp

    Returns:
        list[UserProfile] | None: Matching profiles ([] when none match or no
            ``user_id`` was given), or None when the search itself failed.
    """
    with profile_step(
        "search.branch.profiles",
        backend=storage_backend_name(storage),
        top_k=top_k,
    ) as span:
        if not user_id:
            span.set_data("result_count", 0)
            return []
        try:
            profiles = storage.search_user_profile(
                SearchUserProfileRequest(
                    user_id=user_id,
                    query=query,
                    top_k=top_k,
                    threshold=threshold,
                    tags=tags,
                    source=source,
                    search_mode=search_mode,
                    start_time=start_time,
                    end_time=end_time,
                ),
                status_filter=[None],
                query_embedding=embedding,
            )
            span.set_data("result_count", len(profiles))
            return profiles
        except Exception as e:
            span.set_data("result_count", 0)
            logger.error("Profile search failed: %s", e)
            return None


def _search_user_playbooks_via_storage(
    storage: BaseStorage,
    request: SearchUserPlaybookRequest,
    options: SearchOptions,
) -> list[UserPlaybook]:
    with profile_step(
        "search.branch.user_playbooks",
        backend=storage_backend_name(storage),
        top_k=request.top_k,
    ) as span:
        user_playbooks = storage.search_user_playbooks(request, options)
        span.set_data("result_count", len(user_playbooks))
        return user_playbooks


def _submit_with_current_context[T: (Future[Any], Future[Any] | None)](
    submit: Callable[[Callable[[], object]], T],
    fn: Callable[..., object],
    *args: object,
    **kwargs: object,
) -> T:
    search_runtime.checkpoint()
    context = contextvars.copy_context()
    submitted = time.monotonic()
    scope = search_runtime.current()
    queue_key = object()
    if scope is not None:
        with scope.lock:
            scope.active[queue_key] = ("search.worker_queue", submitted)
            scope.phase_counts["search.worker_queue"] = (
                scope.phase_counts.get("search.worker_queue", 0) + 1
            )

    def run() -> object:
        scope = search_runtime.current()
        if scope is not None:
            with scope.lock:
                scope.active.pop(queue_key, None)
                scope.intervals.append(
                    ("search.worker_queue", submitted, time.monotonic())
                )
        search_runtime.checkpoint()
        return fn(*args, **kwargs)

    try:
        future = submit(lambda: context.run(run))
    except BaseException:
        if scope is not None:
            with scope.lock:
                scope.active.pop(queue_key, None)
                scope.intervals.append(
                    ("search.worker_queue", submitted, time.monotonic())
                )
        raise
    if future is None:
        if scope is not None:
            with scope.lock:
                scope.active.pop(queue_key, None)
                if scope.phase_counts["search.worker_queue"] == 1:
                    del scope.phase_counts["search.worker_queue"]
                else:
                    scope.phase_counts["search.worker_queue"] -= 1
        return future
    # Future.cancel() leaves its WorkItem in ThreadPoolExecutor's queue.
    # Keep ownership until this wrapper is dequeued; checkpoint skips expired
    # work without running a query, and admission remains bounded meanwhile.
    search_runtime.track(future, cancel_queued=False)
    return future


def try_submit_search_work(fn: Callable[[], object]) -> Future[Any] | None:
    """Start optional work only when no accepted work needs the slot."""
    return _submit_with_current_context(_SEARCH_FANOUT_EXECUTOR.submit_if_idle, fn)


class UnifiedSearchService:
    """Class handle for the classic unified search pipeline.

    Wraps :func:`run_unified_search` so the dispatcher factory can return an
    object whose ``__class__.__name__`` can be inspected uniformly alongside
    the agentic search service.

    Args:
        llm_client (LiteLLMClient): Configured LLM client.
        request_context (RequestContext): Current request context.
    """

    def __init__(
        self,
        llm_client: LiteLLMClient,
        request_context: RequestContext,
    ) -> None:
        self.llm_client = llm_client
        self.request_context = request_context


def _combined_rpc_unavailable(exc: BaseException) -> bool:
    """Only missing SQL capability may start compatibility fan-out on HTTP search."""
    seen: set[int] = set()
    while id(exc) not in seen:
        seen.add(id(exc))
        if (
            isinstance(exc, NotImplementedError)
            or getattr(exc, "pgcode", None) == "42883"
        ):
            return True
        if getattr(exc, "code", None) == "PGRST202":
            return True
        cause = exc.__cause__ or exc.__context__
        if cause is None:
            break
        exc = cause
    return False
