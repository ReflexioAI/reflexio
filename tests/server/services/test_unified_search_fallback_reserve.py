"""A hanging query provider still leaves the FTS fallback time to answer.

Phase A's provider calls (query reformulation, query embedding) fail open: a
failed reformulation keeps the original query, a failed embedding degrades the
search to FTS. That only helps if the provider gives up while the request still
has time for the fallback. These tests hang each provider at the real client
boundary -- the provider call blocks for the whole timeout the client hands it
-- and require a degraded FTS answer before the search deadline, not a 504.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
from litellm.exceptions import Timeout as ProviderTimeout

from reflexio.models.api_schema.retriever_schema import (
    UnifiedSearchRequest,
    UnifiedSearchResponse,
)
from reflexio.models.api_schema.service_schemas import AgentPlaybook
from reflexio.models.config_schema import SearchMode
from reflexio.server import search_runtime
from reflexio.server.llm import _litellm_embedding
from reflexio.server.llm._litellm_types import LLMHardTimeoutError
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.prompt.prompt_manager import PromptManager
from reflexio.server.services import unified_search_service as uss
from reflexio.server.services.retrieval import query_embedding
from reflexio.server.services.storage.storage_base import BaseStorage

# Short enough to keep the suite fast, long enough that the fallback reserve
# leaves Phase A a real (non-zero) provider budget.
_SEARCH_BUDGET_SECONDS = 2.0
_CLOUD_EMBEDDING_MODEL = "openai/text-embedding-3-small"
# The suite-wide autouse fixture stubs this seam with deterministic vectors.
# These tests hang the provider beneath it, so they need the real dispatch.
_REAL_EMBED_TEXTS = LiteLLMClient._embed_texts


class _CloudEmbeddingStorage:
    """The storage surface Phase A uses, embedding through the real client."""

    supports_embedding = True
    embedding_model_name = _CLOUD_EMBEDDING_MODEL
    embedding_dimensions = 0

    def __init__(self, client: LiteLLMClient) -> None:
        self._client = client
        self._query_embedding_cache_identity = object()

    def _get_embedding(
        self, text: str, purpose: Literal["document", "query"] = "document"
    ) -> list[float]:
        return self._client.get_embedding(
            text, self.embedding_model_name, purpose=purpose
        )


def _hanging_embedding(**kwargs: Any) -> Any:
    """A provider that never answers: block for the whole client timeout."""
    time.sleep(float(kwargs["timeout"]))
    raise ProviderTimeout(
        message="synthetic embedding hang",
        model=kwargs["model"],
        llm_provider="openai",
    )


def _hanging_completion(
    _client: LiteLLMClient, _params: dict[str, Any], deadline: float
) -> Any:
    """A completion that never answers: the hard-timeout kill fires at ``deadline``."""
    time.sleep(max(0.0, deadline - time.monotonic()))
    raise LLMHardTimeoutError("synthetic completion hang")


def _healthy_embedding(**kwargs: Any) -> Any:
    return SimpleNamespace(data=[{"index": 0, "embedding": [0.1, 0.2, 0.3]}])


def _search(
    monkeypatch: pytest.MonkeyPatch,
    *,
    enable_reformulation: bool,
    budget: float = _SEARCH_BUDGET_SECONDS,
    real_fanout: bool = False,
) -> tuple[UnifiedSearchResponse, dict[str, Any], float]:
    """Run unified search under a request deadline; retrieval is a fast FTS read.

    By default Phase B is replaced inline. ``real_fanout`` keeps the real Phase
    B, which runs each arm on the search worker pool, and fakes only the read.
    """
    phase_b: dict[str, Any] = {}

    def fast_agent_playbook_read(
        _storage: object, query: str, *_args: Any, **_kwargs: Any
    ) -> list[AgentPlaybook]:
        # A real storage read checks the request deadline before it runs.
        phase_b["remaining"] = search_runtime.remaining()
        phase_b["query"] = query
        return [AgentPlaybook(agent_version="v1", content="fts hit")]

    def fast_phase_b(**kwargs: Any) -> tuple[list, list, list]:
        phase_b["search_mode"] = kwargs["search_mode"]
        return ([], fast_agent_playbook_read(None, kwargs["query"]), [])

    if real_fanout:
        monkeypatch.setattr(
            uss, "_search_agent_playbooks_via_storage", fast_agent_playbook_read
        )
    else:
        monkeypatch.setattr(uss, "_run_phase_b", fast_phase_b)
    monkeypatch.setattr(LiteLLMClient, "_embed_texts", _REAL_EMBED_TEXTS)
    monkeypatch.setattr(query_embedding, "_EMBEDDING_CACHE_TTL_SECONDS", 0)
    client = LiteLLMClient(LiteLLMConfig(model="gpt-4o"))
    storage = _CloudEmbeddingStorage(client)
    request = UnifiedSearchRequest(
        query="what did we decide",
        entity_types=["agent_playbooks"],
        search_mode=SearchMode.HYBRID,
        enable_reformulation=enable_reformulation,
    )
    scope = search_runtime.SearchScope()
    scope.deadline = scope.started + budget
    token = search_runtime._scope.set(scope)
    try:
        response = uss.run_unified_search(
            request=request,
            org_id="org-fallback-reserve",
            storage=cast(BaseStorage, storage),
            llm_client=client,
            prompt_manager=PromptManager(),
        )
    finally:
        search_runtime._scope.reset(token)
    return response, phase_b, time.monotonic() - scope.started


def _assert_degraded_fts_within_deadline(
    response: UnifiedSearchResponse,
    phase_b: dict[str, Any],
    elapsed: float,
    budget: float = _SEARCH_BUDGET_SECONDS,
) -> None:
    assert response.success is True
    assert response.search_mode_effective == SearchMode.FTS.value
    assert [p.content for p in response.agent_playbooks] == ["fts hit"]
    assert phase_b.get("search_mode", SearchMode.FTS) == SearchMode.FTS
    # The fallback got its whole reserve, and the request finished in budget.
    assert phase_b["remaining"] >= uss.SEARCH_FALLBACK_RESERVE_SECONDS * 0.9
    assert elapsed < budget


def test_hanging_query_embedder_leaves_time_for_fts(monkeypatch) -> None:
    monkeypatch.setattr(_litellm_embedding.litellm, "embedding", _hanging_embedding)

    response, phase_b, elapsed = _search(monkeypatch, enable_reformulation=False)

    _assert_degraded_fts_within_deadline(response, phase_b, elapsed)


def test_embedder_overrunning_its_per_phase_timeouts_leaves_time_for_fts(
    monkeypatch,
) -> None:
    """A slow connect then a stalled read outlasts the timeout given to each.

    HTTP clients bound connect and read separately, so a provider handed the
    whole Phase A budget can still take nearly twice that. The search must stop
    waiting at the budget, not when the provider's transport gives up.
    """
    # Phase A's budget must exceed the reserve so connect + read (about twice
    # the budget) runs past the search deadline itself.
    budget = 3.0
    released = threading.Event()
    timeouts: list[float] = []

    def slow_connect_then_stalled_read(**kwargs: Any) -> Any:
        timeout = float(kwargs["timeout"])
        timeouts.append(timeout)
        released.wait(timeout * 0.9)  # connect: just inside its own limit
        released.wait(timeout)  # read: stalls to its own limit
        raise ProviderTimeout(
            message="synthetic read stall",
            model=kwargs["model"],
            llm_provider="openai",
        )

    monkeypatch.setattr(
        _litellm_embedding.litellm, "embedding", slow_connect_then_stalled_read
    )
    try:
        response, phase_b, elapsed = _search(
            monkeypatch, enable_reformulation=False, budget=budget
        )
    finally:
        released.set()  # let an abandoned provider call finish promptly

    assert len(timeouts) == 1
    assert timeouts[0] > uss.SEARCH_FALLBACK_RESERVE_SECONDS
    _assert_degraded_fts_within_deadline(response, phase_b, elapsed, budget)


def test_hanging_embeddings_cannot_starve_the_fts_workers(monkeypatch) -> None:
    """Abandoned embeddings keep their workers; retrieval must still get one.

    Each search below stops waiting for a hung embedding and leaves it running
    on the search worker pool. Without a worker reserve, a few such searches
    fill the pool and the next one's FTS arm queues behind them until the
    deadline. The real Phase B fan-out runs on the same pool here.
    """
    workers = 4
    pool = uss._SearchWorkerPool(workers, thread_name_prefix="test-search")
    monkeypatch.setattr(uss, "_SEARCH_FANOUT_EXECUTOR", pool)
    budget = 1.5
    released = threading.Event()
    dispatched: list[float] = []

    def hung_embedding(**kwargs: Any) -> Any:
        dispatched.append(float(kwargs["timeout"]))
        released.wait(30)
        raise ProviderTimeout(
            message="synthetic hang", model=kwargs["model"], llm_provider="openai"
        )

    monkeypatch.setattr(_litellm_embedding.litellm, "embedding", hung_embedding)
    try:
        for _ in range(workers + 1):
            response, phase_b, elapsed = _search(
                monkeypatch, enable_reformulation=False, budget=budget, real_fanout=True
            )
            _assert_degraded_fts_within_deadline(response, phase_b, elapsed, budget)
    finally:
        released.set()
        pool._executor.shutdown(wait=True)
    # Only the share left after the reserve ever reached the provider.
    assert len(dispatched) == workers - uss._SEARCH_FALLBACK_RESERVE_WORKERS


def test_hanging_reformulator_leaves_time_for_fts(monkeypatch) -> None:
    completions: list[float] = []
    embeddings: list[dict[str, Any]] = []

    def hanging_completion(
        client: LiteLLMClient, params: dict[str, Any], deadline: float
    ) -> Any:
        completions.append(deadline)
        return _hanging_completion(client, params, deadline)

    def embedding(**kwargs: Any) -> Any:
        embeddings.append(kwargs)
        return _healthy_embedding(**kwargs)

    monkeypatch.setattr(_litellm_embedding.litellm, "embedding", embedding)
    monkeypatch.setattr(LiteLLMClient, "_run_completion", hanging_completion)
    submitted: list[object] = []
    pool = uss._SEARCH_FANOUT_EXECUTOR
    submit = pool.submit_leaving_reserve

    def recording_submit(fn: Any, *, reserve: int) -> Any:
        submitted.append(fn)
        return submit(fn, reserve=reserve)

    monkeypatch.setattr(pool, "submit_leaving_reserve", recording_submit)

    response, phase_b, elapsed = _search(monkeypatch, enable_reformulation=True)

    _assert_degraded_fts_within_deadline(response, phase_b, elapsed)
    # The reformulator was dispatched and hung through Phase A's whole budget,
    # so the (healthy) embedder was never called -- nor given a search worker
    # -- and search fell back to FTS with the original query.
    assert len(completions) == 1
    assert embeddings == []
    assert submitted == []
    assert phase_b["query"] == "what did we decide"


def test_healthy_providers_keep_hybrid_search(monkeypatch) -> None:
    """The reserve bounds slow providers only; a healthy embedding is used."""
    monkeypatch.setattr(_litellm_embedding.litellm, "embedding", _healthy_embedding)

    response, phase_b, _ = _search(monkeypatch, enable_reformulation=False)

    assert response.success is True
    assert response.search_mode_effective is None
    assert phase_b["search_mode"] == SearchMode.HYBRID
