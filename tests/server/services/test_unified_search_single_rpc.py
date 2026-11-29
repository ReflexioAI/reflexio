"""Phase B single-RPC routing: combined storage call, fallback, kill switch."""

import threading
import time
from typing import Any, cast

import pytest

from reflexio.models.api_schema.retriever_schema import UnifiedSearchRequest
from reflexio.models.api_schema.service_schemas import (
    AgentPlaybook,
    PlaybookStatus,
    UserPlaybook,
)
from reflexio.models.config_schema import SearchMode
from reflexio.server import search_runtime
from reflexio.server.services import unified_search_service as uss
from reflexio.server.services.pre_retrieval import ReformulationResult
from reflexio.server.services.storage.storage_base import BaseStorage


def _agent_playbook(playbook_id: int, content: str) -> AgentPlaybook:
    return AgentPlaybook(
        agent_playbook_id=playbook_id, agent_version="v1", content=content
    )


class _CombinedStorage:
    """Fake storage advertising the combined Phase B capability."""

    embedding_model_name = "local/minilm-l6-v2"
    supports_embedding = True
    supports_unified_hybrid_search = True

    def __init__(
        self,
        result: tuple[list[Any], list[Any], list[Any]] = ([], [], []),
        raise_on_combined: bool = False,
    ) -> None:
        self.result = result
        self.raise_on_combined = raise_on_combined
        self.combined_calls: list[dict[str, Any]] = []
        self.scored_calls: list[dict[str, Any]] = []
        self.fanout_calls: list[str] = []

    def unified_hybrid_search(self, **kwargs: Any):
        self.combined_calls.append(kwargs)
        if self.raise_on_combined:
            raise RuntimeError("function public.unified_hybrid_search does not exist")
        return self.result

    # Selected instead of ``unified_hybrid_search`` when recency is on, since
    # recency needs the per-row ``combined_score`` sidecars.
    def unified_hybrid_search_scored(self, **kwargs: Any):
        self.scored_calls.append(kwargs)
        if self.raise_on_combined:
            raise RuntimeError("function public.unified_hybrid_search does not exist")
        return self.result

    # Per-arm methods used by the fan-out fallback path.
    def search_user_profile(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        self.fanout_calls.append("profiles")
        return []

    def search_agent_playbooks(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        self.fanout_calls.append("agent_playbooks")
        return []

    def search_user_playbooks(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        self.fanout_calls.append("user_playbooks")
        return []


class _MissingCombinedMethodStorage:
    embedding_model_name = "local/minilm-l6-v2"
    supports_embedding = True
    supports_unified_hybrid_search = True

    def __init__(self) -> None:
        self.fanout_calls: list[str] = []

    def search_user_profile(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        self.fanout_calls.append("profiles")
        return []

    def search_agent_playbooks(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        self.fanout_calls.append("agent_playbooks")
        return []

    def search_user_playbooks(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        self.fanout_calls.append("user_playbooks")
        return []


def _run_phase_b(
    storage: _CombinedStorage,
    *,
    user_id: str | None = "u",
    tags: list[str] | None = None,
    source: str | None = None,
    recency_on: bool = False,
):
    return uss._run_phase_b(
        request=UnifiedSearchRequest(
            query="q", user_id=user_id, tags=tags, source=source, top_k=5
        ),
        org_id="o",
        storage=cast(BaseStorage, storage),
        embedding=[0.1, 0.2],
        query="q",
        top_k=5,
        threshold=0.3,
        recency_on=recency_on,
    )


def test_single_rpc_used_when_supported(monkeypatch):
    monkeypatch.delenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", raising=False)
    playbooks = [
        _agent_playbook(1, "a"),
        _agent_playbook(1, "dup"),
        _agent_playbook(2, "b"),
    ]
    user_playbooks = [UserPlaybook(agent_version="v1", request_id="r1", content="up")]
    storage = _CombinedStorage(result=([], playbooks, user_playbooks))

    profiles, agent_playbooks, returned_user_playbooks = _run_phase_b(storage)

    assert len(storage.combined_calls) == 1
    assert storage.fanout_calls == []
    call = storage.combined_calls[0]
    assert call["include_profiles"] is True
    assert call["include_agent_playbooks"] is True
    assert call["include_user_playbooks"] is True
    assert call["agent_playbook_statuses"] == [
        PlaybookStatus.APPROVED,
        PlaybookStatus.PENDING,
    ]
    # Duplicate agent playbook ids are deduped, mirroring the fan-out path.
    assert agent_playbooks is not None
    assert [p.agent_playbook_id for p in agent_playbooks] == [1, 2]
    assert profiles == []
    assert returned_user_playbooks == user_playbooks


def test_single_rpc_skips_profiles_without_user_id(monkeypatch):
    monkeypatch.delenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", raising=False)
    storage = _CombinedStorage()

    _run_phase_b(storage, user_id=None)

    assert storage.combined_calls[0]["include_profiles"] is False


def test_single_rpc_passes_tag_filter(monkeypatch):
    monkeypatch.delenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", raising=False)
    storage = _CombinedStorage()

    _run_phase_b(storage, tags=["billing", "support"])

    assert storage.combined_calls[0]["tags"] == ["billing", "support"]


def test_single_rpc_passes_source_filter(monkeypatch):
    monkeypatch.delenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", raising=False)
    storage = _CombinedStorage()

    _run_phase_b(storage, source="api")

    assert storage.combined_calls[0]["source"] == "api"


def test_single_rpc_passes_tag_filter_on_scored_path(monkeypatch):
    """Recency routes to ``unified_hybrid_search_scored``; tags must survive."""
    monkeypatch.delenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", raising=False)
    storage = _CombinedStorage()

    _run_phase_b(storage, tags=["billing", "support"], recency_on=True)

    assert storage.combined_calls == []
    assert storage.scored_calls[0]["tags"] == ["billing", "support"]


def test_opt_out_disables_user_context_arms_in_single_rpc(monkeypatch):
    monkeypatch.delenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", raising=False)
    monkeypatch.setattr(
        uss,
        "_run_phase_a",
        lambda **_kwargs: (
            ReformulationResult(standalone_query="rewritten query"),
            [0.1, 0.2],
            False,
        ),
    )
    storage = _CombinedStorage()

    response = uss.run_unified_search(
        request=UnifiedSearchRequest(
            query="Create a neutral answer without using my preferences.",
            user_id="u",
        ),
        org_id="o",
        storage=cast(BaseStorage, storage),
        llm_client=cast(Any, None),
        prompt_manager=cast(Any, None),
    )

    assert response.success is True
    assert len(storage.combined_calls) == 1
    call = storage.combined_calls[0]
    assert call["include_profiles"] is False
    assert call["include_user_playbooks"] is False
    assert call["include_agent_playbooks"] is True


def test_single_rpc_failure_falls_back_to_fanout(monkeypatch):
    monkeypatch.delenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", raising=False)
    storage = _CombinedStorage(raise_on_combined=True)

    profiles, agent_playbooks, user_playbooks = _run_phase_b(storage)

    assert len(storage.combined_calls) == 1
    assert set(storage.fanout_calls) == {
        "profiles",
        "agent_playbooks",
        "user_playbooks",
    }
    assert (profiles, agent_playbooks, user_playbooks) == ([], [], [])


def test_single_rpc_missing_callable_falls_back_to_fanout(monkeypatch):
    monkeypatch.delenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", raising=False)
    storage = _MissingCombinedMethodStorage()

    profiles, agent_playbooks, user_playbooks = uss._run_phase_b(
        request=UnifiedSearchRequest(query="q", user_id="u", top_k=5),
        org_id="o",
        storage=cast(BaseStorage, storage),
        embedding=[0.1, 0.2],
        query="q",
        top_k=5,
        threshold=0.3,
    )

    assert set(storage.fanout_calls) == {
        "profiles",
        "agent_playbooks",
        "user_playbooks",
    }
    assert (profiles, agent_playbooks, user_playbooks) == ([], [], [])


def test_single_rpc_kill_switch_disables_combined_path(monkeypatch):
    monkeypatch.setenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", "0")
    storage = _CombinedStorage()

    _run_phase_b(storage)

    assert storage.combined_calls == []
    assert set(storage.fanout_calls) == {
        "profiles",
        "agent_playbooks",
        "user_playbooks",
    }


def test_http_search_pool_failure_does_not_fan_out(monkeypatch):
    from reflexio.server import search_runtime
    from reflexio.server.services.storage.error import StorageError

    storage = _CombinedStorage()

    def fail(**_kwargs):
        raise StorageError("Postgres connection pool exhausted")

    monkeypatch.setattr(storage, "unified_hybrid_search", fail)
    token = search_runtime._scope.set(search_runtime.SearchScope())
    try:
        assert _run_phase_b(storage) == (None, None, None)
        assert storage.fanout_calls == []
    finally:
        search_runtime._scope.reset(token)


@pytest.mark.parametrize("missing_callable", [False, True])
def test_http_search_missing_capability_can_fall_back(monkeypatch, missing_callable):
    from reflexio.server import search_runtime

    storage = _CombinedStorage()

    def fail(**_kwargs):
        raise NotImplementedError("combined search unsupported")

    monkeypatch.setattr(
        storage, "unified_hybrid_search", None if missing_callable else fail
    )
    state = search_runtime.SearchScope()
    token = search_runtime._scope.set(state)
    try:
        assert _run_phase_b(storage) == ([], [], [])
        assert sorted(storage.fanout_calls) == [
            "agent_playbooks",
            "profiles",
            "user_playbooks",
        ]
        assert state.counters["retrieval.combined_attempts"] == 1
        assert state.counters["retrieval.compatibility_fallbacks"] == 1
        assert state.counters["retrieval.fanout_attempts"] == 1
    finally:
        search_runtime._scope.reset(token)


@pytest.mark.parametrize("single_rpc", ["0", "1"])
def test_profile_secondary_preserves_primary_request_diagnostics(
    monkeypatch, single_rpc
):
    monkeypatch.setenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", single_rpc)
    storage = _CombinedStorage()
    scope = search_runtime.SearchScope()
    scope.search_mode = "hybrid"
    primary_shape = {
        "entity_types": ["profiles", "user_playbooks"],
        "profiles_count": 5,
    }
    scope.retrieval_shape = dict(primary_shape)
    token = search_runtime._scope.set(scope)
    try:
        result = uss._retrieve_profile_selection(
            query="python OR payments",
            top_k=20,
            search_mode=SearchMode.FTS,
            request=UnifiedSearchRequest(query="Python payments", user_id="u"),
            org_id="o",
            storage=cast(BaseStorage, storage),
            embedding=[0.1, 0.2],
            seen_keys=frozenset(),
            recency_on=False,
            recency=None,
            start_time=None,
            end_time=None,
        )
        assert result == []
        assert scope.search_mode == "hybrid"
        assert scope.retrieval_shape == primary_shape
        assert storage.combined_calls or storage.fanout_calls
        assert scope.counters  # Physical retrieval still records its own work.
    finally:
        search_runtime._scope.reset(token)


@pytest.mark.parametrize(
    ("bounded_scope", "transaction_open", "inline"),
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_combined_search_uses_existing_request_worker_only_when_bounded(
    monkeypatch, bounded_scope, transaction_open, inline
):
    monkeypatch.delenv("REFLEXIO_UNIFIED_SEARCH_SINGLE_RPC", raising=False)
    caller = threading.get_ident()
    calls: list[int] = []

    class Storage(_CombinedStorage):
        def _can_run_bounded_combined_search(self) -> bool:
            return not transaction_open

        def unified_hybrid_search(self, **kwargs: Any):
            calls.append(threading.get_ident())
            return super().unified_hybrid_search(**kwargs)

    scope = search_runtime.SearchScope(
        deadline=time.monotonic() + 5 if bounded_scope else None
    )
    token = search_runtime._scope.set(scope)
    try:
        storage = Storage()
        assert _run_phase_b(storage) == ([], [], [])
        assert len(calls) == 1
        assert (calls[0] == caller) is inline
        assert storage.fanout_calls == []
    finally:
        search_runtime._scope.reset(token)
