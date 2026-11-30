"""The open-world attempt driver: builder, fast half, slow half, compaction.

Covers the decisions that need no provider and no evidence fixture -- who may
build a pipeline and from what, the readiness and storage-surface refusals, the
fast half's argument and incumbent refusals, how a freeze conflict reaches the
caller, the slow half's no-claim and no-candidate outcomes, the abstain
diagnostics and the compaction preparer's fenced checkpoint trail -- plus the
builder's real object graph on SQLite storage, with no model call.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from reflexio.models.api_schema.domain import OptimizationJobClaim
from reflexio.models.api_schema.domain.entities import UserPlaybook
from reflexio.models.config_schema import APIKeyConfig, Config, LLMConfig
from reflexio.server.llm import model_defaults
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.services.offline_tuner import attempt_driver as driver
from reflexio.server.services.offline_tuner import (
    candidate_projector as projector_module,
)
from reflexio.server.services.offline_tuner.candidate_projector import (
    DEFAULT_TRANSFORM_LABEL,
    derive_final_version_projector_code_digest,
    derive_projector_code_digest,
)
from reflexio.server.services.offline_tuner.config import generation_model_available
from reflexio.server.services.offline_tuner.evidence.compaction import CompactionError
from reflexio.server.services.offline_tuner.evidence.open_world_store import (
    OpenWorldEvidenceConflictError,
)
from reflexio.server.services.offline_tuner.open_world import analyst as analyst_module
from reflexio.server.services.offline_tuner.open_world import (
    compaction as open_world_compaction,
)
from reflexio.server.services.offline_tuner.open_world import (
    publication as publication_module,
)
from reflexio.server.services.offline_tuner.open_world import (
    rule_evidence_authority as method_authority,
)
from reflexio.server.services.offline_tuner.open_world import (
    rule_evidence_runtime as method_runtime,
)
from reflexio.server.services.offline_tuner.open_world_records import (
    EVIDENCE_SOURCE_READ_BUDGET_EXCEEDED,
    EVIDENCE_SOURCE_READ_DEADLINE_EXCEEDED,
    OpenWorldEvidenceSourceReadLimitError,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage

ORG_ID = "org-attempt-driver"
PLAYBOOK_ID = 17
_DAY = driver.ATTEMPT_CYCLE_SECONDS
_EMBEDDING_MODEL = "test-provider/test-embedding-model"
_GATE_PROVIDER = "deterministic-fixture"


def _playbook(**changes: object) -> UserPlaybook:
    playbook = UserPlaybook(
        user_playbook_id=PLAYBOOK_ID,
        user_id="user-1",
        agent_version="v1",
        request_id="request-1",
        content="Confirm the order id before refunding.",
        trigger="refund request",
    )
    return playbook.model_copy(update=changes)


def _generation_client(model: str = "gpt-4o-2024-08-06") -> LiteLLMClient:
    """A composable LiteLLM client that needs no credential to construct.

    No request is ever issued from any test in this file.
    """
    return LiteLLMClient(LiteLLMConfig(model=model))


def _never_project() -> str:
    raise AssertionError("no compaction write may ask for a project here")


@pytest.fixture
def storage(tmp_path: Path) -> Generator[SQLiteStorage]:
    store = SQLiteStorage(org_id=ORG_ID, db_path=str(tmp_path / "driver.db"))
    try:
        yield store
    finally:
        store.conn.close()


def _seam_build(storage: Any, **changes: Any) -> driver.OpenWorldPipeline:
    arguments: dict[str, Any] = {
        "org_id": ORG_ID,
        "storage": storage,
        "prompt_manager": cast(Any, None),
        "embedding_model_resolver": lambda: _EMBEDDING_MODEL,
        "generation_client": _generation_client(),
        "_authorization": driver._IN_PROCESS_SEAM_TOKEN,
    }
    arguments.update(changes)
    return driver.build_open_world_pipeline(**arguments)


# --------------------------------------------------------------------------
# Method readiness
# --------------------------------------------------------------------------


class _Readiness:
    def __init__(self, answer: bool | Exception) -> None:
        self.answer = answer
        self.calls = 0

    def rule_evidence_method_ready(self) -> bool:
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize(
    "answer", [False, RuntimeError("relation does not exist")], ids=["held", "raises"]
)
def test_tuning_is_refused_while_the_method_is_not_ready(
    answer: bool | Exception,
) -> None:
    storage = _Readiness(answer)

    with pytest.raises(driver.OpenWorldMethodNotReadyError):
        driver.require_rule_evidence_method_ready(storage)
    assert storage.calls == 1


def test_a_ready_method_schema_passes_the_readiness_gate() -> None:
    driver.require_rule_evidence_method_ready(_Readiness(True))
    assert driver.rule_evidence_method_ready(_Readiness(True)) is True


def test_a_failed_readiness_read_is_logged_without_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "https://user:secret-pass@provider.invalid?token=secret-token"

    with caplog.at_level(logging.WARNING):
        assert (
            driver.rule_evidence_method_ready(_Readiness(RuntimeError(secret))) is False
        )

    message = caplog.records[-1].getMessage()
    assert "event=offline_tuner_method_readiness_failed" in message
    assert "exception_type=RuntimeError" in message
    assert "secret" not in caplog.text and "provider.invalid" not in caplog.text


# --------------------------------------------------------------------------
# The builder's authorization and storage refusals
# --------------------------------------------------------------------------

_POISONED: tuple[tuple[Any, str], ...] = (
    (analyst_module._LiteLLMOpenWorldModelClient, "composed the LiteLLM transport"),
    (method_authority.RuleEvidenceMethod, "constructed the rule-evidence method"),
    (method_runtime.RuleEvidenceAnalysisStore, "constructed the analysis store"),
    (projector_module.OpenWorldCandidateSearchProjector, "constructed the projector"),
    (publication_module.OpenWorldProvisionalPublisher, "constructed the publisher"),
)


def _poison_every_open_world_constructor(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    for target, message in _POISONED:

        def _fail(_self: Any, *_args: Any, _message: str = message, **_kwargs: Any):
            raise AssertionError(f"{action} {_message}")

        monkeypatch.setattr(target, "__init__", _fail)


def test_a_bare_builder_call_is_refused_before_anything_is_constructed(
    monkeypatch: pytest.MonkeyPatch, storage: SQLiteStorage
) -> None:
    _poison_every_open_world_constructor(monkeypatch, "an unauthorized build")

    with pytest.raises(driver.OpenWorldCompositionUnauthorizedError):
        _seam_build(storage, _authorization=None)


def test_the_poison_fires_on_an_authorized_build(
    monkeypatch: pytest.MonkeyPatch, storage: SQLiteStorage
) -> None:
    """Falsification: a green refusal above must be a refusal, not an absence."""
    _poison_every_open_world_constructor(monkeypatch, "the authorized build")

    with pytest.raises(AssertionError, match="the authorized build composed"):
        _seam_build(storage)


@pytest.mark.parametrize("impostor", [object(), True, "in-process-seam"])
def test_the_authorization_check_is_an_identity_check_not_a_truthiness_check(
    storage: SQLiteStorage, impostor: object
) -> None:
    with pytest.raises(driver.OpenWorldCompositionUnauthorizedError):
        _seam_build(storage, _authorization=impostor)


def test_both_tokens_authorize_and_are_distinct(storage: SQLiteStorage) -> None:
    assert driver._GATED_COMPOSITION_TOKEN is not driver._IN_PROCESS_SEAM_TOKEN
    gated = _seam_build(storage, _authorization=driver._GATED_COMPOSITION_TOKEN)
    assert gated.method.qualification_receipt["passed"] is True


def test_the_seam_token_does_not_admit_a_non_storage_object() -> None:
    with pytest.raises(TypeError, match="real BaseStorage boundary"):
        _seam_build(cast(Any, _Readiness(True)))


class _StorageMissingTheSnapshotRead(SQLiteStorage):
    """SQLite with one port member hidden, so ``hasattr`` answers False."""

    @property
    def load_open_world_evidence_snapshot(self) -> Any:  # type: ignore[override]
        raise AttributeError("hidden for this test")


def test_a_storage_missing_a_port_member_is_refused_and_named(tmp_path: Path) -> None:
    store = _StorageMissingTheSnapshotRead(
        org_id=ORG_ID, db_path=str(tmp_path / "surface.db")
    )
    try:
        with pytest.raises(driver.OpenWorldStorageSurfaceError) as caught:
            _seam_build(store)
    finally:
        store.conn.close()

    message = str(caught.value)
    assert "_StorageMissingTheSnapshotRead" in message
    assert "load_open_world_evidence_snapshot" in message
    assert "rule_evidence_method_ready" not in message


def test_the_authorization_refusal_precedes_the_storage_surface_check(
    tmp_path: Path,
) -> None:
    store = _StorageMissingTheSnapshotRead(
        org_id=ORG_ID, db_path=str(tmp_path / "unauthorized.db")
    )
    try:
        with pytest.raises(driver.OpenWorldCompositionUnauthorizedError):
            _seam_build(store, _authorization=None)
    finally:
        store.conn.close()


def test_bare_sqlite_satisfies_the_shared_storage_surface(
    storage: SQLiteStorage,
) -> None:
    """A single-project local deployment must be able to run the tuner at all."""
    driver.require_open_world_storage_surface(storage)
    assert set(driver.REQUIRED_OPEN_WORLD_STORAGE_ATTRIBUTES) == set(
        driver.protocol_members(driver.OpenWorldStoragePort)
    )
    assert "load_open_world_evidence_snapshot" in (
        driver.REQUIRED_OPEN_WORLD_STORAGE_ATTRIBUTES
    )


def test_a_wider_required_surface_is_checked_when_the_caller_passes_one(
    storage: SQLiteStorage,
) -> None:
    with pytest.raises(driver.OpenWorldStorageSurfaceError, match="not_a_member"):
        driver.require_open_world_storage_surface(
            storage, required=("org_id", "not_a_member")
        )


def test_the_builder_refuses_while_the_method_is_not_ready(
    monkeypatch: pytest.MonkeyPatch, storage: SQLiteStorage
) -> None:
    monkeypatch.setattr(storage, "rule_evidence_method_ready", lambda: False)
    _poison_every_open_world_constructor(monkeypatch, "a not-ready build")

    with pytest.raises(driver.OpenWorldMethodNotReadyError):
        _seam_build(storage)


# --------------------------------------------------------------------------
# The built graph
# --------------------------------------------------------------------------


def test_the_builder_hands_out_exactly_the_identities_it_sealed(
    storage: SQLiteStorage,
) -> None:
    pipeline = _seam_build(storage)

    assert type(pipeline.method) is method_authority.RuleEvidenceMethod
    assert pipeline.analysis_store.method is pipeline.method
    assert pipeline.method.qualification_receipt["passed"] is True
    assert pipeline.method.is_v2
    assert pipeline.method.trigger_gate is not None
    assert pipeline.method.trigger_builder is not None
    provider = pipeline.transport.transport_identity.provider
    assert provider.startswith("litellm:")
    assert provider != _GATE_PROVIDER
    for identity in (
        pipeline.method.diagnostic,
        pipeline.method.proposal,
        pipeline.method.trigger_gate,
        pipeline.method.trigger_builder,
    ):
        assert identity.provider == provider
        assert (
            identity.immutable_model_revision
            == pipeline.transport.transport_identity.model_revision
        )


def test_the_graph_is_wired_to_one_transport_one_store_and_the_storage(
    storage: SQLiteStorage,
) -> None:
    pipeline = _seam_build(storage)

    assert pipeline.org_id == ORG_ID
    assert pipeline.analysis_store.transport is pipeline.transport
    assert type(pipeline.transport) is analyst_module._LiteLLMOpenWorldModelClient
    assert pipeline.publisher.projector is pipeline.projector
    assert pipeline.publisher.analysis_store is pipeline.analysis_store
    assert pipeline.publisher.publication_store is storage
    assert pipeline.publisher.playbook_loader is storage
    assert pipeline.projector.embedding_client is storage.llm_client
    assert pipeline.projector.embedding_model_resolver() == _EMBEDDING_MODEL
    assert pipeline.projector.transform_label == DEFAULT_TRANSFORM_LABEL
    assert pipeline.compaction_model == "auto"


def test_explicit_clients_and_the_compaction_route_are_carried(
    storage: SQLiteStorage,
) -> None:
    generation = _generation_client()
    embedding = object()

    pipeline = _seam_build(
        storage,
        generation_client=generation,
        embedding_client=embedding,
        compaction_model="some-provider/some-model",
    )

    assert pipeline.compaction_generation_client is generation
    assert pipeline.projector.embedding_client is embedding
    assert pipeline.compaction_model == "some-provider/some-model"


def test_the_projector_transform_label_reaches_the_projector_identity(
    storage: SQLiteStorage,
) -> None:
    """A deployment's label decides the persisted digests, so it must not drop."""
    label = "some.deployment.projector_module"

    pipeline = _seam_build(storage, projector_transform_label=label)

    assert pipeline.projector.transform_label == label
    assert pipeline.publisher.projector is pipeline.projector
    assert pipeline.projector.key_identity.code_digest == (
        derive_projector_code_digest(transform_label=label)
    )
    assert pipeline.projector.final_version_key_identity.code_digest == (
        derive_final_version_projector_code_digest(transform_label=label)
    )
    assert (
        pipeline.projector.key_identity != _seam_build(storage).projector.key_identity
    )


def test_recomposing_keeps_the_same_structural_authority_without_provider_calls(
    monkeypatch: pytest.MonkeyPatch, storage: SQLiteStorage
) -> None:
    def forbidden(*_args: object, **_kwargs: object):
        raise AssertionError("composition must not call a model")

    monkeypatch.setattr(
        analyst_module._LiteLLMOpenWorldModelClient, "complete", forbidden
    )
    first = _seam_build(storage)
    second = _seam_build(storage)

    assert first.method.payload == second.method.payload
    assert first.method.digest == second.method.digest


def test_a_changed_model_changes_the_actual_method_authority(
    storage: SQLiteStorage,
) -> None:
    first = _seam_build(storage)
    second = _seam_build(
        storage, generation_client=_generation_client("gpt-4o-mini-2024-07-18")
    )

    assert first.method.diagnostic != second.method.diagnostic
    assert first.method.digest != second.method.digest


# --------------------------------------------------------------------------
# The generation client
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("providers", "model", "gateway", "expected"),
    [
        (["openai"], None, False, "gpt-5.5"),
        (
            ["openai"],
            "anthropic/organization-model",
            False,
            "anthropic/organization-model",
        ),
        ([], "openai/gateway-model", True, "openai/gateway-model"),
        ([], "local-cli/codex", False, "local-cli/codex"),
        ([], None, False, None),
    ],
)
def test_admission_and_generation_use_the_same_configured_model(
    monkeypatch: pytest.MonkeyPatch,
    providers: list[str],
    model: str | None,
    gateway: bool,
    expected: str | None,
) -> None:
    monkeypatch.setattr(
        model_defaults, "detect_available_providers", lambda _keys: providers
    )
    monkeypatch.setenv("REFLEXIO_BLOCK_PRIVATE_URLS", "false")
    keys = (
        APIKeyConfig.model_validate(
            {
                "custom_endpoint": {
                    "api_key": "test",
                    "api_base": "https://127.0.0.1:8443",
                }
            }
        )
        if gateway
        else None
    )
    config = Config(
        storage_config=None,
        llm_config=LLMConfig(generation_model_name=model) if model else None,
        api_key_config=keys,
    )

    assert generation_model_available(config) is (expected is not None)
    if expected is None:
        with pytest.raises(RuntimeError, match="No LLM provider available"):
            driver.open_world_generation_client(config)
        return

    client = driver.open_world_generation_client(config)
    assert type(client) is LiteLLMClient
    assert client.config.model == expected
    assert client.config.api_key_config == keys


# --------------------------------------------------------------------------
# Pure abstain diagnostics
# --------------------------------------------------------------------------


def test_the_not_eligible_message_carries_the_role_census() -> None:
    error = driver.OpenWorldAttemptNotEligibleError(
        "insufficient_discovery_agent_evidence",
        unattributed_roles=(("bot", 2), ("system", 1)),
    )

    message = str(error)
    assert message.startswith(
        "open-world evidence is not eligible: insufficient_discovery_agent_evidence"
    )
    assert "unattributed stored roles: bot=2, system=1" in message
    assert "NOT the same as the agent never speaking" in message
    assert error.reason == "insufficient_discovery_agent_evidence"
    assert error.unattributed_roles == (("bot", 2), ("system", 1))


def test_the_not_eligible_message_without_a_census_is_the_bare_reason() -> None:
    error = driver.OpenWorldAttemptNotEligibleError("incumbent_not_found")

    assert str(error) == "open-world evidence is not eligible: incumbent_not_found"
    assert error.unregistered_subjects == ()
    assert error.coverage is None


def _event(
    refs: tuple[str, ...], *, tenant: str = ORG_ID, playbook: int = PLAYBOOK_ID
) -> SimpleNamespace:
    return SimpleNamespace(
        tenant_id=tenant, user_playbook_id=playbook, governance_subject_refs=refs
    )


def test_unregistered_refs_are_sorted_deduplicated_and_capped() -> None:
    refs = tuple(f"subject:{index:02d}" for index in range(30))
    events = (
        _event(refs[:20]),
        _event(refs[10:]),
        _event(("subject:registered",)),
        SimpleNamespace(),
    )

    result = driver._unregistered_subject_refs(
        events, (("subject:registered", 1), ("subject:05", 2))
    )

    assert len(result) == driver._UNREGISTERED_SUBJECT_SAMPLE
    assert list(result) == sorted(result)
    assert "subject:05" not in result
    assert "subject:registered" not in result
    assert result[0] == "subject:00"


def test_target_events_narrow_the_whole_org_snapshot() -> None:
    mine = _event(("a",))
    snapshot = SimpleNamespace(
        tenant_id=ORG_ID,
        events=(mine, _event(("b",), playbook=99), _event(("c",), tenant="other")),
    )

    assert driver._target_events(cast(Any, snapshot), user_playbook_id=PLAYBOOK_ID) == (
        mine,
    )


def _target() -> Any:
    return SimpleNamespace(tenant_id=ORG_ID, user_playbook_id=PLAYBOOK_ID)


def test_only_coverage_abstains_carry_unregistered_subjects() -> None:
    expected = SimpleNamespace(events=(_event(("subject:new",)),))

    assert (
        driver._abstain_unregistered_subjects(
            cast(Any, expected),
            reason="insufficient_failed_sessions",
            target=_target(),
            epochs=(),
        )
        == ()
    )


def test_the_governance_attributable_reasons_are_exactly_the_coverage_labels() -> None:
    assert (
        frozenset(
            {
                "insufficient_global_reconstructability",
                "insufficient_target_reconstructability",
            }
        )
        == driver.GOVERNANCE_ATTRIBUTABLE_ABSTAIN_REASONS
    )


def test_global_and_target_abstains_scope_their_refs_differently() -> None:
    expected = SimpleNamespace(
        events=(
            _event(("subject:mine",)),
            _event(("subject:sibling",), playbook=99),
        )
    )

    global_refs = driver._abstain_unregistered_subjects(
        cast(Any, expected),
        reason="insufficient_global_reconstructability",
        target=_target(),
        epochs=(),
    )
    target_refs = driver._abstain_unregistered_subjects(
        cast(Any, expected),
        reason="insufficient_target_reconstructability",
        target=_target(),
        epochs=(),
    )

    assert global_refs == ("subject:mine", "subject:sibling")
    assert target_refs == ("subject:mine",)


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("insufficient_global_reconstructability", "global"),
        ("insufficient_target_reconstructability", "target"),
        ("awaiting_counted_evidence", None),
        (None, None),
    ],
)
def test_failing_coverage_names_the_ratio_the_abstain_failed_on(
    reason: str | None, expected: str | None
) -> None:
    bundle = SimpleNamespace(
        reason=reason, global_coverage="global", target_coverage="target"
    )

    assert driver._failing_coverage(cast(Any, bundle)) == expected


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (0, _DAY),
        (1, _DAY),
        (_DAY - 1, _DAY),
        (_DAY, 2 * _DAY),
        (5 * _DAY + 3_600, 6 * _DAY),
    ],
)
def test_frozen_at_is_the_end_of_the_current_cycle(now: int, expected: int) -> None:
    assert driver._quantized_frozen_at(now) == expected


@pytest.mark.parametrize("content", ["", None])
def test_an_incumbent_without_content_has_no_target_identity(
    content: str | None,
) -> None:
    with pytest.raises(
        driver.OpenWorldAttemptNotEligibleError, match="incumbent_has_no_content"
    ):
        driver._target_identity(
            _playbook(content=content),
            org_id=ORG_ID,
            frozen_at=_DAY,
            governance_epoch_vector=(),
            success_definition_digest="0" * 64,
        )


# --------------------------------------------------------------------------
# The fast half
# --------------------------------------------------------------------------


class _FreezeStorage:
    """Just the reads ``freeze_open_world_attempt`` makes, each one counted."""

    def __init__(
        self, *, playbook: UserPlaybook | None = None, ready: bool = True
    ) -> None:
        self.playbook = playbook
        self.ready = ready
        self.reads: list[str] = []

    def rule_evidence_method_ready(self) -> bool:
        self.reads.append("ready")
        return self.ready

    def get_user_playbook_by_id(self, user_playbook_id: int) -> UserPlaybook | None:
        self.reads.append("playbook")
        return self.playbook

    def list_open_world_governance_epochs(self) -> tuple[tuple[str, int], ...]:
        self.reads.append("epochs")
        return (("subject:a", 1),)

    def load_open_world_evidence_snapshot(self, **kwargs: Any) -> Any:
        self.reads.append("snapshot")
        return SimpleNamespace(
            tenant_id=ORG_ID, events=(), population_limit_exceeded=False
        )

    def list_playbook_deployment_lifecycles(self, **kwargs: Any) -> tuple[()]:
        self.reads.append("lifecycles")
        return ()


def _freeze(storage: Any, **kwargs: Any) -> driver.OpenWorldAttemptFreeze:
    arguments: dict[str, Any] = {
        "org_id": ORG_ID,
        "storage": storage,
        "user_playbook_id": PLAYBOOK_ID,
        "now": 3 * _DAY + 10,
        "generation_model": None,
    }
    arguments.update(kwargs)
    return driver.freeze_open_world_attempt(**arguments)


@pytest.mark.parametrize("user_playbook_id", [0, -1, True, cast(Any, "17"), 1.0])
def test_the_fast_half_refuses_a_non_positive_integer_target(
    user_playbook_id: Any,
) -> None:
    storage = _FreezeStorage(playbook=_playbook())

    with pytest.raises(ValueError, match="positive integer"):
        _freeze(storage, user_playbook_id=user_playbook_id)
    assert storage.reads == []


def test_the_fast_half_reads_nothing_while_the_method_is_held() -> None:
    storage = _FreezeStorage(playbook=_playbook(), ready=False)

    with pytest.raises(driver.OpenWorldMethodNotReadyError):
        _freeze(storage)
    assert storage.reads == ["ready"]


def test_a_missing_incumbent_is_an_abstain_not_a_crash() -> None:
    storage = _FreezeStorage(playbook=None)

    with pytest.raises(
        driver.OpenWorldAttemptNotEligibleError, match="incumbent_not_found"
    ) as exc_info:
        _freeze(storage)
    assert exc_info.value.reason == "incumbent_not_found"
    assert "snapshot" not in storage.reads


def test_an_empty_incumbent_refuses_before_the_snapshot_read() -> None:
    storage = _FreezeStorage(playbook=_playbook(content=""))

    with pytest.raises(
        driver.OpenWorldAttemptNotEligibleError, match="incumbent_has_no_content"
    ):
        _freeze(storage)
    assert storage.reads == ["ready", "playbook", "epochs"]


@pytest.mark.parametrize(
    "reason",
    [EVIDENCE_SOURCE_READ_BUDGET_EXCEEDED, EVIDENCE_SOURCE_READ_DEADLINE_EXCEEDED],
)
def test_source_read_limit_refuses_eligibility_before_a_job_can_be_frozen(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    storage = _FreezeStorage(playbook=_playbook())

    def refuse(**_kwargs: Any) -> Any:
        raise OpenWorldEvidenceSourceReadLimitError(reason)

    monkeypatch.setattr(storage, "load_open_world_evidence_snapshot", refuse)
    with pytest.raises(driver.OpenWorldAttemptNotEligibleError) as refusal:
        _freeze(storage)
    assert refusal.value.reason == reason


def test_a_population_overflow_is_its_own_abstain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = _FreezeStorage(playbook=_playbook())
    monkeypatch.setattr(
        storage,
        "load_open_world_evidence_snapshot",
        lambda **_kwargs: SimpleNamespace(
            tenant_id=ORG_ID, events=(), population_limit_exceeded=True
        ),
    )

    with pytest.raises(driver.OpenWorldAttemptNotEligibleError) as refusal:
        _freeze(storage)
    assert refusal.value.reason == "evidence_population_limit_exceeded"


class _EligibleSelection:
    eligible = True


def _with_eligible_selection(
    monkeypatch: pytest.MonkeyPatch, frozen_or_error: Any
) -> list[dict[str, Any]]:
    freezes: list[dict[str, Any]] = []

    class _Store:
        def __init__(self, storage: Any) -> None:
            pass

        def freeze(self, selection: Any, **kwargs: Any) -> Any:
            freezes.append(kwargs)
            if isinstance(frozen_or_error, Exception):
                raise frozen_or_error
            return frozen_or_error

    monkeypatch.setattr(
        driver,
        "select_open_world_evidence",
        lambda *_args, **_kwargs: _EligibleSelection(),
    )
    monkeypatch.setattr(driver, "OpenWorldEvidenceBundleStore", _Store)
    return freezes


def test_a_freeze_conflict_becomes_an_attempt_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raised = OpenWorldEvidenceConflictError("lease held")
    _with_eligible_selection(monkeypatch, raised)

    with pytest.raises(
        driver.OpenWorldAttemptConflictError, match="already holds"
    ) as exc_info:
        _freeze(_FreezeStorage(playbook=_playbook()))
    assert exc_info.value.__cause__ is raised
    assert exc_info.value.job_id is None


def test_a_claimless_freeze_is_refused_with_its_job_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = SimpleNamespace(claim=None, job=SimpleNamespace(job_id=88))
    _with_eligible_selection(monkeypatch, frozen)

    with pytest.raises(
        driver.OpenWorldAttemptConflictError, match="claimed by another owner"
    ) as exc_info:
        _freeze(_FreezeStorage(playbook=_playbook()))
    assert exc_info.value.job_id == 88


def test_first_eligible_freeze_activates_qualified_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = SimpleNamespace(
        claim=OptimizationJobClaim(job_id=88, owner="worker", fence=3, expires_at=1),
        job=SimpleNamespace(job_id=88),
        bundle=SimpleNamespace(digest="f" * 64),
    )
    freezes = _with_eligible_selection(monkeypatch, frozen)
    activations = []

    @dataclass
    class AnalysisStore:
        clock: Any

        def reconcile_authority(self) -> None:
            assert not freezes
            activations.append(self.clock())

    pipeline = SimpleNamespace(analysis_store=AnalysisStore(clock=lambda: 0))
    now = 3 * _DAY + 10
    assert (
        _freeze(_FreezeStorage(playbook=_playbook()), now=now, pipeline=pipeline).job_id
        == 88
    )
    assert activations == [now]
    assert len(freezes) == 1


def test_a_claimed_freeze_carries_the_callers_lease_and_a_unique_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim = OptimizationJobClaim(job_id=88, owner="o", fence=3, expires_at=1)
    frozen = SimpleNamespace(
        claim=claim,
        job=SimpleNamespace(job_id=88),
        bundle=SimpleNamespace(digest="f" * 64),
    )
    freezes = _with_eligible_selection(monkeypatch, frozen)
    now = 3 * _DAY + 10

    first = _freeze(_FreezeStorage(playbook=_playbook()), lease_seconds=90, now=now)
    _freeze(_FreezeStorage(playbook=_playbook()), lease_seconds=90, now=now)

    assert first.job_id == 88
    assert first.bundle_digest == "f" * 64
    assert first.lease_seconds == 90
    assert first.outcome_contract is None
    assert first.target.frozen_at == 4 * _DAY
    assert [call["lease_seconds"] for call in freezes] == [90, 90]
    assert [call["now"] for call in freezes] == [now, now]
    owners = [call["owner"] for call in freezes]
    assert all(owner.startswith("offline-tuner-admin-run:") for owner in owners)
    # Two clicks must not share an owner, or the second would re-attach.
    assert owners[0] != owners[1]


def test_a_stable_owner_is_passed_through_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim = OptimizationJobClaim(job_id=88, owner="o", fence=3, expires_at=1)
    frozen = SimpleNamespace(
        claim=claim,
        job=SimpleNamespace(job_id=88),
        bundle=SimpleNamespace(digest="f" * 64),
    )
    freezes = _with_eligible_selection(monkeypatch, frozen)

    _freeze(_FreezeStorage(playbook=_playbook()), owner="retry-of-run-7")

    assert [call["owner"] for call in freezes] == ["retry-of-run-7"]


# --------------------------------------------------------------------------
# The slow half
# --------------------------------------------------------------------------


def test_the_slow_half_refuses_a_freeze_without_a_claim() -> None:
    freeze = SimpleNamespace(frozen=SimpleNamespace(claim=None), job_id=12)

    with pytest.raises(
        driver.OpenWorldAttemptConflictError, match="has no claim"
    ) as exc_info:
        driver.complete_open_world_attempt(
            pipeline=cast(Any, None),
            storage=cast(Any, None),
            freeze=cast(Any, freeze),
            project_id=_never_project,
        )
    assert exc_info.value.job_id == 12


@dataclass(frozen=True)
class _AnalysisStore:
    clock: Any


class _Publisher:
    def __init__(self) -> None:
        self.calls = 0

    def publish(self, **kwargs: Any) -> Any:
        self.calls += 1
        raise AssertionError("an attempt with no accepted candidate must not publish")


def _claimed_freeze() -> SimpleNamespace:
    claim = OptimizationJobClaim(job_id=12, owner="o", fence=1, expires_at=10)
    return SimpleNamespace(
        frozen=SimpleNamespace(claim=claim),
        job_id=12,
        user_playbook_id=PLAYBOOK_ID,
        lease_seconds=60,
        incumbent=None,
    )


def _install_runner(monkeypatch: pytest.MonkeyPatch, result: Any) -> None:
    class _Runner:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def run(self, **kwargs: Any) -> Any:
            return result

    monkeypatch.setattr(driver, "RuleEvidenceAttemptRunner", _Runner)


@pytest.mark.parametrize(
    ("decision", "candidate_digest", "abstain_reason"),
    [
        (
            SimpleNamespace(decision="abstain", reason="no_supported_pattern"),
            None,
            "no_supported_pattern",
        ),
        (SimpleNamespace(decision="abstain", reason=None), None, None),
        (SimpleNamespace(decision="accept", reason="supported"), None, "supported"),
        (
            SimpleNamespace(decision="abstain", reason="declined"),
            "c" * 64,
            "declined",
        ),
    ],
    ids=["abstain", "abstain-no-reason", "accept-no-candidate", "abstain-with-digest"],
)
def test_a_decision_without_an_accepted_candidate_never_publishes(
    monkeypatch: pytest.MonkeyPatch,
    decision: Any,
    candidate_digest: str | None,
    abstain_reason: str | None,
) -> None:
    _install_runner(
        monkeypatch,
        SimpleNamespace(decision=decision, candidate_digest=candidate_digest),
    )
    publisher = _Publisher()
    pipeline = SimpleNamespace(
        org_id=ORG_ID,
        transport=object(),
        analysis_store=_AnalysisStore(clock=time.time),
        publisher=publisher,
    )

    result = driver.complete_open_world_attempt(
        pipeline=cast(Any, pipeline),
        storage=cast(Any, None),
        freeze=cast(Any, _claimed_freeze()),
        project_id=_never_project,
    )

    assert result.published is False
    assert result.decision == decision.decision
    assert result.abstain_reason == abstain_reason
    assert result.terminal_reason is None
    assert result.deployment_lifecycle_id is None
    assert publisher.calls == 0


def test_a_terminal_failure_carries_its_flags_and_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_runner(
        monkeypatch,
        SimpleNamespace(
            reason="infrastructure_failure",
            rate_limited=True,
            policy_transition=False,
            output_rejected=True,
            failure_detail="provider ladder exhausted",
        ),
    )
    publisher = _Publisher()
    pipeline = SimpleNamespace(
        org_id=ORG_ID,
        transport=object(),
        analysis_store=_AnalysisStore(clock=time.time),
        publisher=publisher,
    )

    result = driver.complete_open_world_attempt(
        pipeline=cast(Any, pipeline),
        storage=cast(Any, None),
        freeze=cast(Any, _claimed_freeze()),
        project_id=_never_project,
    )

    assert result.decision is None
    assert result.terminal_reason == "infrastructure_failure"
    assert result.rate_limited is True
    assert result.output_rejected is True
    assert result.failure_detail == "provider ladder exhausted"
    assert result.published is False
    assert publisher.calls == 0


def test_an_accepted_candidate_is_published_under_the_runners_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_runner(
        monkeypatch,
        SimpleNamespace(
            decision=SimpleNamespace(decision="accept", reason=None),
            candidate_digest="c" * 64,
        ),
    )
    published: list[dict[str, Any]] = []

    @dataclass(frozen=True)
    class _AcceptingPublisher:
        analysis_store: Any
        clock: Any

        def publish(self, **kwargs: Any) -> Any:
            published.append({**kwargs, "clock": self.clock})
            return SimpleNamespace(
                deployment_lifecycle_id=5, successor_user_playbook_id=6
            )

    pipeline = SimpleNamespace(
        org_id=ORG_ID,
        transport=SimpleNamespace(absorbed_rate_limits=()),
        analysis_store=_AnalysisStore(clock=time.time),
        publisher=_AcceptingPublisher(analysis_store=None, clock=time.time),
    )
    freeze = _claimed_freeze()

    def clock() -> int:
        return 1_234

    result = driver.complete_open_world_attempt(
        pipeline=cast(Any, pipeline),
        storage=cast(Any, None),
        freeze=cast(Any, freeze),
        project_id=_never_project,
        now=clock,
    )

    assert result.published is True
    assert result.decision == "accept"
    assert (result.deployment_lifecycle_id, result.successor_user_playbook_id) == (
        5,
        6,
    )
    assert published == [{"job_id": 12, "claim": freeze.frozen.claim, "clock": clock}]


def test_absorbed_rate_limits_are_logged_once_per_attempt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipeline = SimpleNamespace(
        org_id=ORG_ID,
        transport=SimpleNamespace(
            absorbed_rate_limits=("429", "529", "429"), rate_limit_budget_remaining=7
        ),
    )

    with caplog.at_level(logging.DEBUG, logger=driver.__name__):
        driver._log_absorbed_rate_limits(cast(Any, pipeline), job_id=9)
        driver._log_absorbed_rate_limits(
            cast(Any, SimpleNamespace(org_id=ORG_ID, transport=object())), job_id=10
        )

    lines = [r.getMessage() for r in caplog.records if r.name == driver.__name__]
    assert lines == [
        f"event=open_world_provider_rate_limited org={ORG_ID} job_id=9 crossings=3 "
        "shapes=429,529 budget_remaining_seconds=7"
    ]


# --------------------------------------------------------------------------
# The compaction preparer
# --------------------------------------------------------------------------


def _compaction_event(
    session: str, *, required: bool, through: str | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        user_id="user-1",
        session_id=session,
        compaction_required=required,
        trajectory_through_request_id=through,
    )


def _compaction_freeze(
    events: tuple[SimpleNamespace, ...], *, claim: Any
) -> SimpleNamespace:
    bundle = SimpleNamespace(
        expected=SimpleNamespace(events=events),
        target=SimpleNamespace(governance_epoch_vector=(("subject:a", 4),)),
    )
    return SimpleNamespace(
        job_id=55,
        frozen=SimpleNamespace(
            bundle=bundle, claim=claim, job=SimpleNamespace(metadata_json="{}")
        ),
    )


def _generation(model: str | None = "openai/gpt-4o-mini") -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(model=model, api_key_config=None))


def _compaction_pipeline(
    generation: Any = None, compaction_model: str = "auto"
) -> SimpleNamespace:
    return SimpleNamespace(
        compaction_generation_client=generation, compaction_model=compaction_model
    )


def test_no_preparer_is_built_when_nothing_needs_compaction() -> None:
    freeze = _compaction_freeze(
        (_compaction_event("s1", required=False),), claim=object()
    )

    assert (
        driver._compaction_preparer(
            cast(Any, SimpleNamespace()),
            object(),
            cast(Any, freeze),
            project_id=_never_project,
        )
        is None
    )


def test_the_shared_preparer_forwards_the_project_provider_uncalled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The project is resolved by the preparer, and only if it compresses."""
    from reflexio.server.services.offline_tuner.evidence.shared_compaction_checkpoint import (
        PROTOCOL,
        PROTOCOL_KEY,
    )
    from reflexio.server.services.offline_tuner.open_world import (
        shared_compaction_preparer,
    )

    seen: list[Any] = []

    def _prepare(**kwargs: Any) -> str:
        seen.append(kwargs["project_id"])
        return "prepared"

    monkeypatch.setattr(shared_compaction_preparer, "prepare_shared_evidence", _prepare)
    freeze = _compaction_freeze((), claim=object())
    freeze.frozen.job.metadata_json = f'{{"{PROTOCOL_KEY}": "{PROTOCOL}"}}'
    prepare = driver._compaction_preparer(
        cast(Any, _compaction_pipeline(_generation())),
        object(),
        cast(Any, freeze),
        project_id=_never_project,
    )

    assert prepare is not None
    assert prepare(object(), freeze.frozen, lambda: None) == "prepared"
    assert seen == [_never_project]


@pytest.mark.parametrize(
    ("generation", "message"),
    [
        (None, "generation client is unavailable"),
        (_generation(model=None), "compaction model is unavailable"),
    ],
)
def test_the_preparer_refuses_without_a_compaction_route(
    generation: Any, message: str
) -> None:
    freeze = _compaction_freeze(
        (_compaction_event("s1", required=True),), claim=object()
    )
    prepare = driver._compaction_preparer(
        cast(Any, _compaction_pipeline(generation)),
        object(),
        cast(Any, freeze),
        project_id=_never_project,
    )

    with pytest.raises(CompactionError, match=message):
        prepare(SimpleNamespace(documents_by_session={}), freeze.frozen, lambda: None)


@dataclass(frozen=True)
class _Evidence:
    documents_by_session: Any


class _CheckpointStorage:
    def __init__(self, cached: dict[str, Any] | None) -> None:
        self.cached = cached
        self.calls: list[dict[str, Any]] = []

    def session_compaction_checkpoint(self, **kwargs: Any) -> dict[str, Any] | None:
        self.calls.append(kwargs)
        return self.cached if "receipt" not in kwargs else None


class _Value:
    def __init__(self, tag: str) -> None:
        self.tag = tag

    def model_dump(self, *, mode: str) -> dict[str, str]:
        assert mode == "json"
        return {"tag": self.tag}


def _install_compactor(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, Any]], list[Any]]:
    built: list[dict[str, Any]] = []
    compacted: list[Any] = []

    class _Client:
        def __init__(self, config: Any) -> None:
            built.append({"client_config": config})

    class _Compactor:
        def __init__(self, client: Any, *, project_id: str) -> None:
            built.append({"project_id": project_id})

        def compact(self, document: Any, **kwargs: Any) -> Any:
            compacted.append((document, kwargs))
            kwargs["cached"]("identity-1")
            kwargs["checkpoint"]("identity-1", 2, _Value("partial"))
            kwargs["checkpoint"]("identity-1", -1, _Value("final"))
            return f"compacted:{document}"

    monkeypatch.setattr(driver, "LiteLLMClient", _Client)
    monkeypatch.setattr(open_world_compaction, "SessionCompactor", _Compactor)
    return built, compacted


def test_compaction_checkpoints_carry_the_live_fence_and_batch_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built, compacted = _install_compactor(monkeypatch)
    claim = OptimizationJobClaim(job_id=55, owner="o", fence=9, expires_at=10)
    freeze = _compaction_freeze(
        (
            _compaction_event("s1", required=True, through="request-3"),
            _compaction_event("s2", required=False),
        ),
        claim=claim,
    )
    storage = _CheckpointStorage(cached={"batches": 1})
    before_calls: list[int] = []
    evidence = _Evidence(
        documents_by_session={("user-1", "s1"): "doc-1", ("user-1", "s2"): "doc-2"}
    )

    prepare = driver._compaction_preparer(
        cast(Any, _compaction_pipeline(_generation())),
        storage,
        cast(Any, freeze),
        lambda: 1_234,
        project_id=lambda: "project-compaction",
    )
    prepared = prepare(evidence, freeze.frozen, lambda: before_calls.append(1))

    # Only the session that reserved compaction is rewritten.
    assert dict(prepared.documents_by_session) == {
        ("user-1", "s1"): "compacted:doc-1",
        ("user-1", "s2"): "doc-2",
    }
    assert built[0]["client_config"].model == "openai/gpt-4o-mini"
    assert built[0]["client_config"].fallback_models == []
    assert built[1] == {"project_id": "project-compaction"}
    (document, kwargs) = compacted[0]
    assert document == "doc-1"
    assert kwargs["through_request_id"] == "request-3"
    assert kwargs["governance_epochs"] == (("subject:a", 4),)
    # One fenced read and two fenced writes, each preceded by a lease check.
    assert len(before_calls) == 3
    assert [call["fence"] for call in storage.calls] == [9, 9, 9]
    assert {call["job_id"] for call in storage.calls} == {55}
    assert {call["now"] for call in storage.calls} == {1_234}
    assert "receipt" not in storage.calls[0]
    assert storage.calls[1]["receipt"] == {
        "identity": "identity-1",
        "batches": 2,
        "complete": False,
        "compaction": {"tag": "partial"},
    }
    # The final checkpoint keeps the last real batch count; -1 only completes.
    assert storage.calls[2]["receipt"] == {
        "identity": "identity-1",
        "batches": 2,
        "complete": True,
        "compaction": {"tag": "final"},
    }


def test_compaction_refuses_to_run_without_a_live_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _built, compacted = _install_compactor(monkeypatch)
    freeze = _compaction_freeze(
        (_compaction_event("s1", required=True),), claim=object()
    )
    storage = _CheckpointStorage(cached=None)

    prepare = driver._compaction_preparer(
        cast(Any, _compaction_pipeline(_generation())),
        storage,
        cast(Any, freeze),
        project_id=lambda: "project-compaction",
    )
    with pytest.raises(CompactionError, match="requires a live claim"):
        prepare(
            SimpleNamespace(documents_by_session={("user-1", "s1"): "doc"}),
            SimpleNamespace(claim=None),
            lambda: None,
        )
    assert compacted == []
    assert storage.calls == []


def test_an_explicit_compaction_model_overrides_the_generation_route() -> None:
    pipeline = _compaction_pipeline(
        _generation(), compaction_model="some-provider/compaction-model"
    )

    assert driver.resolve_compaction_model(cast(Any, pipeline)) == (
        "some-provider/compaction-model"
    )


def test_the_auto_compaction_model_follows_the_generation_client() -> None:
    assert (
        driver.resolve_compaction_model(
            cast(Any, _compaction_pipeline(_generation("local-cli/opencode")))
        )
        == "local-cli/opencode"
    )
    assert (
        driver.resolve_compaction_model(cast(Any, _compaction_pipeline(None))) is None
    )


def test_the_compaction_model_reads_no_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OFFLINE_TUNER_COMPACTION_MODEL", "env/should-be-ignored")

    assert (
        driver.resolve_compaction_model(cast(Any, _compaction_pipeline(_generation())))
        == "openai/gpt-4o-mini"
    )


# --------------------------------------------------------------------------
# Host-owned context capacity
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "native"),
    [
        ("local-cli/codex", True),
        ("local-cli/claude-code", True),
        ("local-cli/opencode/some-model", True),
        # Uncatalogued, but its provenance is not admitted: it keeps failing
        # closed at capacity rather than leasing an attempt it cannot accept.
        ("openclaw/agent", False),
        ("minimax/MiniMax-M3", False),
        ("gpt-4o-2024-08-06", False),
        (None, False),
    ],
)
def test_only_native_cli_routes_freeze_without_shared_compaction(
    model: str | None, native: bool
) -> None:
    assert driver._is_native_cli_route(model) is native


def test_the_generation_route_is_a_required_freeze_argument() -> None:
    """Omitting it would silently pick the protocol the completion cannot run."""
    import inspect

    parameter = inspect.signature(driver.freeze_open_world_attempt).parameters[
        "generation_model"
    ]
    assert parameter.default is inspect.Parameter.empty


def test_the_generation_model_is_the_generation_clients_route() -> None:
    assert driver.resolve_generation_model(
        cast(Any, _compaction_pipeline(_generation("local-cli/codex")))
    ) == ("local-cli/codex")
    assert driver.resolve_generation_model(cast(Any, _compaction_pipeline())) is None


def test_evidence_that_fits_passes_through_without_resolving_a_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The small-input passthrough comes before any project is asked."""
    from reflexio.server.services.offline_tuner.open_world import (
        shared_compaction_preparer as preparer,
    )

    monkeypatch.setattr(preparer, "native_rule_evidence_input", lambda **_: object())
    monkeypatch.setattr(preparer.ConsumerEnvelope, "measure", lambda _self, _data: 0)
    evidence = SimpleNamespace(documents_by_session={}, trajectory_json_by_session={})
    freeze = SimpleNamespace(
        frozen=SimpleNamespace(claim=object(), bundle=object()), incumbent=object()
    )
    pipeline = SimpleNamespace(
        compaction_generation_client=object(),
        transport=object.__new__(analyst_module._LiteLLMOpenWorldModelClient),
    )

    prepared = preparer.prepare_shared_evidence(
        pipeline=pipeline,
        storage=object(),
        freeze=freeze,
        evidence=cast(Any, evidence),
        before_call=lambda: None,
        now=lambda: 0,
        model="minimax/MiniMax-M2.7",
        project_id=_never_project,
    )

    assert prepared is evidence
