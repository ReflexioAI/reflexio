"""Shared compression, native audit, and SQLite continuation under one owner."""

import json
import socket
import time
from copy import deepcopy
from dataclasses import replace

import litellm
import pytest

from reflexio.server.llm import LiteLLMClientError
from reflexio.server.llm.input_budget import (
    InputBudgetConfigurationError,
    InputBudgetExceededError,
    check_request_input_budget,
)
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.services.durable_learning.user_lease import (
    adopt_agent_run_for_execution,
    owned_user_work_context,
)
from reflexio.server.services.extraction.overflow_coordinator import (
    OverflowCoordinator,
    OverflowSuspendedError,
)
from reflexio.server.services.playbook.components.reconciliation import Reconciler
from reflexio.server.services.playbook.playbook_service_utils import (
    PlaybookEvidenceSource,
)
from reflexio.server.services.storage.storage_base._extraction_stream import (
    OverflowCheckpointConflictError,
)
from tests.server.services.playbook.test_audited_reconciliation import (
    payload,
    replacement,
)
from tests.server.services.test_durable_window_pipeline import _overflow_coordinator
from tests.server.services.test_durable_window_pipeline import (
    pipeline as imported_pipeline,
)

pytestmark = pytest.mark.integration
durable_pipeline = imported_pipeline
MODEL = "minimax/MiniMax-M3"


@pytest.fixture(autouse=True)
def network_denied(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("This integration gate must not access the network")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setenv("MINIMAX_API_KEY", "scripted-only")


class ScriptedClient(LiteLLMClient):
    def __init__(self):
        super().__init__(
            LiteLLMConfig(
                model=MODEL, max_tokens=8192, max_retries=1, fallback_models=[]
            )
        )
        self.calls = []
        self.fail_consumer = False
        self.selections_before_failure: int | None = None
        self.selected_field: str | None = None

    def _completion_with_hard_timeout(self, params, hard_timeout):
        self.calls.append(deepcopy(params))
        data = json.loads(params["messages"][1]["content"])
        if "input_packets" in data:
            if self.selections_before_failure is not None:
                if self.selections_before_failure <= 0:
                    raise RuntimeError("scripted interruption during compression")
                self.selections_before_failure -= 1
            available = data["input_packets"][0]["evidence"]
            selected = next(
                (item for item in available if item["field"] == self.selected_field),
                available[0],
            )
            ref = selected["source_id"]
            value = {"points": [{"evidence_refs": [ref]}]}
        elif self.fail_consumer:
            raise RuntimeError("scripted interruption after completed compression")
        else:
            value = (
                {"findings": []}
                if "proposed_memory" in data
                else {"decisions": [replacement()]}
            )
        return litellm.ModelResponse(
            model=MODEL,
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(value)},
                }
            ],
            usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        )


def evidence(user, *, large=False):
    data = payload()
    for row in [*data["new"], *data["existing"], *data["sessions"]]:
        row["user_id"] = user
    message = data["sessions"][0]["messages"][0]
    message["request_source"] = "automated-transcript"
    if large:
        message["content"] += "\n" + "\n".join(
            f"Tool observation {n}: record value {n * n}." for n in range(7000)
        )
    return data, {
        ("request", 17): PlaybookEvidenceSource(
            interaction_id=17,
            request_id="request",
            evidence_texts=(message["content"],),
            role=message["role"],
            request_source=message["request_source"],
        )
    }


def owner(storage, window, token):
    parent = storage.get_agent_run(f"window:{window.window_id}")
    assert parent is not None
    parent = adopt_agent_run_for_execution(storage, parent)
    current = OverflowCoordinator(
        storage,
        window,
        token,
        parent.generation_request_snapshot["overflow"],
        source_digest="captured-source",
        # Capacity belongs to this scripted fixture, not a live provider claim.
        context_limits={MODEL: 1000000},
    )
    current.saved_run = parent
    return current


def run(client, coordinator, data, references):
    with coordinator.provider_scope():
        actor = Reconciler(
            client,
            MODEL,
            source_scope={
                "org_id": coordinator.storage.org_id,
                "project_id": coordinator.window.project_id,
                "user_id": coordinator.window.user_id,
            },
        )
        result = actor.run(data, references)
        return actor, result


@pytest.mark.parametrize("model", ["local-cli/codex", "openclaw/default"])
def test_opaque_cli_consolidation_retains_audit_and_existing_owner(model, monkeypatch):
    from reflexio.server.llm.input_budget import extraction_provider_guard
    from reflexio.server.services.playbook.components import context_compression

    if model.startswith("local-cli/"):
        monkeypatch.setenv("REFLEXIO_NATIVE_CLI_MODEL", model)

    def reject_native_capacity(*args, **kwargs):
        raise AssertionError("Opaque CLI adapters must not claim native capacity")

    monkeypatch.setattr(context_compression, "_budgets", reject_native_capacity)
    client = ScriptedClient()
    client.config.model = model
    data, refs = evidence("user")
    before = deepcopy(data)
    reservations = []
    token = extraction_provider_guard.set(lambda *args: reservations.append(args))
    try:
        actor = Reconciler(
            client,
            model,
            source_scope={"org_id": "org", "project_id": "project", "user_id": "user"},
        )
        result = actor.run(data, refs)
    finally:
        extraction_provider_guard.reset(token)
    assert result.decisions and data == before
    assert len(client.calls) == actor.calls == len(reservations) == 2
    assert all(call["model"] == model for call in client.calls)
    assert "proposed_memory" in json.loads(client.calls[-1]["messages"][1]["content"])
    assert actor.citation_sources == refs


def test_compressed_expert_field_remains_citable_without_joined_content(
    durable_pipeline,
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id, large=True)
        feedback = "Explicit expert correction: check authorization before submitting."
        data["sessions"][0]["messages"][0]["expert_feedback"] = feedback
        client = ScriptedClient()
        client.selected_field = "expert_feedback"
        actor, result = run(client, coordinator, data, refs)
        assert result.decisions and actor.calls > 2
        assert actor.citation_sources is not None
        visible = actor.citation_sources[("request", 17)]
        assert feedback in visible.evidence_texts
        assert visible.role == refs[("request", 17)].role
        assert visible.request_source == refs[("request", 17)].request_source


def test_small_input_uses_passthrough_and_keeps_the_independent_audit(durable_pipeline):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id)
        message = data["sessions"][0]["messages"][0]
        original = message["content"]
        feedback = "Keep authorization scoped to this user."
        message.update(
            content=original + "\n\n" + feedback,
            agent_response=original,
            expert_feedback=feedback,
        )
        refs[("request", 17)] = replace(
            refs[("request", 17)], evidence_texts=(original, feedback)
        )
        before = deepcopy(data)
        client = ScriptedClient()
        actor, result = run(client, coordinator, data, refs)
        assert actor.citation_sources == refs
        assert result.decisions and data == before
        assert len(client.calls) == actor.calls == 2
        assert "proposed_memory" in json.loads(
            client.calls[-1]["messages"][1]["content"]
        )
        assert coordinator.checkpoint["reconciliation_context"]["nodes"] == {}
        assert len(coordinator.checkpoint["reconciliation_context"]["attempt_ids"]) == 2


def test_restart_reuses_committed_compression_and_retains_unknown_attempts(
    durable_pipeline,
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        first = owner(storage, window, token)
        data, refs = evidence(window.user_id, large=True)
        client = ScriptedClient()
        client.fail_consumer = True
        with pytest.raises(LiteLLMClientError):
            run(client, first, data, refs)
        calls_before = len(client.calls)
        compression_before = sum(
            "input_packets" in json.loads(call["messages"][1]["content"])
            for call in client.calls
        )
        assert compression_before > 1
        assert first.checkpoint["reconciliation_context"]["nodes"]
        assert any(attempt["usage"] is None for attempt in first._manifest["attempts"])
        resumed = owner(storage, window, token)
        client.fail_consumer = False
        actor, result = run(client, resumed, data, refs)
        assert result.decisions
        assert len(client.calls) == calls_before + 2
        assert actor.calls == len(client.calls) == len(resumed._manifest["attempts"])
        assert actor.citation_sources is not None
        selected = actor.citation_sources[("request", 17)].evidence_texts
        assert sum(map(len, selected)) < len(
            data["sessions"][0]["messages"][0]["content"]
        )
        assert all(text in refs[("request", 17)].evidence_texts[0] for text in selected)


def test_completed_audit_replay_does_not_dispatch_again(durable_pipeline):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id)
        client = ScriptedClient()
        _, original = run(client, coordinator, data, refs)
        count = len(client.calls)
        _, repeated = run(client, owner(storage, window, token), data, refs)
        assert repeated == original
        assert len(client.calls) == count


def test_resume_rejects_changed_evidence_without_dispatch(durable_pipeline):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id)
        client = ScriptedClient()
        run(client, coordinator, data, refs)
        changed = deepcopy(data)
        changed["sessions"][0]["messages"][0]["content"] += " Additional correction."
        with pytest.raises(InputBudgetConfigurationError, match="contract changed"):
            run(client, owner(storage, window, token), changed, refs)
        assert len(client.calls) == 2


def test_compression_cannot_spend_the_calls_reserved_for_draft_and_audit(
    durable_pipeline,
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id, large=True)
        client = ScriptedClient()
        with coordinator.provider_scope():
            actor = Reconciler(
                client,
                MODEL,
                max_calls=2,
                source_scope={
                    "org_id": storage.org_id,
                    "project_id": window.project_id,
                    "user_id": window.user_id,
                },
            )
            with pytest.raises(
                InputBudgetConfigurationError, match="reserve draft and audit"
            ):
                actor.run(data, refs)
        assert client.calls == []
        assert coordinator.checkpoint["audited_consolidation_budget"]["calls"] == 0


def test_actual_followup_growth_is_rejected_before_reserving_an_attempt(
    durable_pipeline,
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id)
        client = ScriptedClient()
        actor, _ = run(client, coordinator, data, refs)
        params = deepcopy(client.calls[-1])
        params["messages"].append(
            {
                "role": "tool",
                "tool_call_id": "oversized",
                "content": "large tool result " * 40000,
            }
        )
        with pytest.raises(InputBudgetExceededError):
            actor.guard(params, 1.0, (MODEL,), False)
        assert (
            len(client.calls)
            == actor.calls
            == len(coordinator._manifest["attempts"])
            == 2
        )


def test_admitted_legacy_conversation_keeps_its_protocol_and_spent_calls(
    durable_pipeline,
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id)
        client = ScriptedClient()
        with coordinator.provider_scope():
            original = Reconciler(client, MODEL).run(data, refs)
        assert "reconciliation_context" not in coordinator.checkpoint
        actor, repeated = run(client, owner(storage, window, token), data, refs)
        assert repeated == original
        assert actor.source_scope is None
        assert len(client.calls) == actor.calls == 2


def test_source_scope_must_match_the_parent_owner(durable_pipeline):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence("another-user")
        client = ScriptedClient()
        with coordinator.provider_scope():
            actor = Reconciler(
                client,
                MODEL,
                source_scope={
                    "org_id": storage.org_id,
                    "project_id": window.project_id,
                    "user_id": "another-user",
                },
            )
            with pytest.raises(
                InputBudgetConfigurationError, match="source owner changed"
            ):
                actor.run(data, refs)
        assert client.calls == []


def test_committed_selection_cannot_be_rebound_to_other_inputs(durable_pipeline):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id, large=True)
        client = ScriptedClient()
        client.fail_consumer = True
        with pytest.raises(LiteLLMClientError):
            run(client, coordinator, data, refs)
        before = coordinator.checkpoint
        altered = deepcopy(before)
        node = next(iter(altered["reconciliation_context"]["nodes"].values()))
        node["input_refs_digest"] = "f" * 64
        with pytest.raises(OverflowCheckpointConflictError, match="immutable"):
            coordinator.save_checkpoint(altered)
        assert owner(storage, window, token).checkpoint == before


def test_legacy_conversation_saved_before_first_attempt_drains_unchanged(
    durable_pipeline,
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id)
        client = ScriptedClient()
        with coordinator.provider_scope(), pytest.raises(OverflowSuspendedError):
            # The turn runs out after the scope admitted it: the conversation is
            # saved, then the first dispatch is refused for lack of time.
            coordinator._deadline = time.monotonic() + 1
            Reconciler(client, MODEL).run(data, refs)
        assert coordinator.checkpoint["audited_conversation"]
        assert "audited_consolidation_budget" not in coordinator.checkpoint
        actor, result = run(client, owner(storage, window, token), data, refs)
        assert result.decisions
        assert actor.source_scope is None
        assert len(client.calls) == actor.calls == 2
        assert "reconciliation_context" not in coordinator.checkpoint


def test_smaller_model_capacity_triggers_compression_instead_of_passthrough(
    durable_pipeline,
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        coordinator.context_limits = {MODEL: 16384}
        data, refs = evidence(window.user_id)
        original = data["sessions"][0]["messages"][0]["content"]
        text = (
            original
            + "\n"
            + "\n".join(
                f"Tool observation {n}: record value {n * n}." for n in range(1000)
            )
        )
        data["sessions"][0]["messages"][0]["content"] = text
        refs[("request", 17)] = replace(refs[("request", 17)], evidence_texts=(text,))
        client = ScriptedClient()
        actor, result = run(client, coordinator, data, refs)
        assert result.decisions
        assert coordinator.checkpoint["reconciliation_context"]["nodes"]
        assert len(client.calls) == actor.calls > 2
        assert all(
            check_request_input_budget(
                params, context_limits=coordinator.context_limits, prompt_target=32768
            )
            <= 8192
            for params in client.calls
        )


OLD_REFERENCE_CONTRACT = "evidence-refs-only-v3"


def interrupted_under_old_contract(monkeypatch, coordinator, data, refs, client):
    """Save a plan under an older contract, as a pre-deploy worker would."""
    with monkeypatch.context() as old_release:
        old_release.setattr(
            "reflexio.server.services.input_compression_llm._REFERENCE_CONTRACT",
            OLD_REFERENCE_CONTRACT,
        )
        with pytest.raises(LiteLLMClientError):
            run(client, coordinator, data, refs)
    plan = coordinator.checkpoint["reconciliation_context"]["plan"]
    assert plan is not None
    return plan


def test_resume_replans_a_changed_witness_when_nothing_was_built_from_it(
    durable_pipeline, monkeypatch, caplog
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        first = owner(storage, window, token)
        data, refs = evidence(window.user_id, large=True)
        client = ScriptedClient()
        client.selections_before_failure = 0
        old_plan = interrupted_under_old_contract(
            monkeypatch, first, data, refs, client
        )
        before = first.checkpoint
        spent = before["reconciliation_context"]["attempt_ids"]
        assert spent and before["reconciliation_context"]["nodes"] == {}
        assert "audited_conversation" not in before

        client.selections_before_failure = None
        resumed = owner(storage, window, token)
        with caplog.at_level("WARNING"):
            actor, result = run(client, resumed, data, refs)
        assert result.decisions
        context = resumed.checkpoint["reconciliation_context"]
        assert context["plan"] is not None and context["plan"] != old_plan
        assert context["plan"]["source_digest"] == old_plan["source_digest"]
        assert context["nodes"]
        # Spent attempts stay charged and are never attributed to new selections.
        assert context["attempt_ids"][: len(spent)] == spent
        assert all(
            not set(node["attempt_ids"]) & set(spent)
            for node in context["nodes"].values()
        )
        assert actor.calls == len(context["attempt_ids"]) > len(spent)
        assert any(
            "event=consolidation_plan_replanned reason=witness_changed" in message
            for message in caplog.messages
        )


@pytest.mark.parametrize("artifact", ["nodes", "audited_conversation"])
def test_changed_witness_fails_closed_once_work_derives_from_the_saved_plan(
    durable_pipeline, monkeypatch, artifact
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        first = owner(storage, window, token)
        client = ScriptedClient()
        if artifact == "nodes":
            # One committed selection, then an interruption before the consumer.
            data, refs = evidence(window.user_id, large=True)
            client.selections_before_failure = 1
        else:
            # Passthrough has no selections; the consumer saw the old view.
            data, refs = evidence(window.user_id)
            client.fail_consumer = True
        old_plan = interrupted_under_old_contract(
            monkeypatch, first, data, refs, client
        )
        before = first.checkpoint
        assert bool(before["reconciliation_context"]["nodes"]) is (artifact == "nodes")
        assert ("audited_conversation" in before) is (artifact != "nodes")

        client.selections_before_failure = None
        client.fail_consumer = False
        calls = len(client.calls)
        resumed = owner(storage, window, token)
        with pytest.raises(InputBudgetConfigurationError, match="plan changed"):
            run(client, resumed, data, refs)
        assert len(client.calls) == calls
        assert resumed.checkpoint == before

        # Storage refuses the same replacement from any writer.
        altered = deepcopy(before)
        altered["reconciliation_context"]["plan"] = {**old_plan, "witness": "e" * 64}
        with pytest.raises(OverflowCheckpointConflictError, match="immutable"):
            resumed.save_checkpoint(altered)
        assert owner(storage, window, token).checkpoint == before


def test_saved_plan_cannot_be_cleared_even_when_nothing_derives_from_it(
    durable_pipeline, monkeypatch
):
    storage, window, token = _overflow_coordinator(durable_pipeline)
    with owned_user_work_context(storage, window.user_id, token, 300):
        coordinator = owner(storage, window, token)
        data, refs = evidence(window.user_id, large=True)
        client = ScriptedClient()
        client.selections_before_failure = 0
        interrupted_under_old_contract(monkeypatch, coordinator, data, refs, client)
        before = coordinator.checkpoint
        altered = deepcopy(before)
        altered["reconciliation_context"]["plan"] = None
        with pytest.raises(OverflowCheckpointConflictError, match="immutable"):
            coordinator.save_checkpoint(altered)
        assert owner(storage, window, token).checkpoint == before
