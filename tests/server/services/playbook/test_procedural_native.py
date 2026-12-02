"""The reviewed final plan survives retirement, replay and publication fencing."""

from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from reflexio.server.llm._litellm_types import ModelProvenance
from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
from reflexio.server.services.base_generation_service import PreparedGenerationRun
from reflexio.server.services.deferred_learning_plan import GenerationComputePlan
from reflexio.server.services.extraction.input_preparation import (
    prepare_extraction_input,
)
from reflexio.server.services.extraction.resumable_agent import encode_committed_output
from reflexio.server.services.playbook.procedural import native, workflow
from reflexio.server.services.playbook.procedural.models import (
    Input,
    Observation,
    Source,
)
from reflexio.server.services.write_plan_codec import encode_write_plan
from tests.server.services.playbook.test_source_quoted_overflow import sources


@pytest.mark.parametrize(
    "field", ["interacted_image_url", "image_encoding", "expert_content"]
)
def test_visual_and_expert_inputs_keep_their_independent_capability(field):
    from reflexio.server.services.playbook.procedural.input_scope import (
        is_ordinary_text,
    )

    groups = sources()
    setattr(groups[0].interactions[0], field, "independent input")
    assert not is_ordinary_text(groups)


@pytest.mark.parametrize(
    "field,value",
    [
        ("shadow_content", "Alternative textual response"),
        ("user_action_description", "Clicked approve"),
        ("retrieved_learnings", [{"kind": "user_playbook", "learning_id": "7"}]),
        ("citations", [{"kind": "user_playbook", "real_id": "7"}]),
        (
            "tools_used",
            [{"tool_name": "inspect", "tool_data": {"result": "source text"}}],
        ),
    ],
)
def test_textual_evidence_and_retrieval_metadata_do_not_select_an_old_engine(
    field, value
):
    from reflexio.models.api_schema.domain.entities import Interaction
    from reflexio.server.services.playbook.procedural.input_scope import (
        is_ordinary_text,
    )

    groups = sources()
    groups[0].interactions[0] = Interaction.model_validate(
        {**groups[0].interactions[0].model_dump(), field: value}
    )
    assert is_ordinary_text(groups)


def test_catalog_field_context_does_not_rewrite_source_witnesses():
    from reflexio.server.services.playbook.procedural.catalog import catalog

    pieces = ["Require approval.", "click", "An alternative proposed response"]
    value = Input(
        owner="u",
        sources=[
            Source(
                interaction_id=1,
                request_id="r",
                owner="u",
                role="user",
                request_source="test",
                text="\n\n".join(pieces),
                piece_fields=["content", "user_action", "shadow_content"],
            )
        ],
        existing=[],
        agent_context="",
        definition="Learn procedures",
        tool_context="",
    )
    body, quotes, _ = catalog(value, {1: pieces})
    segments = body["sources"][0]["segments"]
    assert "field" not in segments[0]
    assert segments[1]["field"] == "user_action"
    assert segments[2]["field"] == "shadow_content"
    assert [quote.text for quote in quotes.values()] == pieces
    assert "source_field_context" in body
    assert "piece_fields" not in value.model_dump(mode="json")["sources"][0]


def test_pure_content_catalog_is_identical_without_or_with_explicit_content_label():
    from reflexio.server.services.playbook.procedural.catalog import catalog

    value = Input(
        owner="u",
        sources=[
            Source(
                interaction_id=1,
                request_id="r",
                owner="u",
                role="user",
                request_source="test",
                text="Require approval.",
            )
        ],
        existing=[],
        agent_context="",
        definition="Learn procedures",
        tool_context="",
    )
    original = catalog(value, {1: ["Require approval."]})
    value.sources[0].piece_fields = ["content"]
    assert catalog(value, {1: ["Require approval."]}) == original
    assert "source_field_context" not in original[0]


def receipt(*, retire=False):
    records = (
        {}
        if retire
        else {
            "W0": {
                "content": "Require approval before deployment.",
                "trigger": "Before deploying a service.",
                "expanded_terms": None,
                "source_interaction_ids": [1],
                "source_span": "Require approval.",
                "replaces": [7],
            }
        }
    )
    retired = [7] if retire else []
    return {
        "method_version": workflow.VERSION,
        "rendered": records,
        "accepted": list(records),
        "plan": {"selected": list(records), "keep_existing": []},
        "retired_ids": retired,
        "reviewed_sha256": workflow.digest(
            {"records": records, "keep_existing": [], "retired_ids": retired}
        ),
        "old_state": {"7": "original-version"},
        "outcome": "accept",
    }


def plan(value):
    return native.receipt_to_plan(
        value,
        user_id="u",
        agent_version="v",
        request_id="r",
        source="test",
        output_pending_status=False,
        skip_aggregation=True,
    )


def test_retirement_only_is_a_real_zero_learning_native_plan():
    value = plan(receipt(retire=True))
    assert value is not None
    assert value.new_playbooks == []
    assert value.superseded_ids == [7]
    assert value.merge_groups == []


def test_native_plan_has_exact_reviewed_rows_and_lineage():
    value = plan(receipt())
    assert value is not None
    assert value.merge_groups == [(0, [7])]
    assert value.lineage_contexts[0].source_ids == ["7"]
    assert value.new_playbooks[0].user_id == "u"
    assert value.new_playbooks[0].expanded_terms is None
    assert value.new_playbooks[0].source_interaction_ids == [1]


def test_a_changed_reviewed_result_cannot_become_a_native_plan():
    value = receipt()
    value["rendered"]["W0"]["content"] = "Deploy without approval."
    with pytest.raises(ExtractionInputIntegrityError, match="result changed"):
        plan(value)


def test_retirement_target_must_have_been_an_original_historical_input():
    value = receipt(retire=True)
    value["old_state"] = {"8": "other"}
    with pytest.raises(ExtractionInputIntegrityError, match="original history"):
        plan(value)


@pytest.mark.parametrize("changed", [None, "scope", "method", "schema", "version"])
def test_v5_requires_the_exact_procedural_parent_contract(changed):
    run = SimpleNamespace(
        id="window:w",
        project_id="project",
        binding=SimpleNamespace(
            org_id="org",
            user_id="u",
            extractor_kind="playbook",
            request_id="r",
            agent_version="v",
        ),
        generation_request_snapshot={
            "output_schema_name": native.ProceduralOutput.__name__
        },
    )
    manifest = {
        "preparation_version": native.PREPARATION_VERSION,
        "checkpoint": {native.KEY: native.initial_contract(run)},
    }
    if changed == "scope":
        manifest["checkpoint"][native.KEY]["scope"]["project_id"] = "other-project"
    elif changed == "method":
        manifest["checkpoint"][native.KEY]["method"] = "unqualified-method"
    elif changed == "schema":
        run.generation_request_snapshot["output_schema_name"] = "OtherOutput"
    elif changed == "version":
        manifest["preparation_version"] = 3
    if changed is None:
        native.require_preparation_contract(run, manifest)
    else:
        with pytest.raises(ExtractionInputIntegrityError, match="contract changed"):
            native.require_preparation_contract(run, manifest)


def observation_models() -> dict[str, type[BaseModel]]:
    return {"record_observation": Observation}


class _Coordinator(SimpleNamespace):
    """Hands out checkpoint copies, as OverflowCoordinator does: only a saved
    checkpoint changes state."""

    @property
    def checkpoint(self) -> dict[str, Any]:
        return deepcopy(self._checkpoint)


def journal_fixture() -> tuple[Any, Any, Input, dict[str, Any]]:
    # This fake is deliberately confined to the coordinator-protocol unit seam;
    # separate HTTP/SQLite tests exercise the real ownership and publication.
    data = Input(
        owner="u",
        sources=[
            Source(
                interaction_id=1,
                request_id="r",
                owner="u",
                role="user",
                request_source="test",
                text="Require approval.",
            )
        ],
        existing=[],
        agent_context="",
        definition="Learn procedures",
        tool_context="",
    )
    saved, checkpoint = {}, {native.KEY: {"reader_steps": {}}}
    coordinator = _Coordinator(
        _checkpoint=checkpoint,
        step_key=lambda stage, inputs: workflow.digest(
            {"stage": stage, "inputs": inputs}
        ),
        validate_current_parent=Mock(),
        completed_step=lambda key: deepcopy(saved.get(key)),
        complete_step=lambda key, output, provenance: saved.update(
            {
                key: {
                    "output": output,
                    "model_provenance": {
                        "model_name": provenance.model_name,
                        "provider": provenance.provider,
                    },
                }
            }
        ),
        candidate_key=workflow.digest,
        require_prepared=lambda: SimpleNamespace(
            chunks=[SimpleNamespace(text="original-full-chunk")]
        ),
        save_checkpoint=lambda value: checkpoint.update(deepcopy(value)),
    )
    delegate = SimpleNamespace(
        profiles={"source": {"model": "test-model"}},
        model_ladders={"source": ["test-model"]},
        request_contracts={"source": {"primary": "p" * 64, "rungs": ["r" * 64]}},
        latest_provenance=ModelProvenance(model_name="test-model", provider="test"),
        calls=0,
        physical_calls=0,
        ask=Mock(
            return_value=[
                Observation(
                    topic="Deployment",
                    evidence="EXCERPT_1_1_1",
                    observation="Approval is required.",
                )
            ]
        ),
    )
    return coordinator, delegate, data, saved


def test_a_completed_source_stage_replays_without_a_model_call():
    coordinator, delegate, data, _ = journal_fixture()
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    options = (
        "source",
        "reader prompt",
        {"sources": ["Require approval."]},
        observation_models(),
        lambda batch: batch,
        lambda _result: None,
    )
    first = journal.ask(*options, evidence_choices=["EXCERPT_1_1_1"])
    second = journal.ask(*options, evidence_choices=["EXCERPT_1_1_1"])
    assert first == second
    assert delegate.ask.call_count == 1
    assert len(coordinator.checkpoint[native.KEY]["reader_steps"]) == 1
    assert journal.latest_provenance is not None
    assert journal.latest_provenance.model_name == "test-model"


def test_recovered_reader_output_still_requires_available_original_evidence():
    coordinator, delegate, data, saved = journal_fixture()
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    options = (
        "source",
        "reader prompt",
        {},
        observation_models(),
        lambda batch: batch,
        lambda _result: None,
    )
    journal.ask(*options)
    next(iter(saved.values()))["output"][0]["evidence"] = "EXCERPT_missing"
    with pytest.raises(ValueError, match="available witness"):
        journal.ask(*options)
    assert delegate.ask.call_count == 1


def test_a_terminal_method_failure_is_not_redrawn_on_resume():
    from reflexio.server.services.playbook.procedural.transport import (
        IncompleteBatchError,
    )

    coordinator, delegate, data, _ = journal_fixture()
    delegate.ask.side_effect = IncompleteBatchError("Cannot finish this batch")
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    options = (
        "source",
        "reader prompt",
        {},
        observation_models(),
        lambda batch: batch,
        lambda _value: None,
    )
    with pytest.raises(IncompleteBatchError):
        journal.ask(*options)
    with pytest.raises(
        IncompleteBatchError, match="Retained procedural method failure"
    ):
        journal.ask(*options)
    assert delegate.ask.call_count == 1


@pytest.mark.parametrize("retire", [False, True])
def test_publication_requires_the_exact_retained_plan_and_full_reader_coverage(retire):
    prepared = prepare_extraction_input(sources(), user_id="u")
    coverage = [workflow.digest(chunk.text) for chunk in prepared.chunks]
    value = plan(receipt(retire=retire))
    assert value is not None
    encoded = encode_write_plan(value)
    output = native.ProceduralOutput(
        source_digest=prepared.source_digest,
        source_coverage=coverage,
        historical_playbooks={"7": "original-state"},
        receipt=receipt(retire=retire),
        write_plan=encoded,
        plan_sha256=workflow.digest(encoded),
    )
    checkpoint = {
        native.KEY: {
            "output": output.model_dump(mode="json"),
            "reader_steps": dict.fromkeys(coverage, "reader-key"),
        },
        "historical_playbooks": output.historical_playbooks,
    }
    run = SimpleNamespace(
        id="run", committed_output=encode_committed_output(output, None)
    )
    coordinator: Any = SimpleNamespace(
        checkpoint=checkpoint,
        source_digest=prepared.source_digest,
        require_prepared=lambda: prepared,
        candidate_key=workflow.digest,
        completed_step=lambda key: {"output": []} if key == "reader-key" else None,
        saved_run=run,
        window=SimpleNamespace(user_id="u"),
    )
    service = SimpleNamespace(
        service_config=SimpleNamespace(request_id="r", agent_version="v"),
        output_pending_status=False,
        skip_aggregation=True,
    )
    count = len(value.new_playbooks)
    computed = GenerationComputePlan(
        prepared=PreparedGenerationRun({}, "playbook", "u"),
        generated_count=count,
        billable_count=count,
        write_plan=value,
        bookmark_advance=None,
        generation_start=0,
        extraction_run_ids=["run"],
        token_totals=None,
    )
    native.validate_window_plan(coordinator, service, computed)
    if retire:
        value.superseded_ids.append(8)
    else:
        value.new_playbooks[0].content = "Changed after review"
    with pytest.raises(ExtractionInputIntegrityError, match="after review"):
        native.validate_window_plan(coordinator, service, computed)
    computed.write_plan = native.decode_write_plan(encoded, "playbook")
    checkpoint[native.KEY]["reader_steps"] = {}
    with pytest.raises(ExtractionInputIntegrityError, match="source/state binding"):
        native.validate_window_plan(coordinator, service, computed)


def test_unstamped_project_admission_uses_actual_scope_and_preserves_stamped_scope(
    monkeypatch,
):
    monkeypatch.setattr(
        "reflexio.server.work_scope.current_project_id", lambda: "production-project"
    )
    run = SimpleNamespace(
        id="window:w",
        project_id=None,
        binding=SimpleNamespace(
            org_id="org",
            user_id="u",
            extractor_kind="playbook",
            request_id="r",
            agent_version="v",
        ),
        generation_request_snapshot={
            "output_schema_name": native.ProceduralOutput.__name__
        },
    )
    manifest = {
        "preparation_version": native.PREPARATION_VERSION,
        "checkpoint": {native.KEY: native.initial_contract(run)},
    }
    assert (
        manifest["checkpoint"][native.KEY]["scope"]["project_id"]
        == "production-project"
    )
    run.project_id = "production-project"
    native.require_preparation_contract(run, manifest)
    monkeypatch.setattr(
        "reflexio.server.work_scope.current_project_id",
        lambda: "different-current-project",
    )
    assert native.initial_contract(run)["scope"]["project_id"] == "production-project"
    run.project_id = "another-stored-project"
    with pytest.raises(ExtractionInputIntegrityError, match="contract changed"):
        native.require_preparation_contract(run, manifest)


def _source_options() -> tuple[Any, ...]:
    return (
        "source",
        "reader prompt",
        {},
        observation_models(),
        lambda batch: batch,
        lambda _value: None,
    )


def test_an_invalid_declaration_is_redrawn_until_the_bound_then_replayed():
    from reflexio.server.llm._litellm_types import RetainedMethodFailureError
    from reflexio.server.services.durable_learning.window_disposition import (
        ParkNow,
        Retry,
        classify_window_failure,
    )
    from reflexio.server.services.playbook.procedural.models import ContractError

    coordinator, delegate, data, _ = journal_fixture()
    delegate.ask.side_effect = ContractError("Invalid declaration")
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    for draw in range(1, native.MAX_STEP_DRAWS + 1):
        with pytest.raises(ContractError) as fresh:
            journal.ask(*_source_options())
        # Each fresh failure is the window's own: an ordinary charged retry.
        assert not isinstance(fresh.value, RetainedMethodFailureError)
        assert classify_window_failure(fresh.value) == Retry()
        (saved,) = coordinator.checkpoint[native.KEY]["failed_steps"].values()
        assert saved["draws"] == draw
    with pytest.raises(ContractError) as replay:
        journal.ask(*_source_options())
    assert isinstance(replay.value, RetainedMethodFailureError)
    assert classify_window_failure(replay.value) == ParkNow()
    assert delegate.ask.call_count == native.MAX_STEP_DRAWS


def test_an_explicit_incomplete_batch_is_replayed_without_a_redraw():
    from reflexio.server.llm._litellm_types import RetainedMethodFailureError
    from reflexio.server.services.playbook.procedural.transport import (
        IncompleteBatchError,
    )

    coordinator, delegate, data, _ = journal_fixture()
    delegate.ask.side_effect = IncompleteBatchError("Incomplete extraction")
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    with pytest.raises(IncompleteBatchError):
        journal.ask(*_source_options())
    with pytest.raises(IncompleteBatchError) as replay:
        journal.ask(*_source_options())
    assert isinstance(replay.value, RetainedMethodFailureError)
    assert delegate.ask.call_count == 1


def test_a_spent_call_allowance_replays_the_failure_instead_of_holding():
    from reflexio.server.llm._litellm_types import RetainedMethodFailureError
    from reflexio.server.services.playbook.procedural.models import ContractError
    from reflexio.server.services.playbook.procedural.transport import MAX_CALLS

    coordinator, delegate, data, _ = journal_fixture()
    delegate.ask.side_effect = ContractError("Invalid declaration")
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    with pytest.raises(ContractError):
        journal.ask(*_source_options())
    # The operation's dispatches are spent with draws still under the bound: a
    # redraw would be refused as a capacity hold, so the failure replays.
    delegate.physical_calls = MAX_CALLS
    with pytest.raises(ContractError) as replay:
        journal.ask(*_source_options())
    assert isinstance(replay.value, RetainedMethodFailureError)
    assert delegate.ask.call_count == 1


def test_an_interrupted_redraw_still_counts_as_a_draw():
    from reflexio.server.llm._litellm_types import RetainedMethodFailureError
    from reflexio.server.services.extraction.overflow_coordinator import (
        OverflowSuspendedError,
    )
    from reflexio.server.services.playbook.procedural.models import ContractError

    coordinator, delegate, data, _ = journal_fixture()
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    delegate.ask.side_effect = ContractError("Invalid declaration")
    with pytest.raises(ContractError):
        journal.ask(*_source_options())
    # Every redraw yields before its structural repair and restarts fresh.
    delegate.ask.side_effect = OverflowSuspendedError("turn ended")
    for _ in range(native.MAX_STEP_DRAWS - 1):
        with pytest.raises(OverflowSuspendedError):
            journal.ask(*_source_options())
    with pytest.raises(ContractError) as replay:
        journal.ask(*_source_options())
    assert isinstance(replay.value, RetainedMethodFailureError)
    assert delegate.ask.call_count == native.MAX_STEP_DRAWS


def test_a_legacy_unclassified_delivery_is_dropped_not_replayed():
    from reflexio.server.services.playbook.procedural.models import ContractError
    from reflexio.server.services.playbook.procedural.transport import (
        INCOMPLETE_DELIVERY,
        MAX_CALLS,
        UNCLASSIFIED_DELIVERY,
    )

    coordinator, delegate, data, _ = journal_fixture()
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    key = _source_key(coordinator, delegate)
    seeded = coordinator.checkpoint
    seeded[native.KEY]["failed_steps"] = {
        key: {
            "stage": "source",
            "error_type": "ContractError",
            "reason": UNCLASSIFIED_DELIVERY,
        }
    }
    coordinator.save_checkpoint(seeded)
    # Possibly an output cut-off, so it never replays, even with the
    # allowance spent (the transport then decides, as for any first draw).
    delegate.physical_calls = MAX_CALLS
    delegate.ask.side_effect = ContractError(INCOMPLETE_DELIVERY)
    with pytest.raises(ContractError, match="ended without"):
        journal.ask(*_source_options())
    assert delegate.ask.call_count == 1
    saved = coordinator.checkpoint[native.KEY]["failed_steps"][key]
    assert saved["reason"] == INCOMPLETE_DELIVERY
    assert saved["draws"] == 1


def test_a_completed_stage_wins_over_a_leftover_failure_record():
    coordinator, delegate, data, _ = journal_fixture()
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    journal.ask(*_source_options())
    # A worker that stopped after saving the redraw's result but before
    # clearing its failure record leaves both behind; even a record at the
    # bound must not replay over the completed stage.
    seeded = coordinator.checkpoint
    seeded[native.KEY]["failed_steps"] = {
        _source_key(coordinator, delegate): {
            "stage": "source",
            "error_type": "ContractError",
            "reason": "old",
            "draws": native.MAX_STEP_DRAWS,
        }
    }
    coordinator.save_checkpoint(seeded)
    journal.ask(*_source_options())
    assert delegate.ask.call_count == 1


def _source_key(coordinator: Any, delegate: Any) -> str:
    """The step key JournalClient.ask derives for _source_options()."""
    return coordinator.step_key(
        "procedural-source",
        {
            "version": workflow.VERSION,
            "prompt": "reader prompt",
            "body": {},
            "models": {
                name: model.model_json_schema()
                for name, model in observation_models().items()
            },
            "evidence_choices": None,
            "profiles": delegate.profiles,
            "model_ladders": delegate.model_ladders,
            "request_contracts": delegate.request_contracts,
        },
    )


def test_a_redraw_that_succeeds_clears_the_failure_record():
    from reflexio.server.services.playbook.procedural.models import ContractError

    coordinator, delegate, data, _ = journal_fixture()
    answer = delegate.ask.return_value
    delegate.ask.side_effect = [ContractError("Invalid declaration"), answer]
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    with pytest.raises(ContractError):
        journal.ask(*_source_options())
    journal.ask(*_source_options())
    assert coordinator.checkpoint[native.KEY]["failed_steps"] == {}
    # The completed stage is now restored without another model call.
    journal.ask(*_source_options())
    assert delegate.ask.call_count == 2


def test_an_output_cutoff_is_not_retained_as_a_method_outcome():
    from reflexio.server.services.playbook.procedural.transport import (
        ProceduralOutputTruncatedError,
    )

    coordinator, delegate, data, _ = journal_fixture()
    attempts: list[dict[str, Any]] = []

    def cut_off(*_args: Any, **kwargs: Any) -> Any:
        attempts.append(kwargs)
        if len(attempts) == 1:
            kwargs["on_reasoning_exhausted"]()
            raise ProceduralOutputTruncatedError("cut off")
        return delegate.ask.return_value

    delegate.ask.side_effect = cut_off
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    with pytest.raises(ProceduralOutputTruncatedError):
        journal.ask(*_source_options())
    state = coordinator.checkpoint[native.KEY]
    assert state.get("failed_steps", {}) == {}
    assert len(state["reasoning_exhausted_steps"]) == 1
    # The next attempt asks the model again, starting from the thinking-off form.
    journal.ask(*_source_options())
    assert [a["thinking_disabled"] for a in attempts] == [False, True]


def test_a_failure_saved_before_draws_were_counted_stands_for_one_draw():
    from reflexio.server.services.playbook.procedural.models import ContractError
    from reflexio.server.services.playbook.procedural.transport import (
        INCOMPLETE_DELIVERY,
    )

    coordinator, delegate, data, _ = journal_fixture()
    journal = native.JournalClient(
        coordinator, delegate, data, {1: ["Require approval."]}
    )
    key = _source_key(coordinator, delegate)
    # The shape every record had before draws were counted (production holds
    # windows parked on such records).
    seeded = coordinator.checkpoint
    seeded[native.KEY]["failed_steps"] = {
        key: {"stage": "source", "error_type": "ContractError", "reason": "old"}
    }
    coordinator.save_checkpoint(seeded)
    delegate.ask.side_effect = ContractError(INCOMPLETE_DELIVERY)
    # Asked again rather than replayed, for the draws the bound leaves.
    for _ in range(native.MAX_STEP_DRAWS - 1):
        with pytest.raises(ContractError, match="ended without"):
            journal.ask(*_source_options())
    saved = coordinator.checkpoint[native.KEY]["failed_steps"][key]
    assert saved["reason"] == INCOMPLETE_DELIVERY
    assert saved["draws"] == native.MAX_STEP_DRAWS
    with pytest.raises(ContractError, match="Retained procedural method failure"):
        journal.ask(*_source_options())
    assert delegate.ask.call_count == native.MAX_STEP_DRAWS - 1
