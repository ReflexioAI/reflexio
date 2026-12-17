"""Mutable profile context cannot reset quota or masquerade as policy drift."""

import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from reflexio.models.api_schema.domain import UserProfile
from reflexio.server.llm.input_budget import InputBudgetConfigurationError
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.services.extraction import overflow_pipeline
from reflexio.server.services.extraction.input_recovery import (
    apply_input_budget_recovery,
    plan_input_budget_recovery,
)
from reflexio.server.services.storage.storage_base._extraction_stream import (
    MAX_EXTRACTION_WINDOW_ATTEMPTS,
)
from reflexio.server.services.storage.storage_base.agent_run._models import (
    RunToolDependencyRecord,
)
from tests.server.api_endpoints.test_pending_tool_call_api import _pending_call
from tests.server.services.test_durable_window_pipeline import payload
from tests.server.services.test_durable_window_pipeline import pipeline as pipeline
from tests.server.services.test_legacy_policy_reset_integration import (
    _HOLD,
    _edit_checkpoint,
)
from tests.server.services.test_overflow_carried_evidence import (
    coordinator_fixture as coordinator_fixture,
)
from tests.server.services.test_overflow_policy_revalidation import (
    _PROFILE,
    _make_due,
    _respond,
    _state,
)

pytestmark = pytest.mark.integration


def _interrupt(pipeline, monkeypatch, after_child):
    engine, worker, http = pipeline
    storage = engine.get_storage()
    monkeypatch.setenv("MOCK_LLM_RESPONSE", "false")
    monkeypatch.setenv(
        "REFLEXIO_LLM_CONTEXT_LIMITS_JSON",
        '{"minimax/MiniMax-M3":1000000,"gpt-4o":65536}',
    )
    monkeypatch.setattr(
        "reflexio.server.llm.input_budget.litellm.token_counter", lambda **_: 100
    )
    dispatch = Mock(side_effect=_respond)
    monkeypatch.setattr(LiteLLMClient, "_completion_with_hard_timeout", dispatch)
    extract = overflow_pipeline.extract_overflow_window
    first = True

    def interrupt_once(**kwargs):
        nonlocal first
        if first:
            first = False
            execute = kwargs["execute_call"]

            def interrupt(call):
                if after_child:
                    execute(call)
                raise RuntimeError("Interrupted before parent output commit")

            kwargs["execute_call"] = interrupt
        return extract(**kwargs)

    monkeypatch.setattr(overflow_pipeline, "extract_overflow_window", interrupt_once)
    assert http.post(
        "/api/publish_interaction", json=payload("context-retry", force=True)
    ).json()["success"]
    assert worker.drain_org(storage.org_id, 1, 300) == 0
    with storage._stream_sql(read_only=True) as db:
        window_id = db.query(
            "SELECT window_id FROM extraction_cursors WHERE user_id='u' AND kind='profile'"
        )[0]["window_id"]
    return storage, worker, dispatch, window_id


def _add_context(storage, user_id="u"):
    storage.add_user_profile(
        user_id,
        [
            UserProfile(
                profile_id="context-edit",
                user_id=user_id,
                content="The user has an additional existing preference.",
                last_modified_timestamp=100,
                generated_from_request_id="context-edit",
            )
        ],
        skip_embedding=True,
    )


@pytest.mark.parametrize("after_child", [False, True])
@pytest.mark.parametrize("context_user", ["u", "other-user"])
def test_context_retry_preserves_quota_and_receipts(
    pipeline, monkeypatch, after_child, context_user
):
    storage, worker, dispatch, window_id = _interrupt(
        pipeline, monkeypatch, after_child
    )
    _, before, checkpoint = _state(storage, window_id)
    frozen = deepcopy(before.generation_request_snapshot["overflow"])
    calls = dispatch.call_count
    _add_context(storage, context_user)
    _make_due(storage)
    assert worker.drain_org(storage.org_id, 1, 300) == 1
    assert storage.extraction_status("u", "context-retry")["status"] == "done"
    _, after, current = _state(storage, window_id)
    manifest = after.generation_request_snapshot["overflow"]
    assert manifest["attempts"][: len(frozen["attempts"])] == frozen["attempts"]
    assert manifest["attempt_limit"] == frozen["attempt_limit"]
    for key, receipt in checkpoint["completed_steps"].items():
        assert current["completed_steps"][key] == receipt
    assert (
        current["extraction_instruction_contract"]
        == checkpoint["extraction_instruction_contract"]
    )
    if context_user == "u":
        assert current["extraction_policy"] != checkpoint["extraction_policy"]
        # Even a completed old child must run again under the new context.
        assert dispatch.call_count == calls + 2
    else:
        assert current["extraction_policy"] == checkpoint["extraction_policy"]
        assert dispatch.call_count == calls + (1 if after_child else 2)


_STALE_CONTENT = "A profile the abandoned child wrote under the old context."


def _open_continuation(storage, window_id, *, answers=None):
    """Rewind the window's one child to the shape org 48's 1d5638b3 parked in.

    Its child is registered and mid-write: no completed receipt, an accepted
    profile batch held in ``active_child`` and steps left. ``answers`` adds the
    human-answer state that keeps a continuation held.
    """
    stale = {**_PROFILE, "content": _STALE_CONTENT}

    def edit(checkpoint):
        (contract,) = checkpoint["extraction_children"].values()
        key = contract["key"]
        checkpoint["completed_steps"].pop(key)
        active = {
            "key": key,
            "messages": [{"role": "user", "content": "seed under the old context"}],
            "max_steps_remaining": 7,
            "output_schema_name": "StructuredProfilesOutput",
            "trace": {"finished": False, "turns": []},
            "profile_batches": {
                "size": 1,
                "batches": 1,
                "profiles": [stale],
                "models": [{"model_name": "old", "provider": "old"}],
            },
        }
        checkpoint["active_child"] = active
        if answers == "waiting":
            checkpoint["waiting_child"] = {
                **active,
                "pending_tool_call_ids": ["question-asked-under-old-context"],
            }
        elif answers in ("answer_witnesses", "answer_dependencies"):
            checkpoint[answers] = {"answered-call": {"run_id": "window"}}

    _edit_checkpoint(storage, window_id, edit)


def test_context_change_abandons_an_open_continuation(pipeline, monkeypatch, caplog):
    storage, worker, dispatch, window_id = _interrupt(pipeline, monkeypatch, True)
    _open_continuation(storage, window_id)
    _, before, checkpoint = _state(storage, window_id)
    frozen = deepcopy(before.generation_request_snapshot["overflow"])
    calls = dispatch.call_count
    _add_context(storage)
    _make_due(storage)
    with caplog.at_level("WARNING", logger="reflexio.ops"):
        assert worker.drain_org(storage.org_id, 1, 300) == 1
    assert storage.extraction_status("u", "context-retry")["status"] == "done"
    assert any(
        "event=extraction_continuation_abandoned" in record.getMessage()
        and "batch_profiles=1" in record.getMessage()
        for record in caplog.records
    )
    _, after, current = _state(storage, window_id)
    manifest = after.generation_request_snapshot["overflow"]
    # Spent attempts stay charged; receipts stay immutable.
    assert manifest["attempts"][: len(frozen["attempts"])] == frozen["attempts"]
    assert manifest["attempt_limit"] == frozen["attempt_limit"]
    for key, receipt in checkpoint["completed_steps"].items():
        assert current["completed_steps"][key] == receipt
    assert "active_child" not in current and "waiting_child" not in current
    assert current["extraction_policy"] != checkpoint["extraction_policy"]
    assert (
        current["extraction_instruction_contract"]
        == checkpoint["extraction_instruction_contract"]
    )
    # The chunk reran under the new context, then profile deduplication.
    assert dispatch.call_count == calls + 2
    contents = [profile.content for profile in storage.get_all_profiles(user_id="u")]
    assert _STALE_CONTENT not in contents
    assert contents.count(_PROFILE["content"]) == 1
    assert len(contents) == len(set(contents))


@pytest.mark.parametrize(
    "answers",
    ["waiting", "answer_witnesses", "answer_dependencies", "tool_dependency"],
)
def test_context_change_holds_a_continuation_with_human_answers(
    pipeline, monkeypatch, answers
):
    """Its question/answer state is per window; abandoning it is not provable."""
    storage, worker, dispatch, window_id = _interrupt(pipeline, monkeypatch, True)
    _open_continuation(storage, window_id, answers=answers)
    if answers == "tool_dependency":
        # The question was attached to the parent, then the worker stopped
        # before the child saved ``waiting_child``.
        storage.create_pending_tool_call(
            _pending_call(
                "asked-then-lost",
                org_id=storage.org_id,
                user_id="u",
                now=datetime.now(UTC),
            )
        )
        storage.attach_run_tool_dependency(
            RunToolDependencyRecord(
                run_id=f"window:{window_id}", pending_tool_call_id="asked-then-lost"
            )
        )
    _, before, _ = _state(storage, window_id)
    calls = dispatch.call_count
    _add_context(storage)
    _make_due(storage)
    assert worker.drain_org(storage.org_id, 1, 300) == 0
    cursor, after, _ = _state(storage, window_id)
    assert dispatch.call_count == calls
    assert cursor["last_error"] == "input_budget_configuration_error"
    assert (
        after.generation_request_snapshot["overflow"]
        == before.generation_request_snapshot["overflow"]
    )


def test_rearm_finishes_a_window_parked_by_an_open_continuation(pipeline, monkeypatch):
    storage, worker, dispatch, window_id = _interrupt(pipeline, monkeypatch, True)
    _open_continuation(storage, window_id)
    _add_context(storage)
    # Before this fix the guard held every retry until the ceiling parked it.
    with storage._stream_sql() as db:
        db.query(
            "UPDATE extraction_cursors SET attempts=?,last_error=?,retry_at=1e999 "
            "WHERE window_id=?",
            (MAX_EXTRACTION_WINDOW_ATTEMPTS, _HOLD, window_id),
        )
        db.query(
            "UPDATE _agent_runs SET status='failed' WHERE id=?",
            (f"window:{window_id}",),
        )
    cursor, run, _ = _state(storage, window_id)
    assert cursor["retry_at"] == float("inf") and run.status == "failed"
    receipt = plan_input_budget_recovery(storage, window_id)
    assert receipt["recoverable"], receipt
    assert receipt["hold"] == "retry_exhausted" and receipt["action"] == "rearm"
    apply_input_budget_recovery(storage, receipt)
    _make_due(storage, cursor=False)
    assert worker.drain_org(storage.org_id, 1, 300) == 1
    assert storage.extraction_status("u", "context-retry")["status"] == "done"
    contents = [profile.content for profile in storage.get_all_profiles(user_id="u")]
    assert _STALE_CONTENT not in contents
    assert contents.count(_PROFILE["content"]) == 1


@pytest.mark.parametrize("hold", ["legacy", "legacy_active", "quota"])
def test_context_change_cannot_bypass_unknown_continuation_or_quota(
    pipeline, monkeypatch, hold
):
    storage, worker, dispatch, window_id = _interrupt(pipeline, monkeypatch, True)
    _, run, _ = _state(storage, window_id)
    snapshot = deepcopy(run.generation_request_snapshot)
    manifest = snapshot["overflow"]
    checkpoint = manifest["checkpoint"]
    if hold.startswith("legacy"):
        # No instruction witness: a context-only change cannot be proven, so
        # even an open continuation is not abandoned.
        checkpoint.pop("extraction_instruction_contract", None)
        if hold == "legacy_active":
            checkpoint["active_child"] = {"key": "in-flight-context"}
    else:
        original = manifest["attempts"][0]
        manifest["attempts"] = [
            {**deepcopy(original), "id": f"consumed-{index}"} for index in range(128)
        ]
    with storage.conn:
        storage.conn.execute(
            "UPDATE _agent_runs SET generation_request_snapshot=? WHERE id=?",
            (json.dumps(snapshot), run.id),
        )
    calls = dispatch.call_count
    _add_context(storage)
    _make_due(storage)
    assert worker.drain_org(storage.org_id, 1, 300) == 0
    cursor, current, _ = _state(storage, window_id)
    assert dispatch.call_count == calls
    assert (
        current.generation_request_snapshot["overflow"]["attempts"]
        == manifest["attempts"]
    )
    if hold == "quota":
        # Spent quota is a capacity hold: the window is skipped, not parked.
        assert cursor["completed_seq"] > 0 and cursor["window_id"] is None
        assert cursor["last_error"] is None
    else:
        assert cursor["completed_seq"] == 0 and cursor["window_id"] == window_id
        assert cursor["last_error"] == "input_budget_configuration_error"


def test_unchanged_legacy_context_acquires_instruction_witness(pipeline, monkeypatch):
    storage, worker, dispatch, window_id = _interrupt(pipeline, monkeypatch, True)
    _, run, _ = _state(storage, window_id)
    snapshot = deepcopy(run.generation_request_snapshot)
    snapshot["overflow"]["checkpoint"].pop("extraction_instruction_contract")
    with storage.conn:
        storage.conn.execute(
            "UPDATE _agent_runs SET generation_request_snapshot=? WHERE id=?",
            (json.dumps(snapshot), run.id),
        )
    calls = dispatch.call_count
    _make_due(storage)
    assert worker.drain_org(storage.org_id, 1, 300) == 1
    assert dispatch.call_count == calls + 1
    _, _, checkpoint = _state(storage, window_id)
    assert checkpoint["extraction_instruction_contract"]


@pytest.mark.parametrize("open_child", [None, "active", "waiting"])
def test_template_identity_change_cannot_hide_behind_equal_rendering(
    coordinator_fixture, open_child
):
    """A real instruction change stays held, open continuation and all."""
    coordinator, build, execute = coordinator_fixture
    saved = []

    def build_call():
        call = build()
        return replace(
            call,
            context_free_messages=deepcopy(call.messages),
            template_identities={
                "template": {"active_version": "v2" if saved else "v1"}
            },
        )

    def execute_first(call):
        result = execute(call)
        if open_child is not None:
            checkpoint = deepcopy(coordinator.checkpoint)
            checkpoint["active_child"] = {"key": "second-chunk-in-flight"}
            if open_child == "waiting":
                checkpoint["waiting_child"] = {
                    "key": "second-chunk-in-flight",
                    "pending_tool_call_ids": ["open-question"],
                }
            coordinator.save_checkpoint(checkpoint)
        saved.append(deepcopy(coordinator.checkpoint))
        return result

    with pytest.raises(InputBudgetConfigurationError, match="instructions changed"):
        overflow_pipeline.extract_overflow_window(
            coordinator=coordinator,
            client=Mock(spec=LiteLLMClient),
            build_call=build_call,
            execute_call=execute_first,
            final_validator=None,
        )
    assert len(saved) == 1 and coordinator.checkpoint == saved[0]
