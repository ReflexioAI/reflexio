"""Final extraction may reuse rendered proof, never global unshown source text."""

import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from reflexio.server.llm._litellm_types import (
    ModelProvenance,
    ProviderRequestGuardError,
    StructuredOutputParseError,
)
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.llm.tools import ToolLoopTrace
from reflexio.server.services.durable_learning.user_lease import (
    create_owned_agent_run,
    owned_user_work_context,
)
from reflexio.server.services.extraction.input_preparation import (
    PreparedChunk,
    PreparedExtractionInput,
    SourceSpan,
)
from reflexio.server.services.extraction.overflow_coordinator import OverflowCoordinator
from reflexio.server.services.extraction.overflow_pipeline import (
    OverflowExtractionCall,
    _carried_evidence_errors,
    extract_overflow_window,
)
from reflexio.server.services.extraction.overflow_presentation import (
    current_overflow_presentation,
    protected_quote_view,
)
from reflexio.server.services.extraction.profile_write_batches import (
    PROFILE_WRITE_MAX_TOKENS,
)
from reflexio.server.services.extraction.protected_record import (
    ProtectedEvidence,
    ProtectedRecord,
)
from reflexio.server.services.extraction.resumable_agent import (
    AgentRunResult,
    encode_committed_output,
)
from reflexio.server.services.playbook.playbook_service_utils import (
    StructuredPlaybookList,
)
from reflexio.server.services.profile.profile_generation_service_utils import (
    StructuredProfilesOutput,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.storage.storage_base import (
    AgentBinding,
    AgentRunRecord,
    AgentRunStatus,
)


def profiles(quote):
    return StructuredProfilesOutput.model_validate(
        {
            "profiles": [
                {
                    "content": "A supported preference",
                    "explicit_storage_deadline": None,
                    "source_span": quote,
                }
            ]
        }
    )


def test_profile_final_quote_must_remain_one_carried_subquotation():
    raw = [
        {"source_span": "first visible quote"},
        {"source_span": "second visible quote"},
    ]
    for quote, expected in (
        ("visible quote", False),
        ("hidden remainder", True),
        ("quote second", True),
    ):
        errors = _carried_evidence_errors(
            profiles(quote),
            field="profiles",
            candidates=raw,
            protected=ProtectedRecord(),
            protected_spans=(),
        )
        assert bool(errors) is expected


def test_playbook_carried_refs_and_quotes_keep_original_turn_and_typography():
    raw = [
        {
            "evidence_refs": ["i1:content:0:5"],
            "evidence": [
                {
                    "turn_ref": "T1",
                    "source_span": "User says “draft only”.",
                }
            ],
        }
    ]
    for ref, turn, quote, expected in (
        ("i1:content:0:5", "T1", 'User says "draft only".', False),
        ("i1:content:5:10", "T1", 'User says "draft only".', True),
        ("i1:content:0:5", "T2", 'User says "draft only".', True),
    ):
        output = StructuredPlaybookList.model_validate(
            {
                "playbooks": [
                    {
                        "content": "Prepare a draft",
                        "evidence_refs": [ref],
                        "evidence": [{"turn_ref": turn, "source_span": quote}],
                    }
                ]
            }
        )
        assert (
            bool(
                _carried_evidence_errors(
                    output,
                    field="playbooks",
                    candidates=raw,
                    protected=ProtectedRecord(),
                    protected_spans=(),
                )
            )
            is expected
        )


def test_protected_proof_grants_only_the_rendered_physical_quote():
    text = "shown quote hidden material!"
    span = SourceSpan(1, "request", "user", "content", 0, len(text), text, 1)
    prepared = PreparedExtractionInput("source", (PreparedChunk(0, (span,)),))
    protected, visible = protected_quote_view(
        prepared,
        ProtectedRecord(
            evidence=(
                ProtectedEvidence(
                    kind="instruction",
                    evidence_refs=(span.evidence_ref,),
                    quote="shown quote",
                ),
            )
        ),
    )
    assert (
        visible[0].text == "shown quote"
        and visible[0].start == 0
        and visible[0].end == 11
    )
    assert not _carried_evidence_errors(
        profiles("shown quote"),
        field="profiles",
        candidates=[],
        protected=protected,
        protected_spans=visible,
    )
    assert _carried_evidence_errors(
        profiles("hidden material"),
        field="profiles",
        candidates=[],
        protected=protected,
        protected_spans=visible,
    )


@pytest.fixture
def coordinator_fixture(tmp_path, monkeypatch):
    first_text = "seen quotation. hidden qualification."
    second_text = "second visible passage"
    prepared = PreparedExtractionInput(
        "source",
        (
            PreparedChunk(
                0,
                (
                    SourceSpan(
                        1, "r1", "user", "content", 0, len(first_text), first_text, 1
                    ),
                ),
            ),
            PreparedChunk(
                1,
                (
                    SourceSpan(
                        2, "r2", "user", "content", 0, len(second_text), second_text, 2
                    ),
                ),
            ),
        ),
    )
    coordinator = MagicMock(spec=OverflowCoordinator)
    coordinator.source_digest = "source"
    storage = SQLiteStorage(
        org_id="carried-evidence", db_path=str(tmp_path / "proof.db")
    )
    coordinator.storage = storage
    # Source capture is the unit boundary here; ownership and writer CAS are real.
    monkeypatch.setattr(storage, "validate_extraction_source_digest", MagicMock())
    monkeypatch.setattr(
        storage,
        "update_agent_run_status",
        MagicMock(wraps=storage.update_agent_run_status),
    )
    coordinator.saved_run = None
    coordinator.record = ProtectedRecord()
    coordinator.window = SimpleNamespace(
        kind="profile", window_id="window", user_id="user"
    )
    coordinator.token = "token"
    coordinator.require_prepared.return_value = prepared
    coordinator.candidate_key = OverflowCoordinator.candidate_key
    coordinator.step_key = lambda stage, value: OverflowCoordinator.step_key(
        coordinator, stage, value
    )
    coordinator.checkpoint = {"completed_steps": {}}
    coordinator.save_checkpoint.side_effect = lambda value: setattr(
        coordinator, "checkpoint", value
    )
    coordinator.completed_step.side_effect = lambda key: coordinator.checkpoint.get(
        "completed_steps", {}
    ).get(key)

    def complete(key, output, provenance):
        checkpoint = coordinator.checkpoint.copy()
        checkpoint.setdefault("completed_steps", {})[key] = {
            "output": output,
            "model_provenance": {"model_name": None, "provider": None},
        }
        coordinator.save_checkpoint(checkpoint)

    coordinator.complete_step.side_effect = complete

    def build():
        presentation = current_overflow_presentation.get()
        assert presentation is not None
        return OverflowExtractionCall(
            [{"role": "user", "content": presentation.text}],
            StructuredProfilesOutput,
        )

    def execute(call):
        presentation = current_overflow_presentation.get()
        assert presentation is not None
        output = (
            profiles("seen quotation")
            if presentation.chunk.index == 0
            else StructuredProfilesOutput(profiles=[])
        )
        key = f"child-{presentation.chunk.index}"
        checkpoint = coordinator.checkpoint
        checkpoint.setdefault("extraction_children", {})[
            coordinator.candidate_key(presentation.chunk.text)
        ] = {
            "key": key,
            "policy": checkpoint["extraction_policy"],
        }
        complete(
            key,
            {"output": output.model_dump(mode="json"), "trace": {}},
            ModelProvenance(),
        )
        return AgentRunResult(
            "window:window",
            output,
            [],
            [],
            ToolLoopTrace(finished=True),
            "structured_output",
        )

    token = storage.claim_user_extraction("user", "carried-evidence-test", 300)
    assert token is not None
    coordinator.token = token
    try:
        with owned_user_work_context(storage, "user", token, 300):
            coordinator.saved_run = create_owned_agent_run(
                storage,
                AgentRunRecord(
                    id="window:window",
                    binding=AgentBinding(
                        org_id=storage.org_id,
                        extractor_kind="profile",
                        user_id="user",
                        request_id="request",
                        agent_version="v1",
                        source="test",
                    ),
                    status=AgentRunStatus.RUNNING,
                    generation_request_snapshot={},
                ),
            )
            yield coordinator, build, execute
    finally:
        storage.release_user_extraction("user", token)
        storage.conn.close()


def test_reconciliation_uses_actual_bounded_repair_for_unshown_evidence(
    monkeypatch, coordinator_fixture
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-no-provider")
    client = LiteLLMClient(
        LiteLLMConfig(model="gpt-4o", max_tokens=1024, fallback_models=[])
    )
    coordinator, build, execute = coordinator_fixture
    calls = []

    def respond(params, hard_timeout):
        calls.append(params)
        output = (
            profiles("hidden qualification")
            if len(calls) == 1
            else profiles("seen quotation")
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=output.model_dump_json(), tool_calls=None, refusal=None
                    ),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
            model="gpt-4o",
            _hidden_params={"custom_llm_provider": "openai"},
        )

    monkeypatch.setattr(client, "_completion_with_hard_timeout", respond)
    result = extract_overflow_window(
        coordinator=coordinator,
        client=client,
        build_call=build,
        execute_call=execute,
        final_validator=None,
    )
    assert result.output == profiles("seen quotation")
    assert len(calls) == 2 and calls[0]["model"] == calls[1]["model"]
    assert [span.text for span in coordinator.carried_source_spans] == [
        "seen quotation"
    ]


@pytest.mark.parametrize("parent_recovery", [False, True])
def test_cached_reconciliation_and_parent_output_cannot_introduce_unshown_proof(
    parent_recovery,
    coordinator_fixture,
):
    coordinator, build, execute = coordinator_fixture
    if parent_recovery:
        client = MagicMock()
        client.generate_chat_response_with_provenance.return_value = SimpleNamespace(
            value=profiles("seen quotation"),
            provenance=ModelProvenance(),
            finish_reason="stop",
        )
        extract_overflow_window(
            coordinator=coordinator,
            client=client,
            build_call=build,
            execute_call=execute,
            final_validator=None,
        )
        coordinator.saved_run = SimpleNamespace(
            id="window:window",
            pending_tool_call_ids=[],
            generation_request_snapshot={
                "output_schema_name": "StructuredProfilesOutput"
            },
            committed_output=encode_committed_output(
                profiles("hidden qualification"), None
            ),
        )
    else:
        complete = coordinator.completed_step.side_effect
        coordinator.completed_step.side_effect = lambda key: (
            complete(key)
            or {
                "output": profiles("hidden qualification").model_dump(mode="json"),
                "model_provenance": {"model_name": None, "provider": None},
            }
        )
    coordinator.storage.update_agent_run_status.reset_mock()
    with pytest.raises(
        ProviderRequestGuardError, match="carried evidence|original evidence"
    ):
        extract_overflow_window(
            coordinator=coordinator,
            client=MagicMock(),
            build_call=build,
            execute_call=execute,
            final_validator=None,
        )
    coordinator.storage.update_agent_run_status.assert_not_called()


# Profiles the stub reconciler can write before its reply hits the output limit.
_REPLY_CAPACITY = 3


def _many_profiles(count):
    return StructuredProfilesOutput.model_validate(
        {
            "profiles": [
                {
                    "content": f"Supported preference {index}",
                    "explicit_storage_deadline": None,
                    "source_span": "seen quotation",
                }
                for index in range(count)
            ]
        }
    )


def _capped_reconciler(expected):
    """A reconciler whose reply holds only ``_REPLY_CAPACITY`` profiles.

    It returns the next candidates not listed as already written, at most the
    number asked for, and reports ``finish_reason="length"`` with the complete
    profiles the client salvaged when the answer did not fit.
    """
    calls = []

    def respond(*, messages, **kwargs):
        calls.append({"messages": messages, **kwargs})
        instruction = messages[-1]["content"]
        asked = re.search(r"Return at most (\d+) profiles", instruction)
        size = int(asked.group(1)) if asked else len(expected)
        remaining = [
            profile
            for profile in expected
            if not (asked and f'"{profile["content"]}"' in instruction)
        ]
        wanted = min(size, len(remaining))
        reply = remaining[: min(wanted, _REPLY_CAPACITY)]
        return SimpleNamespace(
            value=StructuredProfilesOutput.model_validate({"profiles": reply}),
            provenance=ModelProvenance(model_name="reconciler"),
            finish_reason="length" if wanted > _REPLY_CAPACITY else "stop",
        )

    client = MagicMock()
    client.generate_chat_response_with_provenance.side_effect = respond
    return client, calls


def _many_candidate_children(coordinator, execute, count):
    def execute_many(call):
        presentation = current_overflow_presentation.get()
        assert presentation is not None
        result = execute(call)
        if presentation.chunk.index != 0:
            return result
        output = _many_profiles(count)
        checkpoint = coordinator.checkpoint
        checkpoint["completed_steps"]["child-0"]["output"]["output"] = (
            output.model_dump(mode="json")
        )
        coordinator.save_checkpoint(checkpoint)
        return AgentRunResult(
            "window:window",
            output,
            [],
            [],
            ToolLoopTrace(finished=True),
            "structured_output",
        )

    return execute_many


def test_reconciliation_pages_more_profiles_than_one_reply_holds(
    coordinator_fixture,
):
    """Regression for #1271: a reconciled set larger than one reply is kept whole."""
    coordinator, build, execute = coordinator_fixture
    expected = _many_profiles(10).model_dump(mode="json")["profiles"]
    client, calls = _capped_reconciler(expected)

    result = extract_overflow_window(
        coordinator=coordinator,
        client=client,
        build_call=build,
        execute_call=_many_candidate_children(coordinator, execute, 10),
        final_validator=None,
    )

    assert result.output is not None
    assert result.output.model_dump(mode="json")["profiles"] == expected
    assert len(calls) > 1
    assert {call.get("provider_default_max_tokens") for call in calls} == {
        PROFILE_WRITE_MAX_TOKENS
    }
    assert "reconcile_batches" not in coordinator.checkpoint


def test_interrupted_reconciliation_resumes_its_saved_pages(coordinator_fixture):
    """A retried window never re-requests a reconciled page it already holds."""
    coordinator, build, execute = coordinator_fixture
    expected = _many_profiles(10).model_dump(mode="json")["profiles"]
    client, calls = _capped_reconciler(expected)
    respond = client.generate_chat_response_with_provenance.side_effect

    def fail_second_page(**kwargs):
        if len(calls) == 1:
            calls.append(kwargs)
            raise ProviderRequestGuardError("provider unavailable")
        return respond(**kwargs)

    client.generate_chat_response_with_provenance.side_effect = fail_second_page
    children = _many_candidate_children(coordinator, execute, 10)
    with pytest.raises(ProviderRequestGuardError, match="provider unavailable"):
        extract_overflow_window(
            coordinator=coordinator,
            client=client,
            build_call=build,
            execute_call=children,
            final_validator=None,
        )
    saved = coordinator.checkpoint["reconcile_batches"]["state"]
    assert [profile["content"] for profile in saved["profiles"]] == [
        profile["content"] for profile in expected[:_REPLY_CAPACITY]
    ]

    client.generate_chat_response_with_provenance.side_effect = respond
    result = extract_overflow_window(
        coordinator=coordinator,
        client=client,
        build_call=build,
        execute_call=children,
        final_validator=None,
    )

    assert result.output is not None
    assert result.output.model_dump(mode="json")["profiles"] == expected
    resumed = calls[2]["messages"][-1]["content"]
    assert all(
        f'"{profile["content"]}"' in resumed for profile in expected[:_REPLY_CAPACITY]
    )


def test_reconciliation_page_cut_off_with_nothing_salvaged_asks_for_fewer(
    coordinator_fixture,
):
    """An unparseable cut-off page halves the page size instead of failing."""
    coordinator, build, execute = coordinator_fixture
    expected = _many_profiles(10).model_dump(mode="json")["profiles"]
    client, calls = _capped_reconciler(expected)
    respond = client.generate_chat_response_with_provenance.side_effect

    def cut_off_first_page(**kwargs):
        if not calls:
            calls.append(kwargs)
            raise StructuredOutputParseError("cut off", finish_reason="length")
        return respond(**kwargs)

    client.generate_chat_response_with_provenance.side_effect = cut_off_first_page
    result = extract_overflow_window(
        coordinator=coordinator,
        client=client,
        build_call=build,
        execute_call=_many_candidate_children(coordinator, execute, 10),
        final_validator=None,
    )

    assert result.output is not None
    assert result.output.model_dump(mode="json")["profiles"] == expected
    assert "Return at most 8 profiles" in calls[0]["messages"][-1]["content"]
    assert "Return at most 4 profiles" in calls[1]["messages"][-1]["content"]
