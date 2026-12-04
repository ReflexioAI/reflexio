"""
Integration tests for polarity emission by the classic playbook extractor.

These tests verify the end-to-end wording flow from LLM response through
``PlaybookExtractor.run()`` to the produced ``UserPlaybook`` objects:

The classic extractor is the single-call structured contract that serves
expert/visual input, overflow windows and retained older windows; ordinary text
otherwise routes to the procedural engine, so the module pins that contract.

* Neutral / routine-success windows produce no playbook.
* Failure-evidence windows with avoidance wording and rationale produce at
  least one playbook whose content starts with a negative/avoidance prefix
  (``"Avoid"``/``"Do not"``/``"Don't"``/``"Never"``) — confirming the
  avoidance path is preserved end-to-end.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from reflexio.models.api_schema.internal_schema import RequestInteractionDataModel
from reflexio.models.api_schema.service_schemas import (
    Interaction,
    Request,
)
from reflexio.models.config_schema import PlaybookConfig
from reflexio.server.api_endpoints.request_context import RequestContext
from reflexio.server.llm._litellm_types import CompletionResult, ModelProvenance
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.services.playbook.components.extractor import PlaybookExtractor
from reflexio.server.services.playbook.playbook_service_utils import (
    StructuredPlaybookContent,
    StructuredPlaybookEvidence,
    StructuredPlaybookList,
)
from reflexio.server.services.playbook.service import (
    PlaybookGenerationServiceConfig,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from tests.server.services.extraction.source_fixtures import persist_source_models

pytestmark = pytest.mark.integration

# Local wording convention for avoidance-oriented playbook content. Not a
# polarity classifier — just the literal prefixes the fixtures use.
_NEGATIVE_PREFIXES = ("Avoid", "Do not", "Don't", "Never")


# ===============================
# Fixtures
# ===============================


@pytest.fixture(autouse=True)
def classic_single_call_contract(monkeypatch):
    """Route ``run()`` to the classic single-call contract these tests assert.

    Ordinary text goes to the procedural engine by default; the single-call
    ``StructuredPlaybookList`` contract still serves expert/visual input,
    overflow windows and retained older windows. Polarity, rationale and
    evidence handling are properties of that contract, so pin it here while
    keeping ``run()`` (interaction collection and outcome wiring) under test.
    """
    monkeypatch.setattr(
        PlaybookExtractor,
        "extract_playbook_entries",
        PlaybookExtractor._extract_retained_or_special_entries,
    )


@pytest.fixture
def temp_storage_dir():
    """Create a temporary directory for storage isolation."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def request_context(temp_storage_dir, worker_id, monkeypatch):
    """Keep ownership real while isolating prompt/window and model responses."""
    org_id = f"polarity_int_{worker_id}"
    context = RequestContext(org_id=org_id, storage_base_dir=temp_storage_dir)
    monkeypatch.setattr(SQLiteStorage, "_get_embedding", lambda *_a, **_k: [0.0] * 512)
    context.storage = SQLiteStorage(
        org_id=org_id, db_path=os.path.join(temp_storage_dir, "runs.db")
    )
    monkeypatch.setattr(context.storage, "get_last_k_interactions_grouped", MagicMock())
    # Mock prompt manager so the extractor can render the extraction prompt
    # without depending on the on-disk prompt registry.
    context.prompt_manager = MagicMock()
    context.prompt_manager.render_prompt.return_value = "mock prompt"
    context.prompt_manager.get_active_version.side_effect = lambda prompt_id: (
        "4.6.0" if prompt_id == "playbook_extraction_context" else "1.2.0"
    )
    try:
        yield context
    finally:
        context.storage.conn.close()


@pytest.fixture
def mock_llm_client():
    """Create a mock LiteLLM client.

    The extraction tool loop reads ``client.config.api_key_config`` when
    resolving the extraction-agent model, so the mock needs a real
    ``LiteLLMConfig`` (``spec=LiteLLMClient`` alone does not expose the
    instance-level ``config`` attribute).
    """
    from reflexio.server.llm.litellm_client import LiteLLMConfig

    client = MagicMock(spec=LiteLLMClient)
    client.config = LiteLLMConfig(model="claude-sonnet-4-6")

    def _generate_with_provenance(*args, **kwargs):
        return CompletionResult(
            client.generate_chat_response(*args, **kwargs), ModelProvenance()
        )

    client.generate_chat_response_with_provenance.side_effect = (
        _generate_with_provenance
    )
    return client


@pytest.fixture
def extractor_config():
    """Classic playbook extractor config (non-expert)."""
    return PlaybookConfig(
        extraction_definition_prompt="Evaluate agent quality",
    )


@pytest.fixture
def service_config():
    """Runtime service config for the extractor."""
    return PlaybookGenerationServiceConfig(
        agent_version="1.0.0",
        request_id="test_request",
        user_id="test_user",
        source="api",
    )


@pytest.fixture
def neutral_request_interaction_models(request_context):
    """A neutral window — user is satisfied, no pushback / failure evidence."""
    request = Request(
        request_id="req_neutral",
        user_id="test_user",
        session_id="test_session",
        created_at=1000,
        source="api",
    )
    interactions = [
        Interaction(
            interaction_id=101,
            user_id="test_user",
            content="Can you summarize my last invoice?",
            request_id="req_neutral",
            created_at=1000,
            role="user",
        ),
        Interaction(
            interaction_id=102,
            user_id="test_user",
            content="Here is the summary of your last invoice: ...",
            request_id="req_neutral",
            created_at=1001,
            role="assistant",
        ),
        Interaction(
            interaction_id=103,
            user_id="test_user",
            content="Thanks, that's exactly what I needed.",
            request_id="req_neutral",
            created_at=1002,
            role="user",
        ),
    ]
    models = [
        RequestInteractionDataModel(
            session_id="req_neutral",
            request=request,
            interactions=interactions,
        )
    ]
    persist_source_models(request_context.storage, models)
    return models


@pytest.fixture
def failure_request_interaction_models(request_context):
    """A failure-evidence window — user pushes back on the agent's response."""
    request = Request(
        request_id="req_failure",
        user_id="test_user",
        session_id="test_session",
        created_at=2000,
        source="api",
    )
    interactions = [
        Interaction(
            interaction_id=201,
            user_id="test_user",
            content="Please cancel my subscription.",
            request_id="req_failure",
            created_at=2000,
            role="user",
        ),
        Interaction(
            interaction_id=202,
            user_id="test_user",
            content="Can you confirm you want to cancel? Are you sure?",
            request_id="req_failure",
            created_at=2001,
            role="assistant",
        ),
        Interaction(
            interaction_id=203,
            user_id="test_user",
            content="I already said yes, stop asking me to confirm.",
            request_id="req_failure",
            created_at=2002,
            role="user",
        ),
    ]
    models = [
        RequestInteractionDataModel(
            session_id="req_failure",
            request=request,
            interactions=interactions,
        )
    ]
    persist_source_models(request_context.storage, models)
    return models


# ===============================
# Helpers
# ===============================


def _make_generate_side_effect(playbooks: StructuredPlaybookList):
    """Return a ``generate_chat_response`` side effect that answers the
    should-generate boolean gate with ``"true"`` and the extraction turn with
    the parsed ``StructuredPlaybookList``.

    Playbook extraction now delivers its result as a native structured response:
    the loop calls ``generate_chat_response`` with ``response_format=`` and reads
    the parsed output model from a plain (no-tool) turn — so the extraction turn
    returns the ``StructuredPlaybookList`` directly.
    """

    def _side_effect(messages, **kwargs):
        if kwargs.get("response_format"):
            return playbooks
        return "true"

    return _side_effect


def _build_extractor(
    request_context: RequestContext,
    mock_llm_client: MagicMock,
    extractor_config: PlaybookConfig,
    service_config: PlaybookGenerationServiceConfig,
) -> PlaybookExtractor:
    """Construct a PlaybookExtractor wired with mocked dependencies.

    Args:
        request_context (RequestContext): Mock-backed request context.
        mock_llm_client (MagicMock): Mock LiteLLM client whose
            ``generate_chat_response`` will be set per-test.
        extractor_config (PlaybookConfig): Classic playbook config.
        service_config (PlaybookGenerationServiceConfig): Runtime service config.

    Returns:
        PlaybookExtractor: Extractor ready for ``run()`` invocation.
    """
    return PlaybookExtractor(
        request_context=request_context,
        llm_client=mock_llm_client,
        extractor_config=extractor_config,
        service_config=service_config,
        agent_context="Test agent",
    )


# ===============================
# Tests
# ===============================


def test_classic_extractor_rejects_routine_success_without_reusable_evidence(
    request_context,
    mock_llm_client,
    extractor_config,
    service_config,
    neutral_request_interaction_models,
):
    """Routine success without a reusable decision is rejected."""
    request_context.storage.get_last_k_interactions_grouped.return_value = (
        neutral_request_interaction_models,
        [],
    )

    # LLM emits entries without explicit polarity — polarity is derived.
    mock_llm_client.generate_chat_response.side_effect = _make_generate_side_effect(
        StructuredPlaybookList(
            playbooks=[
                StructuredPlaybookContent(
                    trigger="user requests a summary of recent activity",
                    content="Provide a concise summary using the latest record",
                ),
                StructuredPlaybookContent(
                    trigger="user thanks the agent after a successful response",
                    content="Acknowledge briefly and offer to help with anything else",
                ),
            ]
        )
    )

    extractor = _build_extractor(
        request_context, mock_llm_client, extractor_config, service_config
    )

    # MOCK_LLM_RESPONSE=false ensures the mock_llm_client return value is used
    # instead of the extractor's deterministic mock branch.
    with patch.dict(os.environ, {"MOCK_LLM_RESPONSE": "false"}):
        extracted = extractor.run()
        result = extracted if isinstance(extracted, list) else extracted.items

    assert result == []


def test_classic_extractor_emits_negative_on_clear_failure(
    request_context,
    mock_llm_client,
    extractor_config,
    service_config,
    failure_request_interaction_models,
):
    """Window with user pushback → at least one playbook uses avoidance wording.

    Validates that avoidance wording is preserved end-to-end when the LLM writes
    an avoidance rule: at least one emitted ``UserPlaybook`` must have content
    starting with one of ``_NEGATIVE_PREFIXES``
    (``"Avoid"``/``"Do not"``/``"Don't"``/``"Never"``).
    """
    request_context.storage.get_last_k_interactions_grouped.return_value = (
        failure_request_interaction_models,
        [],
    )

    mock_llm_client.generate_chat_response.side_effect = _make_generate_side_effect(
        StructuredPlaybookList(
            playbooks=[
                StructuredPlaybookContent(
                    trigger="user confirms a cancellation request",
                    content="Avoid asking the user to confirm a cancellation more than once",
                    rationale="The user explicitly rejected a repeated confirmation, so avoiding the repeated prompt prevents the observed mistake on future cancellation tasks.",
                    evidence_kind="correction",
                    future_task_class="subscription cancellation tasks",
                    improvement_mechanism="prevents repeating a confirmation the user already supplied",
                    reader_angle="correction",
                    evidence=[
                        StructuredPlaybookEvidence(
                            turn_ref="T3",
                            source_span="I already said yes, stop asking me to confirm.",
                        )
                    ],
                ),
            ]
        )
    )

    extractor = _build_extractor(
        request_context, mock_llm_client, extractor_config, service_config
    )

    with patch.dict(os.environ, {"MOCK_LLM_RESPONSE": "false"}):
        extracted = extractor.run()
        result = extracted if isinstance(extracted, list) else extracted.items

    assert len(result) == 1, "Expected the grounded failure lesson to be emitted"

    negative_playbooks = [
        pb for pb in result if pb.content.lstrip().startswith(_NEGATIVE_PREFIXES)
    ]
    assert len(negative_playbooks) >= 1, (
        "Expected at least one playbook with avoidance wording from a failure "
        f"window (one of {_NEGATIVE_PREFIXES}); got: {[pb.content for pb in result]!r}"
    )
