"""Unit tests for the golden-set extraction eval harness.

All LLM interaction is mocked — the judge is a ``MagicMock`` returning a
fixed ``JudgeScore`` and produced extractions are the cases' own gold
items (a perfect-extraction baseline). No real API is hit. The one test
that *would* hit a real judge is decorated with ``@skip_low_priority``.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from reflexio.test_support.llm_mock import assert_litellm_unpatched
from reflexio.test_support.skip_decorators import skip_low_priority
from tests.eval.conftest import _load, _load_rubric
from tests.eval.extraction.providers import make_extraction_provider
from tests.eval.extraction.runner import (
    CaseOutcome,
    EvalResults,
    _build_actual,
    _build_expected,
    run_eval,
    score_case,
)
from tests.eval.judge import JudgeScore, LLMJudge


def _gold_extraction(case: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """Perfect-extraction baseline: the case's own gold profiles + playbooks."""
    return (case.get("expected_profiles", []), case.get("expected_playbooks", []))


def _stub_judge() -> MagicMock:
    """A judge whose ``score(...)`` returns a fixed deterministic ``JudgeScore``."""
    judge = MagicMock()
    judge.score.return_value = JudgeScore(
        signal_f1=0.5,
        answer_correctness=0.0,
        grounded_rate=1.0,
        rationale="stub",
    )
    return judge


def _cases() -> list[dict[str, Any]]:
    return _load("extraction")


# ---------------------------------------------------------------------------
# run_eval mechanics over the real golden cases with a stub judge.
# ---------------------------------------------------------------------------


def test_run_eval_mechanics_with_stub_judge():
    cases = _cases()
    res = run_eval(
        cases=cases,
        extractions=[_gold_extraction(c) for c in cases],
        judge=_stub_judge(),
    )
    assert isinstance(res, EvalResults)
    assert res.n == 3
    assert res.signal_f1_mean == pytest.approx(0.5)
    assert res.grounded_rate_mean == pytest.approx(1.0)
    # signal_f1 (0.5) clears 0.4 but not 0.7; grounded (1.0) clears both.
    assert res.pass_rate(0.4) == pytest.approx(1.0)
    assert res.pass_rate(0.7) == pytest.approx(0.0)


def test_summary_is_renderable():
    cases = _cases()
    res = run_eval(
        cases=cases,
        extractions=[_gold_extraction(c) for c in cases],
        judge=_stub_judge(),
    )
    summary = res.summary()
    assert "Extraction golden-set eval summary" in summary
    # Per-case lines render with a real case id.
    assert any(c["id"] in summary for c in cases)


# ---------------------------------------------------------------------------
# Validation: exactly-one-of extractions / extraction_provider, and length.
# ---------------------------------------------------------------------------


def test_run_eval_requires_exactly_one_extraction_source():
    cases = _cases()
    with pytest.raises(ValueError):
        run_eval(cases=cases, judge=_stub_judge())
    with pytest.raises(ValueError):
        run_eval(
            cases=cases,
            extractions=[_gold_extraction(c) for c in cases],
            extraction_provider=_gold_extraction,
            judge=_stub_judge(),
        )


def test_run_eval_rejects_mismatched_extractions_length():
    cases = _cases()
    with pytest.raises(ValueError):
        run_eval(cases=cases, extractions=[], judge=_stub_judge())


# ---------------------------------------------------------------------------
# Provider path matches the precomputed path.
# ---------------------------------------------------------------------------


def test_run_eval_with_extraction_provider():
    cases = _cases()
    res = run_eval(
        cases=cases,
        extraction_provider=lambda c: _gold_extraction(c),
        judge=_stub_judge(),
    )
    assert res.n == 3
    assert res.signal_f1_mean == pytest.approx(0.5)
    assert res.grounded_rate_mean == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Payload shaping: entities dumped, dicts passed through; expected carries
# the nuance keys.
# ---------------------------------------------------------------------------


class _Item(BaseModel):
    content: str


def test_build_actual_dumps_models_and_passes_dicts():
    actual = _build_actual([_Item(content="p")], [{"trigger": "t", "content": "c"}])
    assert actual["profiles"] == [{"content": "p"}]
    assert actual["playbooks"] == [{"trigger": "t", "content": "c"}]


def test_build_expected_carries_nuance_keys():
    case = {
        "id": "synthetic",
        "expected_profiles": [{"content": "a"}],
        "expected_playbooks": [],
        "must_NOT_include_profiles": [{"content_contains": "stale"}],
        "notes_for_judge": "watch supersession",
    }
    expected = _build_expected(case)
    assert expected["must_NOT_include_profiles"] == [{"content_contains": "stale"}]
    assert expected["notes_for_judge"] == "watch supersession"
    assert expected["expected_profiles"] == [{"content": "a"}]


# ---------------------------------------------------------------------------
# Parametrized golden case via the shared conftest fixtures.
# ---------------------------------------------------------------------------


def test_score_golden_case(extraction_case, extraction_judge):
    outcome = score_case(
        case=extraction_case,
        profiles=extraction_case.get("expected_profiles", []),
        playbooks=extraction_case.get("expected_playbooks", []),
        judge=extraction_judge,
    )
    assert isinstance(outcome, CaseOutcome)
    assert outcome.case_id == extraction_case["id"]
    assert 0.0 <= outcome.signal_f1 <= 1.0
    assert 0.0 <= outcome.grounded_rate <= 1.0


# ---------------------------------------------------------------------------
# Real-API judge (manual only).
# ---------------------------------------------------------------------------


@skip_low_priority
def test_real_judge_smoke():  # pragma: no cover - manual, costs money
    """Smoke test against a real judge model. Run manually with API keys."""
    # This test lives outside ``tests/e2e_tests/``, so the session-wide
    # ``litellm.completion`` patch is installed for it. Without this it would
    # grade canned mock text while reporting a real model.
    assert_litellm_unpatched()
    from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig

    rubric = _load_rubric("extraction_rubric.yaml")
    client = LiteLLMClient(LiteLLMConfig(model="claude-haiku-4-5"))
    judge = LLMJudge(client=client, rubric=rubric)

    case = _cases()[0]
    profiles, playbooks = _gold_extraction(case)
    outcome = score_case(case=case, profiles=profiles, playbooks=playbooks, judge=judge)
    assert isinstance(outcome, CaseOutcome)
    assert 0.0 <= outcome.signal_f1 <= 1.0
    assert 0.0 <= outcome.grounded_rate <= 1.0


# ---------------------------------------------------------------------------
# Live extraction provider (mocked LLM seam — CI-covered).
# ---------------------------------------------------------------------------
#
# These exercise the real ``PlaybookExtractor`` + ``ProfileExtractor``
# construction, the RIDM + config building, and both extractor call paths with
# the LLM seam mocked at ``litellm.completion`` (the same seam the extractor
# unit tests use). Default CI thus catches provider bugs WITHOUT a paid API
# call. The real-LLM end-to-end run lives in the ``@skip_low_priority`` smoke
# below.
#
# Mock level: we use a *real* ``LiteLLMClient`` and patch ``litellm.completion``
# — the lowest no-network seam — so the full extractor wiring, RIDM + config
# building and source-evidence validation stay under test. Ordinary text routes
# the playbook half through the procedural engine (source reader, procedure
# compiler, result reviewer), so the seam answers each stage with the tool call
# it offers, mirroring ``tests/server/services/playbook/
# test_procedural_window_integration.py``. The profile half receives one native
# structured final response.


_PROCEDURAL_STAGE_TOOLS = frozenset(
    {"record_observation", "create_procedure", "review_result"}
)


def _offered_procedural_stage(params: dict[str, Any]) -> str | None:
    """Name the procedural stage a request offers, direct or batch-wrapped.

    A configured single-call transport offers only ``return_procedural_batch``,
    whose schema still names the stage's declarations, so read the whole
    offered schema rather than the outer tool names.
    """
    import json

    offered = json.dumps(params.get("tools") or [])
    stages = [name for name in sorted(_PROCEDURAL_STAGE_TOOLS) if name in offered]
    assert len(stages) <= 1, f"Ambiguous procedural stage: {stages}"
    return stages[0] if stages else None


def _procedural_stage_response(params: dict[str, Any]) -> Any:
    """Answer one procedural stage with the tool call it requests."""
    import json

    import litellm
    import yaml

    names = {tool["function"]["name"] for tool in params["tools"]}
    stage = _offered_procedural_stage(params)
    body = yaml.safe_load(params["messages"][1]["content"])
    if stage == "record_observation":
        name, arguments = (
            "record_observation",
            {
                "topic": "Workspace theme",
                "observation": "The user prefers dark mode.",
                "evidence": body["sources"][0]["segments"][0]["excerpts"][0]["id"],
            },
        )
    elif stage == "create_procedure":
        name, arguments = (
            "create_procedure",
            {
                "group": "workspace-theme",
                "name": "dark-mode-default",
                "trigger": "user states a UI preference",
                "entry": "Default the workspace to dark mode for this user.",
                "evidence": body["source_observations"][0]["evidence"],
            },
        )
    elif stage == "review_result":
        name, arguments = (
            "review_result",
            {
                "unit": "U0",
                "decision": "accept",
                "result_support": "pass",
                "scope_conditions": "pass",
                "useful_nonduplicate": "pass",
                "preservation_and_correction": "pass",
                "resource_consistency": "pass",
                "reason": "The source directly supports the complete change.",
            },
        )
    else:
        raise AssertionError(f"Unexpected procedural stage: {sorted(names)}")
    if "return_procedural_batch" in names:
        arguments = {
            "calls": [
                {"id": "entry", "name": name, "arguments": arguments},
                {
                    "id": "done",
                    "name": "finish_batch",
                    "arguments": {
                        "status": "complete",
                        "reason": "Complete declaration batch.",
                    },
                },
            ]
        }
        name = "return_procedural_batch"
    return litellm.ModelResponse(
        model=params["model"],
        choices=[
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "stage",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    )


def test_live_extraction_provider_returns_canned_items(tmp_path):
    """Provider builds the RIDM + configs, constructs both extractors, and
    returns the canned ``(profiles, playbooks)`` under a mocked LLM seam —
    proving the construction + call path WITHOUT a real API call (CI-covered).
    """
    import os
    from unittest.mock import patch

    from reflexio.server.api_endpoints.request_context import RequestContext
    from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
    from reflexio.server.services.playbook.procedural import codec
    from reflexio.server.services.playbook.procedural.models import Document, Page
    from reflexio.test_support.llm_mock import (
        make_structured_finish,
    )

    # The playbook extractor runs first (reader, compiler and reviewer stages),
    # then the profile extractor (one completion). Every response must satisfy
    # its stage's contract and evidence validators without a repair call.
    profile_turn = make_structured_finish(
        {
            "profiles": [
                {
                    "content": "User prefers dark mode.",
                    "explicit_storage_deadline": None,
                    "source_span": "I prefer dark mode.",
                }
            ]
        },
    )
    stages: list[str] = []

    def completion(**params: Any) -> Any:
        stage = _offered_procedural_stage(params)
        if stage is not None:
            stages.append(stage)
            return _procedural_stage_response(params)
        stages.append("profile")
        return profile_turn

    ctx = RequestContext(org_id="eval-extract-prov", storage_base_dir=str(tmp_path))
    # No fallbacks: the procedural client validates every configured rung, so
    # an ambient ladder would make setup depend on the developer's config.
    client = LiteLLMClient(LiteLLMConfig(model="claude-sonnet-4-6", fallback_models=[]))
    provider = make_extraction_provider(llm_client=client, request_context=ctx)

    case = {"id": "t", "sessions": [{"role": "user", "content": "I prefer dark mode."}]}

    with (
        patch("litellm.completion", side_effect=completion),
        patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "test-key", "MOCK_LLM_RESPONSE": "false"},
        ),
    ):
        # Keep the Claude primary on the patched LiteLLM seam: a native
        # selector would move the request to a local CLI instead.
        for native_selector in (
            "CLAUDE_SMART_USE_LOCAL_CLI",
            "REFLEXIO_NATIVE_CLI_MODEL",
            "REFLEXIO_OPENCLAW_EXECUTABLE",
        ):
            os.environ.pop(native_selector, None)
        profiles, playbooks = provider(case)

    # Reader, compiler and reviewer run once each, then the profile extractor.
    assert stages == [
        "record_observation",
        "create_procedure",
        "review_result",
        "profile",
    ]
    # Both halves of the extraction returned the scripted items as lists.
    assert isinstance(profiles, list)
    assert isinstance(playbooks, list)
    assert len(playbooks) == 1
    # The compiled entry and its trigger reach the playbook unchanged; the
    # procedural engine stores the entry as a one-page skill bundle.
    assert codec.decode(playbooks[0].content) == Document(
        name="dark-mode-default",
        pages=[
            Page(
                path="SKILL.md",
                content="Default the workspace to dark mode for this user.",
            )
        ],
    )
    assert playbooks[0].trigger == "user states a UI preference"
    # source_interaction_ids must come from the single passed interaction.
    assert playbooks[0].source_interaction_ids == [1]
    assert len(profiles) == 1
    assert profiles[0].content == "User prefers dark mode."
    assert profiles[0].source_span == "I prefer dark mode."


@skip_low_priority
def test_live_extraction_provider_real(tmp_path):  # pragma: no cover - manual
    """Real end-to-end smoke: live extractors + real LLM over the golden cases.

    Runs the real ``PlaybookExtractor`` + ``ProfileExtractor`` end-to-end via
    the provider and scores with a stub judge (the point is that the live
    EXTRACTOR runs, not the judge). Asserts only pipeline mechanics (n + means
    in range), never exact scores. Run manually with API keys +
    RUN_LOW_PRIORITY=1.
    """
    # This test lives outside ``tests/e2e_tests/``, so the session-wide
    # ``litellm.completion`` patch is installed for it. Without this it would
    # grade canned mock text while reporting a real model.
    assert_litellm_unpatched()
    from reflexio.server.api_endpoints.request_context import RequestContext
    from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig

    client = LiteLLMClient(LiteLLMConfig(model="claude-haiku-4-5"))
    ctx = RequestContext(org_id="eval", storage_base_dir=str(tmp_path))
    provider = make_extraction_provider(llm_client=client, request_context=ctx)

    cases = _cases()
    res = run_eval(
        cases=cases,
        extraction_provider=provider,
        judge=_stub_judge(),
    )

    assert res.n == len(cases)
    assert 0.0 <= res.signal_f1_mean <= 1.0
    assert 0.0 <= res.grounded_rate_mean <= 1.0
