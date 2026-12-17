"""Provider-output normalization for the playbook extraction schemas.

The expert path still parses ``StructuredExtractedPlaybookList`` (copied-span
evidence) in the extractor, recovery and resume workers. These tests pin how it
and its referenced sibling repair provider output before strict validation, and
how the prompt version decides which contract applies.
"""

from typing import cast

import pytest
from pydantic import ValidationError

from reflexio.server.prompt.prompt_manager import PromptManager
from reflexio.server.services.playbook.playbook_service_utils import (
    PlaybookAggregationOutput,
    StructuredExtractedPlaybookList,
    StructuredReferencedExtractedPlaybookList,
    uses_evidence_grounded_extraction,
)


def _expert_candidate(**overrides: object) -> dict[str, object]:
    candidate: dict[str, object] = {
        "rationale": "The expert answer cites the policy the agent skipped.",
        "evidence_kind": "expert-gap",
        "trigger": "When a refund request names an order",
        "content": "Quote the refund policy before deciding.",
        "evidence": [{"turn_ref": "T2", "source_span": "per our refund policy"}],
    }
    candidate.update(overrides)
    return candidate


class TestExpertExtractionNormalization:
    def test_non_mapping_and_missing_list_pass_through_to_validation(self):
        with pytest.raises(ValidationError):
            StructuredExtractedPlaybookList.model_validate(["not", "a", "mapping"])
        with pytest.raises(ValidationError):
            StructuredExtractedPlaybookList.model_validate({"playbooks": "none"})

    def test_aliased_keys_and_evidence_entries_are_renamed(self):
        output = StructuredExtractedPlaybookList.model_validate(
            {
                "playbooks": [
                    {
                        "Why": "The expert answer cites the policy.",
                        "Kind": "expert",
                        "When": "When a refund request names an order",
                        "Lesson": "Quote the refund policy before deciding.",
                        "Citations": [
                            {"Turn Ref": "T2", "Source Span": "per our refund policy"}
                        ],
                    }
                ]
            }
        )

        (playbook,) = output.playbooks
        assert playbook.rationale == "The expert answer cites the policy."
        assert playbook.evidence_kind == "expert-gap"
        assert playbook.trigger == "When a refund request names an order"
        assert playbook.content == "Quote the refund policy before deciding."
        assert [(e.turn_ref, e.source_span) for e in playbook.evidence] == [
            ("T2", "per our refund policy")
        ]

    def test_evidence_only_object_is_dropped_and_sibling_kept(self, caplog):
        caplog.set_level("INFO")
        output = StructuredExtractedPlaybookList.model_validate(
            {
                "playbooks": [
                    {"Turn Ref": "T1", "Source Span": "orphan evidence"},
                    _expert_candidate(),
                ]
            }
        )

        assert [p.content for p in output.playbooks] == [
            "Quote the refund policy before deciding."
        ]
        assert "reason=evidence_object_without_candidate" in caplog.text

    @pytest.mark.parametrize(
        "wrapped",
        [
            {"candidate": _expert_candidate()},
            {"notes": "wrapped", "items": [{"lesson": _expert_candidate()}]},
            {"items": ["noise", {"inner": [_expert_candidate()]}]},
        ],
        ids=["dict", "dict-in-list", "list-skips-scalars"],
    )
    def test_complete_candidate_is_recovered_from_wrappers(self, wrapped):
        output = StructuredExtractedPlaybookList.model_validate(
            {"playbooks": [wrapped]}
        )

        assert [p.trigger for p in output.playbooks] == [
            "When a refund request names an order"
        ]

    def test_candidate_nested_beyond_depth_limit_is_not_recovered(self):
        nested: object = _expert_candidate()
        for level in range(6):
            nested = {f"wrapper_{level}": nested}

        with pytest.raises(ValidationError):
            StructuredExtractedPlaybookList.model_validate({"playbooks": [nested]})

    def test_incomplete_candidate_without_nested_match_reaches_validation(self):
        incomplete = _expert_candidate(notes=["no candidate here"])
        del incomplete["evidence"]

        with pytest.raises(ValidationError, match="evidence"):
            StructuredExtractedPlaybookList.model_validate({"playbooks": [incomplete]})

    def test_non_mapping_candidates_and_evidence_items_are_left_for_validation(self):
        with pytest.raises(ValidationError):
            StructuredExtractedPlaybookList.model_validate({"playbooks": ["text"]})
        with pytest.raises(ValidationError):
            StructuredExtractedPlaybookList.model_validate(
                {"playbooks": [_expert_candidate(evidence=["T2"])]}
            )

    def test_input_mapping_is_not_mutated(self):
        raw = {"playbooks": [{"candidate": _expert_candidate()}], "extra": 1}

        with pytest.raises(ValidationError):
            # ``extra`` is forbidden, but normalization must copy, not rewrite.
            StructuredExtractedPlaybookList.model_validate(raw)
        assert raw["playbooks"] == [{"candidate": _expert_candidate()}]


class TestReferencedExtractionNormalization:
    def test_non_mapping_input_passes_through_to_validation(self):
        with pytest.raises(ValidationError):
            StructuredReferencedExtractedPlaybookList.model_validate("nothing")

    def test_non_mapping_candidate_is_left_for_validation(self):
        with pytest.raises(ValidationError):
            StructuredReferencedExtractedPlaybookList.model_validate(
                {"playbooks": [42]}
            )

    def test_candidate_found_inside_list_wrapper(self):
        candidate = {
            "rationale": "The user corrected the format.",
            "evidence_kind": "correction",
            "trigger": "When the user asks for a summary",
            "content": "Use bullet points.",
            "evidence_refs": [{"Evidence Ref": "T3"}, "T4"],
        }

        output = StructuredReferencedExtractedPlaybookList.model_validate(
            {"playbooks": [{"options": ["skip", {"best": candidate}]}]}
        )

        (playbook,) = output.playbooks
        assert playbook.evidence_refs == ["T3", "T4"]

    def test_candidate_beyond_depth_limit_is_not_recovered(self):
        nested: object = {
            "rationale": "r",
            "evidence_kind": "correction",
            "trigger": "t",
            "content": "c",
            "evidence_refs": ["T1"],
        }
        for level in range(6):
            nested = [{f"wrapper_{level}": nested}]

        with pytest.raises(ValidationError):
            StructuredReferencedExtractedPlaybookList.model_validate(
                {"playbooks": [{"root": nested}]}
            )


class _VersionStub:
    def __init__(self, versions: dict[str, str | None]) -> None:
        self.versions = versions
        self.asked: list[str] = []

    def get_active_version(self, prompt_id: str) -> str | None:
        self.asked.append(prompt_id)
        return self.versions.get(prompt_id)


@pytest.mark.parametrize(
    ("expert", "prompt_id", "version", "expected"),
    [
        (False, "playbook_extraction_context", None, False),
        (False, "playbook_extraction_context", "4.6.x", False),
        (False, "playbook_extraction_context", "4.6", True),
        (False, "playbook_extraction_context", "4.5.9", False),
        (False, "playbook_extraction_context", "5", True),
        (True, "playbook_extraction_context_expert", "3.6.0", True),
        (True, "playbook_extraction_context_expert", "3.5", False),
    ],
)
def test_grounded_extraction_follows_the_selected_prompt_floor(
    expert, prompt_id, version, expected
):
    stub = _VersionStub({prompt_id: version})

    assert (
        uses_evidence_grounded_extraction(cast(PromptManager, stub), expert=expert)
        is expected
    )
    assert stub.asked == [prompt_id]


def test_aggregation_output_accepts_legacy_feedback_wrapper():
    output = PlaybookAggregationOutput.model_validate(
        {"feedback": {"trigger": "When asked twice", "content": "Answer once."}}
    )

    assert output.playbook is not None
    assert output.playbook.content == "Answer once."

    both = PlaybookAggregationOutput.model_validate(
        {"playbook": None, "feedback": {"content": "ignored"}}
    )
    assert both.playbook is None
