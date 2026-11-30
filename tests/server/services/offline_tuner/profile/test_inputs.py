"""Profile tuning input builder: eligibility and input handling."""

import copy

import pytest

from reflexio.models.api_schema.domain.entities import UserProfile
from reflexio.server.services.offline_tuner.profile.inputs import (
    build_profile_tuning_input,
)

from .test_identity_golden import NATIVE, NOW, PREDECESSOR_VERSION, ROWS, _selected


def _build(**overrides):
    arguments = {
        "org_id": "org-1",
        "project_id": "project-1",
        "user_id": "user-1",
        "native": NATIVE,
        "predecessor_version": PREDECESSOR_VERSION,
        "evidence_rows": ROWS,
        "now": NOW,
    }
    return build_profile_tuning_input(**(arguments | overrides))


def test_builder_does_not_mutate_its_inputs() -> None:
    native, rows = copy.deepcopy(NATIVE), copy.deepcopy(ROWS)

    _build(native=native, evidence_rows=rows)

    assert native == NATIVE
    assert rows == ROWS


def test_missing_anchor_yields_no_input() -> None:
    assert _build(evidence_rows=ROWS[1:]) is None


def test_extra_anchor_yields_no_input() -> None:
    native = {**NATIVE, "source_interaction_ids": [11, 12, 13]}

    assert _build(native=native) is None


def test_anchors_come_from_the_stored_profile() -> None:
    # Interaction 12 is an anchor; dropping its row cannot shrink the set.
    assert _build(evidence_rows=[ROWS[0], *ROWS[2:]]) is None


def test_repeated_interaction_is_rejected() -> None:
    with pytest.raises(ValueError, match="repeats an interaction"):
        _build(evidence_rows=[*ROWS, ROWS[-1]])


def test_no_fresh_user_message_yields_no_input() -> None:
    assert _build(evidence_rows=ROWS[:3]) is None


def test_empty_rows_yield_no_input() -> None:
    assert _build(evidence_rows=[]) is None


def test_whitespace_rows_are_dropped_before_identity() -> None:
    selected = _build()

    assert selected is not None
    assert [item.interaction_id for item in selected.packet.evidence] == [
        11,
        12,
        22,
        31,
    ]


def test_identity_binds_the_scope() -> None:
    first, second = _build(), _build(project_id="project-2")

    assert first is not None and second is not None
    assert first.packet.packet_id != second.packet.packet_id


def test_identity_ignores_the_observation_time() -> None:
    first, second = _build(), _build(now=NOW + 86_400)

    assert first is not None and second is not None
    assert first.packet.packet_id == second.packet.packet_id


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_rows_must_have_exactly_the_hashed_keys(change: str) -> None:
    row = dict(ROWS[0])
    if change == "missing":
        del row["provenance_sha256"]
    else:
        row["created_at"] = 0

    with pytest.raises(ValueError, match="hashed row keys"):
        _build(evidence_rows=[row, *ROWS[1:]])


def test_requests_without_a_session_open_separate_windows() -> None:
    later = {
        **ROWS[3],
        "interaction_id": 23,
        "request_id": "request-3",
        "content": "Still coffee",
    }
    selected = _build(evidence_rows=[*ROWS[:4], later])

    assert selected is not None
    assert [item.source_window_id for item in selected.packet.evidence] == [
        "window-0",
        "window-0",
        "window-1",
        "window-2",
    ]


def test_profile_without_anchors_yields_no_input() -> None:
    native = {**NATIVE, "source_interaction_ids": []}

    assert _build(native=native, evidence_rows=ROWS[2:]) is None


def test_omitted_source_matches_empty_source() -> None:
    native = {key: value for key, value in NATIVE.items() if key != "source"}
    selected, baseline = _build(native=native), _build()

    assert selected is not None and baseline is not None
    assert selected.packet == baseline.packet


def test_full_profile_dump_builds_the_recorded_packet() -> None:
    full = UserProfile.model_validate(NATIVE).model_dump(mode="json")
    full["embedding"] = [0.5, 0.25]
    selected = _build(native=full)

    assert selected is not None
    assert selected.packet.profiles[0].native == NATIVE
    assert selected.packet == _selected().packet


def test_roles_are_hashed_lowercase() -> None:
    rows = [{**row, "role": row["role"].capitalize()} for row in ROWS]
    selected = _build(evidence_rows=rows)

    assert selected is not None
    assert selected.packet == _selected().packet


def test_omitted_optional_fields_match_explicit_nulls() -> None:
    native = {key: value for key, value in NATIVE.items() if value is not None}
    selected = _build(native=native)

    assert selected is not None
    assert selected.packet == _selected().packet


def test_packet_is_detached_from_the_caller_payload() -> None:
    native = copy.deepcopy(NATIVE)
    selected = _build(native=native)
    native["tags"].append("later")

    assert selected is not None
    assert selected.packet == _selected().packet


def test_null_anchor_list_yields_no_input() -> None:
    native = {**NATIVE, "source_interaction_ids": None}

    assert _build(native=native, evidence_rows=[]) is None


@pytest.mark.parametrize("role", ["system", "tool"])
def test_non_conversation_anchor_makes_the_profile_ineligible(role: str) -> None:
    rows = [{**ROWS[0], "role": role}, *ROWS[1:]]

    assert _build(evidence_rows=rows) is None
