"""Content-only profile tuning method: request identity and decision validation."""

import hashlib
import json
from typing import Any

import pytest

from reflexio.models.api_schema.domain.entities import UserProfile
from reflexio.server.services.offline_tuner.profile.method import (
    GATE_VERSION,
    VERSION,
    Decision,
    ProfileTuningPacket,
    SourcePosition,
    prepare_decision_request,
)
from reflexio.server.services.offline_tuner.profile.prompt import PROMPT
from reflexio.server.services.profile import lifecycle

_SOURCE_ORDER: list[SourcePosition] = [
    {"window_id": "older-window", "index": 0, "source_day": "day-1"},
    {"window_id": "window", "index": 1, "source_day": "day-2"},
]


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _synthetic_packet() -> ProfileTuningPacket:
    native = UserProfile(
        profile_id="profile",
        user_id="owner",
        content="Old preference",
        notes="A supported note",
        source="",
        generated_from_request_id="source",
        last_modified_timestamp=80,
        custom_features=lifecycle.new_features(None, now=80, deadline=None),
    ).model_dump(mode="json", exclude={"embedding"})
    return ProfileTuningPacket.model_validate(
        {
            "packet_id": "packet",
            "family_id": "family",
            "track": "synthetic",
            "owner_id": "owner",
            "project_id": "project",
            "org_id": "org",
            "cutoff": 100,
            "profiles": [{"native": native, "version": _digest(native)}],
            "evidence": [
                {
                    "evidence_id": "earlier",
                    "interaction_id": 1,
                    "text": "Old preference",
                    "observed_at": 70,
                    "source_path": "old-message",
                    "source_window_id": "older-window",
                    "role": "user",
                },
                {
                    "evidence_id": "e1",
                    "interaction_id": 2,
                    "text": "New preference",
                    "observed_at": 90,
                    "source_path": "message",
                    "source_window_id": "window",
                    "role": "user",
                },
            ],
        }
    )


def test_request_identity_is_frozen():
    """Every value a persisted tuning decision is keyed by stays byte-identical.

    These were recorded from the method before it moved into this package;
    any change here invalidates stored requests and qualification replays,
    so a deliberate change must ship as a new ``VERSION``.
    """
    prepared = prepare_decision_request(
        _synthetic_packet(),
        identity="actor-packet",
        observation_time=101,
        source_order=_SOURCE_ORDER,
    )
    assert VERSION == "g1-content-same-claim-v1"
    assert GATE_VERSION == "read-only-metadata-gate-v1"
    assert (
        hashlib.sha256(PROMPT.encode()).hexdigest()
        == "cb8e1d899191d305106fba6d3e94c641b7aa5e77b7324c844acbd6f23943086a"
    )
    assert (
        _digest(Decision.model_json_schema())
        == "f5e81051775116fb2b36df7d794ae923b7e47d44c882cb4d053c640ab79e5d9c"
    )
    assert (
        _digest(prepared.request)
        == "72493fb2c5ca29e8e72a84aef4558dca5bff6bb18151d58f1d1c5e9a8f87d310"
    )
    # Key order is part of what a host sends; the sorted digest above cannot see it.
    assert (
        hashlib.sha256(
            json.dumps(prepared.request, ensure_ascii=False).encode()
        ).hexdigest()
        == "84a629537bde4d0cfa0563882a0773226b8c3439fb06b6d877d2cf26e1ac6dc9"
    )
    assert (
        _digest(prepared.gate)
        == "5e1803582304f605a25ebe6293a4e723187d22d9330e9243b14f9ac9d1a5ac6b"
    )
    assert prepared.request["prompt"] == PROMPT


def test_method_keeps_evidence_and_lifecycle_separate():
    packet = _synthetic_packet()
    prepared = prepare_decision_request(
        packet,
        identity="actor-packet",
        observation_time=101,
        source_order=_SOURCE_ORDER,
    )
    request = prepared.request
    assert prepared.gate["read_only_fields_present"] == ["notes"]
    assert request["payload"]["semantic_profile"]["custom_features"] == {}
    assert request["payload"]["assessment_checkpoint"]["source_session_position"] == 1
    assert request["payload"]["source_relations_to_checkpoint"] == {
        "earlier": "earlier_session",
        "e1": "final_session",
    }
    assert list(request["schema"]["$defs"]["Repair"]["properties"])[0] == "reason"
    answer = {
        "action": "repair",
        "content": "New preference",
        "evidence_ids": ["e1"],
        "reason": "The user gave a new preference",
    }
    assert prepared.validate(answer).model_dump() == answer
    packet.evidence.append(
        packet.evidence[0].model_copy(update={"evidence_id": "foreign-evidence"})
    )
    with pytest.raises(ValueError, match="unique supplied evidence"):
        prepared.validate({**answer, "evidence_ids": ["foreign-evidence"]})
    with pytest.raises(ValueError, match="unique supplied evidence"):
        prepared.validate({**answer, "evidence_ids": ["e1", "e1"]})
    with pytest.raises(ValueError, match="eligible visible row"):
        prepare_decision_request(
            _synthetic_packet(),
            identity="actor-packet",
            observation_time=packet.profiles[0].native["expiration_timestamp"] + 1,
            source_order=[],
        )
