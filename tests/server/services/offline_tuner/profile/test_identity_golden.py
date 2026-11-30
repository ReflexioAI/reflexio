"""Persisted profile tuner identities stay byte-identical to their recorded values.

Every expected value below was recorded by running the pre-move implementation
on the same synthetic rows. A backend persists these values, so any change here
orphans stored reservations, receipts and erasure prefixes.
"""

import json
from dataclasses import asdict
from hashlib import sha256
from uuid import UUID

from reflexio.server.services.offline_tuner.profile.inputs import (
    ProfileTuningEvidenceRow,
    build_profile_tuning_input,
)
from reflexio.server.services.offline_tuner.profile.method import Repair
from reflexio.server.services.offline_tuner.profile.receipt import (
    profile_correction_input_digests,
    profile_repair_receipt_prefix,
)
from reflexio.server.services.offline_tuner.profile.records import (
    MultiSourceProfileCorrection,
    profile_tuning_operation_id,
)
from reflexio.server.services.profile.lifecycle_deadlines import profile_version

NATIVE = {
    "profile_id": "profile-1",
    "user_id": "user-1",
    "content": "Prefers tea over coffee",
    "last_modified_timestamp": 1_700_000_000,
    "generated_from_request_id": "request-0",
    "profile_time_to_live": "infinity",
    "expiration_timestamp": 4_102_444_800,
    "custom_features": {},
    "source": "",
    "status": None,
    "extractor_names": ["default"],
    "tags": ["drink"],
    "source_interaction_ids": [11, 12],
    "source_span": "I like tea",
    "notes": None,
    "reader_angle": None,
    "merged_into": None,
    "superseded_by": None,
}
ROWS: list[ProfileTuningEvidenceRow] = [
    {
        "interaction_id": 11,
        "request_id": "request-0",
        "session_id": "session-a",
        "role": "user",
        "observed_at": 1_699_999_000,
        "content": "I like tea",
        "provenance_sha256": "a" * 64,
        "fresh": False,
    },
    {
        "interaction_id": 12,
        "request_id": "request-0",
        "session_id": "session-a",
        "role": "assistant",
        "observed_at": 1_699_999_000,
        "content": "Noted.",
        "provenance_sha256": "b" * 64,
        "fresh": False,
    },
    {
        "interaction_id": 21,
        "request_id": "request-1",
        "session_id": "",
        "role": "assistant",
        "observed_at": 1_700_000_100,
        "content": " ",
        "provenance_sha256": "c" * 64,
        "fresh": True,
    },
    {
        "interaction_id": 22,
        "request_id": "request-1",
        "session_id": "",
        "role": "user",
        "observed_at": 1_700_000_100,
        "content": "Actually I switched to coffee ☕",
        "provenance_sha256": "d" * 64,
        "fresh": True,
    },
    {
        "interaction_id": 31,
        "request_id": "request-2",
        "session_id": "session-a",
        "role": "user",
        "observed_at": 1_700_000_200,
        "content": "Coffee every morning now",
        "provenance_sha256": "e" * 64,
        "fresh": True,
    },
]
NOW = 1_700_000_500

PREDECESSOR_VERSION = "d0d7faa27af5237236825011b8110399933b22a0b15562d9ad542ce92bb5ce1a"
PACKET_ID = "c56e4d4bb8afbc504e78fa4c606b3c715c80a0830598847f7e2c7375667a453b"
PACKET_SHA256 = "265222abe4ad48cf3a57024a5ff3f16fbcd6f6879b662690a3099804ce890ee9"
OPERATION_ID = UUID("edc8dcbf-edb0-5f6a-92a2-a9115132ba0f")
RECEIPT_PREFIX = (
    "profile-correction-v1:"
    "c1892bf5caa18a7280f28e54a54bb014cf0e53db9d46cf359ff920aba3f02dda:"
)
MULTI_DIGESTS = ("8a34b056296923892abe63522eaf16fd1693cb9b3a939a776157d17ffc7769de",)
SINGLE_DIGESTS = (
    "22fb73929349d8cbb77f346bb8ff4287e6889ae2f374f6ab1c23e9e8280dad3d",
    # Legacy single-quote receipt format.
    "c82a0edfecefa46c13729ee2e09c9bb09090275d8e5bfdc0bab45fc1accdb428",
)


def _selected():
    selected = build_profile_tuning_input(
        org_id="org-1",
        project_id="project-1",
        user_id="user-1",
        native=NATIVE,
        predecessor_version=PREDECESSOR_VERSION,
        anchors={11, 12},
        evidence_rows=ROWS,
        now=NOW,
    )
    assert selected is not None
    return selected


def _repair(*evidence_ids: str) -> MultiSourceProfileCorrection:
    return _selected().bind_correction(
        Repair(
            action="repair",
            content="Prefers coffee",
            evidence_ids=list(evidence_ids),
            reason="r",
        )
    )


def test_predecessor_version_matches_recorded_value() -> None:
    assert profile_version(dict(NATIVE)) == PREDECESSOR_VERSION


def test_packet_id_and_packet_match_recorded_values() -> None:
    selected = _selected()
    packet = selected.packet.model_dump(mode="json")
    encoded = json.dumps(packet, sort_keys=True, ensure_ascii=False).encode()

    assert selected.packet.packet_id == PACKET_ID
    assert sha256(encoded).hexdigest() == PACKET_SHA256
    assert selected.source_order == [
        {"window_id": f"window-{index}", "index": index, "source_day": "unknown"}
        for index in range(3)
    ]
    assert selected.evidence_requests == {
        "e0": "request-0",
        "e1": "request-0",
        "e2": "request-1",
        "e3": "request-2",
    }
    assert selected.evidence_guards == {
        11: "a" * 64,
        12: "b" * 64,
        22: "d" * 64,
        31: "e" * 64,
    }
    assert selected.root_request_id == "request-2"
    assert selected.predecessor_version == PREDECESSOR_VERSION


def test_operation_id_matches_recorded_value() -> None:
    assert profile_tuning_operation_id(PACKET_ID) == OPERATION_ID
    assert _repair("e2", "e3").operation_id == OPERATION_ID


def test_bound_correction_matches_recorded_value() -> None:
    assert json.loads(json.dumps(asdict(_repair("e2", "e3")), default=str)) == {
        "operation_id": str(OPERATION_ID),
        "request_id": "request-2",
        "predecessor_id": "profile-1",
        "predecessor_version": PREDECESSOR_VERSION,
        "evidence": [
            {
                "request_id": "request-1",
                "interaction_id": 22,
                "source_sha256": "d130d941c22819a3d3e48264d5d6122955171be0b96aed60ff3ddfb081bad78a",
                "quote": "Actually I switched to coffee ☕",
            },
            {
                "request_id": "request-2",
                "interaction_id": 31,
                "source_sha256": "61eca556d3d3b6098d11512ceb6bb02199ba21d1bbd824f22468a5ff8db91b84",
                "quote": "Coffee every morning now",
            },
        ],
        "content": "Prefers coffee",
    }


def test_receipt_prefix_matches_recorded_value() -> None:
    assert profile_repair_receipt_prefix("subject-ref-1") == RECEIPT_PREFIX


def test_input_digests_match_recorded_values() -> None:
    multi = _repair("e2", "e3")
    single = _repair("e3")

    assert profile_correction_input_digests(multi, tuple(multi.evidence)) == (
        MULTI_DIGESTS
    )
    # One citation of the root request also accepts the legacy digest.
    assert profile_correction_input_digests(single, tuple(single.evidence)) == (
        SINGLE_DIGESTS
    )
