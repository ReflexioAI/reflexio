"""Build one profile tuning input and its persisted identity from native rows.

Storage backends own the reads: which profile is visible, which interactions
are its anchors, and which fresh user messages were admitted since its last
modification. This module owns everything after those reads, so every backend
derives the same packet and the same ``packet_id`` from the same rows.

``packet_id`` is the SHA-256 of the canonical JSON of
``[VERSION, org_id, project_id, predecessor_version, evidence_rows]``. It holds
no wall-clock value, so one profile version with one evidence set is eligible
for at most one decision, across days. Backends persist it, so the row shape
below and the digest encoding are part of a stored identity.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

from reflexio.models.api_schema.domain.entities import UserProfile
from reflexio.server.services.offline_tuner.profile.method import (
    VERSION,
    ProfileTuningPacket,
    SourcePosition,
)
from reflexio.server.services.offline_tuner.profile.records import ProfileTuningInput
from reflexio.server.services.profile.lifecycle_deadlines import PAYLOAD_FIELDS


class ProfileTuningEvidenceRow(TypedDict):
    """One evidence row, in native order (receipt time, then ingestion order).

    The whole row, including ``provenance_sha256`` and ``fresh``, is hashed
    into ``packet_id``. A backend must return exactly these keys.
    """

    interaction_id: int
    request_id: str
    session_id: str | None
    role: str
    observed_at: int
    content: str
    provenance_sha256: str
    fresh: bool


EVIDENCE_ROW_KEYS = frozenset(ProfileTuningEvidenceRow.__annotations__)


def _digest(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def build_profile_tuning_input(
    *,
    org_id: str,
    project_id: str,
    user_id: str,
    native: Mapping[str, Any],
    predecessor_version: str,
    evidence_rows: Sequence[ProfileTuningEvidenceRow],
    now: int,
) -> ProfileTuningInput | None:
    """Return the decision input, or None when the rows cannot support one.

    Args:
        org_id: Organization that owns the profile.
        project_id: Project that owns the profile. Both IDs are part of the
            identity and must be nonempty; a backend without projects passes
            one stable named scope, never ``""``.
        user_id: Profile owner.
        native: The stored profile as JSON values; only ``PAYLOAD_FIELDS`` are
            kept. Its ``source_interaction_ids`` are the anchors.
        predecessor_version: ``profile_version`` of the stored profile row.
        evidence_rows: Anchor rows (``fresh`` false) and fresh rows (``fresh``
            true) in native order, already bounded by the backend.
        now: Observation cutoff in whole epoch seconds.

    Returns:
        None unless the profile has anchors, every anchor survives, and a fresh
        user message exists.

    Raises:
        ValueError: If a row does not have exactly the hashed row keys, or an
            interaction appears twice.
    """
    if any(set(row) != EVIDENCE_ROW_KEYS for row in evidence_rows):
        raise ValueError("Profile tuning evidence rows must have the hashed row keys")
    if len({row["interaction_id"] for row in evidence_rows}) != len(evidence_rows):
        raise ValueError("Profile tuning evidence repeats an interaction")
    # A detached canonical payload: equivalent rows hash alike, and derived
    # fields (embedding, expanded terms) are not profile content.
    payload = {key: native[key] for key in PAYLOAD_FIELDS if key in native}
    payload["source_interaction_ids"] = payload.get("source_interaction_ids") or []
    stored = UserProfile.model_validate(payload).model_dump(
        mode="json", include=set(PAYLOAD_FIELDS)
    )
    stored["source"] = stored["source"] or ""
    anchors = set(stored["source_interaction_ids"])
    # Native evidence is conversation text only. Roles are hashed lowercase,
    # the native projection (``lower(role)``). A dropped anchor makes the
    # profile ineligible below.
    evidence_rows = [
        {**row, "role": row["role"].lower()}
        for row in evidence_rows
        if row["content"].strip() and row["role"].lower() in {"user", "assistant"}
    ]
    # A correction must be judged against the profile's original evidence.
    if not anchors or not evidence_rows:
        return None
    root = next(
        (
            row
            for row in reversed(evidence_rows)
            if row["fresh"] and row["role"] == "user"
        ),
        None,
    )
    if (
        root is None
        or {row["interaction_id"] for row in evidence_rows if not row["fresh"]}
        != anchors
    ):
        return None
    # No wall-clock value in this identity. The same profile version and
    # evidence should be eligible for at most one decision across days.
    identity = _digest(
        [VERSION, org_id, project_id, predecessor_version, evidence_rows]
    )
    positions: list[SourcePosition] = []
    previous_window: tuple[str, str] | None = None
    evidence_requests = {}
    evidence = []
    for row in evidence_rows:
        evidence_id = f"e{len(evidence)}"
        request_id = row["request_id"]
        session_id = row["session_id"]
        # Empty session IDs carry no cross-request identity.
        window_key = ("session", session_id) if session_id else ("request", request_id)
        if window_key != previous_window:
            # Consecutive receipts from a session share a window. Returning
            # to an earlier session starts a new window in arrival order.
            positions.append(
                {
                    "window_id": f"window-{len(positions)}",
                    "index": len(positions),
                    "source_day": "unknown",
                }
            )
            previous_window = window_key
        evidence_requests[evidence_id] = request_id
        evidence.append(
            {
                "evidence_id": evidence_id,
                "interaction_id": row["interaction_id"],
                "text": row["content"],
                "observed_at": row["observed_at"],
                "source_path": f"interaction:{row['interaction_id']}",
                "role": row["role"],
                "source_window_id": positions[-1]["window_id"],
                "source_session_id": row["session_id"],
            }
        )
    packet = ProfileTuningPacket.model_validate(
        {
            "packet_id": identity,
            "family_id": "daily-profile-tuning",
            "track": "native",
            "owner_id": user_id,
            "org_id": org_id,
            "project_id": project_id,
            "cutoff": now,
            "profiles": [{"native": stored, "version": _digest(stored)}],
            "evidence": evidence,
        }
    )
    return ProfileTuningInput(
        packet,
        positions,
        predecessor_version,
        evidence_requests,
        {row["interaction_id"]: row["provenance_sha256"] for row in evidence_rows},
        root["request_id"],
    )
