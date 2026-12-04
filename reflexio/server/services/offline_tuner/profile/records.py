"""Values exchanged by the offline profile tuner and native storage.

``operation_id`` is ``uuid5(NAMESPACE_URL, "reflexio:profile-tuner:" + packet_id)``.
It keys the publication receipt, so the derivation is part of persisted identity.
"""

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from uuid import NAMESPACE_URL, UUID, uuid5

from reflexio.server.services.offline_tuner.profile.method import (
    ProfileTuningPacket,
    Repair,
    SourcePosition,
)

#: ``custom_features`` key that marks a profile search result as a pending,
#: unconfirmed correction served in place of its predecessor. Its value is
#: :func:`provisional_profile_marker`; a confirmed or canonical profile never
#: carries it.
PROVISIONAL_PROFILE_FEATURE = "_profile_tuning"


def provisional_profile_marker(proposal_id: str | UUID) -> dict[str, str]:
    """Return the marker value a provisional search result carries."""
    return {"status": "provisional", "proposal_id": str(proposal_id)}


def without_provisional_marker(features: dict | None) -> dict | None:
    """Return ``features`` as a stored profile may hold them: never marked.

    The marker describes one search response. A client that writes a served
    profile back must not make the stored row read as provisional.
    """
    if not features or PROVISIONAL_PROFILE_FEATURE not in features:
        return features
    return {
        key: value
        for key, value in features.items()
        if key != PROVISIONAL_PROFILE_FEATURE
    }


def profile_tuning_operation_id(packet_id: str) -> UUID:
    """Return the publication operation ID that one decision packet owns."""
    return uuid5(NAMESPACE_URL, "reflexio:profile-tuner:" + packet_id)


@dataclass(frozen=True)
class ProfileCorrectionEvidence:
    request_id: str
    interaction_id: int
    source_sha256: str
    quote: str


@dataclass(frozen=True)
class MultiSourceProfileCorrection:
    """One reviewed replacement with ordered evidence under an admitted root."""

    operation_id: UUID
    request_id: str
    predecessor_id: str
    predecessor_version: str
    evidence: tuple[ProfileCorrectionEvidence, ...] | list[ProfileCorrectionEvidence]
    content: str


@dataclass(frozen=True)
class ProfileTuningInput:
    packet: ProfileTuningPacket
    source_order: list[SourcePosition]
    predecessor_version: str
    evidence_requests: dict[str, str]
    evidence_guards: dict[int, str]
    root_request_id: str

    def bind_correction(self, decision: Repair) -> MultiSourceProfileCorrection:
        """Bind a validated correction to the native publisher without writes."""
        evidence = {item.evidence_id: item for item in self.packet.evidence}
        citations: list[ProfileCorrectionEvidence] = []
        for evidence_id in decision.evidence_ids:
            item = evidence[evidence_id]
            if (
                item.role != "user"
                or item.interaction_id is None
                or not item.text.strip()
            ):
                raise ValueError("Profile corrections require native user evidence")
            citations.append(
                ProfileCorrectionEvidence(
                    request_id=self.evidence_requests[evidence_id],
                    interaction_id=item.interaction_id,
                    source_sha256=sha256(item.text.encode()).hexdigest(),
                    quote=item.text,
                )
            )
        return MultiSourceProfileCorrection(
            operation_id=profile_tuning_operation_id(self.packet.packet_id),
            request_id=self.root_request_id,
            predecessor_id=self.packet.profiles[0].native["profile_id"],
            predecessor_version=self.predecessor_version,
            evidence=tuple(citations),
            content=decision.content,
        )


@dataclass(frozen=True)
class ProfileTuningTarget:
    user_id: str
    profile_id: str
    created_at: datetime


@dataclass(frozen=True)
class DailyProfileTuningProgress:
    after: ProfileTuningTarget | None = None
    complete: bool = False
    revision: int = 0


@dataclass(frozen=True)
class PendingProfileTuning:
    correction: MultiSourceProfileCorrection
    embedding: list[float]


class ProfileTuningDispatchUnavailableError(RuntimeError):
    """A committed tuner reservation can no longer authorize its body upload."""
