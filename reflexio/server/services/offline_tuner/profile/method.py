"""Build and validate the selected content-only profile tuner decision."""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

from reflexio.models.api_schema.domain.entities import UserProfile
from reflexio.models.api_schema.domain.enums import Status
from reflexio.server.services.offline_tuner.profile.prompt import PROMPT
from reflexio.server.services.profile import lifecycle

VERSION = "g1-content-same-claim-v1"
GATE_VERSION = "read-only-metadata-gate-v1"


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Evidence(_Strict):
    evidence_id: str = Field(min_length=1)
    interaction_id: int | None
    text: str = Field(min_length=1)
    observed_at: int | None
    source_path: str = Field(min_length=1)
    role: Literal[
        "user", "assistant", "system", "tool", "inherited_profile", "unknown"
    ] = "unknown"
    source_window_id: str | None = None
    source_session_id: str | None = None
    turn_index: int | None = Field(default=None, ge=0)


class StoredProfile(_Strict):
    native: dict[str, Any]
    version: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def check_version(self) -> "StoredProfile":
        fields = {k: v for k, v in self.native.items() if k != "embedding"}
        fields["source"] = fields.get("source") or ""
        if (
            not fields.get("profile_id")
            or not fields.get("user_id")
            or _digest(fields) != self.version
        ):
            raise ValueError("Stored profile must bind the version and owner")
        return self


class ProfileTuningPacket(_Strict):
    packet_id: str = Field(min_length=1)
    family_id: str = Field(min_length=1)
    track: Literal["synthetic", "longmemeval", "memora", "native"]
    owner_id: str = Field(min_length=1)
    org_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    cutoff: int = Field(ge=0)
    profiles: list[StoredProfile] = Field(min_length=1, max_length=1)
    evidence: list[Evidence] = Field(min_length=1)
    forget_profile_ids: list[str] = Field(default_factory=list, max_length=0)
    retain_until: dict[str, int] = Field(default_factory=dict, max_length=0)

    @model_validator(mode="after")
    def check_evidence(self) -> "ProfileTuningPacket":
        if self.profiles[0].native["user_id"] != self.owner_id:
            raise ValueError("Profile tuning requires one owner")
        if len({item.evidence_id for item in self.evidence}) != len(self.evidence):
            raise ValueError("Profile tuning requires distinct evidence IDs")
        if any(
            item.observed_at is not None and item.observed_at > self.cutoff
            for item in self.evidence
        ):
            raise ValueError("Evidence occurs after the profile tuning cutoff")
        return self


class Preserve(_Strict):
    action: Literal["preserve"]
    reason: str = Field(min_length=1, max_length=2000)


class Repair(_Strict):
    action: Literal["repair"]
    content: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1, max_length=2000)


class Decision(RootModel[Annotated[Preserve | Repair, Field(discriminator="action")]]):
    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        schema = super().model_json_schema(*args, **kwargs)
        for definition in schema["$defs"].values():
            properties = definition["properties"]
            definition["properties"] = {
                "reason": properties["reason"],
                **{key: value for key, value in properties.items() if key != "reason"},
            }
            definition["required"] = [
                "reason",
                *[key for key in definition["required"] if key != "reason"],
            ]
        return schema


class SourcePosition(TypedDict):
    window_id: str
    index: int
    source_day: str


@dataclass(frozen=True)
class PreparedDecision:
    gate: dict[str, Any]
    _request_json: str
    _evidence_ids: frozenset[str]

    @property
    def request(self) -> dict[str, Any]:
        return json.loads(self._request_json)

    def validate(self, raw: Any) -> Preserve | Repair:
        decision = Decision.model_validate(raw).root
        if isinstance(decision, Repair) and (
            len(decision.evidence_ids) != len(set(decision.evidence_ids))
            or not self._evidence_ids.issuperset(decision.evidence_ids)
        ):
            raise ValueError("Repair must cite unique supplied evidence IDs")
        return decision


def _attach_chronology(
    payload: dict[str, Any], source_order: list[SourcePosition]
) -> None:
    by_window = {position["window_id"]: position for position in source_order}
    if len(by_window) != len(source_order):
        raise ValueError("Source chronology contains duplicate session identities")
    indexes = [position["index"] for position in source_order]
    if indexes != sorted(set(indexes)):
        raise ValueError(
            "Source chronology must retain unique increasing session positions"
        )
    positioned: dict[str, SourcePosition] = {}
    for item in payload["evidence"]:
        position = by_window.get(item["source_window_id"])
        if position is not None:
            item["released_source_day"] = position["source_day"]
            item["source_session_position"] = position["index"]
            positioned[item["evidence_id"]] = position
    if positioned:
        final = max(positioned.values(), key=lambda item: item["index"])
        payload["assessment_checkpoint"] = {
            "released_source_day": final["source_day"],
            "source_session_position": final["index"],
        }
        payload["source_relations_to_checkpoint"] = {
            key: "earlier_session"
            if value["index"] < final["index"]
            else "final_session"
            for key, value in positioned.items()
        }


def prepare_decision_request(
    packet: ProfileTuningPacket,
    *,
    identity: str,
    observation_time: int,
    source_order: list[SourcePosition],
) -> PreparedDecision:
    """Build the gate result and exact request, with no database or model access."""
    packet = ProfileTuningPacket.model_validate(packet.model_dump(mode="json"))
    lifecycle.whole_epoch(observation_time)
    row = UserProfile.model_validate(packet.profiles[0].native)
    metadata = lifecycle.metadata(row)
    if (
        observation_time < packet.cutoff
        or row.status not in (None, Status.CURRENT)
        or row.expiration_timestamp < observation_time
        or metadata.get("explicit_forget_quote") is not None
        or (
            metadata["created_at"] is not None
            and metadata["created_at"] > packet.cutoff
        )
    ):
        raise ValueError("Profile tuning requires an eligible visible row")
    inherited = lifecycle.merge_features(
        [row], inherited_features=row.custom_features, existing_profiles=[row]
    )
    if lifecycle.expiration_for(inherited) != row.expiration_timestamp:
        raise ValueError("Profile permissions and stored visibility disagree")
    packet_digest = _digest(packet.model_dump(mode="json"))
    semantic_profile = {
        "content": row.content,
        "notes": row.notes,
        "tags": deepcopy(row.tags),
        "reader_angle": row.reader_angle,
        "custom_features": {
            key: deepcopy(value)
            for key, value in (row.custom_features or {}).items()
            if key != lifecycle.KEY
        },
    }
    gate = {
        "version": GATE_VERSION,
        "packet_sha256": packet_digest,
        "status": "eligible",
        "blocked_fields": [],
        "read_only_fields_present": [
            key
            for key in ("notes", "tags", "reader_angle", "custom_features")
            if semantic_profile[key]
        ],
        "semantic_permission": "actor_must_preserve_for_coupled_assertions_or_storage_operations",
    }
    payload = {
        "version": "g1-content-input-v1",
        "candidate": VERSION,
        "input_sha256": packet_digest,
        "editable_fields": ["content"],
        "semantic_profile": semantic_profile,
        "operational_context": {
            "lifecycle": deepcopy(metadata),
            "source_span": row.source_span,
            "cutoff": packet.cutoff,
            "observation_time": observation_time,
            "stored_expiration": row.expiration_timestamp,
        },
        "evidence": [item.model_dump(mode="json") for item in packet.evidence],
    }
    _attach_chronology(payload, source_order)
    return PreparedDecision(
        gate=gate,
        _request_json=json.dumps(
            {
                "identity": identity,
                "prompt": PROMPT,
                "payload": payload,
                "schema": Decision.model_json_schema(),
            },
            ensure_ascii=False,
        ),
        _evidence_ids=frozenset(item.evidence_id for item in packet.evidence),
    )
