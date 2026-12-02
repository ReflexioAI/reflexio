"""Wire models for the local offline-tuner routes (``/api/offline_tuner/*``)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

#: The tuners a run can name.
OfflineTunerName = Literal["playbook", "profile"]


class OfflineTunerRunRequest(BaseModel):
    """Which tuner one run-now request starts."""

    model_config = ConfigDict(extra="forbid")

    tuner: OfflineTunerName


class OfflineTunerConfigRequest(BaseModel):
    """The one on/off switch shared by every offline tuner."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(strict=True)


class OfflineTunerConfigResponse(BaseModel):
    """The switch as saved."""

    enabled: bool


class OfflineTunerRunResponse(BaseModel):
    """Answer to ``POST /api/offline_tuner/run``.

    ``accepted`` (202) means the attempt's model calls are running in the
    background; it does not mean anything was tuned. For the playbook tuner
    the evidence is frozen first and the playbook and job are named; the
    profile tuner's turn re-checks every gate and takes the next waiting
    profile itself, so it names neither. ``queue_empty`` (200) means every
    eligible playbook or profile already had its turn today, so nothing
    started.
    """

    status: Literal["accepted", "queue_empty"]
    tuner: OfflineTunerName
    user_playbook_id: int | None = None
    job_id: int | None = None


class OfflineTunerRefusalDetail(BaseModel):
    """Why a tuner route refused. Extra keys carry structured context.

    ``code`` is one of ``offline_tuner_disabled``, ``attempt_already_running``,
    ``needs_embeddings``, ``tuner_not_composed``, ``evidence_not_eligible``,
    ``admission_timed_out``, ``learning_held``, ``daily_cap_reached``,
    ``rate_limit_paused``, ``codex_allowance_low`` or
    ``codex_allowance_unknown``; for a profile correction review,
    ``proposal_not_found`` (404), ``subject_erasing``, ``learning_held``, ``profile_work_busy``, ``proposal_closed`` or
    ``proposal_changed``.
    """

    model_config = ConfigDict(extra="allow")

    code: str
    message: str


class OfflineTunerRefusal(BaseModel):
    """409 body of a refused tuner request."""

    detail: OfflineTunerRefusalDetail


class OfflineTunerRunningAttempt(BaseModel):
    """An attempt holding a live lease right now."""

    job_id: int
    user_playbook_id: int
    started_at: int = Field(description="Unix seconds the attempt was frozen.")


class OfflineTunerTick(BaseModel):
    """One playbook's most recent turn on one UTC day."""

    user_playbook_id: int
    progress_day: str = Field(description="UTC day, YYYY-MM-DD.")
    outcome: str
    job_id: int | None = None
    attempted_at: int = Field(description="Unix seconds of the latest record.")


class PlaybookTunerStatus(BaseModel):
    """The playbook tuner's durable state."""

    running: OfflineTunerRunningAttempt | None = None
    remaining_today: int | None = Field(
        default=None,
        description=(
            "Playbooks still waiting for today's turn (bounded). Null when the "
            "queue could not be read, which is not the same as zero."
        ),
    )
    recent: list[OfflineTunerTick] = Field(default_factory=list)


class OfflineTunerStatusResponse(BaseModel):
    """Answer to ``GET /api/offline_tuner/status``."""

    enabled: bool
    playbook: PlaybookTunerStatus


class ProfileCorrectionCitation(BaseModel):
    """One user message a profile correction cites."""

    interaction_id: int
    request_id: str
    quote: str


class PendingProfileCorrection(BaseModel):
    """A provisional profile correction awaiting review."""

    proposal_id: str
    user_id: str
    profile_id: str = Field(description="The profile the correction replaces.")
    current_content: str
    proposed_content: str
    evidence: list[ProfileCorrectionCitation]
    served_model: str | None = None
    reserved_at: int = Field(description="Unix seconds the decision was reserved.")


class PendingProfileCorrectionPage(BaseModel):
    """Answer to ``GET /api/offline_tuner/profiles``.

    Pass ``next_cursor`` back as ``after`` for the next page; it is null once
    the scan reached the end. A page may hold fewer items than its limit
    while ``next_cursor`` is set.
    """

    items: list[PendingProfileCorrection]
    next_cursor: int | None = None


class ProfileCorrectionReviewRequest(BaseModel):
    """The owner of the proposal being confirmed or rejected."""

    model_config = ConfigDict(extra="forbid")

    #: Exactly as listed: an owner id is matched verbatim, never normalized.
    user_id: str = Field(min_length=1, pattern=r"\S")


class ProfileCorrectionReviewResponse(BaseModel):
    """Answer to a confirm or reject. ``profile_id`` names a confirmed successor."""

    status: Literal["confirmed", "rejected"]
    proposal_id: str
    profile_id: str | None = None
