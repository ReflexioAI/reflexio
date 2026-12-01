"""Wire models for the local offline-tuner routes (``/api/offline_tuner/*``)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

#: The tuners a run can name. ``profile`` joins when the profile tuner ships.
OfflineTunerName = Literal["playbook"]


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

    ``accepted`` (202) means the evidence is frozen and the attempt's model
    calls are running in the background; it does not mean anything was tuned.
    ``queue_empty`` (200) means every eligible playbook already had its turn
    today, so nothing started.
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
    ``codex_allowance_unknown``.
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
