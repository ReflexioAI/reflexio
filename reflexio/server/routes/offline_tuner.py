"""Local offline-tuner routes: run one tuner now, and read its status.

Mounted only by a local app (``create_app`` with no enterprise capabilities);
an enterprise deployment owns these paths with its own gate.

THE RUN ROUTE SPENDS MODEL CALLS. It is split where the work stops being cheap:
the gate, queue read, embedding probe and evidence freeze run inside the
request, so every refusal answers 409 with its own code; the analyst calls run
in a background task after the 202 is sent. Poll ``GET /status`` for the
outcome. The profile tuner's request answers the same refusals without writing
anything; its background turn re-checks every gate and takes the next waiting
profile itself.
"""

from __future__ import annotations

import logging
import time
from typing import Any, cast

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Response,
    status,
)

from reflexio.models.api_schema.offline_tuner_schema import (
    OfflineTunerConfigRequest,
    OfflineTunerConfigResponse,
    OfflineTunerRefusal,
    OfflineTunerRunningAttempt,
    OfflineTunerRunRequest,
    OfflineTunerRunResponse,
    OfflineTunerStatusResponse,
    OfflineTunerTick,
    PlaybookTunerStatus,
)
from reflexio.server.api_endpoints.request_context import RequestContext
from reflexio.server.auth import default_get_org_id
from reflexio.server.cache import reflexio_cache
from reflexio.server.middleware import backstop_for
from reflexio.server.services.local_offline_tuner import profile_step, runner
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/offline_tuner", tags=["offline_tuner"])

_RUN_PATH = "/api/offline_tuner/run"
#: Admission must finish well inside the request's HTTP timeout: a request the
#: timeout middleware abandons never sends its response, so its background half
#: would never run.
_ADMISSION_SHARE_OF_BACKSTOP = 0.5


def get_local_tuner_context(
    org_id: str = Depends(default_get_org_id),
) -> RequestContext:
    """The org's cached request context, shared with the rest of the app.

    Args:
        org_id (str): The org resolved by the auth seam.

    Returns:
        RequestContext: The cached context (storage, configurator, prompts).
    """
    return reflexio_cache.get_reflexio(org_id=org_id).request_context


def _refusal(exc: runner.LocalTunerRefusedError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={"code": exc.code, "message": str(exc), **exc.detail},
    )


def _finish_in_background(attempt: runner.LocalPlaybookAttempt) -> None:
    """Run the paid half; nothing above this frame can report a failure."""
    try:
        runner.finish_local_playbook_attempt(attempt)
    except Exception:  # noqa: BLE001 - the outcome is already recorded durably
        logger.exception(
            "event=local_offline_tuner_run_failed org=%s job_id=%s",
            attempt.org_id,
            attempt.job_id,
        )


def _profile_turn_in_background(context: RequestContext) -> None:
    """Take one profile turn as a run-now request: every gate but idle."""
    try:
        result = profile_step.run_local_profile_tuner_once(context, require_idle=False)
    except Exception:  # noqa: BLE001 - nothing above this frame can report it
        logger.exception("event=local_profile_tuner_run_failed org=%s", context.org_id)
        return
    logger.info(
        "event=local_profile_tuner_run org=%s outcome=%s refused=%s",
        context.org_id,
        result.outcome,
        result.refused,
    )


def _request_started() -> float:
    """When this request began being handled, for its admission deadline.

    Declared as the run route's first dependency so the deadline also covers
    resolving the org's context, which can be slow on a cold cache.
    """
    return time.monotonic()


@router.post(
    "/run",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=OfflineTunerRunResponse,
    response_model_exclude_none=True,
    responses={
        200: {
            "model": OfflineTunerRunResponse,
            "description": "queue_empty: every playbook had its turn today.",
        },
        409: {"model": OfflineTunerRefusal, "description": "Refused; nothing ran."},
    },
)
def run_offline_tuner(
    body: OfflineTunerRunRequest,
    response: Response,
    background_tasks: BackgroundTasks,
    started: float = Depends(_request_started),  # noqa: B008
    context: RequestContext = Depends(get_local_tuner_context),  # noqa: B008
) -> OfflineTunerRunResponse:
    """Start one tuner turn now and run its model calls in background.

    Args:
        body (OfflineTunerRunRequest): Which tuner to run.
        response (Response): Downgraded to 200 when the queue is empty.
        background_tasks (BackgroundTasks): Carries the paid half.
        started (float): ``time.monotonic()`` when handling began.
        context (RequestContext): The org's request context.

    Returns:
        OfflineTunerRunResponse: 202 ``accepted`` (with the playbook and job
        for the playbook tuner), or 200 ``queue_empty`` when every playbook or
        profile already had its turn today.

    Raises:
        HTTPException: 409 with ``code`` ``offline_tuner_disabled``,
            ``attempt_already_running``, ``needs_embeddings``,
            ``tuner_not_composed``, ``evidence_not_eligible``,
            ``admission_timed_out``, ``learning_held``, or a spending gate's
            ``daily_cap_reached``, ``rate_limit_paused``,
            ``codex_allowance_low`` or ``codex_allowance_unknown``.
    """
    deadline = started + _ADMISSION_SHARE_OF_BACKSTOP * backstop_for(_RUN_PATH, False)
    if body.tuner == "profile":
        try:
            waiting = profile_step.check_local_profile_turn(
                context, admission_deadline=deadline
            )
        except runner.LocalTunerRefusedError as exc:
            raise _refusal(exc) from exc
        if not waiting:
            response.status_code = status.HTTP_200_OK
            return OfflineTunerRunResponse(status="queue_empty", tuner=body.tuner)
        background_tasks.add_task(_profile_turn_in_background, context)
        return OfflineTunerRunResponse(status="accepted", tuner=body.tuner)
    try:
        start = runner.begin_local_playbook_attempt(
            context, admission_deadline=deadline
        )
    except runner.LocalTunerRefusedError as exc:
        raise _refusal(exc) from exc
    attempt = start.attempt
    if attempt is None:
        response.status_code = status.HTTP_200_OK
        return OfflineTunerRunResponse(status="queue_empty", tuner=body.tuner)
    background_tasks.add_task(_finish_in_background, attempt)
    return OfflineTunerRunResponse(
        status="accepted",
        tuner=body.tuner,
        user_playbook_id=attempt.playbook_id,
        job_id=attempt.job_id,
    )


def _tick(record: Any) -> OfflineTunerTick:
    return OfflineTunerTick(
        user_playbook_id=record.user_playbook_id,
        progress_day=record.progress_day,
        outcome=record.outcome,
        job_id=record.job_id,
        attempted_at=record.attempted_at,
    )


@router.get(
    "/status",
    response_model=OfflineTunerStatusResponse,
)
def get_offline_tuner_status(
    context: RequestContext = Depends(get_local_tuner_context),  # noqa: B008
) -> OfflineTunerStatusResponse:
    """Return the switch, any running attempt, today's queue and recent ticks.

    Args:
        context (RequestContext): The org's request context.

    Returns:
        OfflineTunerStatusResponse: The status read model.
    """
    read = runner.local_offline_tuner_status(context)
    running = read.running
    return OfflineTunerStatusResponse(
        enabled=read.enabled,
        playbook=PlaybookTunerStatus(
            running=(
                None
                if running is None
                else OfflineTunerRunningAttempt(
                    job_id=running.job_id,
                    user_playbook_id=running.user_playbook_id,
                    started_at=running.started_at,
                )
            ),
            remaining_today=read.remaining_today,
            recent=[_tick(record) for record in read.recent],
        ),
    )


@router.put(
    "/config",
    response_model=OfflineTunerConfigResponse,
    responses={409: {"model": OfflineTunerRefusal}},
)
def set_offline_tuner_switch(
    body: OfflineTunerConfigRequest,
    context: RequestContext = Depends(get_local_tuner_context),  # noqa: B008
) -> OfflineTunerConfigResponse:
    """Turn every offline tuner on or off.

    Turning it off also stops a run already in flight before its next model
    call, because each dispatch re-reads the saved switch.

    Args:
        body (OfflineTunerConfigRequest): The new switch value.
        context (RequestContext): The org's request context.

    Returns:
        OfflineTunerConfigResponse: The switch as saved.

    Raises:
        HTTPException: 409 ``tuner_not_composed`` when this app's configurator
            has no offline-tuner switch.
    """
    configurator = context.configurator
    setter = getattr(configurator, "set_offline_tuner_config", None)
    if not callable(setter):
        raise _refusal(runner.LocalTunerRefusedError("tuner_not_composed"))
    setter(OfflineTunerConfig(enabled=body.enabled))
    switch = cast(runner.OfflineTunerSwitchConfigurator, configurator)
    return OfflineTunerConfigResponse(
        enabled=switch.get_offline_tuner_config(read_saved=True).enabled
    )


__all__ = ["get_local_tuner_context", "router"]
