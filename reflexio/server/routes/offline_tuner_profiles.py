"""Local review of provisional profile tuner corrections.

List the pending corrections, then confirm one (it becomes the profile's
canonical successor) or reject one (it stops serving and the same evidence is
never proposed again). Both actions are idempotent. Mounted only by a local
app (``create_app`` with no enterprise capabilities), like the other local
offline-tuner routes; semantics live in
:mod:`reflexio.server.services.offline_tuner.profile.publish`.
"""

from __future__ import annotations

from typing import cast
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status

from reflexio.models.api_schema.offline_tuner_schema import (
    OfflineTunerRefusal,
    PendingProfileCorrection,
    PendingProfileCorrectionPage,
    ProfileCorrectionCitation,
    ProfileCorrectionReviewRequest,
    ProfileCorrectionReviewResponse,
)
from reflexio.server.api_endpoints.request_context import RequestContext
from reflexio.server.routes.offline_tuner import get_local_tuner_context
from reflexio.server.services.offline_tuner.profile.dispatch import (
    OfflineTunerSwitch,
)
from reflexio.server.services.offline_tuner.profile.publish import (
    ProfileTuningPublisherStorage,
    ProfileTuningReview,
    confirm_profile_tuning,
    reject_profile_tuning,
)

router = APIRouter(prefix="/api/offline_tuner/profiles", tags=["offline_tuner"])

#: The largest page a listing returns.
MAX_PAGE = 100
#: The largest cursor SQLite can bind (a signed 64-bit integer).
MAX_CURSOR = 2**63 - 1

_REVIEW_RESPONSES: dict[int | str, dict] = {
    404: {"model": OfflineTunerRefusal, "description": "No such proposal."},
    409: {"model": OfflineTunerRefusal, "description": "Refused; nothing changed."},
}


def _refused(code: int, reason: str, message: str) -> HTTPException:
    return HTTPException(status_code=code, detail={"code": reason, "message": message})


def _tuner_storage(context: RequestContext) -> ProfileTuningPublisherStorage:
    storage = context.storage
    if storage is None or not callable(
        getattr(storage, "get_profile_tuning_status", None)
    ):
        raise _refused(
            status.HTTP_409_CONFLICT,
            "tuner_not_composed",
            "This storage does not hold profile tuner corrections",
        )
    return cast(ProfileTuningPublisherStorage, storage)


def _tuner_switch(context: RequestContext) -> OfflineTunerSwitch:
    configurator = context.configurator
    if not callable(getattr(configurator, "get_offline_tuner_config", None)):
        raise _refused(
            status.HTTP_409_CONFLICT,
            "tuner_not_composed",
            "This app's configurator has no offline-tuner switch",
        )
    return cast(OfflineTunerSwitch, configurator)


def _answer(
    review: ProfileTuningReview, proposal_id: UUID
) -> ProfileCorrectionReviewResponse:
    if review.outcome == "not_found":
        raise _refused(
            status.HTTP_404_NOT_FOUND,
            "proposal_not_found",
            "The user has no profile correction with this id",
        )
    if review.outcome == "conflict":
        raise _refused(
            status.HTTP_409_CONFLICT,
            review.conflict or "proposal_changed",
            "The profile correction can no longer be settled this way",
        )
    return ProfileCorrectionReviewResponse(
        status=review.outcome,
        proposal_id=str(proposal_id),
        profile_id=review.profile_id,
    )


@router.get(
    "",
    response_model=PendingProfileCorrectionPage,
    responses={409: _REVIEW_RESPONSES[409]},
)
def list_pending_profile_corrections(
    after: int = Query(default=0, ge=0, le=MAX_CURSOR),
    limit: int = Query(default=20, ge=1, le=MAX_PAGE),
    context: RequestContext = Depends(get_local_tuner_context),  # noqa: B008
) -> PendingProfileCorrectionPage:
    """Return one page of pending corrections, oldest first.

    Args:
        after (int): The previous page's ``next_cursor``; 0 starts the scan.
        limit (int): Most proposals the page scans.
        context (RequestContext): The org's request context.

    Returns:
        PendingProfileCorrectionPage: The page and its continuation cursor.

    Raises:
        HTTPException: 409 ``tuner_not_composed`` when this storage holds no
            profile tuner corrections.
    """
    page = _tuner_storage(context).page_pending_profile_tunings(
        after=after, limit=limit
    )
    return PendingProfileCorrectionPage(
        items=[
            PendingProfileCorrection(
                proposal_id=str(item.proposal.correction.operation_id),
                user_id=item.user_id,
                profile_id=item.proposal.correction.predecessor_id,
                current_content=item.predecessor_content,
                proposed_content=item.proposal.correction.content,
                evidence=[
                    ProfileCorrectionCitation(
                        interaction_id=cited.interaction_id,
                        request_id=cited.request_id,
                        quote=cited.quote,
                    )
                    for cited in item.proposal.correction.evidence
                ],
                served_model=item.served_model,
                reserved_at=int(item.reserved_at.timestamp()),
            )
            for item in page.items
        ],
        next_cursor=page.next_cursor,
    )


@router.post(
    "/{proposal_id}/confirm",
    response_model=ProfileCorrectionReviewResponse,
    response_model_exclude_none=True,
    responses=_REVIEW_RESPONSES,
)
def confirm_profile_correction(
    proposal_id: UUID,
    body: ProfileCorrectionReviewRequest,
    context: RequestContext = Depends(get_local_tuner_context),  # noqa: B008
) -> ProfileCorrectionReviewResponse:
    """Make a pending correction the profile's canonical successor.

    Repeating it returns the same successor.

    Args:
        proposal_id (UUID): The correction's id.
        body (ProfileCorrectionReviewRequest): The proposal's owner.
        context (RequestContext): The org's request context.

    Returns:
        ProfileCorrectionReviewResponse: ``confirmed`` and the successor id.

    Raises:
        HTTPException: 404 ``proposal_not_found``; 409 ``tuner_not_composed``,
            ``offline_tuner_disabled``, ``learning_held``, ``profile_work_busy``,
            ``subject_erasing``,
            ``proposal_closed`` or ``proposal_changed``.
    """
    review = confirm_profile_tuning(
        _tuner_storage(context),
        user_id=body.user_id,
        proposal_id=proposal_id,
        configurator=_tuner_switch(context),
    )
    return _answer(review, proposal_id)


@router.post(
    "/{proposal_id}/reject",
    response_model=ProfileCorrectionReviewResponse,
    response_model_exclude_none=True,
    responses=_REVIEW_RESPONSES,
)
def reject_profile_correction(
    proposal_id: UUID,
    body: ProfileCorrectionReviewRequest,
    context: RequestContext = Depends(get_local_tuner_context),  # noqa: B008
) -> ProfileCorrectionReviewResponse:
    """Stop serving a pending correction and never propose it again.

    Args:
        proposal_id (UUID): The correction's id.
        body (ProfileCorrectionReviewRequest): The proposal's owner.
        context (RequestContext): The org's request context.

    Returns:
        ProfileCorrectionReviewResponse: ``rejected``, also when it already was.

    Raises:
        HTTPException: 404 ``proposal_not_found``; 409 ``tuner_not_composed``,
            ``profile_work_busy``, ``subject_erasing``, ``proposal_closed`` or
            ``proposal_changed``.
    """
    review = reject_profile_tuning(
        _tuner_storage(context), user_id=body.user_id, proposal_id=proposal_id
    )
    return _answer(review, proposal_id)


__all__ = ["MAX_PAGE", "router"]
