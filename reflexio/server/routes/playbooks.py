"""Playbook route handlers (extracted from api.py, Tier3 A2)."""

import asyncio
import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, Self
from uuid import uuid4

if TYPE_CHECKING:
    pass

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Request,
)
from pydantic import ValidationError
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from reflexio.models.api_schema.aggregation_operations import (
    AggregationOperationConflictError,
    PlaybookAggregationOperation,
    SubmitPlaybookAggregationRequest,
)
from reflexio.models.api_schema.retriever_schema import (
    GetAgentPlaybooksRequest,
    GetAgentPlaybooksViewResponse,
    GetPlaybookApplicationStatsRequest,
    GetPlaybookApplicationStatsResponse,
    GetUserPlaybooksRequest,
    GetUserPlaybooksViewResponse,
    UpdateAgentPlaybookRequest,
    UpdateAgentPlaybookResponse,
    UpdatePlaybookStatusRequest,
    UpdatePlaybookStatusResponse,
    UpdateUserPlaybookRequest,
    UpdateUserPlaybookResponse,
)
from reflexio.models.api_schema.service_schemas import (
    AddAgentPlaybookRequest,
    AddAgentPlaybookResponse,
    AddUserPlaybookRequest,
    AddUserPlaybookResponse,
    BulkDeleteResponse,
    DeleteAgentPlaybookRequest,
    DeleteAgentPlaybookResponse,
    DeleteAgentPlaybooksByIdsRequest,
    DeleteUserPlaybookRequest,
    DeleteUserPlaybookResponse,
    DeleteUserPlaybooksByIdsRequest,
    DowngradeUserPlaybooksRequest,
    DowngradeUserPlaybooksResponse,
    ManualPlaybookGenerationRequest,
    ManualPlaybookGenerationResponse,
    PlaybookAggregationChangeLogResponse,
    RerunPlaybookGenerationRequest,
    RerunPlaybookGenerationResponse,
    ReviewUserPlaybooksRequest,
    ReviewUserPlaybooksResponse,
    RunPlaybookAggregationRequest,
    RunPlaybookAggregationResponse,
    UpgradeUserPlaybooksRequest,
    UpgradeUserPlaybooksResponse,
)
from reflexio.models.api_schema.ui.converters import (
    to_agent_playbook_view,
    to_user_playbook_view,
)
from reflexio.server.api_endpoints import (
    publisher_api,
)
from reflexio.server.api_endpoints.request_context import RequestContext
from reflexio.server.auth import (
    default_billing_gate,
    default_get_caller_type,
    default_get_org_id,
)
from reflexio.server.cache import reflexio_cache
from reflexio.server.offloop_body import off_loop_body
from reflexio.server.operation_limiter import (
    limiter_http_exception,
    try_aggregation_capacity,
)
from reflexio.server.rate_limit import limiter
from reflexio.server.services.operation_state_utils import OperationStateManager
from reflexio.server.services.playbook.aggregation_scheduler import (
    ensure_local_playbook_aggregation_scheduler,
)
from reflexio.server.services.playbook.review_service import new_review_run_id
from reflexio.server.services.search_metering_worker import enqueue_search_metering
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.storage.storage_base import BaseStorage

logger = logging.getLogger(__name__)
router = APIRouter()
_AGGREGATION_RECEIPT_POLL_SECONDS = 3


class _AdmittedReviewResponse(JSONResponse):
    """Own a review permit through response delivery and physical execution."""

    @classmethod
    async def create(
        cls, reflexio: Any, org_id: str, payload: ReviewUserPlaybooksRequest
    ) -> Self:
        construction_lock = threading.Lock()
        abandoned = False
        pending_response: Self | None = None

        def construct() -> Self:
            nonlocal pending_response
            response = cls(reflexio, org_id, payload)
            with construction_lock:
                was_abandoned = abandoned
                if not was_abandoned:
                    pending_response = response
            if was_abandoned:
                response._release("response")
            return response

        try:
            response = await run_in_threadpool(construct)
        except BaseException:
            # The constructor may still be running in its physical thread.
            # Either reclaim its published result or let that thread release
            # the reservation when it finishes constructing an abandoned one.
            with construction_lock:
                abandoned = True
                response = pending_response
                pending_response = None
            if response is not None:
                response._release("response")
            raise
        with construction_lock:
            pending_response = None
        return response

    def __init__(
        self, reflexio: Any, org_id: str, payload: ReviewUserPlaybooksRequest
    ) -> None:
        self._capacity = try_aggregation_capacity(org_id)
        if not self._capacity.__enter__():
            self._capacity.__exit__(None, None, None)
            raise limiter_http_exception("aggregation")
        self._owner = "response"
        self._owner_lock = threading.Lock()
        try:
            run_id = new_review_run_id()
            content = ReviewUserPlaybooksResponse(
                success=True,
                report_only=False,
                run_id=run_id,
                msg="User playbook review started",
            ).model_dump(mode="json", exclude_none=True)
            super().__init__(
                content,
                background=BackgroundTask(self._run, reflexio, org_id, payload, run_id),
            )
        except BaseException:
            self._release("response")
            raise

    def _release(self, owner: str) -> None:
        with self._owner_lock:
            if self._owner != owner:
                return
            self._owner = "closed"
        self._capacity.__exit__(None, None, None)

    def _run(
        self,
        reflexio: Any,
        org_id: str,
        payload: ReviewUserPlaybooksRequest,
        run_id: str,
    ) -> None:
        with self._owner_lock:
            if self._owner != "response":
                return
            self._owner = "worker"
        try:
            reflexio.review_user_playbooks(payload, run_id=run_id)
        except Exception:
            logger.exception(
                "event=review_user_playbooks_background_failed org_id=%s run_id=%s",
                org_id,
                run_id,
            )
        finally:
            self._release("worker")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # A cancelled await does not prove its physical thread has stopped.
            # Once execution starts, only that worker may release the permit.
            self._release("response")


@router.post(
    "/api/review_user_playbooks",
    response_model=ReviewUserPlaybooksResponse,
    response_model_exclude_none=True,
)
@limiter.limit("5/minute")
async def review_user_playbooks_endpoint(
    request: Request,
    payload: ReviewUserPlaybooksRequest,
    org_id: str = Depends(default_get_org_id),
) -> ReviewUserPlaybooksResponse | _AdmittedReviewResponse:
    """Re-review a bounded creation-time window of current user playbooks.

    Report mode answers inline because its report exists only in the response.
    Apply mode issues one LLM call and one transaction per selected playbook, so
    it runs in the background to avoid a proxy timeout that would strand the
    client with committed writes and no response; each applied decision is
    recorded on the replacement's lineage under the returned ``run_id``.
    """
    reflexio = await run_in_threadpool(reflexio_cache.get_reflexio, org_id=org_id)
    if payload.report_only:
        return await run_in_threadpool(
            _run_inline_aggregation,
            org_id,
            lambda: reflexio.review_user_playbooks(payload),
        )

    return await _AdmittedReviewResponse.create(reflexio, org_id, payload)


@router.post(
    "/api/add_user_playbook",
    response_model=AddUserPlaybookResponse,
    response_model_exclude_none=True,
)
@limiter.limit("60/minute")  # Rate limit for write operations
def add_user_playbook_endpoint(
    request: Request,
    org_id: str = Depends(default_get_org_id),
    payload: AddUserPlaybookRequest = off_loop_body(AddUserPlaybookRequest),
) -> AddUserPlaybookResponse:
    """Add user playbook directly to storage.

    Args:
        request (Request): The HTTP request object (for rate limiting)
        payload (AddUserPlaybookRequest): The request containing user playbooks
        org_id (str): Organization ID

    Returns:
        AddUserPlaybookResponse: Response containing success status, message, and added count
    """
    return publisher_api.add_user_playbook(org_id=org_id, request=payload)


@router.post(
    "/api/add_agent_playbook",
    response_model=AddAgentPlaybookResponse,
    response_model_exclude_none=True,
)
@limiter.limit("60/minute")  # Rate limit for write operations
def add_agent_playbook_endpoint(
    request: Request,
    org_id: str = Depends(default_get_org_id),
    payload: AddAgentPlaybookRequest = off_loop_body(AddAgentPlaybookRequest),
) -> AddAgentPlaybookResponse:
    """Add agent playbook directly to storage.

    Args:
        request (Request): The HTTP request object (for rate limiting)
        payload (AddAgentPlaybookRequest): The request containing agent playbooks
        org_id (str): Organization ID

    Returns:
        AddAgentPlaybookResponse: Response containing success status, message, and added count
    """
    return publisher_api.add_agent_playbook(org_id=org_id, request=payload)


@router.get(
    "/api/playbook_aggregation_change_logs",
    response_model=PlaybookAggregationChangeLogResponse,
)
def get_playbook_aggregation_change_logs(
    playbook_name: str,
    agent_version: str,
    org_id: str = Depends(default_get_org_id),
) -> PlaybookAggregationChangeLogResponse:
    return reflexio_cache.get_reflexio(
        org_id=org_id
    ).get_playbook_aggregation_change_logs(
        playbook_name=playbook_name,
        agent_version=agent_version,
    )


@router.delete(
    "/api/delete_agent_playbook",
    response_model=DeleteAgentPlaybookResponse,
    response_model_exclude_none=True,
)
def delete_agent_playbook(
    request: DeleteAgentPlaybookRequest,
    org_id: str = Depends(default_get_org_id),
) -> DeleteAgentPlaybookResponse:
    return publisher_api.delete_agent_playbook(org_id=org_id, request=request)


@router.delete(
    "/api/delete_user_playbook",
    response_model=DeleteUserPlaybookResponse,
    response_model_exclude_none=True,
)
def delete_user_playbook(
    request: DeleteUserPlaybookRequest,
    org_id: str = Depends(default_get_org_id),
) -> DeleteUserPlaybookResponse:
    return publisher_api.delete_user_playbook(org_id=org_id, request=request)


@router.delete(
    "/api/delete_agent_playbooks_by_ids",
    response_model=BulkDeleteResponse,
    response_model_exclude_none=True,
)
def delete_agent_playbooks_by_ids(
    request: DeleteAgentPlaybooksByIdsRequest,
    org_id: str = Depends(default_get_org_id),
) -> BulkDeleteResponse:
    """Delete multiple agent playbooks by their IDs.

    Args:
        request (DeleteAgentPlaybooksByIdsRequest): Request containing list of agent playbook IDs to delete
        org_id (str): Organization ID

    Returns:
        BulkDeleteResponse: Response containing success status and deleted count
    """
    return publisher_api.delete_agent_playbooks_by_ids_bulk(
        org_id=org_id, request=request
    )


@router.delete(
    "/api/delete_user_playbooks_by_ids",
    response_model=BulkDeleteResponse,
    response_model_exclude_none=True,
)
def delete_user_playbooks_by_ids(
    request: DeleteUserPlaybooksByIdsRequest,
    org_id: str = Depends(default_get_org_id),
) -> BulkDeleteResponse:
    """Delete multiple user playbooks by their IDs.

    Args:
        request (DeleteUserPlaybooksByIdsRequest): Request containing list of user playbook IDs to delete
        org_id (str): Organization ID

    Returns:
        BulkDeleteResponse: Response containing success status and deleted count
    """
    return publisher_api.delete_user_playbooks_by_ids_bulk(
        org_id=org_id, request=request
    )


@router.delete(
    "/api/delete_all_playbooks",
    response_model=BulkDeleteResponse,
    response_model_exclude_none=True,
)
@limiter.limit("10/minute")
def delete_all_playbooks(
    request: Request,
    org_id: str = Depends(default_get_org_id),
) -> BulkDeleteResponse:
    """Delete all playbooks (both user and agent).

    Args:
        org_id (str): Organization ID

    Returns:
        BulkDeleteResponse: Response containing success status and deleted count
    """
    return publisher_api.delete_all_playbooks_bulk(org_id=org_id)


@router.delete(
    "/api/delete_all_user_playbooks",
    response_model=BulkDeleteResponse,
    response_model_exclude_none=True,
)
@limiter.limit("10/minute")
def delete_all_user_playbooks(
    request: Request,
    org_id: str = Depends(default_get_org_id),
) -> BulkDeleteResponse:
    """Delete all user playbooks (user only, not agent).

    Args:
        org_id (str): Organization ID

    Returns:
        BulkDeleteResponse: Response containing success status and deleted count
    """
    return publisher_api.delete_all_user_playbooks_bulk(org_id=org_id)


@router.delete(
    "/api/delete_all_agent_playbooks",
    response_model=BulkDeleteResponse,
    response_model_exclude_none=True,
)
@limiter.limit("10/minute")
def delete_all_agent_playbooks(
    request: Request,
    org_id: str = Depends(default_get_org_id),
) -> BulkDeleteResponse:
    """Delete all agent playbooks (agent only, not user).

    Args:
        org_id (str): Organization ID

    Returns:
        BulkDeleteResponse: Response containing success status and deleted count
    """
    return publisher_api.delete_all_agent_playbooks_bulk(org_id=org_id)


@router.post(
    "/api/run_playbook_aggregation",
    response_model=RunPlaybookAggregationResponse,
    response_model_exclude_none=True,
)
@limiter.limit("10/minute")  # Strict limit for expensive operations
async def run_playbook_aggregation(
    request: Request,
    payload: RunPlaybookAggregationRequest,
    org_id: str = Depends(default_get_org_id),
) -> RunPlaybookAggregationResponse:
    admission = await run_in_threadpool(_begin_blocking_aggregation, org_id, payload)
    if admission is None:
        return await run_in_threadpool(
            _run_inline_aggregation,
            org_id,
            lambda: publisher_api.run_playbook_aggregation(
                org_id=org_id, request=payload
            ),
        )
    if isinstance(admission, RunPlaybookAggregationResponse):
        return admission

    storage, operation = admission
    operation_id = operation.operation_id
    # The HTTP middleware owns the request deadline. Waiting here holds neither
    # a worker thread nor an aggregation permit between receipt reads.
    while operation.status in {"queued", "running", "retrying"}:
        if await request.is_disconnected():
            raise HTTPException(499, f"Aggregation {operation_id} was admitted")
        await asyncio.sleep(_AGGREGATION_RECEIPT_POLL_SECONDS)
        current = await run_in_threadpool(
            storage.get_playbook_aggregation_operation, operation_id
        )
        if current is None:
            break
        operation = current

    if operation.status == "succeeded" and operation.result is not None:
        return publisher_api.playbook_aggregation_response(operation.result)
    return RunPlaybookAggregationResponse(
        success=False,
        message=operation.error or f"Aggregation {operation_id} has no result",
    )


def _begin_blocking_aggregation(
    org_id: str, payload: RunPlaybookAggregationRequest
) -> (
    RunPlaybookAggregationResponse
    | tuple[BaseStorage, PlaybookAggregationOperation]
    | None
):
    reflexio = publisher_api.get_reflexio(org_id=org_id)
    storage = reflexio.request_context.storage
    if storage is not None and storage.supports_durable_playbook_aggregation_operations:
        config = reflexio.request_context.configurator.get_config()
        extractor = config.user_playbook_extractor_config
        if extractor is not None and extractor.aggregation_config.min_cluster_size >= 2:
            try:
                command = SubmitPlaybookAggregationRequest(
                    request_id=uuid4().hex, agent_version=payload.agent_version
                )
            except ValidationError:
                # Keep the compatibility endpoint's broader legacy version input.
                pass
            else:
                # Publish the current local context before the receipt becomes
                # visible to any tick that captured a previous context.
                scheduler = ensure_local_playbook_aggregation_scheduler(
                    reflexio.request_context, require_current_config=True
                )
                if isinstance(storage, SQLiteStorage) and scheduler is None:
                    return None
                try:
                    operation = storage.submit_playbook_aggregation_operation(
                        command.request_id, command.agent_version
                    )
                except AggregationOperationConflictError:
                    return RunPlaybookAggregationResponse(
                        success=False,
                        message="another playbook aggregation is already running for this organization",
                    )
                if scheduler is not None:
                    scheduler.wake()
                return storage, operation

    # Unsupported storage and legacy configurations still use the direct result
    # path, including the existing skipped result for disabled aggregation.
    return None


def _run_inline_aggregation[T](org_id: str, run: Callable[[], T]) -> T:
    """Serve response-only work when it can start immediately."""
    with try_aggregation_capacity(org_id) as admitted:
        if not admitted:
            raise limiter_http_exception("aggregation")
        return run()


@router.post(
    "/api/get_user_playbooks",
    response_model=GetUserPlaybooksViewResponse,
    response_model_exclude_none=True,
)
def get_user_playbooks(
    request: GetUserPlaybooksRequest,
    org_id: str = Depends(default_get_org_id),
) -> GetUserPlaybooksViewResponse:
    """Get user playbooks with internal fields filtered out.

    Args:
        request (GetUserPlaybooksRequest): The get request
        org_id (str): Organization ID

    Returns:
        GetUserPlaybooksViewResponse: Response containing user playbooks without internal fields
    """
    reflexio = reflexio_cache.get_reflexio(org_id=org_id)
    response = reflexio.get_user_playbooks(request)
    return GetUserPlaybooksViewResponse(
        success=response.success,
        user_playbooks=[to_user_playbook_view(rf) for rf in response.user_playbooks],
        msg=response.msg,
    )


@router.post(
    "/api/get_agent_playbooks",
    response_model=GetAgentPlaybooksViewResponse,
    response_model_exclude_none=True,
)
@limiter.limit("120/minute")  # Rate limit for read operations
def get_agent_playbooks(
    request: Request,
    payload: GetAgentPlaybooksRequest,
    org_id: str = Depends(default_get_org_id),
    caller_type: str = Depends(default_get_caller_type),
    _gate: None = Depends(default_billing_gate("application")),  # noqa: B008
) -> GetAgentPlaybooksViewResponse:
    """Get agent playbooks with internal fields filtered out.

    Args:
        request (Request): The HTTP request object (for rate limiting)
        payload (GetAgentPlaybooksRequest): The get request
        org_id (str): Organization ID
        caller_type (str): Billing caller classification (injected via dependency).

    Returns:
        GetAgentPlaybooksViewResponse: Response containing agent playbooks without internal fields
    """
    reflexio = reflexio_cache.get_reflexio(org_id=org_id)
    response = reflexio.get_agent_playbooks(payload)
    resp = GetAgentPlaybooksViewResponse(
        success=response.success,
        agent_playbooks=[to_agent_playbook_view(fb) for fb in response.agent_playbooks],
        msg=response.msg,
    )
    enqueue_search_metering(
        org_id=org_id,
        caller_type=caller_type,
        surfaced_count=len(resp.agent_playbooks),
        record_search_request=False,
        request_id=getattr(payload, "request_id", None),
        session_id=getattr(payload, "session_id", None),
    )
    return resp


@router.put(
    "/api/update_agent_playbook_status",
    response_model=UpdatePlaybookStatusResponse,
    response_model_exclude_none=True,
)
def update_agent_playbook_status_endpoint(
    request: UpdatePlaybookStatusRequest,
    org_id: str = Depends(default_get_org_id),
) -> UpdatePlaybookStatusResponse:
    """Update the status of a specific playbook.

    Args:
        request (UpdatePlaybookStatusRequest): The update request
        org_id (str): Organization ID

    Returns:
        UpdatePlaybookStatusResponse: Response containing success status and message
    """
    return publisher_api.update_agent_playbook_status(org_id=org_id, request=request)


@router.put(
    "/api/update_agent_playbook",
    response_model=UpdateAgentPlaybookResponse,
    response_model_exclude_none=True,
)
def update_agent_playbook_endpoint(
    request: UpdateAgentPlaybookRequest,
    org_id: str = Depends(default_get_org_id),
) -> UpdateAgentPlaybookResponse:
    """Update editable fields of a specific agent playbook.

    Args:
        request (UpdateAgentPlaybookRequest): The update request
        org_id (str): Organization ID

    Returns:
        UpdateAgentPlaybookResponse: Response containing success status and message
    """
    return publisher_api.update_agent_playbook(org_id=org_id, request=request)


@router.put(
    "/api/update_user_playbook",
    response_model=UpdateUserPlaybookResponse,
    response_model_exclude_none=True,
)
def update_user_playbook_endpoint(
    request: UpdateUserPlaybookRequest,
    org_id: str = Depends(default_get_org_id),
) -> UpdateUserPlaybookResponse:
    """Update editable fields of a specific user playbook.

    Args:
        request (UpdateUserPlaybookRequest): The update request
        org_id (str): Organization ID

    Returns:
        UpdateUserPlaybookResponse: Response containing success status and message
    """
    return publisher_api.update_user_playbook(org_id=org_id, request=request)


@router.post(
    "/api/get_playbook_application_stats",
    response_model=GetPlaybookApplicationStatsResponse,
    response_model_exclude_none=True,
)
def get_playbook_application_stats(
    request: GetPlaybookApplicationStatsRequest,
    org_id: str = Depends(default_get_org_id),
) -> GetPlaybookApplicationStatsResponse:
    """Get per-rule citation counts aggregated from interactions.

    Returns one row per cited (kind, real_id) over the look-back window,
    sorted by applied_count descending. Lets the dashboard show users a
    per-rule "track record" — how often each playbook or profile has been
    applied and when it last fired.

    Args:
        request (GetPlaybookApplicationStatsRequest): Request containing
            days_back.
        org_id (str): Organization ID.

    Returns:
        GetPlaybookApplicationStatsResponse: Response containing aggregated
            stats.
    """
    reflexio = reflexio_cache.get_reflexio(org_id=org_id)
    return reflexio.get_playbook_application_stats(request)


@router.post(
    "/api/rerun_playbook_generation",
    response_model=RerunPlaybookGenerationResponse,
    response_model_exclude_none=True,
)
@limiter.limit("5/minute")  # Strict limit for expensive operations
def rerun_playbook_generation_endpoint(
    request: Request,
    payload: RerunPlaybookGenerationRequest,
    background_tasks: BackgroundTasks,
    org_id: str = Depends(default_get_org_id),
) -> RerunPlaybookGenerationResponse:
    """Rerun playbook generation with filtered interactions.

    Args:
        request (Request): The HTTP request object (for rate limiting)
        payload (RerunPlaybookGenerationRequest): Request containing agent_version, time filters, and optional playbook_name
        background_tasks (BackgroundTasks): Background task runner
        org_id (str): Organization ID

    Returns:
        RerunPlaybookGenerationResponse: Response containing success status and playbooks generated count
    """
    # Create Reflexio instance
    reflexio = reflexio_cache.get_reflexio(org_id=org_id)

    # Run the long-running task in the background to avoid proxy timeout
    # Client polls get_operation_status for progress
    manager = OperationStateManager(
        reflexio.get_storage(), org_id, "playbook_generation"
    )
    if not manager.claim_progress(payload.model_dump(mode="json")):
        return RerunPlaybookGenerationResponse(
            success=False, msg="Another generation attempt is already in progress"
        )
    payload._operation_id = manager.operation_id
    background_tasks.add_task(reflexio.rerun_playbook_generation, payload)

    return RerunPlaybookGenerationResponse(
        success=True,
        msg="Playbook generation started",
        operation_id=manager.operation_id or "",
    )


@router.post(
    "/api/manual_playbook_generation",
    response_model=ManualPlaybookGenerationResponse,
    response_model_exclude_none=True,
)
@limiter.limit("5/minute")  # Strict limit for expensive operations
def manual_playbook_generation_endpoint(
    request: Request,
    payload: ManualPlaybookGenerationRequest,
    org_id: str = Depends(default_get_org_id),
) -> ManualPlaybookGenerationResponse:
    """Manually trigger playbook generation with window-sized interactions and CURRENT output.

    Runs with auto_run=False, which bypasses the regular stride/should_run
    gates. Only playbook extraction is triggered, using playbook_window_size
    from the current configuration without an automatic stride gate.
    Output is CURRENT playbooks only.

    Args:
        request (Request): The HTTP request object (for rate limiting)
        payload (ManualPlaybookGenerationRequest): Request containing agent_version, source, and playbook_name
        org_id (str): Organization ID

    Returns:
        ManualPlaybookGenerationResponse: Response containing success status and playbooks generated count
    """
    # Create Reflexio instance
    reflexio = reflexio_cache.get_reflexio(org_id=org_id)

    return reflexio.manual_playbook_generation(payload)


@router.post(
    "/api/upgrade_all_user_playbooks",
    response_model=UpgradeUserPlaybooksResponse,
    response_model_exclude_none=True,
)
def upgrade_all_user_playbooks_endpoint(
    request: UpgradeUserPlaybooksRequest,
    org_id: str = Depends(default_get_org_id),
) -> UpgradeUserPlaybooksResponse:
    """Upgrade all user playbooks by deleting old ARCHIVED, archiving CURRENT, and promoting PENDING.

    This operation performs three atomic steps:
    1. Delete all ARCHIVED user playbooks (old archived from previous upgrades)
    2. Archive all CURRENT user playbooks → ARCHIVED (save current state for potential rollback)
    3. Promote all PENDING user playbooks → CURRENT (activate new user playbooks)

    Args:
        request (UpgradeUserPlaybooksRequest): The upgrade request with optional agent_version and playbook_name filters
        org_id (str): Organization ID

    Returns:
        UpgradeUserPlaybooksResponse: Response containing success status and counts
    """
    # Create Reflexio instance
    reflexio = reflexio_cache.get_reflexio(org_id=org_id)

    # Call upgrade_all_user_playbooks with request
    return reflexio.upgrade_all_user_playbooks(request=request)


@router.post(
    "/api/downgrade_all_user_playbooks",
    response_model=DowngradeUserPlaybooksResponse,
    response_model_exclude_none=True,
)
def downgrade_all_user_playbooks_endpoint(
    request: DowngradeUserPlaybooksRequest,
    org_id: str = Depends(default_get_org_id),
) -> DowngradeUserPlaybooksResponse:
    """Downgrade all user playbooks by archiving CURRENT and restoring ARCHIVED.

    This operation performs three atomic steps:
    1. Mark all CURRENT user playbooks → ARCHIVE_IN_PROGRESS (temporary status)
    2. Restore all ARCHIVED user playbooks → CURRENT
    3. Move all ARCHIVE_IN_PROGRESS user playbooks → ARCHIVED

    Args:
        request (DowngradeUserPlaybooksRequest): The downgrade request with optional agent_version and playbook_name filters
        org_id (str): Organization ID

    Returns:
        DowngradeUserPlaybooksResponse: Response containing success status and counts
    """
    # Create Reflexio instance
    reflexio = reflexio_cache.get_reflexio(org_id=org_id)

    # Call downgrade_all_user_playbooks with request
    return reflexio.downgrade_all_user_playbooks(request=request)


@router.post("/api/playbook_aggregation_operations", status_code=202)
@limiter.limit("10/minute")
def submit_playbook_aggregation_operation(
    request: Request,
    payload: SubmitPlaybookAggregationRequest,
    org_id: Annotated[str, Depends(default_get_org_id)],
) -> PlaybookAggregationOperation:
    reflexio = publisher_api.get_reflexio(org_id=org_id)
    try:
        storage = reflexio.get_storage()
    except RuntimeError as exc:
        raise HTTPException(
            503, "Durable aggregation is unavailable on this storage"
        ) from exc
    if storage is None or not getattr(
        storage, "supports_durable_playbook_aggregation_operations", False
    ):
        raise HTTPException(503, "Durable aggregation is unavailable on this storage")
    try:
        operation = storage.submit_playbook_aggregation_operation(
            payload.request_id, payload.agent_version
        )
    except AggregationOperationConflictError as exc:
        raise HTTPException(
            409, {"message": str(exc), "operation_id": exc.operation_id}
        ) from exc
    _ensure_receipt_scheduler(reflexio.request_context, operation)
    return operation


def _ensure_receipt_scheduler(
    context: RequestContext, operation: PlaybookAggregationOperation
) -> None:
    if operation.status in {"queued", "running", "retrying"}:
        ensure_local_playbook_aggregation_scheduler(context)


@router.get("/api/playbook_aggregation_operations/{operation_id}")
@limiter.limit("120/minute")
def get_playbook_aggregation_operation(
    request: Request,
    operation_id: str,
    org_id: Annotated[str, Depends(default_get_org_id)],
) -> PlaybookAggregationOperation:
    reflexio = publisher_api.get_reflexio(org_id=org_id)
    try:
        storage = reflexio.get_storage()
    except RuntimeError as exc:
        raise HTTPException(
            503, "Durable aggregation is unavailable on this storage"
        ) from exc
    if storage is None:
        raise HTTPException(503, "Durable aggregation is unavailable on this storage")
    try:
        operation = storage.get_playbook_aggregation_operation(operation_id)
    except NotImplementedError as exc:
        raise HTTPException(
            503, "Durable aggregation is unavailable on this storage"
        ) from exc
    if operation is None:
        if not getattr(
            storage, "supports_durable_playbook_aggregation_operations", False
        ):
            raise HTTPException(
                503, "Durable aggregation is unavailable on this storage"
            )
        raise HTTPException(404, "Aggregation operation not found")
    if getattr(storage, "supports_durable_playbook_aggregation_operations", False):
        _ensure_receipt_scheduler(reflexio.request_context, operation)
    return operation
