"""Served-version receipts and legacy exposure-recording compatibility."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Sized
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from secrets import token_hex
from typing import Protocol

from reflexio.models.api_schema.domain import UserPlaybook
from reflexio.server.error_reporting import capture_anomaly
from reflexio.server.extensions import ServiceKey, get_service
from reflexio.server.services.playbook.publication import (
    canonical_json_bytes,
    incumbent_user_playbook_semantic_digest,
)

logger = logging.getLogger(__name__)

MAX_EXPOSURE_EVENTS_PER_BATCH = 100


class SearchExposureReceiptIssuer(Protocol):
    """Issue stateless served-version receipts without persisting exposures.

    An issuer may carry ``issues_for_every_caller = True`` to widen issuance
    past ``production_agent`` callers (read with ``getattr``, so issuers that
    predate it keep their meaning). A local app sets it: there every caller is
    classified ``internal``, including the coding agent whose searches serve
    playbooks, and a receipt nobody echoes back on publish records nothing.
    """

    def issue(self, batch: SearchExposureBatch) -> dict[int, str]: ...


SEARCH_EXPOSURE_RECEIPT_ISSUER = ServiceKey[SearchExposureReceiptIssuer](
    "search_exposure_receipt_issuer"
)


def search_exposure_receipt_issuer(
    app_state: object,
) -> SearchExposureReceiptIssuer | None:
    """The receipt issuer a search on this app uses, if any.

    A registered issuer wins. A registered exposure recorder keeps the legacy
    recording path, so the app's own fallback is not used. Otherwise an app may
    carry a fallback on ``app.state.local_exposure_receipt_issuer`` (the local
    app does), scoped to that app rather than to the process.

    Args:
        app_state (object): The FastAPI ``app.state``.

    Returns:
        SearchExposureReceiptIssuer | None: The issuer, or ``None``.
    """
    registered = get_service(SEARCH_EXPOSURE_RECEIPT_ISSUER)
    if registered is not None:
        return registered
    if get_service(SEARCH_EXPOSURE_RECORDER) is not None:
        return None
    return getattr(app_state, "local_exposure_receipt_issuer", None)


def search_exposure_caller(
    caller_type: str, issuer: SearchExposureReceiptIssuer | None
) -> bool:
    """Whether a search by this caller records or receipts what it served.

    Args:
        caller_type (str): The billing caller classification.
        issuer (SearchExposureReceiptIssuer | None): The issuer this search
            uses.

    Returns:
        bool: True for ``production_agent``, and for every caller when the
        issuer says so.
    """
    if caller_type == "production_agent":
        return True
    return getattr(issuer, "issues_for_every_caller", False) is True


def search_exposure_batch_admitted(
    batch: SearchExposureBatch, caller_type: str
) -> bool:
    """Validate a served batch before it is recorded or receipted.

    A ``production_agent`` batch that fails validation raises, as before. A
    caller admitted only because the issuer receipts every caller (a local
    app) gets no receipt instead: an unreceiptable search must not fail.

    Args:
        batch (SearchExposureBatch): The served results.
        caller_type (str): The billing caller classification.

    Returns:
        bool: Whether the batch may be recorded or receipted.
    """
    if caller_type == "production_agent":
        validate_search_exposure_batch(batch)
        return True
    try:
        validate_search_exposure_batch(batch)
    except ValueError:
        logger.warning(
            "event=search_exposure_receipt_skipped org_id=%s caller_type=%s",
            batch.org_id,
            caller_type,
        )
        return False
    return True


def issue_search_exposure_receipts(
    batch: SearchExposureBatch,
    issuer: SearchExposureReceiptIssuer | None = None,
) -> dict[int, str]:
    """Validate returned ownership and ask the issuer for receipts.

    ``issuer`` defaults to the registered one.
    """
    validate_search_exposure_batch(batch)
    if not batch.user_playbooks:
        return {}
    if issuer is None:
        issuer = get_service(SEARCH_EXPOSURE_RECEIPT_ISSUER)
    if issuer is None:
        return {}
    try:
        receipts = issuer.issue(batch)
        if not isinstance(receipts, dict) or any(
            type(key) is not int
            or key <= 0
            or not isinstance(value, str)
            or len(value) > 8_192
            for key, value in receipts.items()
        ):
            raise TypeError("receipt issuer returned an invalid mapping")
        return receipts
    except Exception:
        logger.exception("event=search_exposure_receipt_failed org_id=%s", batch.org_id)
        capture_anomaly("search_exposure.receipt_failed", org_id=batch.org_id)
        return {}


# An uncorrelated exposure is per-search, so at fleet scale it is a firehose:
# the deployment that motivated this signal stored roughly 95k of them. The
# actionable fact is "this deployment is not correlating its exposures at all",
# not each individual serve, so they are counted and reported on a throttle
# that carries the count since the last report. The FIRST one always reports,
# because the whole point is to find out on day one rather than day thirteen.
_UNCORRELATED_ANOMALY_THROTTLE_SECONDS = 3600.0


@dataclass(frozen=True)
class SearchExposureBatch:
    """The final user-playbook set returned by an authenticated search."""

    org_id: str
    request_id: str | None
    session_id: str | None
    interaction_id: int | None
    user_id: str | None
    user_playbooks: tuple[UserPlaybook, ...]
    invocation_id: str = field(default_factory=lambda: token_hex(16))

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "request_id", _normalize_correlation_id(self.request_id)
        )
        object.__setattr__(
            self, "session_id", _normalize_correlation_id(self.session_id)
        )
        object.__setattr__(self, "user_id", _normalize_correlation_id(self.user_id))
        if self.interaction_id is not None and self.interaction_id <= 0:
            object.__setattr__(self, "interaction_id", None)


@dataclass(frozen=True)
class UserPlaybookExposureEvent:
    """Immutable durable envelope for one served user playbook."""

    exposure_event_id: str
    request_id: str | None
    session_id: str | None
    user_id: str | None
    playbook_owner_user_id: str | None
    user_playbook_id: int | None
    served_semantic_digest: str | None
    served_full_version_fingerprint: str | None
    exposed_at: int | None
    ingested_at: int
    governance_subject_ref: str | None
    playbook_owner_governance_subject_ref: str | None


_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_SUBJECT_REF = re.compile(r"subref_v1_[0-9a-f]{32}")


def _blank(value: str | None) -> bool:
    # Spaces only, as Postgres ``btrim`` trims: the backends must agree.
    return not (value or "").strip(" ")


def _text_reason(
    value: str | None, pattern: re.Pattern[str], missing: str, invalid: str
) -> str | None:
    if _blank(value):
        return missing
    return None if pattern.fullmatch(value or "") else invalid


def exposure_event_integrity(
    event: UserPlaybookExposureEvent,
) -> tuple[str, tuple[str, ...]]:
    """Classify one exposure event as ``complete`` or ``incomplete``, with reasons.

    The one definition for storage without generated columns (SQLite). Postgres
    computes the same answer in the ``integrity_state`` / ``integrity_reasons``
    generated columns of ``user_playbook_exposure_events``; the shared port
    contract holds the two equal. Reasons keep the Postgres array order.

    Args:
        event (UserPlaybookExposureEvent): The event as it will be stored.

    Returns:
        tuple[str, tuple[str, ...]]: ``("complete", ())`` or
            ``("incomplete", reasons)`` with at least one reason.
    """
    reasons = (
        "missing_correlation"
        if _blank(event.request_id) and _blank(event.session_id)
        else None,
        "missing_user_id" if _blank(event.user_id) else None,
        "missing_playbook_owner_user_id"
        if _blank(event.playbook_owner_user_id)
        else None,
        "missing_playbook_id"
        if event.user_playbook_id is None
        else "invalid_playbook_id"
        if event.user_playbook_id <= 0
        else None,
        _text_reason(
            event.served_semantic_digest,
            _SHA256_HEX,
            "missing_served_semantic_digest",
            "invalid_served_semantic_digest",
        ),
        _text_reason(
            event.served_full_version_fingerprint,
            _SHA256_HEX,
            "missing_served_full_version_fingerprint",
            "invalid_served_full_version_fingerprint",
        ),
        "missing_exposed_at"
        if event.exposed_at is None
        else "invalid_exposed_at"
        if event.exposed_at < 0
        else None,
        _text_reason(
            event.governance_subject_ref,
            _SUBJECT_REF,
            "missing_governance_identity",
            "invalid_governance_identity",
        ),
        _text_reason(
            event.playbook_owner_governance_subject_ref,
            _SUBJECT_REF,
            "missing_playbook_owner_governance_identity",
            "invalid_playbook_owner_governance_identity",
        ),
    )
    present = tuple(reason for reason in reasons if reason is not None)
    return ("incomplete" if present else "complete"), present


@dataclass(frozen=True)
class ExposureEventWriteResult:
    """Durable write result returned by the enterprise ledger store."""

    recorded: bool
    integrity_state: str
    integrity_reasons: tuple[str, ...]


class SearchExposureRecorder(Protocol):
    """Durably record a final search result set before response release."""

    def record(self, batch: SearchExposureBatch) -> None: ...


SEARCH_EXPOSURE_RECORDER = ServiceKey[SearchExposureRecorder](
    "search_exposure_recorder"
)


class SearchExposureOutcome(StrEnum):
    """Whether a batch actually reached a durable recorder."""

    RECORDED = "recorded"
    NO_RECORDER = "no_recorder"
    RECORDED_UNCORRELATED = "recorded_uncorrelated"
    RECORDER_FAILED = "recorder_failed"


def _normalize_correlation_id(value: str | None) -> str | None:
    normalized = value.strip() if value is not None else ""
    return normalized or None


def batch_is_uncorrelated(batch: SearchExposureBatch) -> bool:
    """Return whether the batch carries no persisted correlation handle.

    The two correlation columns the ledger actually stores are ``request_id``
    and ``session_id``; ``interaction_id`` is *not* a column -- it only seasons
    the deterministic event id -- so a batch carrying nothing but an
    ``interaction_id`` still lands on disk with both correlation columns NULL.
    This predicate is therefore deliberately the schema's own definition of
    ``missing_correlation`` (see the ``integrity_reasons`` generated column on
    ``tenant.user_playbook_exposure_events``), not a second, subtly different
    notion of "correlated" invented here.
    """
    return batch.request_id is None and batch.session_id is None


_uncorrelated_lock = threading.Lock()
_uncorrelated_since_report = 0
_uncorrelated_last_report: float | None = None


def _report_uncorrelated_batch(batch: SearchExposureBatch) -> None:
    """Make an uncorrelated exposure visible, at a bounded rate.

    Called only once a registered recorder has ACCEPTED a NON-EMPTY batch. The
    caller enforces all three conditions -- it returns ``NO_RECORDER`` before
    reaching here, calls ``recorder.record`` first, and checks
    ``batch.user_playbooks`` -- so this function performs no lookup or guard of
    its own; one invariant, one place.

    Each condition matters. A deployment with no recorder is a supported
    configuration (shared ``create_app()`` installs none, so local and no-auth
    OSS persist nothing by design), and telling it that its exposures are
    uncorrelated would be reporting a non-problem on every search. Reporting
    before the write would count a row that a raising recorder never stored.
    And an empty batch persists no row at all, so it has nothing to be
    uncorrelated about. In every one of those cases the report would be false
    AND would burn the throttle window that the next hour of genuine misses
    needed.

    This is deliberately NOT raised, and deliberately not returned as a new
    outcome. The routes ignore the outcome on purpose -- they cannot distinguish
    a supported recorder-less deployment from an enterprise misconfiguration,
    and asserting there would turn a supported deployment's search into a 500.
    That reasoning is still right; the gap it left was that nobody was told
    anything at all. So the signal goes here, where the distinction IS
    available, and stays out of the response path entirely.
    """
    global _uncorrelated_since_report, _uncorrelated_last_report
    now = time.monotonic()
    with _uncorrelated_lock:
        _uncorrelated_since_report += 1
        due = (
            _uncorrelated_last_report is None
            or now - _uncorrelated_last_report >= _UNCORRELATED_ANOMALY_THROTTLE_SECONDS
        )
        if not due:
            return
        uncorrelated = _uncorrelated_since_report
        first = _uncorrelated_last_report is None
        _uncorrelated_since_report = 0
        _uncorrelated_last_report = now
    # Emitted outside the lock: a reporter is caller code and may be slow.
    logger.warning(
        "event=search_exposure_uncorrelated org_id=%s uncorrelated=%d first=%s"
        " -- the caller sent neither request_id nor session_id, so the exposure"
        " is recorded but flagged integrity_state=incomplete"
        " (missing_correlation) and can never be reconstructed to a session",
        batch.org_id,
        uncorrelated,
        first,
    )
    capture_anomaly(
        "search_exposure.uncorrelated",
        org_id=batch.org_id,
        uncorrelated_since_last_report=uncorrelated,
        first_report=first,
    )


def reset_uncorrelated_reporting_state() -> None:
    """Clear the throttle. For tests, which must not inherit each other's state."""
    global _uncorrelated_since_report, _uncorrelated_last_report
    with _uncorrelated_lock:
        _uncorrelated_since_report = 0
        _uncorrelated_last_report = None


def _validate_playbook_owner(
    batch: SearchExposureBatch, playbook: UserPlaybook
) -> None:
    if batch.user_id is not None and playbook.user_id != batch.user_id:
        raise ValueError(
            "served playbook owner does not match retrieval subject: "
            f"user_playbook_id={playbook.user_playbook_id}"
        )


def validate_search_exposure_batch(batch: SearchExposureBatch) -> None:
    """Reject invalid served results before response acceptance or recorder I/O."""
    validate_exposure_batch_size(batch.user_playbooks)
    for playbook in batch.user_playbooks:
        _validate_playbook_owner(batch, playbook)


def record_search_exposures(batch: SearchExposureBatch) -> SearchExposureOutcome:
    """Synchronously invoke the optional enterprise exposure recorder.

    A batch with neither ``request_id`` nor ``session_id`` is RECORDED and
    flagged, not refused. It is reported as an anomaly once the recorder has
    accepted a batch that actually carries playbooks (bounded -- see
    ``_report_uncorrelated_batch``) and the stored row labels itself: the
    schema's ``integrity_state`` generated column reads ``incomplete`` with
    ``missing_correlation`` in ``integrity_reasons``. An empty batch still
    reports ``RECORDED_UNCORRELATED`` -- the recorder did accept it -- but
    raises no anomaly, because it persisted no row to be uncorrelated about.

    Such a row is accepted rather than refused, and the reason is a
    measurement rather than an argument. Refusing looks protective: the row is
    worthless to a reader and lowers the org's reconstructability ratio without
    ever raising it. That holds for an org that correlates. Measured against
    production, no org did: across all 93 tenant schemas on the shared data
    plane, rows carrying a ``request_id`` numbered **zero**, and every one of
    the 95,481 stored rows had BOTH correlation columns NULL. A refusal
    predicate matches 100% of such traffic, protects no ratio that exists, and
    takes exposure intake to zero fleet-wide.

    The trade being made, stated plainly because it is real: an org that DOES
    correlate and occasionally omits an id will take a proportional dent in its
    ratio that it can never undo, exposure being append-only
    (``reject_exposure_event_mutation`` blocks DELETE). That is strictly better
    than refusing, which loses the entire audit trail
    -- which playbooks were served, under which fingerprints -- for every
    uncorrelated search. A proportional dent beats total loss.

    What must NOT be done in response is filter these rows out of the coverage
    denominator. ``coverage_for_reasons`` keeps every entry on purpose, "so an
    evidence pipeline that has stopped joining sessions reads as poor coverage
    instead of disappearing". Excluding them would let one correlated row beside
    a thousand uncorrelated ones compute as 100% coverage and pass a 75%
    publication gate.

    An absent recorder is likewise a supported configuration -- shared
    ``create_app()`` installs no default, so local/no-auth OSS deployments
    legitimately persist nothing. It is therefore reported, not raised. Callers
    that *depend* on the batch reaching the ledger (corpus reconstruction,
    replay tooling) must inspect the outcome; exposure is append-only, so a
    batch dropped here can never be backfilled.

    A registered recorder that raises is CONTAINED here: the failure is logged
    with a traceback, reported through ``capture_anomaly``, and returned as
    ``RECORDER_FAILED``. It does not propagate.

    That reverses the previous fail-closed posture, deliberately. The recorder
    writes synchronously inside the request, and neither search route guards the
    call, so an exception unwound into FastAPI and became a bare
    ``500 Internal Server Error`` -- discarding search results the route had
    ALREADY finished building. Fail-closed was therefore protecting the exposure
    row at the cost of the customer's answer, and the row has no live reader
    until the offline tuner launches. The adjacent line settles the priority:
    ``enqueue_search_metering`` queues BILLING off the hot path, "without
    performing database work in the request". An audit write with no reader has
    no business being more fatal to a search than money is.

    Containment is not the end state -- it converts a 500 into a silently
    missing append-only row, and exposure cannot be backfilled. The right shape
    is metering's: an outbox that survives the request. That is a separate
    change. Until then a caller that depends on the ledger must inspect the
    outcome, which is exactly why this returns a distinct ``RECORDER_FAILED``
    rather than passing a lost write off as ``RECORDED``.

    The failure report is deliberately NOT throttled, unlike the uncorrelated
    one. The uncorrelated condition is normal traffic -- it would fire on every
    search forever, so it must be bounded. A recorder failure is a fault: it is
    bounded in time by the outage that causes it, and it is precisely what an
    operator should be paged about.

    The anomaly report is the only mechanism telling an operator that a caller
    is not correlating -- the condition is not visible as an absence of rows,
    because the rows are there. Do not remove it on the grounds that the rows
    land.

    Args:
        batch (SearchExposureBatch): The final served user-playbook set.

    Returns:
        SearchExposureOutcome: ``RECORDED`` when a registered recorder accepted
        a correlated batch, ``RECORDED_UNCORRELATED`` when it accepted one
        carrying no correlation (persisted, and flagged ``incomplete`` by the
        schema), ``RECORDER_FAILED`` when a registered recorder raised and
        nothing was persisted, and ``NO_RECORDER`` when none was registered and
        nothing was persisted. Only the first two mean the batch is durable.
    """
    validate_search_exposure_batch(batch)
    uncorrelated = batch_is_uncorrelated(batch)
    recorder = get_service(SEARCH_EXPOSURE_RECORDER)
    if recorder is None:
        return SearchExposureOutcome.NO_RECORDER
    try:
        recorder.record(batch)
    except Exception:
        # ``Exception``, never ``BaseException``: ``GeneratorExit``,
        # ``KeyboardInterrupt`` and ``SystemExit`` must still unwind.
        #
        # Contained rather than propagated because this call is synchronous
        # inside the request and neither route guards it, so raising here
        # returned a bare 500 and threw away search results the route had
        # already built. See this function's docstring for why an audit row
        # with no live reader must not outrank the customer's answer, and for
        # why the durable fix is an outbox rather than this except block.
        logger.exception(
            "event=search_exposure_recorder_failed org_id=%s playbooks=%d"
            " uncorrelated=%s -- the exposure was NOT persisted and cannot be"
            " backfilled (exposure is append-only); the search response is"
            " served anyway",
            batch.org_id,
            len(batch.user_playbooks),
            uncorrelated,
        )
        capture_anomaly(
            "search_exposure.recorder_failed",
            org_id=batch.org_id,
            playbooks=len(batch.user_playbooks),
            uncorrelated=uncorrelated,
            level="error",
        )
        return SearchExposureOutcome.RECORDER_FAILED
    if uncorrelated:
        # Reported only once a row has actually LANDED. Two things can mean
        # it did not: a recorder that raised (handled above, and it returns
        # before reaching here) and an EMPTY batch, which stores nothing --
        # the unified ``/api/search`` hands one over whenever a production
        # agent's search surfaces no user playbooks, by design. Either way the
        # serve would be counted against a row that does not exist and would
        # burn the hour-long throttle window the next genuine miss needs.
        # Since the anomaly is now the ONLY detector, and no org in the fleet
        # sends a correlation id, empty uncorrelated batches would otherwise
        # be the common case and would crowd the real signal out entirely.
        if batch.user_playbooks:
            _report_uncorrelated_batch(batch)
        return SearchExposureOutcome.RECORDED_UNCORRELATED
    return SearchExposureOutcome.RECORDED


def validate_exposure_batch_size(events: Sized) -> None:
    """Reject exposure batches that exceed the fixed storage safety bound."""
    if len(events) > MAX_EXPOSURE_EVENTS_PER_BATCH:
        raise ValueError(
            f"exposure batch must contain at most {MAX_EXPOSURE_EVENTS_PER_BATCH} events"
        )


def user_playbook_full_version_fingerprint(playbook: UserPlaybook) -> str:
    """Bind every persisted playbook field except its derived embedding vector.

    Adding or changing persisted ``UserPlaybook`` fields requires bumping
    ``user-playbook-full-version-v1``; cross-version fingerprint comparisons are
    undefined.
    """
    payload = {
        "schema_version": "user-playbook-full-version-v1",
        "user_playbook": playbook.model_dump(mode="json", exclude={"embedding"})
        | {
            "governance_subject_ref": playbook.governance_subject_ref,
            "retired_at": playbook.retired_at,
        },
    }
    return sha256(canonical_json_bytes(payload)).hexdigest()


def build_user_playbook_exposure_event(
    batch: SearchExposureBatch,
    playbook: UserPlaybook,
    *,
    exposed_at: int,
    ingested_at: int,
    governance_subject_ref: str | None,
    playbook_owner_governance_subject_ref: str | None,
) -> UserPlaybookExposureEvent:
    """Build one deterministic event identity from retrieval-owned correlation."""
    _validate_playbook_owner(batch, playbook)
    identity: dict[str, object] = {
        "schema_version": "user-playbook-exposure-event-v1",
        "org_id": batch.org_id,
        "request_id": batch.request_id,
        "session_id": batch.session_id,
        "interaction_id": batch.interaction_id,
        "user_playbook_id": playbook.user_playbook_id,
    }
    if (
        batch.request_id is None
        and batch.session_id is None
        and batch.interaction_id is None
    ):
        identity["invocation_id"] = batch.invocation_id
    content_digest = sha256(playbook.content.encode("utf-8")).hexdigest()
    return UserPlaybookExposureEvent(
        exposure_event_id=sha256(canonical_json_bytes(identity)).hexdigest(),
        request_id=batch.request_id,
        session_id=batch.session_id,
        user_id=batch.user_id,
        playbook_owner_user_id=playbook.user_id,
        user_playbook_id=playbook.user_playbook_id,
        served_semantic_digest=incumbent_user_playbook_semantic_digest(
            content_digest=content_digest,
            trigger=playbook.trigger,
        ),
        served_full_version_fingerprint=user_playbook_full_version_fingerprint(
            playbook
        ),
        exposed_at=exposed_at,
        ingested_at=ingested_at,
        governance_subject_ref=governance_subject_ref,
        playbook_owner_governance_subject_ref=(playbook_owner_governance_subject_ref),
    )


__all__ = [
    "MAX_EXPOSURE_EVENTS_PER_BATCH",
    "SEARCH_EXPOSURE_RECORDER",
    "SEARCH_EXPOSURE_RECEIPT_ISSUER",
    "search_exposure_batch_admitted",
    "search_exposure_caller",
    "search_exposure_receipt_issuer",
    "SearchExposureReceiptIssuer",
    "issue_search_exposure_receipts",
    "ExposureEventWriteResult",
    "SearchExposureBatch",
    "SearchExposureOutcome",
    "SearchExposureRecorder",
    "UserPlaybookExposureEvent",
    "batch_is_uncorrelated",
    "reset_uncorrelated_reporting_state",
    "build_user_playbook_exposure_event",
    "exposure_event_integrity",
    "record_search_exposures",
    "validate_search_exposure_batch",
    "user_playbook_full_version_fingerprint",
    "validate_exposure_batch_size",
]
