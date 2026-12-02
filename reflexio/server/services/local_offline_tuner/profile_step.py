"""The profile tuner's turn on a single-org, single-project local install.

One turn takes the next eligible profile packet from today's scan and sends
its one decision call, the way ``runner.run_local_offline_tuner_once`` takes
one playbook. It owns no tuning logic: the packet comes from the storage's
``ProfileTuningStore``, and the reservation, request, validation and
settlement are ``offline_tuner.profile.dispatch``. What this module adds is
the local runner's frame around them:

* **The runner's admission.** The saved switch, the dataset's admission lock
  (shared with the playbook tuner, run-now and other processes), the learning
  authority and a live playbook attempt lease all refuse before anything is
  read. The lock is held for the whole turn, so a profile call and a playbook
  attempt never overlap on one dataset.
* **The spending gates.** The cheap gates are read before the scan, the Codex
  allowance once there is a packet, and the one model call goes through
  ``LocalTunerGates.dispatch`` under the tuner name ``profile`` (through the
  runner's per-dispatch hook, which also re-reads the switch and authority).
  A gate that refuses at that point sends nothing, and the reservation is
  released so the packet is offered again once the gate opens.
* **Today's scan.** The store keeps one cursor per UTC day over its targets
  (``page_profile_tuning_targets``). Targets with no eligible input, and
  packets already decided on an earlier day, are skipped without a model
  call; the cursor moves past a target once its packet is settled, and stays
  before it when the reservation was released, so the packet is retried.
* **The publisher seam.** A decided answer is settled through
  ``settle_profile_decision``.

Nothing here reads the environment or names a provider, host or model: the
client is the organization's generation client, built from the org config.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import partial
from typing import Any, Literal, cast

from reflexio.server.llm.compute_admission import external_compute_admission
from reflexio.server.services.durable_learning.learning_admission import (
    LearningWork,
    learning_work_scope,
)
from reflexio.server.services.durable_learning.user_lease import (
    UserLeaseBusyError,
    user_extraction_lease,
)
from reflexio.server.services.offline_tuner.config import TUNER_OUTCOME_LOG_LEVEL
from reflexio.server.services.offline_tuner.profile.dispatch import (
    ProfileTuningDispatchResult,
    dispatch_profile_tuning,
)
from reflexio.server.services.offline_tuner.profile.records import (
    DailyProfileTuningProgress,
    MultiSourceProfileCorrection,
    ProfileTuningDispatchUnavailableError,
    ProfileTuningInput,
    ProfileTuningTarget,
)
from reflexio.server.services.offline_tuner.profile.store import ProfileTuningStore
from reflexio.server.services.offline_tuner.sweep_progress import (
    DEFAULT_QUEUE_LIMIT,
)
from reflexio.server.work_scope import current_project_id

from . import gates, runner
from .gates import LocalTunerGateClosedError, LocalTunerGates

logger = logging.getLogger(__name__)

#: The tuner name this module charges its calls to.
PROFILE_TUNER = "profile"

#: A decided answer the store did not keep: the packet's evidence or profile
#: changed while the call ran, so it settled ``invalidated``.
OUTCOME_INVALIDATED = "invalidated"

#: Targets one backlog count reads at most. The count orders the turns once
#: per tick, before any gate, so it is bounded by reads, not only by result.
BACKLOG_READ_LIMIT = 4 * DEFAULT_QUEUE_LIMIT

#: The store members a turn uses; a storage without them cannot run it.
_STORE_MEMBERS = (
    "page_profile_tuning_targets",
    "load_profile_tuning_input",
    "read_daily_profile_tuning_progress",
    "advance_daily_profile_tuning_progress",
    "profile_tuning_dispatch_scope",
    "reserve_profile_tuning",
    "release_profile_tuning_reservation",
    "finish_profile_tuning",
)

#: Dispatch refusals that leave the packet to a later turn, as runner codes.
_DISPATCH_REFUSALS: dict[str, runner.RefusalCode] = {
    "offline_tuner_disabled": "offline_tuner_disabled",
    "stopped": "scheduler_stopping",
    "needs_embeddings": "needs_embeddings",
}


class ProfileReplyRateLimitedError(RuntimeError):
    """The provider answered with a rate-limit envelope instead of a decision.

    Some providers report a rate limit as an otherwise successful reply whose
    whole body is a ``base_resp`` envelope. The gates recognize it and pause
    every tuner; raised from the call hook, before the reply counts as an
    answer, it carries an HTTP 429 so the dispatcher releases the reservation
    and the packet is decided after the pause, as for any other rate limit.
    """

    status_code = 429


def settle_profile_decision(
    store: ProfileTuningStore,
    selected: ProfileTuningInput,
    outcome: Literal["preserve", "failed"] | MultiSourceProfileCorrection,
    *,
    embedding: Sequence[float] | None = None,
    served_model: str | None = None,
) -> bool:
    """Hand one decided answer onward: the seam the profile publisher fills.

    Settles it in the store for now: a correction becomes ``pending`` and a
    ``preserve`` is terminal.

    Args:
        store (ProfileTuningStore): The dataset's tuner store.
        selected (ProfileTuningInput): The decided input.
        outcome (Literal["preserve", "failed"] | MultiSourceProfileCorrection):
            The decision.
        embedding (Sequence[float] | None): The correction's vector.
        served_model (str | None): The model the provider reported.

    Returns:
        bool: Whether the packet was settled.
    """
    return store.finish_profile_tuning(
        selected, outcome, embedding=embedding, served_model=served_model
    )


def _utc_day(now: int) -> date:
    return datetime.fromtimestamp(now, tz=UTC).date()


def _profile_store(storage: Any) -> ProfileTuningStore | None:
    if storage is None or not all(
        callable(getattr(storage, name, None)) for name in _STORE_MEMBERS
    ):
        return None
    return cast(ProfileTuningStore, storage)


def _generation_client(context: runner.LocalTunerContext) -> Any:
    """The organization's generation client, from the org config."""
    from reflexio.lib.generation_client import create_generation_litellm_client

    try:
        return create_generation_litellm_client(cast(Any, context))
    except Exception as exc:  # noqa: BLE001 - any composition fault is one refusal
        logger.log(
            TUNER_OUTCOME_LOG_LEVEL,
            "event=local_profile_tuner_refused org=%s reason=tuner_not_composed "
            "error_class=%s",
            context.org_id,
            type(exc).__name__,
        )
        raise runner.LocalTunerRefusedError("tuner_not_composed") from exc


@dataclass
class _Scan:
    """Today's cursor and where this turn has read up to.

    ``progress`` is the stored cursor (its revision is the compare-and-set
    token); ``after`` is the last target this turn has passed.
    """

    store: ProfileTuningStore
    day: date
    now: int
    progress: DailyProfileTuningProgress

    def __post_init__(self) -> None:
        self.after: ProfileTuningTarget | None = self.progress.after

    def candidates(
        self,
        stop_requested: Callable[[], bool] | None,
        deadline: float | None = None,
        max_reads: int | None = None,
    ) -> Iterator[tuple[ProfileTuningTarget, ProfileTuningInput]]:
        """Each remaining target with an eligible input, in scan order.

        A target with no eligible input moves ``after`` past it. A yielded
        target does not: the caller moves ``after`` past it once its packet
        is done with, and stops iterating to leave it for a later turn.
        ``deadline`` (a ``time.monotonic()`` instant) is checked before each
        read and refuses ``admission_timed_out``; ``max_reads`` ends the
        scan after that many targets have been read.
        """
        if self.progress.complete:
            return
        cursor = self.after
        reads = 0
        while True:
            runner._refuse_if_stopping(stop_requested)  # noqa: SLF001 - same package
            _refuse_if_late(deadline)
            page = self.store.page_profile_tuning_targets(now=self.now, after=cursor)
            if not page:
                return
            for target in page:
                _refuse_if_late(deadline)
                if max_reads is not None and reads >= max_reads:
                    return
                reads += 1
                cursor = target
                selected = self.store.load_profile_tuning_input(
                    user_id=target.user_id, profile_id=target.profile_id, now=self.now
                )
                if selected is None:
                    self.after = target
                else:
                    yield target, selected

    def save(self, *, complete: bool = False) -> None:
        """Store ``after`` (and completion) when it moved; a stale cursor refuses."""
        if self.progress.complete or (
            self.after == self.progress.after and not complete
        ):
            # A completed day never moves, and an unmoved cursor needs no write.
            return
        if not self.store.advance_daily_profile_tuning_progress(
            day=self.day, expected=self.progress, after=self.after, complete=complete
        ):
            # Another turn moved the cursor since this one read it.
            raise runner.LocalTunerRefusedError("attempt_already_running")
        self.progress = DailyProfileTuningProgress(
            self.after, complete, self.progress.revision + 1
        )


def _refuse_if_late(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise runner.LocalTunerRefusedError("admission_timed_out")


@dataclass(frozen=True)
class _Admitted:
    """What one admitted turn runs with, under the held admission lock."""

    context: runner.LocalTunerContext
    configurator: runner.OfflineTunerSwitchConfigurator
    store: ProfileTuningStore
    gates: LocalTunerGates
    client: Any
    model: str | None


@contextmanager
def _admission(
    context: runner.LocalTunerContext,
    *,
    gates: LocalTunerGates,
    now: int,
    stop_requested: Callable[[], bool] | None,
) -> Iterator[_Admitted]:
    """Every refusal before the scan, then hold the admission lock for the turn."""
    configurator = runner._switch(context)  # noqa: SLF001 - same package
    if not configurator.get_offline_tuner_config(read_saved=True).enabled:
        raise runner.LocalTunerRefusedError("offline_tuner_disabled")
    store = _profile_store(context.storage)
    if store is None:
        raise runner.LocalTunerRefusedError("tuner_not_composed")
    status_reads = runner._status_reads(context.storage)  # noqa: SLF001
    lock = runner._admission_lock(context.org_id, context.storage)  # noqa: SLF001
    if not lock.try_acquire():
        raise runner.LocalTunerRefusedError("attempt_already_running")
    try:
        if not runner._learning_open(context.storage):  # noqa: SLF001
            raise runner.LocalTunerRefusedError("learning_held")
        in_flight = status_reads.load_in_flight_open_world_attempt(now=now)
        if in_flight is not None:
            raise runner.LocalTunerRefusedError(
                "attempt_already_running", detail={"job_id": in_flight.job_id}
            )
        client = _generation_client(context)
        model = getattr(getattr(client, "config", None), "model", None)
        admitted = _Admitted(
            context=context,
            configurator=configurator,
            store=store,
            gates=gates,
            client=client,
            model=model if isinstance(model, str) else None,
        )
        # The cheap gates before the scan; the Codex allowance once there is
        # a packet to spend it on.
        _refuse_if_gate_closed(admitted, include_allowance=False)
        runner._refuse_if_stopping(stop_requested)  # noqa: SLF001
        yield admitted
    finally:
        lock.release()


def _refuse_if_gate_closed(admitted: _Admitted, *, include_allowance: bool) -> None:
    refusal = admitted.gates.admission_refusal(
        PROFILE_TUNER, admitted.model, include_allowance=include_allowance
    )
    if refusal is not None:
        raise runner.LocalTunerRefusedError(refusal)


@dataclass(frozen=True)
class _Dispatched:
    """One dispatch: its result, a gate's refusal code, and whether it sent."""

    result: ProfileTuningDispatchResult
    gate: runner.RefusalCode | None
    sent: bool
    #: The store refused the packet at the call (it changed or was deleted).
    stale: bool = False


def _dispatch(
    admitted: _Admitted,
    selected: ProfileTuningInput,
    stop_requested: Callable[[], bool] | None,
) -> _Dispatched:
    """Send the packet's one call through the gates; name a gate's refusal.

    Runs as the packet's owner's learning work, which the store's dispatch
    scope requires.
    """
    storage = admitted.context.storage
    gate_code: list[runner.RefusalCode] = []
    sent: list[bool] = []
    stale: list[bool] = []

    def store_still_admits() -> None:
        # The store's dispatch check (packet reserved, profile and evidence
        # unchanged, subject not erasing) runs at compute admission, BEFORE
        # this hook; the gates' allowance read and lock wait come after it.
        # Re-run it with the gates' last checks so a profile deleted or
        # changed meanwhile is never sent.
        guard = external_compute_admission.get()
        if guard is not None:
            guard()

    hook = runner._dispatch_only_while_enabled(  # noqa: SLF001 - same package
        admitted.configurator,
        storage,
        admitted.gates,
        stop_requested,
        tuner=PROFILE_TUNER,
        still_sendable=store_still_admits,
    )

    def call_gate(
        params: dict[str, Any], hard_timeout: float, send: Callable[[], Any]
    ) -> Any:
        def sending() -> Any:
            sent.append(True)
            return send()

        def sending_within(seconds: float) -> Any:
            sent.append(True)
            within = getattr(send, "within", None)
            return within(seconds) if callable(within) else send()

        sending.within = sending_within  # type: ignore[attr-defined]
        try:
            response = hook(params, hard_timeout, sending)
        except LocalTunerGateClosedError as exc:
            gate_code.append(exc.code)
            raise
        except ProfileTuningDispatchUnavailableError:
            stale.append(True)
            raise
        if gates._reply_carries_rate_limit(response):  # noqa: SLF001 - same package
            raise ProfileReplyRateLimitedError(
                "the provider answered with a rate-limit envelope"
            )
        return response

    user_id = selected.packet.profiles[0].native["user_id"]
    work = LearningWork(
        storage.org_id,
        current_project_id() or "",
        user_id,
        "request",
        selected.root_request_id,
    )
    with (
        user_extraction_lease(storage, user_id, max_wait_seconds=0),
        learning_work_scope(storage, work),
    ):
        result = dispatch_profile_tuning(
            admitted.store,
            admitted.client,
            storage._get_embedding,  # noqa: SLF001 - the profile embedding path
            selected,
            configurator=admitted.configurator,
            should_stop=stop_requested,
            call_gate=call_gate,
            settle=partial(settle_profile_decision, admitted.store),
        )
    gate = gate_code[0] if gate_code and result.outcome == "released" else None
    return _Dispatched(result, gate, bool(sent), bool(stale))


def _take_turn(
    admitted: _Admitted,
    scan: _Scan,
    stop_requested: Callable[[], bool] | None,
) -> runner.LocalTunerTickResult:
    """Dispatch the next eligible packet; skip packets no call is paid for.

    The Codex allowance is read once per turn, at the first packet: a skipped
    packet (already decided on an earlier day) must not launch the CLI again,
    and the call itself re-reads it under the call lock.
    """
    allowance_read = False
    for target, selected in scan.candidates(stop_requested):
        if not allowance_read:
            _refuse_if_gate_closed(admitted, include_allowance=True)
            allowance_read = True
        # The allowance read can take a while: the cheap gates again after it.
        _refuse_if_gate_closed(admitted, include_allowance=False)
        runner._refuse_if_stopping(stop_requested)  # noqa: SLF001
        try:
            dispatched = _dispatch(admitted, selected, stop_requested)
        except UserLeaseBusyError as exc:
            # The owner's learning is running now; the packet waits its turn.
            raise runner.LocalTunerRefusedError("attempt_already_running") from exc
        result = dispatched.result
        if dispatched.gate is not None:
            raise runner.LocalTunerRefusedError(dispatched.gate)
        if result.outcome == "refused" and result.refusal in _DISPATCH_REFUSALS:
            raise runner.LocalTunerRefusedError(_DISPATCH_REFUSALS[result.refusal])
        if result.outcome == "released" and dispatched.sent:
            # The provider refused before answering: the packet is retried.
            return runner.LocalTunerTickResult(outcome=result.outcome)
        if result.outcome == "released":
            # Refused before sending, by the switch, a stop or the store. The
            # first two keep the packet for a later turn.
            runner._refuse_if_stopping(stop_requested)  # noqa: SLF001
            if not admitted.configurator.get_offline_tuner_config(
                read_saved=True
            ).enabled:
                raise runner.LocalTunerRefusedError("offline_tuner_disabled")
            if not dispatched.stale:
                # Another call held the call lock past this one's allowance,
                # or authority closed: the packet waits for a later turn.
                raise runner.LocalTunerRefusedError("attempt_already_running")
        scan.after = target
        if result.outcome in ("refused", "released"):
            # Not eligible, already decided, or no longer sendable (its
            # profile changed or was deleted while the call waited): no call
            # was paid for it.
            continue
        scan.save()
        outcome = result.outcome
        if outcome in ("preserve", "repair") and not result.saved:
            # The store settled the packet ``invalidated``: its evidence or
            # profile changed while the call ran. Terminal either way.
            outcome = OUTCOME_INVALIDATED
        logger.log(
            TUNER_OUTCOME_LOG_LEVEL,
            "event=local_profile_tuner_attempt org=%s outcome=%s saved=%s",
            admitted.context.org_id,
            outcome,
            result.saved,
        )
        return runner.LocalTunerTickResult(outcome=outcome)
    scan.save(complete=True)
    return runner.LocalTunerTickResult(outcome=runner.OUTCOME_QUEUE_EMPTY)


def run_local_profile_tuner_once(
    context: runner.LocalTunerContext,
    *,
    require_idle: bool = True,
    now: int | None = None,
    stop_requested: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.time,
) -> runner.LocalTunerTickResult:
    """Take one profile packet's turn, start to finish, on the caller's thread.

    A refusal is returned rather than raised. Every spending gate applies;
    ``require_idle=False`` (run-now) skips only the idle-user gate.

    Args:
        context (runner.LocalTunerContext): The org's request context.
        require_idle (bool): Apply the idle-user gate (scheduled turns).
        now (int | None): Unix-seconds clock override for the scan.
        stop_requested (Callable[[], bool] | None): The caller's shutdown
            signal, checked during admission, the scan and before the call.
        clock (Callable[[], float]): The gates' Unix-seconds clock.

    Returns:
        runner.LocalTunerTickResult: What this turn did.
    """
    clock_now = int(time.time()) if now is None else now
    spending = LocalTunerGates(
        context.storage,
        org_id=context.org_id,
        require_idle=require_idle,
        clock=clock,
    )
    scan: _Scan | None = None
    try:
        with _admission(
            context, gates=spending, now=clock_now, stop_requested=stop_requested
        ) as admitted:
            scan = _Scan(
                admitted.store,
                _utc_day(clock_now),
                clock_now,
                admitted.store.read_daily_profile_tuning_progress(
                    day=_utc_day(clock_now)
                ),
            )
            try:
                return _take_turn(admitted, scan, stop_requested)
            except runner.LocalTunerRefusedError:
                # Keep the targets already passed, so the next turn does not
                # read them again.
                scan.save()
                raise
    except runner.LocalTunerRefusedError as exc:
        return runner.LocalTunerTickResult(
            outcome="refused", job_id=exc.detail.get("job_id"), refused=exc.code
        )


def check_local_profile_turn(
    context: runner.LocalTunerContext,
    *,
    now: int | None = None,
    admission_deadline: float | None = None,
) -> bool:
    """Answer a run-now request's refusals without spending anything.

    Runs the run-now admission (every gate but the idle-user gate, the Codex
    allowance included) and looks for an eligible packet. Makes no model call
    and writes nothing; the turn itself re-checks everything.

    Args:
        context (runner.LocalTunerContext): The org's request context.
        now (int | None): Unix-seconds clock override.
        admission_deadline (float | None): ``time.monotonic()`` instant after
            which the request refuses rather than answer late.

    Returns:
        bool: True when a packet is waiting, False when today's scan is done.

    Raises:
        runner.LocalTunerRefusedError: The turn would be refused now.
    """
    clock_now = int(time.time()) if now is None else now
    spending = LocalTunerGates(
        context.storage, org_id=context.org_id, require_idle=False
    )
    with _admission(
        context, gates=spending, now=clock_now, stop_requested=None
    ) as admitted:
        store = admitted.store
        scan = _Scan(
            store,
            _utc_day(clock_now),
            clock_now,
            store.read_daily_profile_tuning_progress(day=_utc_day(clock_now)),
        )
        waiting = (
            next(iter(scan.candidates(None, admission_deadline)), None) is not None
        )
        if waiting:
            _refuse_if_late(admission_deadline)
            _refuse_if_gate_closed(admitted, include_allowance=True)
    _refuse_if_late(admission_deadline)
    return waiting


def profile_backlog(
    context: runner.LocalTunerContext, *, now: int | None = None
) -> int:
    """How many profile packets still wait in today's scan (the turn order).

    Counted like the playbook backlog: the candidates still due today, bounded
    by the same queue limit, reading at most ``BACKLOG_READ_LIMIT`` targets. A candidate is a target past today's cursor with
    an eligible input; a packet already decided on an earlier day still counts
    until a turn passes it. A storage without the profile store has none.

    Args:
        context (runner.LocalTunerContext): The org's request context.
        now (int | None): Unix-seconds clock override.

    Returns:
        int: Waiting packets, at most ``DEFAULT_QUEUE_LIMIT``.
    """
    store = _profile_store(context.storage)
    if store is None:
        return 0
    clock_now = int(time.time()) if now is None else now
    day = _utc_day(clock_now)
    scan = _Scan(
        store, day, clock_now, store.read_daily_profile_tuning_progress(day=day)
    )
    count = 0
    for _found in scan.candidates(None, max_reads=BACKLOG_READ_LIMIT):
        count += 1
        if count >= DEFAULT_QUEUE_LIMIT:
            break
    return count


__all__ = [
    "OUTCOME_INVALIDATED",
    "PROFILE_TUNER",
    "check_local_profile_turn",
    "profile_backlog",
    "run_local_profile_tuner_once",
    "settle_profile_decision",
]
