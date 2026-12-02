"""Run the playbook offline tuner on a single-org, single-project local install.

This is the local deployment's gate and sweep for the open-world tuner. It owns
no tuning logic: the attempt itself is ``offline_tuner.attempt_driver``
(build -> freeze -> complete), and the queue and progress records are
``offline_tuner.sweep_progress``. What this module adds is what a local install
needs around them:

* **One switch.** ``configurator.get_offline_tuner_config()`` gates every run,
  and the saved value is re-read before each model dispatch, so switching the
  tuner off stops a run that is already in flight before its next paid call.
* **No overlap.** Admission reads whether any attempt holds a live lease and
  freezes its own under an admission lock (an in-process lock per org plus a
  file lock beside the SQLite file, so a second server process on the same
  dataset is covered too). Once frozen, the attempt's own lease refuses every
  other admission until it terminalizes or lapses, so nothing in process memory
  has to outlive the request -- across the run-now route, the daily scheduler
  and other processes.
* **The same bounded choice as the hosted sweep.** One playbook per tick, taken
  from the head of the queue of playbooks without a progress record today.
* **Refusals before spending.** Disabled, already running, no embeddings, a
  pipeline that cannot be composed and a closed spending gate are all answered
  before any model call.
* **Spending rules.** Every physical model call goes through
  ``gates.LocalTunerGates.dispatch``: one tuner call in flight per dataset, a
  daily cap per tuner, an idle-user gate for scheduled runs, a five-hour pause
  after a provider rate limit and a Codex allowance floor (``gates.py``).

There is no governance, fleet or cutover step: a local install has one org and
one project, and SQLite holds every governance subject at epoch 0.

Entry points:
``begin_local_playbook_attempt`` / ``finish_local_playbook_attempt`` are the two
halves the run-now route calls (fast half in the request, paid half in the
background). ``run_local_offline_tuner_once`` runs both in one call; it is the
hook the daily scheduler (``scheduler.py``) calls.

Nothing here reads the environment or names a provider, host or model. The
generation model comes from the org config through the shared resolver, so any
model the install is configured with runs here, including host-CLI routes on a
subscription login with no API key.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast

from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from reflexio.models.config_schema import Config
from reflexio.profile_authoring_protocol import PROFILE_AUTHORING_POLICY
from reflexio.server.llm import ProviderRequestGuardError
from reflexio.server.llm.completion_io import completion_io_scope
from reflexio.server.llm.providers.embedding_service_provider import (
    EmbeddingUnavailableError,
)
from reflexio.server.ops_log import get_ops_logger
from reflexio.server.services.offline_tuner import attempt_driver as driver
from reflexio.server.services.offline_tuner.config import (
    TUNER_OUTCOME_LOG_LEVEL,
    OfflineTunerConfig,
)
from reflexio.server.services.offline_tuner.open_world_port import (
    OpenWorldSweepProgressStore,
)
from reflexio.server.services.offline_tuner.open_world_records import (
    EVIDENCE_REATTEMPT_PREFIX,
    RETRY_ELIGIBLE_OUTCOME,
    InFlightAttemptRow,
    SweepProgressRecord,
)
from reflexio.server.services.offline_tuner.sweep_progress import (
    playbooks_without_progress_today,
    record_tick_outcome,
)

from .gates import GATE_MESSAGES, GateRefusal, LocalTunerGates

logger = logging.getLogger(__name__)
_ops = get_ops_logger("offline_tuner")

#: Tick outcome labels. The shared ones (the ``ineligible_`` prefix and the
#: retry-eligible ``rate_limited``) come from ``open_world_records`` because the
#: queue read matches them; the rest mirror the hosted sweep's vocabulary so one
#: reader understands both.
OUTCOME_QUEUE_EMPTY = "queue_empty"
OUTCOME_FROZEN = "attempt_frozen"
OUTCOME_CONFLICT = "attempt_conflict"
OUTCOME_ERROR = "attempt_error"
OUTCOME_PUBLISHED = "published"
OUTCOME_ACCEPTED_WITHOUT_CANDIDATE = "accepted_without_candidate"
OUTCOME_ABSTAINED_PREFIX = "abstained_"
OUTCOME_TERMINAL_PREFIX = "terminal_failure_"
OUTCOME_OUTPUT_REJECTED = f"{OUTCOME_TERMINAL_PREFIX}output_rejected"

#: How many recent progress records the status read returns.
RECENT_TICK_LIMIT = 20

RefusalCode = Literal[
    "offline_tuner_disabled",
    "attempt_already_running",
    "needs_embeddings",
    "tuner_not_composed",
    "evidence_not_eligible",
    "admission_timed_out",
    "learning_held",
    "scheduler_stopping",
    "daily_cap_reached",
    "user_active",
    "rate_limit_paused",
    "codex_allowance_low",
    "codex_allowance_unknown",
]

#: The tuner name this module charges its calls to.
PLAYBOOK_TUNER = "playbook"

_REFUSAL_MESSAGES: dict[str, str] = {
    "offline_tuner_disabled": "Offline tuning is switched off.",
    "attempt_already_running": "A tuning attempt is already running.",
    "needs_embeddings": (
        "Tuning needs a working embedding provider, and none is "
        "serving. Configure or start embeddings, then run again."
    ),
    "tuner_not_composed": (
        "The playbook tuner cannot run with this configuration or storage."
    ),
    "evidence_not_eligible": (
        "The evidence for this playbook does not warrant a tuning attempt."
    ),
    "admission_timed_out": (
        "Starting the run took too long, so nothing was started. Try again."
    ),
    "learning_held": (
        "Learning is held on this dataset until its upgrade or recovery "
        "completes, so tuning cannot start."
    ),
    "scheduler_stopping": "The tuner's scheduler is stopping, so nothing started.",
    **GATE_MESSAGES,
}


class LocalTunerRefusedError(RuntimeError):
    """A run was refused before any model call. Nothing paid was started.

    ``code`` is the stable wire code; ``detail`` carries structured context
    (a playbook id, a selector reason) and never free text from user data.
    """

    def __init__(self, code: RefusalCode, *, detail: dict[str, Any] | None = None):
        self.code: RefusalCode = code
        self.detail: dict[str, Any] = dict(detail or {})
        super().__init__(_REFUSAL_MESSAGES[code])


class OfflineTunerSwitchConfigurator(Protocol):
    """The configurator reads a local run needs."""

    def get_offline_tuner_config(
        self, *, read_saved: bool = False
    ) -> OfflineTunerConfig: ...

    def get_config(self) -> Config: ...


class LocalTunerContext(Protocol):
    """What one org's local run is composed from (a ``RequestContext``)."""

    org_id: str
    storage: Any
    configurator: Any
    prompt_manager: Any


class OpenWorldTunerStatusReads(Protocol):
    """Durable reads the local runner and status surface need from storage.

    Deliberately NOT part of ``OpenWorldStoragePort``: the attempt path never
    calls these, so a storage that runs attempts need not implement them.
    """

    def load_in_flight_open_world_attempt(
        self, *, now: int
    ) -> InFlightAttemptRow | None: ...

    def list_open_world_sweep_progress(
        self, *, limit: int
    ) -> tuple[SweepProgressRecord, ...]: ...


@dataclass(frozen=True)
class LocalPlaybookAttempt:
    """A frozen attempt whose model calls have not run yet.

    Its live job lease is what keeps other runs out until it finishes, so an
    attempt that is never finished blocks new runs only until the lease lapses.
    """

    org_id: str
    playbook_id: int
    pipeline: driver.OpenWorldPipeline
    storage: Any
    freeze: driver.OpenWorldAttemptFreeze
    configurator: OfflineTunerSwitchConfigurator
    gates: LocalTunerGates

    @property
    def job_id(self) -> int:
        """The durable job this attempt froze."""
        return self.freeze.job_id


@dataclass(frozen=True)
class LocalTunerStart:
    """What the fast half decided: nothing to do, or an attempt to finish."""

    outcome: str
    attempt: LocalPlaybookAttempt | None = None


@dataclass(frozen=True)
class LocalTunerTickResult:
    """What one scheduled tick did. ``refused`` is set when nothing started."""

    outcome: str
    playbook_id: int | None = None
    job_id: int | None = None
    refused: RefusalCode | None = None


@dataclass(frozen=True)
class LocalTunerStatus:
    """The switch plus the playbook tuner's durable state."""

    enabled: bool
    running: InFlightAttemptRow | None
    remaining_today: int | None
    recent: tuple[SweepProgressRecord, ...]


_locks_guard = threading.Lock()
_org_locks: dict[str, threading.Lock] = {}


def _org_lock(org_id: str) -> threading.Lock:
    with _locks_guard:
        return _org_locks.setdefault(org_id, threading.Lock())


def _dataset_lock_path(storage: Any) -> str | None:
    """The cross-process run-lock file for a file-backed SQLite dataset."""
    db_path = getattr(storage, "db_path", None)
    if not isinstance(db_path, str) or db_path in ("", ":memory:"):
        return None
    if db_path.startswith("file:"):
        return None
    # Resolved, so every process naming the dataset through any symlink or
    # relative path shares one lock file.
    return f"{os.path.realpath(db_path)}.offline_tuner.lock"


@dataclass
class AdmissionLock:
    """Serializes admission for one dataset: this process's threads and others.

    Held only while one admission reads the in-flight lease and freezes; the
    frozen attempt's lease takes over from there.
    """

    thread_lock: threading.Lock
    file_lock: FileLock | None = None
    _held: bool = field(default=False, init=False)

    def try_acquire(self) -> bool:
        """Take both locks without waiting; take neither on failure."""
        if not self.thread_lock.acquire(blocking=False):
            return False
        if self.file_lock is not None:
            try:
                self.file_lock.acquire()
            except FileLockTimeout:
                self.thread_lock.release()
                return False
            except BaseException:
                self.thread_lock.release()
                raise
        self._held = True
        return True

    def release(self) -> None:
        """Release both locks; a second call is a no-op."""
        if not self._held:
            return
        self._held = False
        try:
            if self.file_lock is not None:
                self.file_lock.release()
        finally:
            self.thread_lock.release()


def _admission_lock(org_id: str, storage: Any) -> AdmissionLock:
    path = _dataset_lock_path(storage)
    return AdmissionLock(
        thread_lock=_org_lock(org_id),
        file_lock=(
            None if path is None else FileLock(path, blocking=False, thread_local=False)
        ),
    )


def _switch(context: LocalTunerContext) -> OfflineTunerSwitchConfigurator:
    configurator = context.configurator
    if not callable(getattr(configurator, "get_offline_tuner_config", None)):
        raise LocalTunerRefusedError("tuner_not_composed")
    return cast(OfflineTunerSwitchConfigurator, configurator)


def offline_tuner_enabled(context: LocalTunerContext) -> bool:
    """Whether the saved switch is on; a context with no switch reads as off.

    Args:
        context (LocalTunerContext): The org's request context.

    Returns:
        bool: The saved switch value.
    """
    try:
        switch = _switch(context)
    except LocalTunerRefusedError:
        return False
    return switch.get_offline_tuner_config(read_saved=True).enabled


def _status_reads(storage: Any) -> OpenWorldTunerStatusReads:
    if not all(
        callable(getattr(storage, name, None))
        for name in (
            "load_in_flight_open_world_attempt",
            "list_open_world_sweep_progress",
        )
    ):
        raise LocalTunerRefusedError("tuner_not_composed")
    return cast(OpenWorldTunerStatusReads, storage)


def _learning_open(storage: Any) -> bool:
    """Whether the dataset's durable learning authority admits learning now.

    Tuning publishes learned playbooks, so it is held whenever the dataset's
    one learning policy authority is absent, unreadable, sealed or armed, or
    holds a policy other than the one this SDK runs.
    """
    reader = getattr(storage, "read_learning_policy_authority", None)
    if not callable(reader):
        return False
    try:
        authority = reader()
    except Exception as exc:  # noqa: BLE001 - an unreadable authority holds learning
        logger.warning(
            "event=local_offline_tuner_authority_unreadable error_class=%s",
            type(exc).__name__,
        )
        return False
    return (
        authority is not None
        and getattr(authority, "phase", None) == "open"
        and getattr(authority, "active_policy", None) == PROFILE_AUTHORING_POLICY
    )


def _progress_store(storage: Any) -> Callable[[str], OpenWorldSweepProgressStore]:
    return lambda _org_id: cast(OpenWorldSweepProgressStore, storage)


def _record(
    *,
    org_id: str,
    storage: Any,
    playbook_id: int,
    outcome: str,
    job_id: int | None = None,
    coverage: tuple[int, int] | None = None,
    detail: str | None = None,
) -> None:
    record_tick_outcome(
        org_id=org_id,
        playbook_id=playbook_id,
        outcome=outcome,
        job_id=job_id,
        coverage=coverage,
        detail=detail,
        storage_for_org=_progress_store(storage),
    )


def _build_pipeline(
    context: LocalTunerContext,
    configurator: OfflineTunerSwitchConfigurator,
) -> driver.OpenWorldPipeline:
    storage = context.storage
    try:
        return driver.build_open_world_pipeline(
            org_id=context.org_id,
            storage=storage,
            prompt_manager=context.prompt_manager,
            # The model the live search index embeds with, as this storage
            # resolved it from the org config.
            embedding_model_resolver=lambda: getattr(
                storage, "embedding_model_name", None
            ),
            config=configurator.get_config(),
            _authorization=driver._GATED_COMPOSITION_TOKEN,  # noqa: SLF001 - this is the local gate
        )
    except Exception as exc:  # noqa: BLE001 - any composition fault is one refusal
        logger.log(
            TUNER_OUTCOME_LOG_LEVEL,
            "event=local_offline_tuner_refused org=%s reason=tuner_not_composed "
            "error_class=%s",
            context.org_id,
            type(exc).__name__,
        )
        raise LocalTunerRefusedError("tuner_not_composed") from exc


def _refuse_if_gate_closed(
    gates: LocalTunerGates, model: str | None, *, include_allowance: bool
) -> None:
    refusal: GateRefusal | None = gates.admission_refusal(
        PLAYBOOK_TUNER, model, include_allowance=include_allowance
    )
    if refusal is not None:
        raise LocalTunerRefusedError(refusal)


def _refuse_if_stopping(stop_requested: Callable[[], bool] | None) -> None:
    if stop_requested is not None and stop_requested():
        raise LocalTunerRefusedError("scheduler_stopping")


def begin_local_playbook_attempt(
    context: LocalTunerContext,
    *,
    now: int | None = None,
    admission_deadline: float | None = None,
    stop_requested: Callable[[], bool] | None = None,
    gates: LocalTunerGates | None = None,
) -> LocalTunerStart:
    """Run the fast half of one tick: gate, queue head, embeddings, freeze.

    Makes no model call. The returned attempt holds a live job lease, which
    refuses other admissions until ``finish_local_playbook_attempt``
    terminalizes it.

    Args:
        context (LocalTunerContext): The org's request context.
        now (int | None): Unix-seconds clock override.
        admission_deadline (float | None): A ``time.monotonic()`` instant
            after which nothing is frozen. A request passes one below its HTTP
            timeout, so a response that will never be sent cannot leave a
            frozen attempt behind; a scheduler passes none.
        stop_requested (Callable[[], bool] | None): The caller's shutdown
            signal, checked before the queue read, the embedding probe and
            the durable freeze, so a stopping scheduler freezes nothing.
        gates (LocalTunerGates | None): The spending rules the attempt's
            calls go through. ``None`` builds the run-now gates: every rule
            but the idle-user gate, because a run-now request is the user
            asking.

    Returns:
        LocalTunerStart: ``queue_empty`` with no attempt, or ``attempt_frozen``
        with the attempt to finish.

    Raises:
        LocalTunerRefusedError: The tuner is switched off, an attempt is already
            running, the dataset's learning authority holds learning,
            embeddings are unavailable, the pipeline cannot be composed,
            admission ran past its deadline, the caller is stopping, a
            spending gate is closed, or this playbook's evidence is not
            eligible.
    """
    configurator = _switch(context)
    if not configurator.get_offline_tuner_config(read_saved=True).enabled:
        raise LocalTunerRefusedError("offline_tuner_disabled")
    storage = context.storage
    if storage is None:
        raise LocalTunerRefusedError("tuner_not_composed")
    status_reads = _status_reads(storage)
    org_id = context.org_id
    if gates is None:
        gates = LocalTunerGates(storage, org_id=org_id, require_idle=False)
    lock = _admission_lock(org_id, storage)
    if not lock.try_acquire():
        raise LocalTunerRefusedError("attempt_already_running")
    try:
        if not _learning_open(storage):
            raise LocalTunerRefusedError("learning_held")
        clock = int(time.time()) if now is None else now
        in_flight = status_reads.load_in_flight_open_world_attempt(now=clock)
        if in_flight is not None:
            raise LocalTunerRefusedError(
                "attempt_already_running",
                detail={
                    "job_id": in_flight.job_id,
                    "user_playbook_id": in_flight.user_playbook_id,
                },
            )
        pipeline = _build_pipeline(context, configurator)
        model = driver.resolve_generation_model(pipeline)
        # The cheap gates (pause, cap, idle) before the queue read; the Codex
        # allowance, which launches the CLI, only once there is work to do.
        _refuse_if_gate_closed(gates, model, include_allowance=False)
        _refuse_if_stopping(stop_requested)
        queued = playbooks_without_progress_today(
            org_id, limit=1, storage_for_org=_progress_store(storage)
        )
        if not queued:
            return LocalTunerStart(outcome=OUTCOME_QUEUE_EMPTY)
        playbook_id = queued[0].playbook_id
        _refuse_if_gate_closed(gates, model, include_allowance=True)
        # The allowance read can take a while: the cheap gates again, so a
        # user who came back meanwhile costs no probe and no turn.
        _refuse_if_gate_closed(gates, model, include_allowance=False)
        # Before the probe: it can call the embedding provider.
        _refuse_if_stopping(stop_requested)
        try:
            # Publication embeds the successor, and it is the LAST step. Probe
            # first so no analyst call is paid for a run that cannot publish.
            pipeline.projector.preflight()
        except EmbeddingUnavailableError as exc:
            logger.log(
                TUNER_OUTCOME_LOG_LEVEL,
                "event=local_offline_tuner_refused org=%s reason=needs_embeddings "
                "error=%s",
                org_id,
                exc,
            )
            raise LocalTunerRefusedError("needs_embeddings") from exc
        # Again, right before the durable write: the probe can take a while,
        # and a seal in that window must not be followed by a new attempt.
        if not _learning_open(storage):
            raise LocalTunerRefusedError("learning_held")
        # Last, before the durable write that spends the playbook's turn: the
        # probe can take a while too.
        _refuse_if_gate_closed(gates, model, include_allowance=False)
        _refuse_if_stopping(stop_requested)
        # After every blocking read, so a slow one cannot carry the freeze
        # past the request's deadline.
        if admission_deadline is not None and time.monotonic() >= admission_deadline:
            raise LocalTunerRefusedError("admission_timed_out")
        try:
            freeze = driver.freeze_open_world_attempt(
                org_id=org_id,
                storage=storage,
                user_playbook_id=playbook_id,
                now=now,
                compaction_model=driver.resolve_compaction_model(pipeline),
                generation_model=driver.resolve_generation_model(pipeline),
                pipeline=pipeline,
            )
        except driver.OpenWorldAuthorityActivationError as exc:
            # Nothing was frozen; the qualified method could not take authority.
            raise LocalTunerRefusedError("tuner_not_composed") from exc
        except driver.OpenWorldAttemptNotEligibleError as exc:
            coverage = exc.coverage
            _record(
                org_id=org_id,
                storage=storage,
                playbook_id=playbook_id,
                outcome=f"{EVIDENCE_REATTEMPT_PREFIX}{exc.reason}",
                coverage=(
                    None
                    if coverage is None
                    else (coverage.numerator, coverage.denominator)
                ),
            )
            raise LocalTunerRefusedError(
                "evidence_not_eligible",
                detail={"reason": exc.reason, "user_playbook_id": playbook_id},
            ) from exc
        except driver.OpenWorldAttemptConflictError as exc:
            _record(
                org_id=org_id,
                storage=storage,
                playbook_id=playbook_id,
                outcome=OUTCOME_CONFLICT,
                job_id=exc.job_id,
            )
            raise LocalTunerRefusedError(
                "attempt_already_running",
                detail={"job_id": exc.job_id, "user_playbook_id": playbook_id},
            ) from exc
        # Recorded at once: the paid half follows, and a process that dies in
        # it must not leave the playbook looking untouched for today.
        _record(
            org_id=org_id,
            storage=storage,
            playbook_id=playbook_id,
            outcome=OUTCOME_FROZEN,
            job_id=freeze.job_id,
        )
        attempt = LocalPlaybookAttempt(
            org_id=org_id,
            playbook_id=playbook_id,
            pipeline=pipeline,
            storage=storage,
            freeze=freeze,
            configurator=configurator,
            gates=gates,
        )
        return LocalTunerStart(outcome=OUTCOME_FROZEN, attempt=attempt)
    finally:
        lock.release()


def _dispatch_only_while_enabled(
    configurator: OfflineTunerSwitchConfigurator,
    storage: Any,
    gates: LocalTunerGates,
    stop_requested: Callable[[], bool] | None = None,
    *,
    tuner: str = PLAYBOOK_TUNER,
    still_sendable: Callable[[], None] | None = None,
) -> Callable[[dict[str, Any], float, Callable[[], Any]], Any]:
    """A completion hook that re-reads the switch and authority per dispatch.

    ``tuner`` is the name the gates charge the call to; every local tuner's
    calls go through this one hook. ``still_sendable`` is the caller's own
    pre-send check (raises to refuse); it runs with the others, so also last,
    after the slow allowance read and the call-lock wait.

    It never alters the request: it either refuses before the provider is
    reached or calls the unchanged dispatch. Refused when the caller is
    shutting down, the saved switch is off or the dataset's learning
    authority stopped admitting learning; then the call goes through
    ``gates.dispatch``, which holds the dataset's call lock and refuses it
    when a spending gate is closed.
    """

    def admitted() -> None:
        if stop_requested is not None and stop_requested():
            raise ProviderRequestGuardError(
                "the tuner's scheduler is stopping; the model call was not made"
            )
        if not configurator.get_offline_tuner_config(read_saved=True).enabled:
            raise ProviderRequestGuardError(
                "offline tuning was switched off; the model call was not made"
            )
        if not _learning_open(storage):
            raise ProviderRequestGuardError(
                "dataset learning is held; the model call was not made"
            )
        if still_sendable is not None:
            still_sendable()

    def hook(
        params: dict[str, Any], hard_timeout: float, dispatch: Callable[[], Any]
    ) -> Any:
        # The call's own budget starts now: the reads below spend it too.
        deadline = time.monotonic() + max(0.0, hard_timeout)
        admitted()
        # Again inside the gates, after their slow allowance read; and the
        # stop flag last, under the call lock: every read above and in the
        # gates does I/O, and a change while they ran must still keep this
        # call from starting.
        return gates.dispatch(
            tuner,
            params,
            hard_timeout,
            dispatch,
            stop_requested,
            still_admitted=admitted,
            deadline=deadline,
        )

    return hook


def _stopped_or_switched_off(
    configurator: OfflineTunerSwitchConfigurator,
    stop_requested: Callable[[], bool] | None,
) -> bool:
    if stop_requested is not None and stop_requested():
        return True
    return not configurator.get_offline_tuner_config(read_saved=True).enabled


def outcome_label(result: driver.OpenWorldAttemptResult) -> str:
    """Name what the paid half did, keeping its three "nothings" apart.

    Args:
        result (driver.OpenWorldAttemptResult): The completed attempt.

    Returns:
        str: The progress label for this attempt.
    """
    # Before the terminal arm: a rate-limited attempt terminalizes as an
    # infrastructure failure on the job row, and only this label keeps its
    # playbook retry-eligible today.
    if result.rate_limited or result.policy_transition:
        return RETRY_ELIGIBLE_OUTCOME
    if result.decision is None and result.output_rejected:
        return OUTCOME_OUTPUT_REJECTED
    if result.decision is None:
        return f"{OUTCOME_TERMINAL_PREFIX}{result.terminal_reason}"
    if result.published:
        return OUTCOME_PUBLISHED
    if result.decision == "accept":
        return OUTCOME_ACCEPTED_WITHOUT_CANDIDATE
    return f"{OUTCOME_ABSTAINED_PREFIX}{result.abstain_reason}"


def finish_local_playbook_attempt(
    attempt: LocalPlaybookAttempt,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> str:
    """Run the paid half of one attempt and record its outcome.

    The runner converts analysis failures into durable terminal records, so an
    exception here is an infrastructure fault; it is recorded as
    ``attempt_error`` and re-raised.

    Args:
        attempt (LocalPlaybookAttempt): The attempt from the fast half.
        stop_requested (Callable[[], bool] | None): Checked before each model
            dispatch beside the switch; True refuses the call, so an owner
            that is shutting down starts no further paid call.

    Returns:
        str: The outcome label recorded for this attempt.
    """
    hook = _dispatch_only_while_enabled(
        attempt.configurator, attempt.storage, attempt.gates, stop_requested
    )
    sent: list[bool] = []
    # Read when the hook refuses an unsent call, not when the attempt ends:
    # the switch may be back on by then, or go off after another failure.
    withheld: list[bool] = []

    def recording_hook(
        params: dict[str, Any], hard_timeout: float, dispatch: Callable[[], Any]
    ) -> Any:
        def send() -> Any:
            sent.append(True)
            return dispatch()

        def send_within(seconds: float) -> Any:
            sent.append(True)
            within = getattr(dispatch, "within", None)
            return within(seconds) if callable(within) else dispatch()

        send.within = send_within  # type: ignore[attr-defined]
        try:
            return hook(params, hard_timeout, send)
        except BaseException:
            if not sent and _stopped_or_switched_off(
                attempt.configurator, stop_requested
            ):
                withheld.append(True)
            raise

    try:
        with completion_io_scope(recording_hook):
            result = driver.complete_open_world_attempt(
                pipeline=attempt.pipeline,
                storage=attempt.storage,
                freeze=attempt.freeze,
                # One project per local org, so the org names it.
                project_id=lambda: attempt.org_id,
            )
    except Exception:
        _record(
            org_id=attempt.org_id,
            storage=attempt.storage,
            playbook_id=attempt.playbook_id,
            outcome=OUTCOME_ERROR,
            job_id=attempt.job_id,
        )
        raise
    label = outcome_label(result)
    if result.decision is None and withheld and not sent:
        # Switched off or stopping before the first model call: no model was
        # asked, so the playbook stays eligible, as after a rate limit.
        label = RETRY_ELIGIBLE_OUTCOME
    _record(
        org_id=attempt.org_id,
        storage=attempt.storage,
        playbook_id=attempt.playbook_id,
        outcome=label,
        job_id=result.job_id,
        detail=result.failure_detail,
    )
    _ops.info(
        "event=local_offline_tuner_attempt org=%s user_playbook_id=%s "
        "job_id=%s outcome=%s",
        attempt.org_id,
        attempt.playbook_id,
        result.job_id,
        label,
    )
    return label


def run_local_offline_tuner_once(
    context: LocalTunerContext,
    *,
    tuner: Literal["playbook"] = "playbook",
    now: int | None = None,
    stop_requested: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.time,
) -> LocalTunerTickResult:
    """Take one playbook's turn, start to finish, on the caller's thread.

    The daily scheduler's entry point. A refusal is returned rather than
    raised, because a scheduler has no caller to answer. The scheduler calls
    this once per tick, so today's queue drains across ticks until the outcome
    is ``queue_empty``. Every spending gate applies, the idle-user gate
    included.

    Args:
        context (LocalTunerContext): The org's request context.
        tuner (Literal["playbook"]): Which tuner to run.
        now (int | None): Unix-seconds clock override for the fast half.
        stop_requested (Callable[[], bool] | None): The caller's shutdown
            signal, checked during admission and before each model dispatch.
        clock (Callable[[], float]): The gates' Unix-seconds clock (the
            UTC day calls are charged to, the idle window, the pause).

    Returns:
        LocalTunerTickResult: What this tick did.
    """
    if tuner != "playbook":
        raise ValueError(f"unknown offline tuner: {tuner!r}")
    gates = LocalTunerGates(
        context.storage, org_id=context.org_id, require_idle=True, clock=clock
    )
    try:
        start = begin_local_playbook_attempt(
            context, now=now, stop_requested=stop_requested, gates=gates
        )
    except LocalTunerRefusedError as exc:
        return LocalTunerTickResult(
            outcome="refused",
            playbook_id=exc.detail.get("user_playbook_id"),
            job_id=exc.detail.get("job_id"),
            refused=exc.code,
        )
    attempt = start.attempt
    if attempt is None:
        return LocalTunerTickResult(outcome=start.outcome)
    label = finish_local_playbook_attempt(attempt, stop_requested=stop_requested)
    return LocalTunerTickResult(
        outcome=label, playbook_id=attempt.playbook_id, job_id=attempt.job_id
    )


def playbook_backlog(context: LocalTunerContext) -> int:
    """How many playbooks still have a turn today (the scheduler's ordering).

    Args:
        context (LocalTunerContext): The org's request context.

    Returns:
        int: Playbooks in today's queue.
    """
    return len(
        playbooks_without_progress_today(
            context.org_id, storage_for_org=_progress_store(context.storage)
        )
    )


def local_offline_tuner_status(
    context: LocalTunerContext, *, now: int | None = None
) -> LocalTunerStatus:
    """Read the switch, any running attempt, today's queue and recent ticks.

    Each storage read degrades on its own failure, so one unreadable surface
    never blanks the others. ``remaining_today`` answers ``None`` rather than
    0 when unread, because 0 means "every playbook had its turn".

    Args:
        context (LocalTunerContext): The org's request context.
        now (int | None): Unix-seconds clock override.

    Returns:
        LocalTunerStatus: The status read model.
    """
    enabled = offline_tuner_enabled(context)
    storage = context.storage
    try:
        reads = _status_reads(storage)
    except LocalTunerRefusedError:
        return LocalTunerStatus(
            enabled=enabled, running=None, remaining_today=None, recent=()
        )
    clock = int(time.time()) if now is None else now
    try:
        running = reads.load_in_flight_open_world_attempt(now=clock)
    except Exception:  # noqa: BLE001 - a degraded field must not fail the read
        logger.warning("local offline tuner in-flight read failed", exc_info=True)
        running = None
    try:
        remaining: int | None = len(
            playbooks_without_progress_today(
                context.org_id, storage_for_org=_progress_store(storage)
            )
        )
    except Exception:  # noqa: BLE001 - unknown is not zero
        logger.warning("local offline tuner queue read failed", exc_info=True)
        remaining = None
    try:
        recent = reads.list_open_world_sweep_progress(limit=RECENT_TICK_LIMIT)
    except Exception:  # noqa: BLE001 - a degraded field must not fail the read
        logger.warning("local offline tuner progress read failed", exc_info=True)
        recent = ()
    return LocalTunerStatus(
        enabled=enabled, running=running, remaining_today=remaining, recent=recent
    )


__all__ = [
    "OUTCOME_FROZEN",
    "OUTCOME_QUEUE_EMPTY",
    "PLAYBOOK_TUNER",
    "LocalPlaybookAttempt",
    "AdmissionLock",
    "LocalTunerContext",
    "LocalTunerRefusedError",
    "LocalTunerStart",
    "LocalTunerStatus",
    "LocalTunerTickResult",
    "OpenWorldTunerStatusReads",
    "RefusalCode",
    "begin_local_playbook_attempt",
    "finish_local_playbook_attempt",
    "local_offline_tuner_status",
    "offline_tuner_enabled",
    "outcome_label",
    "playbook_backlog",
    "run_local_offline_tuner_once",
]
