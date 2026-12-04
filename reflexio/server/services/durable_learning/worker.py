"""Bounded execution of durable sliding windows with renewable user leases."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, assert_never

from reflexio.server.api_endpoints.request_context import RequestContext
from reflexio.server.background_work import (
    background_work,
    report_background_failure,
    report_background_success,
)
from reflexio.server.env_utils import env_str
from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
from reflexio.server.operation_limiter import operation_limit_value
from reflexio.server.operational_metrics import record_health
from reflexio.server.services.durable_learning.window_disposition import (
    DeferSetup,
    HoldInput,
    ParkNow,
    ProviderWait,
    Recompute,
    Retry,
    Suspend,
    TransitionHeld,
    YieldTurn,
    classify_window_failure,
)
from reflexio.server.services.durable_learning.window_executor import (
    WindowExecutor,
    WindowInputsDeletedError,
)
from reflexio.server.services.storage.storage_base import AgentRunRecord, BaseStorage
from reflexio.server.services.storage.storage_base._extraction_stream import (
    MAX_EXTRACTION_WINDOW_ATTEMPTS,
    PROVIDER_WAIT_PREFIX,
    SKIPPABLE_HOLDS,
    LeaseLostError,
    Window,
    WindowEffectsDeletedError,
)
from reflexio.server.work_scope import WorkScope, WorkScopeError, bind_work_scope

logger = logging.getLogger(__name__)
if TYPE_CHECKING:
    from reflexio.server.services.durable_learning.selected_learning import (
        SelectedLearningResult,
    )
_budget_lock = threading.Lock()
_budget: threading.BoundedSemaphore | None = None

_VIA = "<-"
# One coordinate, INCLUDING its ``:line`` suffix, which is never sacrificed.
_POSITION_MAX = 59
# Two coordinates joined by ``_VIA``. This bound is structural rather than a
# trailing slice: a blind prefix cut lands mid-coordinate and strips the very
# line number the field exists to carry, leaving something that reads as
# diagnosed while pointing nowhere.
_LOCATOR_MAX = 2 * _POSITION_MAX + len(_VIA)


def _first_party_roots(module_file: str) -> tuple[str, ...]:
    """Package-root prefixes for each spelling a deployment may import through.

    ``co_filename`` keeps the path a module was imported *as*, so a release
    that imports through a ``current``-style symlink produces symlinked frame
    paths. Resolving only our own side would then match nothing and reject
    every first-party frame - silently, everywhere, for the life of the
    deployment. Keep both spellings and accept either.
    """
    # ``.absolute()``, never ``.resolve()``: resolving here would discard the
    # as-imported spelling, which is the whole point of keeping both.
    package = Path(module_file).absolute().parents[3]
    spellings = {package, package.resolve()}
    return tuple(sorted(str(path) + os.sep for path in spellings))


# Used only to tell our own frames from a dependency's; never rendered itself.
_FIRST_PARTY_ROOTS = _first_party_roots(__file__)


def _tb_positions(exc: BaseException) -> list[tuple[str, int]]:
    """Walk the traceback for code positions only.

    Deliberately not ``traceback.extract_tb``: that populates each frame's
    ``.line`` by reading the source file, which both costs disk I/O on a
    failure path and puts source text on an object we hand to a logger.
    ``co_filename`` and ``tb_lineno`` are integers and paths, nothing else.
    """
    positions: list[tuple[str, int]] = []
    tb = exc.__traceback__
    while tb is not None:
        positions.append((tb.tb_frame.f_code.co_filename, tb.tb_lineno))
        tb = tb.tb_next
    return positions


def _position(filename: str, lineno: int) -> str:
    """``parent/file.py:12`` - bounded, and enough to disambiguate.

    One component would be ambiguous in this tree (``sqlite_storage`` and
    ``storage_base`` both hold an ``_extraction_stream.py``); two is enough,
    and keeps an absolute container path out of the field.

    Should even two components overrun the budget, the PATH is elided from the
    left and marked with ``~``, so that the tail identifying the file and the
    ``:line`` both survive. A truncated coordinate must still name a line.
    """
    suffix = f":{lineno}"
    path = "/".join(Path(filename).parts[-2:])
    budget = max(_POSITION_MAX - len(suffix), 0)
    if len(path) > budget:
        path = ("~" + path[len(path) - budget + 1 :]) if budget > 1 else ""
    return path + suffix


def root_cause(exc: BaseException) -> BaseException:
    """The innermost exception of an explicit ``raise ... from`` chain.

    Only ``__cause__`` is followed. An implicit ``__context__`` is a different
    failure that happened while handling this one, and ``raise ... from None``
    deliberately severs the chain; neither is where the wrapper came from.
    """
    from reflexio.server.llm.failure import exception_chain

    current = exc
    for cause in exception_chain(exc, include_context=False):
        current = cause
    return current


def exception_locator(exc: BaseException) -> str:
    """Where an exception came from, as source coordinates and nothing else.

    A file path and line number are *our* coordinates, so unlike an exception
    message they can never carry customer content. That is what makes this
    safe to log and to store where ``str(exc)`` is not.

    A wrapper raised ``from`` another exception is located at its root cause
    (:func:`root_cause`): ``raise Wrapper(...) from exc`` otherwise reports the
    wrapping line for every failure it wraps, which says nothing. The class
    name logged beside the locator still names the wrapper.

    The raise site is reported first. When it lands inside a dependency the
    innermost first-party frame is appended after ``<-``, because
    ``pydantic/main.py:210`` alone does not say which of our calls provoked
    it. When the two coincide only one is emitted.

    Every coordinate returned names a line: each half is bounded on its own,
    so the composition cannot overrun and need not be sliced afterwards.
    """
    cause = root_cause(exc)
    if cause is not exc and cause.__traceback__ is not None:
        return _single_locator(cause)
    return _single_locator(exc)


def _single_locator(exc: BaseException) -> str:
    positions = _tb_positions(exc)
    if not positions:
        return "unknown"
    raised = _position(*positions[-1])
    for filename, lineno in reversed(positions):
        if filename.startswith(_FIRST_PARTY_ROOTS):
            ours = _position(filename, lineno)
            if ours != raised:
                raised = f"{raised}{_VIA}{ours}"
            break
    return raised


def exception_detail(exc: BaseException) -> str:
    """The same bounded, value-free diagnostic at every worker boundary."""
    return f"error={type(exc).__name__} at={exception_locator(exc)}"


@contextmanager
def _admitted_window_write(storage: BaseStorage, window: Window) -> Iterator[None]:
    """Rebind ``window``'s failed execution admission and open a business write.

    The executor's own binding has ended by the time a failure is handled; the
    write is fenced against the revision that execution ran under, so a seal or
    reopen since then refuses it.
    """
    from reflexio.server.services.durable_learning.learning_admission import (
        LearningWork,
        failed_learning_work_scope,
        learning_business_write,
    )

    work = LearningWork(
        storage.org_id, window.project_id, window.user_id, "window", window.window_id
    )
    with failed_learning_work_scope(storage, work), learning_business_write(storage):
        yield


def _user_ref(user_id: str) -> str:
    """Stable, value-free handle for a user in a failure scope.

    Scopes are printed in log lines, and this worker keeps customer identifiers
    out of them, so a scope names the user by a short hash rather than the id.
    """
    return hashlib.sha256(user_id.encode()).hexdigest()[:12]


def _report_turn_failure(
    org_id: str,
    user_id: str,
    exc: Exception,
    *,
    readiness_deferred: bool = False,
) -> None:
    """One reporting owner for the claimed user's completion-bound streak."""
    report_background_failure(
        logger,
        "extraction_readiness_deferred"
        if readiness_deferred
        else "extraction_turn_failed",
        exc,
        scope=f"durable-learning-turn:{org_id}:{_user_ref(user_id)}",
        detail=exception_detail,
        org_id=org_id,
        stage="readiness" if readiness_deferred else "claimed",
    )


@dataclass
class _TurnRecord:
    """What one turn did, for the caller that reports its outcome.

    ``completed`` is True only when the claimed user's extraction finished:
    every pending effect delivered, or the window executed (or invalidated
    because its inputs were deleted). A turn that deferred setup, scheduled a
    retry, lost its lease or found nothing to prepare returns normally but
    did not complete, and must not end that user's failure streak.
    """

    user_id: str | None = None
    completed: bool = False
    phase: str = "prepare"
    outcome: str = "setup_failure"
    project_id: str | None = None


def worker_count() -> int:
    return max(
        1,
        int(
            env_str(
                "REFLEXIO_PUBLISH_LEARNING_WORKERS",
                str(operation_limit_value("publish")),
            )
        ),
    )


def _reserve() -> bool:
    global _budget
    with _budget_lock:
        if _budget is None:
            _budget = threading.BoundedSemaphore(worker_count())
    return _budget.acquire(blocking=False)


def _release() -> None:
    if _budget is not None:
        _budget.release()


class DurableLearningWorker:
    def __init__(
        self,
        request_context_factory: Callable[[str], RequestContext],
        *,
        instance_id: str | None = None,
    ):
        self._factory = request_context_factory
        self._instance_id = instance_id or uuid.uuid4().hex
        from reflexio.server.services.durable_learning.financial_delivery import (
            FinancialDeliverySweep,
        )

        self._financial_delivery = FinancialDeliverySweep()
        from reflexio.server.services.durable_learning.resume_selection import (
            ResumeSelection,
        )

        self._resume_selection = ResumeSelection()

    def start_org(self, org_id: str, lease_seconds: int) -> bool:
        """Reserve capacity BEFORE a thread may claim one user."""
        if not _reserve():
            return False
        try:
            threading.Thread(
                target=self._reserved_turn,
                args=(org_id, lease_seconds),
                daemon=True,
                name="reflexio-extraction-window",
            ).start()
        except Exception:
            _release()
            raise
        return True

    def drain_org(self, org_id: str, batch_size: int, lease_seconds: int) -> int:
        """Synchronous harness entry point; each turn claims one runnable user."""
        completed = 0
        for _ in range(batch_size):
            if not _reserve():
                break
            completed += self._reserved_turn(org_id, lease_seconds)
        return completed

    def run_selected_turn(self, context: RequestContext) -> SelectedLearningResult:
        """One exact previewed opportunity using normal capacity/lease owners."""
        from reflexio import durable_learning_policy
        from reflexio.server.services.durable_learning.selected_learning import (
            SelectedLearningResult,
            current_selected_learning,
        )

        selection = current_selected_learning()
        if selection is None:
            raise ValueError("A selected worker turn requires its preview")
        digest = selection.fingerprint()
        if not _reserve():
            return SelectedLearningResult("held", digest, "execution_capacity_busy")
        record = _TurnRecord()
        try:
            self._turn(
                context.org_id,
                durable_learning_policy.resolve_user_lease_seconds(),
                record,
            )
        finally:
            _release()
        if record.outcome == "skipped":
            # Closed without learning: final, and not retriable as held work.
            return SelectedLearningResult(
                "completed", digest, "selected_window_skipped"
            )
        return SelectedLearningResult(
            "completed" if record.completed else "held",
            digest,
            "selected_work_completed"
            if record.completed
            else "selected_work_not_completed",
        )

    @background_work()
    def _reserved_turn(self, org_id: str, lease_seconds: int) -> int:
        # Two units, two streaks. Before a claim the unit is the org's claim
        # (context + claim query), retried by the next poll. After a claim it
        # is that USER's turn: an escaping failure leaves the lease to expire
        # and the same user is claimed again. An org-wide turn scope let any
        # other user's turn -- or an idle poll -- clear a stuck user's streak.
        record = _TurnRecord()
        try:
            completed = self._turn(org_id, lease_seconds, record)
        except Exception as exc:
            if record.user_id is not None:
                _report_turn_failure(org_id, record.user_id, exc)
            else:
                report_background_failure(
                    logger,
                    "extraction_turn_failed",
                    exc,
                    scope=f"durable-learning-claim:{org_id}",
                    detail=exception_detail,
                    org_id=org_id,
                    stage="claim",
                )
            return 0
        finally:
            _release()
        # Only a turn that actually completed ends the user's streak: one that
        # swallowed a failure (setup deferred, window retried, effect retried)
        # returns normally too.
        if record.user_id is not None and record.completed:
            user_id = record.user_id
            report_background_success(
                f"durable-learning-turn:{org_id}:{_user_ref(user_id)}"
            )
        return completed

    @staticmethod
    def _handle_window_failure(
        storage: BaseStorage, window: Window, token: str, exc: Exception
    ) -> str:
        """Execute :func:`classify_window_failure`'s verdict for ``exc``."""
        match classify_window_failure(exc):
            case TransitionHeld():
                # Preserve saved output and actual physical compute charges.
                storage.yield_extraction_turn(window.user_id, token)
                record_health("learning.transition_held", 1, kind="counter")
                return "transition_held"
            case YieldTurn():
                # Preserve the cached computation/journal and all window budgets.
                # Existing class/turn scheduling owns the next attempt, not a new
                # timer or a readiness delay borrowed for unrelated contention.
                storage.yield_extraction_turn(window.user_id, token)
                record_health("worker.retries", phase="input_busy")
                return "input_busy"
            case DeferSetup():
                # Dependency admission has not failed the logical extraction.
                # Keep its window/output and ordinary retry budget intact. This
                # existing token-CAS cannot change a replacement owner's schedule;
                # _turn's finally still releases only this token.
                storage.defer_extraction_setup(window.user_id, token)
                _report_turn_failure(
                    storage.org_id, window.user_id, exc, readiness_deferred=True
                )
                record_health("worker.retries", phase="readiness")
                return "readiness_deferred"
            case Suspend():
                storage.suspend_extraction(window, token)
                return "suspended"
            case Recompute():
                # Retrying the cached computation would re-validate the same
                # stale witnesses forever; discard it so the next attempt
                # recomputes.
                logger.warning(
                    "Extraction outcome discarded for recompute kind=%s reason=%s error=%s at=%s",
                    window.kind,
                    "computation_evidence_changed",
                    type(exc).__name__,
                    exception_locator(exc),
                )
                storage.discard_extraction_computation(window, token)
                record_health("worker.computation_discards", extractor=window.kind)
                return "input_budget_failure"
            case HoldInput() as hold:
                return DurableLearningWorker._hold_input(
                    storage, window, token, exc, hold
                )
            case ProviderWait(delay_seconds=wait):
                return DurableLearningWorker._wait_for_provider(
                    storage, window, token, exc, wait
                )
            case ParkNow():
                return DurableLearningWorker._retry_window(
                    storage, window, token, exc, park=True
                )
            case Retry():
                return DurableLearningWorker._retry_window(storage, window, token, exc)
            case unreachable:
                assert_never(unreachable)

    @staticmethod
    def _hold_input(
        storage: BaseStorage,
        window: Window,
        token: str,
        exc: Exception,
        hold: HoldInput,
    ) -> str:
        """Persist ``hold.reason``; log and count the accurate ``hold.label``.

        A capacity hold (``input_budget_exceeded``) is not persisted: resending
        the window cannot fit, so it is skipped and the user's later inputs run
        (:meth:`_skip_window`). Every other hold, and a legacy window storage
        will not skip, keeps the cursor.
        """
        if hold.label in SKIPPABLE_HOLDS:
            outcome = DurableLearningWorker._skip_window(
                storage, window, token, exc, hold
            )
            if outcome is not None:
                return outcome
        parked = storage.fail_extraction_input_budget(
            window, token, hold.reason, park=hold.park
        )
        if parked and hold.reason == "input_budget_configuration_error":
            # Parked until an operator re-arms it, so this logs once per
            # park rather than on every backoff retry.
            logger.error(
                "Extraction input parked kind=%s reason=%s status_reason=%s "
                "error=%s at=%s",
                window.kind,
                hold.label,
                hold.reason,
                type(exc).__name__,
                exception_locator(exc),
            )
        else:
            logger.warning(
                "Extraction input held kind=%s reason=%s status_reason=%s "
                "error=%s at=%s",
                window.kind,
                hold.label,
                hold.reason,
                type(exc).__name__,
                exception_locator(exc),
            )
        record_health("worker.input_budget_failures", reason=hold.label)
        return "input_budget_failure"

    @staticmethod
    def _skip_window(
        storage: BaseStorage,
        window: Window,
        token: str,
        exc: Exception,
        hold: HoldInput,
    ) -> str | None:
        """Close a window the input budget can never fit; nothing is learned.

        The close is a learning business write: it rechecks the admitted
        learning revision in the same transaction, so a sealed dataset or a
        changed grant leaves the window intact and the turn yields, as for any
        held transition. Only the class and source coordinates are logged and
        stored; messages may contain customer content. None when storage keeps
        the window (an unowned legacy window), which is then held as before.
        """
        from reflexio.server.services.durable_learning.learning_admission import (
            learning_transition_is_held,
        )

        error = f"{type(exc).__name__}@{exception_locator(exc)}"
        try:
            with _admitted_window_write(storage, window):
                skipped = storage.skip_extraction_window(
                    window, token, hold.reason, error
                )
        except Exception as fenced:
            if not learning_transition_is_held(fenced):
                raise
            storage.yield_extraction_turn(window.user_id, token)
            record_health("learning.transition_held", 1, kind="counter")
            return "transition_held"
        if not skipped:
            return None
        logger.warning(
            "event=extraction_window_skipped kind=%s reason=%s error=%s inputs=%d",
            window.kind,
            hold.reason,
            error,
            sum(1 for m in window.manifest if m["seq"] > window.predecessor),
        )
        record_health("worker.windows_skipped", reason=hold.reason)
        return "skipped"

    @staticmethod
    def _retry_window(
        storage: BaseStorage,
        window: Window,
        token: str,
        exc: Exception,
        *,
        park: bool = False,
    ) -> str:
        """The window's own failure: a charged retry, parked at the ceiling.

        ``park`` parks it now: no retry can change the failure.
        """
        where = exception_locator(exc)
        logger.warning(
            "Extraction window failed kind=%s error=%s at=%s",
            window.kind,
            type(exc).__name__,
            where,
        )
        # Only class/source coordinates are stored; messages may contain customer
        # content. An already committed window retries its durable effects.
        try:
            parked = storage.retry_extraction(
                window,
                token,
                f"{type(exc).__name__}@{where}",
                **({"park": True} if park else {}),
            )
        except LeaseLostError:
            storage.retry_extraction_effects(window)
            record_health("worker.retries", phase="effects")
            return "failure"
        if parked:
            # Held until an operator re-arms it, so this logs once per park
            # rather than once per backoff retry.
            if park:
                logger.error(
                    "Extraction window parked on a replayed saved failure "
                    "kind=%s error=%s cause=%s at=%s",
                    window.kind,
                    type(exc).__name__,
                    type(root_cause(exc)).__name__,
                    where,
                )
            else:
                logger.error(
                    "Extraction window parked after %d attempts kind=%s error=%s "
                    "cause=%s at=%s",
                    MAX_EXTRACTION_WINDOW_ATTEMPTS,
                    window.kind,
                    type(exc).__name__,
                    type(root_cause(exc)).__name__,
                    where,
                )
            return "parked"
        record_health("worker.retries", phase="window")
        return "failure"

    @staticmethod
    def _wait_for_provider(
        storage: BaseStorage, window: Window, token: str, exc: Exception, wait: float
    ) -> str:
        """The provider is down for everyone: wait for it, spending no attempt.

        Only a window that fails while the provider serves other calls is
        charged (the ordinary path below), so an outage of any length never
        parks work, and a window that fails on its own still does.
        """
        where = exception_locator(exc)
        # INFO, not WARNING: every waiting window logs this once per retry, so
        # an outage repeats it thousands of times. The breaker already logs the
        # outage itself at WARNING (``event=provider_circuit_opened`` /
        # ``_reopened``).
        logger.info(
            "Extraction window waiting for provider kind=%s retry_in_seconds=%.0f "
            "error=%s at=%s",
            window.kind,
            wait,
            type(exc).__name__,
            where,
        )
        try:
            storage.retry_extraction(
                window,
                token,
                f"{PROVIDER_WAIT_PREFIX}{type(exc).__name__}@{where}",
                wait_seconds=wait,
            )
        except LeaseLostError:
            storage.retry_extraction_effects(window)
            record_health("worker.retries", phase="effects")
            return "failure"
        record_health("worker.retries", phase="provider_wait")
        return "provider_wait"

    @staticmethod
    def _run_owned_resume(
        context: RequestContext, adopted: AgentRunRecord, *, finalization: bool
    ) -> bool:
        from reflexio.server.services.extraction.resume_worker import (
            ExtractionResumeWorker,
        )
        from reflexio.server.services.storage.storage_base import AgentRunStatus

        with bind_work_scope(WorkScope(context.org_id, adopted.project_id)):
            resumed = ExtractionResumeWorker(
                request_context=context
            )._execute_owned_claim(
                adopted,
                finalization_retry=finalization,
                pending_config=context.configurator.get_config().pending_tool_call_config,
                selection=None,
            )
        return (
            resumed.status
            in (
                AgentRunStatus.FINALIZED,
                AgentRunStatus.FINALIZED_PENDING_TOOL,
                AgentRunStatus.CANCELLED,
            )
            and resumed.claimed_by == adopted.claimed_by
        )

    def _execute_owned_opportunity(
        self,
        context: RequestContext,
        storage: BaseStorage,
        user_id: str,
        token: str,
        record: _TurnRecord,
    ) -> int:
        """The same admitted execution path for window and resume-only users."""
        from reflexio.lib._base import create_generation_litellm_client

        org_id = context.org_id
        record.phase = "selection"
        work_class, adopted = self._resume_selection.select_owned(
            context, user_id=user_id, token=token, worker_id=self._instance_id
        )
        if work_class is None:
            record.outcome = "selection_changed"
            return 0
        if work_class != "learning":
            record.phase = f"resume_{work_class}"
            record.project_id = adopted.project_id if adopted is not None else None
            record.outcome = "selection_refused"
            if adopted is None:
                return 0
            record.outcome = "failure"
            record.completed = self._run_owned_resume(
                context, adopted, finalization=work_class == "finalization"
            )
            record.outcome = "success" if record.completed else "deferred"
            return 1
        record.phase = "prepare"
        from reflexio.server.services.durable_learning.selected_learning import (
            current_selected_learning,
            selected_existing_window,
        )

        selection = current_selected_learning()
        if selection is not None and selection.effects_only:
            from reflexio.server.services.durable_learning.selected_learning import (
                selected_existing_effects,
            )

            effect_window, effects = selected_existing_effects(context)
            record.phase, record.project_id, record.outcome = (
                "effects",
                effect_window.project_id,
                "failure",
            )
            try:
                WindowExecutor(
                    context, create_generation_litellm_client(context)
                ).deliver(effect_window, effects, token=token)
            except WindowEffectsDeletedError:
                record.outcome = "cancelled"
                return 0
            except Exception:
                storage.retry_extraction_effects(effect_window)
                raise
            record.completed, record.outcome = True, "success"
            return 1
        if selection is not None:
            window = selected_existing_window(context)
        else:
            for effect_window, effects in storage.pending_extraction_effects(
                user_id=user_id, token=token
            ):
                record.phase = "effects"
                record.outcome = "failure"
                with bind_work_scope(
                    WorkScope(
                        org_id=org_id, project_id=effect_window.project_id or None
                    )
                ):
                    try:
                        WindowExecutor(
                            context, create_generation_litellm_client(context)
                        ).deliver(effect_window, effects, token=token)
                        record.outcome = "success"
                    except WindowEffectsDeletedError:
                        record.outcome = "cancelled"
                        return 0
                    except Exception as exc:
                        record.outcome = (
                            "lease_lost"
                            if isinstance(exc, LeaseLostError)
                            else "failure"
                        )
                        storage.retry_extraction_effects(effect_window)
                        record_health("worker.retries", phase=record.phase)
                        # Log-only, unlike the window handler below: the effects
                        # retry has no error column to widen -
                        # ``retry_extraction_effects`` stores only a due time.
                        logger.warning(
                            "Extraction effects will retry org_id=%s error=%s at=%s",
                            org_id,
                            type(exc).__name__,
                            exception_locator(exc),
                        )
                # One effect window per turn; it completed only if delivered.
                record.completed = record.outcome == "success"
                return 1
            window = storage.prepare_extraction(user_id, token)
            if window is None:
                record.outcome = "idle"
                return 0
        record.phase = "window"
        record.outcome = "failure"
        record.project_id = window.project_id
        with bind_work_scope(
            WorkScope(org_id=org_id, project_id=window.project_id or None)
        ):
            executor_class = WindowExecutor
            if selection is not None:
                parent = storage.get_agent_run(f"window:{window.window_id}")
                version = (
                    parent.generation_request_snapshot.get("overflow", {}).get(
                        "version"
                    )
                    if parent
                    else None
                )
                if version == 2:
                    from reflexio.server.services.durable_learning.profile_package_executor import (
                        ProfilePackageWindowExecutor,
                    )

                    executor_class = ProfilePackageWindowExecutor
                # Validated ordinary-v1 selections retain the normal executor;
                # exact selected admission rechecks the original descriptor.
                elif version != 1 or not isinstance(
                    parent.generation_request_snapshot.get(
                        "ordinary_profile_preparation"
                    )
                    if parent
                    else None,
                    dict,
                ):
                    raise ExtractionInputIntegrityError(
                        "Selected extraction consumer unavailable"
                    )
            executor = executor_class(
                context, create_generation_litellm_client(context)
            )
            try:
                executor.execute(window, token)
                record.outcome = "success"
            except WindowInputsDeletedError:
                storage.invalidate_extraction(window, token)
                record.outcome = "invalidated"
            except LeaseLostError:
                record.outcome = "lease_lost"
                return 0
            except Exception as exc:
                record.outcome = self._handle_window_failure(
                    storage, window, token, exc
                )
                return 0
        # Reached only when the window executed or was invalidated.
        record.completed = True
        return 1

    def _turn(
        self, org_id: str, lease_seconds: int, record: _TurnRecord | None = None
    ) -> int:
        """Claim one runnable user and run its turn.

        Args:
            org_id (str): The org to claim from.
            lease_seconds (int): Lease length for the claim.
            record (_TurnRecord | None): Receives the claimed user id and
                whether the extraction completed, so the caller can attribute
                a failure that escapes after the claim and report success
                only for a completed turn.

        Returns:
            int: 1 when a window or its effects were delivered, else 0.
        """
        context = self._factory(org_id)
        storage = context.storage
        if storage is None:
            return 0
        if context.org_id != org_id or storage.org_id != org_id:
            raise ValueError("Durable work target does not match the requested org")
        from reflexio.server.services.durable_learning.selected_learning import (
            current_selected_learning,
            selected_learning_admission,
        )

        # The selected route never performs unrelated org-wide work. Ordinary
        # financial delivery remains available independently of learning seals.
        financial_delivered = (
            False
            if current_selected_learning() is not None
            else self._financial_delivery.deliver_one(storage, org_id)
        )
        try:
            claim = self._resume_selection.claim_user(
                context, worker_id=self._instance_id, lease_seconds=lease_seconds
            )
        except Exception as exc:
            from reflexio.server.services.durable_learning.learning_admission import (
                learning_transition_is_held,
            )

            if not learning_transition_is_held(exc):
                raise
            # A queued user remains queued. No user token/model reservation was
            # created and this is not successful empty/debt clearance. Real
            # financial delivery above remains independently acknowledged.
            if record is not None:
                record.outcome = "transition_held"
            record_health("learning.transition_held", 1, kind="counter")
            return int(financial_delivered)
        # The claim query itself succeeded, whether or not it found a user.
        report_background_success(f"durable-learning-claim:{org_id}")
        if claim is None:
            return int(financial_delivered)
        user_id, token = claim
        if record is None:
            record = _TurnRecord()
        record.user_id = user_id
        from reflexio.server.services.durable_learning.user_lease import (
            owned_user_work_context,
        )

        started = time.monotonic()
        try:
            with (
                owned_user_work_context(storage, user_id, token, lease_seconds),
                selected_learning_admission(context),
            ):
                return self._execute_owned_opportunity(
                    context, storage, user_id, token, record
                )
        except LeaseLostError:
            # A stale claim cannot schedule setup work; its new owner proceeds.
            record.outcome = "lease_lost"
            return 0
        except WorkScopeError:
            from reflexio.server.error_reporting import capture_anomaly

            capture_anomaly(
                "durable_learning.work_scope_failed",
                level="error",
                org_id=org_id,
                project_id=record.project_id,
                user_id=user_id,
            )
            if record.phase != "selection":
                storage.defer_extraction_setup(user_id, token)
            record_health(
                "worker.retries",
                phase="selection" if record.phase == "selection" else "prepare",
            )
            return 0
        except Exception as exc:
            from reflexio.server.services.durable_learning.learning_admission import (
                learning_transition_is_held,
            )

            if learning_transition_is_held(exc):
                record.outcome = "transition_held"
                record_health("learning.transition_held", 1, kind="counter")
                return 0
            if record.phase.startswith("resume_"):
                _report_turn_failure(org_id, user_id, exc)
                return 0
            logger.warning(
                "Extraction setup will retry org_id=%s error=%s at=%s",
                org_id,
                type(exc).__name__,
                exception_locator(exc),
            )
            if record.phase != "selection":
                storage.defer_extraction_setup(user_id, token)
            record_health(
                "worker.retries",
                phase="selection" if record.phase == "selection" else "prepare",
            )
            return 0
        finally:
            if record.outcome != "idle":
                record_health(
                    "worker.attempts", phase=record.phase, outcome=record.outcome
                )
                record_health(
                    "worker.duration",
                    time.monotonic() - started,
                    kind="distribution",
                    unit="second",
                    phase=record.phase,
                    outcome=record.outcome,
                )
            storage.release_user_extraction(user_id, token)
