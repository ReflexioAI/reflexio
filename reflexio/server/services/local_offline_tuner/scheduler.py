"""The local install's daily scheduler for the offline tuners.

One background thread per local app ticks every ``LOCAL_TUNER_TICK_SECONDS``.
"Daily" is not a timer: it is the per-UTC-day queue the runner already reads
(``sweep_progress.playbooks_without_progress_today``), which hands each
playbook one turn a day plus the bounded same-day retries capped by
``MAX_SAME_DAY_SWEEP_ATTEMPTS``. A tick therefore takes at most one turn, and
once today's queue is spent a tick starts nothing until 00:00 UTC.

Each tick, in order:

1. **The switch.** The saved switch is read first; when it is off, or cannot
   be read, no tuner step runs -- no queue read, no model call.
2. **Tuner steps, in turn order.** Each step in ``LOCAL_TUNER_STEPS`` is
   offered its turn until one starts an attempt, so a tick admits at most one
   model-calling attempt. The tuners alternate: the step that started the
   previous attempt goes last, and among the rest the one with the bigger
   backlog goes first (``turn_order``). Steps run through the runner, whose
   admission lock and attempt lease also keep out the run-now route and other
   processes, and whose calls go through the spending gates
   (``gates.LocalTunerGates``: one tuner model call in flight per dataset,
   a daily cap per tuner, no call until claude-smart has been idle 30
   minutes, a five-hour pause after a provider rate limit, a Codex allowance
   floor). The scheduler adds no lock of its own and bypasses none.
3. **History retention.** Runs every tick, switch on or off, because it
   makes no model call. Terminal open-world job graphs older than
   ``LOCAL_TUNER_HISTORY_RETENTION_SECONDS`` are deleted unless something
   still reads them (``SQLiteStorage._retention_gc_retired_optimization_jobs``
   names every hold).

The two halves are separate units of work: a failing tuner step is reported
and does not skip retention, and each reports its own failure streak through
``report_background_failure`` and ends it with ``report_background_success``.
Nothing is swallowed and nothing escapes to kill the thread.

Nothing here reads the environment or names a model: the steps resolve the
generation model from the org config, so any provider the install is set up
with runs, including host-CLI routes on a subscription login.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from reflexio.server.background_work import (
    report_background_failure,
    report_background_success,
)
from reflexio.server.scheduling import ThreadedScheduler
from reflexio.server.services.local_offline_tuner import profile_step, runner
from reflexio.server.services.offline_tuner.retention import (
    run_optimization_retention_sweep,
)

logger = logging.getLogger(__name__)

#: Seconds between ticks. Frequent enough that a rate-limited playbook gets its
#: bounded retries the same day; the day's budget is the queue, not this.
LOCAL_TUNER_TICK_SECONDS = 900.0

#: How long a terminal open-world job graph is kept once nothing reads it.
LOCAL_TUNER_HISTORY_RETENTION_SECONDS = 30 * 24 * 60 * 60


@dataclass(frozen=True)
class LocalTunerStep:
    """One tuner the scheduler offers a turn.

    Attributes:
        name (str): Stable label for logs and tick results; also the name the
            gates charge this tuner's calls to.
        run (Callable[[Any, Callable[[], bool], Callable[[], float]], runner.LocalTunerTickResult]):
            Takes one turn for ``(context, stop_requested, clock)`` through
            the runner's admission, and returns what it did; a refusal is a
            result, not an exception. Every model call it makes must go
            through ``gates.LocalTunerGates.dispatch`` with
            ``require_idle=True`` and ``clock``. The runner reads its own
            clock at freeze time, so the frozen instant and the UTC day its
            progress record is charged to agree. ``stop_requested`` must reach
            the runner's admission and pre-dispatch checks, so a stopping
            scheduler freezes nothing and starts no further model call.
        backlog (Callable[[Any], int]): How much work the tuner has left
            today for ``context``; orders the turns.
    """

    name: str
    run: Callable[
        [Any, Callable[[], bool], Callable[[], float]], runner.LocalTunerTickResult
    ]
    backlog: Callable[[Any], int]


def _playbook_turn(
    context: Any, stop_requested: Callable[[], bool], clock: Callable[[], float]
) -> runner.LocalTunerTickResult:
    return runner.run_local_offline_tuner_once(
        context, tuner="playbook", stop_requested=stop_requested, clock=clock
    )


def _profile_turn(
    context: Any, stop_requested: Callable[[], bool], clock: Callable[[], float]
) -> runner.LocalTunerTickResult:
    return profile_step.run_local_profile_tuner_once(
        context, require_idle=True, stop_requested=stop_requested, clock=clock
    )


#: The tuners a tick offers a turn, in declaration order for ties.
LOCAL_TUNER_STEPS: tuple[LocalTunerStep, ...] = (
    LocalTunerStep(
        name=runner.PLAYBOOK_TUNER,
        run=_playbook_turn,
        backlog=runner.playbook_backlog,
    ),
    LocalTunerStep(
        name=profile_step.PROFILE_TUNER,
        run=_profile_turn,
        backlog=profile_step.profile_backlog,
    ),
)


def turn_order(
    steps: Sequence[LocalTunerStep],
    backlogs: Sequence[int],
    last_started: str | None,
) -> tuple[LocalTunerStep, ...]:
    """The order a tick offers the tuners their turn.

    The tuners alternate: the one that started the previous attempt goes
    last. Among the others the bigger backlog goes first, and declaration
    order breaks ties.

    Args:
        steps (Sequence[LocalTunerStep]): The tuners, in declaration order.
        backlogs (Sequence[int]): Each step's backlog, aligned with ``steps``.
        last_started (str | None): The step that started the previous attempt.

    Returns:
        tuple[LocalTunerStep, ...]: The steps in turn order.
    """
    ranked = sorted(
        range(len(steps)),
        key=lambda i: (steps[i].name == last_started, -backlogs[i], i),
    )
    return tuple(steps[i] for i in ranked)


def started_attempt(result: runner.LocalTunerTickResult) -> bool:
    """Whether a step's turn froze an attempt (and so spent the tick).

    Args:
        result (runner.LocalTunerTickResult): One step's result.

    Returns:
        bool: True unless the step was refused or found its queue empty.
    """
    return result.refused is None and result.outcome != runner.OUTCOME_QUEUE_EMPTY


def retain_local_tuner_history(storage: Any, *, now: int) -> int:
    """Delete aged, unreferenced open-world job history; bounded per call.

    Args:
        storage (Any): The org's storage. One without the retention hook
            reclaims nothing.
        now (int): Unix seconds the retention window is measured back from.

    Returns:
        int: Rows reclaimed (job graphs plus sweep records).
    """
    if not callable(getattr(storage, "gc_retired_optimization_jobs", None)):
        return 0
    return run_optimization_retention_sweep(
        storage=storage,
        now=now,
        terminal_older_than_epoch=max(0, now - LOCAL_TUNER_HISTORY_RETENTION_SECONDS),
    )


@dataclass(frozen=True)
class LocalSchedulerTick:
    """What one tick did.

    Attributes:
        enabled (bool): The saved switch; False means no tuner step ran.
        steps (tuple[tuple[str, runner.LocalTunerTickResult], ...]): Each step
            offered a turn, in order, with its result.
        retained (int | None): Rows retention reclaimed; None when it did not
            run or failed.
        failed (tuple[str, ...]): The units that raised (``attempt``,
            ``retention``).
    """

    enabled: bool
    steps: tuple[tuple[str, runner.LocalTunerTickResult], ...] = ()
    retained: int | None = None
    failed: tuple[str, ...] = ()


class LocalOfflineTunerScheduler(ThreadedScheduler):
    """Tick the local tuners and their history retention for one org.

    Args:
        org_id (str): The local org (for failure scopes and logs).
        context_provider (Callable[[], Any]): Returns the org's current
            request context; called once per tick so a reloaded configuration
            or storage is picked up.
        steps (Sequence[LocalTunerStep]): The tuners, in turn order.
        clock (Callable[[], float]): Unix-seconds clock the retention window is
            measured from; injectable for tests.
    """

    def __init__(
        self,
        *,
        org_id: str,
        context_provider: Callable[[], Any],
        steps: Sequence[LocalTunerStep] = LOCAL_TUNER_STEPS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(thread_name="reflexio-local-offline-tuner-scheduler")
        self._org_id = org_id
        self._context_provider = context_provider
        self._steps = tuple(steps)
        self._clock = clock
        self._last_started: str | None = None
        #: Steps whose backlog read failed and has not succeeded since.
        self._failed_backlogs: set[str] = set()

    def tick(self) -> LocalSchedulerTick:
        """Run one tick: the switch-gated attempt unit, then retention.

        Retention makes no model call, so it runs whatever the switch says;
        only the tuner steps wait on the switch. Never raises: each unit's
        failure is reported under its own scope.

        Returns:
            LocalSchedulerTick: What this tick did.
        """
        now = int(self._clock())
        attempt_scope = f"local-tuner-attempt:{self._org_id}"
        taken: list[tuple[str, runner.LocalTunerTickResult]] = []
        failed: list[str] = []
        context: Any = None
        enabled = False
        unit = "switch"
        try:
            context = self._context_provider()
            enabled = runner.offline_tuner_enabled(context)
            for step in self._ordered(context) if enabled else ():
                unit = step.name
                result = step.run(context, self._stop_event.is_set, self._clock)
                taken.append((step.name, result))
                if started_attempt(result):
                    self._last_started = step.name
                    break
        except Exception as exc:
            report_background_failure(
                logger,
                "local_offline_tuner_attempt_failed",
                exc,
                scope=attempt_scope,
                step=unit,
            )
            failed.append("attempt")
            if context is None:
                # No context: there is no storage to retain against either.
                return LocalSchedulerTick(enabled=False, failed=tuple(failed))
        else:
            report_background_success(attempt_scope)
        retained = self._retain(context, now=now, failed=failed)
        return LocalSchedulerTick(
            enabled=enabled,
            steps=tuple(taken),
            retained=retained,
            failed=tuple(failed),
        )

    def _ordered(self, context: Any) -> tuple[LocalTunerStep, ...]:
        """This tick's turn order; a lone tuner needs no backlog read."""
        if len(self._steps) < 2:
            return self._steps
        backlogs = [self._backlog(step, context) for step in self._steps]
        return turn_order(self._steps, backlogs, self._last_started)

    def _backlog(self, step: LocalTunerStep, context: Any) -> int:
        """One step's backlog; a failed read orders it as empty, reported.

        The backlog only orders the turns, so one tuner's failing read must
        not keep the other from its turn.
        """
        scope = f"local-tuner-backlog:{self._org_id}:{step.name}"
        try:
            backlog = step.backlog(context)
        except Exception as exc:
            report_background_failure(
                logger,
                "local_offline_tuner_backlog_failed",
                exc,
                scope=scope,
                step=step.name,
            )
            self._failed_backlogs.add(step.name)
            return 0
        if step.name in self._failed_backlogs:
            # Ends the failure streak; a healthy read reports nothing.
            self._failed_backlogs.discard(step.name)
            report_background_success(scope)
        return backlog

    def _retain(self, context: Any, *, now: int, failed: list[str]) -> int | None:
        retention_scope = f"local-tuner-retention:{self._org_id}"
        try:
            retained = retain_local_tuner_history(context.storage, now=now)
        except Exception as exc:
            report_background_failure(
                logger,
                "local_offline_tuner_retention_failed",
                exc,
                scope=retention_scope,
            )
            failed.append("retention")
            return None
        report_background_success(retention_scope)
        if retained:
            logger.info(
                "event=local_offline_tuner_retention org=%s deleted=%d",
                self._org_id,
                retained,
            )
        return retained

    def _run_loop(self) -> None:
        """Tick one interval after start, then every interval, until stopped.

        The first tick waits a full interval: startup is not when a model
        call should be paid for, and a daily cadence loses nothing by it.
        """
        while not self._stop_event.wait(LOCAL_TUNER_TICK_SECONDS):
            self._run_once()

    def _run_once(self) -> float:
        self.tick()
        return LOCAL_TUNER_TICK_SECONDS

    def _on_started(self) -> None:
        logger.info(
            "event=local_offline_tuner_scheduler_started org=%s interval_seconds=%d",
            self._org_id,
            int(LOCAL_TUNER_TICK_SECONDS),
        )

    def _on_stopped(self) -> None:
        logger.info("event=local_offline_tuner_scheduler_stopped org=%s", self._org_id)


def start_local_offline_tuner_scheduler(org_id: str) -> LocalOfflineTunerScheduler:
    """Start the scheduler for a local app's org, over its cached context.

    Args:
        org_id (str): The local app's org.

    Returns:
        LocalOfflineTunerScheduler: The started scheduler; stop it on shutdown.
    """

    def context_provider() -> Any:
        from reflexio.server.cache.reflexio_cache import get_cached_request_context

        return get_cached_request_context(org_id)

    scheduler = LocalOfflineTunerScheduler(
        org_id=org_id, context_provider=context_provider
    )
    scheduler.start()
    return scheduler


__all__ = [
    "LOCAL_TUNER_HISTORY_RETENTION_SECONDS",
    "LOCAL_TUNER_STEPS",
    "LOCAL_TUNER_TICK_SECONDS",
    "LocalOfflineTunerScheduler",
    "LocalSchedulerTick",
    "LocalTunerStep",
    "retain_local_tuner_history",
    "start_local_offline_tuner_scheduler",
    "started_attempt",
    "turn_order",
]
