"""The local tuner scheduler's tick, with fakes: deterministic, no sleeps.

The tick is called directly with an injected clock. The real runner and
storage paths are ``test_scheduler_integration.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from reflexio.server.services.local_offline_tuner import runner, scheduler
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig

NOW = 1_800_000_000

FROZEN = runner.LocalTunerTickResult(outcome="published", playbook_id=7, job_id=3)
EMPTY = runner.LocalTunerTickResult(outcome=runner.OUTCOME_QUEUE_EMPTY)
REFUSED = runner.LocalTunerTickResult(
    outcome="refused", refused="attempt_already_running"
)


class _Switch:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.reads = 0

    def get_offline_tuner_config(self, *, read_saved: bool = False) -> Any:
        assert read_saved, "the scheduler must read the saved switch"
        self.reads += 1
        return OfflineTunerConfig(enabled=self.enabled)

    def get_config(self) -> Any:  # pragma: no cover - never reached by a tick
        raise AssertionError


class _Storage:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls: list[dict[str, int]] = []
        self.fail = fail

    def gc_retired_optimization_jobs(self, **kwargs: int) -> int:
        if self.fail:
            raise RuntimeError("retention store unavailable")
        self.calls.append(kwargs)
        return 2


def _context(*, enabled: bool = True, storage: Any = None) -> Any:
    return SimpleNamespace(
        org_id="local",
        configurator=_Switch(enabled),
        storage=_Storage() if storage is None else storage,
        prompt_manager=None,
    )


class _Step:
    def __init__(self, name: str, result: Any, *, backlog: int = 1) -> None:
        self.name = name
        self.result = result
        self.backlog = backlog
        self.calls: list[tuple[Any, int]] = []

    def __call__(
        self, context: Any, stop_requested: Any, clock: Any
    ) -> runner.LocalTunerTickResult:
        self.calls.append(context)
        self.stop_requested = stop_requested
        self.clock = clock
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result

    def step(self) -> scheduler.LocalTunerStep:
        return scheduler.LocalTunerStep(
            name=self.name, run=self, backlog=lambda _context: self.backlog
        )


@pytest.fixture
def reports(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    seen: dict[str, list[Any]] = {"failure": [], "success": []}

    def failure(_logger: Any, event: str, exc: BaseException, **kwargs: Any) -> None:
        seen["failure"].append((event, type(exc).__name__, kwargs))

    monkeypatch.setattr(scheduler, "report_background_failure", failure)
    monkeypatch.setattr(scheduler, "report_background_success", seen["success"].append)
    return seen


def _scheduler(context: Any, *steps: _Step) -> scheduler.LocalOfflineTunerScheduler:
    return scheduler.LocalOfflineTunerScheduler(
        org_id="local",
        context_provider=lambda: context,
        steps=[step.step() for step in steps],
        clock=lambda: NOW + 0.9,
    )


def test_a_switched_off_tick_runs_no_step_but_still_retains(
    reports: dict[str, list[Any]],
) -> None:
    context = _context(enabled=False)
    first, second = _Step("playbook", FROZEN), _Step("profile", FROZEN)

    tick = _scheduler(context, first, second).tick()

    assert tick == scheduler.LocalSchedulerTick(enabled=False, retained=2)
    assert context.configurator.reads == 1
    assert first.calls == [] and second.calls == []
    # Retention makes no model call, so the switch does not gate it.
    assert len(context.storage.calls) == 1
    assert reports == {
        "failure": [],
        "success": ["local-tuner-attempt:local", "local-tuner-retention:local"],
    }


def test_a_tick_admits_at_most_one_attempt(reports: dict[str, list[Any]]) -> None:
    context = _context()
    empty, frozen, later = (
        _Step("playbook", EMPTY),
        _Step("profile", FROZEN),
        _Step("third", FROZEN),
    )

    tick = _scheduler(context, empty, frozen, later).tick()

    # An empty queue does not spend the tick; the first attempt does.
    assert [name for name, _ in tick.steps] == ["playbook", "profile"]
    assert later.calls == []
    assert empty.calls == [context] and frozen.calls == [context]
    assert tick.retained == 2 and tick.failed == ()
    assert reports["success"] == [
        "local-tuner-attempt:local",
        "local-tuner-retention:local",
    ]


def test_a_refused_turn_passes_to_the_next_step() -> None:
    refused, frozen = _Step("playbook", REFUSED), _Step("profile", FROZEN)

    tick = _scheduler(_context(), refused, frozen).tick()

    assert [result for _, result in tick.steps] == [REFUSED, FROZEN]


def test_retention_measures_its_window_back_from_the_tick_clock() -> None:
    context = _context()

    _scheduler(context, _Step("playbook", EMPTY)).tick()

    (call,) = context.storage.calls
    assert call["older_than_epoch"] == (
        NOW - scheduler.LOCAL_TUNER_HISTORY_RETENTION_SECONDS
    )


def test_a_failing_step_is_reported_and_retention_still_runs(
    reports: dict[str, list[Any]],
) -> None:
    context = _context()
    boom = _Step("playbook", RuntimeError("provider bridge crashed"))

    tick = _scheduler(context, boom).tick()

    assert tick.failed == ("attempt",) and tick.retained == 2
    assert reports["failure"] == [
        (
            "local_offline_tuner_attempt_failed",
            "RuntimeError",
            {"scope": "local-tuner-attempt:local", "step": "playbook"},
        )
    ]
    assert reports["success"] == ["local-tuner-retention:local"]


def test_a_failing_retention_is_reported_on_its_own_scope(
    reports: dict[str, list[Any]],
) -> None:
    context = _context(storage=_Storage(fail=True))

    tick = _scheduler(context, _Step("playbook", EMPTY)).tick()

    assert tick.failed == ("retention",) and tick.retained is None
    assert [(event, kwargs["scope"]) for event, _, kwargs in reports["failure"]] == [
        ("local_offline_tuner_retention_failed", "local-tuner-retention:local")
    ]
    assert reports["success"] == ["local-tuner-attempt:local"]


def test_an_unreadable_switch_runs_no_step_but_still_retains(
    reports: dict[str, list[Any]],
) -> None:
    context = _context()
    step = _Step("playbook", FROZEN)

    def unreadable(**_kwargs: Any) -> Any:
        raise OSError("sidecar unreadable")

    context.configurator.get_offline_tuner_config = unreadable

    tick = _scheduler(context, step).tick()

    assert tick == scheduler.LocalSchedulerTick(
        enabled=False, retained=2, failed=("attempt",)
    )
    assert step.calls == []
    assert [kwargs["step"] for _, _, kwargs in reports["failure"]] == ["switch"]
    assert reports["success"] == ["local-tuner-retention:local"]


def test_an_unavailable_context_runs_nothing(reports: dict[str, list[Any]]) -> None:
    step = _Step("playbook", FROZEN)

    def provider() -> Any:
        raise OSError("config store unavailable")

    tick = scheduler.LocalOfflineTunerScheduler(
        org_id="local", context_provider=provider, steps=[step.step()]
    ).tick()

    assert tick == scheduler.LocalSchedulerTick(enabled=False, failed=("attempt",))
    assert step.calls == []
    assert [kwargs["step"] for _, _, kwargs in reports["failure"]] == ["switch"]
    assert reports["success"] == []


def test_the_loop_never_ticks_before_its_first_interval() -> None:
    step = _Step("playbook", FROZEN)
    tuner = _scheduler(_context(), step)

    tuner.start()
    tuner.stop()

    assert step.calls == []
    assert not tuner.is_running()


def test_the_cadence_is_a_fixed_constant_of_at_least_fifteen_minutes() -> None:
    tuner = _scheduler(_context(), _Step("playbook", EMPTY))

    assert scheduler.LOCAL_TUNER_TICK_SECONDS >= 900
    assert tuner._run_once() == scheduler.LOCAL_TUNER_TICK_SECONDS  # noqa: SLF001


def test_storage_without_the_retention_hook_reclaims_nothing() -> None:
    assert scheduler.retain_local_tuner_history(object(), now=NOW) == 0


def test_the_default_steps_are_the_playbook_then_the_profile_tuner() -> None:
    assert [step.name for step in scheduler.LOCAL_TUNER_STEPS] == [
        "playbook",
        "profile",
    ]


def test_each_step_receives_the_schedulers_stop_signal() -> None:
    step = _Step("playbook", EMPTY)
    tuner = _scheduler(_context(), step)

    tuner.tick()

    assert step.stop_requested() is False
    tuner.stop()
    assert step.stop_requested() is True


def test_the_playbook_step_lets_the_runner_read_the_freeze_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def run_once(context: Any, **kwargs: Any) -> runner.LocalTunerTickResult:
        seen.append(kwargs)
        return EMPTY

    monkeypatch.setattr(runner, "run_local_offline_tuner_once", run_once)
    stop = lambda: False  # noqa: E731

    clock = lambda: float(NOW)  # noqa: E731

    playbook, _profile = scheduler.LOCAL_TUNER_STEPS
    playbook.run(_context(), stop, clock)

    # No instant from the tick: the freeze samples its own clock after the
    # embedding preflight, on the same UTC day its progress record is charged.
    # The tick's clock reaches only the spending gates.
    assert seen == [{"tuner": "playbook", "stop_requested": stop, "clock": clock}]


def test_a_stop_requested_during_the_dispatch_checks_still_blocks_the_call() -> None:
    from reflexio.profile_authoring_protocol import PROFILE_AUTHORING_POLICY

    stopping = False

    class _Authority:
        def read_learning_policy_authority(self) -> Any:
            nonlocal stopping
            stopping = True  # Shutdown arrives while this read is in flight.
            return SimpleNamespace(phase="open", active_policy=PROFILE_AUTHORING_POLICY)

    dispatched: list[bool] = []
    storage = _Authority()
    gates = runner.LocalTunerGates(
        storage, org_id="local-stop", require_idle=False, clock=lambda: float(NOW)
    )
    hook = runner._dispatch_only_while_enabled(  # noqa: SLF001
        _Switch(True), storage, gates, lambda: stopping
    )

    with pytest.raises(runner.ProviderRequestGuardError, match="stopping"):
        hook({"model": "provider/model"}, 1.0, lambda: dispatched.append(True))

    assert dispatched == []
    assert gates.ledger().calls == {}, "a refused call was charged"


def test_the_tuner_with_the_bigger_backlog_goes_first() -> None:
    small = _Step("small", EMPTY, backlog=1)
    big = _Step("big", EMPTY, backlog=5)

    tick = _scheduler(_context(), small, big).tick()

    assert [name for name, _ in tick.steps] == ["big", "small"]


def test_the_tuners_alternate_after_a_started_attempt() -> None:
    small = _Step("small", FROZEN, backlog=1)
    big = _Step("big", FROZEN, backlog=5)
    tuner = _scheduler(_context(), small, big)

    turns = [tuner.tick().steps[0][0] for _ in range(4)]

    # The bigger backlog starts; then each tick hands the turn to the other.
    assert turns == ["big", "small", "big", "small"]


def test_a_refused_turn_does_not_count_as_the_last_started() -> None:
    small = _Step("small", REFUSED, backlog=1)
    big = _Step("big", REFUSED, backlog=5)
    tuner = _scheduler(_context(), small, big)

    tuner.tick()

    assert [name for name, _ in tuner.tick().steps] == ["big", "small"]


def test_turn_order_breaks_ties_by_declaration_order() -> None:
    first = _Step("first", EMPTY).step()
    second = _Step("second", EMPTY).step()

    assert scheduler.turn_order([first, second], [3, 3], None) == (first, second)
    assert scheduler.turn_order([first, second], [3, 3], "first") == (
        second,
        first,
    )


def test_a_lone_tuner_reads_no_backlog() -> None:
    def unreadable(_context: Any) -> int:
        raise AssertionError("a lone tuner's backlog was read")

    lone = scheduler.LocalTunerStep(
        name="playbook", run=_Step("playbook", EMPTY), backlog=unreadable
    )
    tuner = scheduler.LocalOfflineTunerScheduler(
        org_id="local", context_provider=_context, steps=[lone], clock=lambda: NOW
    )

    assert tuner.tick().failed == ()


def test_the_hooks_own_reads_spend_the_calls_allowance() -> None:
    import time

    from reflexio.profile_authoring_protocol import PROFILE_AUTHORING_POLICY

    class _SlowAuthority:
        reads = 0

        def read_learning_policy_authority(self) -> Any:
            self.reads += 1
            if self.reads == 1:
                time.sleep(0.3)  # The hook's first read outlasts the allowance.
            return SimpleNamespace(phase="open", active_policy=PROFILE_AUTHORING_POLICY)

    storage = _SlowAuthority()
    gates = runner.LocalTunerGates(
        storage, org_id="local-deadline", require_idle=False, clock=lambda: float(NOW)
    )
    hook = runner._dispatch_only_while_enabled(  # noqa: SLF001
        _Switch(True), storage, gates, None
    )
    dispatched: list[bool] = []

    with pytest.raises(runner.ProviderRequestGuardError):
        hook({"model": "provider/model"}, 0.2, lambda: dispatched.append(True))

    assert dispatched == []
    assert gates.ledger().calls == {}


def test_the_profile_step_runs_scheduled_turns_with_the_ticks_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from reflexio.server.services.local_offline_tuner import profile_step

    seen: list[dict[str, Any]] = []

    def run_once(context: Any, **kwargs: Any) -> runner.LocalTunerTickResult:
        seen.append(kwargs)
        return EMPTY

    monkeypatch.setattr(profile_step, "run_local_profile_tuner_once", run_once)
    stop = lambda: False  # noqa: E731
    clock = lambda: float(NOW)  # noqa: E731

    _playbook, profile = scheduler.LOCAL_TUNER_STEPS
    profile.run(_context(), stop, clock)

    # A scheduled turn: the idle-user gate applies, on the tick's clock.
    assert profile.name == profile_step.PROFILE_TUNER
    assert profile.backlog is profile_step.profile_backlog
    assert seen == [{"require_idle": True, "stop_requested": stop, "clock": clock}]


def test_a_failing_backlog_read_does_not_keep_the_other_tuner_from_its_turn() -> None:
    playbook = _Step("playbook", EMPTY)
    profile = _Step("profile", EMPTY)
    steps = [playbook.step(), profile.step()]

    def broken(_context: Any) -> int:
        raise RuntimeError("profile evidence read failed")

    steps[1] = scheduler.LocalTunerStep(
        name="profile", run=steps[1].run, backlog=broken
    )
    tick = scheduler.LocalOfflineTunerScheduler(
        org_id="local", context_provider=_context, steps=steps, clock=lambda: NOW
    ).tick()

    assert tick.failed == ()
    assert [name for name, _ in tick.steps] == ["playbook", "profile"]
