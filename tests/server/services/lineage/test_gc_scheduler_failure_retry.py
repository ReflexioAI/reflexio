"""A swallowed lineage GC failure must shorten the next tick's wait.

``report_background_failure`` downgrades a transient failure to WARNING and
escalates only once the same scope has failed several consecutive times over
several minutes. A handler that swallows a failure without
``_record_tick_failure()`` leaves the scheduler on its daily cadence, so a
persistent outage there would need days of consecutive failures to page.
"""

import ast
import inspect
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from reflexio.models.config_schema import LineageGCConfig
from reflexio.server.services.lineage import gc_scheduler
from reflexio.server.services.lineage.gc_scheduler import LineageGCScheduler
from reflexio.server.services.storage.retention_sweep import RetentionSweepResult


def _calls(node: ast.AST) -> set[str]:
    names = set()
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            func = call.func
            names.add(
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", "")
            )
    return names


def test_every_reporting_handler_records_the_tick_failure():
    tree = ast.parse(inspect.getsource(gc_scheduler))
    handlers = [
        handler
        for handler in ast.walk(tree)
        if isinstance(handler, ast.ExceptHandler)
        and "report_background_failure" in _calls(handler)
    ]

    assert len(handlers) >= 10  # the scan must still see the scheduler's handlers
    missing = [h.lineno for h in handlers if "_record_tick_failure" not in _calls(h)]
    assert missing == [], f"handlers at lines {missing} swallow without a fast retry"


def test_a_failing_org_gets_the_fast_retry_not_the_daily_cadence():
    def broken_context(_org_id: str):
        raise ConnectionError("server closed the connection unexpectedly")

    scheduler = LineageGCScheduler(
        request_context_factory=broken_context,  # type: ignore[arg-type]
        bootstrap_org_id="org-boot",
    )
    scheduler._tick_had_failure = False

    scheduler._sweep_org("org-1")

    assert scheduler._next_interval(86400) <= gc_scheduler._FAILED_TICK_RETRY_SECONDS


# ---------------------------------------------------------------------------
# Per-org timeouts vs. the fast retry, driven through `_run_once` with the
# real bounded fan-out (production, 2026-10-12: one slow org bought the whole
# fleet three extra sweeps a day).
# ---------------------------------------------------------------------------

_DAY = 86400


def _ctx(org_id: str):
    config = SimpleNamespace(lineage_gc=LineageGCConfig())
    return SimpleNamespace(
        org_id=org_id,
        storage=None,
        configurator=SimpleNamespace(get_config=lambda: config),
    )


@pytest.fixture
def fanout_scheduler(monkeypatch):
    """A scheduler sweeping ``org_ids`` with a 2-wide pool and a 0.2s budget."""
    anomalies: list[str] = []
    monkeypatch.setattr(
        gc_scheduler, "capture_anomaly", lambda name, **_kw: anomalies.append(name)
    )
    monkeypatch.setattr(gc_scheduler, "_ORG_SWEEP_TIMEOUT_SECONDS", 0.2)

    def _build(org_ids: list[str], factory=_ctx, **kwargs) -> LineageGCScheduler:
        scheduler = LineageGCScheduler(
            request_context_factory=factory,  # type: ignore[arg-type]
            bootstrap_org_id="org-boot",
            org_id_provider=lambda: list(org_ids),
            **kwargs,
        )
        scheduler._org_fanout_workers = lambda _ctx: 2  # type: ignore[method-assign]
        return scheduler

    return _build, anomalies


def test_a_timed_out_org_does_not_fail_the_tick_but_a_repeat_escalates(
    fanout_scheduler,
):
    build, anomalies = fanout_scheduler
    release = threading.Event()
    scheduler = build(["48", "49"])
    scheduler._sweep_org = lambda org_id: (  # type: ignore[method-assign]
        release.wait(5) if org_id == "48" else None
    )
    try:
        assert scheduler._run_once() == _DAY
        assert "lineage.gc.org_sweep_timeout_repeat" not in anomalies

        assert scheduler._run_once() == _DAY
        assert anomalies.count("lineage.gc.org_sweep_timeout_repeat") == 1
    finally:
        release.set()


def test_a_real_org_failure_still_takes_the_fast_retry(fanout_scheduler):
    def factory(org_id: str):
        if org_id == "bad":
            raise ConnectionError("server closed the connection unexpectedly")
        return _ctx(org_id)

    build, _ = fanout_scheduler
    scheduler = build(["good", "bad"], factory=factory)

    assert scheduler._run_once() == gc_scheduler._FAILED_TICK_RETRY_SECONDS


def test_evidence_follow_up_only_revisits_pending_projects(
    fanout_scheduler, monkeypatch
):
    build, _ = fanout_scheduler
    scheduler = build(["48", "49"])

    def continuation_context(org_id):
        ctx = _ctx(org_id)
        ctx.storage = object()
        return ctx

    scheduler.request_context_factory = continuation_context
    now = 0.0
    clock = SimpleNamespace(monotonic=lambda: now, time=lambda: now)
    monkeypatch.setattr(gc_scheduler, "time", clock)
    full_sweeps = set()
    followed = []
    sweep_outcomes = iter(
        (
            RetentionSweepResult(0, failed=True),
            RetentionSweepResult(deleted=1, evidence_pending=False),
        )
    )
    global_sweeps = []

    def full_sweep(org_id):
        full_sweeps.add(org_id)
        if org_id == "48":
            scheduler._record_evidence_result(org_id, "project-1", True)

    @contextmanager
    def bind(scope):
        followed.append((scope.org_id, scope.project_id))
        yield

    def sweep(org_id, storage, *, evidence_only):
        assert org_id == "48"
        assert storage is not None
        assert evidence_only
        return next(sweep_outcomes)

    monkeypatch.setattr(scheduler, "_sweep_org", full_sweep)
    monkeypatch.setattr(
        scheduler, "_run_always_global_sweeps", lambda: global_sweeps.append(now)
    )
    monkeypatch.setattr(
        gc_scheduler, "_project_id_provider_hook", lambda _: ["project-1"]
    )
    monkeypatch.setattr(gc_scheduler, "bind_work_scope", bind)
    monkeypatch.setattr(gc_scheduler, "sweep_retention_caps", sweep)

    retry = gc_scheduler._FAILED_TICK_RETRY_SECONDS
    assert scheduler._run_once() == retry
    assert full_sweeps == {"48", "49"}
    assert not followed
    full_sweeps.clear()
    now += retry
    assert scheduler._run_once() == retry
    assert followed == [("48", "project-1")]
    now += retry
    assert scheduler._run_once() == _DAY - retry * 2
    assert followed == [("48", "project-1"), ("48", "project-1")]
    assert not full_sweeps
    assert global_sweeps == [0.0]


def test_unconfirmed_evidence_survives_a_full_tick_with_bounded_retries(
    fanout_scheduler, monkeypatch
):
    build, _ = fanout_scheduler
    scheduler = build(["48", "49"])
    now = 0.0
    monkeypatch.setattr(
        gc_scheduler, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now)
    )
    full_sweeps = []
    continuations = []

    def tick(org_ids, *, max_workers, sweep_org=None):
        assert max_workers == 2
        if sweep_org is None:
            full_sweeps.append(org_ids)
            if len(full_sweeps) == 1:
                scheduler._record_evidence_result("48", "project-1", True)
            # Later full passes simulate a busy project lease: no confirmation.
        else:
            continuations.append(org_ids)
            # Simulate fan-out saturation: the callback never gets a slot.

    monkeypatch.setattr(scheduler, "_gc_tick", tick)
    retry = gc_scheduler._FAILED_TICK_RETRY_SECONDS
    budget = gc_scheduler._MAX_CONSECUTIVE_FAST_RETRIES

    wait = scheduler._run_once()
    for _ in range(budget):
        assert wait == retry
        now += wait
        wait = scheduler._run_once()
    assert continuations == [["48"]] * budget
    assert wait == _DAY - retry * budget

    now += wait
    assert scheduler._run_once() == retry
    assert full_sweeps == [["48", "49"]] * 2
    now += retry
    assert scheduler._run_once() == retry
    assert continuations == [["48"]] * (budget + 1)


@pytest.mark.parametrize(
    ("retry_left", "full_due"), [(True, _DAY), (False, _DAY), (True, 600)]
)
def test_continuation_failure_reports_the_next_real_retry(
    fanout_scheduler, monkeypatch, retry_left, full_due
):
    build, _ = fanout_scheduler
    scheduler = build(["48"])
    monkeypatch.setattr(
        gc_scheduler,
        "time",
        SimpleNamespace(monotonic=lambda: 300.0, time=lambda: 300.0),
    )
    scheduler._next_full_sweep = full_due
    scheduler._record_evidence_result("48", "project-1", True)
    if not retry_left:
        scheduler._evidence_attempts[("48", "project-1")] = (
            gc_scheduler._MAX_CONSECUTIVE_FAST_RETRIES - 1
        )
    failure = RuntimeError("temporary maintenance failure")
    reported = []

    def fail_once(_pending):
        if not reported:
            raise failure

    monkeypatch.setattr(scheduler, "_continue_evidence_tick", fail_once)
    monkeypatch.setattr(
        gc_scheduler,
        "report_failure_at_interval",
        lambda _logger, event, exc, *, scope, interval_seconds: reported.append(
            (event, exc, scope, interval_seconds)
        ),
    )
    monkeypatch.setattr(gc_scheduler, "report_background_success", reported.append)

    fast = gc_scheduler._FAILED_TICK_RETRY_SECONDS
    until_full = full_due - 300
    continuation = retry_left and fast < until_full
    wait = fast if continuation else until_full
    scope = "lineage-gc-retrieval-evidence-tick"
    assert scheduler._run_once() == wait
    assert reported == [
        (
            "lineage_gc_retrieval_evidence_tick_failed",
            failure,
            scope,
            wait if continuation else None,
        ),
    ]
    if continuation:
        assert scheduler._run_once() == wait
        assert reported[-1] == scope


@pytest.mark.parametrize("targeted", [False, True])
def test_continuation_rechecks_tenant_eligibility_before_opening_storage(
    fanout_scheduler, monkeypatch, targeted
):
    orgs = ["48", "49"]
    opened = []
    build, _ = fanout_scheduler

    def context(org_id):
        opened.append(org_id)
        return _ctx(org_id)

    def eligible_continuation_orgs(pending):
        assert pending == {"48", "49"}
        return pending.intersection(orgs)

    scheduler = build(
        orgs,
        factory=context,
        eligible_continuation_orgs=eligible_continuation_orgs if targeted else None,
    )
    if targeted:

        def unexpected_fleet_read():
            pytest.fail("continuation expanded to the entire fleet")

        scheduler.org_id_provider = unexpected_fleet_read
    monkeypatch.setattr(gc_scheduler, "_project_id_provider_hook", lambda _: ["kept"])
    scheduler._record_evidence_result("48", "project", True)
    scheduler._record_evidence_result("49", "removed", True)
    orgs.remove("48")

    scheduler._continue_evidence_tick({"48": {"project"}, "49": {"removed"}})

    assert not opened
    assert scheduler._evidence_wait(_DAY) == _DAY


def test_startup_captures_one_roster_registration(monkeypatch):
    def fleet():
        return ["48"]

    def eligible(pending):
        return pending & {"48"}

    def context(org_id):
        gc_scheduler.set_org_id_provider(
            lambda: ["49"], eligible_continuation_orgs=lambda ids: ids & {"49"}
        )
        return _ctx(org_id)

    gc_scheduler.set_org_id_provider(fleet, eligible_continuation_orgs=eligible)
    monkeypatch.setattr(LineageGCScheduler, "start", lambda _: None)
    scheduler = gc_scheduler.maybe_start_lineage_gc(
        context,  # type: ignore[arg-type]
        bootstrap_org_id="48",
    )

    assert scheduler is not None
    assert scheduler.org_id_provider is fleet
    assert scheduler._eligible_continuation_orgs is eligible


def test_a_straggler_failing_late_does_not_fail_the_next_tick(fanout_scheduler):
    build, _ = fanout_scheduler
    scheduler = build(["48"])
    release, straggler_done = threading.Event(), threading.Event()
    calls = iter(range(2))

    def sweep(_org_id: str) -> None:
        if next(calls) == 0:
            # Tick N: outlive the budget, then fail once tick N+1 is running.
            release.wait(5)
            scheduler._record_tick_failure()
            straggler_done.set()
        else:
            # Tick N+1: let the straggler fail now, inside this tick.
            release.set()
            assert straggler_done.wait(5)

    scheduler._sweep_org = sweep  # type: ignore[method-assign]
    try:
        assert scheduler._run_once() == _DAY  # tick N: timed out, not failed
        assert scheduler._run_once() == _DAY  # tick N+1: straggler ignored
    finally:
        release.set()


# ---------------------------------------------------------------------------
# Healthy-interval provider: enterprise aligns the daily sweep to a fixed UTC
# slot, otherwise each day starts later by the previous tick's duration.
# ---------------------------------------------------------------------------


@pytest.fixture
def aligned_scheduler():
    seen: list[float] = []

    def provider(poll_interval: float) -> float:
        seen.append(poll_interval)
        return 1234.0

    scheduler = LineageGCScheduler(
        request_context_factory=lambda _org: None,  # type: ignore[arg-type]
        bootstrap_org_id="org-boot",
        schedule=gc_scheduler.MaintenanceSchedule(healthy_interval_provider=provider),
    )
    return scheduler, seen


def test_a_healthy_tick_waits_what_the_provider_says(aligned_scheduler):
    scheduler, seen = aligned_scheduler
    scheduler._tick_had_failure = False
    assert scheduler._next_interval(_DAY) == 1234.0
    assert seen == [_DAY]


def test_a_failed_tick_still_takes_the_fast_retry_with_a_provider(aligned_scheduler):
    scheduler, seen = aligned_scheduler
    scheduler._tick_had_failure = True
    assert scheduler._next_interval(_DAY) == gc_scheduler._FAILED_TICK_RETRY_SECONDS
    assert seen == []


def test_exhausted_retries_back_off_to_the_provider(aligned_scheduler):
    scheduler, _seen = aligned_scheduler
    scheduler._tick_had_failure = True
    scheduler._consecutive_failed_ticks = gc_scheduler._MAX_CONSECUTIVE_FAST_RETRIES
    assert scheduler._next_interval(_DAY) == 1234.0


def test_no_provider_keeps_the_configured_interval():
    scheduler = LineageGCScheduler(
        request_context_factory=lambda _org: None,  # type: ignore[arg-type]
        bootstrap_org_id="org-boot",
    )
    scheduler._tick_had_failure = False
    assert scheduler._next_interval(_DAY) == _DAY
