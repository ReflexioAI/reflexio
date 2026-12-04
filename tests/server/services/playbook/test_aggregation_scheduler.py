from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from reflexio.server.services.playbook import aggregation_scheduler
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.storage.storage_base.playbook import (
    PlaybookAggregationBacklog,
    PlaybookAggregationClaim,
)


def _context(storage: Any) -> Any:
    if isinstance(storage, MagicMock):
        storage.next_playbook_aggregation_operation.return_value = None
    aggregation_config = SimpleNamespace()
    config = SimpleNamespace(
        user_playbook_extractor_config=SimpleNamespace(
            aggregation_config=aggregation_config
        )
    )
    return SimpleNamespace(
        org_id="org-1",
        storage=storage,
        configurator=SimpleNamespace(get_config=lambda: config),
    )


def test_incremental_only_adapter_never_reads_explicit_receipts() -> None:
    storage = MagicMock(
        supports_incremental_playbook_aggregation=True,
        supports_durable_playbook_aggregation_operations=False,
    )
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.return_value = None
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: []
    )
    scheduler._run_context(_context(storage))
    storage.next_playbook_aggregation_operation.assert_not_called()
    storage.claim_due_playbook_aggregation.assert_called_once()


@pytest.mark.parametrize("callback_raises", [False, True])
def test_scheduler_keeps_invalidation_and_clustering_budgets_separate(
    monkeypatch, caplog, callback_raises
) -> None:
    claim = PlaybookAggregationClaim("v1", "owner", 7, 3, 10_000)
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.next_playbook_aggregation_operation.return_value = None
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.return_value = claim
    after = PlaybookAggregationBacklog(4, 1, 0, residual_retry_after_seconds=60)
    storage.get_playbook_aggregation_backlog.return_value = after
    storage.get_playbook_aggregation_invalidations.return_value = [
        SimpleNamespace(invalidation_id=1),
        SimpleNamespace(invalidation_id=2),
    ]
    storage.apply_playbook_aggregation_invalidations.return_value = True
    storage.finish_playbook_aggregation_claim.return_value = True
    captured: dict[str, object] = {}

    class Aggregator:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def run(self, _request: object) -> dict[str, int]:
            return {"playbooks_generated": 1}

    monkeypatch.setattr(aggregation_scheduler, "PlaybookAggregator", Aggregator)
    monkeypatch.setattr(aggregation_scheduler, "_aggregation_budget", lambda: 8)
    monkeypatch.setattr(
        "reflexio.lib.generation_client.create_generation_litellm_client",
        lambda _context: MagicMock(),
    )
    caplog.set_level(logging.INFO, logger=aggregation_scheduler.logger.name)

    claimed = MagicMock(
        side_effect=RuntimeError("notification failed") if callback_raises else None
    )
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [], worker_id="worker", on_work_claimed=claimed
    )
    scheduler._run_context(_context(storage))

    claimed.assert_called_once()
    storage.claim_due_playbook_aggregation.return_value = None
    scheduler._run_context(_context(storage))
    claimed.assert_called_once()  # empty authoritative claim stops rescheduling
    assert captured["aggregation_claim"] == claim
    assert captured["residual_batch_limit"] == 8
    storage.finish_playbook_aggregation_claim.assert_called_once()
    assert storage.finish_playbook_aggregation_claim.call_args.kwargs["success"] is True
    assert (
        storage.finish_playbook_aggregation_claim.call_args.kwargs[
            "backlog_retry_after_seconds"
        ]
        == 1
    )
    assert (
        storage.finish_playbook_aggregation_claim.call_args.kwargs["backlog"] == after
    )
    storage.get_playbook_aggregation_backlog.assert_called_once_with("v1")
    assert "state=succeeded" in caplog.text


def test_scheduler_drains_invalidation_page_before_llm_work(
    monkeypatch, caplog
) -> None:
    claim = PlaybookAggregationClaim("v1", "owner", 7, 3, 10_000)
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.next_playbook_aggregation_operation.return_value = None
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.return_value = claim
    storage.get_playbook_aggregation_invalidations.return_value = [
        SimpleNamespace(invalidation_id=value)
        for value in range(
            1, aggregation_scheduler.AGGREGATION_INVALIDATION_BATCH_SIZE + 2
        )
    ]
    storage.apply_playbook_aggregation_invalidations.return_value = True
    after = PlaybookAggregationBacklog(0, 0, 1)
    storage.get_playbook_aggregation_backlog.return_value = after
    storage.finish_playbook_aggregation_claim.return_value = True
    run = MagicMock()
    monkeypatch.setattr(aggregation_scheduler, "PlaybookAggregator", run)
    caplog.set_level(logging.INFO, logger=aggregation_scheduler.logger.name)

    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [], worker_id="worker"
    )
    scheduler._run_context(_context(storage))

    requested = storage.get_playbook_aggregation_invalidations.call_args.kwargs
    assert requested["limit"] == (
        aggregation_scheduler.AGGREGATION_INVALIDATION_BATCH_SIZE + 1
    )
    applied_ids = storage.apply_playbook_aggregation_invalidations.call_args.args[1]
    assert applied_ids == list(
        range(1, aggregation_scheduler.AGGREGATION_INVALIDATION_BATCH_SIZE + 1)
    )
    run.assert_not_called()
    assert storage.finish_playbook_aggregation_claim.call_args.kwargs["success"] is True
    assert "state=draining_invalidations" in caplog.text


def test_scheduler_keeps_pending_on_limiter_deferral(monkeypatch) -> None:
    storage = _claimed_storage()
    context = _context(storage)
    monkeypatch.setattr(
        aggregation_scheduler,
        "try_aggregation_capacity",
        MagicMock(return_value=nullcontext(False)),
    )
    deferred = MagicMock()
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [], worker_id="worker", on_scope_deferred=deferred
    )
    scheduler._run_context(context)
    storage.claim_due_playbook_aggregation.assert_not_called()
    storage.finish_playbook_aggregation_claim.assert_not_called()
    deferred.assert_called_once_with(context, scheduler._poll_interval_seconds)


def test_scheduler_throttles_idle_repair_scans(monkeypatch) -> None:
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.next_playbook_aggregation_operation.return_value = None
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.return_value = None
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [], worker_id="worker"
    )
    context = _context(storage)

    scheduler._run_context(context)
    scheduler._run_context(context)
    # The throttle key is an (org_id, project_id) TUPLE. In OSS no work-scope
    # provider is registered, so `current_project_id()` is None and the key is
    # ("org-1", None) -- which is exactly the property that keeps this
    # single-project behaviour unchanged after the enterprise re-key.
    scope = ("org-1", None)
    assert scope in scheduler._last_repair_at, (
        f"expected the throttle to be keyed {scope!r}; found "
        f"{list(scheduler._last_repair_at)!r}"
    )
    scheduler._last_repair_at[scope] -= (
        aggregation_scheduler._REPAIR_INTERVAL_SECONDS + 1
    )
    scheduler._run_context(context)

    assert storage.repair_playbook_aggregation_pending_state.call_count == 2
    assert storage.claim_due_playbook_aggregation.call_count == 3


class _FakeClock:
    """Monotonic clock advanced only by the heartbeat's own waits."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now


def _drive(
    heartbeat: aggregation_scheduler.AggregationLeaseHeartbeat,
    clock: _FakeClock,
    *,
    max_waits: int = 1000,
) -> None:
    """Run the heartbeat loop inline; each wait advances the fake clock.

    The loop is stopped (wait returns True) after ``max_waits`` waits, so a
    heartbeat that never gives up cannot hang the test.
    """

    def wait(timeout: float) -> bool:
        clock.waits.append(timeout)
        if len(clock.waits) > max_waits:
            return True
        clock.now += timeout
        return False

    heartbeat._stop.wait = MagicMock(side_effect=wait)
    heartbeat._run()


def _heartbeat(
    storage: Any, clock: _FakeClock, *, project_id: str | None = None
) -> aggregation_scheduler.AggregationLeaseHeartbeat:
    return aggregation_scheduler.AggregationLeaseHeartbeat(
        storage,
        PlaybookAggregationClaim("v1", "owner", 7, 3, 10_000),
        org_id="org-1",
        project_id=project_id,
        clock=clock,
    )


def test_lease_heartbeat_survives_one_failed_renewal() -> None:
    renewed = PlaybookAggregationClaim("v1", "owner", 7, 3, 20_000)
    storage = MagicMock()
    storage.renew_playbook_aggregation_claim.side_effect = [
        RuntimeError("db blip"),
        renewed,
    ]
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)

    _drive(heartbeat, clock, max_waits=2)

    heartbeat.require_live()
    assert heartbeat.claim is renewed
    assert clock.waits == [
        aggregation_scheduler.AGGREGATION_RENEWAL_INTERVAL_SECONDS,
        aggregation_scheduler.AGGREGATION_RENEWAL_RETRY_SECONDS,
        aggregation_scheduler.AGGREGATION_RENEWAL_INTERVAL_SECONDS,
    ]


def test_lease_heartbeat_success_resets_the_deadline() -> None:
    storage = MagicMock()
    claim = PlaybookAggregationClaim("v1", "owner", 7, 3, 10_000)
    # Fail for most of a lease, recover once, then fail again: the deadline is
    # measured from the recovery, so the run survives well past start + lease.
    storage.renew_playbook_aggregation_claim.side_effect = [
        *[RuntimeError("db blip")] * 10,
        claim,
        *[RuntimeError("db blip")] * 10,
    ]
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)

    _drive(heartbeat, clock, max_waits=21)

    assert clock.now - 1000.0 > aggregation_scheduler.AGGREGATION_LEASE_SECONDS
    heartbeat.require_live()


def test_lease_heartbeat_gives_up_once_the_lease_is_untrusted() -> None:
    storage = MagicMock()
    errors = [RuntimeError(f"db down {i}") for i in range(1000)]
    storage.renew_playbook_aggregation_claim.side_effect = errors
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)

    _drive(heartbeat, clock)

    deadline = (
        1000.0
        + aggregation_scheduler.AGGREGATION_LEASE_SECONDS
        - aggregation_scheduler.AGGREGATION_LEASE_SAFETY_MARGIN_SECONDS
    )
    # It stopped by itself, exactly at the deadline and not after it.
    assert len(clock.waits) < 1000
    assert clock.now == deadline
    calls = storage.renew_playbook_aggregation_claim.call_count
    with pytest.raises(RuntimeError, match="lease was lost") as lost:
        heartbeat.require_live()
    assert lost.value.__cause__ is errors[calls - 1]


def test_lease_heartbeat_does_not_give_up_one_retry_early() -> None:
    storage = MagicMock()
    storage.renew_playbook_aggregation_claim.side_effect = RuntimeError("db down")
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)
    deadline = (
        1000.0
        + aggregation_scheduler.AGGREGATION_LEASE_SECONDS
        - aggregation_scheduler.AGGREGATION_LEASE_SAFETY_MARGIN_SECONDS
    )
    # Stop the loop just before the deadline: still live.
    retries = int(
        (deadline - 1000.0 - aggregation_scheduler.AGGREGATION_RENEWAL_INTERVAL_SECONDS)
        // aggregation_scheduler.AGGREGATION_RENEWAL_RETRY_SECONDS
    )
    _drive(heartbeat, clock, max_waits=retries)

    assert clock.now < deadline
    heartbeat.require_live()


def test_lease_heartbeat_loses_the_lease_at_once_when_the_fence_is_taken() -> None:
    storage = MagicMock()
    storage.renew_playbook_aggregation_claim.return_value = None
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)

    _drive(heartbeat, clock)

    assert storage.renew_playbook_aggregation_claim.call_count == 1
    with pytest.raises(RuntimeError, match="lease was lost") as lost:
        heartbeat.require_live()
    assert lost.value.__cause__ is None


def _progress_records(caplog: Any) -> list[tuple[str, str, logging.LogRecord]]:
    """(state, reason, record) for each heartbeat progress report, in order."""
    out = []
    for record in caplog.records:
        message = record.getMessage()
        if "event=playbook_aggregation_progress" not in message:
            continue
        fields = dict(part.split("=", 1) for part in message.split() if "=" in part)
        out.append((fields["state"], fields["reason"], record))
    return out


def test_heartbeat_labels_retries_and_the_give_up_truthfully(caplog) -> None:
    storage = MagicMock()
    errors = [RuntimeError(f"db down {i}") for i in range(1000)]
    storage.renew_playbook_aggregation_claim.side_effect = errors
    caplog.set_level(logging.WARNING, logger=aggregation_scheduler.logger.name)
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)

    _drive(heartbeat, clock)

    calls = storage.renew_playbook_aggregation_claim.call_count
    reports = _progress_records(caplog)
    # One report per failed attempt: every attempt but the last is a retry
    # while the lease is still trusted; the last is the single give-up.
    assert len(reports) == calls
    assert [(state, reason) for state, reason, _ in reports[:-1]] == [
        ("renewal_retrying", "renewal_failed")
    ] * (calls - 1)
    state, reason, give_up = reports[-1]
    assert (state, reason) == ("lease_lost", "renewal_deadline_exceeded")
    assert give_up.exc_info is not None
    logged = give_up.exc_info[1]
    assert logged is not None
    assert logged.__cause__ is errors[calls - 1]


def test_heartbeat_reports_a_taken_fence_as_lease_lost(
    caplog, transient_failure_classifier
) -> None:
    from reflexio.server import background_work

    scope = "playbook-aggregation-heartbeat:org-1:None:v1"
    background_work.report_background_failure(
        aggregation_scheduler.logger,
        "playbook_aggregation_progress",
        transient_failure_classifier("dropped"),
        scope=scope,
    )
    streak_before = background_work._streaks[scope]
    caplog.clear()
    storage = MagicMock()
    storage.renew_playbook_aggregation_claim.return_value = None
    caplog.set_level(logging.WARNING, logger=aggregation_scheduler.logger.name)
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)

    _drive(heartbeat, clock)

    reports = _progress_records(caplog)
    assert [(state, reason) for state, reason, _ in reports] == [
        ("lease_lost", "fence_taken")
    ]
    # WARNING, not ERROR: the caller already reports the run's own
    # `require_live` error at ERROR, so this must not double-report it.
    (_, _, record) = reports[0]
    assert record.levelno == logging.WARNING
    assert record.exc_info is None
    assert f"scope={scope} " in record.getMessage()
    # Not a renewal failure: the streak is neither extended nor ended.
    assert background_work._streaks[scope] == streak_before


def test_recovered_renewal_error_is_not_the_cause_of_a_later_loss() -> None:
    claim = PlaybookAggregationClaim("v1", "owner", 7, 3, 10_000)
    storage = MagicMock()
    # failure -> recovery -> fence taken: the loss must not chain the
    # recovered error, or its classification would follow a stale cause.
    storage.renew_playbook_aggregation_claim.side_effect = [
        RuntimeError("db blip"),
        claim,
        None,
    ]
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)

    _drive(heartbeat, clock)

    with pytest.raises(RuntimeError, match="lease was lost") as lost:
        heartbeat.require_live()
    assert lost.value.__cause__ is None


def test_require_live_fails_when_a_renewal_hangs_past_the_deadline() -> None:
    storage = MagicMock()
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)
    # No renewal ever completes (e.g. a call blocked on a stalled socket).
    clock.now += (
        aggregation_scheduler.AGGREGATION_LEASE_SECONDS
        - aggregation_scheduler.AGGREGATION_LEASE_SAFETY_MARGIN_SECONDS
    )

    with pytest.raises(RuntimeError, match="lease was lost"):
        heartbeat.require_live()


def test_lease_heartbeat_stops_promptly_in_the_retry_cadence(monkeypatch) -> None:
    import threading

    monkeypatch.setattr(
        aggregation_scheduler, "AGGREGATION_RENEWAL_INTERVAL_SECONDS", 0.01
    )
    failed = threading.Event()

    def renew(*_args: Any, **_kwargs: Any) -> Any:
        failed.set()
        raise RuntimeError("db down")

    storage = MagicMock()
    storage.renew_playbook_aggregation_claim.side_effect = renew
    heartbeat = aggregation_scheduler.AggregationLeaseHeartbeat(
        storage,
        PlaybookAggregationClaim("v1", "owner", 7, 3, 10_000),
        org_id="org-1",
        project_id=None,
    )
    heartbeat.start()
    assert failed.wait(timeout=5)
    assert heartbeat._thread is not None

    started = time.monotonic()
    heartbeat.stop()

    # The thread was parked in a 10 s retry wait; stop() must cut it short.
    assert time.monotonic() - started < 2
    assert not heartbeat._thread.is_alive()
    heartbeat.require_live()


@pytest.mark.parametrize(
    "failing_operation",
    [
        "repair_playbook_aggregation_pending_state",
        "claim_due_playbook_aggregation",
        "finish_playbook_aggregation_claim",
    ],
)
def test_org_failure_defers_only_that_org_and_recovers(
    failing_operation, monkeypatch, caplog
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: clock[0])
    broken = MagicMock(supports_incremental_playbook_aggregation=True)
    healthy = MagicMock(supports_incremental_playbook_aggregation=True)
    for storage in (broken, healthy):
        storage.repair_playbook_aggregation_pending_state.return_value = []
        storage.claim_due_playbook_aggregation.return_value = None
    healthy.claim_due_playbook_aggregation.return_value = PlaybookAggregationClaim(
        "v1", "healthy-owner", 1, 0, 2000
    )
    healthy.get_playbook_aggregation_invalidations.return_value = [
        SimpleNamespace(invalidation_id=i)
        for i in range(aggregation_scheduler.AGGREGATION_INVALIDATION_BATCH_SIZE + 1)
    ]
    monkeypatch.setattr(
        aggregation_scheduler.AggregationLeaseHeartbeat, "start", lambda _: None
    )
    if failing_operation == "finish_playbook_aggregation_claim":
        broken.claim_due_playbook_aggregation.return_value = PlaybookAggregationClaim(
            "v1", "owner", 1, 0, 2000
        )
        broken.get_playbook_aggregation_invalidations.return_value = [
            SimpleNamespace(invalidation_id=i)
            for i in range(
                aggregation_scheduler.AGGREGATION_INVALIDATION_BATCH_SIZE + 1
            )
        ]
    failure = getattr(broken, failing_operation)
    failure.side_effect = RuntimeError("database unavailable")
    contexts = [_context(broken), _context(healthy)]
    contexts[1].org_id = "org-2"
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: contexts
    )

    scheduler._run_once()
    assert failure.call_count == 1
    assert healthy.claim_due_playbook_aggregation.call_count == 1
    assert healthy.finish_playbook_aggregation_claim.call_count == 1
    assert healthy.finish_playbook_aggregation_claim.call_args.kwargs["success"] is True
    assert "org_id=org-1" in caplog.text
    expected_stage = {
        "repair_playbook_aggregation_pending_state": "repair",
        "claim_due_playbook_aggregation": "claim",
        "finish_playbook_aggregation_claim": "finalization",
    }[failing_operation]
    assert f"stage={expected_stage}" in caplog.text
    clock[0] += 299
    scheduler._run_once()
    assert failure.call_count == 1
    assert healthy.claim_due_playbook_aggregation.call_count == 2
    assert healthy.finish_playbook_aggregation_claim.call_count == 2

    failure.side_effect = None
    broken.claim_due_playbook_aggregation.return_value = None
    clock[0] += 1
    scheduler._run_once()
    assert "org-1" not in scheduler._retry_after
    assert healthy.claim_due_playbook_aggregation.call_count == 3
    assert healthy.finish_playbook_aggregation_claim.call_count == 3


def test_failed_repair_attempt_is_throttled(monkeypatch) -> None:
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.next_playbook_aggregation_operation.return_value = None
    storage.repair_playbook_aggregation_pending_state.side_effect = RuntimeError("down")
    storage.claim_due_playbook_aggregation.return_value = None
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: 1000.0)
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: []
    )
    with pytest.raises(RuntimeError, match="down"):
        scheduler._run_context(_context(storage))
    scheduler._run_context(_context(storage))
    storage.repair_playbook_aggregation_pending_state.assert_called_once()


def test_context_provider_failure_remains_recoverable(caplog) -> None:
    provider = MagicMock(side_effect=[RuntimeError("repository unavailable"), []])
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=provider
    )
    scheduler._run_once()
    scheduler._run_once()
    assert provider.call_count == 2
    assert "stage=context_provider" in caplog.text


def test_stopped_local_scheduler_drops_captured_context(monkeypatch) -> None:
    monkeypatch.delenv("DEPLOYMENT_MODE", raising=False)
    aggregation_scheduler._LOCAL_SCHEDULERS.clear()
    monkeypatch.setattr(
        aggregation_scheduler.PlaybookAggregationScheduler,
        "start",
        MagicMock(),
    )
    monkeypatch.setattr(
        aggregation_scheduler.PlaybookAggregationScheduler,
        "is_running",
        MagicMock(return_value=False),
    )
    storage = MagicMock(spec=SQLiteStorage, db_path=":memory:")
    first_context = _context(storage)
    first = aggregation_scheduler.ensure_local_playbook_aggregation_scheduler(
        first_context
    )
    assert first is not None

    first._on_stopped()
    second_context = _context(storage)
    second = aggregation_scheduler.ensure_local_playbook_aggregation_scheduler(
        second_context
    )

    assert second is not None
    assert second is not first
    assert list(second._context_provider()) == [second_context]


def test_local_aggregation_refreshes_context_without_moving_prior_receipts(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("DEPLOYMENT_MODE", raising=False)
    monkeypatch.setattr(aggregation_scheduler, "_LOCAL_SCHEDULERS", {})
    scheduler_type = aggregation_scheduler.PlaybookAggregationScheduler
    monkeypatch.setattr(scheduler_type, "start", MagicMock())
    monkeypatch.setattr(scheduler_type, "is_running", MagicMock(return_value=True))

    stores = [
        SQLiteStorage(org_id="org-1", db_path=str(tmp_path / name))
        for name in ("before.db", "before.db", "after.db")
    ]
    try:
        initial, same_target, new_target = [_context(storage) for storage in stores]
        first = aggregation_scheduler.ensure_local_playbook_aggregation_scheduler(
            initial
        )
        assert first is not None
        receipt = stores[0].submit_playbook_aggregation_operation("prior", "v1")

        assert (
            aggregation_scheduler.ensure_local_playbook_aggregation_scheduler(
                same_target
            )
            is first
        )
        assert tuple(first._context_provider()) == (same_target,)
        # A tick started before reconfiguration can see committed receipts, but
        # it must defer rather than claim under the superseded configuration.
        first._run_context(initial)
        assert (
            stores[1].get_playbook_aggregation_operation(receipt.operation_id)
            == receipt
        )

        second = aggregation_scheduler.ensure_local_playbook_aggregation_scheduler(
            new_target
        )
        assert second is not None and second is not first
        assert tuple(second._context_provider()) == (new_target,)
        assert (
            stores[2].get_playbook_aggregation_operation(receipt.operation_id) is None
        )
        assert tuple(first._context_provider()) == (same_target,)
        assert (
            stores[1].get_playbook_aggregation_operation(receipt.operation_id)
            == receipt
        )
    finally:
        aggregation_scheduler._LOCAL_SCHEDULERS.clear()
        for storage in stores:
            storage.conn.close()


def test_scheduler_keeps_sqlite_work_pending_when_vector_index_is_unavailable(
    tmp_path, monkeypatch, caplog
) -> None:
    monkeypatch.setattr(SQLiteStorage, "_try_load_sqlite_vec", lambda _self: False)
    storage = SQLiteStorage(org_id="org-1", db_path=str(tmp_path / "missing-vec.db"))
    storage.schedule_playbook_aggregation("v1")
    caplog.set_level(logging.WARNING, logger=aggregation_scheduler.logger.name)

    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [], worker_id="worker"
    )
    scheduler._run_context(_context(storage))

    state = storage.conn.execute(
        "SELECT pending FROM playbook_aggregation_state WHERE agent_version='v1'"
    ).fetchone()
    assert state is not None and int(state[0]) == 1
    assert storage.supports_incremental_playbook_aggregation is False
    assert "blocked_missing_vector_index" in caplog.text


@pytest.mark.parametrize(
    ("run_result", "expected"),
    [
        ({"playbooks_generated": 0}, "embedding_pending=0"),
        ({"playbooks_generated": 0, "embedding_pending": 2}, "embedding_pending=2"),
    ],
    ids=["idle_run", "starved_run"],
)
def test_succeeded_log_distinguishes_a_starved_run_from_an_idle_one(
    monkeypatch, caplog, run_result: dict[str, int], expected: str
) -> None:
    """A run that created nothing for want of vectors must not read as idle.

    Candidates without an embedding are dispositioned residual/embedding_pending,
    but `residual` sums three unrelated reasons, so at the log line a run starved
    of embeddings looked exactly like one with no work: `state=succeeded
    creations=0`. That is the shape an embedding outage takes in the logs, so it
    has to be readable there.
    """
    claim = PlaybookAggregationClaim("v1", "owner", 7, 3, 10_000)
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.next_playbook_aggregation_operation.return_value = None
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.return_value = claim
    storage.get_playbook_aggregation_backlog.return_value = PlaybookAggregationBacklog(
        4, 1, 0, residual_retry_after_seconds=60
    )
    storage.get_playbook_aggregation_invalidations.return_value = []
    storage.finish_playbook_aggregation_claim.return_value = True

    class Aggregator:
        def __init__(self, **kwargs: object) -> None: ...

        def run(self, _request: object) -> dict[str, int]:
            return run_result

    monkeypatch.setattr(aggregation_scheduler, "PlaybookAggregator", Aggregator)
    monkeypatch.setattr(aggregation_scheduler, "_aggregation_budget", lambda: 8)
    monkeypatch.setattr(
        "reflexio.lib.generation_client.create_generation_litellm_client",
        lambda _context: MagicMock(),
    )
    caplog.set_level(logging.INFO, logger=aggregation_scheduler.logger.name)

    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [], worker_id="worker"
    )
    scheduler._run_context(_context(storage))

    assert "state=succeeded" in caplog.text
    assert "creations=0" in caplog.text
    assert expected in caplog.text


def test_backlog_failure_finishes_as_failure_and_releases_the_lease(
    monkeypatch, caplog
) -> None:
    """A failing backlog read must not be reported to ``finish`` as success.

    If ``success`` is set BEFORE the backlog read and that read raises,
    ``success`` is already True, so the ``finally:`` block calls
    ``finish(success=True, backlog=None)`` -- and ``finish`` recomputes the
    backlog when it is None, re-running the same failing query and raising a
    SECOND time, this time out of ``finally:``. The claim lease is then never
    released, and the scheduler backs off the whole ORG rather than the one
    failing unit.

    In production that showed as two tracebacks per cycle, one from
    ``_run_context`` and one from ``finish``, with an aggregation unit stalled
    behind a lease nobody released.

    With ``success`` set first, this test fails with ``assert True is False``
    on the ``success`` kwarg.
    """
    claim = PlaybookAggregationClaim("v1", "owner", 7, 3, 10_000)
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.return_value = claim
    storage.get_playbook_aggregation_invalidations.return_value = []
    storage.finish_playbook_aggregation_claim.return_value = True
    # The production failure: the backlog read raises.
    storage.get_playbook_aggregation_backlog.side_effect = RuntimeError(
        "more than one row returned by a subquery used as an expression"
    )

    class Aggregator:
        def __init__(self, **kwargs: object) -> None: ...

        def run(self, _request: object) -> dict[str, int]:
            return {"playbooks_generated": 1}

    monkeypatch.setattr(aggregation_scheduler, "PlaybookAggregator", Aggregator)
    monkeypatch.setattr(aggregation_scheduler, "_aggregation_budget", lambda: 8)
    monkeypatch.setattr(
        "reflexio.lib.generation_client.create_generation_litellm_client",
        lambda _context: MagicMock(),
    )
    caplog.set_level(logging.INFO, logger=aggregation_scheduler.logger.name)

    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [], worker_id="worker"
    )
    # Must not propagate: the retryable-failure handler owns this.
    scheduler._run_context(_context(storage))

    storage.finish_playbook_aggregation_claim.assert_called_once()
    kwargs = storage.finish_playbook_aggregation_claim.call_args.kwargs
    assert kwargs["success"] is False, (
        "a failed backlog read was reported to finish as a SUCCESS, so finish "
        "recomputes the backlog, raises again out of `finally:` and strands "
        "the lease"
    )
    assert kwargs["backlog"] is None
    assert "state=retryable_failed" in caplog.text


def test_one_failing_scope_does_not_starve_its_siblings(monkeypatch) -> None:
    """The failure backoff is per (org, project), not per org.

    `_retry_after` is a correctness gate, not just a backoff. Keyed by org, one
    project that fails repeatedly would skip EVERY later project of that org --
    the same starvation the per-scope repair throttle exists to remove,
    arriving by a different route.

    Two contexts for one org. The first raises; the second must still run.
    """
    good = MagicMock(supports_incremental_playbook_aggregation=True)
    good.repair_playbook_aggregation_pending_state.return_value = []
    good.claim_due_playbook_aggregation.return_value = None

    bad = MagicMock(supports_incremental_playbook_aggregation=True)
    bad.repair_playbook_aggregation_pending_state.side_effect = RuntimeError("boom")

    bad_context, good_context = _context(bad), _context(good)
    # Map CONTEXT -> scope rather than pulling from an iterator: the scheduler
    # calls _repair_scope_key twice per context (once in _run_once for the
    # backoff, once in _run_context for the repair throttle), so an iterator
    # desyncs after the first context and then raises StopIteration.
    scope_by_storage = {
        id(bad_context.storage): ("org-1", "prj_a"),
        id(good_context.storage): ("org-1", "prj_b"),
    }
    monkeypatch.setattr(
        aggregation_scheduler.PlaybookAggregationScheduler,
        "_repair_scope_key",
        staticmethod(lambda context: scope_by_storage[id(context.storage)]),
    )

    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [bad_context, good_context], worker_id="w"
    )
    scheduler._run_once()

    assert good.claim_due_playbook_aggregation.call_count == 1, (
        "the second project was skipped because the first one's failure was "
        "recorded against the whole org"
    )
    assert list(scheduler._retry_after) == [("org-1", "prj_a")], (
        f"backoff should name only the failing scope, got {scheduler._retry_after}"
    )


def test_throttle_state_is_pruned_for_scopes_that_disappear(monkeypatch) -> None:
    """Keying by project must not leak an entry per project ever seen.

    The (org, project) key holds one entry per project rather than per ORG, so
    without pruning a long-running scheduler accumulates the lifetime project
    churn of the whole fleet.

    Pruning to the scopes seen in a COMPLETED pass changes no throttling
    semantics -- a scope the provider stopped yielding has no work, and a
    returning one starts with a clean slot, exactly as a new project does.
    """
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.return_value = None

    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [_context(storage)], worker_id="w"
    )
    # State left behind by projects that no longer exist.
    scheduler._last_repair_at[("org-1", "prj_deleted")] = time.monotonic()
    scheduler._retry_after[("org-9", "prj_gone")] = time.monotonic() + 999

    monkeypatch.setattr(
        aggregation_scheduler.PlaybookAggregationScheduler,
        "_repair_scope_key",
        staticmethod(lambda _context: ("org-1", "prj_live")),
    )
    scheduler._run_once()

    assert ("org-1", "prj_deleted") not in scheduler._last_repair_at
    assert ("org-9", "prj_gone") not in scheduler._retry_after
    assert ("org-1", "prj_live") in scheduler._last_repair_at, (
        "pruning removed the scope that WAS yielded this pass"
    )


@pytest.mark.parametrize("unavailable", [False, True])
def test_sparse_tick_retains_live_scope_backoff(unavailable: bool) -> None:
    live = ("org-1", "project-1")
    removed = ("org-2", "project-2")
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [],
        scope_inventory_provider=lambda: None if unavailable else [live],
    )
    scheduler._retry_after.update({live: 100, removed: 100})
    scheduler._last_repair_at.update({live: 50, removed: 50})
    scheduler._run_once()
    expected = {live, removed} if unavailable else {live}
    assert set(scheduler._retry_after) == expected
    assert set(scheduler._last_repair_at) == expected


def test_partial_inventory_does_not_prune(caplog) -> None:
    def inventory():
        yield ("org-1", "project-1")
        raise RuntimeError("incomplete directory")

    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [],
        scope_inventory_provider=inventory,
    )
    scheduler._retry_after[("org-2", "project-2")] = 100
    scheduler._run_once()
    assert scheduler._retry_after == {("org-2", "project-2"): 100}
    assert "stage=scope_inventory" in caplog.text


def test_shutdown_does_not_prune_partial_sweep() -> None:
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [],
    )
    scheduler._retry_after[("org-1", None)] = 100
    scheduler._stop_event.set()
    scheduler._run_once()
    assert scheduler._retry_after == {("org-1", None): 100}


def test_shutdown_during_inventory_does_not_prune() -> None:
    def inventory():
        yield ("org-1", "project-1")
        scheduler._stop_event.set()

    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [],
        scope_inventory_provider=inventory,
    )
    scheduler._retry_after[("org-2", "project-2")] = 100
    scheduler._run_once()
    assert scheduler._retry_after == {("org-2", "project-2"): 100}


def test_sparse_provider_retains_preclaim_failures_and_remaining_backoff(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: now[0])
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.side_effect = RuntimeError(
        "transient claim failure"
    )
    context = _context(storage)
    deferred = MagicMock()
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [context],
        on_scope_deferred=deferred,
    )
    scheduler._run_once()
    deferred.assert_called_once_with(context, 300)
    now[0] += 20
    scheduler._run_once()
    assert deferred.call_args.args == (context, 280)
    assert storage.claim_due_playbook_aggregation.call_count == 1
    now[0] += 281
    storage.claim_due_playbook_aggregation.side_effect = None
    storage.claim_due_playbook_aggregation.return_value = None
    scheduler._run_once()
    assert storage.claim_due_playbook_aggregation.call_count == 2
    assert deferred.call_count == 2


def test_deferred_callback_failure_does_not_starve_later_scopes(monkeypatch, caplog):
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: 100.0)
    broken = MagicMock(supports_incremental_playbook_aggregation=True)
    broken.repair_playbook_aggregation_pending_state.return_value = []
    broken.claim_due_playbook_aggregation.side_effect = RuntimeError(
        "original storage failure"
    )
    healthy = MagicMock(supports_incremental_playbook_aggregation=True)
    healthy.repair_playbook_aggregation_pending_state.return_value = []
    healthy.claim_due_playbook_aggregation.return_value = None
    first, second = _context(broken), _context(healthy)
    second.org_id = "org-2"
    callback = MagicMock(side_effect=RuntimeError("callback failure"))
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [first, second],
        on_scope_deferred=callback,
    )
    scheduler._run_once()  # storage failure path
    scheduler._run_once()  # remaining-backoff path
    assert callback.call_count == 2
    assert healthy.claim_due_playbook_aggregation.call_count == 2
    assert broken.claim_due_playbook_aggregation.call_count == 1
    assert "original storage failure" in caplog.text
    assert "playbook_aggregation_scope_defer_failed" in caplog.text


def test_transient_org_failure_is_a_warning_and_still_backs_off(
    monkeypatch, caplog, transient_failure_classifier
) -> None:
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: 100.0)
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.side_effect = transient_failure_classifier(
        "server closed the connection unexpectedly"
    )
    deferred = MagicMock()
    context = _context(storage)
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [context], on_scope_deferred=deferred
    )
    caplog.set_level(logging.INFO, logger=aggregation_scheduler.logger.name)

    scheduler._run_once()

    failures = [r for r in caplog.records if "scheduler_org_failed" in r.getMessage()]
    assert [r.levelno for r in failures] == [logging.WARNING]
    assert not failures[0].exc_info
    assert scheduler._retry_after == {("org-1", None): 400.0}
    deferred.assert_called_once_with(context, 300.0)


def test_lease_lost_to_a_dropped_connection_stays_transient(
    caplog, transient_failure_classifier
) -> None:
    from reflexio.server.background_work import is_transient_failure

    storage = MagicMock()
    storage.renew_playbook_aggregation_claim.side_effect = transient_failure_classifier(
        "SSL connection has been closed unexpectedly"
    )
    caplog.set_level(logging.WARNING, logger=aggregation_scheduler.logger.name)
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock)

    _drive(heartbeat, clock)

    with pytest.raises(RuntimeError, match="lease was lost") as lost:
        heartbeat.require_live()

    assert is_transient_failure(lost.value)
    renewals = [r for r in caplog.records if "renewal_failed" in r.getMessage()]
    assert renewals
    assert {r.levelno for r in renewals} == {logging.WARNING}


def test_heartbeat_scope_names_the_org_project_and_version(
    caplog, transient_failure_classifier
) -> None:
    storage = MagicMock()
    storage.renew_playbook_aggregation_claim.side_effect = transient_failure_classifier(
        "SSL connection has been closed unexpectedly"
    )
    caplog.set_level(logging.WARNING, logger=aggregation_scheduler.logger.name)
    clock = _FakeClock()
    heartbeat = _heartbeat(storage, clock, project_id="proj-a")

    _drive(heartbeat, clock, max_waits=1)

    (record,) = [r for r in caplog.records if "renewal_failed" in r.getMessage()]
    assert "scope=playbook-aggregation-heartbeat:org-1:proj-a:v1 " in (
        record.getMessage()
    )


def test_heartbeat_renewal_ends_its_streak(transient_failure_classifier) -> None:
    from reflexio.server import background_work

    scope = "playbook-aggregation-heartbeat:org-1:proj-a:v1"
    background_work.report_background_failure(
        aggregation_scheduler.logger,
        "playbook_aggregation_progress",
        transient_failure_classifier("dropped"),
        scope=scope,
    )
    other = "playbook-aggregation-heartbeat:org-2:proj-a:v1"
    background_work.report_background_failure(
        aggregation_scheduler.logger,
        "playbook_aggregation_progress",
        transient_failure_classifier("dropped"),
        scope=other,
    )
    claim = PlaybookAggregationClaim("v1", "owner", 7, 3, 10_000)
    storage = MagicMock()
    storage.renew_playbook_aggregation_claim.return_value = claim
    heartbeat = aggregation_scheduler.AggregationLeaseHeartbeat(
        storage, claim, org_id="org-1", project_id="proj-a"
    )
    heartbeat._stop.wait = MagicMock(side_effect=[False, True])

    heartbeat._run()

    assert scope not in background_work._streaks
    assert other in background_work._streaks


def _claimed_storage() -> MagicMock:
    storage = MagicMock(supports_incremental_playbook_aggregation=True)
    storage.repair_playbook_aggregation_pending_state.return_value = []
    storage.claim_due_playbook_aggregation.return_value = PlaybookAggregationClaim(
        "v1", "owner", 1, 0, 2000
    )
    # More invalidations than one batch: the run drains them and never builds
    # an aggregator, which keeps this a pure scheduler test.
    storage.get_playbook_aggregation_invalidations.return_value = [
        SimpleNamespace(invalidation_id=i)
        for i in range(aggregation_scheduler.AGGREGATION_INVALIDATION_BATCH_SIZE + 1)
    ]
    storage.apply_playbook_aggregation_invalidations.return_value = True
    storage.finish_playbook_aggregation_claim.return_value = True
    return storage


def test_run_org_and_finalize_streaks_each_end_on_their_own_success(
    monkeypatch, transient_failure_classifier
) -> None:
    from reflexio.server import background_work

    clock = [1000.0]
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        aggregation_scheduler.AggregationLeaseHeartbeat, "start", lambda _: None
    )
    storage = _claimed_storage()
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [_context(storage)]
    )
    org_scope = "playbook-aggregation-org:org-1:None"
    run_scope = "playbook-aggregation-run:org-1:None:v1"

    # Tick 1: the claim itself fails, so the org-level unit failed.
    storage.claim_due_playbook_aggregation.side_effect = transient_failure_classifier(
        "server closed the connection unexpectedly"
    )
    scheduler._run_once()
    assert set(background_work._streaks) == {org_scope}

    # Tick 2: the claim works (the org unit recovered) but the run fails and
    # is swallowed in `_run_context`: only the run's own streak grows.
    clock[0] += aggregation_scheduler._REPAIR_INTERVAL_SECONDS + 1
    storage.claim_due_playbook_aggregation.side_effect = None
    storage.get_playbook_aggregation_backlog.side_effect = transient_failure_classifier(
        "SSL connection has been closed unexpectedly"
    )
    scheduler._run_once()
    assert set(background_work._streaks) == {run_scope}

    # Tick 3: the aggregator really runs and completes; all units healthy.
    storage.get_playbook_aggregation_backlog.side_effect = None
    storage.get_playbook_aggregation_backlog.return_value = PlaybookAggregationBacklog(
        0, 0, 0
    )
    _run_the_aggregator(monkeypatch, storage, result={})
    scheduler._run_once()
    assert background_work._streaks == {}


def test_run_and_finalize_failures_use_distinct_scopes(
    monkeypatch, caplog, transient_failure_classifier
) -> None:
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(
        aggregation_scheduler.AggregationLeaseHeartbeat, "start", lambda _: None
    )
    storage = _claimed_storage()
    storage.get_playbook_aggregation_backlog.side_effect = transient_failure_classifier(
        "dropped"
    )
    storage.finish_playbook_aggregation_claim.side_effect = (
        transient_failure_classifier("dropped")
    )
    caplog.set_level(logging.WARNING, logger=aggregation_scheduler.logger.name)
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [_context(storage)]
    )

    scheduler._run_once()

    scopes = [
        message.split("scope=", 1)[1].split(" ", 1)[0]
        for message in (r.getMessage() for r in caplog.records)
        if "scope=" in message
    ]
    assert scopes == [
        "playbook-aggregation-run:org-1:None:v1",
        "playbook-aggregation-finalize:org-1:None:v1",
    ]


def _seed_streak(scope: str, exc: BaseException) -> None:
    from reflexio.server import background_work

    background_work.report_background_failure(
        aggregation_scheduler.logger, "seeded_failure", exc, scope=scope
    )


def test_a_context_with_aggregation_off_does_not_clear_the_org_streak(
    transient_failure_classifier,
) -> None:
    """Nothing was attempted, so nothing succeeded."""
    from reflexio.server import background_work

    org_scope = "playbook-aggregation-org:org-1:None"
    _seed_streak(org_scope, transient_failure_classifier("dropped"))
    context = _context(MagicMock(supports_incremental_playbook_aggregation=True))
    context.configurator = SimpleNamespace(
        get_config=lambda: SimpleNamespace(user_playbook_extractor_config=None)
    )
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [context]
    )

    scheduler._run_once()

    assert org_scope in background_work._streaks


def test_an_unavailable_inventory_does_not_clear_the_inventory_streak(
    transient_failure_classifier,
) -> None:
    from reflexio.server import background_work

    scope = "playbook-aggregation-inventory"
    _seed_streak(scope, transient_failure_classifier("dropped"))
    inventory: list[Iterable[tuple[str, str | None]] | None] = [None]
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [],
        scope_inventory_provider=lambda: inventory[0],
    )

    scheduler._run_once()
    assert scope in background_work._streaks

    inventory[0] = []
    scheduler._run_once()
    assert scope not in background_work._streaks


def test_finalization_streak_resets_when_finalization_succeeds_whatever_the_run(
    monkeypatch, transient_failure_classifier
) -> None:
    """Recovered finalization resets its own streak even for incomplete work."""
    from reflexio.server import background_work

    clock = [1000.0]
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        aggregation_scheduler.AggregationLeaseHeartbeat, "start", lambda _: None
    )

    storage = _claimed_storage()
    storage.get_playbook_aggregation_invalidations.return_value = []
    monkeypatch.setattr(
        "reflexio.lib.generation_client.create_generation_litellm_client",
        lambda _context: MagicMock(),
    )
    _run_the_aggregator(monkeypatch, storage, result={"retryable_failures": 1})
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [_context(storage)]
    )
    finalize_scope = "playbook-aggregation-finalize:org-1:None:v1"

    storage.finish_playbook_aggregation_claim.side_effect = (
        transient_failure_classifier("dropped")
    )
    scheduler._run_once()
    assert set(background_work._streaks) == {finalize_scope}

    clock[0] += aggregation_scheduler._REPAIR_INTERVAL_SECONDS + 1
    storage.finish_playbook_aggregation_claim.side_effect = None
    storage.finish_playbook_aggregation_claim.return_value = True
    scheduler._run_once()
    assert background_work._streaks == {}


def test_a_run_with_swallowed_cluster_failures_does_not_end_the_run_streak(
    monkeypatch, transient_failure_classifier
) -> None:
    from reflexio.server import background_work

    monkeypatch.setattr(
        aggregation_scheduler.AggregationLeaseHeartbeat, "start", lambda _: None
    )
    storage = _claimed_storage()
    _run_the_aggregator(monkeypatch, storage, result={"retryable_failures": 2})
    storage.get_playbook_aggregation_invalidations.return_value = []
    storage.get_playbook_aggregation_backlog.return_value = PlaybookAggregationBacklog(
        0, 0, 0
    )
    run_scope = "playbook-aggregation-run:org-1:None:v1"
    _seed_streak(run_scope, transient_failure_classifier("dropped"))
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [_context(storage)]
    )

    scheduler._run_once()
    assert run_scope in background_work._streaks

    _run_the_aggregator(monkeypatch, storage, result={})
    scheduler._run_once()
    assert run_scope not in background_work._streaks


def _run_the_aggregator(monkeypatch, storage, *, result) -> None:
    """Route the next claimed pass through the aggregator, not invalidations."""
    storage.get_playbook_aggregation_invalidations.return_value = []

    monkeypatch.setattr(
        "reflexio.lib.generation_client.create_generation_litellm_client",
        lambda _context: MagicMock(),
    )
    aggregator = MagicMock()
    aggregator.run.return_value = result
    monkeypatch.setattr(
        aggregation_scheduler, "PlaybookAggregator", MagicMock(return_value=aggregator)
    )


def test_invalidation_only_passes_do_not_end_the_run_streak(
    monkeypatch, caplog, transient_failure_classifier
) -> None:
    """Run failures interleaved with >1-batch invalidation pages
    (which skip the aggregator) must still escalate."""
    from reflexio.server import background_work

    clock = [1000.0]
    monkeypatch.setattr(background_work, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        aggregation_scheduler.AggregationLeaseHeartbeat, "start", lambda _: None
    )
    storage = _claimed_storage()  # 101 invalidations: an invalidation-only pass
    page = storage.get_playbook_aggregation_invalidations.return_value
    _run_the_aggregator(monkeypatch, storage, result={})
    storage.get_playbook_aggregation_backlog.side_effect = transient_failure_classifier(
        "SSL connection has been closed unexpectedly"
    )
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [_context(storage)]
    )
    caplog.set_level(logging.WARNING, logger=aggregation_scheduler.logger.name)

    for _ in range(3):
        storage.get_playbook_aggregation_invalidations.return_value = []
        scheduler._run_once()  # the aggregator runs; its backlog read fails
        clock[0] += 100
        storage.get_playbook_aggregation_invalidations.return_value = page
        storage.get_playbook_aggregation_backlog.side_effect = None
        scheduler._run_once()  # invalidation-only pass: no run happened
        storage.get_playbook_aggregation_backlog.side_effect = (
            transient_failure_classifier("dropped")
        )
        clock[0] += 100

    levels = [
        r.levelno
        for r in caplog.records
        if "scope=playbook-aggregation-run:" in r.getMessage()
    ]
    assert levels == [logging.WARNING, logging.WARNING, logging.ERROR]


def test_org_streak_ends_once_the_claim_succeeds_even_if_finalization_fails(
    monkeypatch, transient_failure_classifier
) -> None:
    from reflexio.server import background_work

    monkeypatch.setattr(
        aggregation_scheduler.AggregationLeaseHeartbeat, "start", lambda _: None
    )
    org_scope = "playbook-aggregation-org:org-1:None"
    _seed_streak(org_scope, transient_failure_classifier("dropped"))
    storage = _claimed_storage()
    storage.finish_playbook_aggregation_claim.side_effect = (
        transient_failure_classifier("dropped")
    )
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [_context(storage)]
    )

    scheduler._run_once()

    assert org_scope not in background_work._streaks
    assert "playbook-aggregation-finalize:org-1:None:v1" in background_work._streaks


@pytest.mark.parametrize(
    "partial",
    [
        {"skipped": "legacy cluster adoption pending", "adoption_pending": True},
        {"retryable_failures": 1},
        {"cluster_fence_losses": 1},
        {"embedding_pending": 3},
    ],
    ids=["adoption-pending", "retryable", "fence-loss", "embedding-pending"],
)
def test_a_partial_or_blocked_run_never_ends_the_run_streak(
    monkeypatch, caplog, transient_failure_classifier, partial
) -> None:
    """Escaping run failures alternating with runs that return
    without doing their work (e.g. legacy adoption blocked on swallowed
    embedding errors) must still escalate."""
    from reflexio.server import background_work

    clock = [1000.0]
    monkeypatch.setattr(background_work, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        aggregation_scheduler.AggregationLeaseHeartbeat, "start", lambda _: None
    )
    storage = _claimed_storage()
    storage.get_playbook_aggregation_backlog.return_value = PlaybookAggregationBacklog(
        0, 0, 0
    )
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [_context(storage)]
    )
    caplog.set_level(logging.WARNING, logger=aggregation_scheduler.logger.name)

    for _ in range(3):
        _run_the_aggregator(monkeypatch, storage, result={})
        storage.get_playbook_aggregation_backlog.side_effect = (
            transient_failure_classifier("dropped")
        )
        scheduler._run_once()  # the run fails and escapes
        clock[0] += 100
        storage.get_playbook_aggregation_backlog.side_effect = None
        _run_the_aggregator(monkeypatch, storage, result=dict(partial))
        scheduler._run_once()  # the run returns without doing its work
        clock[0] += 100

    levels = [
        r.levelno
        for r in caplog.records
        if "scope=playbook-aggregation-run:" in r.getMessage()
    ]
    assert levels == [logging.WARNING, logging.WARNING, logging.ERROR]


@pytest.mark.parametrize(
    "skip_reason",
    ["no cluster changes detected", "operation already applied"],
)
def test_a_healthy_no_work_run_ends_the_run_streak(
    monkeypatch, caplog, transient_failure_classifier, skip_reason
) -> None:
    """A run that read the store and found nothing to do recovered: it must end
    the streak, or blips an hour apart with quiet runs between them page."""
    from reflexio.server import background_work

    clock = [1000.0]
    monkeypatch.setattr(background_work, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(aggregation_scheduler.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        aggregation_scheduler.AggregationLeaseHeartbeat, "start", lambda _: None
    )
    storage = _claimed_storage()
    storage.get_playbook_aggregation_backlog.return_value = PlaybookAggregationBacklog(
        0, 0, 0
    )
    scheduler = aggregation_scheduler.PlaybookAggregationScheduler(
        context_provider=lambda: [_context(storage)]
    )
    caplog.set_level(logging.WARNING, logger=aggregation_scheduler.logger.name)

    for _ in range(3):
        _run_the_aggregator(monkeypatch, storage, result={})
        storage.get_playbook_aggregation_backlog.side_effect = (
            transient_failure_classifier("dropped")
        )
        scheduler._run_once()
        clock[0] += 200
        storage.get_playbook_aggregation_backlog.side_effect = None
        _run_the_aggregator(monkeypatch, storage, result={"skipped": skip_reason})
        scheduler._run_once()
        clock[0] += 200

    levels = [
        r.levelno
        for r in caplog.records
        if "scope=playbook-aggregation-run:" in r.getMessage()
    ]
    assert levels == [logging.WARNING] * 3
