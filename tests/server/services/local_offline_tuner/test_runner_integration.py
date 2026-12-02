"""The local runner on real SQLite: refusals, overlap, the switch, one tick."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from filelock import FileLock

from reflexio.profile_authoring_protocol import ESTIMATED_LIFETIME_POLICY
from reflexio.server.llm.providers.embedding_service_provider import (
    EmbeddingUnavailableError,
)
from reflexio.server.services.local_offline_tuner import runner
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from reflexio.server.services.offline_tuner.open_world_records import (
    RATE_LIMIT_RETRY_COOLDOWN_SECONDS,
    RETRY_ELIGIBLE_OUTCOME,
    SweepQueueEntry,
)
from tests.server.services.local_offline_tuner.support import (
    fake_dispatch,
    host_cli,
    idle_clock,
    local_context,
    refuse_network,
    seed_served_playbook,
)


@pytest.fixture
def org_id() -> str:
    return f"local-runner-{uuid4().hex}"


@pytest.fixture
def cli_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, org_id: str) -> Any:
    model = host_cli(monkeypatch, tmp_path, "claude-code")
    refuse_network(monkeypatch)
    context = local_context(tmp_path, monkeypatch, org_id, generation_model=model)
    yield context
    context.storage.conn.close()


def _progress(context: Any) -> list[tuple[int, str]]:
    return [
        (row.user_playbook_id, row.outcome)
        for row in context.storage.list_open_world_sweep_progress(limit=10)
    ]


def test_a_switched_off_tuner_refuses_before_reading_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, org_id: str
) -> None:
    model = host_cli(monkeypatch, tmp_path, "codex")
    context = local_context(
        tmp_path, monkeypatch, org_id, generation_model=model, enabled=False
    )
    seed_served_playbook(context.storage)

    with pytest.raises(runner.LocalTunerRefusedError) as refused:
        runner.begin_local_playbook_attempt(context)

    assert refused.value.code == "offline_tuner_disabled"
    assert _progress(context) == []
    assert runner.run_local_offline_tuner_once(context, clock=idle_clock).refused == (
        "offline_tuner_disabled"
    )
    context.storage.conn.close()


def test_an_empty_queue_starts_nothing_and_releases_the_lock(cli_context: Any) -> None:
    start = runner.begin_local_playbook_attempt(cli_context)

    assert (start.outcome, start.attempt) == ("queue_empty", None)
    # The lock was released: a second call answers the same, not "running".
    assert runner.begin_local_playbook_attempt(cli_context).outcome == "queue_empty"


def test_no_embeddings_refuses_before_any_model_call(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_served_playbook(cli_context.storage)
    dispatched = fake_dispatch(
        monkeypatch, model="local-cli/claude-code", provider="local-cli", now=0
    )

    def embeddings_off(*_args: Any, **_kwargs: Any) -> list[float]:
        # What the embedding provider answers when it is switched off.
        raise EmbeddingUnavailableError("Embedding provider is disabled")

    monkeypatch.setattr(cli_context.storage.llm_client, "get_embedding", embeddings_off)

    with pytest.raises(runner.LocalTunerRefusedError) as refused:
        runner.begin_local_playbook_attempt(cli_context)

    assert refused.value.code == "needs_embeddings"
    assert dispatched == []
    assert _progress(cli_context) == [], "a deployment refusal spends no turn"
    assert cli_context.storage.load_in_flight_open_world_attempt(now=0) is None


def test_an_unresolvable_generation_model_is_not_composed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, org_id: str
) -> None:
    context = local_context(
        tmp_path, monkeypatch, org_id, generation_model="local-cli/claude-code"
    )
    seed_served_playbook(context.storage)
    monkeypatch.setattr(
        context.configurator,
        "get_config",
        lambda: (_ for _ in ()).throw(RuntimeError("no generation provider")),
    )

    with pytest.raises(runner.LocalTunerRefusedError) as refused:
        runner.begin_local_playbook_attempt(context)

    assert refused.value.code == "tuner_not_composed"
    context.storage.conn.close()


def test_an_admission_in_progress_or_a_live_lease_refuses_a_second_run(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    playbook_id = seed_served_playbook(cli_context.storage)
    fake_dispatch(
        monkeypatch, model="local-cli/claude-code", provider="local-cli", now=0
    )

    # Another admission holds the lock: refused before anything is read.
    other = runner._admission_lock(cli_context.org_id, cli_context.storage)  # noqa: SLF001
    assert other.try_acquire()
    try:
        with pytest.raises(runner.LocalTunerRefusedError) as admitting:
            runner.begin_local_playbook_attempt(cli_context)
        assert admitting.value.code == "attempt_already_running"
        assert admitting.value.detail == {}
    finally:
        other.release()

    # A frozen attempt's live lease refuses every later admission, in this
    # process or any other, with no lock held in memory.
    attempt = runner.begin_local_playbook_attempt(cli_context).attempt
    assert attempt is not None and attempt.playbook_id == playbook_id
    with pytest.raises(runner.LocalTunerRefusedError) as durable:
        runner.begin_local_playbook_attempt(cli_context)
    assert durable.value.code == "attempt_already_running"
    assert durable.value.detail == {
        "job_id": attempt.job_id,
        "user_playbook_id": playbook_id,
    }

    runner.finish_local_playbook_attempt(attempt)
    assert cli_context.storage.load_in_flight_open_world_attempt(now=0) is None


def test_another_process_holding_the_dataset_lock_refuses_a_run(
    cli_context: Any,
) -> None:
    seed_served_playbook(cli_context.storage)
    other_process = FileLock(
        f"{cli_context.storage.db_path}.offline_tuner.lock", blocking=False
    )
    other_process.acquire()
    try:
        with pytest.raises(runner.LocalTunerRefusedError) as refused:
            runner.begin_local_playbook_attempt(cli_context)
        assert refused.value.code == "attempt_already_running"
    finally:
        other_process.release()
    # The refusal left neither lock held.
    assert runner.begin_local_playbook_attempt(cli_context).attempt is not None


def test_a_passed_admission_deadline_freezes_nothing(cli_context: Any) -> None:
    seed_served_playbook(cli_context.storage)

    with pytest.raises(runner.LocalTunerRefusedError) as refused:
        runner.begin_local_playbook_attempt(
            cli_context, admission_deadline=time.monotonic()
        )

    assert refused.value.code == "admission_timed_out"
    assert _progress(cli_context) == []
    assert cli_context.storage.load_in_flight_open_world_attempt(now=0) is None
    start = runner.begin_local_playbook_attempt(cli_context)
    assert start.attempt is not None, "the refusal released the admission lock"


def test_an_authority_that_cannot_activate_freezes_nothing(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_served_playbook(cli_context.storage)

    def _refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("authority store unavailable")

    # Scoped, so lifting the fault leaves the fixture's embedding stubs,
    # network refusal and host-CLI environment in place for the retry.
    with monkeypatch.context() as authority_fault:
        authority_fault.setattr(
            cli_context.storage, "reconcile_rule_evidence_authority", _refuse
        )
        with pytest.raises(runner.LocalTunerRefusedError) as refused:
            runner.begin_local_playbook_attempt(cli_context)

    assert refused.value.code == "tuner_not_composed"
    assert cli_context.storage.load_in_flight_open_world_attempt(now=0) is None
    with pytest.raises(AssertionError, match="network connection"):
        socket.create_connection(("127.0.0.1", 9))
    start = runner.begin_local_playbook_attempt(cli_context)
    assert start.attempt is not None, "the refusal released the admission lock"


def test_one_tick_freezes_runs_and_publishes_through_a_host_cli(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    playbook_id = seed_served_playbook(cli_context.storage)
    dispatched = fake_dispatch(
        monkeypatch, model="local-cli/claude-code", provider="local-cli", now=0
    )

    tick = runner.run_local_offline_tuner_once(cli_context, clock=idle_clock)

    assert (tick.outcome, tick.playbook_id, tick.refused) == (
        "published",
        playbook_id,
        None,
    )
    assert dispatched and set(dispatched) == {"local-cli/claude-code"}
    job = cli_context.storage.get_playbook_optimization_job(tick.job_id)
    assert (job.status, job.terminal_outcome) == ("completed", "applied")
    assert _progress(cli_context)[0] == (playbook_id, "published")
    # The day is spent: the next tick finds nothing to do.
    assert (
        runner.run_local_offline_tuner_once(cli_context, clock=idle_clock).outcome
        == "queue_empty"
    )


def test_switching_off_mid_run_stops_the_next_model_call(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_served_playbook(cli_context.storage)
    dispatched = fake_dispatch(
        monkeypatch, model="local-cli/claude-code", provider="local-cli", now=0
    )
    real_dispatch = type(cli_context.storage.llm_client)._run_completion
    sidecar = Path(cli_context.configurator.config_storage.offline_tuner_config_file)

    def dispatch_then_switch_off(self: Any, params: Any, deadline: Any) -> Any:
        response = real_dispatch(self, params, deadline)
        # Switched off elsewhere (another configurator, the dashboard).
        sidecar.write_text(OfflineTunerConfig(enabled=False).model_dump_json())
        return response

    monkeypatch.setattr(
        type(cli_context.storage.llm_client),
        "_run_completion",
        dispatch_then_switch_off,
    )

    tick = runner.run_local_offline_tuner_once(cli_context, clock=idle_clock)

    assert len(dispatched) == 1, "no model call after the switch went off"
    assert tick.outcome.startswith("terminal_failure_"), tick
    job = cli_context.storage.get_playbook_optimization_job(tick.job_id)
    assert job.status == "failed"
    assert json.loads(sidecar.read_text()) == {"enabled": False}


@pytest.mark.parametrize("cause", ["switch_off", "stop", "switched_back_on"])
def test_a_switch_off_or_stop_before_the_first_call_keeps_the_playbook(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    """Frozen, then switched off or stopped before any model call.

    Nothing was asked, so the day is not spent: the record is retry-eligible,
    like a rate limit, and the playbook is offered again after the cooldown.
    """
    playbook_id = seed_served_playbook(cli_context.storage)
    dispatched = fake_dispatch(
        monkeypatch, model="local-cli/claude-code", provider="local-cli", now=0
    )
    # Mid-day, so the cooldown below cannot cross a UTC day boundary.
    now = [float(int(time.time()) // 86_400 * 86_400 + 43_200)]
    cli_context.storage._sweep_progress_clock = lambda: now[0]  # noqa: SLF001
    start = runner.begin_local_playbook_attempt(cli_context)
    assert start.attempt is not None
    stopping = cause == "stop"
    if cause != "stop":
        cli_context.configurator.set_offline_tuner_config(
            OfflineTunerConfig(enabled=False)
        )
    if cause == "switched_back_on":
        # On again before the attempt ends: the refusal itself is what counts.
        real_label = runner.outcome_label

        def label_after_switching_on(result: Any) -> str:
            cli_context.configurator.set_offline_tuner_config(
                OfflineTunerConfig(enabled=True)
            )
            return real_label(result)

        monkeypatch.setattr(runner, "outcome_label", label_after_switching_on)

    label = runner.finish_local_playbook_attempt(
        start.attempt, stop_requested=lambda: stopping
    )

    assert dispatched == [], "a model call was made"
    assert label == RETRY_ELIGIBLE_OUTCOME
    assert _progress(cli_context) == [(playbook_id, RETRY_ELIGIBLE_OUTCOME)]

    cli_context.configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))
    now[0] += RATE_LIMIT_RETRY_COOLDOWN_SECONDS + 1
    queue = cli_context.storage.list_open_world_playbooks_without_progress(
        limit=10, window_seconds=None
    )
    assert [entry.playbook_id for entry in queue] == [playbook_id]


def test_ineligible_evidence_spends_the_turn_and_names_the_reason(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reflexio.models.api_schema.domain import UserPlaybook

    cli_context.storage.save_user_playbooks(
        [
            UserPlaybook(
                user_id="someone",
                playbook_name="unserved",
                agent_version="v1",
                request_id="unserved-seed",
                content="Never served zqunserved.",
                trigger="never",
            )
        ]
    )
    # Never served, so the queue's activity window holds it out; hand it to
    # the runner directly to reach the selector's own abstention.
    unserved = SweepQueueEntry(
        playbook_id=_only_playbook(cli_context), last_attempt_epoch=0
    )
    monkeypatch.setattr(
        runner, "playbooks_without_progress_today", lambda *_a, **_k: (unserved,)
    )

    with pytest.raises(runner.LocalTunerRefusedError) as refused:
        runner.begin_local_playbook_attempt(cli_context)

    assert refused.value.code == "evidence_not_eligible"
    reason = refused.value.detail["reason"]
    assert _progress(cli_context) == [
        (refused.value.detail["user_playbook_id"], f"ineligible_{reason}")
    ]


def _only_playbook(context: Any) -> int:
    (row,) = context.storage.conn.execute(
        "SELECT user_playbook_id FROM user_playbooks"
    ).fetchall()
    return int(row[0])


def test_concurrent_begins_admit_exactly_one(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_served_playbook(cli_context.storage)
    fake_dispatch(
        monkeypatch, model="local-cli/claude-code", provider="local-cli", now=0
    )
    barrier = threading.Barrier(4)
    results: list[Any] = []

    def begin() -> None:
        barrier.wait()
        try:
            results.append(runner.begin_local_playbook_attempt(cli_context))
        except runner.LocalTunerRefusedError as exc:
            results.append(exc.code)

    threads = [threading.Thread(target=begin) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    started = [r for r in results if isinstance(r, runner.LocalTunerStart)]
    assert len(started) == 1
    assert (
        sorted(r for r in results if isinstance(r, str))
        == ["attempt_already_running"] * 3
    )
    attempt = started[0].attempt
    assert attempt is not None
    runner.finish_local_playbook_attempt(attempt)


def test_a_failing_lock_file_does_not_strand_the_admission_lock() -> None:
    class Unopenable:
        def acquire(self) -> None:
            raise PermissionError("lock file is not writable")

    thread_lock = threading.Lock()
    lock = runner.AdmissionLock(thread_lock=thread_lock, file_lock=Unopenable())  # type: ignore[arg-type]

    with pytest.raises(PermissionError):
        lock.try_acquire()

    assert thread_lock.acquire(blocking=False), "the in-process lock was released"
    thread_lock.release()


def test_every_path_to_one_dataset_shares_one_lock_file(tmp_path: Path) -> None:
    real = tmp_path / "data" / "reflexio.db"
    real.parent.mkdir()
    real.touch()
    alias = tmp_path / "alias.db"
    alias.symlink_to(real)

    paths = {
        runner._dataset_lock_path(SimpleNamespace(db_path=str(path)))  # noqa: SLF001
        for path in (real, alias, tmp_path / "data" / ".." / "data" / "reflexio.db")
    }

    assert paths == {f"{real.resolve()}.offline_tuner.lock"}
    assert runner._dataset_lock_path(SimpleNamespace(db_path=":memory:")) is None  # noqa: SLF001


@pytest.mark.parametrize("phase", [None, "sealed", "armed", "other-policy"])
def test_a_held_learning_authority_refuses_before_any_write(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch, phase: str | None
) -> None:
    seed_served_playbook(cli_context.storage)
    authority = cli_context.storage.read_learning_policy_authority()
    assert authority is not None and authority.phase == "open"
    held = (
        None
        if phase is None
        else SimpleNamespace(phase="open", active_policy=ESTIMATED_LIFETIME_POLICY)
        if phase == "other-policy"
        else SimpleNamespace(phase=phase, active_policy=authority.active_policy)
    )
    monkeypatch.setattr(
        cli_context.storage, "read_learning_policy_authority", lambda: held
    )

    with pytest.raises(runner.LocalTunerRefusedError) as refused:
        runner.begin_local_playbook_attempt(cli_context)

    assert refused.value.code == "learning_held"
    assert _progress(cli_context) == []
    assert cli_context.storage.load_in_flight_open_world_attempt(now=0) is None


def test_a_seal_during_the_embedding_probe_freezes_nothing(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_served_playbook(cli_context.storage)
    authority = cli_context.storage.read_learning_policy_authority()
    current = {"authority": authority}
    monkeypatch.setattr(
        cli_context.storage,
        "read_learning_policy_authority",
        lambda: current["authority"],
    )
    real_embedding = cli_context.storage.llm_client.get_embedding

    def probe_then_seal(*args: Any, **kwargs: Any) -> list[float]:
        current["authority"] = SimpleNamespace(
            phase="sealed", active_policy=authority.active_policy
        )
        return real_embedding(*args, **kwargs)

    monkeypatch.setattr(
        cli_context.storage.llm_client, "get_embedding", probe_then_seal
    )

    with pytest.raises(runner.LocalTunerRefusedError) as refused:
        runner.begin_local_playbook_attempt(cli_context)

    assert refused.value.code == "learning_held"
    assert _progress(cli_context) == []
    assert cli_context.storage.load_in_flight_open_world_attempt(now=0) is None


def test_a_seal_after_the_freeze_stops_the_next_model_call(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_served_playbook(cli_context.storage)
    dispatched = fake_dispatch(
        monkeypatch, model="local-cli/claude-code", provider="local-cli", now=0
    )
    attempt = runner.begin_local_playbook_attempt(cli_context).attempt
    assert attempt is not None
    authority = cli_context.storage.read_learning_policy_authority()
    monkeypatch.setattr(
        cli_context.storage,
        "read_learning_policy_authority",
        lambda: SimpleNamespace(phase="sealed", active_policy=authority.active_policy),
    )

    outcome = runner.finish_local_playbook_attempt(attempt)

    assert dispatched == []
    assert outcome.startswith("terminal_failure_"), outcome


def test_a_seal_after_the_last_model_call_publishes_nothing(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reflexio.server.services.storage.storage_base.learning_transition import (
        LearningTransitionBlockedError,
        _change_learning_policy_authority_db,
    )

    storage = cli_context.storage
    playbook_id = seed_served_playbook(storage)
    dispatched = fake_dispatch(
        monkeypatch, model="local-cli/claude-code", provider="local-cli", now=0
    )
    real_claim = storage.claim_user_playbook_provisional_publication

    def seal_then_claim(**kwargs: Any) -> Any:
        # Every analyst call has returned; the operator seals learning now.
        with storage._learning_policy_authority_scope() as (db, root):  # noqa: SLF001
            _change_learning_policy_authority_db(
                db,
                action="seal",
                operation_id="op",
                expected_nonce=root.authority_nonce,
                expected_generation=root.generation,
                target_policy=root.active_policy,
            )
        return real_claim(**kwargs)

    monkeypatch.setattr(
        storage, "claim_user_playbook_provisional_publication", seal_then_claim
    )

    with pytest.raises(LearningTransitionBlockedError):
        runner.run_local_offline_tuner_once(cli_context, clock=idle_clock)

    assert dispatched, "the analysts ran before the seal"
    assert _progress(cli_context)[0] == (playbook_id, "attempt_error")
    assert storage.read_learning_policy_authority().phase == "sealed"
    (current,) = storage.conn.execute(
        "SELECT user_playbook_id FROM user_playbooks WHERE status IS NULL"
        " OR status NOT IN ('superseded', 'archived')"
    ).fetchall()
    assert current[0] == playbook_id, "the incumbent is still the live playbook"
    assert (
        storage.list_playbook_deployment_lifecycles(user_playbook_ids=(playbook_id,))
        == ()
    )


def test_a_stop_during_the_queue_read_skips_the_embedding_probe(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_served_playbook(cli_context.storage)
    storage = cli_context.storage
    stopping = False
    probes: list[Any] = []
    real_queue_read = storage.list_open_world_playbooks_without_progress

    def queue_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal stopping
        stopping = True  # Shutdown arrives while the tick reads its queue.
        return real_queue_read(*args, **kwargs)

    monkeypatch.setattr(
        storage, "list_open_world_playbooks_without_progress", queue_read
    )
    monkeypatch.setattr(
        storage.llm_client, "get_embedding", lambda *a, **_k: probes.append(a) or []
    )

    with pytest.raises(runner.LocalTunerRefusedError) as refused:
        runner.begin_local_playbook_attempt(
            cli_context, stop_requested=lambda: stopping
        )

    assert refused.value.code == "scheduler_stopping"
    assert probes == [], "the embedding provider was called after the stop"
    assert _progress(cli_context) == [], "a stopping scheduler spent a turn"
    assert storage.load_in_flight_open_world_attempt(now=int(time.time())) is None


def test_a_stop_during_the_embedding_probe_freezes_nothing(
    cli_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_served_playbook(cli_context.storage)
    storage = cli_context.storage
    stopping = False
    real_embedding = storage.llm_client.get_embedding

    def probe(*args: Any, **kwargs: Any) -> Any:
        nonlocal stopping
        stopping = True  # Shutdown arrives while the probe is in flight.
        return real_embedding(*args, **kwargs)

    monkeypatch.setattr(storage.llm_client, "get_embedding", probe)

    with pytest.raises(runner.LocalTunerRefusedError) as refused:
        runner.begin_local_playbook_attempt(
            cli_context, stop_requested=lambda: stopping
        )

    assert refused.value.code == "scheduler_stopping"
    assert stopping, "the probe never ran"
    assert _progress(cli_context) == []
    assert storage.load_in_flight_open_world_attempt(now=int(time.time())) is None
