"""The local tuner scheduler on real SQLite, with only model dispatch faked.

Ticks are called directly; nothing sleeps. Each test proves one property the
scheduler owes a local install: the daily turn runs on whatever model the
install is configured with, a spent day starts nothing, the switch gates the
whole tick, and the run-now route and the scheduler never overlap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from reflexio.models.config_schema import APIKeyConfig, OpenAIConfig
from reflexio.server.services.local_offline_tuner import runner, scheduler
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from tests.server.services.local_offline_tuner.support import (
    PROVIDER_KEYS,
    fake_dispatch,
    host_cli,
    local_context,
    refuse_network,
    seed_served_playbook,
)


@pytest.fixture
def contexts() -> Any:
    opened: list[Any] = []
    yield opened
    for context in opened:
        context.storage.conn.close()


def _context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contexts: list[Any],
    route: str,
    *,
    enabled: bool = True,
) -> tuple[Any, list[str]]:
    """A local org on ``route``: a host CLI on a subscription login, or an API key."""
    refuse_network(monkeypatch)
    if route.startswith("local-cli/"):
        model = host_cli(monkeypatch, tmp_path, route.removeprefix("local-cli/"))
        api_keys, provider = None, "local-cli"
    else:
        for name in PROVIDER_KEYS:
            monkeypatch.delenv(name, raising=False)
        model = route
        api_keys = APIKeyConfig(openai=OpenAIConfig(api_key="test-key"))
        provider = "openai"
    context = local_context(
        tmp_path,
        monkeypatch,
        f"local-scheduler-{uuid4().hex}",
        generation_model=model,
        api_key_config=api_keys,
        enabled=enabled,
    )
    contexts.append(context)
    dispatched = fake_dispatch(monkeypatch, model=model, provider=provider, now=0)
    return context, dispatched


def _scheduler(context: Any) -> scheduler.LocalOfflineTunerScheduler:
    return scheduler.LocalOfflineTunerScheduler(
        org_id=context.org_id, context_provider=lambda: context
    )


@pytest.mark.parametrize(
    "route",
    [
        "local-cli/claude-code",
        "local-cli/codex",
        "local-cli/opencode",
        "gpt-4o-2024-08-06",
    ],
)
def test_the_daily_turn_publishes_on_the_configured_model_then_rests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contexts: list[Any],
    route: str,
) -> None:
    context, dispatched = _context(tmp_path, monkeypatch, contexts, route)
    playbook_id = seed_served_playbook(context.storage)
    tuner = _scheduler(context)

    first = tuner.tick()

    ((name, result),) = first.steps
    assert (name, result.outcome, result.playbook_id) == (
        "playbook",
        "published",
        playbook_id,
    )
    assert first.failed == ()
    assert dispatched and set(dispatched) == {route}

    # Today's queue is spent: later ticks start nothing and call no model.
    calls = len(dispatched)
    for _ in range(3):
        rest = tuner.tick()
        assert [result.outcome for _, result in rest.steps] == ["queue_empty"]
    assert len(dispatched) == calls


def test_a_switched_off_install_reads_no_queue_calls_no_model_but_retains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any]
) -> None:
    context, dispatched = _context(
        tmp_path, monkeypatch, contexts, "local-cli/codex", enabled=False
    )
    seed_served_playbook(context.storage)
    storage = context.storage
    queue_reads: list[Any] = []
    real_queue_read = storage.list_open_world_playbooks_without_progress
    retention_calls: list[Any] = []
    real_retention = storage.gc_retired_optimization_jobs

    def queue_read(*args: Any, **kwargs: Any) -> Any:
        queue_reads.append(kwargs)
        return real_queue_read(*args, **kwargs)

    def retention(**kwargs: Any) -> Any:
        retention_calls.append(kwargs)
        return real_retention(**kwargs)

    monkeypatch.setattr(
        storage, "list_open_world_playbooks_without_progress", queue_read
    )
    monkeypatch.setattr(storage, "gc_retired_optimization_jobs", retention)

    tick = _scheduler(context).tick()

    assert tick == scheduler.LocalSchedulerTick(enabled=False, retained=0)
    assert queue_reads == [], "the queue was read with the switch off"
    assert dispatched == []
    assert storage.list_open_world_sweep_progress(limit=10) == ()
    assert len(retention_calls) == 1, "retention did not run with the switch off"

    # Switched on elsewhere: the next tick picks it up without a restart.
    context.configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))
    assert _scheduler(context).tick().steps[0][1].outcome == "published"


def test_a_run_now_attempt_in_flight_keeps_the_scheduler_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any]
) -> None:
    context, dispatched = _context(
        tmp_path, monkeypatch, contexts, "local-cli/opencode"
    )
    seed_served_playbook(context.storage)
    # The run-now route's fast half: frozen, holding its lease, not finished.
    start = runner.begin_local_playbook_attempt(context)
    assert start.attempt is not None

    tick = _scheduler(context).tick()

    ((_, result),) = tick.steps
    assert result.refused == "attempt_already_running"
    assert result.job_id == start.attempt.job_id
    assert dispatched == [], "the scheduler started a second model-calling attempt"

    assert runner.finish_local_playbook_attempt(start.attempt) == "published"


def test_a_stopping_scheduler_starts_no_further_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any]
) -> None:
    context, dispatched = _context(
        tmp_path, monkeypatch, contexts, "local-cli/claude-code"
    )
    seed_served_playbook(context.storage)
    tuner = _scheduler(context)
    real_dispatch = type(context.storage.llm_client)._run_completion

    def dispatch_then_shut_down(self: Any, params: Any, deadline: Any) -> Any:
        response = real_dispatch(self, params, deadline)
        tuner.stop()  # The app shuts down while the attempt is in flight.
        return response

    monkeypatch.setattr(
        type(context.storage.llm_client), "_run_completion", dispatch_then_shut_down
    )

    tick = tuner.tick()

    assert len(dispatched) == 1, "a model call started after the scheduler stopped"
    ((_, result),) = tick.steps
    assert result.outcome.startswith("terminal_failure_"), result
    job = context.storage.get_playbook_optimization_job(result.job_id)
    assert job.status == "failed"
