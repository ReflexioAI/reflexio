"""The local tuners' central invariant on real SQLite, with model dispatch faked.

INVARIANT: on one local dataset at most one tuner model call is in flight, and
no tuner model call is dispatched outside the gates -- the per-tuner daily cap
(10 on a host CLI's subscription login, 50 on an API key), the idle-user gate
for scheduled runs, the five-hour pause after a provider rate limit, and the
Codex allowance floor.

Every test is held on each host CLI and on an API-key route. Every physical
dispatch goes through ``_Audit``, which asserts at the moment of the call that
no other tuner call is in flight and that every gate was open, so a test that
drives the real scheduler and runner also proves no call slipped past a gate.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import litellm
import pytest

from reflexio.models.api_schema.domain import Request
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.services.local_offline_tuner import gates, runner, scheduler
from tests.server.services.local_offline_tuner.support import (
    ROUTES,
    idle_clock,
    report_codex_allowance,
    route_context,
    seed_served_playbook,
)


@pytest.fixture
def contexts() -> Iterator[list[Any]]:
    opened: list[Any] = []
    yield opened
    for context in opened:
        context.storage.conn.close()


class _Audit:
    """Wraps the faked physical dispatch; checks the invariant at each call."""

    def __init__(self, context: Any, route: str, clock: Any) -> None:
        self.context = context
        self.route = route
        self.clock = clock
        self.allowance: float | None = 80.0
        self.allowance_reads = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.calls = 0
        self._lock = threading.Lock()

    def enter(self, tuner: str) -> None:
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.calls += 1
            assert self.in_flight == 1, "two tuner model calls were in flight"
        now = self.clock()
        ledger = self.make_gates(require_idle=False).ledger()
        cap = gates.daily_call_cap(self.route)
        # Charged before it is sent, so this call is already counted.
        assert 1 <= ledger.calls_today(tuner, gates._utc_day(now)) <= cap  # noqa: SLF001
        assert now >= ledger.paused_until, "a call was sent during the pause"
        if gates.native_host(self.route) == "codex":
            assert self.allowance is not None
            assert self.allowance >= gates.CODEX_MIN_REMAINING_PERCENT

    def leave(self) -> None:
        time.sleep(0.01)  # Long enough for a racing call to overlap.
        with self._lock:
            self.in_flight -= 1

    def make_gates(self, *, require_idle: bool) -> gates.LocalTunerGates:
        return gates.LocalTunerGates(
            self.context.storage,
            org_id=self.context.org_id,
            require_idle=require_idle,
            clock=self.clock,
        )

    def read_allowance(self, route: str, **_kwargs: Any) -> float | None:
        assert route == self.route, "the allowance was read for another route"
        self.allowance_reads += 1
        return self.allowance


def _audited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contexts: list[Any],
    route: str,
    *,
    clock: Any = idle_clock,
) -> tuple[Any, list[str], _Audit]:
    context, dispatched = route_context(
        tmp_path, monkeypatch, contexts, route, prefix="local-gates"
    )
    audit = _Audit(context, route, clock)
    monkeypatch.setattr(gates, "read_codex_remaining_percent", audit.read_allowance)
    real_dispatch: Any = LiteLLMClient._run_completion  # the support fake

    def audited(self: Any, params: dict[str, Any], deadline: Any) -> Any:
        audit.enter(runner.PLAYBOOK_TUNER)
        try:
            return real_dispatch(self, params, deadline)
        finally:
            audit.leave()

    monkeypatch.setattr(LiteLLMClient, "_run_completion", audited)
    return context, dispatched, audit


def _tick(context: Any, clock: Any = idle_clock) -> runner.LocalTunerTickResult:
    tick = scheduler.LocalOfflineTunerScheduler(
        org_id=context.org_id, context_provider=lambda: context, clock=clock
    ).tick()
    assert tick.failed == (), tick
    # These datasets hold no profile, so the playbook step's result is the one
    # under test; the profile step, when offered a turn, calls nothing.
    return dict(tick.steps)[runner.PLAYBOOK_TUNER]


@pytest.mark.parametrize("route", ROUTES)
def test_at_most_one_tuner_call_is_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, dispatched, audit = _audited(tmp_path, monkeypatch, contexts, route)
    seed_served_playbook(context.storage)
    # A second tuner (the profile tuner's entry point) asks for a call through
    # the same gates while the playbook attempt's first call is in flight.
    playbook_in_flight = threading.Event()
    events: list[str] = []
    audited: Any = LiteLLMClient._run_completion

    def first_call_holds(self: Any, params: Any, deadline: Any) -> Any:
        if not playbook_in_flight.is_set():
            playbook_in_flight.set()
            time.sleep(0.3)  # The racer is waiting on the call lock now.
            events.append("playbook call returns")
        return audited(self, params, deadline)

    monkeypatch.setattr(LiteLLMClient, "_run_completion", first_call_holds)
    other = audit.make_gates(require_idle=True)

    def send() -> None:
        events.append("profile call sent")
        audit.enter("profile")
        audit.leave()

    def profile_tuner() -> None:
        assert playbook_in_flight.wait(timeout=30)
        other.dispatch("profile", {"model": route}, 30.0, send)

    racer = threading.Thread(target=profile_tuner)
    racer.start()
    try:
        result = _tick(context)
    finally:
        racer.join(timeout=30)

    assert result.outcome == "published", result
    assert events[:2] == ["playbook call returns", "profile call sent"], events
    assert audit.max_in_flight == 1
    assert len(dispatched) + 1 == audit.calls


@pytest.mark.parametrize("route", ROUTES)
def test_no_scheduled_call_while_the_user_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, dispatched, _audit = _audited(
        tmp_path, monkeypatch, contexts, route, clock=time.time
    )
    seed_served_playbook(context.storage)  # The user's sessions: just now.

    result = _tick(context, clock=time.time)

    assert result.refused == "user_active"
    assert dispatched == []
    assert context.storage.list_open_world_sweep_progress(limit=10) == ()

    # A run-now request is the user asking: the idle gate does not apply.
    start = runner.begin_local_playbook_attempt(context)
    assert start.attempt is not None
    assert runner.finish_local_playbook_attempt(start.attempt) == "published"
    assert dispatched


@pytest.mark.parametrize("route", ROUTES)
def test_activity_during_an_attempt_stops_its_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, dispatched, _audit = _audited(tmp_path, monkeypatch, contexts, route)
    seed_served_playbook(context.storage)
    real_dispatch: Any = LiteLLMClient._run_completion

    def dispatch_then_user_returns(self: Any, params: Any, deadline: Any) -> Any:
        response = real_dispatch(self, params, deadline)
        # claude-smart publishes a turn while the call is answered, stamped at
        # the gates' clock.
        context.storage.add_request(
            Request(
                request_id=f"live-{len(dispatched)}",
                user_id="local-owner",
                session_id="live-session",
                created_at=int(idle_clock()),
            )
        )
        return response

    monkeypatch.setattr(LiteLLMClient, "_run_completion", dispatch_then_user_returns)

    result = _tick(context)

    assert len(dispatched) == 1, "a call started after the user came back"
    assert result.outcome.startswith("terminal_failure_"), result


@pytest.mark.parametrize("route", ROUTES)
def test_a_rate_limit_pauses_every_tuner_for_five_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, dispatched, audit = _audited(tmp_path, monkeypatch, contexts, route)
    seed_served_playbook(context.storage)
    limited: Any = LiteLLMClient._run_completion

    def rate_limited(self: Any, params: Any, deadline: Any) -> Any:
        limited(self, params, deadline)  # Audited and recorded, then refused.
        raise litellm.exceptions.RateLimitError(
            message="rate limited", llm_provider="test", model=params["model"]
        )

    monkeypatch.setattr(LiteLLMClient, "_run_completion", rate_limited)
    started = idle_clock()

    _tick(context)

    assert len(dispatched) == 1, "a call followed the rate limit"
    paused_until = audit.make_gates(require_idle=False).ledger().paused_until
    assert started + gates.RATE_LIMIT_PAUSE_SECONDS <= paused_until
    assert paused_until <= idle_clock() + gates.RATE_LIMIT_PAUSE_SECONDS

    # Every tuner is paused, through the scheduler and directly.
    calls = len(dispatched)
    assert _tick(context).refused == "rate_limit_paused"
    with pytest.raises(gates.LocalTunerGateClosedError) as closed:
        audit.make_gates(require_idle=False).dispatch(
            "profile", {"model": route}, 1.0, lambda: None
        )
    assert closed.value.code == "rate_limit_paused"
    assert len(dispatched) == calls

    # Five hours on, the pause is over.
    def later() -> float:
        return idle_clock() + gates.RATE_LIMIT_PAUSE_SECONDS + 1

    assert (
        gates.LocalTunerGates(
            context.storage, org_id=context.org_id, require_idle=False, clock=later
        ).admission_refusal("profile", route)
        is None
    )


@pytest.mark.parametrize("route", ROUTES)
def test_the_daily_cap_follows_the_route_and_is_per_tuner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, dispatched, audit = _audited(tmp_path, monkeypatch, contexts, route)
    seed_served_playbook(context.storage)
    cap = gates.daily_call_cap(route)
    assert cap == (
        gates.SUBSCRIPTION_DAILY_CALLS
        if route.startswith("local-cli/")
        else gates.API_KEY_DAILY_CALLS
    )
    playbook = audit.make_gates(require_idle=False)

    def send() -> None:
        audit.enter(runner.PLAYBOOK_TUNER)
        audit.leave()

    # Spend all but one of today's playbook calls.
    for _ in range(cap - 1):
        playbook.dispatch(runner.PLAYBOOK_TUNER, {"model": route}, 1.0, send)

    result = _tick(context)

    # One call left: the attempt gets exactly one, then is refused.
    assert len(dispatched) == 1
    assert result.outcome.startswith("terminal_failure_"), result
    ledger = playbook.ledger()
    assert ledger.calls_today(runner.PLAYBOOK_TUNER, ledger.day) == cap
    with pytest.raises(gates.LocalTunerGateClosedError) as closed:
        playbook.dispatch(runner.PLAYBOOK_TUNER, {"model": route}, 1.0, send)
    assert closed.value.code == "daily_cap_reached"
    assert playbook.admission_refusal(runner.PLAYBOOK_TUNER, route) == (
        "daily_cap_reached"
    )

    # The cap is per tuner: another tuner still has its own.
    def profile_send() -> None:
        audit.enter("profile")
        audit.leave()

    playbook.dispatch("profile", {"model": route}, 1.0, profile_send)
    assert audit.max_in_flight == 1


@pytest.mark.parametrize("route", ROUTES)
def test_the_codex_allowance_floor_is_read_only_on_the_codex_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, dispatched, audit = _audited(tmp_path, monkeypatch, contexts, route)
    seed_served_playbook(context.storage)
    if gates.native_host(route) != "codex":
        audit.allowance = 0.0  # Would refuse, if it were ever read.
        assert _tick(context).outcome == "published"
        assert audit.allowance_reads == 0
        return

    for allowance, refusal in (
        (gates.CODEX_MIN_REMAINING_PERCENT - 0.5, "codex_allowance_low"),
        (None, "codex_allowance_unknown"),  # Fail closed.
    ):
        audit.allowance = allowance
        assert _tick(context).refused == refusal
        assert dispatched == []
        assert context.storage.list_open_world_sweep_progress(limit=10) == ()

    audit.allowance = gates.CODEX_MIN_REMAINING_PERCENT
    assert _tick(context).outcome == "published"
    # Read at admission and again before every call.
    assert audit.allowance_reads >= 2 + 1 + len(dispatched)


def test_the_real_allowance_reader_is_used_when_none_is_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_codex_allowance(monkeypatch, 30.0)

    gate = gates.LocalTunerGates(object(), org_id="local-reader", require_idle=False)

    assert gate.admission_refusal("playbook", "local-cli/codex") is None
    report_codex_allowance(monkeypatch, 10.0)
    assert gate.admission_refusal("playbook", "local-cli/codex") == (
        "codex_allowance_low"
    )


def test_a_user_returning_during_the_allowance_read_costs_no_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any]
) -> None:
    route = "local-cli/codex"
    context, dispatched, audit = _audited(tmp_path, monkeypatch, contexts, route)
    seed_served_playbook(context.storage)

    def user_returns(read_route: str, **_kwargs: Any) -> float | None:
        context.storage.add_request(
            Request(
                request_id="during-probe",
                user_id="local-owner",
                session_id="live-session",
                created_at=int(idle_clock()),
            )
        )
        return audit.read_allowance(read_route)

    monkeypatch.setattr(gates, "read_codex_remaining_percent", user_returns)
    probes: list[Any] = []
    monkeypatch.setattr(
        context.storage.llm_client,
        "get_embedding",
        lambda *a, **_k: probes.append(a) or [1.0],
    )

    assert _tick(context).refused == "user_active"
    assert probes == [], "the embedding probe ran after the user came back"
    assert dispatched == []
    assert context.storage.list_open_world_sweep_progress(limit=10) == ()


@pytest.mark.parametrize("route", ROUTES)
def test_a_user_returning_during_the_embedding_probe_costs_no_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, dispatched, _audit = _audited(tmp_path, monkeypatch, contexts, route)
    seed_served_playbook(context.storage)
    real_embedding = context.storage.llm_client.get_embedding

    def probe_then_user_returns(*args: Any, **kwargs: Any) -> Any:
        context.storage.add_request(
            Request(
                request_id="during-embedding-probe",
                user_id="local-owner",
                session_id="live-session",
                created_at=int(idle_clock()),
            )
        )
        return real_embedding(*args, **kwargs)

    monkeypatch.setattr(
        context.storage.llm_client, "get_embedding", probe_then_user_returns
    )

    assert _tick(context).refused == "user_active"
    assert dispatched == []
    assert context.storage.list_open_world_sweep_progress(limit=10) == ()
    assert (
        context.storage.load_in_flight_open_world_attempt(now=int(time.time())) is None
    )
