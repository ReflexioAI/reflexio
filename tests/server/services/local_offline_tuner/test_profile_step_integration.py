"""The local profile tuner step on real SQLite, with a fake provider.

Every property is held on each host CLI on its subscription login
(``local-cli/claude-code``, ``local-cli/codex``, ``local-cli/opencode``, no
API key) and on an API-key route. Only the physical model dispatch is faked
(``LiteLLMClient._run_completion``); the gates, the store, the dispatcher and
the scheduler run unchanged, and every network connection is refused. No paid
call is made. All data is synthetic.
"""

from __future__ import annotations

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import json
import os
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import litellm
import pytest
from litellm.exceptions import RateLimitError

from reflexio.models.api_schema.domain import Request
from reflexio.models.api_schema.service_schemas import DeleteUserProfileRequest
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.services.local_offline_tuner import (
    gates,
    profile_step,
    runner,
    scheduler,
)
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from tests.server.services.local_offline_tuner.support import (
    ROUTES,
    idle_clock,
    report_codex_allowance,
    route_context,
    seed_served_playbook,
)
from tests.server.services.storage.sqlite_storage.test_profile_tuning_integration import (
    PROFILE as PROFILE_ID,
)
from tests.server.services.storage.sqlite_storage.test_profile_tuning_integration import (
    USER,
    World,
)

PROFILE = profile_step.PROFILE_TUNER
CORRECTED = "Drinks coffee now."


@pytest.fixture
def contexts() -> Iterator[list[Any]]:
    created: list[Any] = []
    yield created
    for context in created:
        context.storage.conn.close()


class Provider:
    """The fake provider: answers profile decisions, records every call.

    A request without ``response_format`` is a profile decision, answered
    with a repair citing the payload's last user message. Anything else (the
    playbook tuner's structured calls) goes to the support module's grounded
    fake. ``fail`` raises instead of answering, once per queued failure.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
        self.route = route
        self.profile_calls: list[str] = []
        self.fail: list[BaseException] = []
        #: Reply bodies to answer with instead of a decision, once each.
        self.bodies: list[str] = []
        #: Run while the provider "thinks", before it answers.
        self.during_call: list[Any] = []
        self._structured: Any = LiteLLMClient._run_completion  # the support fake

        def complete(client: Any, params: dict[str, Any], deadline: Any) -> Any:
            return self._complete(client, params, deadline)

        monkeypatch.setattr(LiteLLMClient, "_run_completion", complete)

    def _complete(self, client: Any, params: dict[str, Any], deadline: Any) -> Any:
        if "response_format" in params:
            return self._structured(client, params, deadline)
        self.profile_calls.append(params["model"])
        for action in self.during_call:
            action()
        if self.fail:
            raise self.fail.pop(0)
        payload = json.loads(params["messages"][-1]["content"])
        (*_, root) = [
            item["evidence_id"]
            for item in payload["evidence"]
            if item["role"] == "user"
        ]
        reply = (
            self.bodies.pop(0)
            if self.bodies
            else json.dumps(
                {
                    "action": "repair",
                    "content": CORRECTED,
                    "evidence_ids": [root],
                    "reason": "The user switched drinks.",
                }
            )
        )
        response = litellm.ModelResponse(
            model=self.route,
            choices=[
                {
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        )
        response._hidden_params = (
            {"reflexio_provider": "local-cli"}
            if self.route.startswith("local-cli/")
            else {"custom_llm_provider": "openai"}
        )
        return response


def _install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contexts: list[Any],
    route: str,
    *,
    profiles: int = 1,
) -> tuple[Any, Provider, World]:
    context, _dispatched = route_context(
        tmp_path, monkeypatch, contexts, route, prefix="local-profile"
    )
    world = World(context.storage)
    for index in range(1, profiles):
        world.add_profile(f"profile-{index}", f"Fact {index}.", [world.anchor])
    # Created a minute ago, so a turn in the same second already sees them
    # (the scan admits profiles created at or before its whole-second now).
    world.storage.conn.execute(
        "UPDATE profiles SET created_at = strftime('%Y-%m-%dT%H:%M:%f+00:00', "
        "'now', '-60 seconds')"
    )
    world.storage.conn.commit()
    return context, Provider(monkeypatch, route), world


def _probes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every document embedding (the dispatcher's probe included)."""
    seen: list[str] = []
    real = SQLiteStorage._get_embedding

    def embed(self: Any, text: str, *args: Any, **kwargs: Any) -> Any:
        seen.append(text)
        return real(self, text, *args, **kwargs)

    monkeypatch.setattr(SQLiteStorage, "_get_embedding", embed)
    return seen


def _turn(context: Any, clock: Any = idle_clock) -> runner.LocalTunerTickResult:
    return profile_step.run_local_profile_tuner_once(context, clock=clock)


def _ledger(context: Any, clock: Any = idle_clock) -> gates.GateLedger:
    return gates.LocalTunerGates(
        context.storage, org_id=context.org_id, require_idle=False, clock=clock
    ).ledger()


def _write_ledger(
    context: Any, calls: dict[str, int], *, paused_until: float = 0.0
) -> None:
    path = f"{os.path.realpath(context.storage.db_path)}.offline_tuner.calls.json"
    day = datetime.fromtimestamp(idle_clock(), tz=UTC).date().isoformat()
    Path(path).write_text(
        json.dumps({"day": day, "calls": calls, "paused_until": paused_until}),
        encoding="utf-8",
    )


def _attempts(context: Any) -> list[str]:
    return [
        row["status"]
        for row in context.storage.conn.execute(
            "SELECT status FROM profile_tuning_attempts ORDER BY attempt_id"
        )
    ]


def _cap(route: str) -> int:
    return gates.daily_call_cap(route)


# ---------------------------------------------------------------------------
# A turn on each route
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_a_turn_decides_one_profile_on_the_configured_model_then_rests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contexts: list[Any],
    route: str,
) -> None:
    context, provider, _world = _install(tmp_path, monkeypatch, contexts, route)
    handed: list[Any] = []
    real_settle = profile_step.publish_profile_decision

    def settle(store: Any, selected: Any, outcome: Any, **kwargs: Any) -> bool:
        handed.append(outcome)
        return real_settle(store, selected, outcome, **kwargs)

    monkeypatch.setattr(profile_step, "publish_profile_decision", settle)

    first = _turn(context)

    assert (first.outcome, first.refused) == ("repair", None)
    assert provider.profile_calls == [route]
    # The decided answer went through the publisher seam and is pending.
    assert [item.content for item in handed] == [CORRECTED]
    (pending,) = context.storage.list_pending_profile_tunings(user_id=USER)
    assert pending.correction.content == CORRECTED
    # Charged to the profile tuner only.
    ledger = _ledger(context)
    assert ledger.calls.get(PROFILE) == 1
    assert ledger.calls.get(runner.PLAYBOOK_TUNER, 0) == 0

    # Today's scan is spent: the next turns call nothing.
    for _ in range(2):
        rest = _turn(context)
        assert rest.outcome == runner.OUTCOME_QUEUE_EMPTY, rest
    assert provider.profile_calls == [route]
    assert profile_step.profile_backlog(context) == 0


@pytest.mark.parametrize("route", ROUTES)
def test_a_packet_decided_on_an_earlier_day_is_skipped_without_a_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, provider, _world = _install(
        tmp_path, monkeypatch, contexts, route, profiles=2
    )
    assert _turn(context).outcome == "repair"
    # The next day: the decided profile's packet is unchanged, so it is still
    # loaded, but its reservation exists and it is never sent again.
    context.storage.conn.execute("DELETE FROM profile_tuning_daily_progress")
    context.storage.conn.commit()
    reads: list[str] = []
    monkeypatch.setattr(
        gates,
        "read_codex_remaining_percent",
        lambda route_read, **_kwargs: reads.append(route_read) or 80.0,
    )

    second = _turn(context)

    assert second.outcome == "repair"
    assert provider.profile_calls == [route, route]
    assert sorted(_attempts(context)) == ["pending", "pending"]
    # One allowance read for the turn, plus the call's own under the lock.
    assert len(reads) == (2 if route == "local-cli/codex" else 0)


# ---------------------------------------------------------------------------
# Every gate refuses before any provider call
# ---------------------------------------------------------------------------


def _assert_nothing_spent(
    context: Any, provider: Provider, probes: list[str], result: Any, code: str
) -> None:
    assert (result.outcome, result.refused) == ("refused", code)
    assert provider.profile_calls == [], "a gated turn reached the provider"
    assert probes == [], "a gated turn spent an embedding probe"
    assert _attempts(context) == [], "a gated turn reserved a packet"


@pytest.mark.parametrize("route", ROUTES)
def test_no_call_once_the_profile_cap_is_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, provider, _world = _install(tmp_path, monkeypatch, contexts, route)
    _write_ledger(context, {PROFILE: _cap(route)})
    probes = _probes(monkeypatch)

    result = _turn(context)

    _assert_nothing_spent(context, provider, probes, result, "daily_cap_reached")


@pytest.mark.parametrize("route", ROUTES)
def test_no_scheduled_call_while_the_user_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, provider, _world = _install(tmp_path, monkeypatch, contexts, route)
    context.storage.add_request(
        Request(request_id="active-now", user_id=USER, session_id="active")
    )
    probes = _probes(monkeypatch)

    result = _turn(context, clock=time.time)

    _assert_nothing_spent(context, provider, probes, result, "user_active")


@pytest.mark.parametrize("route", ROUTES)
def test_no_call_inside_a_rate_limit_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, provider, _world = _install(tmp_path, monkeypatch, contexts, route)
    _write_ledger(context, {}, paused_until=idle_clock() + 600)
    probes = _probes(monkeypatch)

    result = _turn(context)

    _assert_nothing_spent(context, provider, probes, result, "rate_limit_paused")


@pytest.mark.parametrize(
    ("remaining", "code"),
    [(24.9, "codex_allowance_low"), (None, "codex_allowance_unknown")],
)
def test_no_codex_call_below_a_quarter_of_the_allowance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contexts: list[Any],
    remaining: float | None,
    code: str,
) -> None:
    context, provider, _world = _install(
        tmp_path, monkeypatch, contexts, "local-cli/codex"
    )
    report_codex_allowance(monkeypatch, remaining)
    probes = _probes(monkeypatch)

    result = _turn(context)

    _assert_nothing_spent(context, provider, probes, result, code)


@pytest.mark.parametrize("route", ROUTES)
def test_no_call_with_the_switch_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, provider, _world = _install(tmp_path, monkeypatch, contexts, route)
    context.configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=False))
    probes = _probes(monkeypatch)
    scans: list[Any] = []
    monkeypatch.setattr(
        context.storage,
        "page_profile_tuning_targets",
        lambda **kwargs: scans.append(kwargs) or [],
    )

    result = _turn(context)

    _assert_nothing_spent(context, provider, probes, result, "offline_tuner_disabled")
    assert scans == [], "the switched-off turn read the scan"
    # The scheduler skips both tuners with the switch off.
    tick = scheduler.LocalOfflineTunerScheduler(
        org_id=context.org_id, context_provider=lambda: context, clock=idle_clock
    ).tick()
    assert (tick.enabled, tick.steps) == (False, ())
    assert provider.profile_calls == []


@pytest.mark.parametrize("route", ROUTES)
def test_a_gate_closing_at_the_call_releases_the_packet_for_a_later_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    """The user comes back during the embedding probe, after admission.

    The gates refuse the call inside ``dispatch``; nothing is sent, the
    reservation is released, and the next idle turn decides the same packet.
    """
    context, provider, world = _install(tmp_path, monkeypatch, contexts, route)
    packet_id = world.load().packet.packet_id
    real = SQLiteStorage._get_embedding
    returned: list[bool] = []

    def embed(self: Any, text: str, *args: Any, **kwargs: Any) -> Any:
        if not returned:
            returned.append(True)
            self.add_request(
                Request(request_id="back-now", user_id=USER, session_id="back")
            )
        return real(self, text, *args, **kwargs)

    monkeypatch.setattr(SQLiteStorage, "_get_embedding", embed)
    now = [time.time()]

    result = _turn(context, clock=lambda: now[0])

    assert (result.outcome, result.refused) == ("refused", "user_active")
    assert provider.profile_calls == []
    assert _attempts(context) == [], "the refused packet stayed reserved"
    assert _ledger(context, clock=lambda: now[0]).calls.get(PROFILE, 0) == 0

    now[0] += gates.IDLE_SECONDS + 60
    retried = _turn(context, clock=lambda: now[0])

    assert retried.outcome == "repair"
    assert provider.profile_calls == [route]
    (row,) = world.rows("profile_tuning_attempts")
    assert (row["packet_id"], row["status"]) == (packet_id, "pending")


def test_a_profile_deleted_while_the_call_waits_on_the_gates_is_never_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any]
) -> None:
    """The store's dispatch check is re-run after the gates' slow reads.

    The Codex allowance is read again under the call lock, after the
    transport's own compute admission already passed; a profile deleted
    during that read must not be uploaded.
    """
    context, provider, _world = _install(
        tmp_path, monkeypatch, contexts, "local-cli/codex"
    )
    reads: list[str] = []

    def read(route_read: str, **_kwargs: Any) -> float:
        reads.append(route_read)
        if len(reads) == 2:  # the call's own read, under the call lock
            context.storage.delete_user_profile(
                DeleteUserProfileRequest(user_id=USER, profile_id=PROFILE_ID)
            )
        return 80.0

    monkeypatch.setattr(gates, "read_codex_remaining_percent", read)

    result = _turn(context)

    assert len(reads) == 2
    assert provider.profile_calls == [], "a deleted profile was sent"
    assert result.outcome == runner.OUTCOME_QUEUE_EMPTY, result
    assert _ledger(context).calls.get(PROFILE, 0) == 0, "an unsent call was charged"


@pytest.mark.parametrize("cause", ["switch_off", "stop"])
def test_a_switch_off_or_stop_after_the_reservation_keeps_the_packet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], cause: str
) -> None:
    """Reserved, then switched off or stopped before the call: nothing was asked.

    The reservation is released and the day's cursor stays before the packet,
    so the next turn decides the same packet instead of skipping it as failed.
    """
    route = ROUTES[0]
    context, provider, world = _install(tmp_path, monkeypatch, contexts, route)
    packet_id = world.load().packet.packet_id
    stopping = [False]
    real_reserve = context.storage.reserve_profile_tuning

    def reserve(selected: Any) -> bool:
        reserved = real_reserve(selected)
        if cause == "switch_off":
            context.configurator.set_offline_tuner_config(
                OfflineTunerConfig(enabled=False)
            )
        else:
            stopping[0] = True
        return reserved

    monkeypatch.setattr(context.storage, "reserve_profile_tuning", reserve)

    blocked = profile_step.run_local_profile_tuner_once(
        context, clock=idle_clock, stop_requested=lambda: stopping[0]
    )

    expected = (
        "offline_tuner_disabled" if cause == "switch_off" else "scheduler_stopping"
    )
    assert (blocked.outcome, blocked.refused) == ("refused", expected), blocked
    assert provider.profile_calls == []
    assert _attempts(context) == [], "the unasked packet was settled"

    monkeypatch.setattr(context.storage, "reserve_profile_tuning", real_reserve)
    context.configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))
    stopping[0] = False
    retried = _turn(context)

    assert retried.outcome == "repair", retried
    assert provider.profile_calls == [route]
    (row,) = world.rows("profile_tuning_attempts")
    assert (row["packet_id"], row["status"]) == (packet_id, "pending")


@pytest.mark.parametrize("route", ROUTES)
def test_a_call_lock_timeout_keeps_the_packet_for_a_later_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    """Another tuner call held the call lock past this call's allowance."""
    context, provider, world = _install(tmp_path, monkeypatch, contexts, route)
    packet_id = world.load().packet.packet_id
    real_acquire = gates.LocalTunerGates._acquire  # noqa: SLF001
    busy = [True]

    def acquire(self: Any, timeout: float) -> Any:
        return None if busy[0] else real_acquire(self, timeout)

    monkeypatch.setattr(gates.LocalTunerGates, "_acquire", acquire)

    blocked = _turn(context)

    assert blocked.refused == "attempt_already_running", blocked
    assert provider.profile_calls == []
    assert _attempts(context) == [], "the unsent packet stayed reserved"

    busy[0] = False
    retried = _turn(context)

    assert retried.outcome == "repair"
    assert provider.profile_calls == [route]
    (row,) = world.rows("profile_tuning_attempts")
    assert row["packet_id"] == packet_id


# ---------------------------------------------------------------------------
# Rate limits, the per-tuner cap, alternation, run-now
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_a_rate_limit_releases_the_packet_and_it_is_retried_after_the_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, provider, world = _install(tmp_path, monkeypatch, contexts, route)
    packet_id = world.load().packet.packet_id
    provider.fail.append(RateLimitError("rate limit exceeded", "openai", route))
    now = [idle_clock()]

    def clock() -> float:
        return now[0]

    limited = _turn(context, clock=clock)

    assert limited.outcome == "released"
    assert provider.profile_calls == [route]
    assert _attempts(context) == [], "the refused packet stayed reserved"
    assert _ledger(context, clock=clock).paused_until == pytest.approx(
        now[0] + gates.RATE_LIMIT_PAUSE_SECONDS
    )

    # Inside the pause: refused before any call.
    now[0] += gates.RATE_LIMIT_PAUSE_SECONDS - 60
    paused = _turn(context, clock=clock)
    assert paused.refused == "rate_limit_paused"
    assert provider.profile_calls == [route]

    # After it: the same packet is decided.
    now[0] += 120
    retried = _turn(context, clock=clock)
    assert retried.outcome == "repair"
    assert provider.profile_calls == [route, route]
    (row,) = world.rows("profile_tuning_attempts")
    assert (row["packet_id"], row["status"]) == (packet_id, "pending")


@pytest.mark.parametrize("route", ROUTES)
def test_a_rate_limit_envelope_reply_releases_the_packet_and_it_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    """A rate limit answered as a normal reply body is a rate limit too."""
    context, provider, world = _install(tmp_path, monkeypatch, contexts, route)
    packet_id = world.load().packet.packet_id
    provider.bodies.append('{"base_resp": {"status_code": 1002, "status_msg": "x"}}')
    now = [idle_clock()]

    def clock() -> float:
        return now[0]

    limited = _turn(context, clock=clock)

    assert limited.outcome == "released", limited
    assert provider.profile_calls == [route]
    assert _attempts(context) == [], "the rate-limited packet stayed reserved"
    assert _ledger(context, clock=clock).paused_until == pytest.approx(
        now[0] + gates.RATE_LIMIT_PAUSE_SECONDS
    )

    now[0] += gates.RATE_LIMIT_PAUSE_SECONDS + 60
    retried = _turn(context, clock=clock)

    assert retried.outcome == "repair"
    assert provider.profile_calls == [route, route]
    (row,) = world.rows("profile_tuning_attempts")
    assert (row["packet_id"], row["status"]) == (packet_id, "pending")


@pytest.mark.parametrize("reply", ["preserve", "repair"])
def test_a_profile_changed_during_the_call_settles_invalidated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], reply: str
) -> None:
    """The store refuses a decision made on a profile that changed meanwhile."""
    route = "local-cli/claude-code"
    context, provider, _world = _install(tmp_path, monkeypatch, contexts, route)
    if reply == "preserve":
        provider.bodies.append(json.dumps({"action": "preserve", "reason": "Fine."}))

    def edit_profile() -> None:
        context.storage.conn.execute(
            "UPDATE profiles SET content = 'Drinks water.' WHERE profile_id = ?",
            (PROFILE_ID,),
        )
        context.storage.conn.commit()

    provider.during_call.append(edit_profile)

    result = _turn(context)

    # A preserve reaches settlement and the store invalidates it; a repair's
    # embedding step re-checks the profile first and settles it failed.
    expected = profile_step.OUTCOME_INVALIDATED if reply == "preserve" else "failed"
    assert result.outcome == expected, result
    assert provider.profile_calls == [route]
    assert context.storage.list_pending_profile_tunings(user_id=USER) == []
    assert _attempts(context) == ["invalidated" if reply == "preserve" else "failed"]
    # The packet is terminal: the next turn does not send it again.
    assert _turn(context).outcome == runner.OUTCOME_QUEUE_EMPTY
    assert provider.profile_calls == [route]


@pytest.mark.parametrize("route", ROUTES)
def test_the_daily_cap_is_counted_per_tuner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    context, provider, _world = _install(
        tmp_path, monkeypatch, contexts, route, profiles=2
    )
    cap = _cap(route)
    # The playbook tuner spent its day; the profile tuner has one call left.
    _write_ledger(context, {runner.PLAYBOOK_TUNER: cap, PROFILE: cap - 1})

    result = _turn(context)

    assert result.outcome == "repair"
    assert provider.profile_calls == [route]
    assert _ledger(context).calls == {runner.PLAYBOOK_TUNER: cap, PROFILE: cap}
    # A second profile waits, but the profile tuner's own day is now spent.
    assert profile_step.profile_backlog(context) == 1
    assert _turn(context).refused == "daily_cap_reached"
    assert provider.profile_calls == [route]


def test_the_tuners_alternate_bigger_backlog_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any]
) -> None:
    route = "gpt-4o-2024-08-06"
    context, provider, _world = _install(
        tmp_path, monkeypatch, contexts, route, profiles=3
    )
    seed_served_playbook(context.storage)
    assert profile_step.profile_backlog(context) == 3
    assert runner.playbook_backlog(context) == 1
    tuner = scheduler.LocalOfflineTunerScheduler(
        org_id=context.org_id, context_provider=lambda: context, clock=idle_clock
    )

    started = []
    for _ in range(4):
        tick = tuner.tick()
        assert tick.failed == (), tick
        name, result = tick.steps[-1]
        if scheduler.started_attempt(result):
            started.append(name)

    # The bigger backlog (three profiles to one playbook) goes first, then
    # the tuners take turns; once the playbook's day is spent the profile
    # tuner keeps its turns.
    assert started == [PROFILE, runner.PLAYBOOK_TUNER, PROFILE, PROFILE]
    assert len(provider.profile_calls) == 3
    ledger = _ledger(context)
    assert ledger.calls[PROFILE] == 3
    assert ledger.calls[runner.PLAYBOOK_TUNER] >= 1


@pytest.mark.parametrize("route", ROUTES)
def test_run_now_takes_a_profile_turn_without_the_idle_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contexts: list[Any], route: str
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from reflexio.server.routes import offline_tuner as routes

    context, provider, _world = _install(tmp_path, monkeypatch, contexts, route)
    # The user is active: run-now is the user asking, so it still runs.
    context.storage.add_request(
        Request(request_id="active-now", user_id=USER, session_id="active")
    )
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_local_tuner_context] = lambda: context
    client = TestClient(app)

    accepted = client.post("/api/offline_tuner/run", json={"tuner": "profile"})

    assert accepted.status_code == 202, accepted.text
    assert accepted.json() == {"status": "accepted", "tuner": "profile"}
    assert provider.profile_calls == [route]
    (pending,) = context.storage.list_pending_profile_tunings(user_id=USER)
    assert pending.correction.content == CORRECTED

    empty = client.post("/api/offline_tuner/run", json={"tuner": "profile"})
    assert (empty.status_code, empty.json()["status"]) == (200, "queue_empty")

    context.configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=False))
    refused = client.post("/api/offline_tuner/run", json={"tuner": "profile"})
    assert refused.status_code == 409
    assert refused.json()["detail"]["code"] == "offline_tuner_disabled"
    assert provider.profile_calls == [route]
