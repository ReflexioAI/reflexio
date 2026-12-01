"""The spending gates' own rules, with fakes: route classification, the ledger."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import litellm
import pytest

from reflexio.server.services.local_offline_tuner import gates

NOW = 1_800_000_000.0


@pytest.mark.parametrize(
    ("model", "provider", "cap", "host"),
    [
        ("local-cli/claude-code", None, gates.SUBSCRIPTION_DAILY_CALLS, "claude-code"),
        ("local-cli/codex/some-model", None, gates.SUBSCRIPTION_DAILY_CALLS, "codex"),
        ("local-cli/opencode", None, gates.SUBSCRIPTION_DAILY_CALLS, "opencode"),
        ("codex", "local-cli", gates.SUBSCRIPTION_DAILY_CALLS, "codex"),
        ("provider/any-model", None, gates.API_KEY_DAILY_CALLS, None),
        ("any-model", "some-provider", gates.API_KEY_DAILY_CALLS, None),
        (None, None, gates.SUBSCRIPTION_DAILY_CALLS, None),
    ],
)
def test_the_cap_and_host_come_from_the_route_prefix_alone(
    model: str | None, provider: str | None, cap: int, host: str | None
) -> None:
    assert gates.daily_call_cap(model, provider) == cap
    assert gates.native_host(model, provider) == host


def _storage(tmp_path: Path, *, requests: list[Any] | None = None) -> Any:
    seen = [] if requests is None else requests

    def get_session_ids_in_window(start: int, end: int) -> list[Any]:
        return [r for r in seen if start <= r <= end]

    return SimpleNamespace(
        db_path=str(tmp_path / f"{uuid4().hex}.db"),
        get_session_ids_in_window=get_session_ids_in_window,
    )


def _gates(storage: Any, *, clock: float = NOW, idle: bool = False) -> Any:
    return gates.LocalTunerGates(
        storage,
        org_id="local",
        require_idle=idle,
        clock=lambda: clock,
        codex_allowance=lambda _route: 90.0,
    )


def test_the_ledger_survives_a_restart_and_resets_at_the_utc_day(
    tmp_path: Path,
) -> None:
    storage = _storage(tmp_path)
    first = _gates(storage)
    for _ in range(gates.SUBSCRIPTION_DAILY_CALLS):
        first.dispatch("playbook", {"model": "local-cli/codex"}, 1.0, lambda: None)

    # A new process reads the same file.
    gates._stores.clear()  # noqa: SLF001
    restarted = _gates(storage)
    assert restarted.admission_refusal("playbook", "local-cli/codex") == (
        "daily_cap_reached"
    )
    tomorrow = _gates(storage, clock=NOW + 24 * 60 * 60)
    assert tomorrow.admission_refusal("playbook", "local-cli/codex") is None


def test_an_unreadable_ledger_is_a_spent_day(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    ledger = Path(f"{Path(storage.db_path).resolve()}.offline_tuner.calls.json")
    ledger.write_text("{not json", encoding="utf-8")

    gate = _gates(storage)

    assert gate.admission_refusal("profile", "provider/model") == "daily_cap_reached"
    sent: list[int] = []
    with pytest.raises(gates.LocalTunerGateClosedError):
        gate.dispatch(
            "profile", {"model": "provider/model"}, 1.0, lambda: sent.append(1)
        )
    assert sent == []
    # Rewritten as a valid ledger, so the next UTC day starts clean.
    json.loads(ledger.read_text(encoding="utf-8"))
    assert (
        _gates(storage, clock=NOW + 24 * 60 * 60).admission_refusal(
            "profile", "provider/model"
        )
        is None
    )


def test_a_failure_without_rate_limit_evidence_does_not_pause(tmp_path: Path) -> None:
    gate = _gates(_storage(tmp_path))

    def fails() -> None:
        raise ValueError("bad reply")

    with pytest.raises(ValueError, match="bad reply"):
        gate.dispatch("playbook", {"model": "provider/model"}, 1.0, fails)

    assert gate.ledger().paused_until == 0
    assert gate.ledger().calls_today("playbook", gate.ledger().day) == 1


def test_a_rate_limit_pause_runs_five_hours_from_the_failure(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    gate = _gates(storage)

    def limited() -> None:
        raise litellm.exceptions.RateLimitError(
            message="slow down", llm_provider="test", model="provider/model"
        )

    with pytest.raises(litellm.exceptions.RateLimitError):
        gate.dispatch("playbook", {"model": "provider/model"}, 1.0, limited)

    assert gate.ledger().paused_until == NOW + gates.RATE_LIMIT_PAUSE_SECONDS
    just_before = _gates(storage, clock=NOW + gates.RATE_LIMIT_PAUSE_SECONDS - 1)
    assert just_before.admission_refusal("profile", "x/y") == "rate_limit_paused"
    after = _gates(storage, clock=NOW + gates.RATE_LIMIT_PAUSE_SECONDS)
    assert after.admission_refusal("profile", "x/y") is None


def test_the_idle_window_is_thirty_minutes(tmp_path: Path) -> None:
    requests: list[Any] = []
    storage = _storage(tmp_path, requests=requests)
    requests.append(int(NOW) - gates.IDLE_SECONDS)

    assert _gates(storage, idle=True).admission_refusal("p", "x/y") == "user_active"
    assert _gates(storage, idle=False).admission_refusal("p", "x/y") is None
    later = _gates(storage, clock=NOW + 1, idle=True)
    assert later.admission_refusal("p", "x/y") is None


def test_storage_without_an_activity_record_is_never_idle(tmp_path: Path) -> None:
    del tmp_path
    gate = gates.LocalTunerGates(
        object(), org_id=f"local-{uuid4().hex}", require_idle=True, clock=lambda: NOW
    )

    assert gate.admission_refusal("p", "x/y") == "user_active"


def test_a_failing_allowance_read_is_unknown_and_refuses(tmp_path: Path) -> None:
    def broken(_route: str) -> float | None:
        raise OSError("no codex")

    gate = gates.LocalTunerGates(
        _storage(tmp_path),
        org_id="local",
        require_idle=False,
        clock=lambda: NOW,
        codex_allowance=broken,
    )

    assert gate.admission_refusal("p", "local-cli/codex") == "codex_allowance_unknown"
    assert (
        gate.admission_refusal("p", "local-cli/codex", include_allowance=False) is None
    )


def test_a_call_lock_held_past_the_allowance_refuses_without_sending(
    tmp_path: Path,
) -> None:
    storage = _storage(tmp_path)
    holder = _gates(storage)
    waiter = _gates(storage)
    sent: list[int] = []

    def nested() -> None:
        with pytest.raises(gates.ProviderRequestGuardError, match="in flight"):
            waiter.dispatch("profile", {"model": "x/y"}, 0.05, lambda: sent.append(1))

    holder.dispatch("playbook", {"model": "x/y"}, 1.0, nested)

    assert sent == []
    assert waiter.ledger().calls_today("profile", waiter.ledger().day) == 0


@pytest.mark.parametrize(
    "message",
    [
        "claude -p stream failed; stderr='You\u2019ve hit your session limit'",
        "claude -p stream failed; stderr='You've hit your weekly limit'",
        "codex exec failed: You\u2019ve hit your usage limit. Try again later.",
    ],
)
def test_a_host_cli_usage_limit_pauses_like_a_rate_limit(
    tmp_path: Path, message: str
) -> None:
    gate = _gates(_storage(tmp_path))

    def spent() -> None:
        try:
            raise RuntimeError(message)
        except RuntimeError as exc:
            raise ValueError("completion failed") from exc

    with pytest.raises(ValueError, match="completion failed"):
        gate.dispatch("playbook", {"model": "local-cli/codex"}, 1.0, spent)

    assert gate.ledger().paused_until == NOW + gates.RATE_LIMIT_PAUSE_SECONDS


@pytest.mark.parametrize(
    "ledger",
    [
        {"day": "2027-01-15", "calls": {"playbook": -5}, "paused_until": 0},
        {"day": "2027-01-15", "calls": {"playbook": True}, "paused_until": 0},
        {"day": "2027-01-15", "calls": {"playbook": 1.5}, "paused_until": 0},
        {"day": "2027-01-15", "calls": {}, "paused_until": float("nan")},
        {"day": "2027-01-15", "calls": {}, "paused_until": -1},
        {"day": "2027-01-15", "calls": {}, "paused_until": "soon"},
        {"day": "2027-01-99", "calls": {}, "paused_until": 0},
        {"day": "20270115", "calls": {}, "paused_until": 0},
    ],
)
def test_a_ledger_that_would_loosen_a_limit_is_a_spent_day(
    tmp_path: Path, ledger: dict[str, Any]
) -> None:
    storage = _storage(tmp_path)
    path = Path(f"{Path(storage.db_path).resolve()}.offline_tuner.calls.json")
    path.write_text(json.dumps(ledger), encoding="utf-8")

    assert _gates(storage).admission_refusal("playbook", "x/y") == "daily_cap_reached"


def test_a_rate_limit_envelope_in_a_reply_pauses(tmp_path: Path) -> None:
    gate = _gates(_storage(tmp_path))
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"base_resp": {"status_code": 1002, "status_msg": "x"}}'
                )
            )
        ]
    )

    assert gate.dispatch("playbook", {"model": "minimax/m"}, 1.0, lambda: reply) is (
        reply
    )

    assert gate.ledger().paused_until == NOW + gates.RATE_LIMIT_PAUSE_SECONDS


def test_an_ordinary_reply_does_not_pause(tmp_path: Path) -> None:
    gate = _gates(_storage(tmp_path))
    reply = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="1002 is fine"))]
    )

    gate.dispatch("playbook", {"model": "minimax/m"}, 1.0, lambda: reply)

    assert gate.ledger().paused_until == 0


def test_a_spent_allowance_is_refused_before_it_is_charged(tmp_path: Path) -> None:
    gate = _gates(_storage(tmp_path))
    sent: list[int] = []

    with pytest.raises(gates.ProviderRequestGuardError, match="allowance ran out"):
        gate.dispatch("playbook", {"model": "x/y"}, 0.0, lambda: sent.append(1))

    assert sent == []
    assert gate.ledger().calls == {}


def test_the_live_gates_are_reread_after_the_slow_allowance_probe(
    tmp_path: Path,
) -> None:
    requests: list[Any] = []
    order: list[str] = []

    def probe(_route: str) -> float | None:
        order.append("probe")
        requests.append(int(NOW))  # The user comes back during the probe.
        return 90.0

    gate = gates.LocalTunerGates(
        _storage(tmp_path, requests=requests),
        org_id="local",
        require_idle=True,
        clock=lambda: NOW,
        codex_allowance=probe,
    )
    sent: list[int] = []

    with pytest.raises(gates.LocalTunerGateClosedError) as closed:
        gate.dispatch(
            "playbook",
            {"model": "local-cli/codex"},
            5.0,
            lambda: sent.append(1),
            still_admitted=lambda: order.append("still_admitted"),
        )

    assert closed.value.code == "user_active"
    assert order == ["probe", "still_admitted"]
    assert sent == []


def test_an_undecodable_ledger_is_a_spent_day(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    path = Path(f"{Path(storage.db_path).resolve()}.offline_tuner.calls.json")
    path.write_bytes(b"\xff\xfe\x00not utf-8")

    assert _gates(storage).admission_refusal("playbook", "x/y") == "daily_cap_reached"
    tomorrow = _gates(storage, clock=NOW + 24 * 60 * 60)
    assert tomorrow.admission_refusal("playbook", "x/y") is None


def test_the_call_lock_is_held_until_the_provider_permit_retires(
    tmp_path: Path,
) -> None:
    from reflexio.server.llm import _provider_concurrency as concurrency

    storage = _storage(tmp_path)
    first, second = _gates(storage), _gates(storage)
    worker: list[Any] = []

    def times_out_with_a_live_worker() -> None:
        # The isolated worker outlives the caller, as on a hard timeout.
        worker.append(concurrency.retain_current_provider_slot())
        raise TimeoutError("hard timeout")

    with (
        pytest.raises(TimeoutError),
        concurrency.named_provider_slot("tuner-gates-test"),
    ):
        first.dispatch("playbook", {"model": "x/y"}, 1.0, times_out_with_a_live_worker)

    # The caller has returned; its worker has not exited.
    with pytest.raises(gates.ProviderRequestGuardError, match="in flight"):
        second.dispatch("profile", {"model": "x/y"}, 0.05, lambda: None)

    worker[0]()  # The worker exits and releases its permit.
    second.dispatch("profile", {"model": "x/y"}, 0.05, lambda: None)


@pytest.mark.parametrize(
    ("content", "pauses"),
    [
        ('{"base_resp": {"status_code": 1039, "status_msg": "x"}}', True),
        (
            '{"analysis": "the API returned base_resp.status_code = 1002 often"}',
            False,
        ),
        ('{"base_resp": {"status_code": "1002"}}', False),
        ('{"base_resp": {"status_code": 0}}', False),
        ("not json base_resp 1002", False),
        ("[" * 100_000, False),
    ],
)
def test_only_a_whole_envelope_reply_pauses(
    tmp_path: Path, content: str, pauses: bool
) -> None:
    gate = _gates(_storage(tmp_path))
    reply = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )

    gate.dispatch("playbook", {"model": "x/y"}, 1.0, lambda: reply)

    assert (gate.ledger().paused_until > 0) is pauses


def test_the_provider_gets_only_the_allowance_left_after_the_gates(
    tmp_path: Path,
) -> None:
    from reflexio.server.llm.completion_io import PhysicalDispatch

    seen: list[float] = []

    def physical(_client: Any, _params: Any, hard_timeout: float) -> str:
        seen.append(hard_timeout)
        return "ok"

    def slow_probe(_route: str) -> float | None:
        time.sleep(0.3)
        return 90.0

    gate = gates.LocalTunerGates(
        _storage(tmp_path),
        org_id="local",
        require_idle=False,
        clock=lambda: NOW,
        codex_allowance=slow_probe,
    )
    params = {"model": "local-cli/codex"}

    gate.dispatch(
        "playbook", params, 5.0, PhysicalDispatch(physical, None, params, 5.0)
    )

    assert len(seen) == 1
    assert seen[0] <= 5.0 - 0.3


def test_activity_while_waiting_for_the_ledger_refuses_the_charge(
    tmp_path: Path,
) -> None:
    requests: list[Any] = []
    storage = _storage(tmp_path, requests=requests)
    gate = _gates(storage, idle=True)
    real_update = gate._store.update  # noqa: SLF001
    updates = 0

    def update(day: str, change: Any) -> Any:
        nonlocal updates
        updates += 1
        if updates == 2:  # The charge: the user publishes meanwhile.
            requests.append(int(NOW))
        return real_update(day, change)

    gate._store.update = update  # noqa: SLF001
    sent: list[int] = []

    with pytest.raises(gates.LocalTunerGateClosedError) as closed:
        gate.dispatch("playbook", {"model": "x/y"}, 1.0, lambda: sent.append(1))

    assert closed.value.code == "user_active"
    assert sent == []
    assert real_update("x", lambda _c: None).calls == {}


def test_a_ledger_write_that_outlasts_the_allowance_is_refunded(
    tmp_path: Path,
) -> None:
    gate = _gates(_storage(tmp_path))
    real_update = gate._store.update  # noqa: SLF001
    calls = 0

    def slow_update(day: str, change: Any) -> Any:
        nonlocal calls
        calls += 1
        result = real_update(day, change)
        if calls == 2:  # The charge's write outlasts the call's allowance.
            time.sleep(0.4)
        return result

    gate._store.update = slow_update  # noqa: SLF001
    sent: list[int] = []

    with pytest.raises(gates.ProviderRequestGuardError, match="allowance ran out"):
        gate.dispatch("playbook", {"model": "x/y"}, 0.3, lambda: sent.append(1))

    assert sent == []
    assert real_update("x", lambda _c: None).calls == {"playbook": 0}


def test_a_charge_waiting_across_midnight_is_charged_to_the_new_day(
    tmp_path: Path,
) -> None:
    now = [NOW]
    gate = gates.LocalTunerGates(
        _storage(tmp_path), org_id="local", require_idle=False, clock=lambda: now[0]
    )
    real_update = gate._store.update  # noqa: SLF001
    updates = 0

    def update(day: str, change: Any) -> Any:
        nonlocal updates
        updates += 1
        if updates == 2:  # Waiting for the ledger lock crosses midnight.
            now[0] = NOW + 24 * 60 * 60
        return real_update(day, change)

    gate._store.update = update  # noqa: SLF001

    gate.dispatch("playbook", {"model": "x/y"}, 1.0, lambda: None)

    ledger = real_update("x", lambda _c: None)
    assert ledger.day == gates._utc_day(NOW + 24 * 60 * 60)  # noqa: SLF001
    assert ledger.calls == {"playbook": 1}


def test_admission_closing_during_the_charge_refuses_uncharged(
    tmp_path: Path,
) -> None:
    gate = _gates(_storage(tmp_path))
    checks = 0

    def admitted() -> None:
        nonlocal checks
        checks += 1
        if checks == 2:  # Switched off while the ledger reads were blocked.
            raise gates.ProviderRequestGuardError("switched off")

    sent: list[int] = []
    with pytest.raises(gates.ProviderRequestGuardError, match="switched off"):
        gate.dispatch(
            "playbook",
            {"model": "x/y"},
            1.0,
            lambda: sent.append(1),
            still_admitted=admitted,
        )

    assert sent == []
    assert gate.ledger().calls == {}


def test_the_default_allowance_read_is_capped_by_the_calls_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[float] = []

    def read(route: str, *, timeout: float) -> float | None:
        del route
        seen.append(timeout)
        return 90.0

    monkeypatch.setattr(gates, "read_codex_remaining_percent", read)
    gate = gates.LocalTunerGates(
        _storage(tmp_path), org_id="local", require_idle=False, clock=lambda: NOW
    )

    gate.dispatch("playbook", {"model": "local-cli/codex"}, 2.0, lambda: None)

    assert len(seen) == 1
    assert 0 < seen[0] <= 2.0


def test_activity_during_the_final_admission_check_refuses_the_charge(
    tmp_path: Path,
) -> None:
    requests: list[Any] = []
    gate = _gates(_storage(tmp_path, requests=requests), idle=True)
    checks = 0

    def admitted() -> None:
        nonlocal checks
        checks += 1
        if checks == 2:  # The user publishes while the last check is blocked.
            requests.append(int(NOW))

    sent: list[int] = []
    with pytest.raises(gates.LocalTunerGateClosedError) as closed:
        gate.dispatch(
            "playbook",
            {"model": "x/y"},
            1.0,
            lambda: sent.append(1),
            still_admitted=admitted,
        )

    assert closed.value.code == "user_active"
    assert sent == []
    assert gate.ledger().calls == {}
