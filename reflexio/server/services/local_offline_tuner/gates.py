"""The local tuners' spending rules: one model call at a time, inside four gates.

CENTRAL INVARIANT: on one local dataset, at most one tuner model call is in
flight, and no tuner model call is dispatched outside the gates below. A
"model call" is a generation (completion) call, the kind a subscription
allowance or API-key budget is spent on. Embedding requests (the admission
probe and the successor's embedding at publication) are not model calls and
are not gated here: on a local install they are usually served locally, and a
remote embedding provider keeps its own admission. Every
physical call a local tuner makes goes through ``LocalTunerGates.dispatch``,
which holds the dataset's call lock for the whole call and re-checks every gate
under it, immediately before the provider is reached:

1. **Daily cap, per tuner.** ``SUBSCRIPTION_DAILY_CALLS`` (10) on a
   ``local-cli/<host>`` route -- a host CLI on its subscription login --
   and ``API_KEY_DAILY_CALLS`` (50) on any other route, which is billed to an
   API key. The route is the call's own ``model`` (the configured route as it
   reaches the provider); nothing names a provider, host or model beyond the
   ``local-cli`` route prefix. Counted per UTC day; a call is charged when it
   is dispatched, whatever it returns.
2. **Idle user** (scheduled runs only). No tuner call while the dataset holds a
   request created in the last ``IDLE_SECONDS`` (30 minutes): every
   claude-smart turn is published as a request, so ``requests.created_at`` is
   the server's existing record of recent activity (read through
   ``get_session_ids_in_window``, which seeks the ``created_at`` index). A
   run-now request is the user asking, so it skips this one gate.
3. **Rate-limit pause.** A call that fails with provider rate-limit evidence
   pauses every tuner for ``RATE_LIMIT_PAUSE_SECONDS`` (5 hours, the length of
   a subscription usage window) from that failure. The evidence is the
   open-world analyst's own classifier (``rate_limit_evidence``: a
   ``RateLimitError``, an HTTP 429, a "rate limit" phrase, a MiniMax limit
   envelope) or a host CLI's usage-limit message (``USAGE_LIMIT_PHRASES``:
   Claude Code's "hit your session/weekly limit", Codex's "hit your usage
   limit"), which a host CLI reports as a failed run rather than a 429.
4. **Codex allowance** (``local-cli/codex`` only). The Codex CLI's own
   account read (``read_codex_remaining_percent``) must report at least
   ``CODEX_MIN_REMAINING_PERCENT`` (25) percent left. FAIL-CLOSED: an
   allowance that cannot be read refuses the call, because this rule exists
   to protect the user's own Codex usage and an unknown reading cannot.

The call lock is an in-process lock plus a file lock beside the SQLite file
(``<db>.offline_tuner.call.lock``), so the run-now route, the scheduler, every
tuner and a second process on the same dataset share it. Once a call is sent
the lock is released with the call's provider permit
(``on_current_provider_slot_retired``), so an isolated worker or native CLI
that outlives a timeout holds it until the process actually exits. It closes the gap the
admission lease leaves: a lease can lapse during a long call, and the attempt
admitted after it then waits here instead of calling alongside it.

The ledger -- today's calls per tuner and the pause -- is a small JSON file
beside the SQLite file (``<db>.offline_tuner.calls.json``), written atomically
under its own file lock, so it survives a restart and is shared across
processes. A dataset with no file keeps it in process memory. An unreadable
ledger is treated as a spent day (fail closed) and rewritten as one.

``admission_refusal`` answers the same questions before an attempt is frozen,
so a gate that is already closed costs no freeze, no embedding probe and no
day's turn. It is advisory; ``dispatch`` is the guarantee.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from reflexio.server.llm import ProviderRequestGuardError
from reflexio.server.llm._codex_allowance import (
    CODEX_ALLOWANCE_READ_TIMEOUT_SECONDS,
    read_codex_remaining_percent,
)
from reflexio.server.llm._native_model_ref import MODEL_PREFIX, PROVIDER_KEY
from reflexio.server.llm._provider_concurrency import on_current_provider_slot_retired
from reflexio.server.llm.failure import exception_chain

logger = logging.getLogger(__name__)

#: Calls per tuner per UTC day on a host CLI's subscription login.
SUBSCRIPTION_DAILY_CALLS = 10
#: Calls per tuner per UTC day on an API-key route.
API_KEY_DAILY_CALLS = 50
#: Seconds without a new request before a scheduled tuner call may start.
IDLE_SECONDS = 30 * 60
#: Seconds every tuner pauses after a provider rate-limit failure.
RATE_LIMIT_PAUSE_SECONDS = 5 * 60 * 60
#: The least share of the Codex allowance that must remain, in percent.
CODEX_MIN_REMAINING_PERCENT = 25.0
#: The native host whose allowance is read before each call.
_CODEX_HOST = "codex"
#: How a host CLI on a subscription login reports a spent usage window, matched
#: without case in any link of the failure. Claude Code: "You've hit your
#: session limit" / "weekly limit"; Codex: "You've hit your usage limit",
#: "Usage limit reached".
USAGE_LIMIT_PHRASES = (
    "hit your session limit",
    "hit your weekly limit",
    "hit your usage limit",
    "usage limit reached",
)
#: Seconds a ledger read or write waits for another process's write.
_LEDGER_LOCK_SECONDS = 10.0

GateRefusal = Literal[
    "daily_cap_reached",
    "user_active",
    "rate_limit_paused",
    "codex_allowance_low",
    "codex_allowance_unknown",
]

GATE_MESSAGES: dict[str, str] = {
    "daily_cap_reached": "This tuner has used today's model-call allowance.",
    "user_active": (
        "claude-smart was used in the last 30 minutes; scheduled tuning waits "
        "until it has been idle that long."
    ),
    "rate_limit_paused": (
        "The model provider rate-limited a tuner call; tuning is paused for "
        "five hours from that call."
    ),
    "codex_allowance_low": (
        "Less than a quarter of the Codex allowance is left, so tuning does "
        "not spend it."
    ),
    "codex_allowance_unknown": (
        "The Codex allowance could not be read, so tuning does not spend it."
    ),
}


class LocalTunerGateClosedError(ProviderRequestGuardError):
    """A tuner model call was refused by a gate; the provider was not reached."""

    def __init__(self, code: GateRefusal) -> None:
        self.code: GateRefusal = code
        super().__init__(f"{GATE_MESSAGES[code]} The model call was not made.")


def is_subscription_route(model: str | None, custom_llm_provider: Any = None) -> bool:
    """Whether a route runs a host CLI on its subscription login.

    Args:
        model (str | None): The route's model reference.
        custom_llm_provider (Any): The request's explicit provider, if any.

    Returns:
        bool: True for a ``local-cli`` route. An unknown route (``None``)
        counts as one too, so it gets the smaller cap.
    """
    if model is None:
        return True
    return custom_llm_provider == PROVIDER_KEY or model.startswith(MODEL_PREFIX)


def daily_call_cap(model: str | None, custom_llm_provider: Any = None) -> int:
    """The per-tuner daily call cap for a route.

    Args:
        model (str | None): The route's model reference.
        custom_llm_provider (Any): The request's explicit provider, if any.

    Returns:
        int: ``SUBSCRIPTION_DAILY_CALLS`` or ``API_KEY_DAILY_CALLS``.
    """
    if is_subscription_route(model, custom_llm_provider):
        return SUBSCRIPTION_DAILY_CALLS
    return API_KEY_DAILY_CALLS


def native_host(model: str | None, custom_llm_provider: Any = None) -> str | None:
    """The host CLI a ``local-cli`` route names, or ``None``.

    Args:
        model (str | None): The route's model reference.
        custom_llm_provider (Any): The request's explicit provider, if any.

    Returns:
        str | None: ``<host>`` from ``local-cli/<host>[/model]``.
    """
    if model is None:
        return None
    if model.startswith(MODEL_PREFIX):
        rest = model[len(MODEL_PREFIX) :]
    elif custom_llm_provider == PROVIDER_KEY:
        rest = model
    else:
        return None
    return rest.partition("/")[0] or None


def _utc_day(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).date().isoformat()


@dataclass(frozen=True)
class GateLedger:
    """Today's charged calls per tuner and the rate-limit pause."""

    day: str
    calls: dict[str, int]
    paused_until: float = 0.0

    def calls_today(self, tuner: str, day: str) -> int:
        """Calls charged to ``tuner`` on ``day`` (0 on any other day)."""
        return self.calls.get(tuner, 0) if self.day == day else 0


_SPENT = -1  # An unreadable ledger: every tuner is at its cap today.


def _parse_ledger(raw: str) -> GateLedger:
    """Parse a ledger, refusing anything that could loosen a limit.

    Counts must be nonnegative integers (the spent-day sentinel excepted) and
    the pause a finite, nonnegative number; anything else raises, and the
    caller treats the day as spent.
    """
    data = json.loads(raw)
    calls = data["calls"]
    paused_until = data["paused_until"]
    if not isinstance(data["day"], str) or not isinstance(calls, dict):
        raise ValueError("malformed tuner call ledger")
    # Canonical UTC dates only: anything else would read as "another day" and
    # hand out a fresh allowance.
    if date.fromisoformat(data["day"]).isoformat() != data["day"]:
        raise ValueError("malformed tuner call ledger day")
    if (
        isinstance(paused_until, bool)
        or not isinstance(paused_until, int | float)
        or not math.isfinite(paused_until)
        or paused_until < 0
    ):
        raise ValueError("malformed tuner call ledger pause")
    parsed: dict[str, int] = {}
    for name, count in calls.items():
        valid = isinstance(count, int) and not isinstance(count, bool)
        if not valid or (count < 0 and not (name == "*" and count == _SPENT)):
            raise ValueError("malformed tuner call ledger count")
        parsed[str(name)] = count
    return GateLedger(day=data["day"], calls=parsed, paused_until=float(paused_until))


class _Store:
    """Where one dataset's ledger lives: a file beside it, or process memory."""

    def __init__(self, path: str | None) -> None:
        self._path = None if path is None else Path(path)
        self._file_lock = (
            None
            if path is None
            else FileLock(f"{path}.lock", timeout=_LEDGER_LOCK_SECONDS)
        )
        self._thread_lock = threading.Lock()
        self._memory: GateLedger | None = None

    def update(
        self, day: str, change: Callable[[GateLedger], GateLedger | None]
    ) -> GateLedger:
        """Read the ledger, apply ``change`` and persist a returned ledger."""
        with self._thread_lock:
            if self._path is None or self._file_lock is None:
                current = self._memory or GateLedger(day=day, calls={})
                changed = change(current)
                if changed is not None:
                    self._memory = changed
                return changed or current
            with self._file_lock:
                current = _read_ledger(self._path, day)
                changed = change(current)
                if changed is not None:
                    _write_ledger(self._path, changed)
                return changed or current


def _read_ledger(path: Path, day: str) -> GateLedger:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return GateLedger(day=day, calls={})
    try:
        # UnicodeDecodeError is a ValueError: undecodable bytes are corrupt too.
        return _parse_ledger(raw.decode("utf-8"))
    except (ValueError, KeyError, TypeError) as exc:
        logger.warning(
            "event=local_tuner_ledger_unreadable error_class=%s "
            "action=treat_today_as_spent",
            type(exc).__name__,
        )
        spent = GateLedger(day=day, calls={"*": _SPENT})
        _write_ledger(path, spent)
        return spent


def _write_ledger(path: Path, ledger: GateLedger) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    payload = {
        "day": ledger.day,
        "calls": ledger.calls,
        "paused_until": ledger.paused_until,
    }
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(path)


_registry_guard = threading.Lock()
_stores: dict[str, _Store] = {}
_call_locks: dict[str, threading.Lock] = {}


def _dataset_key(storage: Any, org_id: str) -> tuple[str, str | None]:
    """A stable key for the dataset, and the file prefix beside it if any."""
    db_path = getattr(storage, "db_path", None)
    if (
        isinstance(db_path, str)
        and db_path not in ("", ":memory:")
        and not db_path.startswith("file:")
    ):
        resolved = os.path.realpath(db_path)
        return resolved, f"{resolved}.offline_tuner"
    return f"memory:{org_id}", None


def _shared_store(key: str, prefix: str | None) -> _Store:
    with _registry_guard:
        store = _stores.get(key)
        if store is None:
            store = _Store(None if prefix is None else f"{prefix}.calls.json")
            _stores[key] = store
        return store


def _shared_call_lock(key: str) -> threading.Lock:
    with _registry_guard:
        return _call_locks.setdefault(key, threading.Lock())


def _reply_carries_rate_limit(response: Any) -> bool:
    """Whether a returned completion is a provider rate-limit envelope.

    Some providers answer a rate limit as an otherwise successful body whose
    whole content is a ``base_resp`` envelope, which only the parser would
    notice, after this call has released its lock. Read structurally
    (``reply_is_rate_limit_envelope``), so generated text that quotes such an
    envelope does not pause anything; the body is never logged or kept.
    """
    from reflexio.server.services.offline_tuner.open_world.analyst import (
        reply_is_rate_limit_envelope,
    )

    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, KeyError, TypeError):
        return False
    return isinstance(content, str) and reply_is_rate_limit_envelope(content)


def _user_active(storage: Any, now: float) -> bool:
    reader = getattr(storage, "get_session_ids_in_window", None)
    if not callable(reader):
        # No activity record to consult: the gate cannot be shown open.
        return True
    start = int(now) - IDLE_SECONDS
    # Up to a day ahead, so a request stamped by a slightly fast clock counts.
    return bool(reader(start, int(now) + 24 * 60 * 60))


class LocalTunerGates:
    """The spending rules for one local dataset's tuners.

    Args:
        storage (Any): The dataset's storage; its file locates the shared
            ledger and call lock, and its requests are the activity record.
        org_id (str): The local org (keys a dataset with no file).
        require_idle (bool): Apply the idle-user gate (scheduled runs). A
            run-now request passes False.
        clock (Callable[[], float]): Unix-seconds clock.
        codex_allowance (Callable[[str], float | None]): Reads the Codex
            allowance left for a route, in percent; ``None`` means unknown.
    """

    def __init__(
        self,
        storage: Any,
        *,
        org_id: str,
        require_idle: bool,
        clock: Callable[[], float] = time.time,
        codex_allowance: Callable[[str], float | None] | None = None,
    ) -> None:
        key, prefix = _dataset_key(storage, org_id)
        self._storage = storage
        self._require_idle = require_idle
        self._clock = clock
        self._codex_allowance = codex_allowance
        self._store = _shared_store(key, prefix)
        self._thread_lock = _shared_call_lock(key)
        self._file_lock = (
            None
            if prefix is None
            else FileLock(f"{prefix}.call.lock", thread_local=False)
        )

    def _read_allowance(self, model: str, budget: float | None) -> float | None:
        timeout = CODEX_ALLOWANCE_READ_TIMEOUT_SECONDS
        if budget is not None:
            timeout = min(timeout, budget)
        if timeout <= 0:
            return None
        try:
            if self._codex_allowance is not None:
                return self._codex_allowance(model)
            return read_codex_remaining_percent(model, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - unknown is a refusal, not a crash
            logger.warning(
                "event=local_tuner_codex_allowance_failed error_class=%s",
                type(exc).__name__,
            )
            return None

    def _ledger_refusal(
        self, ledger: GateLedger, tuner: str, cap: int, now: float
    ) -> GateRefusal | None:
        if now < ledger.paused_until:
            return "rate_limit_paused"
        day = _utc_day(now)
        if ledger.day == day and ledger.calls.get("*") == _SPENT:
            return "daily_cap_reached"
        if ledger.calls_today(tuner, day) >= cap:
            return "daily_cap_reached"
        return None

    def _fast_refusal(
        self, tuner: str, model: str | None, custom_llm_provider: Any
    ) -> GateRefusal | None:
        """The ledger and activity gates: cheap reads, current to this instant."""
        now = self._clock()
        cap = daily_call_cap(model, custom_llm_provider)
        ledger = self._store.update(_utc_day(now), lambda _current: None)
        refusal = self._ledger_refusal(ledger, tuner, cap, now)
        if refusal is not None:
            return refusal
        if self._require_idle and _user_active(self._storage, now):
            return "user_active"
        return None

    def _allowance_refusal(
        self,
        model: str | None,
        custom_llm_provider: Any,
        budget: float | None = None,
    ) -> GateRefusal | None:
        """The Codex allowance gate; launches the Codex CLI on that route only.

        ``budget`` caps the read in seconds (a call's remaining allowance); a
        read that cannot finish inside it is unknown, so the gate refuses.
        """
        if model is None or native_host(model, custom_llm_provider) != _CODEX_HOST:
            return None
        route = model if model.startswith(MODEL_PREFIX) else MODEL_PREFIX + model
        remaining = self._read_allowance(route, budget)
        if remaining is None:
            return "codex_allowance_unknown"
        if remaining < CODEX_MIN_REMAINING_PERCENT:
            return "codex_allowance_low"
        return None

    def admission_refusal(
        self, tuner: str, model: str | None, *, include_allowance: bool = True
    ) -> GateRefusal | None:
        """Which gate is closed for ``tuner`` on ``model`` now, if any.

        Advisory: answers before an attempt is frozen so a closed gate costs
        nothing. ``dispatch`` re-checks every gate under the call lock.

        Args:
            tuner (str): The tuner's stable name (``playbook``, ``profile``).
            model (str | None): The route the attempt will call.
            include_allowance (bool): Also read the Codex allowance, which
                launches the Codex CLI; pass False for a cheap check.

        Returns:
            GateRefusal | None: The first closed gate, or ``None``.
        """
        refusal = self._fast_refusal(tuner, model, None)
        if refusal is None and include_allowance:
            refusal = self._allowance_refusal(model, None)
        return refusal

    def _acquire(self, timeout: float) -> Callable[[], None] | None:
        """Take the call lock; return its once-only release, or None on timeout."""
        deadline = time.monotonic() + max(0.0, timeout)
        if not self._thread_lock.acquire(timeout=max(0.0, timeout)):
            return None
        file_lock = self._file_lock
        if file_lock is not None:
            try:
                file_lock.acquire(timeout=max(0.0, deadline - time.monotonic()))
            except FileLockTimeout:
                self._thread_lock.release()
                return None
            except BaseException:
                self._thread_lock.release()
                raise
        guard = threading.Lock()
        released = False

        def release() -> None:
            nonlocal released
            with guard:
                if released:
                    return
                released = True
            try:
                if file_lock is not None:
                    file_lock.release()
            finally:
                self._thread_lock.release()

        return release

    def dispatch(
        self,
        tuner: str,
        params: dict[str, Any],
        hard_timeout: float,
        send: Callable[[], Any],
        stop_requested: Callable[[], bool] | None = None,
        still_admitted: Callable[[], None] | None = None,
        deadline: float | None = None,
    ) -> Any:
        """Send one tuner model call, alone and inside every gate, or refuse.

        Holds the dataset's call lock from the first gate read until the call
        returns, so no other tuner call is in flight meanwhile. The slow gate
        (the Codex allowance, which launches the CLI) is read first; every
        fast gate, ``still_admitted`` and ``stop_requested`` are read after
        it, so nothing that changed during the probe is missed. The lock wait
        and the gates spend the call's ``hard_timeout``: a call whose
        allowance ran out before it was sent is refused, never sent late.

        Args:
            tuner (str): The tuner's stable name.
            params (dict[str, Any]): The request (read, never changed).
            hard_timeout (float): The call's allowance in seconds.
            send (Callable[[], Any]): The unchanged physical dispatch.
            stop_requested (Callable[[], bool] | None): Checked last, after
                every gate read, right before the provider is reached.
            still_admitted (Callable[[], None] | None): The caller's own live
                checks (its switch, its dataset authority), re-run after the
                slow gate; raises to refuse.
            deadline (float | None): The call's absolute ``time.monotonic()``
                deadline when the caller already spent part of
                ``hard_timeout`` before calling; defaults to now plus
                ``hard_timeout``.

        Returns:
            Any: What ``send`` returned.

        Raises:
            LocalTunerGateClosedError: A gate is closed; nothing was sent.
            ProviderRequestGuardError: Another call held the lock past the
                allowance, the allowance ran out, the caller is stopping or
                ``still_admitted`` refused; nothing was sent.
        """
        if deadline is None:
            deadline = time.monotonic() + max(0.0, hard_timeout)
        model = params.get("model")
        model = model if isinstance(model, str) else None
        provider = params.get("custom_llm_provider")
        release = self._acquire(deadline - time.monotonic())
        if release is None:
            raise ProviderRequestGuardError(
                "another tuner model call is in flight; the model call was not made"
            )
        handed_off = False
        try:
            refusal = self._allowance_refusal(
                model, provider, deadline - time.monotonic()
            )
            if refusal is not None:
                raise LocalTunerGateClosedError(refusal)
            if still_admitted is not None:
                still_admitted()
            refusal = self._fast_refusal(tuner, model, provider)
            if refusal is not None:
                raise LocalTunerGateClosedError(refusal)

            def sendable() -> None:
                # The caller's live checks once more: the ledger and activity
                # reads before this can block on locks.
                if still_admitted is not None:
                    still_admitted()
                if stop_requested is not None and stop_requested():
                    raise ProviderRequestGuardError(
                        "the tuner's caller is stopping; the model call was not made"
                    )
                if time.monotonic() >= deadline:
                    raise ProviderRequestGuardError(
                        "the call's allowance ran out before it was sent; "
                        "the model call was not made"
                    )

            # Checked last, inside the ledger write: a stop or an expired
            # allowance there refuses the call and leaves it uncharged.
            charged_day = self._charge(tuner, model, provider, sendable)
            # From here the lock is released with the call's provider permit:
            # when an isolated worker or native process outlives a timeout,
            # the permit (and this lock) are held until it actually exits.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # The ledger write itself outlasted the allowance: not sent,
                # so not counted.
                self._refund(tuner, charged_day)
                raise ProviderRequestGuardError(
                    "the call's allowance ran out before it was sent; "
                    "the model call was not made"
                )
            handed_off = on_current_provider_slot_retired(release)
            # The physical dispatch takes the remainder when it can, so the
            # time spent waiting here is not given to the provider again.
            within = getattr(send, "within", None)
            try:
                response = within(remaining) if callable(within) else send()
            except Exception as exc:
                self._pause_on_rate_limit(exc)
                raise
            if _reply_carries_rate_limit(response):
                self._pause("reply_envelope")
            return response
        finally:
            if not handed_off:
                release()

    def _charge(
        self,
        tuner: str,
        model: str | None,
        provider: Any,
        sendable: Callable[[], None],
    ) -> str:
        cap = daily_call_cap(model, provider)
        charged_day: list[str] = []

        def charge(current: GateLedger) -> GateLedger:
            # The clock is read under the ledger lock, so a wait across
            # midnight charges the day the call is actually sent on.
            now = self._clock()
            day = _utc_day(now)
            charged_day.append(day)
            # Re-checked inside the ledger write: another process may have
            # charged or paused since the read above.
            refusal = self._ledger_refusal(current, tuner, cap, now)
            if refusal is not None:
                raise LocalTunerGateClosedError(refusal)
            # The caller's live checks first (they can block), then activity,
            # read again last: the ledger lock and those checks take time.
            sendable()
            if self._require_idle and _user_active(self._storage, self._clock()):
                raise LocalTunerGateClosedError("user_active")
            calls = dict(current.calls) if current.day == day else {}
            calls[tuner] = calls.get(tuner, 0) + 1
            return GateLedger(day=day, calls=calls, paused_until=current.paused_until)

        self._store.update(_utc_day(self._clock()), charge)
        return charged_day[-1]

    def _refund(self, tuner: str, day: str) -> None:
        def refund(current: GateLedger) -> GateLedger | None:
            count = current.calls.get(tuner, 0)
            if current.day != day or count <= 0:
                return None
            calls = {**current.calls, tuner: count - 1}
            return GateLedger(
                day=current.day, calls=calls, paused_until=current.paused_until
            )

        self._store.update(day, refund)

    def _pause_on_rate_limit(self, exc: BaseException) -> None:
        from reflexio.server.services.offline_tuner.open_world.analyst import (
            rate_limit_evidence,
        )

        shape = rate_limit_evidence(exc)
        if shape is None and any(
            phrase in str(link).lower()
            for link in exception_chain(exc)
            for phrase in USAGE_LIMIT_PHRASES
        ):
            shape = "usage_limit"
        if shape is None:
            return
        self._pause(shape)

    def _pause(self, shape: str) -> None:
        now = self._clock()
        until = now + RATE_LIMIT_PAUSE_SECONDS

        def pause(current: GateLedger) -> GateLedger:
            return GateLedger(
                day=current.day,
                calls=dict(current.calls),
                paused_until=max(current.paused_until, until),
            )

        self._store.update(_utc_day(now), pause)
        logger.warning(
            "event=local_tuner_rate_limit_pause shape=%s paused_seconds=%d",
            shape,
            RATE_LIMIT_PAUSE_SECONDS,
        )

    def ledger(self) -> GateLedger:
        """The current ledger (for status reads and tests)."""
        return self._store.update(_utc_day(self._clock()), lambda _current: None)


__all__ = [
    "API_KEY_DAILY_CALLS",
    "CODEX_MIN_REMAINING_PERCENT",
    "GATE_MESSAGES",
    "IDLE_SECONDS",
    "RATE_LIMIT_PAUSE_SECONDS",
    "SUBSCRIPTION_DAILY_CALLS",
    "USAGE_LIMIT_PHRASES",
    "GateLedger",
    "GateRefusal",
    "LocalTunerGateClosedError",
    "LocalTunerGates",
    "daily_call_cap",
    "is_subscription_route",
    "native_host",
]
