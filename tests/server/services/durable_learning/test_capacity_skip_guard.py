"""Only a capacity overrun may skip a window; every other failure keeps it.

Skipping closes a window without learning from it, so routing any other
failure there would silently drop a user's input. This guard derives the set
of exception classes from the server package itself (every module is imported
and every ``reflexio`` exception subclass collected), runs each through the
worker's real failure handler, and asserts the skip path is taken exactly for
subclasses of ``window_disposition._CAPACITY_EXCEEDED``, and that this set is
exactly ``_NAMED_CAPACITY``. A new exception class routed to the skip path --
by the worker, by the classifier or by subclassing a capacity error -- fails
until it is added here on purpose; so does a capacity class that stops
reaching it.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

import pytest

import reflexio
from reflexio.server.services.durable_learning import worker as worker_module
from reflexio.server.services.durable_learning.window_disposition import (
    _CAPACITY_EXCEEDED,
)
from reflexio.server.services.durable_learning.worker import DurableLearningWorker
from reflexio.server.services.storage.storage_base import BaseStorage
from reflexio.server.services.storage.storage_base._extraction_stream import (
    SKIPPABLE_HOLDS,
    Window,
)

# Every class that may skip a window. Each one means "this window can never
# fit the input budget, so learning from it is given up". Adding a class here
# is that decision; the derived set must match it exactly.
_NAMED_CAPACITY = {
    "InputBudgetExceededError",
    "OutputTruncatedRequestError",
    "ProviderInputOverflowError",
    "ExtractionInputBudgetExceededError",
    "ExtractionChunkLimitExceededError",
    "OverflowAttemptBudgetExceededError",
    "ProceduralAllowanceExhaustedError",
    "ProceduralOutputTruncatedError",
}


def _server_exception_classes() -> list[type[BaseException]]:
    root = Path(reflexio.__file__).parent
    for path in sorted((root / "server").rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        importlib.import_module(".".join(parts).removesuffix(".__init__"))

    def walk(cls: type[BaseException]) -> Iterator[type[BaseException]]:
        for sub in cls.__subclasses__():
            yield sub
            yield from walk(sub)

    found = {c for c in walk(BaseException) if c.__module__.startswith("reflexio.")}
    return sorted(found, key=lambda c: f"{c.__module__}.{c.__qualname__}")


def _instance(cls: type[BaseException]) -> BaseException:
    try:
        return cls("x")
    except Exception:  # noqa: BLE001 -- constructors vary; the type is what routes
        exc = cls.__new__(cls)
        BaseException.__init__(exc, "x")
        return exc


class _Recorder:
    org_id = "org1"

    def __init__(self) -> None:
        self.skipped: list[str] = []

    def skip_extraction_window(
        self, window: Window, token: str, reason: str, error: str
    ) -> bool:
        self.skipped.append(reason)
        return True

    def __getattr__(self, name: str) -> Any:
        # Every other storage action is accepted and ignored: the guard is
        # about which failures reach the skip, not what the others do.
        def ignored(*_args: Any, **_kwargs: Any) -> bool:
            return False

        return ignored


_WINDOW = Window(
    window_id="w1",
    user_id="u1",
    kind="profile",
    project_id="",
    predecessor=0,
    end_seq=1,
    manifest=[],
    policy={},
    force=False,
    skip_aggregation=False,
)


def test_only_capacity_failures_skip_a_window(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(worker_module, "record_health", lambda *_a, **_k: None)
    monkeypatch.setattr(
        worker_module, "_admitted_window_write", lambda *_a: nullcontext()
    )
    monkeypatch.setattr(worker_module, "_report_turn_failure", lambda *_a, **_k: None)
    classes = _server_exception_classes()
    assert len(classes) > 100, "the class walk found too little to be a guard"

    skipped: set[str] = set()
    unrouted: list[str] = []
    for cls in classes:
        storage = _Recorder()
        with caplog.at_level(logging.CRITICAL, logger=worker_module.__name__):
            try:
                DurableLearningWorker._handle_window_failure(
                    cast(BaseStorage, storage),
                    _WINDOW,
                    "tok",
                    cast(Exception, _instance(cls)),
                )
            except Exception:  # noqa: BLE001
                # A class the handler cannot even classify never skips; it
                # must not be a capacity class, which must always route.
                unrouted.append(cls.__qualname__)
                continue
        if storage.skipped:
            assert storage.skipped == ["input_budget_exceeded"]
            skipped.add(f"{cls.__module__}.{cls.__qualname__}")

    capacity = {
        f"{c.__module__}.{c.__qualname__}"
        for c in classes
        if issubclass(c, _CAPACITY_EXCEEDED)
    }
    assert skipped == capacity
    assert {name.rsplit(".", 1)[1] for name in capacity} == _NAMED_CAPACITY
    assert not set(unrouted) & {name.rsplit(".", 1)[1] for name in capacity}


def test_skip_is_storage_scoped_to_the_capacity_hold() -> None:
    assert frozenset({"input_budget_exceeded"}) == SKIPPABLE_HOLDS
