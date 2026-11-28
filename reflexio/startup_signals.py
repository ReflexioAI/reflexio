"""Private signals exchanged by the embedded backend and its supervisor."""

import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager

EMBEDDED_BACKEND_PROGRESS = "Embedded backend event loop progressed"
EMBEDDED_BACKEND_DRAINING = "Embedded backend is draining"
SQLITE_MIGRATION_STARTED = "Embedded SQLite migration started"
SQLITE_MIGRATION_FINISHED = "Embedded SQLite migration finished"


class _SQLiteStartupReporter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self._closed = False

    def _emit(self, message: str) -> None:
        sys.stdout.write(f"{message}\n")
        sys.stdout.flush()

    @contextmanager
    def recovery(self) -> Iterator[None]:
        with self._lock:
            if not self._closed:
                if not self._active:
                    self._emit(SQLITE_MIGRATION_STARTED)
                self._active += 1
        try:
            yield
        finally:
            with self._lock:
                if not self._closed:
                    self._active -= 1
                    if not self._active:
                        self._emit(SQLITE_MIGRATION_FINISHED)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._active:
                self._emit(SQLITE_MIGRATION_FINISHED)


_reporter: _SQLiteStartupReporter | None = None


@contextmanager
def report_sqlite_startup() -> Iterator[None]:
    """Report startup recovery across threads for this embedded process."""
    global _reporter
    reporter = _SQLiteStartupReporter()
    _reporter = reporter
    try:
        yield
    finally:
        _reporter = None
        reporter.close()


@contextmanager
def observe_sqlite_recovery() -> Iterator[None]:
    """Keep startup open while SQLite owns migration or crash recovery."""
    reporter = _reporter
    if reporter is None:
        yield
    else:
        with reporter.recovery():
            yield
