"""Private signals exchanged by the embedded backend and its supervisor."""

from collections.abc import Callable
from contextvars import ContextVar

SQLITE_MIGRATION_STARTED = "Embedded SQLite migration started"
SQLITE_MIGRATION_FINISHED = "Embedded SQLite migration finished"
sqlite_migration_observer: ContextVar[Callable[[bool], None] | None] = ContextVar(
    "sqlite_migration_observer", default=None
)
