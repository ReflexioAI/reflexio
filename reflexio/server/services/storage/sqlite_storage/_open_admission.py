"""Process descriptor admission for opening a file-backed SQLite store."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Condition

from reflexio.server.operation_limiter import available_file_descriptors
from reflexio.server.services.storage.error import ReadinessUnavailableError

# One database file and the WAL and SHM companions.
SQLITE_WAL_FILE_COUNT = 3
_room = Condition()
_opening = 0
_release_idle_holders: Callable[[], None] | None = None


def register_idle_sqlite_release(release: Callable[[], None]) -> None:
    """Allow the process cache to release idle stores when the opener needs room."""
    global _release_idle_holders  # noqa: PLW0603 - one process cache owner
    _release_idle_holders = release


@contextmanager
def sqlite_open_admission(db_path: str) -> Iterator[None]:
    """Hold descriptor room through database initialization and WAL setup."""
    global _opening  # noqa: PLW0603 - reservations protected by the condition
    if db_path == ":memory:":
        yield
        return

    from reflexio.server import search_runtime

    with _room:
        while True:
            free = available_file_descriptors()
            if (
                not isinstance(free, int)
                or free // SQLITE_WAL_FILE_COUNT - _opening > 2
            ):
                break
            if _opening == 0:
                if _release_idle_holders is not None:
                    _release_idle_holders()
                free = available_file_descriptors()
                if isinstance(free, int) and free < SQLITE_WAL_FILE_COUNT:
                    raise ReadinessUnavailableError(
                        "SQLite file open requires more process file descriptors"
                    )
                break
            _room.wait(timeout=search_runtime.remaining(0.1))
        _opening += 1
    try:
        search_runtime.checkpoint()
        yield
    finally:
        with _room:
            _opening -= 1
            _room.notify_all()
