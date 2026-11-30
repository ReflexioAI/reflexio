"""SQLite durable reads behind the local tuner's no-overlap check and status."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from reflexio.models.api_schema.domain.entities import PlaybookOptimizationJob
from reflexio.server.services.offline_tuner.open_world_records import (
    OPEN_WORLD_EVIDENCE_OPTIMIZER_KIND,
    InFlightAttemptRow,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage

_NOW = 1_800_000_000


@pytest.fixture
def storage(tmp_path: Path) -> Iterator[SQLiteStorage]:
    store = SQLiteStorage(org_id="status-reads", db_path=str(tmp_path / "s.db"))
    try:
        yield store
    finally:
        store.conn.close()


def _job(
    storage: SQLiteStorage,
    *,
    target_id: int,
    created_at: int,
    status: str = "running",
    lease_expires_at: int | None = _NOW + 60,
    optimizer_kind: str = OPEN_WORLD_EVIDENCE_OPTIMIZER_KIND,
) -> int:
    job = storage.create_playbook_optimization_job(
        PlaybookOptimizationJob(
            optimizer_kind=optimizer_kind,  # type: ignore[arg-type]
            target_kind="user_playbook",
            target_id=target_id,
            status=status,  # type: ignore[arg-type]
            attempt_key=f"attempt-{target_id}-{created_at}",
            lease_owner=None if lease_expires_at is None else "owner",
            lease_expires_at=lease_expires_at,
            created_at=created_at,
            updated_at=created_at,
        )
    )
    return job.job_id


def test_nothing_is_in_flight_on_an_empty_store(storage: SQLiteStorage) -> None:
    assert storage.load_in_flight_open_world_attempt(now=_NOW) is None


def test_the_newest_live_leased_attempt_is_in_flight(storage: SQLiteStorage) -> None:
    _job(storage, target_id=1, created_at=_NOW - 20)
    newest = _job(storage, target_id=2, created_at=_NOW - 10)

    assert storage.load_in_flight_open_world_attempt(now=_NOW) == InFlightAttemptRow(
        job_id=newest, user_playbook_id=2, started_at=_NOW - 10
    )


@pytest.mark.parametrize(
    ("status", "lease_expires_at", "optimizer_kind"),
    [
        ("completed", _NOW + 60, OPEN_WORLD_EVIDENCE_OPTIMIZER_KIND),
        ("failed", _NOW + 60, OPEN_WORLD_EVIDENCE_OPTIMIZER_KIND),
        ("running", _NOW, OPEN_WORLD_EVIDENCE_OPTIMIZER_KIND),
        ("running", None, OPEN_WORLD_EVIDENCE_OPTIMIZER_KIND),
        ("running", _NOW + 60, "gepa"),
    ],
)
def test_a_terminal_unleased_expired_or_foreign_job_is_not_in_flight(
    storage: SQLiteStorage,
    status: str,
    lease_expires_at: int | None,
    optimizer_kind: str,
) -> None:
    _job(
        storage,
        target_id=3,
        created_at=_NOW - 5,
        status=status,
        lease_expires_at=lease_expires_at,
        optimizer_kind=optimizer_kind,
    )

    assert storage.load_in_flight_open_world_attempt(now=_NOW) is None


def test_recent_progress_is_newest_first_and_bounded(storage: SQLiteStorage) -> None:
    clock = iter([_NOW - 30, _NOW - 10, _NOW - 20, _NOW - 5])
    storage._sweep_progress_clock = lambda: next(clock)  # type: ignore[method-assign]  # noqa: SLF001
    storage.record_open_world_sweep_progress(
        user_playbook_id=1, outcome="published", job_id=7
    )
    storage.record_open_world_sweep_progress(
        user_playbook_id=2, outcome="ineligible_no_evidence", job_id=None
    )
    storage.record_open_world_sweep_progress(
        user_playbook_id=3, outcome="attempt_frozen", job_id=9
    )

    recent = storage.list_open_world_sweep_progress(limit=2)

    assert [(r.user_playbook_id, r.outcome, r.job_id) for r in recent] == [
        (2, "ineligible_no_evidence", None),
        (3, "attempt_frozen", 9),
    ]
    assert storage.list_open_world_sweep_progress(limit=0)[0].user_playbook_id == 2

    # A second record the same day replaces the row rather than adding one.
    storage.record_open_world_sweep_progress(
        user_playbook_id=1, outcome="rate_limited", job_id=None
    )
    rows = storage.list_open_world_sweep_progress(limit=10)
    assert [r.user_playbook_id for r in rows] == [1, 2, 3]
    assert rows[0].job_id == 7
