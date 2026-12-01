"""Local open-world history retention on real SQLite.

``SQLiteStorage._retention_gc_retired_optimization_jobs`` deletes terminal
open-world job graphs older than the cutoff, and day-keyed sweep records of
earlier days, unless something still reads the graph. Each hold has a test
that ages the graph past the cutoff and shows it survives; the published graph
is built by the real local attempt path, so the rows retention must remove are
the rows that path writes.

All data is synthetic.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from reflexio.server.services.local_offline_tuner import runner
from reflexio.server.services.offline_tuner.evidence.open_world_policy import (
    PRODUCTION_OPEN_WORLD_POLICY,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from tests.server.services.local_offline_tuner.support import (
    fake_dispatch,
    host_cli,
    idle_clock,
    local_context,
    refuse_network,
    seed_served_playbook,
)

DAY = 24 * 60 * 60
#: Every graph this file builds is aged past this cutoff unless a test says so.
WINDOW = 30 * DAY

#: Every table a published open-world attempt writes rows to, keyed by job.
JOB_GRAPH_TABLES = (
    "playbook_optimization_artifacts",
    "offline_tuner_open_world_invocations",
    "offline_tuner_open_world_attempt_context",
    "offline_tuner_session_compactions",
    "case_exposure_uses",
    "user_playbook_deployment_lifecycles",
    "user_playbook_publication_results",
    "user_playbook_publication_claims",
    "user_playbook_publication_staging",
    "playbook_optimization_events",
    "playbook_optimization_candidates",
    "playbook_optimization_evaluations",
)


@pytest.fixture
def storage(tmp_path: Path) -> Any:
    store = SQLiteStorage(
        org_id=f"retention-{uuid4().hex}", db_path=str(tmp_path / "reflexio.db")
    )
    yield store
    store.conn.close()


@pytest.fixture
def published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A local org whose one playbook the tuner published, through a host CLI."""
    model = host_cli(monkeypatch, tmp_path, "claude-code")
    refuse_network(monkeypatch)
    context = local_context(
        tmp_path, monkeypatch, f"retention-{uuid4().hex}", generation_model=model
    )
    seed_served_playbook(context.storage)
    fake_dispatch(monkeypatch, model=model, provider="local-cli", now=0)
    tick = runner.run_local_offline_tuner_once(context, clock=idle_clock)
    assert tick.outcome == "published", tick
    yield context.storage, tick.job_id
    context.storage.conn.close()


def _now() -> int:
    return int(time.time())


def _gc(storage: Any, *, older_than: int | None = None, limit: int = 1000) -> int:
    return storage.gc_retired_optimization_jobs(
        older_than_epoch=_now() - WINDOW if older_than is None else older_than,
        stale_before_epoch=_now() - 300,
        limit=limit,
    )


def _job(
    storage: Any,
    *,
    status: str = "failed",
    age: int = WINDOW + DAY,
    stage: str | None = "failed",
    lease_expires_at: int | None = None,
    optimizer_kind: str = "offline_tuner_open_world",
) -> int:
    stamp = _now() - age
    with storage.commit_scope():
        cursor = storage.conn.execute(
            "INSERT INTO playbook_optimization_jobs (optimizer_kind, target_kind,"
            " target_id, status, stage, lease_owner, lease_expires_at, created_at,"
            " updated_at) VALUES (?, 'user_playbook', 1, ?, ?, ?, ?, ?, ?)",
            (
                optimizer_kind,
                status,
                stage,
                None if lease_expires_at is None else "worker",
                lease_expires_at,
                stamp,
                stamp,
            ),
        )
        job_id = int(cursor.lastrowid)
        storage.conn.execute(
            "INSERT INTO playbook_optimization_events (job_id, event_type,"
            " created_at) VALUES (?, 'synthetic', ?)",
            (job_id, stamp),
        )
    return job_id


def _jobs(storage: Any) -> set[int]:
    return {
        int(row["job_id"])
        for row in storage.conn.execute("SELECT job_id FROM playbook_optimization_jobs")
    }


def _graph_rows(storage: Any, job_id: int) -> dict[str, int]:
    return {
        table: int(
            storage.conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE job_id = ?",  # noqa: S608
                (job_id,),
            ).fetchone()[0]
        )
        for table in JOB_GRAPH_TABLES
    }


def _age_graph(storage: Any, job_id: int, *, published_age: int) -> None:
    """Age a job past the cutoff and its lifecycle by ``published_age``."""
    stamp = _now() - WINDOW - DAY
    published_at = _now() - published_age
    with storage.commit_scope():
        storage.conn.execute(
            "UPDATE playbook_optimization_jobs SET updated_at = ? WHERE job_id = ?",
            (stamp, job_id),
        )
        storage.conn.execute(
            "UPDATE user_playbook_deployment_lifecycles SET published_at = ?,"
            " observation_deadline = ? + 1209600, terminal_at = ? WHERE job_id = ?",
            (published_at, published_at, published_at, job_id),
        )


def _supersede_successor(storage: Any, job_id: int) -> None:
    with storage.commit_scope():
        storage.conn.execute(
            "UPDATE user_playbooks SET status = 'superseded' WHERE user_playbook_id"
            " = (SELECT successor_id FROM user_playbook_deployment_lifecycles"
            " WHERE job_id = ?)",
            (job_id,),
        )


def test_an_aged_graph_whose_successor_was_replaced_is_deleted_whole(
    published: Any,
) -> None:
    storage, job_id = published
    before = _graph_rows(storage, job_id)
    assert before["user_playbook_deployment_lifecycles"] == 1
    assert before["playbook_optimization_artifacts"] > 0
    assert before["offline_tuner_open_world_invocations"] > 0
    _age_graph(
        storage,
        job_id,
        published_age=PRODUCTION_OPEN_WORLD_POLICY.historical_window_seconds + DAY,
    )
    _supersede_successor(storage, job_id)

    assert _gc(storage) == 1

    assert job_id not in _jobs(storage)
    assert set(_graph_rows(storage, job_id).values()) == {0}


def test_the_live_successors_provenance_is_kept(published: Any) -> None:
    storage, job_id = published
    _age_graph(
        storage,
        job_id,
        published_age=PRODUCTION_OPEN_WORLD_POLICY.historical_window_seconds + DAY,
    )

    assert _gc(storage) == 0

    assert job_id in _jobs(storage)
    assert _graph_rows(storage, job_id)["user_playbook_deployment_lifecycles"] == 1


def test_a_lifecycle_inside_the_attribution_window_is_kept(published: Any) -> None:
    storage, job_id = published
    # The successor is gone, but INV-2 still reads this lifecycle's
    # published_at as the evidence attribution bound.
    _age_graph(
        storage,
        job_id,
        published_age=PRODUCTION_OPEN_WORLD_POLICY.historical_window_seconds - DAY,
    )
    _supersede_successor(storage, job_id)

    assert _gc(storage) == 0
    assert job_id in _jobs(storage)


def test_a_running_attempt_is_never_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = host_cli(monkeypatch, tmp_path, "codex")
    refuse_network(monkeypatch)
    context = local_context(
        tmp_path, monkeypatch, f"retention-{uuid4().hex}", generation_model=model
    )
    try:
        seed_served_playbook(context.storage)
        start = runner.begin_local_playbook_attempt(context)
        assert start.attempt is not None
        job_id = start.attempt.job_id
        storage = context.storage
        with storage.commit_scope():
            storage.conn.execute(
                "UPDATE playbook_optimization_jobs SET updated_at = ? WHERE job_id = ?",
                (_now() - WINDOW - DAY, job_id),
            )

        # Leased, and then with the lease lapsed: unfinished either way.
        assert _gc(storage) == 0
        with storage.commit_scope():
            storage.conn.execute(
                "UPDATE playbook_optimization_jobs SET lease_expires_at = ?"
                " WHERE job_id = ?",
                (_now() - DAY, job_id),
            )
        assert _gc(storage) == 0
        assert job_id in _jobs(storage)
    finally:
        context.storage.conn.close()


def test_an_aged_failed_attempt_is_deleted_and_a_recent_one_kept(
    storage: Any,
) -> None:
    aged = _job(storage)
    recent = _job(storage, age=WINDOW - DAY)

    assert _gc(storage) == 1

    assert _jobs(storage) == {recent}
    assert _graph_rows(storage, aged)["playbook_optimization_events"] == 0
    assert _graph_rows(storage, recent)["playbook_optimization_events"] == 1


@pytest.mark.parametrize(
    "hold",
    ["live_lease", "publishing", "unconsumed_claim", "unfinished", "other_optimizer"],
)
def test_each_hold_keeps_an_aged_terminal_graph(storage: Any, hold: str) -> None:
    job_id = _job(
        storage,
        status="running" if hold == "unfinished" else "completed",
        stage="publishing" if hold == "publishing" else "applied",
        lease_expires_at=_now() + 300 if hold == "live_lease" else None,
        optimizer_kind="gepa"
        if hold == "other_optimizer"
        else ("offline_tuner_open_world"),
    )
    if hold == "unconsumed_claim":
        with storage.commit_scope():
            storage.conn.execute(
                "INSERT INTO user_playbook_publication_claims (optimizer_kind,"
                " job_id, owner, publication_fence, worker_fence, consumed,"
                " updated_at) VALUES ('offline_tuner_open_world', ?, 'worker',"
                " 1, 1, 0, ?)",
                (job_id, _now()),
            )

    assert _gc(storage) == 0
    assert job_id in _jobs(storage)


def test_each_call_is_bounded_by_its_limit(storage: Any) -> None:
    oldest = _job(storage, age=WINDOW + 3 * DAY)
    _job(storage, age=WINDOW + 2 * DAY)

    assert _gc(storage, limit=1) == 1
    assert oldest not in _jobs(storage)
    assert len(_jobs(storage)) == 1


def test_old_sweep_records_go_but_each_playbooks_latest_stays(storage: Any) -> None:
    today = time.strftime("%Y-%m-%d", time.gmtime(_now()))
    cutoff = _now() - WINDOW
    before = time.strftime("%Y-%m-%d", time.gmtime(cutoff - DAY))
    on_cutoff = time.strftime("%Y-%m-%d", time.gmtime(cutoff))
    rows = (
        (1, before),  # superseded by playbook 1's newer record: deleted
        (1, today),
        (2, before),  # playbook 2's latest: the queue's fairness reads it
        (3, on_cutoff),
        (4, before),  # latest, but playbook 4 was deleted: deleted
    )
    with storage.commit_scope():
        for playbook_id, day in rows:
            storage.conn.execute(
                "INSERT INTO open_world_sweep_progress (user_playbook_id,"
                " progress_day, outcome, attempted_at) VALUES (?, ?, 'published', 0)",
                (playbook_id, day),
            )

    with storage.commit_scope():
        for playbook_id in (1, 2, 3):
            storage.conn.execute(
                "INSERT INTO user_playbooks (user_playbook_id, user_id,"
                " playbook_name, agent_version, request_id, content, created_at)"
                " VALUES (?, 'owner', 'p', 'v1', 'r', 'c', 0)",
                (playbook_id,),
            )

    assert _gc(storage, older_than=cutoff) == 2

    remaining = {
        (row["user_playbook_id"], row["progress_day"])
        for row in storage.conn.execute(
            "SELECT user_playbook_id, progress_day FROM open_world_sweep_progress"
        )
    }
    assert remaining == {(1, today), (2, before), (3, on_cutoff)}


def test_a_kept_sweep_record_stops_naming_a_deleted_job(storage: Any) -> None:
    job_id = _job(storage)
    today = time.strftime("%Y-%m-%d", time.gmtime(_now()))
    with storage.commit_scope():
        storage.conn.execute(
            "INSERT INTO open_world_sweep_progress (user_playbook_id, progress_day,"
            " outcome, job_id, attempted_at) VALUES (1, ?, 'attempt_error', ?, 0)",
            (today, job_id),
        )

    assert _gc(storage) == 1

    (row,) = storage.conn.execute(
        "SELECT outcome, job_id FROM open_world_sweep_progress"
    ).fetchall()
    assert (row["outcome"], row["job_id"]) == ("attempt_error", None)


@pytest.mark.parametrize(
    "table",
    [
        "user_playbook_publication_claims",
        "user_playbook_publication_staging",
        "user_playbook_publication_results",
    ],
)
def test_the_job_graph_cascade_seeks_each_publication_table_by_job(
    storage: Any, table: str
) -> None:
    # The lookup SQLite runs for ON DELETE CASCADE from a deleted job.
    plan = storage.conn.execute(
        f"EXPLAIN QUERY PLAN SELECT 1 FROM {table} WHERE job_id = ?",  # noqa: S608
        (1,),
    ).fetchall()

    details = " ".join(str(row[-1]) for row in plan)
    assert "USING" in details and "INDEX" in details, details
    assert "SCAN" not in details, details
