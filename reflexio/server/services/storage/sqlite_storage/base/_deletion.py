"""SQLite retention-hook + chunked bulk-delete helpers.

Peeled verbatim from ``_base.py`` (Tier-1 storage decomposition). Composed into
``SQLiteStorage`` ahead of ``SQLiteStorageBase`` so the atomic
``_retention_perform_delete`` override wins over ``RetentionMixin``'s default.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from typing import Any

from reflexio.server.services.offline_tuner.evidence.open_world_policy import (
    PRODUCTION_OPEN_WORLD_POLICY,
)
from reflexio.server.services.offline_tuner.open_world_records import (
    OPEN_WORLD_EVIDENCE_OPTIMIZER_KIND,
)
from reflexio.server.services.storage.retention import (
    OPTIMIZATION_HISTORY_TABLES,
    RETENTION_CASCADES,
    RetentionTarget,
    optimization_graphs_for_budget,
)
from reflexio.server.services.storage.retention_mixin import (
    RETENTION_DELETE_CHUNK,
    chunked,
)

from .._base import SQLiteStorageBase

#: A successor in one of these states has been replaced or reclaimed, so its
#: publication record no longer describes a version anything serves.
_TOMBSTONE_PLAYBOOK_STATUSES = ("superseded", "merged", "expired")

#: Open-world job graphs the age pass may delete. Every hold is a reason the
#: graph is still READ, and each is checked inside the deleting transaction:
#:
#: * not terminal, a live lease, or mid-publication -- an attempt still owns it;
#: * an unconsumed publication claim -- a publisher may still commit through it;
#: * a deployment lifecycle published inside the evidence policy's historical
#:   window -- INV-2: ``incumbent_published_at`` reads it as the attribution
#:   bound, and answers ``None`` only once the scan cannot reach that far
#:   (``attempt_driver.resolve_incumbent_published_at``);
#: * a publication whose successor is still a non-tombstone playbook -- that
#:   version's provenance, and the predecessor projection its next publication
#:   copies from its lifecycle. Read from the publication result, which every
#:   publication writes (a lifecycle's provisional result names the same
#:   successor in the same transaction).
#:
#: The claim and result lookups name ``optimizer_kind`` so they use those
#: tables' ``(optimizer_kind, job_id)`` primary keys rather than scanning.
#:
#: Times come from the database clock, as the capacity pass reads them, never
#: from the caller's cutoff.
_RECLAIMABLE_OPEN_WORLD_JOBS_SQL = f"""
WITH clock(now) AS (SELECT CAST(strftime('%s', 'now') AS INTEGER))
SELECT jobs.job_id
FROM playbook_optimization_jobs AS jobs, clock
WHERE jobs.optimizer_kind = :optimizer_kind
  AND jobs.status IN ('completed', 'failed', 'skipped')
  AND jobs.updated_at < :older_than
  AND (jobs.lease_expires_at IS NULL OR jobs.lease_expires_at <= clock.now)
  AND (jobs.stage IS NULL OR jobs.stage <> 'publishing')
  AND NOT EXISTS (
      SELECT 1 FROM user_playbook_publication_claims AS claims
      WHERE claims.optimizer_kind = jobs.optimizer_kind
        AND claims.job_id = jobs.job_id AND claims.consumed = 0
  )
  AND NOT EXISTS (
      SELECT 1 FROM user_playbook_deployment_lifecycles AS lifecycles
      WHERE lifecycles.job_id = jobs.job_id
        AND lifecycles.published_at > clock.now - :attribution_window
  )
  AND NOT EXISTS (
      SELECT 1 FROM user_playbook_publication_results AS results
      JOIN user_playbooks AS successor
        ON successor.user_playbook_id = results.successor_user_playbook_id
      WHERE results.optimizer_kind = jobs.optimizer_kind
        AND results.job_id = jobs.job_id
        AND (successor.status IS NULL
             OR successor.status NOT IN {_TOMBSTONE_PLAYBOOK_STATUSES!r})
  )
ORDER BY jobs.updated_at, jobs.job_id
LIMIT :limit
"""

#: Day-keyed sweep records older than the cutoff day, except each playbook's
#: latest one while the playbook exists: the queue orders by a playbook's
#: last ``attempted_at``, so deleting it would make a long-tried playbook look
#: untried again. A deleted playbook's last record serves nothing.
_EXPIRED_SWEEP_PROGRESS_SQL = """
DELETE FROM open_world_sweep_progress
WHERE rowid IN (
    SELECT old.rowid FROM open_world_sweep_progress AS old
    WHERE old.progress_day < :cutoff_day
      AND (
          EXISTS (
              SELECT 1 FROM open_world_sweep_progress AS newer
              WHERE newer.user_playbook_id = old.user_playbook_id
                AND newer.progress_day > old.progress_day
          )
          OR NOT EXISTS (
              SELECT 1 FROM user_playbooks AS playbook
              WHERE playbook.user_playbook_id = old.user_playbook_id
          )
      )
    ORDER BY old.progress_day, old.user_playbook_id
    LIMIT :limit
)
"""


class SQLiteDeletionMixin:
    """Retention-hook impls + chunked bulk-delete helpers for SQLite storage."""

    # Type hints for instance attributes/methods provided by SQLiteStorageBase via MRO
    _lock: Any
    conn: sqlite3.Connection
    _fetchone: Any
    _fetchall: Any
    _has_sqlite_vec: bool
    commit_scope: Any

    # -- Retention hooks (see RetentionMixin) --

    @SQLiteStorageBase.handle_exceptions
    def _retention_table_exists(self, table_name: str) -> bool:
        row = self._fetchone(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        )
        return row is not None

    @SQLiteStorageBase.handle_exceptions
    def _retention_count_rows(self, target: RetentionTarget) -> int:
        row = self._fetchone(f"SELECT COUNT(*) as cnt FROM {target.table_name}")  # noqa: S608
        return int(row["cnt"]) if row else 0

    @SQLiteStorageBase.handle_exceptions
    def _retention_count_optimization_rows(self) -> int:
        terms = " + ".join(
            f"(SELECT COUNT(*) FROM {table})" for table in OPTIMIZATION_HISTORY_TABLES
        )
        row = self._fetchone(f"SELECT {terms} AS physical_rows")  # noqa: S608 - literal physical inventory.
        return int(row["physical_rows"])

    @SQLiteStorageBase.handle_exceptions
    def _retention_delete_optimization_rows(
        self, target: RetentionTarget, count: int
    ) -> int:
        # Interrupted GEPA jobs whose lease expired since migrate become
        # terminal first, so this pass can reclaim them without a reopen.
        self._retire_unfinished_gepa_jobs()  # type: ignore[reportAttributeAccessIssue]
        # BEGIN IMMEDIATE serializes selection, physical-row accounting and
        # root/cascade deletion with every other connection's writer.
        weight_sql = "1 + " + " + ".join(
            f"(SELECT COUNT(*) FROM {table} AS child WHERE child.job_id = jobs.job_id)"
            for table in OPTIMIZATION_HISTORY_TABLES[1:]
        )
        with self.commit_scope():
            rows = self.conn.execute(
                f"""SELECT jobs.job_id, {weight_sql} AS physical_rows
                    FROM playbook_optimization_jobs AS jobs
                    WHERE jobs.status IN ('completed', 'failed', 'skipped')
                      AND (jobs.lease_expires_at IS NULL
                           OR jobs.lease_expires_at <= CAST(strftime('%s', 'now') AS INTEGER))
                      AND (jobs.stage IS NULL OR jobs.stage <> 'publishing')
                      AND jobs.optimizer_kind <> 'offline_tuner_open_world'
                      AND NOT EXISTS (
                          SELECT 1 FROM user_playbook_publication_claims AS claims
                          WHERE claims.job_id = jobs.job_id AND claims.consumed = 0
                      )
                    ORDER BY jobs.created_at, jobs.job_id
                    LIMIT ?""",  # noqa: S608 - literal physical inventory, no caller SQL.
                (min(count, RETENTION_DELETE_CHUNK),),
            ).fetchall()
            # SQLite has no external open-world lifecycle/attribution evidence.
            job_ids, physical_rows = optimization_graphs_for_budget(
                [(int(row["job_id"]), int(row["physical_rows"])) for row in rows], count
            )
            if job_ids:
                keys = [(job_id,) for job_id in job_ids]
                self._retention_delete_dependencies(target, keys)
                self._retention_delete_target_rows(target, keys)
            return physical_rows

    @SQLiteStorageBase.handle_exceptions
    def _retention_gc_retired_optimization_jobs(
        self,
        *,
        older_than_epoch: int,
        stale_before_epoch: int,
        limit: int,
    ) -> int:
        """Delete aged, unreferenced open-world job graphs and sweep records.

        The local install's history retention: the capacity pass skips
        open-world jobs, so without this their graphs (job, evidence-bundle
        and decision artifacts, invocations, compactions, lifecycle,
        publication rows, events) are never reclaimed. Eligibility is
        ``_RECLAIMABLE_OPEN_WORLD_JOBS_SQL``; dependents go by foreign-key
        cascade, plus the three history tables that carry none.

        Unfinished jobs are never touched here, live lease or not: a stranded
        attempt is terminalized by the next freeze of its target, and only
        then ages out.

        Args:
            older_than_epoch (int): Terminal jobs last updated before this,
                and sweep records of earlier UTC days that a newer record of the
                same playbook supersedes, or whose playbook is gone, are
                eligible.
            stale_before_epoch (int): Unused; there is no staging to abandon.
            limit (int): Most job graphs, and most sweep records, per call.

        Returns:
            int: Job graphs plus sweep records deleted.
        """
        del stale_before_epoch
        cutoff_day = datetime.fromtimestamp(older_than_epoch, tz=UTC).date().isoformat()
        with self.commit_scope():
            job_ids = [
                int(row["job_id"])
                for row in self.conn.execute(
                    _RECLAIMABLE_OPEN_WORLD_JOBS_SQL,
                    {
                        "optimizer_kind": OPEN_WORLD_EVIDENCE_OPTIMIZER_KIND,
                        "older_than": older_than_epoch,
                        "attribution_window": int(
                            PRODUCTION_OPEN_WORLD_POLICY.historical_window_seconds
                        ),
                        "limit": limit,
                    },
                ).fetchall()
            ]
            self._delete_optimizer_rows_for_job_ids(job_ids)
            self._delete_in_chunks("playbook_optimization_jobs", "job_id", job_ids)
            # A kept sweep record keeps its outcome but stops naming a job
            # that no longer exists.
            self._clear_progress_job_ids(job_ids)
            progress = self.conn.execute(
                _EXPIRED_SWEEP_PROGRESS_SQL,
                {"cutoff_day": cutoff_day, "limit": limit},
            )
            return len(job_ids) + max(0, progress.rowcount)

    def _clear_progress_job_ids(self, job_ids: list[int]) -> None:
        for chunk in chunked(job_ids):
            placeholders = ",".join("?" for _ in chunk)
            self.conn.execute(
                "UPDATE open_world_sweep_progress SET job_id = NULL"  # noqa: S608
                f" WHERE job_id IN ({placeholders})",
                chunk,
            )

    @SQLiteStorageBase.handle_exceptions
    def _retention_select_oldest_keys(
        self,
        target: RetentionTarget,
        count: int,
        statuses: tuple[str, ...] | None = None,
        older_than_epoch: int | str | None = None,
    ) -> list[tuple[Any, ...]]:
        if statuses is not None and not statuses:
            return []
        id_sql = ", ".join(target.id_columns)
        predicates: list[str] = []
        params: list[Any] = []
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            predicates.append(f"status IN ({placeholders})")
            params.extend(statuses)
        if older_than_epoch is not None:
            predicates.append(f"{target.order_column} < ?")
            params.append(older_than_epoch)
        where_sql = f"WHERE {' AND '.join(predicates)} " if predicates else ""
        params.append(count)
        rows = self._fetchall(
            f"SELECT {id_sql} FROM {target.table_name} {where_sql}"  # noqa: S608
            f"ORDER BY {target.order_column} ASC, {id_sql} ASC LIMIT ?",
            tuple(params),
        )
        return [tuple(row[col] for col in target.id_columns) for row in rows]

    @SQLiteStorageBase.handle_exceptions
    def _retention_select_aged_keys(
        self,
        target: RetentionTarget,
        count: int,
        older_than: int | str,
        after: tuple[Any, Any] | None,
    ) -> list[tuple[Any, Any]]:
        order, (id_column,) = target.order_column, target.id_columns
        predicates = [f"{order} < ?"]
        params: list[Any] = [older_than]
        if after is not None:
            predicates.append(f"({order}, {id_column}) > (?, ?)")
            params.extend(after)
        params.append(count)
        rows = self._fetchall(
            f"SELECT {order}, {id_column} FROM {target.table_name} "  # noqa: S608
            f"WHERE {' AND '.join(predicates)} "
            f"ORDER BY {order} ASC, {id_column} ASC LIMIT ?",
            tuple(params),
        )
        return [(row[order], row[id_column]) for row in rows]

    @SQLiteStorageBase.handle_exceptions
    def _retention_fetch_rows(
        self,
        table_name: str,
        column: str,
        values: list[Any],
        columns: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        if not values or not self._retention_table_exists(table_name):
            return []
        # A local file: the whole row comes off the page whatever the projection,
        # so `*` costs nothing here. The derived `embedding` is dropped below.
        select_sql = f"DISTINCT {', '.join(columns)}" if columns else "*"
        rows = self._select_in_chunks(
            f"SELECT {select_sql} FROM {table_name} "  # noqa: S608
            f"WHERE {column} IN ({{placeholders}})",
            values,
        )
        archived = [dict(row) for row in rows]
        for row in archived:
            row.pop("embedding", None)
        return archived

    @SQLiteStorageBase.handle_exceptions
    def _retention_delete_archived_rows(
        self,
        target: RetentionTarget,
        rows: list[dict[str, Any]],
        older_than: int | str,
    ) -> int:
        (id_column,) = target.id_columns
        guards = "".join(
            f" AND NOT EXISTS (SELECT 1 FROM {cascade.table_name} AS c "
            f"WHERE c.{cascade.fk_column} = {target.table_name}.{id_column})"
            for cascade in RETENTION_CASCADES.get(target.name, ())
        )
        deleted: list[tuple[Any, ...]] = []
        with self._lock:
            try:
                for row in rows:
                    # `IS` matches NULL to NULL; every archived column must still
                    # hold its archived value, so an upsert mid-archive keeps
                    # the row.
                    same = " AND ".join(f"{column} IS ?" for column in row)
                    cursor = self.conn.execute(
                        f"DELETE FROM {target.table_name} "  # noqa: S608
                        f"WHERE {id_column} = ? AND {target.order_column} < ? "
                        f"AND {same}{guards}",
                        (row[id_column], older_than, *row.values()),
                    )
                    if cursor.rowcount:
                        deleted.append((row[id_column],))
                if deleted and not RETENTION_CASCADES.get(target.name):
                    # Index rows only (FTS/vec); a target with cascades deleted
                    # nothing that has dependents.
                    self._retention_delete_dependencies(target, deleted)
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
        return len(deleted)

    @SQLiteStorageBase.handle_exceptions
    def _retention_perform_delete(
        self, target: RetentionTarget, keys: list[tuple[Any, ...]]
    ) -> None:
        # Wrap dependency + target deletes in a single critical section so
        # concurrent writers see either both or neither.
        with self._lock:
            try:
                self._retention_delete_dependencies(target, keys)
                self._retention_delete_target_rows(target, keys)
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

    def _retention_delete_dependencies(
        self, target: RetentionTarget, keys: list[tuple[Any, ...]]
    ) -> None:
        ids = [key[0] for key in keys]
        target_name = target.name
        if target_name == "requests":
            self._delete_interactions_for_request_ids([str(v) for v in ids])
        elif target_name == "interactions":
            self._delete_interaction_search_rows([int(v) for v in ids])
        elif target_name == "profiles":
            self._delete_profile_search_rows([str(v) for v in ids])
        elif target_name == "user_playbooks":
            self._delete_source_windows_for_user_playbook_ids([int(v) for v in ids])
            self._delete_playbook_search_rows(
                "user", [int(v) for v in ids], commit=False
            )
        elif target_name == "agent_playbooks":
            self._delete_source_windows_for_agent_playbook_ids([int(v) for v in ids])
            self._delete_playbook_search_rows(
                "agent", [int(v) for v in ids], commit=False
            )
        elif target.table_name == "playbook_optimization_jobs":
            self._delete_optimizer_rows_for_job_ids([int(v) for v in ids])

    def _retention_delete_target_rows(
        self, target: RetentionTarget, keys: list[tuple[Any, ...]]
    ) -> None:
        if len(target.id_columns) == 1:
            self._delete_in_chunks(
                target.table_name,
                target.id_columns[0],
                [key[0] for key in keys],
            )
            return
        # Composite-key delete: chunk by row to bound parameter count.
        params_per_key = len(target.id_columns)
        rows_per_chunk = max(1, RETENTION_DELETE_CHUNK // params_per_key)
        for chunk in chunked(keys, rows_per_chunk):
            where = " OR ".join(
                "("
                + " AND ".join(f"{column} = ?" for column in target.id_columns)
                + ")"
                for _ in chunk
            )
            params = [value for key in chunk for value in key]
            self.conn.execute(
                f"DELETE FROM {target.table_name} WHERE {where}",  # noqa: S608
                params,
            )

    # -- Chunked-delete primitives shared by the cascade helpers --

    def _delete_in_chunks(
        self, table_name: str, column_name: str, values: list[Any]
    ) -> None:
        """Chunked ``DELETE FROM table WHERE col IN (...)``.

        Chunking keeps parameter count under ``SQLITE_MAX_VARIABLE_NUMBER``
        on older sqlite builds (default 999) and avoids degenerate plans
        on very large IN lists.
        """
        if not values:
            return
        for chunk in chunked(values):
            placeholders = ",".join("?" for _ in chunk)
            self.conn.execute(
                f"DELETE FROM {table_name} WHERE {column_name} IN ({placeholders})",  # noqa: S608
                chunk,
            )

    def _select_in_chunks(self, sql_template: str, values: list[Any]) -> list[Any]:
        """Run ``sql_template`` (containing ``{placeholders}``) over chunks of
        ``values`` and aggregate the result rows."""
        results: list[Any] = []
        for chunk in chunked(values):
            placeholders = ",".join("?" for _ in chunk)
            stmt = sql_template.format(placeholders=placeholders)
            results.extend(self.conn.execute(stmt, chunk).fetchall())
        return results

    def _delete_interactions_for_request_ids(self, request_ids: list[str]) -> None:
        if not request_ids:
            return
        rows = self._select_in_chunks(
            "SELECT interaction_id FROM interactions WHERE request_id IN ({placeholders})",
            request_ids,
        )
        self._delete_interaction_search_rows(
            [int(row["interaction_id"]) for row in rows]
        )
        self._delete_in_chunks("interactions", "request_id", request_ids)

    def _delete_interaction_search_rows(self, interaction_ids: list[int]) -> None:
        """Remove fts + vec index rows for the given interaction IDs.

        Non-committing: participates in the caller's transaction.  Only called
        from inside the retention atomic block (_retention_perform_delete).
        """
        if not interaction_ids:
            return
        self._delete_in_chunks("interactions_fts", "rowid", interaction_ids)
        if self._has_sqlite_vec:
            self._delete_in_chunks("interactions_vec", "rowid", interaction_ids)

    def _delete_profile_search_rows(self, profile_ids: list[str]) -> None:
        """Remove fts + vec index rows for the given profile IDs.

        Non-committing: participates in the caller's transaction.  Only called
        from inside the retention atomic block (_retention_perform_delete).
        profiles_fts is keyed by profile_id (TEXT); profiles_vec by rowid (INT).
        """
        if not profile_ids:
            return
        self._delete_in_chunks("profiles_fts", "profile_id", profile_ids)
        if self._has_sqlite_vec:
            rows = self._select_in_chunks(
                "SELECT rowid FROM profiles WHERE profile_id IN ({placeholders})",
                profile_ids,
            )
            rowids = [row["rowid"] for row in rows]
            if rowids:
                self._delete_in_chunks("profiles_vec", "rowid", rowids)

    def _delete_playbook_search_rows(
        self, kind: str, ids: list[int], *, commit: bool = True
    ) -> None:
        """Remove fts + vec index rows for the given playbook IDs.

        Args:
            kind: ``"user"`` or ``"agent"``.
            ids: Playbook row IDs to remove from the search indexes.
            commit: When ``True`` (default) commits after the deletes so the
                after-commit callers in ``_playbook.py`` get a clean, durable
                cleanup.  Pass ``commit=False`` from inside the retention atomic
                block so the deletes participate in the single block-level commit
                (``_retention_perform_delete``).

        Note: callers may already hold ``self._lock`` when calling this (the
        ``commit=False`` retention/atomic-delete call sites do). The internal
        ``with self._lock:`` re-acquire is safe ONLY because ``self._lock`` is a
        reentrant ``threading.RLock``; a non-reentrant lock would deadlock here.
        """
        if not ids:
            return
        with self._lock:
            self._delete_in_chunks(f"{kind}_playbooks_fts", "rowid", ids)
            if self._has_sqlite_vec:
                self._delete_in_chunks(f"{kind}_playbooks_vec", "rowid", ids)
            if commit:
                self.conn.commit()

    def _delete_source_windows_for_agent_playbook_ids(
        self, agent_playbook_ids: list[int]
    ) -> None:
        self._delete_in_chunks(
            "agent_playbook_source_user_playbooks",
            "agent_playbook_id",
            agent_playbook_ids,
        )

    def _delete_source_windows_for_user_playbook_ids(
        self, user_playbook_ids: list[int]
    ) -> None:
        self._delete_in_chunks(
            "agent_playbook_source_user_playbooks",
            "user_playbook_id",
            user_playbook_ids,
        )

    def _delete_optimizer_rows_for_job_ids(self, job_ids: list[int]) -> None:
        if not job_ids:
            return
        for table in (
            "playbook_optimization_evaluations",
            "playbook_optimization_events",
            "playbook_optimization_candidates",
        ):
            self._delete_in_chunks(table, "job_id", job_ids)
