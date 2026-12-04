# ruff: noqa: S608 -- SQL identifiers are resolved from a fixed backend table registry.
"""Durable, arrival-ordered extraction state shared by SQL storage backends.

The backend supplies only a transaction-bound SQL adapter. Scheduling, window
selection and fencing live here so SQLite and PostgreSQL obey the same rules.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, cast

from reflexio.models.api_schema.domain import Interaction, Request
from reflexio.server.services.storage.storage_base._user_work_position import (
    UserWorkPosition,
)
from reflexio.server.services.storage.storage_base.agent_run._models import (
    AgentRunRecord,
    AgentRunStatus,
    PendingToolCallRecord,
)
from reflexio.server.work_scope import current_project_id

Kind = Literal["profile", "playbook"]
KINDS: tuple[Kind, ...] = ("profile", "playbook")
USER_WORK_CLAIM_PROTOCOL_SETTING = "reflexio.learning_work_protocol"
USER_WORK_CLAIM_PROTOCOL = "v1"

# SQL transport page, not a supported source-count ceiling or timing policy.
# Fits SQLite's historical 999-variable floor with the two scope parameters.
_OWNER_PROOF_PAGE_SIZE = 500

# A window whose failure reaches this many recorded attempts is parked
# (``retry_at=inf``) instead of re-armed. Backoff reaches its 300 s cap at
# attempt 10 (the worker's paging threshold), so a cursor parks after roughly
# 18 minutes of consecutive failures: long enough to ride out a transient
# provider incident, short enough that a deterministic failure stops spending.
MAX_EXTRACTION_WINDOW_ATTEMPTS = 12
# ``last_error`` of a cursor parked by the ceiling: this prefix, then the
# ``<ExceptionClass>@<locator>`` of the failure that parked it. Messages are
# never stored. The prefix is what operator re-arm and status reads key on.
RETRY_EXHAUSTED_PREFIX = "retry_exhausted:"
# ``last_error`` of a cursor waiting out a provider outage without being
# charged (``retry_extraction(..., wait_seconds=...)``), then the failure's
# ``<ExceptionClass>@<locator>``.
PROVIDER_WAIT_PREFIX = "provider_wait:"
# A write-ahead debit, not a separate retry counter or configuration choice.
_WINDOW_COMPUTE_ADMITTED = "interrupted_compute"
# The only hold the worker closes instead of parking: a window the input
# budget can never fit (``skip_extraction_window``). Every other hold parks.
SKIPPABLE_HOLDS = frozenset({"input_budget_exceeded"})
# Matches a skipped window's ``effects`` text on every backend: ``json.dumps``
# and PostgreSQL's ``jsonb`` text both render a key as ``"key": "value"``.
# Only compact (``effects_done=1``) effects are matched: a pending write plan
# can carry arbitrary nested keys, a delivered or skipped summary cannot.
SKIP_EFFECTS_PATTERN = '%"skip_reason": "%'
# A policy mismatch parks as a configuration error, held directly or by the
# retry ceiling; ``reset_legacy_extraction_policy`` applies to no other hold.
LEGACY_POLICY_HOLDS = frozenset(
    {
        "input_budget_configuration_error",
        f"{RETRY_EXHAUSTED_PREFIX}input_budget_configuration_error",
    }
)


def is_retry_exhausted(last_error: Any) -> bool:
    """Whether a cursor's ``last_error`` marks a park by the attempt ceiling."""
    return isinstance(last_error, str) and last_error.startswith(RETRY_EXHAUSTED_PREFIX)


def _validate_frozen_profile_checkpoint(
    previous_checkpoint: dict[str, Any], checkpoint: dict[str, Any]
) -> None:
    """Host decisions are append-only, like the physical attempt receipts."""
    for field in (
        "profile_package_candidates",
        "profile_dedup_inputs",
        "profile_dedup_decision",
        "profile_package_plan",
        "profile_package_plan_digest",
    ):
        if (
            field in previous_checkpoint
            and checkpoint.get(field) != previous_checkpoint[field]
        ):
            raise OverflowCheckpointConflictError(
                "Frozen profile decision is immutable"
            )
    if any(
        checkpoint.get("historical_profiles", {}).get(key) != value
        for key, value in previous_checkpoint.get("historical_profiles", {}).items()
    ):
        raise OverflowCheckpointConflictError("Historical profile witness is immutable")


class StreamSQL(Protocol):
    """Parameterised queries; identifiers are resolved by the backend."""

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]: ...
    def user_work_claim_protocol(self) -> AbstractContextManager[None]: ...
    def learning_transition_write_protocol(self) -> AbstractContextManager[None]: ...
    def table(self, name: str) -> str: ...
    def publication_order(self) -> str: ...
    def resume_json_predicates(self) -> tuple[str, str]: ...
    def now(self) -> float: ...
    def lock(self, *, skip_locked: bool = False) -> str: ...
    def validation_lock(self, *, alias: Literal["d"] | None = None) -> str: ...
    def try_pending_tool_group(self, record: PendingToolCallRecord) -> bool: ...
    def eligible(self, kind: Kind) -> str: ...
    def project_filter(self, alias: Literal["r", "i", "q"] = "r") -> str: ...
    def publication_binding_columns(self) -> str: ...
    def transition_run_witness_columns(self) -> str: ...
    def transition_admission_clock_missing(self) -> str: ...
    def transition_admission_clock_numeric(self) -> str: ...
    def transition_admission_input_stats(self) -> str: ...
    def transition_coverage_batch_limit(self) -> int: ...
    def transition_inventory_snapshot(self) -> tuple[object, ...] | None: ...

    def transition_window_history_format(self) -> tuple[str, str]: ...
    def transition_window_history_request_match(self, request_sql: str) -> str: ...
    def transition_window_history_no_billing(self) -> str: ...
    def transition_window_billing_descriptor_valid(self) -> str: ...
    def transition_window_history_publication_receipt(self) -> str: ...
    def transition_window_history_parent_idle(self) -> str: ...
    def transition_project_scope(self, source: str) -> tuple[str, str]: ...
    def transition_unbound_project(self) -> str: ...
    def lock_learning_policy_authority(self, *, exclusive: bool) -> None: ...
    def read_learning_policy_authority(self) -> dict[str, Any] | None: ...
    def write_learning_policy_authority(
        self, payload: str, *, missing: bool
    ) -> None: ...
    def learning_transition_project(self, project_id: str | None = None) -> str: ...
    def extraction_project_scope(
        self, project_id: str
    ) -> AbstractContextManager[None]: ...
    def lock_learning_transition(self, key: str) -> None: ...
    def insert_learning_transition(
        self, key: str, project: str, payload: str
    ) -> None: ...
    def transition_json_scalar(self, field: str) -> str: ...
    def erasure_run_columns(self) -> str: ...
    def expiry_question_columns(self) -> str: ...
    def input_lock(self) -> str: ...
    def interaction_input_lock(self) -> str: ...
    def admission_value(self, field: str) -> str: ...
    def source_interaction(self, row: dict[str, Any]) -> Interaction: ...
    def source_witness_bytes(
        self, row: dict[str, Any], *, request_override: Request | None = None
    ) -> bytes: ...


def decoded(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _run_revision_time(value: Any) -> datetime | None:
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if stamp is not None and stamp.tzinfo is None:
        return stamp.replace(tzinfo=UTC)
    return stamp


def source_request_row(row: dict[str, Any]) -> dict[str, Any]:
    """Recover request converter input from a locked request/interaction join."""
    return {
        "request_id": row["request_id"],
        "user_id": row["user_id"],
        **{
            field: row[f"request_{field}"]
            for field in (
                "created_at",
                "source",
                "agent_version",
                "session_id",
                "evaluation_only",
                "retrieval_experiment_id",
                "retrieval_experiment_arm",
            )
        },
    }


@dataclass(frozen=True)
class CoverageSnapshot:
    """Inputs to reporting; remote backends can load them in one statement."""

    admission: dict[str, Any] | None
    surviving: int | None
    cursors: list[dict[str, Any]]
    now: float | None
    lease_until: float | None
    # Set by the portable snapshot so a skip is reported only when the request
    # still has an input in the skipped window; None keeps the range check.
    request_id: str | None = None


@dataclass(frozen=True)
class Window:
    window_id: str
    user_id: str
    kind: Kind
    project_id: str
    predecessor: int
    end_seq: int
    manifest: list[dict[str, Any]]
    policy: dict[str, Any]
    force: bool
    skip_aggregation: bool
    outcome: dict[str, Any] | None = None
    invalidated: bool = False
    # Logical attempts recorded on the cursor at selection. Compatibility
    # compute is debited before dispatch; failures without such admission are
    # counted at settlement. The snapshot also prevents double charging that
    # turn. It is not stored on the window row: prepare_extraction stamps it.
    attempts: int = 0

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> Window:
        return cls(
            window_id=row["window_id"],
            user_id=row["user_id"],
            kind=row["kind"],
            project_id=row["project_id"],
            predecessor=int(row["predecessor"]),
            end_seq=int(row["end_seq"]),
            manifest=decoded(row["manifest"]),
            policy=decoded(row["policy"]),
            force=bool(row["force"]),
            skip_aggregation=bool(row["skip_aggregation"]),
            outcome=decoded(row.get("outcome")),
            invalidated=bool(row.get("invalidated", False)),
        )


class WindowInputsDeletedError(RuntimeError):
    """A saved window has been invalidated by explicit deletion."""


class LeaseLostError(RuntimeError):
    """The complete transaction must roll back when a claim is superseded."""


class WindowEffectsDeletedError(RuntimeError):
    """Erasure removed a committed window while its effects were in flight."""


class OverflowCheckpointConflictError(RuntimeError):
    """A stale worker may not replace a newer extraction checkpoint."""


class OverflowAttemptBudgetExceededError(RuntimeError):
    """The logical extraction has consumed all durable provider attempts."""


def _valid_overflow_provenance(provenance: Any) -> bool:
    from reflexio.server.llm._litellm_types import ModelProvenance

    return (
        isinstance(provenance, dict)
        and set(provenance).issubset(field.name for field in fields(ModelProvenance))
        and all(
            value is None or isinstance(value, str) for value in provenance.values()
        )
    )


def validate_extraction_overflow_manifest(manifest: Any) -> dict[str, Any]:
    """Reject damaged saved quota before mutation or provider admission."""
    from reflexio.server.llm.token_accounting import is_usage_record

    if (
        not isinstance(manifest, dict)
        or type(manifest.get("version")) is not int
        or manifest["version"] not in (1, 2)
        or not isinstance(manifest.get("source_digest"), str)
        or type(manifest.get("attempt_limit")) is not int
        or manifest["attempt_limit"] != 128
        or type(manifest.get("revision")) is not int
        or not isinstance(manifest.get("attempts"), list)
    ):
        raise OverflowCheckpointConflictError("Invalid extraction overflow marker")
    checkpoint = manifest.get("checkpoint")
    if (
        not isinstance(checkpoint, dict)
        or not isinstance(checkpoint.get("stage"), str)
        or not checkpoint["stage"]
        or not isinstance(checkpoint.get("completed_steps"), dict)
        or len(checkpoint["completed_steps"]) > 128
    ):
        raise OverflowCheckpointConflictError("Invalid extraction checkpoint")
    for key, receipt in checkpoint["completed_steps"].items():
        if (
            manifest["version"] == 2
            and isinstance(receipt, dict)
            and receipt.get("kind") == "source_selection"
        ):
            continue
        if (
            not isinstance(key, str)
            or not key
            or not isinstance(receipt, dict)
            or "output" not in receipt
            or "model_provenance" not in receipt
            or not _valid_overflow_provenance(receipt["model_provenance"])
        ):
            raise OverflowCheckpointConflictError("Invalid extraction step receipt")
    attempts = manifest["attempts"]
    if len(attempts) > 128:
        raise OverflowCheckpointConflictError("Invalid extraction attempt journal")
    identities: set[str] = set()
    for attempt in attempts:
        if (
            not isinstance(attempt, dict)
            or not isinstance(attempt.get("id"), str)
            or not attempt["id"]
            or attempt["id"] in identities
            or "usage" not in attempt
            or "model_provenance" not in attempt
        ):
            raise OverflowCheckpointConflictError("Invalid extraction attempt journal")
        identities.add(attempt["id"])
        usage = attempt["usage"]
        # ``reasoning_tokens`` is optional: attempts journaled before it was
        # recorded, or by a provider that does not report it, have none.
        if usage is not None and not is_usage_record(usage):
            raise OverflowCheckpointConflictError("Invalid extraction attempt usage")
        provenance = attempt["model_provenance"]
        if provenance is not None and not _valid_overflow_provenance(provenance):
            raise OverflowCheckpointConflictError("Invalid extraction model provenance")
    from reflexio.server.services.extraction.reconciliation_journal import (
        validate_context,
    )

    try:
        validate_context(manifest)
    except (ValueError, KeyError, TypeError) as exc:
        raise OverflowCheckpointConflictError(
            "Invalid reconciliation source journal"
        ) from exc
    if manifest["version"] == 2:
        from reflexio.server.services.extraction.overflow_protocol import (
            validate_package_manifest,
        )

        try:
            validate_package_manifest(manifest)
        except (ValueError, KeyError, TypeError) as exc:
            raise OverflowCheckpointConflictError(
                "Invalid source-package journal"
            ) from exc
    return manifest


def _require_learning_claim_db(db: StreamSQL, *, org_id: str, user_id: str) -> None:
    """Scheduling admission on the candidate's existing W -> root writer.

    This creates no execution permission. Selected work still proves its exact
    grant/original native witness after the actual user lease is acquired.
    """
    from reflexio.profile_authoring_protocol import (
        PROFILE_AUTHORING_POLICY,
    )
    from reflexio.server.services.durable_learning.selected_learning import (
        selected_claim_matches_authority,
    )

    from .learning_transition import LearningTransitionBlockedError, _read_authority

    db.lock_learning_policy_authority(exclusive=False)
    authority = _read_authority(db)
    if authority is None or authority.active_policy != PROFILE_AUTHORING_POLICY:
        raise LearningTransitionBlockedError(
            "Learning claim requires current dataset source authority"
        )
    if authority.phase == "open":
        return
    if authority.phase == "sealed" and selected_claim_matches_authority(
        authority, org_id=org_id, user_id=user_id
    ):
        return
    raise LearningTransitionBlockedError(
        "Dataset policy transition holds new learning claims"
    )


def lock_user_work_row(db: StreamSQL, org_id: str, user_id: str) -> None:
    """Join the caller's writer; serialize even a previously absent user row."""
    work = db.table("learning_work")
    while True:
        db.query(
            f"INSERT INTO {work} (org_id,user_id) VALUES (?,?) "
            "ON CONFLICT (org_id,user_id) DO NOTHING",
            (org_id, user_id),
        )
        # ON CONFLICT does not lock an existing tuple. Cleanup can delete it
        # before this read; do not let callers take later locks without W.
        if db.query(
            f"SELECT highwater FROM {work} WHERE org_id=? AND user_id=?{db.lock()}",
            (org_id, user_id),
        ):
            return


class ExtractionStreamStore:
    """Methods join the storage commit_scope; never perform model/network work."""

    org_id: str
    commit_scope: Any

    def _stream_sql(
        self,
        *,
        discovery: bool = False,
        read_only: bool = False,
        coordination: bool = False,
    ) -> AbstractContextManager[StreamSQL]:
        raise NotImplementedError

    def admit_extraction(
        self,
        user_id: str,
        request_id: str,
        interaction_ids: list[int],
        admission: dict[str, Any],
    ) -> None:
        """Called in the SAME commit_scope as request/interaction inserts.

        lock_extraction_stream MUST be called before those inserts. Holding the
        row lock until commit makes sequence order equal accepted commit order.
        """
        with self._stream_sql() as db:
            work = db.table("learning_work")
            now = db.now()
            # New input makes the stream due for inspection now (``due_at=0``),
            # so a backlog clock parked on a future idle deadline
            # (``prepare_extraction``) is pulled back to now; the next
            # inspection parks it again if the input is still policy-held.
            rows = db.query(
                f"UPDATE {work} SET highwater=highwater+?, revision=revision+1, "
                "due_at=0,pending_since=CASE WHEN pending_since=0 OR pending_since>? THEN ? ELSE pending_since END WHERE org_id=? AND user_id=? RETURNING highwater",
                (len(interaction_ids), now, now, self.org_id, user_id),
            )
            end = int(rows[0]["highwater"])
            start = end - len(interaction_ids) + 1
            admission = {
                **admission,
                "min_seq": start,
                "max_seq": end,
                "admitted_at": db.now(),
            }
            db.query(
                f"UPDATE {db.table('requests')} SET learning_admission=? "
                "WHERE request_id=? AND user_id=?",
                (json.dumps(admission), request_id, user_id),
            )
            # Bounded set updates avoid one database round trip per interaction.
            for offset in range(0, len(interaction_ids), 200):
                ids = interaction_ids[offset : offset + 200]
                cases = " ".join("WHEN ? THEN ?" for _ in ids)
                placeholders = ",".join("?" for _ in ids)
                values = tuple(
                    value
                    for seq, i in enumerate(ids, start + offset)
                    for value in (i, seq)
                )
                db.query(
                    f"UPDATE {db.table('interactions')} SET ingestion_seq=CASE interaction_id {cases} END "
                    f"WHERE user_id=? AND interaction_id IN ({placeholders})",
                    (*values, user_id, *ids),
                )

    def lock_publish_stream(
        self,
        user_id: str,
        interactions: list[Interaction],  # noqa: ARG002
    ) -> None:
        """Lock publication; enterprise adds the complete exposure subject set."""
        self.lock_extraction_stream(user_id)

    def lock_extraction_stream(self, user_id: str) -> None:
        with self._stream_sql() as db:
            lock_user_work_row(db, self.org_id, user_id)
            db.query(
                f"INSERT INTO {db.table('extraction_cursors')} (user_id,kind,project_id) "
                "VALUES (?,?,?),(?,?,?) ON CONFLICT (user_id,kind,project_id) DO NOTHING",
                tuple(
                    value
                    for kind in KINDS
                    for value in (user_id, kind, current_project_id() or "")
                ),
            )

    def claim_extraction(
        self, owner: str, lease_seconds: int
    ) -> tuple[str, str] | None:
        """Claim ONE user only after the caller has reserved execution capacity."""
        with self._stream_sql(coordination=True) as db:
            now = db.now()
            work = db.table("learning_work")
            rows = db.query(
                f"SELECT user_id FROM {work} WHERE org_id=? AND due_at<=? "
                "AND lease_until<=? ORDER BY last_turn,user_id LIMIT 1"
                + db.lock(skip_locked=True),
                (self.org_id, now, now),
            )
            if not rows:
                return None
            user_id = rows[0]["user_id"]
            _require_learning_claim_db(db, org_id=self.org_id, user_id=user_id)
            # Root admission may have waited; start the lease on a fresh clock.
            now, token = db.now(), uuid.uuid4().hex
            with db.user_work_claim_protocol():
                db.query(
                    f"UPDATE {work} SET lease_token=?,lease_owner=?,lease_until=?,last_turn=? "
                    "WHERE org_id=? AND user_id=?",
                    (token, owner, now + lease_seconds, now, self.org_id, user_id),
                )
            return user_id, token

    def _live_user_work_clock(
        self, db: StreamSQL, user_id: str, token: str
    ) -> float | None:
        # Lock before reading the clock: acquiring this row may wait past expiry.
        rows = db.query(
            f"SELECT lease_until FROM {db.table('learning_work')} "
            "WHERE org_id=? AND user_id=? AND lease_token=?" + db.lock(),
            (self.org_id, user_id, token),
        )
        if not rows:
            return None
        now = db.now()
        return now if rows[0]["lease_until"] > now else None

    def renew_extraction(self, user_id: str, token: str, seconds: int) -> bool:
        with self._stream_sql(coordination=True) as db:
            now = self._live_user_work_clock(db, user_id, token)
            if now is None:
                return False
            origin_guard = getattr(
                db, "require_learning_operation_renewal_origin", None
            )
            if origin_guard is not None:
                origin_guard()
            return bool(
                db.query(
                    f"UPDATE {db.table('learning_work')} SET lease_until=? "
                    "WHERE org_id=? AND user_id=? AND lease_token=? RETURNING user_id",
                    (now + seconds, self.org_id, user_id, token),
                )
            )

    def _fence(self, db: StreamSQL, user_id: str, token: str) -> None:
        if self._live_user_work_clock(db, user_id, token) is None:
            raise LeaseLostError("Extraction lease was superseded")

    def _owned_user_work_position(
        self, db: StreamSQL, user_id: str, token: str
    ) -> UserWorkPosition:
        """Read private progress under the caller's live, locked writer owner."""
        self._fence(db, user_id, token)
        rows = db.query(
            f"SELECT position_json FROM {db.table('learning_work')} "
            "WHERE org_id=? AND user_id=? AND lease_token=?",
            (self.org_id, user_id, token),
        )
        return UserWorkPosition.from_json(rows[0]["position_json"])

    def _store_owned_user_work_position(
        self, db: StreamSQL, user_id: str, token: str, position: UserWorkPosition
    ) -> None:
        """Join progress to the caller's adoption transaction, never renew a lease."""
        self._fence(db, user_id, token)
        db.query(
            f"UPDATE {db.table('learning_work')} SET position_json=? "
            "WHERE org_id=? AND user_id=? AND lease_token=?",
            (position.to_json(), self.org_id, user_id, token),
        )

    def _validate_completed_window_execution(
        self, window: Window, token: str, expected: AgentRunRecord
    ) -> None:
        """Prove an old published parent belongs to a still-undelivered window.

        The caller must subsequently adopt its exact revision and retain the
        actual owner for the status write. This proof grants no model execution
        or learning/receipt replay authority.
        """
        with self.commit_scope(), self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            if (
                expected.id != f"window:{window.window_id}"
                or expected.binding.org_id != self.org_id
                or (expected.project_id or "") != window.project_id
                or window.project_id != (current_project_id() or "")
                or expected.binding.extractor_kind != window.kind
                or (
                    expected.binding.user_id is not None
                    and expected.binding.user_id != window.user_id
                )
                or set(expected.binding.source_interaction_ids)
                != {m["interaction_id"] for m in window.manifest}
            ):
                raise OverflowCheckpointConflictError(
                    "Completed window parent binding changed"
                )
            rows = db.query(
                f"SELECT completed,invalidated,effects_done FROM {db.table('extraction_windows')} "
                "WHERE window_id=? AND user_id=? AND project_id=?"
                + db.validation_lock(),
                (window.window_id, window.user_id, window.project_id),
            )
            if (
                not rows
                or not rows[0]["completed"]
                or rows[0]["invalidated"]
                or rows[0]["effects_done"]
            ):
                raise OverflowCheckpointConflictError(
                    "Completed window is not deliverable"
                )

    def _adopt_owned_user_work_run(
        self,
        db: StreamSQL,
        *,
        expected: AgentRunRecord,
        user_id: str,
        token: str,
        worker_id: str,
    ) -> tuple[str, datetime] | None:
        """Attach one verified revision to the actual renewable owner.

        The caller owns the project-scoped writer transaction, workflow
        eligibility and any progress advancement. This operation neither
        acquires another lease nor changes run status or attempt counters.
        """
        self._fence(db, user_id, token)
        if expected.binding.org_id != self.org_id or expected.updated_at is None:
            return None
        project_id = current_project_id() or ""
        runs = db.table("_agent_runs")
        rows = db.query(
            f"SELECT r.user_id,r.extractor_kind,r.source_interaction_ids,r.status,"
            "r.updated_at,r.claimed_by,r.claimed_at,r.user_work_token "
            f"FROM {runs} r WHERE r.org_id=? AND r.id=? AND {db.project_filter()}"
            + db.lock(),
            (self.org_id, expected.id, project_id),
        )
        if not rows:
            return None
        row = rows[0]

        if (
            _run_revision_time(row["updated_at"]) != expected.updated_at
            or row["status"] != expected.status.value
            or row["claimed_by"] != expected.claimed_by
            or _run_revision_time(row["claimed_at"]) != expected.claimed_at
        ):
            return None
        bound_user = row["user_id"]
        if bound_user and bound_user.strip():
            if bound_user != user_id:
                return None
        elif row["extractor_kind"] != "playbook" or not self._legacy_run_owner_proven(
            db, row["source_interaction_ids"], user_id, token, project_id
        ):
            return None
        parent = row["user_work_token"]
        now = self._live_user_work_clock(db, user_id, token)
        if now is None:
            raise LeaseLostError("User-work owner expired during run adoption")
        if (
            parent is not None
            and parent != token
            and db.query(
                f"SELECT user_id FROM {db.table('learning_work')} "
                "WHERE org_id=? AND lease_token=? AND lease_until>? LIMIT 1",
                (self.org_id, parent, now),
            )
        ):
            return None
        # This is a logical run revision, distinct from the private user token.
        claimed_by = f"{worker_id}:{uuid.uuid4().hex}"
        claimed_at = datetime.fromtimestamp(now, UTC)
        db.query(
            f"UPDATE {runs} SET user_id=?,user_work_token=?,claimed_by=?,claimed_at=?,updated_at=? "
            "WHERE org_id=? AND id=?",
            (
                user_id,
                token,
                claimed_by,
                claimed_at.isoformat(),
                claimed_at.isoformat(),
                self.org_id,
                expected.id,
            ),
        )
        return claimed_by, claimed_at

    def _fence_owned_user_work_run(
        self, db: StreamSQL, *, expected: AgentRunRecord, user_id: str, token: str
    ) -> None:
        """Lock the adopted logical revision under its actual user-work parent.

        Progress timestamps are not a second ownership clock. Status changes
        made by independently authorized callbacks still withdraw execution.
        Caller keeps the writer transaction open through the execution effect.
        """
        self._fence(db, user_id, token)
        if (
            expected.binding.org_id != self.org_id
            or not expected.claimed_by
            or expected.claimed_at is None
        ):
            raise LeaseLostError("Agent run has no adopted execution revision")
        rows = db.query(
            f"SELECT r.user_work_token,r.claimed_by,r.claimed_at,r.status "
            f"FROM {db.table('_agent_runs')} r WHERE r.org_id=? AND r.id=? "
            f"AND {db.project_filter()}" + db.lock(),
            (self.org_id, expected.id, current_project_id() or ""),
        )
        # A run-row wait may outlive the parent just as a user-row wait can.
        self._fence(db, user_id, token)
        if not rows or (
            rows[0]["user_work_token"] != token
            or rows[0]["claimed_by"] != expected.claimed_by
            or _run_revision_time(rows[0]["claimed_at"]) != expected.claimed_at
            or rows[0]["status"] != expected.status.value
        ):
            raise LeaseLostError("Agent run execution revision is no longer current")

    def _legacy_run_owner_proven(
        self,
        db: StreamSQL,
        raw_source_ids: Any,
        user_id: str,
        token: str,
        project_id: str,
    ) -> bool:
        """Lock complete legacy interaction/request evidence on the writer."""
        source_ids = decoded(raw_source_ids)
        if (
            not isinstance(source_ids, list)
            or not source_ids
            or any(type(value) is not int for value in source_ids)
        ):
            return False
        source_ids = list(dict.fromkeys(source_ids))
        # The caller holds the user row, so heartbeat renewal cannot extend
        # this transaction's actual lease. Check it around every bounded page:
        # large manifests either prove every source or abort on that same lease,
        # without a second timeout, a source-count ceiling or partial success.
        for offset in range(0, len(source_ids), _OWNER_PROOF_PAGE_SIZE):
            self._fence(db, user_id, token)
            page = source_ids[offset : offset + _OWNER_PROOF_PAGE_SIZE]
            placeholders = ",".join("?" for _ in page)
            rows = db.query(
                f"SELECT i.interaction_id,i.user_id,r.user_id AS request_user "
                f"FROM {db.table('interactions')} i JOIN {db.table('requests')} r "
                "ON r.request_id=i.request_id "
                f"WHERE i.interaction_id IN ({placeholders}) "
                f"AND {db.project_filter('i')} AND {db.project_filter('r')}"
                + db.input_lock(),
                (*page, project_id, project_id),
            )
            self._fence(db, user_id, token)
            if len(rows) != len(page) or not all(
                isinstance(row["user_id"], str)
                and row["user_id"].strip() == user_id
                and isinstance(row["request_user"], str)
                and row["request_user"].strip() == user_id
                for row in rows
            ):
                return False
        return True

    def _inputs(
        self,
        db: StreamSQL,
        user_id: str,
        kind: Kind,
        after: int,
        limit: int,
        *,
        project_id: str = "",
        context: bool = False,
    ) -> list[dict[str, Any]]:
        comparator, order = ("<=", "DESC") if context else (">", "ASC")
        rows = db.query(
            f"SELECT i.interaction_id,i.ingestion_seq,i.request_id,r.session_id,r.learning_admission "
            f"FROM {db.table('interactions')} i JOIN {db.table('requests')} r "
            "ON r.request_id=i.request_id AND r.user_id=i.user_id "
            f"WHERE i.user_id=? AND {db.project_filter()} AND i.ingestion_seq {comparator} ? AND {db.eligible(kind)} "
            f"ORDER BY i.ingestion_seq {order} LIMIT ?",
            (user_id, project_id, after, limit),
        )
        return list(reversed(rows)) if context else rows

    def finalize_session(self, user_id: str, session_id: str) -> bool:
        """Persist a completion boundary and wake work in one transaction.

        No new stream is created for an unknown session. The marker is a hint,
        not a closed state; subsequent publication remains valid.
        """
        with self.commit_scope(), self._stream_sql() as db:
            if not db.query(
                f"SELECT highwater FROM {db.table('learning_work')} "
                "WHERE org_id=? AND user_id=?" + db.lock(),
                (self.org_id, user_id),
            ):
                return False
            end = db.admission_value("max_seq")
            rows = db.query(
                f"SELECT r.request_id,r.learning_admission FROM {db.table('requests')} r "
                f"WHERE r.user_id=? AND {db.project_filter()} AND r.session_id=? "
                f"AND {end} IS NOT NULL ORDER BY {end} DESC LIMIT 1",
                (user_id, current_project_id() or "", session_id),
            )
            if not rows:
                return False
            # Reuse enterprise subject-erasure admission guards in this same
            # transaction, after the shared work lock and scoped existence check.
            self.lock_extraction_stream(user_id)
            row = rows[0]
            admission = decoded(row["learning_admission"])
            admission["session_finished"] = True
            db.query(
                f"UPDATE {db.table('requests')} SET learning_admission=? "
                "WHERE user_id=? AND request_id=?",
                (json.dumps(admission), user_id, row["request_id"]),
            )
            # A finish makes the session runnable now: pull back a backlog
            # clock parked on its idle deadline (``prepare_extraction``).
            now = db.now()
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=0,revision=revision+1,"
                "pending_since=CASE WHEN pending_since>? THEN ? ELSE pending_since END "
                "WHERE org_id=? AND user_id=?",
                (now, now, self.org_id, user_id),
            )
            return True

    def _completion_boundary(
        self, db: StreamSQL, user_id: str, kind: Kind, after: int, project_id: str
    ) -> int | None:
        # Marker eligibility is independent of input eligibility. A consumed or
        # erased prefix must not leave an empty barrier blocking later inputs.
        end = db.admission_value("max_seq")
        eligible = db.eligible(kind).replace("r.", "er.")
        project = db.project_filter().replace("r.", "er.")
        rows = db.query(
            f"SELECT {end} AS boundary FROM {db.table('requests')} r "
            f"WHERE r.user_id=? AND {db.project_filter()} "
            f"AND {db.admission_value('session_finished')}=1 AND {end}>? "
            f"AND EXISTS (SELECT 1 FROM {db.table('interactions')} live "
            f"JOIN {db.table('requests')} er ON er.user_id=live.user_id AND er.request_id=live.request_id "
            f"WHERE er.user_id=r.user_id AND er.session_id=r.session_id AND {project} "
            f"AND {eligible} AND live.ingestion_seq>? AND live.ingestion_seq<={end}) "
            f"ORDER BY {end} LIMIT 1",
            (user_id, project_id, after, project_id, after),
        )
        return int(rows[0]["boundary"]) if rows else None

    def _idle_boundary(
        self,
        db: StreamSQL,
        user_id: str,
        project_id: str,
        pending: list[dict[str, Any]],
        deadlines: list[float] | None,
    ) -> int | None:
        boundary = None
        end = db.admission_value("max_seq")
        now: float | None = None
        for session_id in {row["session_id"] for row in pending}:
            rows = db.query(
                f"SELECT {end} AS end_seq,{db.admission_value('admitted_at')} AS admitted_at,"
                f"{db.admission_value('idle_timeout_seconds')} AS idle_timeout_seconds FROM {db.table('requests')} r "
                f"WHERE r.user_id=? AND {db.project_filter()} AND r.session_id=? "
                f"AND {end} IS NOT NULL ORDER BY {end} DESC LIMIT 1",
                (user_id, project_id, session_id),
            )
            if not rows:
                continue
            activity = rows[0]
            timeout = activity["idle_timeout_seconds"]
            admitted_at = activity["admitted_at"]
            # Legacy data has no trustworthy admission clock. Explicit finish
            # still works, but no idle backfill is inferred on upgrade.
            if not timeout or admitted_at is None:
                continue
            due = float(admitted_at) + int(timeout)
            if now is None:
                now = db.now()
            if due <= now:
                value = int(activity["end_seq"])
                boundary = value if boundary is None else min(boundary, value)
            elif deadlines is not None:
                deadlines.append(due)
        return boundary

    def _batch_wait_boundary(
        self,
        db: StreamSQL,
        pending: list[dict[str, Any]],
        deadlines: list[float] | None,
    ) -> int | None:
        # Read only the already bounded eligible prefix. Each admission owns
        # its deadline: new messages or configuration edits cannot postpone it.
        due: float | None = None
        for row in pending:
            admission = decoded(row["learning_admission"])
            wait = admission.get("max_batch_wait_seconds", 0)
            admitted_at = admission.get("admitted_at")
            if wait and admitted_at is not None:
                candidate = float(admitted_at) + int(wait)
                due = candidate if due is None else min(due, candidate)
        if due is None:
            return None
        if due <= db.now():
            # Coalesce the available prefix, retaining the configured judge.
            return int(pending[-1]["ingestion_seq"])
        if deadlines is not None:
            deadlines.append(due)
        return None

    def _select(
        self,
        db: StreamSQL,
        user_id: str,
        kind: Kind,
        cursor: dict[str, Any],
        *,
        deadlines: list[float] | None = None,
    ) -> tuple[Window | None, int]:
        after = int(cursor["completed_seq"])
        project_id = cursor["project_id"]
        first = self._inputs(db, user_id, kind, after, 1, project_id=project_id)
        if not first:
            return None, 0
        admission = decoded(first[0]["learning_admission"])
        policy = admission[kind]
        width, stride = int(policy["window_size"]), int(policy["stride_size"])
        if not 1 <= stride <= width:
            raise ValueError("Extraction requires 1 <= stride_size <= window_size")
        context = self._inputs(
            db, user_id, kind, after, width, project_id=project_id, context=True
        )
        needed = max(stride, width - len(context)) if cursor["started"] else width
        if context:
            # A skipped window's inputs could not fit; showing them to a later
            # window as overlap context could make that window fail too.
            floor = self._last_skipped_end(
                db, user_id, kind, project_id, int(context[0]["ingestion_seq"]), after
            )
            if floor is not None:
                context = [row for row in context if int(row["ingestion_seq"]) > floor]
        new = self._inputs(db, user_id, kind, after, width, project_id=project_id)
        # A force barrier covers all preceding work, including full windows.
        end_expr = db.admission_value("max_seq")
        force_expr = db.admission_value("force")
        barrier = db.query(
            f"SELECT MIN({end_expr}) AS barrier FROM {db.table('requests')} r "
            f"WHERE r.user_id=? AND {db.project_filter()} AND {force_expr}=1 "
            f"AND {db.eligible(kind)} AND {end_expr}>? "
            f"AND EXISTS(SELECT 1 FROM {db.table('interactions')} live "
            "WHERE live.user_id=r.user_id AND live.request_id=r.request_id AND live.ingestion_seq>?)",
            (user_id, project_id, after, after),
        )[0]["barrier"]
        forced = barrier is not None
        if not forced:
            barrier = self._completion_boundary(db, user_id, kind, after, project_id)
            if barrier is None and len(new) < needed:
                barrier = self._batch_wait_boundary(db, new, deadlines)
            if barrier is None and len(new) < needed:
                barrier = self._idle_boundary(db, user_id, project_id, new, deadlines)
        if barrier is not None:
            new = [row for row in new if int(row["ingestion_seq"]) <= barrier]
        if len(new) < needed and barrier is None:
            return None, needed - len(new)
        new = new[:needed]
        if not new:
            return None, 0
        manifest = [
            {
                "interaction_id": int(row["interaction_id"]),
                "seq": int(row["ingestion_seq"]),
                "request_id": row["request_id"],
            }
            for row in (context + new)[-width:]
        ]
        window = Window(
            window_id=uuid.uuid4().hex,
            user_id=user_id,
            kind=kind,
            project_id=project_id,
            predecessor=after,
            end_seq=int(new[-1]["ingestion_seq"]),
            manifest=manifest,
            policy=policy,
            force=forced,
            skip_aggregation=any(
                decoded(row["learning_admission"]).get("skip_aggregation", False)
                for row in new
            ),
        )
        return window, 0

    @staticmethod
    def _last_skipped_end(
        db: StreamSQL, user_id: str, kind: str, project_id: str, low: int, high: int
    ) -> int | None:
        """The latest ``end_seq`` in ``[low, high]`` of a skipped window, if any.

        The range is the candidate overlap context, so it spans at most one
        window size of inputs on the completed-window index. ``effects`` is read
        as text so every backend filters it without a JSON function.
        """
        rows = db.query(
            f"SELECT end_seq FROM {db.table('extraction_windows')} "
            "WHERE user_id=? AND kind=? AND project_id=? AND completed=1 "
            "AND end_seq>=? AND end_seq<=? AND effects_done=1 "
            "AND CAST(effects AS TEXT) LIKE ? ORDER BY end_seq DESC LIMIT 1",
            (user_id, kind, project_id, low, high, SKIP_EFFECTS_PATTERN),
        )
        return int(rows[0]["end_seq"]) if rows else None

    def prepare_extraction(self, user_id: str, token: str) -> Window | None:
        from .learning_transition import fence_learning_transition_db

        with self._stream_sql(discovery=True) as db:
            self._fence(db, user_id, token)
            now = db.now()
            cursors = db.query(
                f"SELECT * FROM {db.table('extraction_cursors')} WHERE user_id=? "
                "ORDER BY last_turn,kind",
                (user_id,),
            )
            effects_due = db.query(
                f"SELECT MIN(effects_retry_at) AS due FROM {db.table('extraction_windows')} "
                "WHERE user_id=? AND completed=1 AND effects_done=0",
                (user_id,),
            )[0]["due"]
            next_due = float(effects_due) if effects_due is not None else float("inf")
            # Owed effects or a cursor in retry backoff (or held) mean the user
            # waits on a failure, not on policy.
            waiting_on_failure = effects_due is not None
            for cursor in cursors:
                if cursor["retry_at"] > now:
                    next_due = min(next_due, cursor["retry_at"])
                    waiting_on_failure = True
                    continue
                with db.extraction_project_scope(cursor["project_id"] or ""):
                    fence_learning_transition_db(
                        db, org_id=self.org_id, project_id=cursor["project_id"] or ""
                    )
                    if cursor["window_id"]:
                        rows = db.query(
                            f"SELECT * FROM {db.table('extraction_windows')} WHERE window_id=?",
                            (cursor["window_id"],),
                        )
                        return replace(
                            Window.from_row(rows[0]),
                            attempts=int(cursor["attempts"] or 0),
                        )
                    deadlines: list[float] = []
                    window, _ = self._select(
                        db, user_id, cursor["kind"], cursor, deadlines=deadlines
                    )
                    if deadlines:
                        next_due = min(next_due, *deadlines)
                    if window is None:
                        continue
                    db.query(
                        f"INSERT INTO {db.table('extraction_windows')} "
                        "(window_id,user_id,kind,predecessor,end_seq,manifest,policy,force,skip_aggregation,project_id,org_id) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            window.window_id,
                            user_id,
                            window.kind,
                            window.predecessor,
                            window.end_seq,
                            json.dumps(window.manifest),
                            json.dumps(window.policy),
                            int(window.force),
                            int(window.skip_aggregation),
                            window.project_id,
                            self.org_id,
                        ),
                    )
                    db.query(
                        f"UPDATE {db.table('extraction_cursors')} SET window_id=? WHERE user_id=? AND kind=? AND project_id=?",
                        (window.window_id, user_id, window.kind, window.project_id),
                    )
                    return replace(window, attempts=int(cursor["attempts"] or 0))
            # Same row lock as ingestion: publication either precedes this
            # inspection or follows this update and sets due_at=0 again.
            #
            # ``pending_since`` is the backlog clock behind the age alarm: how
            # long work has been DUE without progress. Nothing is runnable now:
            # - nothing will ever become due (``inf``): the clock clears;
            # - waiting on a failure: the clock keeps running. A retry backoff
            #   parks ``due_at`` up to five minutes ahead on every attempt, and
            #   that must never hide a stuck item;
            # - waiting on policy alone (an idle-finalization deadline): the
            #   clock parks at that deadline, so work held on purpose does not
            #   age until it is due. Admission and session finish pull it back.
            if next_due == float("inf"):
                clock, clock_args = "0", ()
            elif waiting_on_failure:
                clock, clock_args = "pending_since", ()
            else:
                clock, clock_args = "?", (next_due,)
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=?,pending_since={clock},lease_until=0,lease_token=NULL "
                "WHERE org_id=? AND user_id=?",
                (next_due, *clock_args, self.org_id, user_id),
            )
            return None

    def save_extraction_outcome(
        self, window: Window, token: str, outcome: dict[str, Any]
    ) -> None:
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            rows = db.query(
                f"UPDATE {db.table('extraction_windows')} SET outcome=? WHERE window_id=? AND outcome IS NULL AND invalidated=0 RETURNING window_id",
                (json.dumps(outcome), window.window_id),
            )
            if not rows:
                raise WindowInputsDeletedError("Computed window is no longer valid")
            # This complete durable outcome needs publication, not another
            # compute admission. Release only this turn's admitted hold in the
            # same transaction as retention; the spent count is never refunded.
            db.query(
                f"UPDATE {db.table('extraction_cursors')} SET retry_at=?,last_error=? "
                "WHERE user_id=? AND kind=? AND project_id=? AND window_id=? "
                "AND attempts=? AND last_error IN (?,?)",
                (
                    db.now(),
                    _WINDOW_COMPUTE_ADMITTED,
                    window.user_id,
                    window.kind,
                    window.project_id,
                    window.window_id,
                    window.attempts + 1,
                    _WINDOW_COMPUTE_ADMITTED,
                    RETRY_EXHAUSTED_PREFIX + _WINDOW_COMPUTE_ADMITTED,
                ),
            )

    def complete_extraction(
        self, window: Window, token: str, effects: dict[str, Any]
    ) -> None:
        """Call after output writes INSIDE their commit_scope; failures roll back all."""
        effects = {
            **effects,
            "request_ids": list(
                dict.fromkeys(
                    m["request_id"]
                    for m in window.manifest
                    if m["seq"] > window.predecessor
                )
            ),
        }
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            completed_at = db.now()
            rows = db.query(
                f"UPDATE {db.table('extraction_cursors')} SET completed_seq=?,started=1,window_id=NULL,"
                "attempts=0,retry_at=0,last_error=NULL,last_turn=? "
                "WHERE user_id=? AND kind=? AND completed_seq=? AND window_id=? AND project_id=? RETURNING user_id",
                (
                    window.end_seq,
                    completed_at,
                    window.user_id,
                    window.kind,
                    window.predecessor,
                    window.window_id,
                    window.project_id,
                ),
            )
            if not rows:
                raise LeaseLostError("Extraction cursor was superseded")
            db.query(
                f"UPDATE {db.table('extraction_windows')} SET completed=1,completed_at=?,effects=? WHERE window_id=?",
                (completed_at, json.dumps(effects), window.window_id),
            )
            # A completed window is progress, so restart a still-pending user's
            # backlog clock -- unless a sibling cursor is failing or waiting out
            # a provider outage (this cursor was reset above), which must keep
            # aging and alarm. An uncharged wait has no attempts; its marker
            # stays until the window completes or is charged, even once due.
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=0,lease_until=0,lease_token=NULL,"
                "pending_since=CASE WHEN pending_since>0 AND NOT EXISTS ("
                f"SELECT 1 FROM {db.table('extraction_cursors')} WHERE user_id=? "
                "AND (attempts>0 OR last_error LIKE ?)"
                ") THEN ? ELSE pending_since END "
                "WHERE org_id=? AND user_id=?",
                (
                    window.user_id,
                    f"{PROVIDER_WAIT_PREFIX}%",
                    db.now(),
                    self.org_id,
                    window.user_id,
                ),
            )

    def begin_extraction_attempt(self, window: Window, token: str) -> None:
        """Debit compatibility computation before dispatch, under its real owner.

        The final admission pre-arms the ordinary exhausted hold. A crash or
        failed later writer therefore cannot make another allowance available.
        An explicit operator re-arm still permits one additional admission.
        """
        if window.project_id != (current_project_id() or ""):
            raise LeaseLostError("Extraction admission project changed")
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            rows = db.query(
                f"SELECT c.attempts,c.retry_at FROM {db.table('extraction_cursors')} c "
                "WHERE c.user_id=? AND c.kind=? AND c.project_id=? AND c.window_id=? "
                f"AND EXISTS (SELECT 1 FROM {db.table('extraction_windows')} w "
                "WHERE w.window_id=c.window_id AND w.user_id=c.user_id AND w.kind=c.kind "
                "AND w.project_id=c.project_id AND w.outcome IS NULL "
                "AND w.completed=0 AND w.invalidated=0)",
                (window.user_id, window.kind, window.project_id, window.window_id),
            )
            if (
                not rows
                or int(rows[0]["attempts"]) != window.attempts
                or rows[0]["retry_at"] > db.now()
            ):
                raise LeaseLostError("Extraction admission lost its cursor witness")
            attempts = window.attempts + 1
            exhausted = attempts >= MAX_EXTRACTION_WINDOW_ATTEMPTS
            db.query(
                f"UPDATE {db.table('extraction_cursors')} SET attempts=?,retry_at=?,last_error=? "
                "WHERE user_id=? AND kind=? AND project_id=? AND window_id=?",
                (
                    attempts,
                    float("inf") if exhausted else rows[0]["retry_at"],
                    (RETRY_EXHAUSTED_PREFIX if exhausted else "")
                    + _WINDOW_COMPUTE_ADMITTED,
                    window.user_id,
                    window.kind,
                    window.project_id,
                    window.window_id,
                ),
            )

    @staticmethod
    def _failed_window_attempts(window: Window, row: dict[str, Any]) -> int:
        attempts = int(row["attempts"])
        if attempts > window.attempts and row["last_error"] in {
            _WINDOW_COMPUTE_ADMITTED,
            RETRY_EXHAUSTED_PREFIX + _WINDOW_COMPUTE_ADMITTED,
        }:
            return attempts
        return attempts + 1

    def retry_extraction(
        self,
        window: Window,
        token: str,
        error: str,
        *,
        wait_seconds: float | None = None,
        park: bool = False,
    ) -> bool:
        """Record one failed attempt and schedule the next, or park the cursor.

        Every failure class the worker does not hold itself lands here, so the
        attempt ceiling is enforced once, for every backend. At
        ``MAX_EXTRACTION_WINDOW_ATTEMPTS`` the cursor is held with
        ``retry_at=inf`` and ``last_error=RETRY_EXHAUSTED_PREFIX + error`` until
        an operator re-arms it (``rearm_exhausted_extraction``); a re-armed
        cursor keeps its count, so one more failure parks it again.

        With ``wait_seconds`` the failure is not the window's (its provider is
        down): this turn's admission debit is refunded, the count returns to
        what it was before the turn, and the window retries after the wait. It
        never parks. A crash still keeps the debit, as before.

        Args:
            window (Window): The failed window.
            token (str): The caller's user lease.
            error (str): ``<ExceptionClass>@<locator>``; never a message.
            wait_seconds (float | None): Uncharged wait before the next attempt.
            park (bool): Park the cursor now, below the ceiling, because no
                retry can change the failure (a replayed saved outcome). The
                attempt is still counted and the hold is the same
                retry-exhausted one, re-armed the same way.

        Returns:
            bool: True when this failure parked the cursor.
        """
        if park and wait_seconds is not None:
            raise ValueError("A provider wait cannot also park the window")
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            row = db.query(
                f"SELECT attempts,last_error FROM {db.table('extraction_cursors')} WHERE user_id=? AND kind=? AND project_id=?",
                (window.user_id, window.kind, window.project_id),
            )[0]
            if wait_seconds is not None:
                attempts, parked = window.attempts, False
                due = db.now() + max(0.0, wait_seconds)
            else:
                attempts = self._failed_window_attempts(window, row)
                parked = park or attempts >= MAX_EXTRACTION_WINDOW_ATTEMPTS
                if parked:
                    due = float("inf")
                    error = RETRY_EXHAUSTED_PREFIX + error
                else:
                    due = db.now() + min(300, 2 ** min(attempts - 1, 9))
            db.query(
                f"UPDATE {db.table('extraction_cursors')} SET attempts=?,retry_at=?,last_error=?,last_turn=? "
                "WHERE user_id=? AND kind=? AND project_id=?",
                (
                    attempts,
                    due,
                    error,
                    db.now(),
                    window.user_id,
                    window.kind,
                    window.project_id,
                ),
            )
            # Let the sibling cursor run before the failed cursor's next retry.
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=0,lease_until=0,lease_token=NULL "
                "WHERE org_id=? AND user_id=?",
                (self.org_id, window.user_id),
            )
            return parked

    def fail_extraction_input_budget(
        self, window: Window, token: str, reason: str, *, park: bool = False
    ) -> bool:
        """Retry correctable configuration; hold capacity failures without replay.

        ``park`` holds a configuration failure that no retry can fix (a saved
        output failing the current contract) the same way as a capacity hold:
        ``retry_at=inf`` until ``recover_extraction_input_budget`` re-arms it.
        Repeated configuration failures share the ordinary window attempt
        ceiling. Return whether the cursor is parked. Ceiling holds use the
        existing retry-exhausted re-arm (which changes only the due time), even
        when configuration failed before a parent journal could be created.
        Extraction still validates frozen evidence and provider quota on retry.
        """
        if reason not in {"input_budget_exceeded", "input_budget_configuration_error"}:
            raise ValueError("Unknown extraction input failure reason")
        if window.project_id != (current_project_id() or ""):
            raise LeaseLostError("Extraction project scope changed")
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            retry_at = float("inf")
            cursor_error = reason
            rows = db.query(
                f"SELECT attempts,last_error FROM {db.table('extraction_cursors')} "
                "WHERE user_id=? AND kind=? AND project_id=? AND window_id=? LIMIT 1",
                (window.user_id, window.kind, window.project_id, window.window_id),
            )
            if not rows:
                raise LeaseLostError(
                    "Extraction configuration retry lost its active cursor"
                )
            attempts = self._failed_window_attempts(window, rows[0])
            if reason == "input_budget_configuration_error" and not park:
                if attempts < MAX_EXTRACTION_WINDOW_ATTEMPTS:
                    retry_at = db.now() + min(300, 2 ** min(attempts - 1, 9))
                else:
                    cursor_error = RETRY_EXHAUSTED_PREFIX + reason
            updated = db.query(
                f"UPDATE {db.table('extraction_cursors')} SET attempts=?,retry_at=?,last_error=?,last_turn=? "
                "WHERE user_id=? AND kind=? AND project_id=? AND window_id=? AND EXISTS ("
                f"SELECT 1 FROM {db.table('extraction_windows')} w WHERE w.window_id=? AND w.completed=0 AND w.invalidated=0) "
                "RETURNING window_id",
                (
                    attempts,
                    retry_at,
                    cursor_error,
                    db.now(),
                    window.user_id,
                    window.kind,
                    window.project_id,
                    window.window_id,
                    window.window_id,
                ),
            )
            if not updated:
                raise LeaseLostError("Extraction input failure lost its active window")
            # Keep saved outputs and quota. Configuration retries cannot reset
            # frozen source/policy contracts; an unchanged mismatch stays failed.
            db.query(
                f"UPDATE {db.table('_agent_runs')} SET status='failed',last_error=?,updated_at=? "
                "WHERE id=? AND org_id=? AND user_id=? AND status IN ('running','agent_completed','failed')",
                (
                    reason,
                    datetime.fromtimestamp(db.now(), UTC).isoformat(),
                    f"window:{window.window_id}",
                    self.org_id,
                    window.user_id,
                ),
            )
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=0,lease_until=0,lease_token=NULL "
                "WHERE org_id=? AND user_id=?",
                (self.org_id, window.user_id),
            )
            return retry_at == float("inf")

    def discard_extraction_computation(self, window: Window, token: str) -> None:
        """Drop a computation whose historical evidence changed, then retry it.

        One fenced transaction clears the cached window outcome and the overflow
        checkpoint's ``historical_playbooks`` witnesses, then schedules the
        ordinary configuration retry (attempts counted, backoff applied). The
        next attempt recomputes against current playbooks and re-records only
        the witnesses it actually reads. Content-addressed ``completed_steps``
        and ``historical_chunks`` are kept: unchanged rows reuse their saved
        steps and consumed provider attempts are never refunded, so repeated
        recomputes end in the attempt-budget hold.
        """
        if window.project_id != (current_project_id() or ""):
            raise LeaseLostError("Extraction project scope changed")
        with self.commit_scope(), self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            if not db.query(
                f"UPDATE {db.table('extraction_windows')} SET outcome=NULL "
                "WHERE window_id=? AND user_id=? AND kind=? AND project_id=? "
                "AND completed=0 AND invalidated=0 RETURNING window_id",
                (window.window_id, window.user_id, window.kind, window.project_id),
            ):
                raise LeaseLostError("Extraction discard lost its active window")
            run_id = f"window:{window.window_id}"
            rows = db.query(
                f"SELECT generation_request_snapshot FROM {db.table('_agent_runs')} "
                "WHERE id=? AND org_id=? AND user_id=? AND extractor_kind=?"
                + db.lock(),
                (run_id, self.org_id, window.user_id, window.kind),
            )
            snapshot = decoded(rows[0]["generation_request_snapshot"]) if rows else {}
            if isinstance(snapshot, dict) and "overflow" in snapshot:
                manifest = validate_extraction_overflow_manifest(snapshot["overflow"])
                if manifest["checkpoint"].pop("historical_playbooks", None) is not None:
                    manifest["revision"] += 1
                    db.query(
                        f"UPDATE {db.table('_agent_runs')} SET generation_request_snapshot=? "
                        "WHERE id=? AND org_id=? AND user_id=?",
                        (
                            json.dumps(snapshot, separators=(",", ":")),
                            run_id,
                            self.org_id,
                            window.user_id,
                        ),
                    )
            self.fail_extraction_input_budget(
                window, token, "input_budget_configuration_error"
            )

    def recover_extraction_input_budget(
        self,
        window: Window,
        token: str,
        *,
        expected_revision: int,
        source_digest: str,
        expected_attempts: int,
        expected_input_protocol: dict[str, Any] | None = None,
    ) -> None:
        """Operator-only re-arm of a qualified held parent, without quota reset.

        The caller must hold the ordinary user lease. Inspect
        the saved state first; absent parents have unknown history and cannot be
        recovered through this path. No automatic worker calls this operation.
        """
        with self.commit_scope(), self._stream_sql() as db:
            # Reuses the canonical project, active-window, parent and revision
            # checks. Missing/cancelled/expired parents cannot become fresh runs.
            _, _, manifest = self._load_locked_extraction_overflow(
                db,
                window,
                token,
                expected_revision=expected_revision,
                source_digest=source_digest,
                expected_input_protocol=expected_input_protocol,
            )
            if not db.query(
                f"SELECT id FROM {db.table('_agent_runs')} "
                "WHERE id=? AND org_id=? AND user_id=? AND status='failed'",
                (f"window:{window.window_id}", self.org_id, window.user_id),
            ):
                raise OverflowCheckpointConflictError(
                    "Recovery parent is no longer failed"
                )
            rows = db.query(
                f"SELECT window_id,user_id,kind,project_id,predecessor,end_seq,manifest,policy,"
                f"force,skip_aggregation,outcome,invalidated FROM {db.table('extraction_windows')} "
                "WHERE window_id=? AND user_id=? AND project_id=?" + db.lock(),
                (window.window_id, window.user_id, window.project_id),
            )
            if Window.from_row(rows[0]) != replace(window, attempts=0):
                raise OverflowCheckpointConflictError("Recovery window changed")
            if len(manifest["attempts"]) >= manifest["attempt_limit"]:
                raise OverflowAttemptBudgetExceededError(
                    "Recovery has no remaining quota"
                )
            self.validate_extraction_source_digest(window, source_digest)
            self.validate_extraction_historical_playbooks(
                window, manifest["checkpoint"].get("historical_playbooks", {})
            )
            if window.kind == "profile":
                self.validate_extraction_historical_profiles(
                    window, manifest["checkpoint"].get("historical_profiles", {})
                )
            self.validate_extraction_answers(
                manifest["checkpoint"].get("answer_witnesses", {})
            )
            self.validate_extraction_answer_dependencies(
                window, manifest["checkpoint"].get("answer_dependencies", {})
            )
            now = db.now()
            updated = db.query(
                f"UPDATE {db.table('extraction_cursors')} SET retry_at=? "
                "WHERE user_id=? AND kind=? AND project_id=? AND window_id=? "
                "AND attempts=? AND retry_at=? AND last_error IN "
                "('input_budget_exceeded','input_budget_configuration_error') "
                "RETURNING window_id",
                (
                    now,
                    window.user_id,
                    window.kind,
                    window.project_id,
                    window.window_id,
                    expected_attempts,
                    float("inf"),
                ),
            )
            if not updated:
                raise OverflowCheckpointConflictError(
                    "Recovery hold changed or was already re-armed"
                )
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=? "
                "WHERE org_id=? AND user_id=? AND lease_token=?",
                (now, self.org_id, window.user_id, token),
            )

    def rearm_exhausted_extraction(
        self,
        window: Window,
        token: str,
        *,
        expected_attempts: int,
        expected_last_error: str,
    ) -> None:
        """Operator-only re-arm of a cursor parked by the attempt ceiling.

        Sibling of ``recover_extraction_input_budget`` for holds written by
        ``retry_extraction``. The caller must hold the ordinary user lease and
        name the exact parked state it inspected; the attempt count is kept, so
        the re-armed window gets one attempt and a repeat failure parks it
        again with its new locator. Any provider quota the window journals is
        still enforced by the extraction itself. No automatic worker calls this.
        """
        if not is_retry_exhausted(expected_last_error):
            raise OverflowCheckpointConflictError("Re-arm names no exhausted hold")
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            now = db.now()
            updated = db.query(
                f"UPDATE {db.table('extraction_cursors')} SET retry_at=? "
                "WHERE user_id=? AND kind=? AND project_id=? AND window_id=? "
                "AND attempts=? AND retry_at=? AND last_error=? "
                "RETURNING window_id",
                (
                    now,
                    window.user_id,
                    window.kind,
                    window.project_id,
                    window.window_id,
                    expected_attempts,
                    float("inf"),
                    expected_last_error,
                ),
            )
            if not updated:
                raise OverflowCheckpointConflictError(
                    "Exhausted hold changed or was already re-armed"
                )
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=? "
                "WHERE org_id=? AND user_id=? AND lease_token=?",
                (now, self.org_id, window.user_id, token),
            )

    def reset_legacy_extraction_policy(
        self,
        window: Window,
        token: str,
        *,
        expected_revision: int,
        source_digest: str,
        expected_attempts: int,
        expected_last_error: str,
        expected_input_protocol: dict[str, Any] | None = None,
    ) -> None:
        """Operator-only restart of a legacy checkpoint held by a policy mismatch.

        A checkpoint saved before the instruction witness existed cannot prove
        that only extraction context changed, so its pinned policy holds it
        forever. With nothing committed and no continuation in flight, dropping
        the pin and the active child mapping lets the next attempt rerun every
        chunk under the current policy and record the witness. Content-addressed
        ``completed_steps``, attempt receipts and the cursor's attempt count are
        kept, so no quota is refunded. The caller must hold the ordinary user
        lease. No automatic worker calls this operation.
        """
        if expected_last_error not in LEGACY_POLICY_HOLDS:
            raise OverflowCheckpointConflictError("Reset names no configuration hold")
        with self.commit_scope(), self._stream_sql() as db:
            run_id, snapshot, manifest = self._load_locked_extraction_overflow(
                db,
                window,
                token,
                expected_revision=expected_revision,
                source_digest=source_digest,
                expected_input_protocol=expected_input_protocol,
            )
            if not db.query(
                f"SELECT id FROM {db.table('_agent_runs')} "
                "WHERE id=? AND org_id=? AND user_id=? AND status='failed' "
                "AND committed_output IS NULL",
                (run_id, self.org_id, window.user_id),
            ):
                raise OverflowCheckpointConflictError(
                    "Reset parent is not failed without output"
                )
            checkpoint = manifest["checkpoint"]
            if (
                "extraction_instruction_contract" in checkpoint
                or "extraction_policy" not in checkpoint
                or checkpoint.get("active_child")
                or checkpoint.get("waiting_child")
            ):
                raise OverflowCheckpointConflictError(
                    "Reset names no legacy policy checkpoint"
                )
            if len(manifest["attempts"]) >= manifest["attempt_limit"]:
                raise OverflowAttemptBudgetExceededError("Reset has no remaining quota")
            del checkpoint["extraction_policy"]
            checkpoint.pop("extraction_children", None)
            manifest["revision"] += 1
            snapshot["overflow"] = manifest
            db.query(
                f"UPDATE {db.table('_agent_runs')} SET generation_request_snapshot=? "
                "WHERE id=? AND org_id=? AND user_id=?",
                (
                    json.dumps(snapshot, separators=(",", ":")),
                    run_id,
                    self.org_id,
                    window.user_id,
                ),
            )
            now = db.now()
            if not db.query(
                f"UPDATE {db.table('extraction_cursors')} SET retry_at=? "
                "WHERE user_id=? AND kind=? AND project_id=? AND window_id=? "
                "AND attempts=? AND retry_at=? AND last_error=? "
                "RETURNING window_id",
                (
                    now,
                    window.user_id,
                    window.kind,
                    window.project_id,
                    window.window_id,
                    expected_attempts,
                    float("inf"),
                    expected_last_error,
                ),
            ):
                raise OverflowCheckpointConflictError(
                    "Reset hold changed or was already re-armed"
                )
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=? "
                "WHERE org_id=? AND user_id=? AND lease_token=?",
                (now, self.org_id, window.user_id, token),
            )

    def retire_extraction_window(
        self,
        window: Window,
        token: str,
        *,
        expected_attempts: int,
        expected_last_error: str,
    ) -> None:
        """Operator-only close of a parked window that is never extracted itself.

        The cursor advances past the window exactly as a completion would, so
        the user's later inputs are selected next, but nothing is written and no
        derived work or billing effect runs: the window lands in the state an
        acknowledged, skipped effect leaves. As after any completion, an
        overlapping policy (``stride_size < window_size``) still shows up to
        ``window_size - stride_size`` of its last inputs to the next window as
        context; retiring is not erasure, which ``invalidate_extraction`` owns. Like erasure, the parent run is
        cancelled and its staged quotations and continuations are dropped; the
        consumed attempt journal stays as content-free audit data. The caller
        must hold the ordinary user lease and name the exact parked state it
        inspected. The worker closes a capacity hold the same way, without a
        parked state, through ``skip_extraction_window``.
        """
        if not expected_last_error:
            raise OverflowCheckpointConflictError("Retire names no parked hold")
        if window.project_id != (current_project_id() or ""):
            raise LeaseLostError("Extraction project scope changed")
        with self.commit_scope(), self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            self._close_unextracted(
                db,
                window,
                token,
                {"retired": True},
                hold=(
                    "AND attempts=? AND retry_at=? AND last_error=?",
                    (expected_attempts, float("inf"), expected_last_error),
                ),
                cursor_conflict=OverflowCheckpointConflictError(
                    "Retire hold changed or was already released"
                ),
                window_conflict=OverflowCheckpointConflictError(
                    "Retire window is not active"
                ),
            )

    def skip_extraction_window(
        self, window: Window, token: str, reason: str, error: str
    ) -> bool:
        """Close a window the input budget can never fit, so later inputs run.

        Called by the worker for a capacity hold (``input_budget_exceeded``)
        instead of parking the cursor: resending the same window cannot fit, so
        holding it only blocks the user's later learning. The window is closed
        exactly as ``retire_extraction_window`` closes one -- cursor advanced,
        nothing published or billed, the parent run cancelled with its spent
        attempt journal kept -- under the same lease fence, in one transaction.
        Old readers see an ordinary completed window. Its ``effects`` record
        ``skip_reason`` and ``error`` so the learning status reports the request
        as ``skipped`` rather than covered, and so the next window is selected
        without this window's tail as overlap context (``_select``).

        A legacy window with no recorded owner (``org_id`` NULL, immutable) is
        not skipped: closed-window history validates such a window only in the
        exact ACK and retire shapes. It returns False having written nothing,
        and the caller holds it as before, for the operator retire.

        Args:
            window (Window): The active window being skipped.
            token (str): The caller's user lease.
            reason (str): The hold reason; only ``input_budget_exceeded``.
            error (str): ``<ExceptionClass>@<locator>``; never a message.

        Returns:
            bool: True when the window was skipped; False for an unowned legacy
                window, which is left untouched.

        Raises:
            ValueError: For any other reason.
            LeaseLostError: The lease or the cursor's active window changed.
        """
        if reason not in SKIPPABLE_HOLDS:
            raise ValueError("Only a capacity hold skips its window")
        if window.project_id != (current_project_id() or ""):
            raise LeaseLostError("Extraction project scope changed")
        with self.commit_scope(), self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            owner = db.query(
                f"SELECT org_id FROM {db.table('extraction_windows')} "
                "WHERE window_id=? AND user_id=? LIMIT 1",
                (window.window_id, window.user_id),
            )
            if owner and owner[0]["org_id"] is None:
                return False
            self._close_unextracted(
                db,
                window,
                token,
                {"skip_reason": reason, "error": error},
                hold=("", ()),
                cursor_conflict=LeaseLostError("Extraction cursor was superseded"),
                window_conflict=LeaseLostError("Skipped window is not active"),
            )
            return True

    def _close_unextracted(
        self,
        db: StreamSQL,
        window: Window,
        token: str,
        summary: dict[str, Any],
        *,
        hold: tuple[str, tuple[Any, ...]],
        cursor_conflict: Exception,
        window_conflict: Exception,
    ) -> None:
        """Advance the cursor past ``window`` without extracting it.

        The one body shared by retire and skip. The caller holds the fence and
        the commit scope; ``hold`` adds the caller's cursor precondition.
        """
        now = db.now()
        hold_sql, hold_params = hold
        if not db.query(
            f"UPDATE {db.table('extraction_cursors')} SET completed_seq=?,started=1,"
            "window_id=NULL,attempts=0,retry_at=0,last_error=NULL,last_turn=? "
            "WHERE user_id=? AND kind=? AND project_id=? AND window_id=? "
            f"AND completed_seq=? {hold_sql} RETURNING user_id",
            (
                window.end_seq,
                now,
                window.user_id,
                window.kind,
                window.project_id,
                window.window_id,
                window.predecessor,
                *hold_params,
            ),
        ):
            raise cursor_conflict
        effects = {
            "version": 1,
            "skipped": True,
            **summary,
            "billing": None,
            "request_ids": list(
                dict.fromkeys(
                    m["request_id"]
                    for m in window.manifest
                    if m["seq"] > window.predecessor
                )
            ),
        }
        if not db.query(
            f"UPDATE {db.table('extraction_windows')} SET completed=1,completed_at=?,"
            "effects=?,effects_done=1,derived_claimed=1,outcome=NULL,manifest='[]' "
            "WHERE window_id=? AND user_id=? AND completed=0 AND invalidated=0 "
            "RETURNING window_id",
            (now, json.dumps(effects), window.window_id, window.user_id),
        ):
            raise window_conflict
        run_id = f"window:{window.window_id}"
        runs = db.query(
            f"SELECT generation_request_snapshot FROM {db.table('_agent_runs')} "
            "WHERE id=? AND org_id=? AND user_id=?" + db.lock(),
            (run_id, self.org_id, window.user_id),
        )
        if runs:
            snapshot = decoded(runs[0]["generation_request_snapshot"])
            if isinstance(snapshot, dict) and isinstance(
                snapshot.get("overflow"), dict
            ):
                snapshot["overflow"]["checkpoint"] = {"stage": "retired"}
            db.query(
                f"UPDATE {db.table('_agent_runs')} SET generation_request_snapshot=?,"
                "service_config_snapshot='{}',agent_context_snapshot='',"
                "committed_output=NULL,status='cancelled',claimed_by=NULL,"
                "claimed_at=NULL,updated_at=CURRENT_TIMESTAMP "
                "WHERE id=? AND org_id=? AND user_id=? "
                "AND status NOT IN ('finalized','cancelled','expired')",
                (
                    json.dumps(snapshot, separators=(",", ":")),
                    run_id,
                    self.org_id,
                    window.user_id,
                ),
            )
        # Same backlog-clock rule as a completion: progress restarts it
        # unless a sibling cursor is still failing or waiting out a provider.
        db.query(
            f"UPDATE {db.table('learning_work')} SET due_at=0,"
            "pending_since=CASE WHEN pending_since>0 AND NOT EXISTS ("
            f"SELECT 1 FROM {db.table('extraction_cursors')} WHERE user_id=? "
            "AND (attempts>0 OR last_error LIKE ?)"
            ") THEN ? ELSE pending_since END "
            "WHERE org_id=? AND user_id=? AND lease_token=?",
            (
                window.user_id,
                f"{PROVIDER_WAIT_PREFIX}%",
                now,
                self.org_id,
                window.user_id,
                token,
            ),
        )

    def suspend_extraction(self, window: Window, token: str) -> None:
        """Yield saved work without advancing coverage or counting a failure."""
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            if window.project_id != (current_project_id() or ""):
                raise OverflowCheckpointConflictError(
                    "Extraction project scope changed"
                )
            rows = db.query(
                f"UPDATE {db.table('extraction_cursors')} SET retry_at=?,last_turn=? "
                "WHERE user_id=? AND kind=? AND project_id=? AND window_id=? RETURNING user_id",
                (
                    db.now() + 5,
                    db.now(),
                    window.user_id,
                    window.kind,
                    window.project_id,
                    window.window_id,
                ),
            )
            if not rows:
                raise OverflowCheckpointConflictError(
                    "Extraction window is no longer active"
                )
            # Sibling cursors may proceed while this one yields. Releasing the
            # lease also prevents a late timed-out thread reserving another call.
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=0,lease_until=0,lease_token=NULL "
                "WHERE org_id=? AND user_id=? AND lease_token=?",
                (self.org_id, window.user_id, token),
            )

    def _request_admission(
        self, db: StreamSQL, user_id: str, request_id: str
    ) -> dict[str, Any] | None:
        rows = db.query(
            f"SELECT learning_admission FROM {db.table('requests')} WHERE user_id=? AND request_id=?",
            (user_id, request_id),
        )
        return decoded(rows[0]["learning_admission"]) if rows else None

    def extraction_report(
        self, user_id: str, request_id: str
    ) -> tuple[dict[str, Any], dict[str, int]]:
        """Read status and counts using one connection and admission lookup.

        Reporting remains post-commit and best-effort. This shares work, not a
        repeatable-read snapshot: extraction can advance between statements.
        """
        with self._stream_sql(read_only=True) as db:
            snapshot = self._coverage_snapshot(db, user_id, request_id)
            return (
                self._extraction_status(db, user_id, snapshot),
                self._extraction_counts(db, user_id, request_id, snapshot.admission),
            )

    def learning_completion_report(
        self,
        start: float,
        end: float,
        *,
        page_size: int = 100,
        max_requests: int = 10_000,
    ) -> dict[str, Any]:
        """Measure retained admissions in the current project; never read content.

        This operational report is separate from best-effort publish reporting.
        Invalid intervals, incomplete walks and database errors propagate.
        """
        from .learning_completion import completion_report

        with self._stream_sql(read_only=True) as db:
            return completion_report(
                db, start, end, page_size=page_size, max_requests=max_requests
            )

    def extraction_status(self, user_id: str, request_id: str) -> dict[str, Any]:
        with self._stream_sql(read_only=True) as db:
            return self._extraction_status(
                db,
                user_id,
                self._coverage_snapshot(db, user_id, request_id),
            )

    def _coverage_snapshot(
        self, db: StreamSQL, user_id: str, request_id: str
    ) -> CoverageSnapshot:
        admission = self._request_admission(db, user_id, request_id)
        if admission is None:
            return CoverageSnapshot(None, None, [], None, None)
        surviving = db.query(
            f"SELECT MAX(ingestion_seq) AS end_seq FROM {db.table('interactions')} WHERE user_id=? AND request_id=?",
            (user_id, request_id),
        )[0]["end_seq"]
        if surviving is None:
            return CoverageSnapshot(admission, None, [], None, None)
        cursors = db.query(
            f"SELECT kind,completed_seq,retry_at,window_id,project_id,started,last_error FROM {db.table('extraction_cursors')} WHERE user_id=? AND project_id=?",
            (user_id, current_project_id() or ""),
        )
        # Portable backends retain lazy clock/lease reads. Remote overrides can
        # supply both values with their consolidated snapshot statement.
        return CoverageSnapshot(admission, surviving, cursors, None, None, request_id)

    def _skipped_coverage(
        self,
        db: StreamSQL,
        user_id: str,
        admission: dict[str, Any],
        surviving: int,
        kinds: Sequence[str],
        request_id: str | None = None,
    ) -> str | None:
        """The skip reason of a window that closed part of this request unlearned.

        Read only once every required cursor covers the request. Per kind, at
        most one row: the completed windows whose new inputs overlap the
        request's arrival range ``[min_seq, surviving]`` are an ``end_seq``
        range on the completed-window index, bounded above by the first window
        reaching ``surviving``. ``effects`` is read as text so every backend
        filters it without a JSON function. With ``request_id``, the skipped
        window must still hold one of the request's inputs, so erasing the
        skipped part of a request clears the report.
        """
        table = db.table("extraction_windows")
        project = current_project_id() or ""
        low = int(admission["min_seq"])
        surviving_sql, surviving_params = "", ()
        if request_id is not None:
            surviving_sql = (
                f"AND EXISTS(SELECT 1 FROM {db.table('interactions')} i "
                "WHERE i.user_id=w.user_id AND i.request_id=? "
                "AND i.ingestion_seq>w.predecessor AND i.ingestion_seq<=w.end_seq) "
            )
            surviving_params = (request_id,)
        for kind in kinds:
            rows = db.query(
                f"SELECT w.effects FROM {table} w WHERE w.user_id=? AND w.kind=? "
                "AND w.project_id=? AND w.completed=1 AND w.end_seq>=? "
                "AND w.end_seq<=COALESCE("
                f"(SELECT MIN(end_seq) FROM {table} WHERE user_id=? AND kind=? "
                "AND project_id=? AND completed=1 AND end_seq>=?),?) "
                "AND w.predecessor<? AND w.effects_done=1 "
                f"AND CAST(w.effects AS TEXT) LIKE ? {surviving_sql}"
                "ORDER BY w.end_seq LIMIT 1",
                (
                    user_id,
                    kind,
                    project,
                    low,
                    user_id,
                    kind,
                    project,
                    surviving,
                    surviving,
                    surviving,
                    SKIP_EFFECTS_PATTERN,
                    *surviving_params,
                ),
            )
            if rows:
                effects = decoded(rows[0]["effects"])
                reason = (
                    effects.get("skip_reason") if isinstance(effects, dict) else None
                )
                return reason if isinstance(reason, str) else "input_budget_exceeded"
        return None

    def _coverage_ready(
        self, db: StreamSQL, user_id: str, cursor: dict[str, Any]
    ) -> bool:
        return self._select(db, user_id, cursor["kind"], cursor)[0] is not None

    def _extraction_status(
        self, db: StreamSQL, user_id: str, snapshot: CoverageSnapshot
    ) -> dict[str, Any]:
        admission, surviving = snapshot.admission, snapshot.surviving
        if admission is None:
            return {"status": "not_tracked", "reason": "before_cutover"}
        if surviving is None:
            return {
                "status": "done",
                "reason": "inputs_erased"
                if admission["max_seq"] >= admission["min_seq"]
                else "not_applicable",
            }
        by_kind = {c["kind"]: c for c in snapshot.cursors}
        required = [kind for kind in KINDS if admission.get(kind, {}).get("eligible")]
        missing = [kind for kind in required if kind not in by_kind]
        if missing:
            return {"status": "pending", "reason": "cursor_unavailable"}
        pending = [
            by_kind[kind]
            for kind in required
            if int(by_kind[kind]["completed_seq"]) < int(surviving)
        ]
        if not pending:
            skipped = self._skipped_coverage(
                db, user_id, admission, surviving, required, snapshot.request_id
            )
            if skipped is not None:
                return {"status": "skipped", "reason": skipped}
            return {
                "status": "done",
                "reason": "covered" if required else "not_applicable",
            }
        for cursor in pending:
            if cursor.get("last_error") in {
                "input_budget_exceeded",
                "input_budget_configuration_error",
            }:
                return {"status": "failed", "reason": cursor["last_error"]}
            # Fixed reason only: the stored locator is operator detail. Checked
            # before any ``retry_at`` comparison, which a JSON snapshot may
            # carry as the string "Infinity" for a parked cursor.
            if is_retry_exhausted(cursor.get("last_error")):
                return {"status": "failed", "reason": "retry_exhausted"}
        now = snapshot.now if snapshot.now is not None else db.now()
        if any(c["retry_at"] > now for c in pending):
            return {"status": "pending", "reason": "retrying"}
        lease_until = snapshot.lease_until
        if lease_until is None:
            work = db.query(
                f"SELECT lease_until FROM {db.table('learning_work')} WHERE org_id=? AND user_id=?",
                (self.org_id, user_id),
            )
            lease_until = work[0]["lease_until"] if work else 0
        if any(c["window_id"] for c in pending) and lease_until > now:
            return {"status": "processing", "reason": "extracting"}
        if any(c["window_id"] or self._coverage_ready(db, user_id, c) for c in pending):
            return {"status": "pending", "reason": "queued"}
        return {"status": "pending", "reason": "waiting_for_window"}

    def list_extraction_orgs(self) -> list[str]:
        with self._stream_sql(read_only=True, coordination=True) as db:
            now = db.now()
            return [
                row["org_id"]
                for row in db.query(
                    f"SELECT DISTINCT org_id FROM {db.table('learning_work')} WHERE due_at<=? AND lease_until<=? ORDER BY org_id",
                    (now, now),
                )
            ]

    def oldest_extraction_backlog_age(self) -> float | None:
        """Seconds the longest-stalled user has had work DUE without progress.

        ``pending_since`` is set by the first admission after a drain, restarted
        by every completed window (``complete_extraction``), and cleared when
        nothing is left. Measuring "since the queue was last empty" instead
        alarmed on any user who publishes faster than the queue ever drains.
        Work held only by an idle-finalization deadline parks the clock at that
        deadline, so scheduled work is not late until it is due; a retry
        backoff never moves it, so a repeatedly failing item keeps aging
        (``prepare_extraction``). A clock parked in the future reads as 0.

        Non-goals: a user who progresses but falls further behind does not age
        here; a failing sibling cursor blocks the restart only within the
        project scope the completion runs under.

        Returns:
            float | None: The age in seconds, or None when no work is pending.
        """
        with self._stream_sql(read_only=True, coordination=True) as db:
            first = db.query(
                f"SELECT MIN(pending_since) AS oldest FROM {db.table('learning_work')} WHERE pending_since>0"
            )[0]["oldest"]
            return max(0, db.now() - float(first)) if first is not None else None

    def pending_extraction_effects(
        self, limit: int = 1, *, user_id: str | None = None, token: str | None = None
    ) -> list[tuple[Window, dict[str, Any]]]:
        with self._stream_sql(discovery=True) as db:
            if token is not None and user_id is not None:
                self._fence(db, user_id, token)
            return [
                (Window.from_row(row), decoded(row["effects"]))
                for row in db.query(
                    f"SELECT * FROM {db.table('extraction_windows')} WHERE completed=1 AND effects_done=0 AND effects_retry_at<=? AND (? IS NULL OR user_id=?) LIMIT ?",
                    (db.now(), user_id, user_id, limit),
                )
            ]

    def claim_extraction_derived(self, window: Window, token: str) -> bool:
        """At-most-once handoff to the existing best-effort derived schedulers.

        Billing and run finalization must succeed first. A subsequent ack/retry
        cannot reschedule a winner's optimization, aggregation or tagging.
        """
        with self._stream_sql() as db:
            self._fence_extraction_effects(db, window.window_id, window.user_id, token)
            claimed = bool(
                db.query(
                    f"UPDATE {db.table('extraction_windows')} SET derived_claimed=1 WHERE window_id=? AND completed=1 AND derived_claimed=0 RETURNING window_id",
                    (window.window_id,),
                )
            )
            if not claimed:
                self._assert_extraction_effects_present(
                    db, window.window_id, window.user_id
                )
            return claimed

    def _assert_extraction_effects_present(
        self, db: StreamSQL, window_id: str, user_id: str
    ) -> None:
        if not db.query(
            f"SELECT window_id FROM {db.table('extraction_windows')} "
            "WHERE window_id=? AND user_id=?",
            (window_id, user_id),
        ):
            raise WindowEffectsDeletedError("Extraction effects were erased")

    def _fence_extraction_effects(
        self, db: StreamSQL, window_id: str, user_id: str, token: str
    ) -> None:
        try:
            self._fence(db, user_id, token)
        except LeaseLostError:
            # Erasure deletes the immutable window and then the global owner.
            # Only proven window deletion is cancellation; a surviving window
            # retains its lease failure, and query failures still propagate.
            self._assert_extraction_effects_present(db, window_id, user_id)
            raise

    def ack_extraction_effects(
        self,
        window_id: str,
        *,
        user_id: str | None = None,
        token: str | None = None,
        delivered_billing: dict[str, Any] | None = None,
    ) -> None:
        fenced = token is not None and user_id is not None
        with self._stream_sql() as db:
            if token is not None and user_id is not None:
                self._fence_extraction_effects(db, window_id, user_id, token)
            rows = db.query(
                f"SELECT effects, effects_done, completed, invalidated, derived_claimed, "
                "org_id, user_id, project_id, kind "
                f"FROM {db.table('extraction_windows')} WHERE window_id=?" + db.lock(),
                (window_id,),
            )
            if not rows:
                if fenced:
                    raise WindowEffectsDeletedError("Extraction effects were erased")
                return
            row = rows[0]
            if row["effects_done"]:
                return
            effects = decoded(row["effects"]) or {}
            retained_billing = effects.get("billing")
            summary = {
                "version": 1,
                "skipped": True,
                "billing": retained_billing,
                "request_ids": effects.get("request_ids", []),
            }
            run_id = f"window:{window_id}"
            if (
                fenced
                and row["org_id"] == self.org_id
                and row["user_id"] == user_id
                and row["project_id"] == (current_project_id() or "")
                and row["completed"]
                and not row["invalidated"]
                and row["derived_claimed"]
                and effects.get("extraction_run_ids") == [run_id]
                and isinstance(delivered_billing, dict)
                and isinstance(retained_billing, dict)
                and delivered_billing == retained_billing
            ):
                from reflexio.server.services.extraction.publication_receipts import (
                    window_delivery_facts,
                )

                try:
                    window_delivery_facts(row["kind"], delivered_billing)
                    window_delivery_facts(row["kind"], retained_billing)
                except ValueError:
                    # Compact the ACK as before, but do not prove closure.
                    pass
                else:
                    summary["acknowledged_window_run_id"] = run_id
            db.query(
                f"UPDATE {db.table('extraction_windows')} SET effects_done=1,outcome=NULL,effects=?,manifest='[]' WHERE window_id=?",
                (json.dumps(summary), window_id),
            )

    def invalidate_extraction(self, window: Window, token: str) -> None:
        """Explicit erasure invalidates compute; surviving inputs are selected anew."""
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            runs = db.query(
                f"SELECT generation_request_snapshot FROM {db.table('_agent_runs')} "
                "WHERE id=? AND org_id=? AND user_id=?" + db.lock(),
                (f"window:{window.window_id}", self.org_id, window.user_id),
            )
            if runs:
                snapshot = decoded(runs[0]["generation_request_snapshot"])
                manifest = snapshot.get("overflow")
                if isinstance(manifest, dict):
                    # Cancellation must remove staged customer quotations and
                    # continuations, not merely make them undispatchable. Keep
                    # consumed quota/observed usage as content-free audit data.
                    manifest["checkpoint"] = {"stage": "invalidated"}
                    db.query(
                        f"UPDATE {db.table('_agent_runs')} SET generation_request_snapshot=?,"
                        "service_config_snapshot='{}',agent_context_snapshot='',committed_output=NULL "
                        "WHERE id=? AND org_id=? AND user_id=? AND status!='finalized'",
                        (
                            json.dumps(snapshot, separators=(",", ":")),
                            f"window:{window.window_id}",
                            self.org_id,
                            window.user_id,
                        ),
                    )
            db.query(
                f"UPDATE {db.table('extraction_cursors')} SET window_id=NULL WHERE window_id=?",
                (window.window_id,),
            )
            db.query(
                f"UPDATE {db.table('_agent_runs')} SET status='cancelled',"
                "claimed_by=NULL,claimed_at=NULL,updated_at=CURRENT_TIMESTAMP "
                "WHERE id=? AND status NOT IN ('finalized','cancelled','expired')",
                (f"window:{window.window_id}",),
            )
            db.query(
                f"DELETE FROM {db.table('extraction_windows')} WHERE window_id=? AND completed=0",
                (window.window_id,),
            )
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=0,lease_until=0,lease_token=NULL WHERE org_id=? AND user_id=?",
                (self.org_id, window.user_id),
            )

    def retry_extraction_effects(self, window: Window) -> None:
        with self._stream_sql() as db:
            due = db.now() + 5
            db.query(
                f"UPDATE {db.table('extraction_windows')} SET effects_retry_at=? WHERE window_id=?",
                (due, window.window_id),
            )
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=MIN(due_at,?) WHERE org_id=? AND user_id=?",
                (due, self.org_id, window.user_id),
            )

    def extraction_counts(self, user_id: str, request_id: str) -> dict[str, int]:
        with self._stream_sql(read_only=True) as db:
            return self._extraction_counts(
                db,
                user_id,
                request_id,
                self._request_admission(db, user_id, request_id),
            )

    def _extraction_counts(
        self,
        db: StreamSQL,
        user_id: str,
        request_id: str,
        admission: dict[str, Any] | None,
    ) -> dict[str, int]:
        result = {"profile": 0, "playbook": 0}
        if admission is None:
            return result
        after = ""
        while True:
            rows = db.query(
                f"SELECT window_id,kind,effects FROM {db.table('extraction_windows')} "
                "WHERE user_id=? AND project_id=? AND completed=1 AND predecessor<? AND end_seq>=? "
                "AND window_id>? ORDER BY window_id LIMIT 200",
                (
                    user_id,
                    current_project_id() or "",
                    admission["max_seq"],
                    admission["min_seq"],
                    after,
                ),
            )
            if not rows:
                return result
            for row in rows:
                effect = decoded(row["effects"])
                if (
                    effect
                    and effect.get("billing")
                    and request_id in effect.get("request_ids", [])
                    and admission.get(row["kind"], {}).get("eligible")
                ):
                    result[row["kind"]] += len(effect["billing"]["ids"])
            # StreamSQL executes native SQL (never PostgREST), so LIMIT 200
            # cannot be shortened by an HTTP server row cap.
            if len(rows) < 200:
                return result
            after = rows[-1]["window_id"]

    def filter_extraction_retention(
        self, target: str, keys: list[tuple[Any, ...]]
    ) -> list[tuple[Any, ...]]:
        """Keep unfinished inputs and the last complete overlap context.

        Only ordinary row-count retention calls this. Explicit deletion never
        does; the window executor revalidates its manifest before committing.
        """
        if target not in {"interactions", "requests"}:
            return keys
        with self._stream_sql(read_only=True) as db:
            floors: dict[str, int] = {}
            for cursor in db.query(f"SELECT * FROM {db.table('extraction_cursors')}"):
                user, kind, project = (
                    cursor["user_id"],
                    cursor["kind"],
                    cursor["project_id"],
                )
                first = self._inputs(db, user, kind, 0, 1, project_id=project)
                if not first:
                    continue
                after = int(cursor["completed_seq"])
                floor = int(first[0]["ingestion_seq"])
                if after:
                    receipt = db.query(
                        f"SELECT policy FROM {db.table('extraction_windows')} WHERE user_id=? AND kind=? AND project_id=? AND end_seq=? AND completed=1",
                        (user, kind, project, after),
                    )
                    if receipt:
                        width = int(decoded(receipt[0]["policy"])["window_size"])
                        context = self._inputs(
                            db,
                            user,
                            kind,
                            after,
                            width,
                            project_id=project,
                            context=True,
                        )
                        if context:
                            floor = int(context[0]["ingestion_seq"])
                floors[user] = min(floors.get(user, floor), floor)
            protected = set()
            for row in db.query(
                f"SELECT manifest FROM {db.table('extraction_windows')} WHERE completed=0 OR effects_done=0"
            ):
                for item in decoded(row["manifest"]):
                    protected.add(
                        item["interaction_id"]
                        if target == "interactions"
                        else item["request_id"]
                    )
            id_column = "interaction_id" if target == "interactions" else "request_id"
            # Bounded chunks keep parameter counts and SQL text bounded.
            candidates = [key[0] for key in keys]
            for offset in range(0, len(candidates), 400):
                ids = candidates[offset : offset + 400]
                placeholders = ",".join("?" for _ in ids)
                for row in db.query(
                    f"SELECT interaction_id,request_id,user_id,ingestion_seq FROM {db.table('interactions')} WHERE {id_column} IN ({placeholders})",
                    tuple(ids),
                ):
                    if (
                        row["ingestion_seq"] is not None
                        and row["user_id"] in floors
                        and row["ingestion_seq"] >= floors[row["user_id"]]
                    ):
                        protected.add(row[id_column])
            return [key for key in keys if key[0] not in protected]

    def begin_extraction_resume(
        self, run_id: str, claimed_by: str, claimed_at: str
    ) -> int | None:
        """Count an actual resume attempt after its user lease is acquired.

        The caller fences the user lease in the enclosing commit scope. A claim
        lost while waiting cannot spend an attempt belonging to a new owner.
        """
        with self._stream_sql() as db:
            rows = db.query(
                f"UPDATE {db.table('_agent_runs')} SET resume_attempts=resume_attempts+1 "
                "WHERE id=? AND status='resuming' AND claimed_by=? AND claimed_at=? "
                "RETURNING resume_attempts",
                (run_id, claimed_by, claimed_at),
            )
            return int(rows[0]["resume_attempts"]) if rows else None

    def defer_extraction_resume(
        self,
        run_id: str,
        claimed_by: str,
        claimed_at: str,
        attempt_count: int,
        next_resume_at: str,
        *,
        last_error: str = "ReadinessUnavailableError",
    ) -> bool:
        """Refund one infrastructure deferral under the same fenced user lease.

        Claim, status and attempt checks prevent stale owners or repeated calls
        from refunding another execution attempt. No agent output is discarded.
        ``last_error`` names the infrastructure that deferred it (readiness, or
        an unavailable provider), never a message.
        """
        with self._stream_sql() as db:
            rows = db.query(
                f"UPDATE {db.table('_agent_runs')} SET resume_attempts=resume_attempts-1, "
                "status='resume_ready', next_resume_at=?, updated_at=?, last_error=? "
                "WHERE id=? AND status='resuming' AND claimed_by=? AND claimed_at=? "
                "AND resume_attempts=? AND resume_attempts>0 RETURNING id",
                (
                    next_resume_at,
                    datetime.now(UTC).isoformat(),
                    last_error,
                    run_id,
                    claimed_by,
                    claimed_at,
                    attempt_count,
                ),
            )
            return bool(rows)

    def claim_user_extraction(
        self, user_id: str, owner: str, seconds: int
    ) -> str | None:
        """Manual/resume operations share automatic extraction's user lease."""
        # Keep the stream lock, clock and token assignment on one transaction.
        with self.commit_scope(), self._stream_sql() as db:
            self.lock_extraction_stream(user_id)
            _require_learning_claim_db(db, org_id=self.org_id, user_id=user_id)
            token = uuid.uuid4().hex
            now = db.now()
            with db.user_work_claim_protocol():
                rows = db.query(
                    f"UPDATE {db.table('learning_work')} SET lease_token=?,lease_owner=?,lease_until=? "
                    "WHERE org_id=? AND user_id=? AND lease_until<=? RETURNING user_id",
                    (token, owner, now + seconds, self.org_id, user_id, now),
                )
            return token if rows else None

    def release_user_extraction(self, user_id: str, token: str) -> None:
        with self._stream_sql(coordination=True) as db:
            db.query(
                f"UPDATE {db.table('learning_work')} SET lease_token=NULL,lease_until=0 "
                "WHERE org_id=? AND user_id=? AND lease_token=?",
                (self.org_id, user_id, token),
            )

    def yield_extraction_turn(self, user_id: str, token: str) -> None:
        """Release a busy writer's turn without changing its window or budget."""
        with self._stream_sql(coordination=True) as db:
            self._fence(db, user_id, token)
            now = db.now()
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=?,last_turn=?,"
                "lease_token=NULL,lease_until=0 WHERE org_id=? AND user_id=? AND lease_token=?",
                (now, now, self.org_id, user_id, token),
            )

    def defer_extraction_setup(self, user_id: str, token: str) -> None:
        with self._stream_sql(coordination=True) as db:
            db.query(
                f"UPDATE {db.table('learning_work')} SET due_at=? "
                "WHERE org_id=? AND user_id=? AND lease_token=?",
                (db.now() + 5, self.org_id, user_id, token),
            )

    def fence_user_extraction(self, user_id: str, token: str) -> None:
        with self._stream_sql(coordination=True) as db:
            self._fence(db, user_id, token)

    def adopt_extraction_overflow(
        self,
        window: Window,
        token: str,
        *,
        source_digest: str,
        source_digests: dict[str, str],
        manifest: dict[str, Any],
    ) -> dict[str, Any]:
        """Adopt verified saved output without manufacturing historical witnesses.

        Caller holds commit_scope and full source locks. Original interaction
        witnesses must already exist on the saved parent; a missing legacy
        witness remains a refusal, never a backfill from today's source.
        """
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            if window.project_id != (current_project_id() or ""):
                raise OverflowCheckpointConflictError(
                    "Extraction project scope changed"
                )
            windows = db.query(
                f"SELECT completed,invalidated FROM {db.table('extraction_windows')} "
                "WHERE window_id=? AND user_id=? AND kind=? AND project_id=?"
                + db.validation_lock(),
                (window.window_id, window.user_id, window.kind, window.project_id),
            )
            if not windows or windows[0]["completed"] or windows[0]["invalidated"]:
                raise WindowInputsDeletedError(
                    "Extraction coordinator is no longer active"
                )
            rows = db.query(
                f"SELECT generation_request_snapshot,status,committed_output,request_id,agent_version FROM {db.table('_agent_runs')} "
                "WHERE id=? AND org_id=? AND user_id=? AND extractor_kind=?"
                + db.validation_lock(),
                (
                    f"window:{window.window_id}",
                    self.org_id,
                    window.user_id,
                    window.kind,
                ),
            )
            if not rows:
                raise OverflowCheckpointConflictError(
                    "Saved extraction parent is unavailable"
                )
            snapshot = decoded(rows[0]["generation_request_snapshot"])
            existing = snapshot.get("overflow")
            if "overflow" in snapshot:
                existing = validate_extraction_overflow_manifest(existing)
                _validate_package_parent_scope(existing, self.org_id, window, rows[0])
                if existing.get("source_digest") != source_digest:
                    raise OverflowCheckpointConflictError(
                        "Extraction source binding changed"
                    )
                if (manifest.get("version") == 2 or existing["version"] == 2) and (
                    manifest.get("version") != existing["version"]
                    or manifest.get("input_protocol") != existing.get("input_protocol")
                ):
                    raise OverflowCheckpointConflictError(
                        "Frozen package protocol changed"
                    )
                return existing
            if (
                rows[0]["status"] != "agent_completed"
                or rows[0]["committed_output"] is None
                or not source_digests
                or snapshot.get("source_interaction_digests") != source_digests
                or snapshot.get("source_interaction_ids")
                != [item["interaction_id"] for item in window.manifest]
                or manifest.get("version") != 1
                or manifest.get("source_digest") != source_digest
                or manifest.get("revision") != 0
                or manifest.get("attempts") != []
                or manifest.get("attempt_limit") != 128
            ):
                raise OverflowCheckpointConflictError(
                    "Saved extraction lacks matching original evidence"
                )
            snapshot["overflow"] = manifest
            from reflexio.server.services.extraction.overflow_coordinator import (
                legacy_observed_usage,
            )

            if manifest.get("legacy_observed_usage") != legacy_observed_usage(
                decoded(rows[0]["committed_output"])
            ):
                raise OverflowCheckpointConflictError(
                    "Historical observed usage changed"
                )
            db.query(
                f"UPDATE {db.table('_agent_runs')} SET generation_request_snapshot=? WHERE id=? AND org_id=? AND user_id=?",
                (
                    json.dumps(snapshot, separators=(",", ":")),
                    f"window:{window.window_id}",
                    self.org_id,
                    window.user_id,
                ),
            )
            return manifest

    def _load_locked_extraction_overflow(
        self,
        db: StreamSQL,
        window: Window,
        token: str,
        *,
        expected_revision: int,
        source_digest: str,
        expected_input_protocol: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """One authority check shared by mutation and cache-only validation."""
        self._fence(db, window.user_id, token)
        if window.project_id != (current_project_id() or ""):
            raise OverflowCheckpointConflictError("Extraction project scope changed")
        windows = db.query(
            f"SELECT invalidated,completed FROM {db.table('extraction_windows')} "
            "WHERE window_id=? AND user_id=? AND kind=? AND project_id=?"
            + db.validation_lock(),
            (window.window_id, window.user_id, window.kind, window.project_id),
        )
        if not windows or windows[0]["invalidated"] or windows[0]["completed"]:
            raise WindowInputsDeletedError("Extraction coordinator is no longer active")
        run_id = f"window:{window.window_id}"
        rows = db.query(
            f"SELECT generation_request_snapshot,status,request_id,agent_version FROM {db.table('_agent_runs')} "
            "WHERE id=? AND org_id=? AND user_id=? AND extractor_kind=?"
            + db.validation_lock(),
            (run_id, self.org_id, window.user_id, window.kind),
        )
        if not rows or rows[0]["status"] in ("cancelled", "expired", "finalized"):
            raise OverflowCheckpointConflictError(
                "Extraction coordinator is unavailable"
            )
        snapshot = decoded(rows[0]["generation_request_snapshot"])
        manifest = validate_extraction_overflow_manifest(snapshot.get("overflow"))
        _validate_package_parent_scope(manifest, self.org_id, window, rows[0])
        if (
            manifest.get("revision") != expected_revision
            or manifest.get("source_digest") != source_digest
            or (
                manifest["version"] == 2
                and manifest["input_protocol"] != expected_input_protocol
            )
            or (manifest["version"] == 1 and expected_input_protocol is not None)
        ):
            raise OverflowCheckpointConflictError(
                "Extraction checkpoint binding changed"
            )
        return run_id, snapshot, manifest

    def validate_extraction_overflow(
        self,
        window: Window,
        token: str,
        *,
        expected_revision: int,
        source_digest: str,
        expected_input_protocol: dict[str, Any] | None = None,
    ) -> None:
        """Lock and validate current parent authority without changing its ledger.

        Use inside the caller's short commit scope alongside input validation.
        Cached and passthrough work obey the same active window, project, parent
        status and immutable descriptor/revision checks as paid reservations.
        """
        with self._stream_sql() as db:
            self._load_locked_extraction_overflow(
                db,
                window,
                token,
                expected_revision=expected_revision,
                source_digest=source_digest,
                expected_input_protocol=expected_input_protocol,
            )

    def checkpoint_extraction_overflow(
        self,
        window: Window,
        token: str,
        *,
        expected_revision: int,
        source_digest: str,
        expected_input_protocol: dict[str, Any] | None = None,
        checkpoint: dict[str, Any] | None = None,
        reserve_attempt_id: str | None = None,
        reserve_attempt_stage: str | None = None,
        minimum_remaining_attempts: int = 0,
        observed_attempt: dict[str, Any] | None = None,
        released_attempt_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically advance one scoped coordinator.

        The initial manifest is captured when the existing window agent-run is
        created. Only this method changes its checkpoint/attempt journal. A
        reservation is durable before provider dispatch; a crash leaves its
        usage unknown and never makes that attempt available again. The one
        refund is ``released_attempt_id``: an attempt the provider could not
        serve during an outage (:func:`release_unanswered_attempt`).
        """
        with self._stream_sql() as db:
            run_id, snapshot, manifest = self._load_locked_extraction_overflow(
                db,
                window,
                token,
                expected_revision=expected_revision,
                source_digest=source_digest,
                expected_input_protocol=expected_input_protocol,
            )
            if released_attempt_id is not None:
                release_unanswered_attempt(
                    manifest,
                    released_attempt_id,
                    alone=checkpoint is None
                    and reserve_attempt_id is None
                    and observed_attempt is None,
                )
            attempts = manifest["attempts"]
            if manifest["version"] == 1 and (
                reserve_attempt_stage is not None or minimum_remaining_attempts != 0
            ):
                raise OverflowCheckpointConflictError(
                    "Legacy attempt attribution changed"
                )
            if reserve_attempt_id is None and (
                reserve_attempt_stage is not None or minimum_remaining_attempts != 0
            ):
                raise OverflowCheckpointConflictError(
                    "Stage budget lacks a reservation"
                )
            if reserve_attempt_id is not None:
                if not reserve_attempt_id or any(
                    a["id"] == reserve_attempt_id for a in attempts
                ):
                    raise OverflowCheckpointConflictError(
                        "Provider attempt identity already reserved"
                    )
                if len(attempts) >= manifest["attempt_limit"]:
                    raise OverflowAttemptBudgetExceededError(
                        "Extraction provider attempt budget exhausted"
                    )
                attempt_record = {
                    "id": reserve_attempt_id,
                    "usage": None,
                    "model_provenance": None,
                }
                attempt_record.update(
                    _package_attempt_stage(
                        manifest, reserve_attempt_stage, minimum_remaining_attempts
                    )
                )
                attempts.append(attempt_record)
            if observed_attempt is not None:
                matches = [a for a in attempts if a["id"] == observed_attempt.get("id")]
                if len(matches) != 1:
                    raise OverflowCheckpointConflictError(
                        "Provider usage lacks a reservation"
                    )
                attempt = matches[0]
                if (
                    manifest["version"] == 2
                    and "stage" in observed_attempt
                    and observed_attempt["stage"] != attempt["stage"]
                ):
                    raise OverflowCheckpointConflictError(
                        "Provider attempt stage is immutable"
                    )
                usage = observed_attempt.get("usage")
                if not isinstance(usage, dict):
                    raise ValueError("Invalid provider usage observation")
                provenance = observed_attempt.get("model_provenance")
                if attempt["usage"] is not None and (
                    attempt["usage"] != usage
                    or attempt["model_provenance"] != provenance
                ):
                    raise OverflowCheckpointConflictError(
                        "Observed provider usage is immutable"
                    )
                attempt["usage"], attempt["model_provenance"] = usage, provenance
            if checkpoint is not None:
                validate_extraction_overflow_manifest(
                    {**manifest, "checkpoint": checkpoint}
                )
                from reflexio.server.services.extraction.reconciliation_journal import (
                    validate_advance,
                )

                try:
                    validate_advance(manifest["checkpoint"], checkpoint)
                except (ValueError, KeyError, TypeError) as exc:
                    raise OverflowCheckpointConflictError(
                        "Reconciliation source journal is immutable"
                    ) from exc
                previous_steps = manifest.get("checkpoint", {}).get(
                    "completed_steps", {}
                )
                if manifest["version"] == 2:
                    _validate_frozen_profile_checkpoint(
                        manifest["checkpoint"], checkpoint
                    )
                    previous_bindings = manifest["checkpoint"].get(
                        "profile_attempt_bindings", {}
                    )
                    next_bindings = checkpoint.get("profile_attempt_bindings", {})
                    if any(
                        next_bindings.get(key) != value
                        for key, value in previous_bindings.items()
                    ):
                        raise OverflowCheckpointConflictError(
                            "Profile attempt binding is immutable"
                        )
                next_steps = checkpoint.get("completed_steps", {})
                if (
                    not isinstance(next_steps, dict)
                    or len(next_steps) > 128
                    or any(
                        next_steps.get(key) != value
                        for key, value in previous_steps.items()
                    )
                ):
                    raise OverflowCheckpointConflictError(
                        "Completed extraction steps cannot be changed or removed"
                    )
                previous_history = manifest.get("checkpoint", {}).get(
                    "historical_chunks", {}
                )
                next_history = checkpoint.get("historical_chunks", {})
                source_count = _validate_overflow_repartition(manifest, checkpoint)
                if (
                    not isinstance(next_history, dict)
                    or any(
                        next_history.get(key) != value
                        for key, value in previous_history.items()
                    )
                    or any(
                        not isinstance(value, list) for value in next_history.values()
                    )
                    or source_count + sum(map(len, next_history.values())) > 48
                ):
                    raise OverflowCheckpointConflictError(
                        "Historical coverage cannot be changed, removed or exceed chunk capacity"
                    )
                schema_name = checkpoint.get("output_schema_name")
                previous_schema = manifest.get("checkpoint", {}).get(
                    "output_schema_name"
                )
                parent_schema = snapshot.get("output_schema_name")
                if (
                    (previous_schema is not None and schema_name != previous_schema)
                    or (
                        schema_name is not None
                        and (not isinstance(schema_name, str) or not schema_name)
                    )
                    or (
                        schema_name is not None
                        and parent_schema is not None
                        and schema_name != parent_schema
                    )
                ):
                    raise OverflowCheckpointConflictError(
                        "Extraction output schema is immutable"
                    )
                if schema_name is not None:
                    snapshot["output_schema_name"] = schema_name
                manifest["checkpoint"] = checkpoint
            validate_extraction_overflow_manifest(manifest)
            manifest["revision"] += 1
            db.query(
                f"UPDATE {db.table('_agent_runs')} SET generation_request_snapshot=? WHERE id=? AND org_id=? AND user_id=?",
                (
                    json.dumps(snapshot, separators=(",", ":")),
                    run_id,
                    self.org_id,
                    window.user_id,
                ),
            )
            return manifest

    def validate_extraction_inputs(self, window: Window) -> None:
        with self._stream_sql() as db:
            expected = {m["interaction_id"]: m["seq"] for m in window.manifest}
            placeholders = ",".join("?" for _ in expected)
            if not expected:
                raise WindowInputsDeletedError("Window inputs were erased")
            rows = db.query(
                f"SELECT i.interaction_id,i.ingestion_seq FROM {db.table('interactions')} i "
                f"JOIN {db.table('requests')} r ON i.request_id=r.request_id AND i.user_id=r.user_id "
                f"WHERE i.user_id=? AND {db.project_filter()} AND i.interaction_id IN ({placeholders})"
                + db.input_lock(),
                (window.user_id, window.project_id, *expected),
            )
            if {
                row["interaction_id"]: row["ingestion_seq"] for row in rows
            } != expected:
                raise WindowInputsDeletedError("Window inputs were erased")

    def _lock_historical_rows(
        self,
        db: StreamSQL,
        *,
        user_id: str,
        project_id: str,
        profiles: dict[str, str],
        playbooks: dict[str, str],
    ) -> int | None:
        """Lock the actual positive historical inputs, never a whole search result."""
        from reflexio.server.llm.input_budget import (
            ComputationEvidenceChangedError,
            ExtractionInputIntegrityError,
        )
        from reflexio.server.services.extraction.profile_package_state import (
            PROFILE_WITNESS_FIELDS,
            profile_row_witness,
        )
        from reflexio.server.services.playbook.components.overflow_evidence import (
            HISTORICAL_PLAYBOOK_FIELDS,
            historical_playbook_row_digest,
        )

        deadline: int | None = None
        now = int(db.now())
        for kind, witnesses, table, key, columns, digest in (
            (
                "profile",
                profiles,
                "profiles",
                "profile_id",
                PROFILE_WITNESS_FIELDS,
                profile_row_witness,
            ),
            (
                "playbook",
                playbooks,
                "user_playbooks",
                "user_playbook_id",
                HISTORICAL_PLAYBOOK_FIELDS,
                historical_playbook_row_digest,
            ),
        ):
            if not witnesses:
                continue
            try:
                identities = (
                    sorted(witnesses)
                    if kind == "profile"
                    else sorted(witnesses, key=int)
                )
                observed = {}
                for start in range(0, len(identities), _OWNER_PROOF_PAGE_SIZE):
                    batch = identities[start : start + _OWNER_PROOF_PAGE_SIZE]
                    bound_ids = (
                        batch
                        if kind == "profile"
                        else [int(identity) for identity in batch]
                    )
                    placeholders = ",".join("?" for _ in batch)
                    lifetime = (
                        " AND expiration_timestamp>=?" if kind == "profile" else ""
                    )
                    rows = db.query(
                        f"SELECT {','.join(columns)} FROM {db.table(table)} r "
                        f"WHERE user_id=? AND {db.project_filter()} AND {key} IN ({placeholders}) "
                        "AND status IS NULL AND merged_into IS NULL AND superseded_by IS NULL AND retired_at IS NULL"
                        + lifetime
                        + f" ORDER BY {key} LIMIT {_OWNER_PROOF_PAGE_SIZE}"
                        + db.validation_lock(),
                        (
                            user_id,
                            project_id,
                            *bound_ids,
                            *((now,) if kind == "profile" else ()),
                        ),
                    )
                    for row in rows:
                        observed[str(row[key])] = digest(row)
                        if kind == "profile":
                            expires = int(row["expiration_timestamp"])
                            deadline = (
                                expires if deadline is None else min(deadline, expires)
                            )
            except (KeyError, TypeError, ValueError):
                raise ExtractionInputIntegrityError(
                    f"Historical {kind} is malformed"
                ) from None
            if observed != witnesses:
                if kind == "playbook":
                    raise ComputationEvidenceChangedError(
                        "Historical playbook changed after computation"
                    )
                raise ExtractionInputIntegrityError(
                    "Historical profile changed after computation"
                )
        return deadline

    def validate_agent_history_inputs(
        self, run: AgentRunRecord, profiles: dict[str, str], playbooks: dict[str, str]
    ) -> int | None:
        """Validate retained history before a model call or inside publication.

        Returns the earliest locked profile lifetime for the publisher's final
        clock check, including after its own supersession writes change old rows.
        """
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
        from reflexio.server.services.durable_learning.user_lease import (
            owned_agent_run_write,
        )
        from reflexio.server.services.storage.storage_base import BaseStorage

        output = deepcopy(run.committed_output)
        if (
            output is not None and not isinstance(output, dict)
        ) or not run.binding.user_id:
            raise ExtractionInputIntegrityError(
                "Historical execution binding unavailable"
            )
        with (
            owned_agent_run_write(cast(BaseStorage, self), run),
            self._stream_sql() as db,
        ):
            self._require_current_agent_output(db, run, output)
            return self._lock_historical_rows(
                db,
                user_id=run.binding.user_id,
                project_id=current_project_id() or "",
                profiles=profiles,
                playbooks=playbooks,
            )

    def validate_extraction_historical_playbooks(
        self, window: Window, witnesses: dict[str, str]
    ) -> None:
        """Preserve the protected window's scope/cap and changed-evidence outcome."""
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError

        if not witnesses:
            return
        if len(witnesses) > 128 or window.project_id != (current_project_id() or ""):
            raise ExtractionInputIntegrityError("Historical playbook scope changed")
        with self._stream_sql() as db:
            self._lock_historical_rows(
                db,
                user_id=window.user_id,
                project_id=window.project_id,
                profiles={},
                playbooks=witnesses,
            )

    def validate_extraction_historical_profiles(
        self, window: Window, witnesses: dict[str, str]
    ) -> None:
        """Preserve protected profile scope while sharing the exact row proof."""
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError

        if window.kind != "profile" or window.project_id != (
            current_project_id() or ""
        ):
            raise ExtractionInputIntegrityError("Historical profile scope changed")
        if not witnesses:
            return
        with self._stream_sql() as db:
            self._lock_historical_rows(
                db,
                user_id=window.user_id,
                project_id=window.project_id,
                profiles=witnesses,
                playbooks={},
            )

    def consume_extraction_answer_dependencies(
        self, window: Window, token: str, resolved: dict[str, str]
    ) -> dict[str, Any]:
        """Consume only this child's locked dependencies in its checkpoint commit."""
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError

        if not resolved or len(resolved) > 128:
            raise ExtractionInputIntegrityError("Extraction dependency limit changed")
        with self._stream_sql() as db:
            self._fence(db, window.user_id, token)
            return self._consume_answer_dependencies(
                db,
                run_id=f"window:{window.window_id}",
                project_id=window.project_id,
                resolved=resolved,
            )

    def _consume_answer_dependencies(
        self, db: StreamSQL, *, run_id: str, project_id: str, resolved: dict[str, str]
    ) -> dict[str, Any]:
        """Apply an exact, already answer-locked input page in the caller's writer."""
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
        from reflexio.server.services.extraction.overflow_answers import (
            dependency_witness,
        )

        placeholders = ",".join("?" for _ in resolved)
        table = db.table("_run_tool_dependencies")
        rows = db.query(
            f"SELECT d.run_id,d.pending_tool_call_id,d.resolved_at,d.consumed_at FROM {table} d "
            f"JOIN {db.table('_agent_runs')} r ON r.id=d.run_id "
            f"WHERE d.run_id=? AND r.org_id=? AND {db.project_filter()} AND d.pending_tool_call_id IN ({placeholders}) ORDER BY d.pending_tool_call_id"
            + db.validation_lock(alias="d"),
            (run_id, self.org_id, project_id, *sorted(resolved)),
        )
        observed = {
            row["pending_tool_call_id"]: dependency_witness(row) for row in rows
        }
        # Resolution may precede attaching a formerly pending dependency.
        # The answer row is already locked and its exact result/time checked;
        # fill only that missed notification, never replace a resolved witness.
        for call_id, witness in observed.items():
            if witness["resolved_at"] is None:
                db.query(
                    f"UPDATE {table} SET resolved_at=? WHERE run_id=? AND pending_tool_call_id=? AND resolved_at IS NULL",
                    (resolved[call_id], run_id, call_id),
                )
                witness["resolved_at"] = resolved[call_id]
        if set(observed) != set(resolved) or any(
            witness["consumed_at"] is not None
            or witness["resolved_at"] != resolved[call_id]
            for call_id, witness in observed.items()
        ):
            raise ExtractionInputIntegrityError("Extraction answer dependency changed")
        consumed_at = datetime.fromtimestamp(db.now(), UTC).isoformat()
        rows = db.query(
            f"UPDATE {table} SET consumed_at=? WHERE run_id=? "
            f"AND consumed_at IS NULL AND pending_tool_call_id IN ({placeholders}) "
            "RETURNING run_id,pending_tool_call_id,resolved_at,consumed_at",
            (consumed_at, run_id, *sorted(resolved)),
        )
        if len(rows) != len(resolved):
            raise ExtractionInputIntegrityError(
                "Extraction answer consumption lost ownership"
            )
        return {row["pending_tool_call_id"]: dependency_witness(row) for row in rows}

    def validate_extraction_answer_dependencies(
        self, window: Window, witnesses: dict[str, Any]
    ) -> None:
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
        from reflexio.server.services.extraction.overflow_answers import (
            dependency_witness,
        )

        if not witnesses:
            return
        if len(witnesses) > 128:
            raise ExtractionInputIntegrityError("Extraction dependency limit changed")
        with self._stream_sql() as db:
            placeholders = ",".join("?" for _ in witnesses)
            rows = db.query(
                "SELECT d.run_id,d.pending_tool_call_id,d.resolved_at,d.consumed_at "
                f"FROM {db.table('_run_tool_dependencies')} d "
                f"JOIN {db.table('_agent_runs')} r ON r.id=d.run_id "
                f"WHERE d.run_id=? AND r.org_id=? AND {db.project_filter()} AND d.pending_tool_call_id IN ({placeholders})"
                + db.validation_lock(alias="d"),
                (
                    f"window:{window.window_id}",
                    self.org_id,
                    window.project_id,
                    *sorted(witnesses),
                ),
            )
            if {
                row["pending_tool_call_id"]: dependency_witness(row) for row in rows
            } != witnesses:
                raise ExtractionInputIntegrityError(
                    "Extraction answer dependency changed"
                )

    def validate_extraction_answers(self, witnesses: dict[str, Any]) -> None:
        """Lock precisely the answers used, in the final learning transaction."""
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
        from reflexio.server.services.extraction.overflow_answers import (
            require_current_answer,
        )

        if not witnesses:
            return
        if len(witnesses) > 128:
            raise ExtractionInputIntegrityError(
                "Extraction answer witness limit exceeded"
            )
        with self._stream_sql() as db:
            observed = self._lock_extraction_answers(db, sorted(witnesses))
            if observed != witnesses:
                raise ExtractionInputIntegrityError("Extraction human answer changed")
            now = datetime.fromtimestamp(db.now(), UTC)
            for witness in observed.values():
                require_current_answer(witness, self.org_id, now)

    def _lock_pending_tool_execution_inputs(
        self, record: PendingToolCallRecord, *, run_id: str, deduplicate: bool
    ) -> None:
        """Join the owned writer; callback-owned rows are try-locked, never waited on.

        The creator uses the existing dedup group's advisory identity before the
        existing upsert. Lock all historical siblings in bounded ID pages because
        corrections can change which pending sibling the upsert selects.
        """
        from reflexio.server.services.storage.error import ExecutionInputBusyError

        with self._stream_sql() as db:
            if deduplicate and not db.try_pending_tool_group(record):
                raise ExecutionInputBusyError("Pending question dedup group is busy")
            after = ""
            while True:
                if deduplicate:
                    predicate = "scope_hash=? AND tool_name=? AND dedup_key=? AND id>?"
                    params = (
                        record.scope_hash,
                        record.tool_name,
                        record.dedup_key,
                        after,
                    )
                else:
                    predicate = "id=?"
                    params = (record.id,)
                rows = db.query(
                    f"SELECT r.id FROM {db.table('_pending_tool_calls')} r "
                    f"WHERE org_id=? AND {db.project_filter()} AND {predicate} "
                    f"ORDER BY r.id LIMIT {_OWNER_PROOF_PAGE_SIZE}"
                    + db.validation_lock(),
                    (self.org_id, current_project_id() or "", *params),
                )
                for row in rows:
                    db.query(
                        f"SELECT d.run_id FROM {db.table('_run_tool_dependencies')} d "
                        "WHERE d.run_id=? AND d.pending_tool_call_id=?"
                        + db.validation_lock(alias="d"),
                        # The caller owns this run; other runs' dependencies do
                        # not conflict with the insert's composite unique key.
                        (run_id, row["id"]),
                    )
                if not deduplicate or len(rows) < _OWNER_PROOF_PAGE_SIZE:
                    break
                after = rows[-1]["id"]

    def _lock_extraction_answers(
        self, db: StreamSQL, identifiers: list[str]
    ) -> dict[str, Any]:
        """Read exactly the used answers under locks, in bounded stable-ID pages."""
        from reflexio.server.services.extraction.overflow_answers import (
            ANSWER_FIELDS,
            answer_witness,
        )

        observed: dict[str, Any] = {}
        for offset in range(0, len(identifiers), _OWNER_PROOF_PAGE_SIZE):
            page = identifiers[offset : offset + _OWNER_PROOF_PAGE_SIZE]
            placeholders = ",".join("?" for _ in page)
            rows = db.query(
                f"SELECT {','.join(ANSWER_FIELDS)} FROM {db.table('_pending_tool_calls')} r "
                f"WHERE org_id=? AND {db.project_filter()} AND id IN ({placeholders}) "
                "ORDER BY r.id" + db.validation_lock(),
                (self.org_id, current_project_id() or "", *page),
            )
            observed.update({row["id"]: answer_witness(row) for row in rows})
        return observed

    def consume_agent_output_dependencies(self, run: AgentRunRecord) -> None:
        """Consume the exact inputs of a retained output under both live owners.

        Joins the enclosing publication transaction. This neither publishes a
        receipt nor terminalizes the run; the shared publisher owns those writes.
        Historical outputs without captured input evidence cannot use this seam.
        """
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
        from reflexio.server.services.durable_learning.user_lease import (
            owned_agent_run_write,
        )
        from reflexio.server.services.extraction.overflow_answers import (
            require_current_answer,
        )
        from reflexio.server.services.storage.storage_base import BaseStorage
        from reflexio.server.services.storage.storage_base.agent_run._models import (
            build_scope_hash,
        )

        # The record's nested JSON is mutable. Keep a private snapshot so a
        # caller cannot redefine the validated output or inputs during this write.
        output = deepcopy(run.committed_output)
        from reflexio.server.services.extraction.answer_inputs import (
            require_publication_answer_inputs,
        )

        if run.status not in (
            AgentRunStatus.AGENT_COMPLETED,
            AgentRunStatus.FINALIZING,
        ):
            raise ExtractionInputIntegrityError(
                "Committed output publication inputs unavailable"
            )
        inputs, answers = require_publication_answer_inputs(output)
        output = cast(dict[str, Any], output)
        # Concrete storage implementations compose this mixin into BaseStorage.
        with (
            owned_agent_run_write(cast(BaseStorage, self), run),
            self._stream_sql() as db,
        ):
            self._require_current_agent_output(db, run, output)
            # Prior-context/cached-tool answers are model inputs too. Validate
            # all of them, but consume only the captured attached subset below.
            observed = self._lock_extraction_answers(db, sorted(answers))
            if {
                key: build_scope_hash(value) for key, value in observed.items()
            } != answers:
                raise ExtractionInputIntegrityError("Extraction human answer changed")
            identifiers = sorted(inputs)
            for offset in range(0, len(identifiers), _OWNER_PROOF_PAGE_SIZE):
                page = identifiers[offset : offset + _OWNER_PROOF_PAGE_SIZE]
                self._consume_answer_dependencies(
                    db,
                    run_id=run.id,
                    project_id=current_project_id() or "",
                    resolved={key: observed[key]["resolved_at"] for key in page},
                )
            # Dependency-row waits can cross answer expiry. Validate after all
            # writes; any expired input rolls the entire owned transaction back.
            now = datetime.fromtimestamp(db.now(), UTC)
            for witness in observed.values():
                require_current_answer(witness, self.org_id, now)

    def _require_current_agent_output(
        self, db: StreamSQL, run: AgentRunRecord, output: dict[str, Any] | None
    ) -> None:
        # Output plus frozen binding and its durable financial clocks belong to
        # the retained execution; a copied ID/claim cannot rewrite provenance.
        from reflexio.server.services.durable_learning.user_lease import (
            _require_user_work_owner,
        )
        from reflexio.server.services.storage.storage_base import BaseStorage

        rows = db.query(
            f"SELECT r.committed_output,r.user_id,r.extractor_kind,r.request_id,r.agent_version,r.source,"
            "r.source_interaction_ids,r.window_start_interaction_id,r.window_end_interaction_id,"
            "r.extractor_config_hash,r.created_at,r.agent_completed_at "
            f"FROM {db.table('_agent_runs')} r WHERE r.org_id=? AND r.id=? AND {db.project_filter()}"
            + db.validation_lock(),
            (self.org_id, run.id, current_project_id() or ""),
        )
        if not rows or decoded(rows[0]["committed_output"]) != output:
            raise LeaseLostError("Retained agent output is no longer current")
        row = rows[0]
        binding = {key: row[key] for key in asdict(run.binding) if key != "org_id"}
        binding["org_id"] = self.org_id
        binding["source_interaction_ids"] = decoded(binding["source_interaction_ids"])
        # Legacy playbook rows may retain NULL user_id after a verified actual
        # user-work adoption. Only that already-held owner's user may resolve it.
        if binding["user_id"] is None and binding["extractor_kind"] == "playbook":
            binding["user_id"] = _require_user_work_owner(
                cast(BaseStorage, self)
            ).user_id
        if binding != asdict(run.binding) or (
            _run_revision_time(row["created_at"]) != run.created_at
            or _run_revision_time(row["agent_completed_at"]) != run.agent_completed_at
        ):
            raise LeaseLostError("Retained agent output binding or clock changed")

    def validate_agent_output_sources(self, run: AgentRunRecord) -> None:
        """Validate retained sources under the actual output and user-work fence."""
        from reflexio.server.services.durable_learning.user_lease import (
            owned_agent_run_write,
        )
        from reflexio.server.services.storage.storage_base import BaseStorage

        output = deepcopy(run.committed_output)
        with (
            owned_agent_run_write(cast(BaseStorage, self), run),
            self._stream_sql() as db,
        ):
            self._require_current_agent_output(db, run, output)
            self._lock_agent_source_inputs(db, run, output)

    def _lock_agent_source_inputs(
        self, db: StreamSQL, run: AgentRunRecord, output: dict[str, Any] | None
    ) -> None:
        """Lock and compare source evidence; caller owns the actual run writer."""
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
        from reflexio.server.services.extraction.source_inputs import (
            fallback_source_request,
            require_source_inputs,
        )

        if not isinstance(output, dict):
            raise ExtractionInputIntegrityError(
                "Committed output source proof unavailable"
            )
        publication = output.get("publication")
        if not isinstance(publication, dict):
            raise ExtractionInputIntegrityError(
                "Committed output source proof unavailable"
            )
        sources = require_source_inputs(publication.get("source_inputs"), run)
        observed: dict[str, str] = {}
        fallback_rows: dict[int, dict[str, Any]] = {}
        fields = (
            "i.interaction_id,i.user_id,i.request_id,i.created_at,i.role,"
            "i.content,i.user_action,i.user_action_description,i.interacted_image_url,i.image_encoding,"
            "i.shadow_content,i.expert_content,i.tools_used,i.citations,i.retrieved_learnings"
        )
        request_fields = (
            "r.created_at AS request_created_at,r.source AS request_source,"
            "r.agent_version AS request_agent_version,r.session_id AS request_session_id,"
            "r.evaluation_only AS request_evaluation_only,"
            "r.retrieval_experiment_id AS request_retrieval_experiment_id,"
            "r.retrieval_experiment_arm AS request_retrieval_experiment_arm"
        )
        for origin in ("request", "fallback"):
            identifiers = sorted(
                int(key) for key, value in sources.items() if value["origin"] == origin
            )
            for offset in range(0, len(identifiers), _OWNER_PROOF_PAGE_SIZE):
                page = identifiers[offset : offset + _OWNER_PROOF_PAGE_SIZE]
                placeholders = ",".join("?" for _ in page)
                if origin == "request":
                    rows = db.query(
                        f"SELECT {fields},{request_fields} FROM {db.table('interactions')} i "
                        f"JOIN {db.table('requests')} r ON i.request_id=r.request_id AND i.user_id=r.user_id "
                        f"WHERE i.user_id=? AND {db.project_filter('i')} AND {db.project_filter('r')} "
                        f"AND i.interaction_id IN ({placeholders}) ORDER BY i.interaction_id"
                        + db.input_lock(),
                        (
                            run.binding.user_id,
                            current_project_id() or "",
                            current_project_id() or "",
                            *page,
                        ),
                    )
                    observed.update(
                        {
                            str(row["interaction_id"]): hashlib.sha256(
                                db.source_witness_bytes(row)
                            ).hexdigest()
                            for row in rows
                        }
                    )
                else:
                    rows = db.query(
                        f"SELECT {fields} FROM {db.table('interactions')} i "
                        f"WHERE i.user_id=? AND {db.project_filter('i')} "
                        f"AND i.interaction_id IN ({placeholders}) ORDER BY i.interaction_id"
                        + db.interaction_input_lock(),
                        (run.binding.user_id, current_project_id() or "", *page),
                    )
                    fallback_rows.update({row["interaction_id"]: row for row in rows})
        for identifier, row in fallback_rows.items():
            anchor = sources[str(identifier)]["fallback_first_interaction_id"]
            first = fallback_rows.get(anchor)
            if first is None or first["request_id"] != row["request_id"]:
                raise ExtractionInputIntegrityError(
                    "Extraction fallback source changed"
                )
            request = fallback_source_request(run, db.source_interaction(first))
            observed[str(identifier)] = hashlib.sha256(
                db.source_witness_bytes(row, request_override=request)
            ).hexdigest()
        if observed != {key: value["digest"] for key, value in sources.items()}:
            raise ExtractionInputIntegrityError("Extraction source content changed")

    @contextmanager
    def agent_completion_input_scope(
        self,
        run: AgentRunRecord,
        output: dict[str, Any] | None,
        profiles: dict[str, str],
        playbooks: dict[str, str],
    ) -> Iterator[dict[str, Any]]:
        """Guard primary and prepared completion until their writer finishes."""
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
        from reflexio.server.services.durable_learning.user_lease import (
            owned_agent_run_write,
        )
        from reflexio.server.services.extraction.answer_inputs import (
            require_publication_answer_inputs,
        )
        from reflexio.server.services.extraction.history_inputs import (
            HistoricalInputs,
            history_from_output,
            merge_historical_inputs,
        )
        from reflexio.server.services.extraction.overflow_answers import (
            require_current_answer,
        )
        from reflexio.server.services.storage.storage_base import BaseStorage
        from reflexio.server.services.storage.storage_base.agent_run._models import (
            build_scope_hash,
        )

        if not run.binding.user_id:
            raise ExtractionInputIntegrityError(
                "Preparation requires its established user"
            )
        storage = cast(BaseStorage, self)
        with owned_agent_run_write(storage, run), self._stream_sql() as db:
            self._require_current_agent_output(db, run, run.committed_output)
            candidate = deepcopy(output)
            if not isinstance(candidate, dict):
                raise ExtractionInputIntegrityError("Completion output is unavailable")
            history = merge_historical_inputs(
                history_from_output(candidate), HistoricalInputs(profiles, playbooks)
            )
            storage.lock_extraction_stream(run.binding.user_id)
            self._lock_agent_source_inputs(db, run, candidate)
            _, inputs = require_publication_answer_inputs(candidate)
            observed = self._lock_extraction_answers(db, sorted(inputs))
            if {
                key: build_scope_hash(value) for key, value in observed.items()
            } != inputs:
                raise ExtractionInputIntegrityError("Extraction human answer changed")
            now = datetime.fromtimestamp(db.now(), UTC)
            for witness in observed.values():
                require_current_answer(witness, self.org_id, now)
            history_deadline = self._lock_historical_rows(
                db,
                user_id=run.binding.user_id,
                project_id=current_project_id() or "",
                profiles=history.profiles,
                playbooks=history.playbooks,
            )
            deadlines = [
                datetime.fromisoformat(witness["valid_until"]).timestamp()
                for witness in observed.values()
                if witness["valid_until"] is not None
            ]
            if history_deadline is not None:
                # Profiles remain valid throughout their integer expiry second;
                # answers instead expire at their exact captured instant.
                deadlines.append(float(history_deadline + 1))
            deadline = min(deadlines) if deadlines else None
            yield candidate
            if deadline is not None and db.now() >= deadline:
                raise ExtractionInputIntegrityError(
                    "Completion input expired before durable retention"
                )

    def _wait_preparation_row(
        self,
        table: str,
        key: str,
        identifier: str | int,
        *,
        user_id: str,
        org_scope: bool,
    ) -> None:
        """Wait for one fixed input row, retaining no other database locks."""
        scope = "org_id" if org_scope else "user_id"
        with self._stream_sql() as db:
            db.query(
                f"SELECT r.{key} FROM {db.table(table)} r WHERE r.{scope}=? "
                f"AND {db.project_filter()} AND r.{key}=? LIMIT 1" + db.lock(),
                (
                    self.org_id if org_scope else user_id,
                    current_project_id() or "",
                    identifier,
                ),
            )

    def wait_for_agent_preparation_inputs(
        self, run: AgentRunRecord, profiles: dict[str, str], playbooks: dict[str, str]
    ) -> None:
        """Wait outside W/R/S; locators convey no validation or write authority.

        The same live user-work turn retains its completed result in memory.
        Probe nonwaiting pages, then wait on unavailable rows one transaction at
        a time. All exact source/answer/history checks run again before saving.
        """
        from reflexio.server.llm.input_budget import ExtractionInputIntegrityError
        from reflexio.server.services.durable_learning.user_lease import (
            _require_user_work_owner,
            owned_agent_run_write,
        )
        from reflexio.server.services.extraction.answer_inputs import (
            require_publication_answer_inputs,
        )
        from reflexio.server.services.extraction.source_inputs import (
            require_source_inputs,
        )
        from reflexio.server.services.storage.storage_base import BaseStorage

        storage = cast(BaseStorage, self)
        if storage.in_commit_scope:
            raise ExtractionInputIntegrityError(
                "Input waiting requires an independent scope"
            )
        owner = _require_user_work_owner(storage)
        if run.binding.user_id != owner.user_id:
            raise LeaseLostError("Preparation wait belongs to a different user")
        output = deepcopy(run.committed_output)
        _, answers = require_publication_answer_inputs(output)
        publication = output.get("publication") if isinstance(output, dict) else None
        sources = require_source_inputs(
            publication.get("source_inputs") if isinstance(publication, dict) else None,
            run,
        )
        source_ids = sorted(int(key) for key in sources)
        request_source_ids = [
            int(key) for key in sources if sources[key]["origin"] == "request"
        ]
        request_ids: set[str] = set()
        # Fence the actual retained execution, and read only request IDs as
        # locators. No output blob is needed for a wait that grants no effect
        # authority. The completion writer rechecks the full output afterward.
        # Close this writer before acquiring any blocking input lock.
        with owned_agent_run_write(storage, run), self._stream_sql() as db:
            for start in range(0, len(request_source_ids), _OWNER_PROOF_PAGE_SIZE):
                page = request_source_ids[start : start + _OWNER_PROOF_PAGE_SIZE]
                marks = ",".join("?" for _ in page)
                rows = db.query(
                    f"SELECT r.request_id FROM {db.table('interactions')} r WHERE user_id=? "
                    f"AND {db.project_filter()} AND interaction_id IN ({marks}) "
                    f"ORDER BY interaction_id LIMIT {_OWNER_PROOF_PAGE_SIZE}",
                    (owner.user_id, current_project_id() or "", *page),
                )
                request_ids.update(str(row["request_id"]) for row in rows)
        resources: tuple[tuple[str, str, Sequence[str | int]], ...] = (
            ("interactions", "interaction_id", source_ids),
            ("requests", "request_id", sorted(request_ids)),
            ("profiles", "profile_id", sorted(profiles)),
            (
                "user_playbooks",
                "user_playbook_id",
                sorted(int(key) for key in playbooks),
            ),
            ("_pending_tool_calls", "id", sorted(answers)),
        )
        for table, key, identifiers in resources:
            org_scope = table == "_pending_tool_calls"
            scope = "org_id" if org_scope else "user_id"
            for start in range(0, len(identifiers), _OWNER_PROOF_PAGE_SIZE):
                owner.raise_if_lost()
                page = identifiers[start : start + _OWNER_PROOF_PAGE_SIZE]
                marks = ",".join("?" for _ in page)
                with self._stream_sql() as db:
                    free = db.query(
                        f"SELECT r.{key} AS identifier FROM {db.table(table)} r WHERE r.{scope}=? "
                        f"AND {db.project_filter()} AND r.{key} IN ({marks}) "
                        f"ORDER BY r.{key} LIMIT {_OWNER_PROOF_PAGE_SIZE}"
                        + db.lock(skip_locked=True),
                        (
                            self.org_id if org_scope else owner.user_id,
                            current_project_id() or "",
                            *page,
                        ),
                    )
                available = {str(row["identifier"]) for row in free}
                for identifier in page:
                    if str(identifier) not in available:
                        owner.raise_if_lost()
                        self._wait_preparation_row(
                            table,
                            key,
                            identifier,
                            user_id=owner.user_id,
                            org_scope=org_scope,
                        )
        # All input-lock transactions have ended before touching W again.
        owner.fence(storage)

    def validate_extraction_source_digest(
        self, window: Window, source_digest: str
    ) -> None:
        """Compare full source content under final input locks, not just IDs.

        Caller holds the short learning/window commit scope. This read is once
        per commit attempt, never once per provider dispatch. Derived embeddings
        and token counts are deliberately excluded from the witness.
        """
        with self._stream_sql() as db:
            expected = {m["interaction_id"]: m["seq"] for m in window.manifest}
            if not expected:
                raise WindowInputsDeletedError("Window inputs were erased")
            placeholders = ",".join("?" for _ in expected)
            rows = db.query(
                f"SELECT i.interaction_id,i.ingestion_seq,i.user_id,i.request_id,i.created_at,i.role,"
                "i.content,i.user_action,i.user_action_description,i.interacted_image_url,i.image_encoding,"
                "i.shadow_content,i.expert_content,i.tools_used,i.citations,i.retrieved_learnings,"
                "r.created_at AS request_created_at,r.source AS request_source,"
                "r.agent_version AS request_agent_version,r.session_id AS request_session_id,"
                "r.evaluation_only AS request_evaluation_only,"
                "r.retrieval_experiment_id AS request_retrieval_experiment_id,"
                "r.retrieval_experiment_arm AS request_retrieval_experiment_arm "
                f"FROM {db.table('interactions')} i JOIN {db.table('requests')} r "
                "ON i.request_id=r.request_id AND i.user_id=r.user_id "
                f"WHERE i.user_id=? AND {db.project_filter()} AND i.interaction_id IN ({placeholders}) "
                "ORDER BY i.ingestion_seq" + db.input_lock(),
                (window.user_id, window.project_id, *expected),
            )
            if {
                row["interaction_id"]: row["ingestion_seq"] for row in rows
            } != expected:
                raise WindowInputsDeletedError("Window inputs were erased")
            digest = hashlib.sha256()
            for row in rows:
                digest.update(db.source_witness_bytes(row))
            if digest.hexdigest() != source_digest:
                raise WindowInputsDeletedError("Extraction source content was replaced")

    def cleanup_extraction_work(self, user_id: str) -> None:
        """After erasure commits, remove the counter only if ALL scopes are gone.

        Cross-project discovery is read internally; the org/user row lock also
        serializes a concurrent new publish with this final cleanup.
        """
        with self._stream_sql(discovery=True) as db:
            db.query(
                f"SELECT user_id FROM {db.table('learning_work')} WHERE org_id=? AND user_id=?"
                + db.lock(),
                (self.org_id, user_id),
            )
            if not db.query(
                f"SELECT user_id FROM {db.table('extraction_cursors')} WHERE user_id=? LIMIT 1",
                (user_id,),
            ):
                db.query(
                    f"DELETE FROM {db.table('learning_work')} WHERE org_id=? AND user_id=?",
                    (self.org_id, user_id),
                )


def release_unanswered_attempt(
    manifest: dict[str, Any], attempt_id: str, *, alone: bool
) -> None:
    """Return one reserved attempt that the provider never answered.

    Only for a dispatch that failed while its route's breaker was open (the
    charging invariant in ``provider_circuit``): an outage spends no quota.
    The attempt leaves the journal with the references its reservation
    created -- the reconciliation allowance and a profile binding -- so the
    128-attempt limit, its package stage and that allowance get it back. A
    receipt that already cites it makes the journal invalid below, so such a
    release is refused rather than leaving a dangling reference.
    """
    from reflexio.server.services.extraction.reconciliation_journal import KEY

    if not alone:
        raise OverflowCheckpointConflictError(
            "An attempt release is its own journal change"
        )
    matches = [a for a in manifest["attempts"] if a["id"] == attempt_id]
    if (
        len(matches) != 1
        or matches[0]["usage"] is not None
        or matches[0]["model_provenance"] is not None
    ):
        raise OverflowCheckpointConflictError(
            "Only an unanswered provider attempt can be released"
        )
    manifest["attempts"] = [a for a in manifest["attempts"] if a["id"] != attempt_id]
    checkpoint = manifest["checkpoint"]
    context = checkpoint.get(KEY)
    if isinstance(context, dict) and attempt_id in context["attempt_ids"]:
        context["attempt_ids"].remove(attempt_id)
        checkpoint["audited_consolidation_budget"]["calls"] = len(
            context["attempt_ids"]
        )
    bindings = checkpoint.get("profile_attempt_bindings")
    if isinstance(bindings, dict):
        bindings.pop(attempt_id, None)


def _package_attempt_stage(
    manifest: dict[str, Any], stage: str | None, minimum_remaining: int
) -> dict[str, str]:
    if manifest["version"] == 1:
        return {}
    caps = manifest["input_protocol"]["stage_caps"]
    if (
        not isinstance(stage, str)
        or stage not in caps
        or type(minimum_remaining) is not int
        or minimum_remaining < 0
    ):
        raise OverflowCheckpointConflictError("Invalid package attempt stage")
    used = sum(attempt["stage"] == stage for attempt in manifest["attempts"])
    if used + 1 + minimum_remaining > caps[stage]:
        raise OverflowAttemptBudgetExceededError(
            "Package stage attempt budget exhausted"
        )
    return {"stage": stage}


def _validate_package_parent_scope(
    manifest: dict[str, Any], org_id: str, window: Window, row: dict[str, Any]
) -> None:
    if manifest["version"] != 2:
        return
    from reflexio.server.services.extraction.overflow_protocol import (
        validate_package_scope,
    )

    try:
        validate_package_scope(
            manifest,
            {
                "org_id": org_id,
                "project_id": window.project_id,
                "user_id": window.user_id,
                "window_id": window.window_id,
                "kind": window.kind,
                "request_id": row["request_id"],
                "agent_version": row["agent_version"],
            },
        )
    except ValueError as exc:
        raise OverflowCheckpointConflictError(
            "Frozen package parent binding changed"
        ) from exc


def _validate_overflow_repartition(
    manifest: dict[str, Any], checkpoint: dict[str, Any]
) -> int:
    original = manifest.get("chunk_digests", [])
    previous = manifest.get("checkpoint", {}).get("repartition")
    plan = checkpoint.get("repartition")
    if previous is not None and plan != previous:
        raise OverflowCheckpointConflictError(
            "Frozen extraction repartition is immutable"
        )
    if plan is None:
        return len(original)
    if not isinstance(plan, dict):
        raise OverflowCheckpointConflictError("Invalid extraction repartition")
    index, digests = plan.get("chunk_index"), plan.get("chunk_digests")
    if (
        type(plan.get("count")) is not int
        or plan["count"] != 1
        or type(index) is not int
        or not 0 <= index < len(original)
        or type(plan.get("split_after")) is not int
        or plan["split_after"] <= 0
        or plan.get("original_chunk_digest") != original[index]
        or not isinstance(digests, list)
        or len(digests) != len(original) + 1
        or digests[:index] != original[:index]
        or digests[index + 2 :] != original[index + 1 :]
        or any(not isinstance(value, str) or len(value) != 64 for value in digests)
        or not isinstance(plan.get("rejected_request_fingerprint"), str)
        or len(plan["rejected_request_fingerprint"]) != 64
        or not any(
            attempt["id"] == plan.get("rejected_attempt_id")
            for attempt in manifest["attempts"]
        )
    ):
        raise OverflowCheckpointConflictError("Invalid frozen extraction source plan")
    return len(digests)
