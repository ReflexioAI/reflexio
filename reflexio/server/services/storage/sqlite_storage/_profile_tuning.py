"""SQLite ``ProfileTuningStore``: durable state for the local daily profile tuner.

The contract is :mod:`reflexio.server.services.offline_tuner.profile.store`.
Semantics follow the native Postgres store; this module records where SQLite
has to differ.

* **Project scope.** A SQLite database is one tenant and one project, so rows
  carry no ``project_id`` and the daily cursor is a single row. Packets still
  name a non-empty project: :func:`receipt_project_id`, the resolver the local
  search receipt issuer and the open-world SQLite store already share
  (``"local"`` when no work-scope provider is registered). The learning fence
  keeps its own unprojected scope (``current_project_id() or ""``).
* **No foreign keys to core rows.** ``profiles`` and ``interactions`` are
  upserted with ``INSERT OR REPLACE``, and SQLite runs ``ON DELETE CASCADE``
  for the row such a REPLACE removes. A cascade would erase a reservation on
  every profile re-save and let the same packet be dispatched again. ``AFTER
  DELETE`` triggers fire only for real deletes (``recursive_triggers`` is
  off), so they carry the cascades instead: a deleted profile removes its
  attempts, and a deleted interaction or request removes the evidence rows
  that name it, which invalidates the attempt and drops its content.
* **Guards.** ``predecessor_guard`` and ``evidence_guard`` are computed in
  Python over stored SQLite values. They are stable within one SQLite
  database and are never compared with another backend's values.
* **Locking.** SQLite has one writer. Every check-then-write runs inside the
  storage ``commit_scope`` (``BEGIN IMMEDIATE`` under the instance lock), so a
  check holds until its write commits. The dispatch scope cannot hold row
  locks the way the native store does: holding the writer across a model call
  would stall every local write, and learning compute refuses to start inside
  a writer. It re-runs its whole check in a short transaction on entry and at
  each compute admission, immediately before the transport sends.
* **Send hold.** In place of those row locks, the entry check records a
  durable, bounded hold (``profile_tuning_send_holds``) for the packet in the
  same transaction that proved the subject is not being erased. The hold is
  its own row, with no key to the attempt, so invalidating or deleting the
  attempt or its profile cannot end it while the upload runs. Erasure is
  ordered after the hold instead of racing the transport: the user clear (the
  SQLite erasure) waits for it outside the writer, and a trigger refuses to
  begin a ``subject_write_barriers`` erasure while it is live. The scope also
  installs a model-call deadline inside the hold. A hold is live while its
  sender holds an OS file lock on its own sidecar file (a SQLite lock, so
  it is portable and released when the process dies, never by a clock), or
  while its renewed lease has not lapsed. The model call runs in the shared
  transport's completion worker, which is bound to its launching process
  (``run_bound_to_parent``, see ``docs/completion-worker-ownership.md``):
  when a sender dies, its worker and anything that worker started stop on
  their own, and the lease covers the moment between the two. A
  wall-clock jump therefore cannot free a live sender's hold, and a dead
  sender's hold is removed by the next user clear or dispatch for that user. The
  hold is released once the scope has exited and every call it admitted has
  physically retired: the transport's provider permit outlives the caller
  while a worker or native process is still being stopped, and the hold is
  released with it. Each scope has its own row, so a later scope for the same
  packet cannot replace a hold whose call is still running. It orders subject erasure only;
  other deletes of bound rows still invalidate the result at settlement.
* **Pending content search.** ``pending`` proposal content is mirrored into
  ``profile_tuning_pending_fts`` and its Unicode n-gram twin by triggers, the
  same pattern ``profiles`` uses, for the provisional search overlay
  (``profiles._search``); ``_servable_profile_tunings`` decides which pending
  proposals that overlay may serve.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID, uuid4

from reflexio.server import search_runtime
from reflexio.server.exception_detail import exception_detail
from reflexio.server.llm.call_deadline import model_deadline
from reflexio.server.llm.compute_admission import external_compute_admission
from reflexio.server.services.durable_learning.learning_admission import (
    LearningWork,
    current_learning_work,
    fence_learning_work,
)
from reflexio.server.services.offline_tuner.exposure_receipts import (
    receipt_project_id,
)
from reflexio.server.services.offline_tuner.profile.inputs import (
    ProfileTuningEvidenceRow,
    build_profile_tuning_input,
)
from reflexio.server.services.offline_tuner.profile.method import VERSION
from reflexio.server.services.offline_tuner.profile.receipt import (
    profile_repair_receipt_prefix,
)
from reflexio.server.services.offline_tuner.profile.records import (
    DailyProfileTuningProgress,
    MultiSourceProfileCorrection,
    PendingProfileTuning,
    ProfileCorrectionEvidence,
    ProfileTuningDispatchUnavailableError,
    ProfileTuningInput,
    ProfileTuningTarget,
    profile_tuning_operation_id,
)
from reflexio.server.services.offline_tuner.profile.store import (
    PendingProfileTuningPage,
    PendingProfileTuningReview,
    ProfileTuningOutcome,
    ProfileTuningStatus,
)
from reflexio.server.services.profile.lifecycle_deadlines import profile_version
from reflexio.server.services.storage.error import SubjectWriteBarrierError
from reflexio.server.work_scope import current_project_id

if TYPE_CHECKING:
    from reflexio.server.services.storage.storage_base import BaseStorage

logger = logging.getLogger(__name__)

type Binding = tuple[int, str, str, str]

#: How long one dispatch scope may hold off erasure of its subject: the shared
#: client's own ceiling for one ladder walk. The scope's model-call deadline
#: ends ``_SEND_HOLD_MARGIN_SECONDS`` earlier, so the transport stops a call
#: before the hold lapses even across a small wall-clock step.
_SEND_HOLD_SECONDS = 600.0
_SEND_HOLD_MARGIN_SECONDS = 5.0
#: How often a user clear re-checks a live send hold while it waits.
_SEND_HOLD_POLL_SECONDS = 0.05

#: Targets per page, and the anchor/fresh message bounds of one packet.
_PAGE = 64
_MAX_MESSAGES = 64
_MAX_EVIDENCE_BYTES = 128_000
_BLANK = "' '||char(9,10,11,12,13)"

#: The stored profile columns a pending proposal is bound to.
_GUARD_COLUMNS = (
    "profile_id",
    "user_id",
    "content",
    "last_modified_timestamp",
    "generated_from_request_id",
    "profile_time_to_live",
    "expiration_timestamp",
    "custom_features",
    "source",
    "status",
    "extractor_names",
    "tags",
    "source_interaction_ids",
    "source_span",
    "notes",
    "reader_angle",
    "merged_into",
    "superseded_by",
    "embedding",
)
#: Normalized creation time; stored ``created_at`` text mixes ISO spellings.
_TARGET_KEY = "strftime('%Y-%m-%dT%H:%M:%f', created_at)"
_JSON_FIELDS = ("custom_features", "extractor_names", "tags", "source_interaction_ids")

PROFILE_TUNING_DDL = """
CREATE TABLE IF NOT EXISTS profile_tuning_daily_progress (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    progress_day TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (revision > 0),
    cursor_created_at TEXT,
    cursor_profile_id TEXT,
    complete INTEGER NOT NULL CHECK (complete IN (0, 1))
);

-- Cross-day idempotency lives here. A lost provider result leaves a reservation.
CREATE TABLE IF NOT EXISTS profile_tuning_attempts (
    -- A rowid alias: new ids exceed every live id, so id order is reservation
    -- order, and no sqlite_sequence owner is added.
    attempt_id INTEGER PRIMARY KEY,
    packet_id TEXT NOT NULL UNIQUE,
    operation_id TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    governance_subject_ref TEXT NOT NULL,
    profile_id TEXT NOT NULL,
    predecessor_version TEXT NOT NULL,
    predecessor_guard TEXT NOT NULL,
    root_request_id TEXT NOT NULL,
    candidate_version TEXT NOT NULL,
    evidence_count INTEGER NOT NULL CHECK (evidence_count BETWEEN 1 AND 128),
    reserved_at REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'reserved', 'preserve', 'failed', 'pending', 'invalidated', 'confirmed', 'rejected'
    )),
    served_model TEXT,
    content TEXT,
    embedding TEXT,
    CHECK (
        (status = 'pending' AND content IS NOT NULL AND embedding IS NOT NULL)
        OR (status <> 'pending' AND content IS NULL AND embedding IS NULL)
    )
);

-- Every packet source, cited or not, binds the proposal to the evidence the
-- model saw. No source text is duplicated here.
CREATE TABLE IF NOT EXISTS profile_tuning_evidence (
    packet_id TEXT NOT NULL
        REFERENCES profile_tuning_attempts(packet_id) ON DELETE CASCADE,
    interaction_id INTEGER NOT NULL,
    request_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    source_sha256 TEXT NOT NULL,
    provenance_sha256 TEXT NOT NULL,
    citation_order INTEGER,
    PRIMARY KEY (packet_id, interaction_id),
    UNIQUE (packet_id, citation_order)
);

-- The daily scan's keyset order over active profiles.
CREATE INDEX IF NOT EXISTS idx_profile_tuning_targets
    ON profiles(strftime('%Y-%m-%dT%H:%M:%f', created_at), profile_id)
    WHERE status IS NULL;
CREATE INDEX IF NOT EXISTS idx_profile_tuning_attempt_profile
    ON profile_tuning_attempts(profile_id);
CREATE INDEX IF NOT EXISTS idx_profile_tuning_attempt_user
    ON profile_tuning_attempts(user_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_profile_tuning_one_pending
    ON profile_tuning_attempts(profile_id) WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS idx_profile_tuning_pending_user
    ON profile_tuning_attempts(user_id) WHERE status = 'pending';
-- An admitted send holds off its subject's erasure until hold_until (Unix
-- time). No key to the attempt: no cascade or invalidation may end a hold.
-- One row per dispatch scope, so a later scope for the same packet never
-- replaces a hold whose call is still running.
CREATE TABLE IF NOT EXISTS profile_tuning_send_holds (
    packet_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    governance_subject_ref TEXT NOT NULL,
    hold_until REAL NOT NULL,
    -- Names the sender's sidecar lock file: its liveness, with no clock.
    lock_token TEXT PRIMARY KEY
);
CREATE INDEX IF NOT EXISTS idx_profile_tuning_send_holds_packet
    ON profile_tuning_send_holds(packet_id);
CREATE INDEX IF NOT EXISTS idx_profile_tuning_send_holds_user
    ON profile_tuning_send_holds(user_id);
CREATE INDEX IF NOT EXISTS idx_profile_tuning_send_holds_subject
    ON profile_tuning_send_holds(governance_subject_ref);
CREATE INDEX IF NOT EXISTS idx_profile_tuning_evidence_interaction
    ON profile_tuning_evidence(interaction_id);
CREATE INDEX IF NOT EXISTS idx_profile_tuning_evidence_request
    ON profile_tuning_evidence(request_id);

CREATE TRIGGER IF NOT EXISTS profile_tuning_evidence_deleted
AFTER DELETE ON profile_tuning_evidence BEGIN
    UPDATE profile_tuning_attempts
       SET status = 'invalidated', content = NULL, embedding = NULL
     WHERE packet_id = OLD.packet_id AND status IN ('reserved', 'pending');
END;
CREATE TRIGGER IF NOT EXISTS profile_tuning_interaction_deleted
AFTER DELETE ON interactions BEGIN
    DELETE FROM profile_tuning_evidence WHERE interaction_id = OLD.interaction_id;
END;
CREATE TRIGGER IF NOT EXISTS profile_tuning_request_deleted
AFTER DELETE ON requests BEGIN
    DELETE FROM profile_tuning_evidence WHERE request_id = OLD.request_id;
END;
CREATE TRIGGER IF NOT EXISTS profile_tuning_profile_deleted
AFTER DELETE ON profiles BEGIN
    DELETE FROM profile_tuning_attempts WHERE profile_id = OLD.profile_id;
END;

-- Erasure cannot begin while an admitted send holds its subject. Any hold
-- row refuses (no clock in SQL); a dead sender's row is swept by Python.
CREATE TRIGGER IF NOT EXISTS profile_tuning_send_orders_erasure
BEFORE INSERT ON subject_write_barriers
WHEN NEW.status IN ('erasing', 'erased') AND EXISTS (
    SELECT 1 FROM profile_tuning_send_holds
     WHERE governance_subject_ref = NEW.subject_ref
) BEGIN
    SELECT RAISE(ABORT, 'profile tuner send in flight');
END;
CREATE TRIGGER IF NOT EXISTS profile_tuning_send_orders_erasure_update
BEFORE UPDATE OF status, subject_ref ON subject_write_barriers
WHEN NEW.status IN ('erasing', 'erased') AND EXISTS (
    SELECT 1 FROM profile_tuning_send_holds
     WHERE governance_subject_ref = NEW.subject_ref
) BEGIN
    SELECT RAISE(ABORT, 'profile tuner send in flight');
END;

-- Pending proposal content, for the provisional search overlay.
CREATE VIRTUAL TABLE IF NOT EXISTS profile_tuning_pending_fts USING fts5(
    content,
    tokenize="porter unicode61"
);
CREATE VIRTUAL TABLE IF NOT EXISTS profile_tuning_pending_unicode_fts USING fts5(
    search_ngrams,
    tokenize="unicode61 remove_diacritics 0"
);
CREATE TRIGGER IF NOT EXISTS profile_tuning_pending_fts_ai
AFTER INSERT ON profile_tuning_attempts WHEN NEW.status = 'pending' BEGIN
    INSERT INTO profile_tuning_pending_fts(rowid, content)
    VALUES (NEW.attempt_id, NEW.content);
    INSERT INTO profile_tuning_pending_unicode_fts(rowid, search_ngrams)
    VALUES (NEW.attempt_id, reflexio_unicode_lexical_index(NEW.content));
END;
CREATE TRIGGER IF NOT EXISTS profile_tuning_pending_fts_au
AFTER UPDATE OF status, content ON profile_tuning_attempts BEGIN
    DELETE FROM profile_tuning_pending_fts WHERE rowid = OLD.attempt_id;
    DELETE FROM profile_tuning_pending_unicode_fts WHERE rowid = OLD.attempt_id;
    INSERT INTO profile_tuning_pending_fts(rowid, content)
    SELECT NEW.attempt_id, NEW.content WHERE NEW.status = 'pending';
    INSERT INTO profile_tuning_pending_unicode_fts(rowid, search_ngrams)
    SELECT NEW.attempt_id, reflexio_unicode_lexical_index(NEW.content)
     WHERE NEW.status = 'pending';
END;
CREATE TRIGGER IF NOT EXISTS profile_tuning_pending_fts_ad
AFTER DELETE ON profile_tuning_attempts BEGIN
    DELETE FROM profile_tuning_pending_fts WHERE rowid = OLD.attempt_id;
    DELETE FROM profile_tuning_pending_unicode_fts WHERE rowid = OLD.attempt_id;
END;
"""


def migrate_profile_tuning(conn: sqlite3.Connection) -> None:
    """Create the profile tuner tables, indexes and triggers. Idempotent."""
    conn.executescript(PROFILE_TUNING_DDL)
    conn.commit()


def profile_tuning_predecessor_guard(row: Mapping[str, Any]) -> str:
    """Digest of the stored profile columns a proposal is bound to."""
    return _sha256_json([row[column] for column in _GUARD_COLUMNS])


def profile_tuning_evidence_guard(
    *,
    session_id: str | None,
    ingestion_seq: int | None,
    admission: Mapping[str, Any],
    received: float,
    is_anchor: bool,
) -> str:
    """Digest of an evidence row's provenance.

    Anchors depend only on their receipt; fresh evidence also on the profile
    admission and its sequence range.
    """
    profile = admission.get("profile")
    return _sha256_json(
        [
            session_id,
            ingestion_seq,
            received,
            None
            if is_anchor
            else [
                profile.get("eligible") if isinstance(profile, dict) else None,
                admission.get("min_seq"),
                admission.get("max_seq"),
            ],
        ]
    )


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return sha256(encoded.encode()).hexdigest()


def _admission(text: str | None) -> dict[str, Any]:
    try:
        value = json.loads(text) if text else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _parse_iso(text: str) -> datetime:
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _received(admission: Mapping[str, Any], created_at: str) -> float | None:
    """Admission time, or the native receipt time of a legacy request."""
    admitted = admission.get("admitted_at")
    if isinstance(admitted, int | float) and not isinstance(admitted, bool):
        return float(admitted)
    try:
        return _parse_iso(created_at).timestamp()
    except (TypeError, ValueError):
        return None


def _decoded(row: Mapping[str, Any]) -> dict[str, Any]:
    """A stored profile row with its JSON columns decoded."""
    value = dict(row)
    for key in _JSON_FIELDS:
        if isinstance(value.get(key), str):
            value[key] = json.loads(value[key])
    return value


def _source_sha256(text: str) -> str:
    return sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class ServableProfileTuning:
    """A pending correction that profile search serves in place of its predecessor."""

    proposal_id: str
    content: str
    #: The stored JSON vector text, in the ``profiles.embedding`` encoding.
    embedding: str
    root_request_id: str
    #: The cited evidence, in citation order: the successor's lineage.
    source_interaction_ids: tuple[int, ...]


@dataclass
class _SendHold:
    """One dispatch scope's hold: its packet, lease and sidecar lock."""

    packet_id: str
    until: float
    token: str
    path: str
    sidecar: sqlite3.Connection
    lock: threading.Lock = field(default_factory=threading.Lock)
    #: Admitted calls whose physical retirement is still outstanding.
    calls: int = 0
    #: The dispatch scope has exited; the last retirement releases the hold.
    exited: bool = False


def _drop_sidecar(hold: _SendHold) -> None:
    """Release the sidecar lock and remove its file."""
    try:
        hold.sidecar.close()
    finally:
        Path(hold.path).unlink(missing_ok=True)


def _sender_alive(path: str) -> bool:
    """Whether a live process holds the sidecar lock at ``path``."""
    try:
        probe = sqlite3.connect(
            f"{Path(path).as_uri()}?mode=rw", uri=True, timeout=0, isolation_level=None
        )
    except sqlite3.OperationalError:
        # Only a missing file says its sender released it or never took it; a
        # file that exists but cannot be opened is indeterminate, so held.
        return Path(path).exists()
    try:
        probe.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
            return True
        raise
    else:
        probe.execute("ROLLBACK")
        return False
    finally:
        probe.close()


class ProfileTuningSendInFlightError(Exception):
    """A user clear found a live send hold; retry it after ``until``."""

    def __init__(self, until: float) -> None:
        super().__init__("Profile tuner send in flight")
        self.until = until


def wait_for_profile_tuning_send(until: float) -> None:
    """Sleep briefly toward a send hold's lapse; the caller re-checks after."""
    time.sleep(max(0.0, min(_SEND_HOLD_POLL_SECONDS, until - time.time())))


def _packet_project_id() -> str:
    """The one non-empty project a local packet names; see the module docstring."""
    return receipt_project_id()


class SQLiteProfileTuningMixin:
    """``ProfileTuningStore`` on the SQLite storage connection."""

    conn: sqlite3.Connection
    _lock: threading.RLock
    org_id: str
    db_path: str
    embedding_dimensions: int
    in_commit_scope: bool
    commit_scope: Any
    profile_lifecycle_rows: Any
    governance_subject_ref_for_user: Any
    _active_subject_barrier_locked: Any

    # ------------------------------------------------------------------
    # Targets and inputs
    # ------------------------------------------------------------------

    def page_profile_tuning_targets(
        self, *, now: int, after: ProfileTuningTarget | None = None
    ) -> list[ProfileTuningTarget]:
        """Page the visible owned profiles in creation order.

        Stored ``created_at`` text mixes ISO spellings, so order and compare on
        its normalized millisecond form; ``profile_id`` breaks ties.
        """
        key = _TARGET_KEY
        query = (
            "SELECT user_id, profile_id, created_at "
            "FROM profiles INDEXED BY idx_profile_tuning_targets "
            "WHERE status IS NULL AND expiration_timestamp >= ? AND user_id <> '' "
            f"AND {key} <= strftime('%Y-%m-%dT%H:%M:%f', ?, 'unixepoch')"
        )
        params: tuple[Any, ...] = (now, now)
        if after is not None:
            # The plain lower bound lets the index seek; the row value is exact.
            stamp = after.created_at.isoformat()
            query += (
                f" AND {key} >= strftime('%Y-%m-%dT%H:%M:%f', ?)"
                f" AND ({key}, profile_id) > (strftime('%Y-%m-%dT%H:%M:%f', ?), ?)"
            )
            params += (stamp, stamp, after.profile_id)
        with self._lock:
            rows = self.conn.execute(
                f"{query} ORDER BY {key}, profile_id LIMIT ?", (*params, _PAGE)
            ).fetchall()
        return [
            ProfileTuningTarget(
                row["user_id"], row["profile_id"], _parse_iso(row["created_at"])
            )
            for row in rows
        ]

    def load_profile_tuning_input(
        self, *, user_id: str, profile_id: str, now: int
    ) -> ProfileTuningInput | None:
        """Read intact anchors and fresh admitted messages, then build the packet."""
        with self._lock:
            if self._subject_erasing(user_id):
                return None
            rows = self.profile_lifecycle_rows(user_id, "", profile_id=profile_id)
            if not rows:
                return None
            native = _decoded(rows[0])
            anchors: list[int] = sorted(set(native.get("source_interaction_ids") or ()))
            if (
                native["status"] is not None
                or native["expiration_timestamp"] < now
                or not 0 < len(anchors) <= _MAX_MESSAGES
            ):
                return None
            source = native.get("source") or ""
            evidence = self._evidence_candidates(
                user_id=user_id,
                source=source,
                anchors=anchors,
                fresh_after=native["last_modified_timestamp"] + 1,
                now=now,
            )
            predecessor_version = profile_version(rows[0])
            # After the last read: another connection may have begun the
            # subject's erasure since the first check.
            if self._subject_erasing(user_id):
                return None
        if evidence is None:
            return None
        return build_profile_tuning_input(
            org_id=self.org_id,
            project_id=_packet_project_id(),
            user_id=user_id,
            native=native,
            predecessor_version=predecessor_version,
            evidence_rows=evidence,
            now=now,
        )

    def _evidence_candidates(
        self,
        *,
        user_id: str,
        source: str,
        anchors: list[int],
        fresh_after: int,
        now: int,
    ) -> list[ProfileTuningEvidenceRow] | None:
        """Every anchor plus the newest fresh admitted messages, in native order.

        Anchors are the stored ``source_interaction_ids``, bound by id, owner
        and request provenance only: consolidation merges profiles across
        sources and keeps every merged anchor. Fresh evidence must come from
        the profile's own source.
        """
        select = (
            "SELECT i.interaction_id, i.request_id, r.session_id, lower(i.role) AS role, "
            "i.ingestion_seq, i.content, r.learning_admission, r.created_at "
            "FROM interactions i JOIN requests r "
            "ON r.request_id = i.request_id AND r.user_id = i.user_id "
            "WHERE i.user_id = ? "
            "AND r.evaluation_only = 0 AND lower(i.role) IN ('user', 'assistant') "
            f"AND trim(i.content, {_BLANK}) <> '' "
        )
        marks = ",".join("?" for _ in anchors)
        anchor_rows = self.conn.execute(
            f"{select} AND i.interaction_id IN ({marks})",  # noqa: S608
            (user_id, *anchors),
        ).fetchall()
        fresh_rows = self.conn.execute(
            f"{select} AND COALESCE(r.source, '') = ? "  # noqa: S608
            f"AND i.interaction_id NOT IN ({marks}) "
            "AND json_extract(r.learning_admission, '$.profile.eligible') = 1 "
            "AND i.ingestion_seq BETWEEN json_extract(r.learning_admission, '$.min_seq') "
            "AND json_extract(r.learning_admission, '$.max_seq') "
            "AND json_type(r.learning_admission, '$.admitted_at') IN ('integer', 'real') "
            "AND json_extract(r.learning_admission, '$.admitted_at') BETWEEN ? AND ? "
            "ORDER BY i.ingestion_seq DESC, i.interaction_id DESC LIMIT ?",
            (user_id, source, *anchors, fresh_after, now, _MAX_MESSAGES),
        ).fetchall()
        candidates = []
        for rows, fresh in ((anchor_rows, False), (fresh_rows, True)):
            for row in rows:
                admission = _admission(row["learning_admission"])
                received = _received(admission, row["created_at"])
                if received is None:
                    return None
                candidates.append((received, row, admission, fresh))
        if (
            sum(1 for received, *_ in candidates[: len(anchor_rows)] if received <= now)
            != len(anchors)
            or not any(
                fresh and row["role"] == "user" for _, row, _, fresh in candidates
            )
            or sum(len(row["content"].encode()) for _, row, _, _ in candidates)
            > _MAX_EVIDENCE_BYTES
        ):
            return None
        candidates.sort(
            key=lambda item: (
                item[0],
                item[1]["ingestion_seq"] is not None,
                item[1]["ingestion_seq"] or 0,
                item[1]["interaction_id"],
            )
        )
        return [
            {
                "interaction_id": row["interaction_id"],
                "request_id": row["request_id"],
                "session_id": row["session_id"],
                "role": row["role"],
                "observed_at": math.floor(received),
                "content": row["content"],
                "provenance_sha256": profile_tuning_evidence_guard(
                    session_id=row["session_id"],
                    ingestion_seq=row["ingestion_seq"],
                    admission=admission,
                    received=received,
                    is_anchor=not fresh,
                ),
                "fresh": fresh,
            }
            for received, row, admission, fresh in candidates
        ]

    # ------------------------------------------------------------------
    # Daily progress
    # ------------------------------------------------------------------

    def read_daily_profile_tuning_progress(
        self, *, day: date
    ) -> DailyProfileTuningProgress:
        """Return the cursor stored for ``day``; a deleted cursor profile restarts the scan."""
        with self._lock:
            row = self.conn.execute(
                "SELECT d.revision, d.complete, d.cursor_created_at, "
                "d.cursor_profile_id, p.user_id AS cursor_user_id "
                "FROM profile_tuning_daily_progress d "
                "LEFT JOIN profiles p ON p.profile_id = d.cursor_profile_id "
                "WHERE d.progress_day = ?",
                (day.isoformat(),),
            ).fetchone()
        if row is None:
            return DailyProfileTuningProgress()
        after = (
            ProfileTuningTarget(
                row["cursor_user_id"],
                row["cursor_profile_id"],
                _parse_iso(row["cursor_created_at"]),
            )
            if row["cursor_user_id"] is not None
            else None
        )
        return DailyProfileTuningProgress(after, bool(row["complete"]), row["revision"])

    def advance_daily_profile_tuning_progress(
        self,
        *,
        day: date,
        expected: DailyProfileTuningProgress,
        after: ProfileTuningTarget | None,
        complete: bool,
    ) -> bool:
        """Compare-and-set the single cursor; see the store contract."""
        if expected.complete:
            return False
        with self.commit_scope():
            stored = self.conn.execute(
                "SELECT progress_day, revision, complete "
                "FROM profile_tuning_daily_progress WHERE singleton = 1"
            ).fetchone()
            if stored is None or stored["progress_day"] < day.isoformat():
                current = expected.revision == 0
            else:
                current = (
                    stored["progress_day"] == day.isoformat()
                    and stored["revision"] == expected.revision
                    and not stored["complete"]
                )
            if not current:
                return False
            cursor = None
            if after is not None:
                cursor = self.conn.execute(
                    "SELECT profile_id, created_at FROM profiles "
                    "WHERE profile_id = ? AND user_id = ? "
                    "AND strftime('%Y-%m-%dT%H:%M:%f', created_at) "
                    "= strftime('%Y-%m-%dT%H:%M:%f', ?)",
                    (after.profile_id, after.user_id, after.created_at.isoformat()),
                ).fetchone()
            self.conn.execute(
                "INSERT INTO profile_tuning_daily_progress "
                "(singleton, progress_day, revision, cursor_created_at, "
                "cursor_profile_id, complete) VALUES (1, ?, ?, ?, ?, ?) "
                "ON CONFLICT (singleton) DO UPDATE SET "
                "progress_day = excluded.progress_day, revision = excluded.revision, "
                "cursor_created_at = excluded.cursor_created_at, "
                "cursor_profile_id = excluded.cursor_profile_id, "
                "complete = excluded.complete",
                (
                    day.isoformat(),
                    expected.revision + 1,
                    cursor["created_at"] if cursor else None,
                    cursor["profile_id"] if cursor else None,
                    int(complete),
                ),
            )
            return True

    # ------------------------------------------------------------------
    # Reservation and dispatch
    # ------------------------------------------------------------------

    def reserve_profile_tuning(self, selected: ProfileTuningInput) -> bool:
        """Insert the ``reserved`` row and its evidence before provider I/O."""
        user = self._user_in_scope(selected)
        bindings = _packet_bindings(selected)
        profile_id = selected.packet.profiles[0].native["profile_id"]
        with self.commit_scope():
            if self._subject_erasing(user) or not self._packet_is_current(
                selected, user, bindings
            ):
                return False
            inserted = self.conn.execute(
                "INSERT INTO profile_tuning_attempts (packet_id, operation_id, "
                "user_id, governance_subject_ref, profile_id, predecessor_version, "
                "predecessor_guard, root_request_id, candidate_version, "
                "evidence_count, reserved_at, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'reserved') "
                "ON CONFLICT (packet_id) DO NOTHING",
                (
                    selected.packet.packet_id,
                    str(profile_tuning_operation_id(selected.packet.packet_id)),
                    user,
                    self.governance_subject_ref_for_user(user),
                    profile_id,
                    selected.predecessor_version,
                    self._predecessor_guard(profile_id, user),
                    selected.root_request_id,
                    VERSION,
                    len(bindings),
                    time.time(),
                ),
            ).rowcount
            if inserted != 1:
                return False
            self.conn.executemany(
                "INSERT INTO profile_tuning_evidence (packet_id, interaction_id, "
                "request_id, role, source_sha256, provenance_sha256) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        selected.packet.packet_id,
                        *binding,
                        selected.evidence_guards[binding[0]],
                    )
                    for binding in bindings
                ],
            )
            return True

    def release_profile_tuning_reservation(self, selected: ProfileTuningInput) -> bool:
        """Delete a still-``reserved`` packet after a refusal before any answer.

        The delete and its status check are one statement inside the writer,
        so a concurrent settlement either commits first (the delete then
        matches nothing) or finds no reserved row.
        """
        user = self._user_in_scope(selected)
        with self.commit_scope():
            if self._subject_erasing(user):
                return False
            return (
                self.conn.execute(
                    "DELETE FROM profile_tuning_attempts "
                    "WHERE packet_id = ? AND user_id = ? AND status = 'reserved'",
                    (selected.packet.packet_id, user),
                ).rowcount
                == 1
            )

    def _check_dispatch(
        self, selected: ProfileTuningInput, hold: _SendHold, *, take: bool
    ) -> None:
        """One short writer transaction proving the packet may still be sent.

        With ``take``, records the send hold in the same transaction (its
        sidecar lock is already held); without, requires that hold to still
        be the packet's.
        """
        user = self._user_in_scope(selected)
        work = LearningWork(
            self.org_id,
            current_project_id() or "",
            user,
            "request",
            selected.root_request_id,
        )
        if self.in_commit_scope or current_learning_work() != work:
            raise ProfileTuningDispatchUnavailableError(
                "Profile tuner dispatch scope is unavailable"
            )
        bindings = _packet_bindings(selected)
        profile_id = selected.packet.profiles[0].native["profile_id"]
        with self.commit_scope():
            fence_learning_work(cast("BaseStorage", self))
            if self._subject_erasing(user):
                raise ProfileTuningDispatchUnavailableError(
                    "Profile tuner subject is unavailable"
                )
            if not self._packet_is_current(selected, user, bindings):
                raise ProfileTuningDispatchUnavailableError(
                    "Profile tuner evidence changed"
                )
            reserved = self.conn.execute(
                "SELECT predecessor_guard, governance_subject_ref, "
                "EXISTS (SELECT 1 FROM profile_tuning_send_holds h "
                "WHERE h.packet_id = a.packet_id AND h.lock_token = ?) AS held "
                "FROM profile_tuning_attempts a "
                "WHERE packet_id = ? AND user_id = ? AND root_request_id = ? "
                "AND candidate_version = ? AND status = 'reserved'",
                (
                    hold.token,
                    selected.packet.packet_id,
                    user,
                    selected.root_request_id,
                    VERSION,
                ),
            ).fetchone()
            if reserved is None or reserved[
                "predecessor_guard"
            ] != self._predecessor_guard(profile_id, user):
                raise ProfileTuningDispatchUnavailableError(
                    "Profile tuner reservation is unavailable"
                )
            if take:
                self._live_send_holds_locked(user)  # sweeps dead senders' holds
                self.conn.execute(
                    "INSERT INTO profile_tuning_send_holds "
                    "(packet_id, user_id, governance_subject_ref, hold_until, "
                    "lock_token) VALUES (?, ?, ?, ?, ?)",
                    (
                        selected.packet.packet_id,
                        user,
                        reserved["governance_subject_ref"],
                        hold.until,
                        hold.token,
                    ),
                )
            elif not reserved["held"]:
                raise ProfileTuningDispatchUnavailableError(
                    "Profile tuner send hold is gone"
                )

    @contextmanager
    def _dispatch_scope(self, selected: ProfileTuningInput) -> Iterator[None]:
        # Wall clock first: the monotonic deadline below then ends earlier.
        hold = self._take_sidecar(selected.packet.packet_id)
        deadline = time.monotonic() + _SEND_HOLD_SECONDS - _SEND_HOLD_MARGIN_SECONDS
        try:
            self._check_dispatch(selected, hold, take=True)
        except BaseException:
            _drop_sidecar(hold)
            raise
        outer = external_compute_admission.get()

        stop = threading.Event()
        renewer = threading.Thread(
            target=self._renew_send_hold,
            args=(hold, stop),
            name="profile-tuner-send-hold",
            daemon=True,
        )

        def finish() -> None:
            stop.set()
            try:
                if renewer.is_alive() and renewer is not threading.current_thread():
                    renewer.join()
            finally:
                self._release_send_hold(hold)

        def retired() -> None:
            with hold.lock:
                hold.calls -= 1
                last = hold.exited and hold.calls == 0
            if last:
                finish()

        def admit() -> None:
            # Imported here: loading SQLite storage must not load providers.
            from reflexio.server.llm._provider_concurrency import (
                on_current_provider_slot_retired,
            )

            if outer is not None:
                outer()
            with hold.lock:
                self._check_dispatch(selected, hold, take=False)
                # Admitted inside the transport's provider slot: the hold
                # lasts until this call's worker or native process has
                # physically retired, not only until the transport returns.
                hold.calls += 1
            if not on_current_provider_slot_retired(retired):
                with hold.lock:
                    hold.calls -= 1  # uncapped route: retired with the scope

        token = external_compute_admission.set(admit)
        try:
            renewer.start()
            with model_deadline(deadline):
                yield
        finally:
            external_compute_admission.reset(token)
            with hold.lock:
                hold.exited = True
                last = hold.calls == 0
            if last:
                finish()

    def _renew_send_hold(self, hold: _SendHold, stop: threading.Event) -> None:
        """Keep the hold live for as long as the scope runs.

        The scope exits only once the transport returned, so a synchronous
        upload that its deadline cannot interrupt still holds erasure off. A
        hold lapses by time only when its process is gone, and with it any
        in-process upload.
        """
        while not stop.wait(_SEND_HOLD_SECONDS / 4):
            with hold.lock:
                until = time.time() + _SEND_HOLD_SECONDS
                try:
                    with self.commit_scope():
                        renewed = self.conn.execute(
                            "UPDATE profile_tuning_send_holds SET hold_until = ? "
                            "WHERE lock_token = ? AND hold_until = ?",
                            (until, hold.token, hold.until),
                        ).rowcount
                except Exception as exc:  # noqa: BLE001 - retried at the next beat
                    logger.warning(
                        "event=profile_tuner_send_hold_renew_failed %s",
                        exception_detail(exc),
                    )
                    continue
                if renewed != 1:
                    return
                hold.until = until

    def _take_sidecar(self, packet_id: str) -> _SendHold:
        """Create and exclusively lock this scope's sidecar file."""
        token = uuid4().hex
        path = self._sidecar_path(token)
        # Closed by whichever thread retires the scope's last call.
        sidecar = sqlite3.connect(
            path, timeout=0, isolation_level=None, check_same_thread=False
        )
        try:
            sidecar.execute("BEGIN EXCLUSIVE")
        except BaseException:
            sidecar.close()
            raise
        return _SendHold(
            packet_id, time.time() + _SEND_HOLD_SECONDS, token, path, sidecar
        )

    def _release_send_hold(self, hold: _SendHold) -> None:
        try:
            with self.commit_scope():
                self.conn.execute(
                    "DELETE FROM profile_tuning_send_holds WHERE lock_token = ?",
                    (hold.token,),
                )
        except Exception as exc:  # noqa: BLE001 - a dead sender's hold is swept
            logger.warning(
                "event=profile_tuner_send_hold_release_failed %s",
                exception_detail(exc),
            )
        # Only after the row is gone: a row never outlives a live lock unseen.
        _drop_sidecar(hold)

    def _sidecar_path(self, token: str) -> str:
        """Next to the database, so every process that opens it finds it."""
        directory = (
            Path(tempfile.gettempdir())
            if self.db_path == ":memory:"
            else Path(self.db_path).resolve().parent
        )
        return str(directory / f".profile-tuning-send-{token}.lock")

    def _live_send_holds_locked(self, user_id: str) -> bool:
        """Inside a writer: whether a live send holds the user; drops dead holds.

        Live means its lease has not lapsed or its sender still holds the
        sidecar lock. Neither alone is trusted: a wall-clock jump can lapse a
        live sender's lease, and a crashed sender's completion worker may still
        be sending inside its lease.
        """
        live = False
        now = time.time()
        for row in self.conn.execute(
            "SELECT packet_id, hold_until, lock_token FROM profile_tuning_send_holds "
            "WHERE user_id = ?",
            (user_id,),
        ).fetchall():
            if row["hold_until"] > now or _sender_alive(
                self._sidecar_path(row["lock_token"])
            ):
                live = True
            else:
                # The lock is confirmed free: its dead sender left the file.
                Path(self._sidecar_path(row["lock_token"])).unlink(missing_ok=True)
                self.conn.execute(
                    "DELETE FROM profile_tuning_send_holds WHERE lock_token = ?",
                    (row["lock_token"],),
                )
        return live

    def _refuse_clear_during_profile_tuning_send_locked(self, user_id: str) -> None:
        """Inside the user clear's writer: refuse while a live send holds the user."""
        if self._live_send_holds_locked(user_id):
            raise ProfileTuningSendInFlightError(time.time() + _SEND_HOLD_POLL_SECONDS)

    def profile_tuning_dispatch_scope(
        self, selected: ProfileTuningInput
    ) -> AbstractContextManager[None]:
        """Admit provider sends for this packet only while it is still dispatchable.

        SQLite has one writer, and learning compute refuses to run inside it,
        so the writer is not held across the model call. The full check runs
        on entry and again at every compute admission inside the scope, the
        point the shared transports reach immediately before sending, after
        any capacity wait. ``finish_profile_tuning`` re-validates before
        writing.

        The entry check also records the send hold (module docstring), so a
        subject erasure that starts after it waits until the scope exits or
        the hold lapses; every call inside the scope is bounded by a deadline
        that ends before the hold does, and an admission once the hold is
        about to lapse is refused.
        """
        return self._dispatch_scope(selected)

    def finish_profile_tuning(
        self,
        selected: ProfileTuningInput,
        outcome: Literal["preserve", "failed"] | MultiSourceProfileCorrection,
        *,
        embedding: Sequence[float] | None = None,
        served_model: str | None = None,
    ) -> bool:
        """Settle a ``reserved`` packet once.

        A decision (``preserve`` or a correction) holds only for the packet it
        was made on: if the evidence or the predecessor the packet was reserved
        against changed, the packet settles ``invalidated`` instead.
        """
        user = self._user_in_scope(selected)
        packet_id = selected.packet.packet_id
        bindings = _packet_bindings(selected)
        if isinstance(outcome, str):
            if outcome not in {"preserve", "failed"}:
                raise ValueError("Unknown profile tuner terminal outcome")
            with self.commit_scope():
                if self._subject_erasing(user):
                    return False
                if outcome == "preserve" and not self._reservation_is_current(
                    selected, user, bindings
                ):
                    self._settle(packet_id, user, "invalidated", served_model)
                    return False
                return self._settle(packet_id, user, outcome, served_model)
        _check_pending_correction(selected, outcome, bindings)
        vector = self._embedding_text(embedding)
        with self.commit_scope():
            if self._subject_erasing(user):
                return False
            if not self._reservation_is_current(selected, user, bindings):
                self._settle(packet_id, user, "invalidated", served_model)
                return False
            return self._persist_pending(packet_id, user, outcome, vector, served_model)

    def _reservation_is_current(
        self, selected: ProfileTuningInput, user: str, bindings: list[Binding]
    ) -> bool:
        """Inside the writer: the evidence and the reserved predecessor still hold.

        The predecessor guard also covers derived columns (the embedding) that
        the canonical version leaves out, so a re-embedded predecessor fails it.
        """
        if not self._packet_is_current(selected, user, bindings):
            return False
        reserved = self.conn.execute(
            "SELECT profile_id, predecessor_guard FROM profile_tuning_attempts "
            "WHERE packet_id = ? AND user_id = ? AND status = 'reserved'",
            (selected.packet.packet_id, user),
        ).fetchone()
        return reserved is None or reserved["predecessor_guard"] == (
            self._predecessor_guard(reserved["profile_id"], user)
        )

    def _settle(
        self,
        packet_id: str,
        user: str,
        status: ProfileTuningStatus,
        served_model: str | None,
    ) -> bool:
        """Settle a ``reserved`` packet; True only when this call settled it.

        Deleting a packet's evidence invalidates a live reservation in the
        deleting commit (the ``profile_tuning_evidence_deleted`` trigger). When
        that commit won the race, the status stays ``invalidated`` but the
        model that answered is still recorded.
        """
        settled = (
            self.conn.execute(
                "UPDATE profile_tuning_attempts SET status = ?, served_model = ? "
                "WHERE packet_id = ? AND user_id = ? AND status = 'reserved'",
                (status, served_model, packet_id, user),
            ).rowcount
            == 1
        )
        if not settled and served_model is not None:
            self.conn.execute(
                "UPDATE profile_tuning_attempts SET served_model = ? "
                "WHERE packet_id = ? AND user_id = ? "
                "AND status = 'invalidated' AND served_model IS NULL",
                (served_model, packet_id, user),
            )
        return settled

    def _embedding_text(self, embedding: Sequence[float] | None) -> str:
        if (
            embedding is None
            or len(embedding) != self.embedding_dimensions
            or not all(math.isfinite(float(value)) for value in embedding)
        ):
            raise ValueError(
                "Profile tuner correction requires a finite "
                f"{self.embedding_dimensions}-dimensional embedding"
            )
        return json.dumps([float(value) for value in embedding], allow_nan=False)

    def _persist_pending(
        self,
        packet_id: str,
        user: str,
        outcome: MultiSourceProfileCorrection,
        vector: str,
        served_model: str | None,
    ) -> bool:
        reserved = self.conn.execute(
            "SELECT attempt_id FROM profile_tuning_attempts "
            "WHERE packet_id = ? AND user_id = ? AND status = 'reserved'",
            (packet_id, user),
        ).fetchone()
        if reserved is None:
            return False
        current = self.conn.execute(
            "SELECT attempt_id FROM profile_tuning_attempts "
            "WHERE profile_id = ? AND user_id = ? AND status = 'pending'",
            (outcome.predecessor_id, user),
        ).fetchone()
        # Reservation order is ``attempt_id`` order. A result that finished
        # out of order cannot replace a newer pending correction.
        if current is not None and current["attempt_id"] > reserved["attempt_id"]:
            self._settle(packet_id, user, "invalidated", served_model)
            return False
        if current is not None:
            self.conn.execute(
                "UPDATE profile_tuning_attempts SET status = 'invalidated', "
                "content = NULL, embedding = NULL WHERE attempt_id = ?",
                (current["attempt_id"],),
            )
        self.conn.execute(
            "UPDATE profile_tuning_attempts SET status = 'pending', content = ?, "
            "embedding = ?, served_model = ? WHERE attempt_id = ?",
            (outcome.content, vector, served_model, reserved["attempt_id"]),
        )
        cited = self.conn.executemany(
            "UPDATE profile_tuning_evidence SET citation_order = ? "
            "WHERE packet_id = ? AND interaction_id = ?",
            [
                (order, packet_id, item.interaction_id)
                for order, item in enumerate(outcome.evidence, start=1)
            ],
        ).rowcount
        if cited != len(outcome.evidence):
            raise RuntimeError("Profile tuner correction lost a reserved citation")
        return True

    # ------------------------------------------------------------------
    # Pending proposals
    # ------------------------------------------------------------------

    def get_pending_profile_tuning(
        self, *, user_id: str, proposal_id: str | UUID, lock: bool = False
    ) -> PendingProfileTuning | None:
        """Rebuild a pending correction while every reserved evidence row holds."""
        if lock and not self.in_commit_scope:
            raise ValueError("Locked profile tuner read requires the writer scope")
        with self._lock:
            if self._subject_erasing(user_id):
                return None
            return self._pending(user_id, str(proposal_id), lock=lock)

    def _pending(
        self, user_id: str, operation_id: str, *, lock: bool
    ) -> PendingProfileTuning | None:
        attempt = self.conn.execute(
            "SELECT a.packet_id, a.operation_id, a.profile_id, a.predecessor_version, "
            "a.predecessor_guard, a.root_request_id, a.content, a.embedding, "
            "a.evidence_count, p.status AS profile_status, "
            "p.source_interaction_ids AS anchors, COALESCE(p.source, '') AS source "
            "FROM profile_tuning_attempts a JOIN profiles p "
            "ON p.profile_id = a.profile_id AND p.user_id = a.user_id "
            "WHERE a.user_id = ? AND a.operation_id = ? AND a.status = 'pending'",
            (user_id, operation_id),
        ).fetchone()
        if attempt is None or (
            lock
            and (
                attempt["profile_status"] is not None
                or self._predecessor_guard(attempt["profile_id"], user_id)
                != attempt["predecessor_guard"]
            )
        ):
            return None
        anchors = set(json.loads(attempt["anchors"] or "[]"))
        rows = self.conn.execute(
            "SELECT e.interaction_id, e.request_id, e.source_sha256, "
            "e.provenance_sha256, e.citation_order, i.content, i.ingestion_seq, "
            "r.session_id, r.learning_admission, r.created_at, "
            "COALESCE(r.source, '') AS source "
            "FROM profile_tuning_evidence e "
            "JOIN interactions i ON i.interaction_id = e.interaction_id "
            "AND i.request_id = e.request_id AND i.user_id = ? AND lower(i.role) = e.role "
            "JOIN requests r ON r.request_id = i.request_id AND r.user_id = i.user_id "
            "AND r.evaluation_only = 0 "
            "WHERE e.packet_id = ? "
            # The last read: an erasure another connection began after the
            # caller's barrier check still hides everything this returns.
            "AND NOT EXISTS (SELECT 1 FROM subject_write_barriers b "
            "WHERE b.org_id = ? AND b.subject_ref = ? "
            "AND b.status IN ('erasing', 'erased')) "
            "ORDER BY e.citation_order IS NULL, e.citation_order",
            (
                user_id,
                attempt["packet_id"],
                self.org_id,
                self.governance_subject_ref_for_user(user_id),
            ),
        ).fetchall()
        if len(rows) != attempt["evidence_count"]:
            return None
        for row in rows:
            admission = _admission(row["learning_admission"])
            received = _received(admission, row["created_at"])
            anchor = row["interaction_id"] in anchors
            if (
                received is None
                or not (anchor or row["source"] == attempt["source"])
                or _source_sha256(row["content"]) != row["source_sha256"]
                or profile_tuning_evidence_guard(
                    session_id=row["session_id"],
                    ingestion_seq=row["ingestion_seq"],
                    admission=admission,
                    received=received,
                    is_anchor=anchor,
                )
                != row["provenance_sha256"]
            ):
                return None
        evidence = tuple(
            ProfileCorrectionEvidence(
                row["request_id"],
                row["interaction_id"],
                row["source_sha256"],
                row["content"],
            )
            for row in rows
            if row["citation_order"] is not None
        )
        if not evidence:
            return None
        return PendingProfileTuning(
            correction=MultiSourceProfileCorrection(
                UUID(attempt["operation_id"]),
                attempt["root_request_id"],
                attempt["profile_id"],
                attempt["predecessor_version"],
                evidence,
                attempt["content"],
            ),
            embedding=[float(value) for value in json.loads(attempt["embedding"])],
        )

    def list_pending_profile_tunings(
        self, *, user_id: str
    ) -> list[PendingProfileTuning]:
        """Every intact pending proposal of the owner, oldest reservation first."""
        with self._lock:
            if self._subject_erasing(user_id):
                return []
            ids = [
                row["operation_id"]
                for row in self.conn.execute(
                    "SELECT operation_id FROM profile_tuning_attempts "
                    "WHERE user_id = ? AND status = 'pending' ORDER BY attempt_id",
                    (user_id,),
                ).fetchall()
            ]
            pending = [self._pending(user_id, item, lock=False) for item in ids]
        return [item for item in pending if item is not None]

    def _has_pending_profile_tuning(self, user_id: str) -> bool:
        """Whether ``user_id`` holds any pending proposal; no validation."""
        with self._lock:
            return (
                self.conn.execute(
                    "SELECT 1 FROM profile_tuning_attempts "
                    "WHERE user_id = ? AND status = 'pending' LIMIT 1",
                    (user_id,),
                ).fetchone()
                is not None
            )

    def _servable_profile_tunings(
        self, user_id: str, *, now: int
    ) -> dict[str, ServableProfileTuning]:
        """Pending corrections of ``user_id`` that search may serve, by profile.

        The checks of a locked ``get_pending_profile_tuning`` without taking
        the writer: the subject is not under erasure, the predecessor is
        active, unexpired at ``now`` and unchanged since reservation, and every
        reserved evidence row still matches its recorded hash and provenance.
        Rejected, confirmed and invalidated proposals hold no content and are
        never returned. Checks the search deadline between proposals; a caller
        that needs the result to agree with later reads holds one snapshot.
        """
        servable: dict[str, ServableProfileTuning] = {}
        with self._lock:
            if self._subject_erasing(user_id):
                return servable
            rows = self.conn.execute(
                "SELECT a.operation_id, a.profile_id, a.predecessor_guard, "
                "a.root_request_id, a.embedding "
                "FROM profile_tuning_attempts a JOIN profiles p "
                "ON p.profile_id = a.profile_id AND p.user_id = a.user_id "
                "WHERE a.user_id = ? AND a.status = 'pending' "
                "AND p.status IS NULL AND p.expiration_timestamp >= ? "
                "ORDER BY a.attempt_id",
                (user_id, now),
            ).fetchall()
            for row in rows:
                search_runtime.checkpoint()
                if (
                    self._predecessor_guard(row["profile_id"], user_id)
                    != row["predecessor_guard"]
                ):
                    continue
                pending = self._pending(user_id, row["operation_id"], lock=False)
                if pending is None:
                    continue
                correction = pending.correction
                servable[row["profile_id"]] = ServableProfileTuning(
                    proposal_id=row["operation_id"],
                    content=correction.content,
                    embedding=row["embedding"],
                    root_request_id=row["root_request_id"],
                    source_interaction_ids=tuple(
                        item.interaction_id for item in correction.evidence
                    ),
                )
        return servable

    def mark_profile_tuning_confirmed(
        self, *, user_id: str, proposal_id: str | UUID
    ) -> bool:
        """Move a pending proposal to ``confirmed`` in the publication's commit."""
        return self._close_pending(
            user_id, str(proposal_id), "confirmed", require_current=False
        )

    def reject_pending_profile_tuning(
        self, *, user_id: str, proposal_id: str | UUID
    ) -> bool:
        """Withdraw a pending proposal still bound to the current profile."""
        return self._close_pending(
            user_id, str(proposal_id), "rejected", require_current=True
        )

    def get_profile_tuning_status(
        self, *, user_id: str, proposal_id: str | UUID
    ) -> ProfileTuningStatus | None:
        """The owner's decision status; refuses once the subject is being erased."""
        with self._lock:
            subject_ref = self.governance_subject_ref_for_user(user_id)
            if self._active_subject_barrier_locked(subject_ref) is not None:
                raise SubjectWriteBarrierError(
                    f"subject {subject_ref} is blocked by an erasure barrier"
                )
            row = self.conn.execute(
                "SELECT status FROM profile_tuning_attempts "
                "WHERE user_id = ? AND operation_id = ?",
                (user_id, str(proposal_id)),
            ).fetchone()
        return None if row is None else row["status"]

    def page_pending_profile_tunings(
        self, *, after: int = 0, limit: int
    ) -> PendingProfileTuningPage:
        """Settleable pending corrections after ``after``, in reservation order."""
        if limit <= 0:
            raise ValueError("Pending profile tuner page needs a positive limit")
        now = int(time.time())
        with self._lock:
            # At most ``limit`` candidates, read from the pending-only partial
            # index so the retained decision history is never scanned (it
            # holds at most one row per profile); every filter runs on those
            # candidates.
            rows = self.conn.execute(
                "SELECT a.attempt_id, a.user_id, a.operation_id, a.served_model, "
                "a.reserved_at, a.governance_subject_ref, "
                "p.content AS predecessor_content, p.expiration_timestamp "
                "FROM profile_tuning_attempts a "
                "INDEXED BY idx_profile_tuning_pending_user JOIN profiles p "
                "ON p.profile_id = a.profile_id AND p.user_id = a.user_id "
                "WHERE a.status = 'pending' AND a.attempt_id > ? "
                "ORDER BY a.attempt_id LIMIT ?",
                (after, limit),
            ).fetchall()
            items = []
            for row in rows:
                # Confirmation refuses an expired predecessor; so does the page.
                if row["expiration_timestamp"] < now or (
                    self._active_subject_barrier_locked(row["governance_subject_ref"])
                    is not None
                ):
                    continue
                # As a confirmation would read it: a proposal whose predecessor
                # changed can be settled by neither action, so it is not shown.
                proposal = self._pending(row["user_id"], row["operation_id"], lock=True)
                if proposal is not None:
                    items.append(
                        PendingProfileTuningReview(
                            user_id=row["user_id"],
                            predecessor_content=row["predecessor_content"],
                            proposal=proposal,
                            served_model=row["served_model"],
                            reserved_at=datetime.fromtimestamp(
                                row["reserved_at"], tz=UTC
                            ),
                        )
                    )
        return PendingProfileTuningPage(
            items=items,
            next_cursor=rows[-1]["attempt_id"] if len(rows) == limit else None,
        )

    def _close_pending(
        self,
        user_id: str,
        operation_id: str,
        status: Literal["confirmed", "rejected"],
        *,
        require_current: bool,
    ) -> bool:
        with self.commit_scope():
            if self._subject_erasing(user_id):
                return False
            attempt = self.conn.execute(
                "SELECT a.attempt_id, a.profile_id, a.predecessor_guard, "
                "p.status AS profile_status, p.profile_id AS live_profile "
                "FROM profile_tuning_attempts a LEFT JOIN profiles p "
                "ON p.profile_id = a.profile_id AND p.user_id = a.user_id "
                "WHERE a.user_id = ? AND a.operation_id = ? AND a.status = 'pending'",
                (user_id, operation_id),
            ).fetchone()
            if attempt is None or (
                require_current
                and (
                    attempt["live_profile"] is None
                    or attempt["profile_status"] is not None
                    or self._predecessor_guard(attempt["profile_id"], user_id)
                    != attempt["predecessor_guard"]
                )
            ):
                return False
            self.conn.execute(
                "UPDATE profile_tuning_attempts SET status = ?, content = NULL, "
                "embedding = NULL WHERE attempt_id = ?",
                (status, attempt["attempt_id"]),
            )
            return True

    def recent_profile_tuning_outcomes(
        self, *, limit: int
    ) -> list[ProfileTuningOutcome]:
        """Up to ``limit`` decisions of subjects not under erasure, newest first."""
        if limit <= 0:
            return []
        with self._lock:
            rows = self.conn.execute(
                "SELECT packet_id, operation_id, user_id, profile_id, status, "
                "served_model, reserved_at FROM profile_tuning_attempts a "
                "WHERE NOT EXISTS (SELECT 1 FROM subject_write_barriers b "
                "WHERE b.org_id = ? AND b.subject_ref = a.governance_subject_ref "
                "AND b.status IN ('erasing', 'erased')) "
                "ORDER BY attempt_id DESC LIMIT ?",
                (self.org_id, limit),
            ).fetchall()
        return [
            ProfileTuningOutcome(
                packet_id=row["packet_id"],
                operation_id=UUID(row["operation_id"]),
                user_id=row["user_id"],
                profile_id=row["profile_id"],
                status=row["status"],
                served_model=row["served_model"],
                reserved_at=datetime.fromtimestamp(row["reserved_at"], tz=UTC),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Erasure
    # ------------------------------------------------------------------

    def _erase_profile_tuning_for_user_locked(self, user_id: str) -> int:
        """Delete the user's attempts, evidence and publication receipts.

        Called inside the user clear's transaction. A purged profile keeps its
        row, so no trigger would remove its proposal content.
        """
        prefix = profile_repair_receipt_prefix(
            self.governance_subject_ref_for_user(user_id)
        )
        self.conn.execute(
            "DELETE FROM _operation_state WHERE substr(service_name, 1, ?) = ?",
            (len(prefix), prefix),
        )
        # Only lapsed holds remain here: the clear waited for live ones.
        self.conn.execute(
            "DELETE FROM profile_tuning_send_holds WHERE user_id = ?", (user_id,)
        )
        return self.conn.execute(
            "DELETE FROM profile_tuning_attempts WHERE user_id = ?", (user_id,)
        ).rowcount

    def _erase_profile_tuning_for_profile_locked(self, profile_id: str) -> None:
        """Delete every attempt on a profile whose content is being purged."""
        self.conn.execute(
            "DELETE FROM profile_tuning_attempts WHERE profile_id = ?", (profile_id,)
        )

    # ------------------------------------------------------------------
    # Internal checks
    # ------------------------------------------------------------------

    def _user_in_scope(self, selected: ProfileTuningInput) -> str:
        packet = selected.packet
        if packet.org_id != self.org_id or packet.project_id != _packet_project_id():
            raise ValueError("Profile tuner packet is outside its active scope")
        return packet.owner_id

    def _subject_erasing(self, user_id: str) -> bool:
        return (
            self._active_subject_barrier_locked(
                self.governance_subject_ref_for_user(user_id)
            )
            is not None
        )

    def _predecessor_guard(self, profile_id: str, user_id: str) -> str | None:
        row = self.conn.execute(
            f"SELECT {', '.join(_GUARD_COLUMNS)} FROM profiles "  # noqa: S608
            "WHERE profile_id = ? AND user_id = ?",
            (profile_id, user_id),
        ).fetchone()
        return profile_tuning_predecessor_guard(row) if row is not None else None

    def _packet_is_current(
        self, selected: ProfileTuningInput, user: str, bindings: list[Binding]
    ) -> bool:
        """Inside the writer: the profile version and every evidence row still match."""
        profile_id = selected.packet.profiles[0].native["profile_id"]
        rows = self.profile_lifecycle_rows(user, "", profile_id=profile_id, lock=True)
        if (
            not rows
            or rows[0]["status"] is not None
            or rows[0]["expiration_timestamp"] < int(time.time())
            or profile_version(rows[0]) != selected.predecessor_version
        ):
            return False
        profile = _decoded(rows[0])
        anchors = set(profile.get("source_interaction_ids") or ())
        ids = [binding[0] for binding in bindings]
        current = self.conn.execute(
            "SELECT i.interaction_id, i.request_id, lower(i.role) AS role, i.content, "
            "i.ingestion_seq, r.session_id, r.learning_admission, r.created_at, "
            "COALESCE(r.source, '') AS source "
            "FROM interactions i JOIN requests r "
            "ON r.request_id = i.request_id AND r.user_id = i.user_id "
            f"WHERE i.user_id = ? AND i.interaction_id IN ({','.join('?' for _ in ids)}) "  # noqa: S608
            "AND r.evaluation_only = 0 ORDER BY i.interaction_id",
            (user, *ids),
        ).fetchall()
        found: list[Binding] = []
        for row in current:
            admission = _admission(row["learning_admission"])
            received = _received(admission, row["created_at"])
            # Anchors keep their own source; fresh rows need the profile's.
            anchor = row["interaction_id"] in anchors
            if received is None or not (
                anchor
                or (
                    row["source"] == (profile.get("source") or "")
                    and _admitted(
                        admission,
                        row["ingestion_seq"],
                        profile["last_modified_timestamp"] + 1,
                        selected.packet.cutoff,
                    )
                )
            ):
                return False
            guard = profile_tuning_evidence_guard(
                session_id=row["session_id"],
                ingestion_seq=row["ingestion_seq"],
                admission=admission,
                received=received,
                is_anchor=anchor,
            )
            if selected.evidence_guards.get(row["interaction_id"]) != guard:
                return False
            found.append(
                (
                    row["interaction_id"],
                    row["request_id"],
                    row["role"],
                    _source_sha256(row["content"]),
                )
            )
        return found == bindings


def _admitted(
    admission: Mapping[str, Any], seq: int | None, after: int, cutoff: int
) -> bool:
    """Whether a fresh row is admitted to the profile stream in ``[after, cutoff]``."""
    profile = admission.get("profile")
    admitted = admission.get("admitted_at")
    low, high = admission.get("min_seq"), admission.get("max_seq")
    return (
        isinstance(profile, dict)
        and profile.get("eligible") is True
        and isinstance(seq, int)
        and isinstance(low, int)
        and isinstance(high, int)
        and low <= seq <= high
        and isinstance(admitted, int | float)
        and not isinstance(admitted, bool)
        and after <= admitted <= cutoff
    )


def _packet_bindings(selected: ProfileTuningInput) -> list[Binding]:
    bindings = []
    for item in selected.packet.evidence:
        if item.interaction_id is None or item.role not in {"user", "assistant"}:
            raise ValueError(
                "Profile tuner packet requires native conversation evidence"
            )
        bindings.append(
            (
                item.interaction_id,
                selected.evidence_requests[item.evidence_id],
                item.role,
                _source_sha256(item.text),
            )
        )
    if len({binding[0] for binding in bindings}) != len(bindings):
        raise ValueError("Profile tuner evidence has duplicate native interactions")
    if not any(
        binding[1] == selected.root_request_id and binding[2] == "user"
        for binding in bindings
    ):
        raise ValueError("Profile tuner packet requires a native user root")
    return sorted(bindings)


def _check_pending_correction(
    selected: ProfileTuningInput,
    outcome: MultiSourceProfileCorrection,
    bindings: list[Binding],
) -> None:
    approved = set(bindings)
    if (
        outcome.operation_id != profile_tuning_operation_id(selected.packet.packet_id)
        or outcome.request_id != selected.root_request_id
        or outcome.predecessor_id != selected.packet.profiles[0].native["profile_id"]
        or outcome.predecessor_version != selected.predecessor_version
        or not outcome.content.strip()
        or not outcome.evidence
        or len({item.interaction_id for item in outcome.evidence})
        != len(outcome.evidence)
        or not all(
            (
                item.interaction_id,
                item.request_id,
                "user",
                _source_sha256(item.quote),
            )
            in approved
            and _source_sha256(item.quote) == item.source_sha256
            for item in outcome.evidence
        )
    ):
        raise ValueError("Profile tuner correction does not bind its reserved packet")
