"""The SQLite ``ProfileTuningStore`` on a real database, with no provider."""

from __future__ import annotations

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import litellm
import pytest

from reflexio.models.api_schema.domain.entities import UserProfile
from reflexio.models.api_schema.service_schemas import DeleteUserProfileRequest
from reflexio.server.llm._provider_concurrency import (
    named_provider_slot,
    retain_current_provider_slot,
)
from reflexio.server.llm.call_deadline import model_call_deadline
from reflexio.server.llm.compute_admission import (
    ComputeAdmissionError,
    admit_external_compute,
)
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.services.configurator.configurator import DefaultConfigurator
from reflexio.server.services.durable_learning.learning_admission import (
    LearningWork,
    learning_work_scope,
)
from reflexio.server.services.durable_learning.user_lease import (
    user_extraction_lease,
)
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from reflexio.server.services.offline_tuner.profile.dispatch import (
    dispatch_profile_tuning,
)
from reflexio.server.services.offline_tuner.profile.method import Repair
from reflexio.server.services.offline_tuner.profile.receipt import (
    profile_repair_receipt_prefix,
)
from reflexio.server.services.offline_tuner.profile.records import (
    DailyProfileTuningProgress,
    ProfileTuningDispatchUnavailableError,
    ProfileTuningInput,
)
from reflexio.server.services.offline_tuner.profile.store import ProfileTuningStore
from reflexio.server.services.storage import (
    sqlite_storage as sqlite_storage_module,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.storage.sqlite_storage import (
    _profile_tuning as profile_tuning_module,
)
from reflexio.server.services.storage.sqlite_storage._profile_tuning import (
    migrate_profile_tuning,
)
from reflexio.test_support.learning_transition import qualify_empty_learning_scope
from tests.server.services.local_offline_tuner.support import (
    PROVIDER_KEYS,
    refuse_network,
)

USER = "user-a"
PROFILE = "profile-a"


def _schema(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    return conn.execute(
        "SELECT type, name, sql FROM sqlite_master ORDER BY type, name"
    ).fetchall()


@pytest.fixture
def storage(tmp_path, monkeypatch) -> Iterator[SQLiteStorage]:
    monkeypatch.setattr(
        SQLiteStorage,
        "_get_embedding",
        lambda self, *_args, **_kwargs: [0.1] * self.embedding_dimensions,
    )
    store = SQLiteStorage(
        org_id=f"org-{uuid.uuid4().hex[:8]}", db_path=str(tmp_path / "tuner.db")
    )
    qualify_empty_learning_scope(store)
    yield store
    store.conn.close()


class World:
    """One profile anchored on a legacy request, plus one admitted fresh request."""

    def __init__(self, storage: SQLiteStorage) -> None:
        self.storage = storage
        self.now = int(time.time()) + 10
        self.modified = self.now - 1000
        self.seq = 0
        self.anchor = self.interaction("r-anchor", "user", "I drink tea daily.")
        self.request("r-anchor", session="s-old", admission=None)
        self.add_profile(PROFILE, "Drinks tea.", [self.anchor])
        self.fresh_user = self.admitted(
            "r-fresh", [("user", "I switched to coffee."), ("assistant", "Noted.")]
        )[0]

    def request(
        self,
        request_id: str,
        *,
        session: str,
        admission: dict[str, Any] | None,
        source: str = "",
    ) -> None:
        self.storage.conn.execute(
            "INSERT INTO requests (request_id, user_id, created_at, source, "
            "session_id, learning_admission) VALUES (?, ?, ?, ?, ?, ?)",
            (
                request_id,
                USER,
                "2026-01-01T00:00:00+00:00",
                source,
                session,
                json.dumps(admission) if admission else None,
            ),
        )
        self.storage.conn.commit()

    def interaction(
        self, request_id: str, role: str, content: str, seq: int | None = None
    ) -> int:
        cursor = self.storage.conn.execute(
            "INSERT INTO interactions (user_id, content, request_id, created_at, "
            "role, ingestion_seq) VALUES (?, ?, ?, ?, ?, ?)",
            (USER, content, request_id, "2026-01-01T00:00:00+00:00", role, seq),
        )
        self.storage.conn.commit()
        return int(cursor.lastrowid or 0)

    def admitted(
        self, request_id: str, messages: list[tuple[str, str]], source: str = ""
    ) -> list[int]:
        start = self.seq + 1
        ids = []
        for role, content in messages:
            self.seq += 1
            ids.append(self.interaction(request_id, role, content, self.seq))
        self.request(
            request_id,
            session="s-new",
            source=source,
            admission={
                "profile": {"eligible": True},
                "min_seq": start,
                "max_seq": self.seq,
                "admitted_at": float(self.now - 500 + self.seq),
            },
        )
        return ids

    def add_profile(
        self, profile_id: str, content: str, anchors: list[int], user: str = USER
    ) -> None:
        self.storage.add_user_profile(
            user,
            [
                UserProfile(
                    profile_id=profile_id,
                    user_id=user,
                    content=content,
                    last_modified_timestamp=self.modified,
                    generated_from_request_id="r-anchor",
                    source_interaction_ids=anchors,
                )
            ],
        )

    def load(self, now: int | None = None) -> ProfileTuningInput:
        selected = self.storage.load_profile_tuning_input(
            user_id=USER, profile_id=PROFILE, now=now or self.now
        )
        assert selected is not None
        return selected

    def correction(self, selected: ProfileTuningInput, content: str = "Drinks coffee."):
        root = next(
            item.evidence_id
            for item in selected.packet.evidence
            if item.interaction_id == self.fresh_user
        )
        return selected.bind_correction(
            Repair(
                action="repair", content=content, evidence_ids=[root], reason="switch"
            )
        )

    def embedding(self) -> list[float]:
        return [0.25] * self.storage.embedding_dimensions

    def pending(self, selected: ProfileTuningInput, content: str = "Drinks coffee."):
        assert self.storage.reserve_profile_tuning(selected)
        correction = self.correction(selected, content)
        assert self.storage.finish_profile_tuning(
            selected, correction, embedding=self.embedding(), served_model="m-1"
        )
        return correction

    def rows(self, table: str) -> list[sqlite3.Row]:
        return self.storage.conn.execute(f"SELECT * FROM {table}").fetchall()  # noqa: S608

    def erase(self, user: str = USER) -> None:
        self.storage.conn.execute(
            "INSERT INTO subject_write_barriers VALUES (?, ?, 'purge', 'erasing', "
            "NULL, NULL, 0, 0)",
            (self.storage.org_id, self.storage.governance_subject_ref_for_user(user)),
        )
        self.storage.conn.commit()


@pytest.fixture
def world(storage: SQLiteStorage) -> World:
    return World(storage)


def _fts(storage: SQLiteStorage) -> tuple[list[Any], list[Any]]:
    return (
        [
            tuple(row)
            for row in storage.conn.execute(
                "SELECT rowid, content FROM profile_tuning_pending_fts"
            )
        ],
        [
            row[0]
            for row in storage.conn.execute(
                "SELECT rowid FROM profile_tuning_pending_unicode_fts"
            )
        ],
    )


def test_sqlite_storage_implements_the_port(storage: SQLiteStorage) -> None:
    store: ProfileTuningStore = storage
    assert store is storage


def test_migration_is_idempotent_and_survives_a_reopen(
    storage: SQLiteStorage, tmp_path
) -> None:
    before = _schema(storage.conn)
    migrate_profile_tuning(storage.conn)
    storage._apply_profile_tuning_migration()
    assert _schema(storage.conn) == before
    names = {name for _, name, _ in before}
    assert {
        "profile_tuning_daily_progress",
        "profile_tuning_attempts",
        "profile_tuning_evidence",
        "profile_tuning_pending_fts",
        "profile_tuning_pending_unicode_fts",
        "idx_profile_tuning_one_pending",
        "idx_profile_tuning_pending_user",
    } <= names
    storage.conn.execute("PRAGMA user_version = 0")
    storage.conn.commit()
    reopened = SQLiteStorage(org_id=storage.org_id, db_path=storage.db_path)
    try:
        assert _schema(reopened.conn) == before
    finally:
        reopened.conn.close()


def test_input_names_the_local_project_and_the_admitted_root(world: World) -> None:
    selected = world.load()
    assert selected.packet.project_id == "local"
    assert selected.root_request_id == "r-fresh"
    assert [item.interaction_id for item in selected.packet.evidence] == [
        world.anchor,
        world.fresh_user,
        world.fresh_user + 1,
    ]
    # The packet identity holds no wall-clock value.
    assert world.load(world.now + 86_400).packet.packet_id == selected.packet.packet_id


def test_input_requires_profile_admission(world: World, storage: SQLiteStorage) -> None:
    storage.conn.execute(
        "UPDATE requests SET learning_admission = json_set(learning_admission, "
        "'$.profile.eligible', json('false')) WHERE request_id = 'r-fresh'"
    )
    storage.conn.commit()
    assert (
        storage.load_profile_tuning_input(
            user_id=USER, profile_id=PROFILE, now=world.now
        )
        is None
    )


def test_targets_page_in_creation_order(world: World, storage: SQLiteStorage) -> None:
    for index in range(3):
        world.add_profile(f"profile-{index}", f"fact {index}", [world.anchor])
    world.add_profile("ownerless", "x", [world.anchor], user="")
    storage.conn.execute(
        "UPDATE profiles SET status = 'archived' WHERE profile_id = 'profile-1'"
    )
    # Distinct creation times: inserts can share the stored millisecond.
    for second, profile_id in enumerate(
        [PROFILE, "profile-0", "profile-1", "profile-2", "ownerless"]
    ):
        storage.conn.execute(
            "UPDATE profiles SET created_at = ? WHERE profile_id = ?",
            (
                datetime.fromtimestamp(world.now - 100 + second, UTC).isoformat(),
                profile_id,
            ),
        )
    storage.conn.commit()
    first = storage.page_profile_tuning_targets(now=world.now)
    assert [target.profile_id for target in first] == [
        PROFILE,
        "profile-0",
        "profile-2",
    ]
    rest = storage.page_profile_tuning_targets(now=world.now, after=first[0])
    assert [target.profile_id for target in rest] == ["profile-0", "profile-2"]
    assert storage.page_profile_tuning_targets(now=world.now, after=first[-1]) == []
    assert storage.page_profile_tuning_targets(now=world.now - 10_000) == []


def test_reserve_twice_and_a_lost_result_is_never_dispatched_again(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected) is True
    assert storage.reserve_profile_tuning(selected) is False
    # The provider result is lost; the next day yields the same packet.
    tomorrow = world.load(world.now + 86_400)
    assert tomorrow.packet.packet_id == selected.packet.packet_id
    assert storage.reserve_profile_tuning(tomorrow) is False
    (attempt,) = world.rows("profile_tuning_attempts")
    assert attempt["status"] == "reserved"
    assert len(world.rows("profile_tuning_evidence")) == 3


def test_reservation_survives_a_profile_upsert(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    # INSERT OR REPLACE must not cascade into the reservation.
    world.add_profile(PROFILE, "Drinks tea.", [world.anchor])
    assert len(world.rows("profile_tuning_attempts")) == 1
    assert len(world.rows("profile_tuning_evidence")) == 3
    assert storage.reserve_profile_tuning(world.load()) is False


def test_reserve_refuses_changed_evidence(world: World, storage: SQLiteStorage) -> None:
    selected = world.load()
    storage.conn.execute(
        "UPDATE interactions SET content = 'edited' WHERE interaction_id = ?",
        (world.fresh_user,),
    )
    storage.conn.commit()
    assert storage.reserve_profile_tuning(selected) is False
    assert world.rows("profile_tuning_attempts") == []


def test_daily_progress_compare_and_set(world: World, storage: SQLiteStorage) -> None:
    day = date(2026, 11, 30)
    (target,) = storage.page_profile_tuning_targets(now=world.now)
    empty = storage.read_daily_profile_tuning_progress(day=day)
    assert empty == DailyProfileTuningProgress()
    assert storage.advance_daily_profile_tuning_progress(
        day=day, expected=empty, after=target, complete=False
    )
    first = storage.read_daily_profile_tuning_progress(day=day)
    assert first == DailyProfileTuningProgress(target, False, 1)
    # A stale writer that still holds the empty cursor is refused.
    assert not storage.advance_daily_profile_tuning_progress(
        day=day, expected=empty, after=None, complete=True
    )
    # An expectation that differs from the stored cursor only in ``complete``
    # is stale too.
    assert not storage.advance_daily_profile_tuning_progress(
        day=day,
        expected=DailyProfileTuningProgress(target, True, 1),
        after=None,
        complete=False,
    )
    assert storage.advance_daily_profile_tuning_progress(
        day=day, expected=first, after=target, complete=True
    )
    done = storage.read_daily_profile_tuning_progress(day=day)
    assert done.complete and done.revision == 2
    # A completed day never advances, from the stored or a forged expectation.
    assert not storage.advance_daily_profile_tuning_progress(
        day=day, expected=done, after=None, complete=False
    )
    assert not storage.advance_daily_profile_tuning_progress(
        day=day,
        expected=DailyProfileTuningProgress(target, False, 2),
        after=None,
        complete=False,
    )
    # A later day replaces the cursor only from an empty expectation.
    later = day + timedelta(days=1)
    assert storage.read_daily_profile_tuning_progress(day=later) == empty
    assert not storage.advance_daily_profile_tuning_progress(
        day=later, expected=first, after=None, complete=False
    )
    assert storage.advance_daily_profile_tuning_progress(
        day=later, expected=empty, after=None, complete=False
    )
    assert storage.read_daily_profile_tuning_progress(day=day) == empty
    # An earlier day cannot overwrite a later cursor.
    assert not storage.advance_daily_profile_tuning_progress(
        day=day, expected=empty, after=None, complete=False
    )


def test_deleted_cursor_profile_restarts_the_scan(
    world: World, storage: SQLiteStorage
) -> None:
    day = date(2026, 11, 30)
    (target,) = storage.page_profile_tuning_targets(now=world.now)
    assert storage.advance_daily_profile_tuning_progress(
        day=day, expected=DailyProfileTuningProgress(), after=target, complete=False
    )
    storage.delete_user_profile(
        DeleteUserProfileRequest(user_id=USER, profile_id=PROFILE)
    )
    assert storage.read_daily_profile_tuning_progress(
        day=day
    ) == DailyProfileTuningProgress(None, False, 1)


def _dispatch(storage: SQLiteStorage, selected: ProfileTuningInput):
    with (
        user_extraction_lease(storage, USER, max_wait_seconds=0),
        learning_work_scope(
            storage,
            LearningWork(storage.org_id, "", USER, "request", selected.root_request_id),
        ),
        storage.profile_tuning_dispatch_scope(selected),
    ):
        # No writer is held across the model call.
        assert not storage.in_commit_scope
        admit_external_compute()
        return True


def test_dispatch_scope_requires_the_live_reservation(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    with pytest.raises(ProfileTuningDispatchUnavailableError):
        _dispatch(storage, selected)
    assert storage.reserve_profile_tuning(selected)
    with (
        pytest.raises(ProfileTuningDispatchUnavailableError),
        storage.profile_tuning_dispatch_scope(selected),
    ):
        pass  # outside the learning work scope
    assert _dispatch(storage, selected)
    assert not storage.in_commit_scope
    storage.conn.execute(
        "UPDATE profiles SET notes = 'changed' WHERE profile_id = ?", (PROFILE,)
    )
    storage.conn.commit()
    with pytest.raises(ProfileTuningDispatchUnavailableError):
        _dispatch(storage, selected)


def test_dispatch_scope_rechecks_at_the_send_boundary(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    with (
        user_extraction_lease(storage, USER, max_wait_seconds=0),
        learning_work_scope(
            storage,
            LearningWork(storage.org_id, "", USER, "request", selected.root_request_id),
        ),
        storage.profile_tuning_dispatch_scope(selected),
    ):
        admit_external_compute()
        # The profile changes while the request waits for provider capacity.
        storage.conn.execute(
            "UPDATE profiles SET notes = 'changed' WHERE profile_id = ?", (PROFILE,)
        )
        storage.conn.commit()
        with pytest.raises(ComputeAdmissionError):
            admit_external_compute()


def test_real_dispatch_settles_a_pending_correction(
    world: World, storage: SQLiteStorage, monkeypatch, tmp_path
) -> None:
    """The shared dispatcher, the real client and this store, with no network."""
    for name in PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    refuse_network(monkeypatch)
    selected = world.load()
    root = next(
        item.evidence_id
        for item in selected.packet.evidence
        if item.interaction_id == world.fresh_user
    )
    reply = json.dumps(
        {
            "action": "repair",
            "content": "Drinks coffee.",
            "evidence_ids": [root],
            "reason": "The user switched to coffee.",
        }
    )
    calls: list[Any] = []

    def complete(_self: Any, params: dict[str, Any], _deadline: Any) -> Any:
        calls.append(params)
        response = litellm.ModelResponse(
            model="gpt-4o-mini-2024-07-18",
            choices=[
                {
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        )
        response._hidden_params = {"custom_llm_provider": "openai"}
        return response

    monkeypatch.setattr(LiteLLMClient, "_run_completion", complete)
    configurator = DefaultConfigurator(storage.org_id, base_dir=str(tmp_path / "cfg"))
    configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))
    with (
        user_extraction_lease(storage, USER, max_wait_seconds=0),
        learning_work_scope(
            storage,
            LearningWork(storage.org_id, "", USER, "request", selected.root_request_id),
        ),
    ):
        result = dispatch_profile_tuning(
            storage,
            LiteLLMClient(LiteLLMConfig(model="openai/gpt-4o-mini")),
            lambda _text: world.embedding(),
            selected,
            configurator=configurator,
        )
    assert (result.outcome, result.saved) == ("repair", True)
    assert len(calls) == 1
    (pending,) = storage.list_pending_profile_tunings(user_id=USER)
    assert pending.correction.content == "Drinks coffee."
    (attempt,) = world.rows("profile_tuning_attempts")
    assert attempt["served_model"] == result.served_model


def test_dispatch_scope_refuses_an_erasing_subject(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    world.erase()
    with pytest.raises(ProfileTuningDispatchUnavailableError):
        _dispatch(storage, selected)


def test_terminal_outcomes_settle_once(world: World, storage: SQLiteStorage) -> None:
    selected = world.load()
    assert not storage.finish_profile_tuning(selected, "preserve")
    assert storage.reserve_profile_tuning(selected)
    assert storage.finish_profile_tuning(selected, "preserve", served_model="m-1")
    assert not storage.finish_profile_tuning(selected, "failed")
    (outcome,) = storage.recent_profile_tuning_outcomes(limit=5)
    assert (outcome.status, outcome.served_model, outcome.packet_id) == (
        "preserve",
        "m-1",
        selected.packet.packet_id,
    )
    assert outcome.profile_id == PROFILE and outcome.user_id == USER
    assert storage.recent_profile_tuning_outcomes(limit=0) == []


def test_pending_correction_round_trip_and_fts(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    correction = world.pending(selected)
    pending = storage.get_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )
    assert pending is not None
    assert pending.correction == correction
    assert pending.embedding == world.embedding()
    assert storage.list_pending_profile_tunings(user_id=USER) == [pending]
    assert storage.list_pending_profile_tunings(user_id="someone-else") == []
    (attempt,) = world.rows("profile_tuning_attempts")
    assert (attempt["status"], attempt["served_model"]) == ("pending", "m-1")
    fts, unicode_fts = _fts(storage)
    assert fts == [(attempt["attempt_id"], "Drinks coffee.")]
    assert unicode_fts == [attempt["attempt_id"]]
    assert storage.reject_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )
    assert not storage.reject_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )
    (attempt,) = world.rows("profile_tuning_attempts")
    assert (attempt["status"], attempt["content"], attempt["embedding"]) == (
        "rejected",
        None,
        None,
    )
    assert _fts(storage) == ([], [])


def test_correction_requires_the_storage_dimensions(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    with pytest.raises(ValueError, match="dimensional"):
        storage.finish_profile_tuning(
            selected, world.correction(selected), embedding=[0.1, 0.2]
        )
    with pytest.raises(ValueError, match="does not bind"):
        storage.finish_profile_tuning(
            selected,
            world.correction(selected).__class__(
                **{**world.correction(selected).__dict__, "request_id": "other"}
            ),
            embedding=world.embedding(),
        )


def test_changed_evidence_settles_a_correction_as_invalidated(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    storage.conn.execute(
        "UPDATE requests SET session_id = 's-other' WHERE request_id = 'r-fresh'"
    )
    storage.conn.commit()
    assert not storage.finish_profile_tuning(
        selected, world.correction(selected), embedding=world.embedding()
    )
    (attempt,) = world.rows("profile_tuning_attempts")
    assert (attempt["status"], attempt["content"]) == ("invalidated", None)


def test_a_changed_predecessor_settles_a_correction_as_invalidated(
    world: World, storage: SQLiteStorage
) -> None:
    """A correction reserved against an older predecessor is never saved.

    Re-embedding a profile changes its predecessor guard but not its canonical
    version, so the evidence check alone accepts the stale result, and the
    unlocked reads (which do not compare the guard) would return it.
    """
    older = world.load()
    world.pending(older)
    world.admitted("r-later", [("user", "Coffee, black.")])
    newer = world.load()
    assert storage.reserve_profile_tuning(newer)
    storage.conn.execute(
        "UPDATE profiles SET embedding = ? WHERE profile_id = ?",
        (json.dumps([0.5] * storage.embedding_dimensions), PROFILE),
    )
    storage.conn.commit()
    assert not storage.finish_profile_tuning(
        newer, world.correction(newer, "Black coffee."), embedding=world.embedding()
    )
    statuses = {
        row["packet_id"]: (row["status"], row["content"])
        for row in world.rows("profile_tuning_attempts")
    }
    assert statuses[newer.packet.packet_id] == ("invalidated", None)
    # The earlier proposal is not superseded by the stale one.
    assert statuses[older.packet.packet_id] == ("pending", "Drinks coffee.")
    served = [
        item.correction.content
        for item in storage.list_pending_profile_tunings(user_id=USER)
    ]
    assert "Black coffee." not in served
    assert [content for _, content in _fts(storage)[0]] == ["Drinks coffee."]


def test_changed_evidence_settles_a_preserve_as_invalidated(
    world: World, storage: SQLiteStorage
) -> None:
    """A re-published interaction changes what the model kept the profile against."""
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    storage.conn.execute(
        "UPDATE interactions SET content = 'I switched to tea.' "
        "WHERE interaction_id = ?",
        (world.fresh_user,),
    )
    storage.conn.commit()
    assert not storage.finish_profile_tuning(selected, "preserve")
    (attempt,) = world.rows("profile_tuning_attempts")
    assert attempt["status"] == "invalidated"


def test_confirmation_in_the_publication_commit(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    with pytest.raises(ValueError, match="writer scope"):
        storage.get_pending_profile_tuning(
            user_id=USER, proposal_id=correction.operation_id, lock=True
        )
    with storage.commit_scope():
        locked = storage.get_pending_profile_tuning(
            user_id=USER, proposal_id=correction.operation_id, lock=True
        )
        assert locked is not None
        assert storage.mark_profile_tuning_confirmed(
            user_id=USER, proposal_id=correction.operation_id
        )
    assert not storage.mark_profile_tuning_confirmed(
        user_id=USER, proposal_id=correction.operation_id
    )
    assert world.rows("profile_tuning_attempts")[0]["status"] == "confirmed"
    assert storage.list_pending_profile_tunings(user_id=USER) == []
    assert _fts(storage) == ([], [])


def test_locked_read_requires_the_unchanged_predecessor(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    storage.conn.execute(
        "UPDATE profiles SET content = 'Drinks water.' WHERE profile_id = ?",
        (PROFILE,),
    )
    storage.conn.commit()
    assert storage.get_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )
    with storage.commit_scope():
        assert (
            storage.get_pending_profile_tuning(
                user_id=USER, proposal_id=correction.operation_id, lock=True
            )
            is None
        )
    assert not storage.reject_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "UPDATE interactions SET content = 'edited' WHERE interaction_id = {fresh}",
        "UPDATE interactions SET content = 'edited' WHERE interaction_id = {anchor}",
        "UPDATE requests SET session_id = 's-x' WHERE request_id = 'r-fresh'",
        "UPDATE requests SET session_id = 's-x' WHERE request_id = 'r-anchor'",
        "UPDATE interactions SET ingestion_seq = 99 WHERE interaction_id = {fresh}",
        "UPDATE requests SET learning_admission = json_set(learning_admission,"
        " '$.admitted_at', 1.5) WHERE request_id = 'r-fresh'",
        "UPDATE requests SET learning_admission = json_set(learning_admission,"
        " '$.max_seq', 9) WHERE request_id = 'r-fresh'",
        "UPDATE requests SET created_at = '2026-02-01T00:00:00+00:00'"
        " WHERE request_id = 'r-anchor'",
        "UPDATE requests SET evaluation_only = 1 WHERE request_id = 'r-fresh'",
    ],
)
def test_pending_read_requires_every_evidence_row_to_hold(
    world: World, storage: SQLiteStorage, mutation: str
) -> None:
    correction = world.pending(world.load())
    storage.conn.execute(mutation.format(fresh=world.fresh_user, anchor=world.anchor))
    storage.conn.commit()
    assert (
        storage.get_pending_profile_tuning(
            user_id=USER, proposal_id=correction.operation_id
        )
        is None
    )


def test_deleting_an_evidence_interaction_invalidates_and_drops_content(
    world: World, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    storage.conn.execute(
        "DELETE FROM interactions WHERE interaction_id = ?", (world.fresh_user + 1,)
    )
    storage.conn.commit()
    (attempt,) = world.rows("profile_tuning_attempts")
    assert (attempt["status"], attempt["content"], attempt["embedding"]) == (
        "invalidated",
        None,
        None,
    )
    assert len(world.rows("profile_tuning_evidence")) == 2
    assert _fts(storage) == ([], [])


@pytest.mark.parametrize("decision", ["preserve", "correction"])
def test_served_model_survives_an_evidence_deletion_that_won(
    world: World, storage: SQLiteStorage, decision: str
) -> None:
    """A conversation deleted while the model ran still leaves its model on record."""
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    storage.conn.execute(
        "DELETE FROM interactions WHERE interaction_id = ?", (world.fresh_user + 1,)
    )
    storage.conn.commit()
    if decision == "preserve":
        assert not storage.finish_profile_tuning(
            selected, "preserve", served_model="m-1"
        )
    else:
        assert not storage.finish_profile_tuning(
            selected,
            world.correction(selected),
            embedding=world.embedding(),
            served_model="m-1",
        )
    (attempt,) = world.rows("profile_tuning_attempts")
    assert (attempt["status"], attempt["served_model"], attempt["content"]) == (
        "invalidated",
        "m-1",
        None,
    )


def test_one_pending_correction_per_profile(
    world: World, storage: SQLiteStorage
) -> None:
    older = world.load()
    assert storage.reserve_profile_tuning(older)
    world.admitted("r-later", [("user", "Coffee, black.")])
    newer = world.load()
    assert newer.packet.packet_id != older.packet.packet_id
    assert storage.reserve_profile_tuning(newer)
    assert storage.finish_profile_tuning(
        newer, world.correction(newer, "Black coffee."), embedding=world.embedding()
    )
    # The older result finished out of order and cannot replace the newer one.
    assert not storage.finish_profile_tuning(
        older, world.correction(older), embedding=world.embedding()
    )
    statuses = {
        row["packet_id"]: (row["status"], row["content"])
        for row in world.rows("profile_tuning_attempts")
    }
    assert statuses == {
        older.packet.packet_id: ("invalidated", None),
        newer.packet.packet_id: ("pending", "Black coffee."),
    }
    with pytest.raises(sqlite3.IntegrityError):
        storage.conn.execute(
            "UPDATE profile_tuning_attempts SET status = 'pending', content = 'x', "
            "embedding = '[]' WHERE packet_id = ?",
            (older.packet.packet_id,),
        )
    storage.conn.rollback()


def test_a_newer_correction_supersedes_the_pending_one(
    world: World, storage: SQLiteStorage
) -> None:
    older = world.load()
    world.pending(older)
    world.admitted("r-later", [("user", "Coffee, black.")])
    newer = world.load()
    world.pending(newer, "Black coffee.")
    statuses = sorted(
        (row["status"], row["content"]) for row in world.rows("profile_tuning_attempts")
    )
    assert statuses == [("invalidated", None), ("pending", "Black coffee.")]
    assert [content for _, content in _fts(storage)[0]] == ["Black coffee."]


def _receipts(storage: SQLiteStorage, operation_id: uuid.UUID) -> None:
    prefix = profile_repair_receipt_prefix(
        storage.governance_subject_ref_for_user(USER)
    )
    storage.conn.executemany(
        "INSERT INTO _operation_state (service_name, operation_state) VALUES (?, '{}')",
        [(f"{prefix}{operation_id}",), ("unrelated-service",)],
    )
    storage.conn.commit()


def _tuning_rows(storage: SQLiteStorage) -> tuple[int, int, list[str]]:
    return (
        storage.conn.execute("SELECT count(*) FROM profile_tuning_attempts").fetchone()[
            0
        ],
        storage.conn.execute("SELECT count(*) FROM profile_tuning_evidence").fetchone()[
            0
        ],
        [
            row[0]
            for row in storage.conn.execute("SELECT service_name FROM _operation_state")
        ],
    )


@pytest.mark.parametrize("purged", [False, True])
def test_clear_user_data_leaves_no_tuning_rows(
    world: World, storage: SQLiteStorage, purged: bool
) -> None:
    correction = world.pending(world.load())
    _receipts(storage, correction.operation_id)
    if purged:
        # An inbound lineage reference makes the clear purge, not delete, the row.
        world.add_profile("other", "x", [world.anchor], user="user-b")
        storage.conn.execute(
            "UPDATE profiles SET merged_into = ? WHERE profile_id = 'other'",
            (PROFILE,),
        )
        storage.conn.commit()
    assert any(
        name.startswith("profile-correction") for name in _tuning_rows(storage)[2]
    )
    storage.clear_user_data(USER)
    remaining = storage.conn.execute(
        "SELECT content FROM profiles WHERE profile_id = ?", (PROFILE,)
    ).fetchall()
    assert [tuple(row) for row in remaining] == ([("",)] if purged else [])
    attempts, evidence, services = _tuning_rows(storage)
    assert (attempts, evidence) == (0, 0)
    assert "unrelated-service" in services
    assert not [name for name in services if name.startswith("profile-correction")]
    assert _fts(storage) == ([], [])


def test_purging_a_profile_drops_its_proposals(
    world: World, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    assert storage.purge_content(entity_type="profile", entity_id=PROFILE)
    assert _tuning_rows(storage)[:2] == (0, 0)


def test_deleting_a_profile_leaves_no_tuning_rows(
    world: World, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    storage.delete_user_profile(
        DeleteUserProfileRequest(user_id=USER, profile_id=PROFILE)
    )
    assert _tuning_rows(storage)[:2] == (0, 0)
    assert _fts(storage) == ([], [])


def test_erasure_barrier_hides_and_refuses(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    correction = world.pending(selected)
    world.admitted("r-later", [("user", "Coffee, black.")])
    newer = world.load()
    world.erase()
    assert (
        storage.load_profile_tuning_input(
            user_id=USER, profile_id=PROFILE, now=world.now
        )
        is None
    )
    assert not storage.reserve_profile_tuning(newer)
    assert not storage.finish_profile_tuning(selected, "failed")
    assert (
        storage.get_pending_profile_tuning(
            user_id=USER, proposal_id=correction.operation_id
        )
        is None
    )
    assert storage.list_pending_profile_tunings(user_id=USER) == []
    assert storage.recent_profile_tuning_outcomes(limit=10) == []
    assert not storage.reject_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )
    assert not storage.mark_profile_tuning_confirmed(
        user_id=USER, proposal_id=correction.operation_id
    )
    assert world.rows("profile_tuning_attempts")[0]["status"] == "pending"


def test_released_reservation_can_be_reserved_again(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert not storage.release_profile_tuning_reservation(selected)
    assert storage.reserve_profile_tuning(selected)
    assert storage.release_profile_tuning_reservation(selected)
    assert _tuning_rows(storage)[:2] == (0, 0)
    assert not storage.release_profile_tuning_reservation(selected)
    assert storage.reserve_profile_tuning(selected)
    assert len(world.rows("profile_tuning_evidence")) == 3


@pytest.mark.parametrize("outcome", ["preserve", "failed", "pending"])
def test_settled_packet_is_never_released(
    world: World, storage: SQLiteStorage, outcome: str
) -> None:
    selected = world.load()
    if outcome == "pending":
        world.pending(selected)
    else:
        assert storage.reserve_profile_tuning(selected)
        assert storage.finish_profile_tuning(selected, outcome)  # type: ignore[arg-type]
    assert not storage.release_profile_tuning_reservation(selected)
    (attempt,) = world.rows("profile_tuning_attempts")
    assert attempt["status"] == outcome
    assert storage.reserve_profile_tuning(selected) is False


def test_release_refused_once_erasure_begins(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    world.erase()
    assert not storage.release_profile_tuning_reservation(selected)


def test_concurrent_finish_and_release_have_one_winner(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    other = SQLiteStorage(org_id=storage.org_id, db_path=storage.db_path)
    try:
        for _ in range(5):
            assert storage.reserve_profile_tuning(selected)
            start = threading.Barrier(2)

            def finish(start: threading.Barrier = start) -> bool:
                start.wait()
                return storage.finish_profile_tuning(selected, "failed")

            def release(start: threading.Barrier = start) -> bool:
                start.wait()
                return other.release_profile_tuning_reservation(selected)

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = [pool.submit(finish), pool.submit(release)]
                finished, released = (future.result() for future in results)
            assert finished != released
            rows = world.rows("profile_tuning_attempts")
            assert [row["status"] for row in rows] == ([] if released else ["failed"])
            # Reset for the next round.
            storage.conn.execute("DELETE FROM profile_tuning_attempts")
            storage.conn.commit()
    finally:
        other.conn.close()


@contextmanager
def _admitted_send(storage: SQLiteStorage, selected: ProfileTuningInput):
    """The dispatch scope after its compute admission: the transport sends now."""
    with (
        user_extraction_lease(storage, USER, max_wait_seconds=0),
        learning_work_scope(
            storage,
            LearningWork(storage.org_id, "", USER, "request", selected.root_request_id),
        ),
        storage.profile_tuning_dispatch_scope(selected),
    ):
        admit_external_compute()
        yield


def _user_rows(storage: SQLiteStorage) -> int:
    return storage.conn.execute(
        "SELECT count(*) FROM interactions WHERE user_id = ?", (USER,)
    ).fetchone()[0]


@pytest.fixture
def clear_waiting(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Set once a user clear has met a live send hold and starts waiting."""
    waiting = threading.Event()
    wait = sqlite_storage_module.wait_for_profile_tuning_send

    def observed(until: float) -> None:
        waiting.set()
        wait(until)

    monkeypatch.setattr(sqlite_storage_module, "wait_for_profile_tuning_send", observed)
    return waiting


def test_user_clear_waits_for_an_admitted_send(
    world: World, storage: SQLiteStorage, clear_waiting: threading.Event
) -> None:
    """A clear that starts after the send was admitted is ordered after it."""
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    other = SQLiteStorage(org_id=storage.org_id, db_path=storage.db_path)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with _admitted_send(storage, selected):
                clear = pool.submit(other.clear_user_data, USER)
                # The clear reached the hold check and is waiting on it.
                assert clear_waiting.wait(timeout=30)
                # The transport hands the request to its worker only now.
                assert not clear.done()
                assert _user_rows(storage) == 3
            clear.result(timeout=30)
    finally:
        other.conn.close()
    assert _user_rows(storage) == 0
    assert _tuning_rows(storage)[:2] == (0, 0)


def test_erasure_cannot_begin_during_an_admitted_send(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    with _admitted_send(storage, selected):
        with pytest.raises(sqlite3.IntegrityError, match="profile tuner send"):
            world.erase()
        storage.conn.rollback()
    world.erase()
    assert (
        storage.load_profile_tuning_input(
            user_id=USER, profile_id=PROFILE, now=world.now
        )
        is None
    )


def test_a_live_sender_survives_a_wall_clock_jump(
    world: World, storage: SQLiteStorage, clear_waiting: threading.Event
) -> None:
    """The lease looks expired, but its sender is alive: erasure still waits."""
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    other = SQLiteStorage(org_id=storage.org_id, db_path=storage.db_path)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with _admitted_send(storage, selected):
                deadline = model_call_deadline.get()
                (hold,) = storage.conn.execute(
                    "SELECT hold_until FROM profile_tuning_send_holds"
                ).fetchone()
                # The transport is stopped before the lease lapses.
                assert deadline is not None
                assert hold - time.time() > deadline - time.monotonic() > 0
                # The wall clock steps past the lease while the upload runs.
                storage.conn.execute(
                    "UPDATE profile_tuning_send_holds SET hold_until = ?",
                    (time.time() - 1,),
                )
                storage.conn.commit()
                with pytest.raises(sqlite3.IntegrityError, match="profile tuner send"):
                    world.erase()
                storage.conn.rollback()
                clear = pool.submit(other.clear_user_data, USER)
                assert clear_waiting.wait(timeout=30)
                assert not clear.done()
            clear.result(timeout=30)
    finally:
        other.conn.close()
    assert _user_rows(storage) == 0


def test_a_dead_senders_lapsed_hold_does_not_block_erasure(
    world: World, storage: SQLiteStorage
) -> None:
    """No live lock and a lapsed lease: the clear removes the hold and runs."""
    # The crashed sender left its unlocked sidecar file behind.
    left = Path(storage.db_path).parent / ".profile-tuning-send-gone.lock"
    sqlite3.connect(left).close()
    storage.conn.execute(
        "INSERT INTO profile_tuning_send_holds VALUES (?, ?, ?, ?, ?)",
        (
            "packet-of-a-crashed-sender",
            USER,
            storage.governance_subject_ref_for_user(USER),
            time.time() - 1,
            "gone",
        ),
    )
    storage.conn.commit()
    # Daemon, so a clear wrongly waiting on the dead hold cannot hang the run.
    clear = threading.Thread(target=storage.clear_user_data, args=(USER,), daemon=True)
    clear.start()
    clear.join(timeout=10)
    assert not clear.is_alive()
    assert _user_rows(storage) == 0
    assert (
        storage.conn.execute(
            "SELECT count(*) FROM profile_tuning_send_holds"
        ).fetchone()[0]
        == 0
    )
    assert not left.exists()
    world.erase()


def test_an_unopenable_sidecar_keeps_a_lapsed_hold(
    world: World, storage: SQLiteStorage
) -> None:
    """A sidecar that exists but cannot be probed is not proof its sender died."""
    Path(storage.db_path).parent.joinpath(".profile-tuning-send-stuck.lock").mkdir()
    storage.conn.execute(
        "INSERT INTO profile_tuning_send_holds VALUES (?, ?, ?, ?, ?)",
        (
            "packet-of-an-unknown-sender",
            USER,
            storage.governance_subject_ref_for_user(USER),
            time.time() - 1,
            "stuck",
        ),
    )
    storage.conn.commit()
    with pytest.raises(sqlite3.IntegrityError, match="profile tuner send"):
        world.erase()
    storage.conn.rollback()
    with storage.commit_scope():
        assert storage._live_send_holds_locked(USER)
    assert _holds(storage) == 1


def test_send_hold_is_released_when_the_scope_exits(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    with pytest.raises(RuntimeError), _admitted_send(storage, selected):
        raise RuntimeError("provider failed")
    assert (
        storage.conn.execute(
            "SELECT count(*) FROM profile_tuning_send_holds"
        ).fetchone()[0]
        == 0
    )
    # Its sidecar lock file is gone with it.
    assert not list(Path(storage.db_path).parent.glob(".profile-tuning-send-*"))
    world.erase()


def _holds(storage: SQLiteStorage) -> int:
    return storage.conn.execute(
        "SELECT count(*) FROM profile_tuning_send_holds"
    ).fetchone()[0]


def _send_outliving_its_caller(
    storage: SQLiteStorage, selected: ProfileTuningInput
) -> Callable[[], None]:
    """An admitted call whose worker is still being stopped when the scope exits.

    The transport retains the call's provider permit for that worker
    (``retain_current_provider_slot``); the returned callable is its reaper.
    """
    with (
        _admitted_scope(storage, selected),
        named_provider_slot("profile-tuner-test"),
    ):
        admit_external_compute()
        return retain_current_provider_slot()


@contextmanager
def _admitted_scope(storage: SQLiteStorage, selected: ProfileTuningInput):
    with (
        user_extraction_lease(storage, USER, max_wait_seconds=0),
        learning_work_scope(
            storage,
            LearningWork(storage.org_id, "", USER, "request", selected.root_request_id),
        ),
        storage.profile_tuning_dispatch_scope(selected),
    ):
        yield


def test_send_hold_lasts_until_the_call_physically_retires(
    world: World, storage: SQLiteStorage
) -> None:
    """Erasure waits for the worker, not only for the transport to return."""
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    reap = _send_outliving_its_caller(storage, selected)
    try:
        assert _holds(storage) == 1
        with pytest.raises(sqlite3.IntegrityError, match="profile tuner send"):
            world.erase()
    finally:
        storage.conn.rollback()
        reap()
    assert _holds(storage) == 0
    assert not list(Path(storage.db_path).parent.glob(".profile-tuning-send-*"))
    world.erase()


def test_a_later_scope_keeps_a_running_calls_hold(
    world: World, storage: SQLiteStorage
) -> None:
    """A second scope for the packet neither replaces nor removes the first hold."""
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    reap = _send_outliving_its_caller(storage, selected)
    try:
        with _admitted_scope(storage, selected):
            admit_external_compute()
            assert _holds(storage) == 2
        assert _holds(storage) == 1
        with pytest.raises(sqlite3.IntegrityError, match="profile tuner send"):
            world.erase()
    finally:
        storage.conn.rollback()
        reap()
    assert _holds(storage) == 0
    world.erase()


def test_profile_consolidated_across_sources_keeps_its_original_anchors(
    world: World, storage: SQLiteStorage
) -> None:
    """Anchors are bound by id, owner and provenance; fresh evidence by source."""
    other = world.interaction("r-desktop", "user", "I also like green tea.")
    world.request("r-desktop", session="s-desktop", admission=None, source="desktop")
    world.add_profile(PROFILE, "Drinks tea.", [world.anchor, other])
    (other_fresh,) = world.admitted(
        "r-desktop-new", [("user", "Something else.")], source="desktop"
    )
    selected = world.load()
    sources = {item.interaction_id for item in selected.packet.evidence}
    assert {world.anchor, other, world.fresh_user} <= sources
    assert other_fresh not in sources
    assert storage.reserve_profile_tuning(selected)
    assert _dispatch(storage, selected)
    correction = world.correction(selected)
    assert storage.finish_profile_tuning(
        selected, correction, embedding=world.embedding(), served_model="m-1"
    )
    assert storage.get_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )
    assert len(storage.list_pending_profile_tunings(user_id=USER)) == 1
    with storage.commit_scope():
        assert storage.get_pending_profile_tuning(
            user_id=USER, proposal_id=correction.operation_id, lock=True
        )
    # An anchor whose stored provenance changed still fails the pending read.
    storage.conn.execute(
        "UPDATE requests SET session_id = 's-moved' WHERE request_id = 'r-desktop'"
    )
    storage.conn.commit()
    assert storage.list_pending_profile_tunings(user_id=USER) == []


@pytest.mark.parametrize("change", ["evidence-deleted", "profile-deleted"])
def test_send_hold_outlives_its_attempt(
    world: World,
    storage: SQLiteStorage,
    change: str,
    clear_waiting: threading.Event,
) -> None:
    """Invalidating or deleting the attempt does not end the upload."""
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    other = SQLiteStorage(org_id=storage.org_id, db_path=storage.db_path)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with _admitted_send(storage, selected):
                if change == "evidence-deleted":
                    storage.conn.execute(
                        "DELETE FROM interactions WHERE interaction_id = ?",
                        (world.fresh_user,),
                    )
                else:
                    storage.conn.execute(
                        "DELETE FROM profiles WHERE profile_id = ?", (PROFILE,)
                    )
                storage.conn.commit()
                with pytest.raises(sqlite3.IntegrityError, match="profile tuner send"):
                    world.erase()
                storage.conn.rollback()
                clear = pool.submit(other.clear_user_data, USER)
                assert clear_waiting.wait(timeout=30)
                assert not clear.done()
            clear.result(timeout=30)
    finally:
        other.conn.close()
    assert _user_rows(storage) == 0
    assert (
        storage.conn.execute(
            "SELECT count(*) FROM profile_tuning_send_holds"
        ).fetchone()[0]
        == 0
    )


def test_a_live_send_keeps_its_hold_past_the_bound(
    world: World,
    storage: SQLiteStorage,
    clear_waiting: threading.Event,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An upload still running when the bound passes keeps erasure waiting."""
    monkeypatch.setattr(profile_tuning_module, "_SEND_HOLD_SECONDS", 1.5)
    monkeypatch.setattr(profile_tuning_module, "_SEND_HOLD_MARGIN_SECONDS", 0.3)
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    other = SQLiteStorage(org_id=storage.org_id, db_path=storage.db_path)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with _admitted_send(storage, selected):
                clear = pool.submit(other.clear_user_data, USER)
                assert clear_waiting.wait(timeout=30)
                # A synchronous upload the deadline cannot interrupt.
                time.sleep(3.0)
                assert not clear.done()
                assert _user_rows(storage) == 3
            clear.result(timeout=30)
    finally:
        other.conn.close()
    assert _user_rows(storage) == 0


def test_pending_content_read_honors_an_erasure_that_lands_mid_read(
    world: World, storage: SQLiteStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A barrier committed after the standalone check still hides the content."""
    correction = world.pending(world.load())
    checks = iter([None])

    def barrier_after_the_check(subject_ref: str) -> Any:
        result = next(checks, "erasing")
        if result is None:
            world.erase()
            return None
        return result

    monkeypatch.setattr(
        storage, "_active_subject_barrier_locked", barrier_after_the_check
    )
    assert (
        storage.get_pending_profile_tuning(
            user_id=USER, proposal_id=correction.operation_id
        )
        is None
    )


def test_a_dispatch_sweeps_a_dead_senders_hold(
    world: World, storage: SQLiteStorage
) -> None:
    """A dead hold refuses barrier erasure only until the next dispatch."""
    storage.conn.execute(
        "INSERT INTO profile_tuning_send_holds VALUES (?, ?, ?, ?, ?)",
        (
            "packet-of-a-crashed-sender",
            USER,
            storage.governance_subject_ref_for_user(USER),
            time.time() - 1,
            "gone",
        ),
    )
    storage.conn.commit()
    with pytest.raises(sqlite3.IntegrityError, match="profile tuner send"):
        world.erase()
    storage.conn.rollback()
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    with _admitted_send(storage, selected):
        pass
    assert (
        storage.conn.execute(
            "SELECT count(*) FROM profile_tuning_send_holds"
        ).fetchone()[0]
        == 0
    )
    world.erase()


def test_input_load_honors_an_erasure_that_lands_mid_read(
    world: World, storage: SQLiteStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A barrier committed after the first check still withholds the packet."""
    checks = iter([None])

    def barrier_after_the_check(subject_ref: str) -> Any:
        result = next(checks, "erasing")
        if result is None:
            world.erase()
            return None
        return result

    monkeypatch.setattr(
        storage, "_active_subject_barrier_locked", barrier_after_the_check
    )
    assert (
        storage.load_profile_tuning_input(
            user_id=USER, profile_id=PROFILE, now=world.now
        )
        is None
    )


def test_profile_tuning_call_stops_when_its_launcher_is_killed(tmp_path) -> None:
    """A crashed tuner leaves no worker or worker child sending the packet.

    The dispatcher's model call runs in the shared transport's completion
    worker, which is bound to its launching process. Killing the launcher
    mid-call stops the worker and a child its provider code started, so the
    send hold's lease is only a bound on that stop, never the sole defence.
    """
    import contextlib
    import os
    import subprocess
    import sys

    import psutil

    from tests.server.llm.test_native_cli_ownership import (
        _PARENT_DEATH_STOP_BOUND_SECONDS,
        _FakeProvider,
        _stopped,
    )

    provider = _FakeProvider()
    repo_root = Path(__file__).resolve().parents[5]
    db_path = tmp_path / "tuner.db"
    log = tmp_path / "launcher.log"
    with log.open("wb") as output:
        parent = subprocess.Popen(  # noqa: S603 - this test's own launching process
            [
                sys.executable,
                "-c",
                "from tests.server.services.storage.sqlite_storage."
                "_profile_tuning_parent_death_helpers import main; main()",
                str(db_path),
                provider.url,
                str(tmp_path / "cfg"),
            ],
            cwd=repo_root,
            env={
                **os.environ,
                "PYTHONPATH": str(repo_root),
                "PYTHON_DOTENV_DISABLED": "1",
                "LITELLM_LOCAL_MODEL_COST_MAP": "true",
                "NO_PROXY": "127.0.0.1",
                "no_proxy": "127.0.0.1",
            },
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    tracked: dict[int, psutil.Process] = {}

    def track(pid: int) -> None:
        if pid not in tracked:
            with contextlib.suppress(psutil.NoSuchProcess):
                tracked[pid] = psutil.Process(pid)

    try:
        end = time.monotonic() + 120
        while True:
            seen, pids = provider.senders()
            for pid in pids:
                track(pid)
            with contextlib.suppress(psutil.NoSuchProcess):
                for child in psutil.Process(parent.pid).children(recursive=True):
                    track(child.pid)
            if "workerchild" in seen or time.monotonic() >= end:
                break
            assert parent.poll() is None, log.read_text(errors="replace")[-3000:]
            time.sleep(0.05)
        assert "workerchild" in seen, "The tuning call never reached the provider"
        assert tracked, "The tuning call did not run in a worker subprocess"
        # The call is inside the dispatch scope: its send hold is recorded.
        reader = sqlite3.connect(db_path, timeout=30)
        try:
            (holds,) = reader.execute(
                "SELECT count(*) FROM profile_tuning_send_holds"
            ).fetchone()
        finally:
            reader.close()
        assert holds == 1

        parent.kill()  # SIGKILL on POSIX, TerminateProcess on Windows.
        parent.wait(timeout=10)
        killed_at = time.monotonic()
        while (
            not all(_stopped(process) for process in tracked.values())
            and time.monotonic() < killed_at + _PARENT_DEATH_STOP_BOUND_SECONDS
        ):
            time.sleep(0.05)
        survivors = [pid for pid, process in tracked.items() if not _stopped(process)]
        assert not survivors, f"Outlived the tuner process: {survivors}"
        stopped_at = time.monotonic()
        time.sleep(1.0)
        assert provider.arrivals_after(stopped_at) == []
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=10)
        for process in tracked.values():
            with contextlib.suppress(psutil.NoSuchProcess):
                process.kill()
        provider.close()
