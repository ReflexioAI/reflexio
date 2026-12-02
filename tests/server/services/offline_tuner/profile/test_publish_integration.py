"""Confirming and rejecting profile tuner corrections on a real SQLite store."""

from __future__ import annotations

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import json
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import litellm
import pytest

from reflexio.models.api_schema.domain.entities import UserProfile
from reflexio.profile_authoring_protocol import PROFILE_AUTHORING_POLICY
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
from reflexio.server.services.offline_tuner.profile.publish import (
    PROFILE_TUNER_ACTOR,
    ProfileTuningReview,
    confirm_profile_tuning,
    profile_tuning_successor,
    publish_profile_decision,
    reject_profile_tuning,
)
from reflexio.server.services.offline_tuner.profile.receipt import (
    profile_repair_receipt_prefix,
)
from reflexio.server.services.offline_tuner.profile.records import (
    MultiSourceProfileCorrection,
    ProfileCorrectionEvidence,
    profile_tuning_operation_id,
)
from reflexio.server.services.profile import lifecycle
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.storage.storage_base import LeaseLostError
from reflexio.server.services.storage.storage_base.learning_transition import (
    _change_learning_policy_authority_db,
)
from reflexio.test_support.learning_transition import qualify_empty_learning_scope
from tests.server.services.local_offline_tuner.support import (
    PROVIDER_KEYS,
    refuse_network,
)
from tests.server.services.storage.sqlite_storage.test_profile_tuning_integration import (
    PROFILE,
    USER,
    World,
)


class _Switch:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def get_offline_tuner_config(self, *, read_saved: bool = False):
        assert read_saved
        return OfflineTunerConfig(enabled=self.enabled)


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


@pytest.fixture
def world(storage: SQLiteStorage) -> World:
    return World(storage)


def _confirm(
    storage: SQLiteStorage, proposal_id: Any, *, enabled: bool = True, **kwargs: Any
) -> ProfileTuningReview:
    return confirm_profile_tuning(
        storage,
        user_id=kwargs.get("user_id", USER),
        proposal_id=proposal_id,
        configurator=_Switch(enabled),
    )


def _reject(storage: SQLiteStorage, proposal_id: Any, user_id: str = USER):
    return reject_profile_tuning(storage, user_id=user_id, proposal_id=proposal_id)


def business_state(storage: SQLiteStorage) -> list[list[tuple]]:
    """Every row a review could write, apart from the owner's lease claim."""
    return [
        [tuple(row) for row in storage.conn.execute(f"SELECT * FROM {table}")]  # noqa: S608
        for table in (
            "profiles",
            "profile_tuning_attempts",
            "profile_tuning_evidence",
            "_operation_state",
            "lineage_event",
        )
    ]


def _profiles(storage: SQLiteStorage) -> dict[str, tuple[str, str | None]]:
    return {
        row["profile_id"]: (row["content"], row["status"])
        for row in storage.conn.execute(
            "SELECT profile_id, content, status FROM profiles"
        )
    }


def _status(storage: SQLiteStorage) -> list[str]:
    return [
        row[0]
        for row in storage.conn.execute(
            "SELECT status FROM profile_tuning_attempts ORDER BY attempt_id"
        )
    ]


def _receipts(storage: SQLiteStorage) -> list[tuple[str, dict]]:
    prefix = profile_repair_receipt_prefix(
        storage.governance_subject_ref_for_user(USER)
    )
    return [
        (row[0], json.loads(row[1]))
        for row in storage.conn.execute(
            "SELECT service_name, operation_state FROM _operation_state "
            "WHERE substr(service_name, 1, ?) = ?",
            (len(prefix), prefix),
        )
    ]


# ---------------------------------------------------------------------------
# Provisional publication
# ---------------------------------------------------------------------------


def test_publish_stores_a_valid_correction_once(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    correction = world.correction(selected)

    assert publish_profile_decision(
        storage, selected, correction, embedding=world.embedding(), served_model="m"
    )
    (item,) = storage.page_pending_profile_tunings(limit=10).items
    assert item.proposal.correction == correction
    before = business_state(storage)
    assert not publish_profile_decision(
        storage, selected, correction, embedding=world.embedding(), served_model="m"
    )
    assert business_state(storage) == before


def test_publish_refuses_a_correction_that_does_not_bind_its_packet(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    forged = replace(world.correction(selected), predecessor_version="other")
    with pytest.raises(ValueError):
        publish_profile_decision(storage, selected, forged, embedding=world.embedding())
    assert _status(storage) == ["reserved"]
    assert storage.page_pending_profile_tunings(limit=10).items == []


def test_publish_after_the_predecessor_changed_invalidates(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    storage.conn.execute(
        "UPDATE profiles SET notes = 'edited' WHERE profile_id = ?", (PROFILE,)
    )
    storage.conn.commit()
    assert not publish_profile_decision(
        storage, selected, world.correction(selected), embedding=world.embedding()
    )
    assert _status(storage) == ["invalidated"]
    assert storage.page_pending_profile_tunings(limit=10).items == []


# ---------------------------------------------------------------------------
# Confirm
# ---------------------------------------------------------------------------


def test_confirm_publishes_the_successor_in_one_commit(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())

    review = _confirm(storage, correction.operation_id)

    assert review.outcome == "confirmed" and review.profile_id
    successor_id = review.profile_id
    successor = storage.conn.execute(
        "SELECT * FROM profiles WHERE profile_id = ?", (successor_id,)
    ).fetchone()
    assert successor["content"] == "Drinks coffee."
    assert successor["status"] is None
    assert successor["user_id"] == USER
    assert successor["generated_from_request_id"] == correction.request_id
    assert json.loads(successor["source_interaction_ids"]) == [world.fresh_user]
    assert successor["source_span"] == "I switched to coffee."
    assert json.loads(successor["embedding"]) == world.embedding()
    predecessor = storage.conn.execute(
        "SELECT status, superseded_by FROM profiles WHERE profile_id = ?", (PROFILE,)
    ).fetchone()
    assert predecessor["status"] == "superseded"
    assert predecessor["superseded_by"] == successor_id
    revised = storage.conn.execute(
        "SELECT actor, source_ids FROM lineage_event "
        "WHERE entity_id = ? AND op = 'revise'",
        (successor_id,),
    ).fetchone()
    assert revised["actor"] == PROFILE_TUNER_ACTOR
    assert PROFILE in revised["source_ids"]
    assert _status(storage) == ["confirmed"]
    assert _receipts(storage) == [
        (
            f"{profile_repair_receipt_prefix(storage.governance_subject_ref_for_user(USER))}"
            f"{correction.operation_id}",
            {
                "input_sha256": _receipts(storage)[0][1]["input_sha256"],
                "profile_id": successor_id,
            },
        )
    ]
    created = storage.conn.execute(
        "SELECT actor, source_ids FROM lineage_event "
        "WHERE entity_id = ? AND op = 'create'",
        (successor_id,),
    ).fetchone()
    assert created["actor"] == PROFILE_TUNER_ACTOR
    assert PROFILE in created["source_ids"]
    # The successor carries the predecessor in its lifecycle ancestry.
    features = json.loads(successor["custom_features"])
    assert PROFILE in features[lifecycle.KEY]["ancestor_ids"]
    assert storage.list_pending_profile_tunings(user_id=USER) == []


def test_confirm_is_idempotent_even_with_the_switch_off(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    first = _confirm(storage, correction.operation_id)
    profiles = _profiles(storage)
    before = business_state(storage)

    again = _confirm(storage, str(correction.operation_id), enabled=False)

    assert again == first
    assert business_state(storage) == before
    assert _profiles(storage) == profiles


def test_confirm_replays_its_receipt_after_the_predecessor_is_deleted(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    first = _confirm(storage, correction.operation_id)
    # Lineage reclamation hard-deletes the superseded row; its attempt goes too.
    storage.conn.execute("DELETE FROM profiles WHERE profile_id = ?", (PROFILE,))
    storage.conn.commit()
    assert _status(storage) == []

    assert _confirm(storage, correction.operation_id) == first


def test_confirm_refuses_while_the_switch_is_off(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    before = business_state(storage)

    review = _confirm(storage, correction.operation_id, enabled=False)

    assert review == ProfileTuningReview("conflict", conflict="offline_tuner_disabled")
    assert business_state(storage) == before
    assert _status(storage) == ["pending"]


def test_confirm_waits_for_no_running_extraction(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    before = business_state(storage)
    with user_extraction_lease(storage, USER, max_wait_seconds=0):
        review = _confirm(storage, correction.operation_id)
        # A rejection writes no profile, so it needs no lease.
        assert _reject(storage, uuid.uuid4()).outcome == "not_found"
    assert review == ProfileTuningReview("conflict", conflict="profile_work_busy")
    assert business_state(storage) == before
    # Once the extraction is done, the same confirmation goes through.
    assert _confirm(storage, correction.operation_id).outcome == "confirmed"


def test_a_rejection_does_not_wait_for_extraction(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    with user_extraction_lease(storage, USER, max_wait_seconds=0):
        assert _reject(storage, correction.operation_id).outcome == "rejected"


def test_a_lost_lease_publishes_nothing(
    world: World, storage: SQLiteStorage, monkeypatch
) -> None:
    correction = world.pending(world.load())
    before = business_state(storage)

    def lost(*_args: Any, **_kwargs: Any) -> None:
        raise LeaseLostError("taken over")

    monkeypatch.setattr(storage, "fence_user_extraction", lost)

    review = _confirm(storage, correction.operation_id)

    assert review == ProfileTuningReview("conflict", conflict="profile_work_busy")
    assert business_state(storage) == before
    assert _status(storage) == ["pending"]


def test_a_lease_lost_mid_write_rolls_the_confirmation_back(
    world: World, storage: SQLiteStorage, monkeypatch
) -> None:
    correction = world.pending(world.load())
    before = business_state(storage)
    real = storage.fence_user_extraction
    fenced: list[bool] = []

    def lost_after_writes(*args: Any, **kwargs: Any) -> None:
        fenced.append(True)
        if len(fenced) > 1:
            raise LeaseLostError("taken over while writing")
        return real(*args, **kwargs)

    monkeypatch.setattr(storage, "fence_user_extraction", lost_after_writes)

    review = _confirm(storage, correction.operation_id)

    assert review == ProfileTuningReview("conflict", conflict="profile_work_busy")
    assert len(fenced) == 2
    assert business_state(storage) == before
    assert _status(storage) == ["pending"]


def _lease_state(storage: SQLiteStorage) -> list[list[tuple]]:
    return [
        [tuple(row) for row in storage.conn.execute(f"SELECT * FROM {table}")]  # noqa: S608
        for table in ("learning_work", "extraction_cursors")
    ]


def test_answers_needing_no_write_claim_no_lease(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    lease = _lease_state(storage)
    assert _confirm(storage, correction.operation_id, user_id="user-b").outcome == (
        "not_found"
    )
    assert _confirm(storage, uuid.uuid4()).outcome == "not_found"
    assert _confirm(storage, correction.operation_id, enabled=False).conflict == (
        "offline_tuner_disabled"
    )
    storage.conn.execute(
        "UPDATE profiles SET notes = 'edited' WHERE profile_id = ?", (PROFILE,)
    )
    storage.conn.commit()
    assert _confirm(storage, correction.operation_id).conflict == "proposal_changed"
    assert _reject(storage, correction.operation_id, "user-b").outcome == "not_found"
    assert _lease_state(storage) == lease


@pytest.mark.parametrize("phase", ["sealed", "armed"])
def test_a_persisted_learning_hold_refuses_confirmation(
    world: World, storage: SQLiteStorage, phase: str
) -> None:
    correction = world.pending(world.load())
    _transition(storage, "seal", target=PROFILE_AUTHORING_POLICY)
    if phase == "armed":
        _transition(storage, "arm")
    before = business_state(storage)
    lease = _lease_state(storage)

    review = _confirm(storage, correction.operation_id)

    assert review == ProfileTuningReview("conflict", conflict="learning_held")
    assert business_state(storage) == before
    assert _lease_state(storage) == lease
    # Withdrawing a proposal creates no learning: it is not held.
    assert _reject(storage, correction.operation_id).outcome == "rejected"


def _transition(
    storage: SQLiteStorage,
    action: Literal["seal", "arm"],
    *,
    target: str | None = None,
):
    with storage._learning_policy_authority_scope() as (db, root):
        assert root is not None
        return _change_learning_policy_authority_db(
            db,
            action=action,
            operation_id="op",
            expected_nonce=root.authority_nonce,
            expected_generation=root.generation,
            target_policy=target,
        )


@pytest.mark.parametrize("phase", [None, "sealed", "armed", "other-policy"])
def test_confirm_refuses_while_learning_is_held(
    world: World, storage: SQLiteStorage, monkeypatch, phase: str | None
) -> None:
    correction = world.pending(world.load())
    authority = storage.read_learning_policy_authority()
    assert authority is not None and authority.phase == "open"
    held = (
        None
        if phase is None
        else SimpleNamespace(phase="open", active_policy="another-policy")
        if phase == "other-policy"
        else SimpleNamespace(phase=phase, active_policy=authority.active_policy)
    )
    monkeypatch.setattr(storage, "read_learning_policy_authority", lambda: held)
    before = business_state(storage)

    review = _confirm(storage, correction.operation_id)

    assert review == ProfileTuningReview("conflict", conflict="learning_held")
    assert business_state(storage) == before
    assert _status(storage) == ["pending"]


def test_the_open_authority_is_read_inside_the_writer(
    world: World, storage: SQLiteStorage, monkeypatch
) -> None:
    correction = world.pending(world.load())
    real = storage.read_learning_policy_authority
    seen: list[bool] = []

    def read():
        seen.append(storage.in_commit_scope)
        return real()

    monkeypatch.setattr(storage, "read_learning_policy_authority", read)
    assert _confirm(storage, correction.operation_id).outcome == "confirmed"
    # Once, in the same writer that claims the lease and publishes.
    assert seen == [True]


def test_unknown_or_foreign_proposal_is_not_found(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    before = business_state(storage)
    for proposal_id, user_id in (
        (uuid.uuid4(), USER),
        (correction.operation_id, "user-b"),
    ):
        assert _confirm(storage, proposal_id, user_id=user_id).outcome == "not_found"
        assert _reject(storage, proposal_id, user_id).outcome == "not_found"
    assert business_state(storage) == before


def test_a_decision_that_held_no_correction_is_not_a_proposal(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    assert storage.reserve_profile_tuning(selected)
    assert storage.finish_profile_tuning(selected, "preserve")
    operation_id = profile_tuning_operation_id(selected.packet.packet_id)
    assert _confirm(storage, operation_id).outcome == "not_found"
    assert _reject(storage, operation_id).outcome == "not_found"
    assert _status(storage) == ["preserve"]


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE profiles SET content = 'Drinks water.' WHERE profile_id = 'profile-a'",
        "UPDATE profiles SET notes = 'edited' WHERE profile_id = 'profile-a'",
        # Outside the payload version, but part of the bound predecessor.
        "UPDATE profiles SET embedding = json_array(0.3) WHERE profile_id = 'profile-a'",
        "UPDATE interactions SET content = 'edited' WHERE interaction_id = {fresh}",
        "UPDATE requests SET evaluation_only = 1 WHERE request_id = 'r-fresh'",
    ],
)
def test_a_changed_predecessor_or_evidence_conflicts_and_writes_nothing(
    world: World, storage: SQLiteStorage, change: str
) -> None:
    correction = world.pending(world.load())
    storage.conn.execute(change.format(fresh=world.fresh_user))
    storage.conn.commit()
    profiles = _profiles(storage)
    before = business_state(storage)

    confirm = _confirm(storage, correction.operation_id)

    assert confirm == ProfileTuningReview("conflict", conflict="proposal_changed")
    assert business_state(storage) == before
    assert _profiles(storage) == profiles
    assert _receipts(storage) == []
    if "profiles" in change:
        # Rejection needs the proposal bound to the current profile too.
        assert _reject(storage, correction.operation_id) == confirm
        assert business_state(storage) == before
        assert _status(storage) == ["pending"]


def test_erased_evidence_closes_the_proposal(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    storage.conn.execute(
        "DELETE FROM interactions WHERE interaction_id = ?", (world.fresh_user,)
    )
    storage.conn.commit()
    profiles = _profiles(storage)
    before = business_state(storage)

    closed = ProfileTuningReview("conflict", conflict="proposal_closed")
    assert _confirm(storage, correction.operation_id) == closed
    assert _reject(storage, correction.operation_id) == closed
    assert business_state(storage) == before
    assert _profiles(storage) == profiles
    assert _status(storage) == ["invalidated"]


def test_subject_erasure_conflicts_and_writes_nothing(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    world.erase()
    profiles = _profiles(storage)
    before = business_state(storage)

    erasing = ProfileTuningReview("conflict", conflict="subject_erasing")
    assert _confirm(storage, correction.operation_id) == erasing
    assert _reject(storage, correction.operation_id) == erasing
    assert business_state(storage) == before
    assert _profiles(storage) == profiles
    assert _status(storage) == ["pending"]


def test_a_cleared_subject_leaves_nothing_to_confirm(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    assert _confirm(storage, correction.operation_id).outcome == "confirmed"
    storage.clear_user_data(USER)
    assert _receipts(storage) == []
    assert _confirm(storage, correction.operation_id).outcome == "not_found"


# ---------------------------------------------------------------------------
# Reject
# ---------------------------------------------------------------------------


def test_reject_is_idempotent_and_the_evidence_is_never_proposed_again(
    world: World, storage: SQLiteStorage
) -> None:
    selected = world.load()
    correction = world.pending(selected)
    profiles = _profiles(storage)

    assert _reject(storage, correction.operation_id) == ProfileTuningReview("rejected")
    before = business_state(storage)
    assert _reject(storage, correction.operation_id) == ProfileTuningReview("rejected")
    assert business_state(storage) == before

    assert _status(storage) == ["rejected"]
    assert _profiles(storage) == profiles
    assert storage.list_pending_profile_tunings(user_id=USER) == []
    # The same profile version and evidence build the same packet, which
    # cannot be reserved again.
    reloaded = world.load()
    assert reloaded.packet.packet_id == selected.packet.packet_id
    assert not storage.reserve_profile_tuning(reloaded)
    # Rejected is final: it cannot then be confirmed.
    assert _confirm(storage, correction.operation_id) == ProfileTuningReview(
        "conflict", conflict="proposal_closed"
    )


def test_a_confirmed_proposal_cannot_be_rejected(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    assert _confirm(storage, correction.operation_id).outcome == "confirmed"
    before = business_state(storage)
    assert _reject(storage, correction.operation_id) == ProfileTuningReview(
        "conflict", conflict="proposal_closed"
    )
    assert business_state(storage) == before
    assert _status(storage) == ["confirmed"]


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------


def _repair(selected: Any, interaction_id: int, content: str) -> Repair:
    root = next(
        item.evidence_id
        for item in selected.packet.evidence
        if item.interaction_id == interaction_id
    )
    return Repair(action="repair", content=content, evidence_ids=[root], reason="r")


def test_pending_page_is_keyset_ordered_and_skips_broken_proposals(
    world: World, storage: SQLiteStorage
) -> None:
    first = world.pending(world.load())
    world.add_profile("profile-b", "Lives in Paris.", [world.anchor])
    other = storage.load_profile_tuning_input(
        user_id=USER, profile_id="profile-b", now=world.now
    )
    assert other is not None
    assert storage.reserve_profile_tuning(other)
    second = other.bind_correction(_repair(other, world.fresh_user, "Lives in Berlin."))
    assert storage.finish_profile_tuning(
        other, second, embedding=world.embedding(), served_model="m-2"
    )

    page = storage.page_pending_profile_tunings(limit=1)
    (item,) = page.items
    assert item.proposal.correction.operation_id == first.operation_id
    assert (item.user_id, item.predecessor_content, item.served_model) == (
        USER,
        "Drinks tea.",
        "m-1",
    )
    assert page.next_cursor is not None
    page2 = storage.page_pending_profile_tunings(after=page.next_cursor, limit=1)
    assert [i.proposal.correction.operation_id for i in page2.items] == [
        second.operation_id
    ]
    assert page2.next_cursor is not None
    end = storage.page_pending_profile_tunings(after=page2.next_cursor, limit=1)
    assert end.items == [] and end.next_cursor is None

    # An evidence row that no longer holds hides its proposals from the page.
    storage.conn.execute(
        "UPDATE interactions SET content = 'edited' WHERE interaction_id = ?",
        (world.anchor,),
    )
    storage.conn.commit()
    whole = storage.page_pending_profile_tunings(limit=10)
    assert whole.items == [] and whole.next_cursor is None
    with pytest.raises(ValueError, match="positive limit"):
        storage.page_pending_profile_tunings(limit=0)


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE profiles SET content = 'Drinks water.' WHERE profile_id = 'profile-a'",
        "UPDATE profiles SET status = 'archived' WHERE profile_id = 'profile-a'",
    ],
)
def test_pending_page_hides_a_proposal_whose_predecessor_changed(
    world: World, storage: SQLiteStorage, change: str
) -> None:
    world.pending(world.load())
    storage.conn.execute(change)
    storage.conn.commit()
    page = storage.page_pending_profile_tunings(limit=10)
    assert page.items == [] and page.next_cursor is None


def test_pending_page_hides_an_expired_predecessor(
    world: World, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    storage.conn.execute(
        "UPDATE profiles SET expiration_timestamp = 1 WHERE profile_id = ?", (PROFILE,)
    )
    # Rebind the guard, so only the passage of time separates the proposal
    # from a servable one.
    storage.conn.execute(
        "UPDATE profile_tuning_attempts SET predecessor_guard = ? "
        "WHERE status = 'pending'",
        (storage._predecessor_guard(PROFILE, USER),),
    )
    storage.conn.commit()
    assert storage.page_pending_profile_tunings(limit=10).items == []
    assert _confirm(storage, correction.operation_id).conflict == "proposal_changed"


def test_pending_page_hides_an_erasing_subject(
    world: World, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    assert len(storage.page_pending_profile_tunings(limit=10).items) == 1
    world.erase()
    assert storage.page_pending_profile_tunings(limit=10).items == []


# ---------------------------------------------------------------------------
# Provisional publication goes through the dispatch, and only when valid
# ---------------------------------------------------------------------------


def _dispatch_reply(
    world: World,
    storage: SQLiteStorage,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    decision: dict[str, Any],
):
    for name in PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    refuse_network(monkeypatch)
    selected = world.load()
    ids = {item.interaction_id: item.evidence_id for item in selected.packet.evidence}
    decision = {
        **decision,
        "evidence_ids": [ids[world.fresh_user + offset] for offset in decision["cite"]],
    }
    del decision["cite"]
    reply = json.dumps(decision)

    def complete(_self: Any, _params: dict[str, Any], _deadline: Any) -> Any:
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
    return selected, result, configurator


def test_a_valid_dispatch_result_is_provisional_then_confirmable(
    world: World, storage: SQLiteStorage, monkeypatch, tmp_path
) -> None:
    selected, result, configurator = _dispatch_reply(
        world,
        storage,
        monkeypatch,
        tmp_path,
        {"action": "repair", "content": "Drinks coffee.", "cite": [0], "reason": "r"},
    )
    assert (result.outcome, result.saved) == ("repair", True)
    (item,) = storage.page_pending_profile_tunings(limit=10).items
    operation_id = profile_tuning_operation_id(selected.packet.packet_id)
    assert item.proposal.correction.operation_id == operation_id
    review = confirm_profile_tuning(
        storage, user_id=USER, proposal_id=operation_id, configurator=configurator
    )
    assert review.outcome == "confirmed"


@pytest.mark.parametrize(
    "decision",
    [
        # Cites the assistant's reply, not a user message.
        {"action": "repair", "content": "Drinks coffee.", "cite": [1], "reason": "r"},
        # Leaves the content unchanged.
        {"action": "repair", "content": "Drinks tea.", "cite": [0], "reason": "r"},
        {"action": "preserve", "cite": [], "reason": "r"},
    ],
)
def test_an_invalid_or_preserving_result_publishes_nothing(
    world: World,
    storage: SQLiteStorage,
    monkeypatch,
    tmp_path,
    decision: dict[str, Any],
) -> None:
    selected, result, configurator = _dispatch_reply(
        world, storage, monkeypatch, tmp_path, decision
    )
    assert result.outcome in {"failed", "preserve"}
    assert storage.page_pending_profile_tunings(limit=10).items == []
    operation_id = profile_tuning_operation_id(selected.packet.packet_id)
    profiles = _profiles(storage)
    review = confirm_profile_tuning(
        storage, user_id=USER, proposal_id=operation_id, configurator=configurator
    )
    assert review.outcome == "not_found"
    assert _profiles(storage) == profiles


# ---------------------------------------------------------------------------
# The successor itself (no I/O)
# ---------------------------------------------------------------------------


def _predecessor(**update: Any) -> UserProfile:
    return UserProfile(
        profile_id="p-1",
        user_id=USER,
        content="Drinks tea.",
        last_modified_timestamp=100,
        generated_from_request_id="r-old",
        source="chat",
        source_interaction_ids=[1],
        notes="kept",
        tags=["drinks"],
        **update,
    )


def _correction(*quotes: str, content: str = "Drinks coffee."):
    return MultiSourceProfileCorrection(
        operation_id=uuid.uuid4(),
        request_id="r-new",
        predecessor_id="p-1",
        predecessor_version="v",
        evidence=tuple(
            ProfileCorrectionEvidence("r-new", 10 + index, "sha", quote)
            for index, quote in enumerate(quotes)
        ),
        content=content,
    )


def test_successor_keeps_the_predecessor_and_cites_its_evidence() -> None:
    successor = profile_tuning_successor(
        _predecessor(),
        _correction("one", "two"),
        [0.5, 0.5],
        profile_id="p-2",
        now=200,
    )
    assert (successor.profile_id, successor.content, successor.source) == (
        "p-2",
        "Drinks coffee.",
        "chat",
    )
    assert successor.notes == "kept"
    assert successor.tags is None
    assert successor.source_interaction_ids == [10, 11]
    assert successor.generated_from_request_id == "r-new"
    assert successor.last_modified_timestamp == 200
    assert successor.embedding == [0.5, 0.5]
    assert successor.expiration_timestamp == _predecessor().expiration_timestamp
    assert successor.source_span is not None
    assert "one" in successor.source_span and "two" in successor.source_span


@pytest.mark.parametrize(
    ("predecessor", "correction"),
    [
        (_predecessor(), _correction("one", content="Drinks tea.")),
        (_predecessor(), _correction("one", content="  ")),
        (_predecessor(), _correction()),
    ],
)
def test_successor_requires_a_real_change(predecessor, correction) -> None:
    with pytest.raises(ValueError):
        profile_tuning_successor(
            predecessor, correction, [0.5], profile_id="p-2", now=200
        )


def test_successor_never_replaces_a_forget_instruction() -> None:
    features = lifecycle.new_features(
        None,
        now=100,
        deadline=None,
        user_source_texts=["please forget this"],
        forget_quote="please forget this",
    )
    with pytest.raises(ValueError, match="forget"):
        profile_tuning_successor(
            _predecessor(custom_features=features),
            _correction("one"),
            [0.5],
            profile_id="p-2",
            now=200,
        )
