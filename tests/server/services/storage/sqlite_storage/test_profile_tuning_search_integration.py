"""Provisional profile corrections in SQLite profile search, on a real database.

A pending profile-tuner correction is served in place of its predecessor, under
the same profile ID, with a provisional marker in ``custom_features``, while
the offline-tuner switch is on and the request is customer retrieval. These
tests hold the serving contract: what is served, and every state in which it
must not be.
"""

from __future__ import annotations

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import sqlite3
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from reflexio.models.api_schema.retriever_schema import SearchUserProfileRequest
from reflexio.models.api_schema.service_schemas import (
    DeleteUserProfileRequest,
    UserProfile,
)
from reflexio.models.config_schema import SearchMode
from reflexio.server import search_runtime
from reflexio.server.services.configurator.configurator import DefaultConfigurator
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from reflexio.server.services.offline_tuner.profile.records import (
    PROVISIONAL_PROFILE_FEATURE,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.test_support.learning_transition import qualify_empty_learning_scope
from tests.server.services.storage.sqlite_storage.test_profile_tuning_integration import (
    PROFILE,
    USER,
    World,
)

OTHER_USER = "user-b"
MODES = [SearchMode.FTS, SearchMode.VECTOR, SearchMode.HYBRID]


def _axis(storage: SQLiteStorage, index: int) -> list[float]:
    vector = [0.0] * storage.embedding_dimensions
    vector[index] = 1.0
    return vector


def _embed(storage: SQLiteStorage, text: str) -> list[float]:
    """Tea texts on axis 0, coffee texts on axis 1, everything else on axis 2."""
    lowered = text.lower()
    return _axis(storage, 0 if "tea" in lowered else 1 if "coffee" in lowered else 2)


class SearchWorld(World):
    """``World`` whose correction is embedded where coffee queries look."""

    def embedding(self) -> list[float]:
        return _axis(self.storage, 1)


class Switch:
    def __init__(self) -> None:
        self.on = True

    def __call__(self) -> bool:
        return self.on


@pytest.fixture
def storage(tmp_path, monkeypatch) -> Iterator[SQLiteStorage]:
    monkeypatch.setattr(
        SQLiteStorage,
        "_get_embedding",
        lambda self, text, *_args, **_kwargs: _embed(self, text),
    )
    store = SQLiteStorage(
        org_id=f"org-{uuid.uuid4().hex[:8]}", db_path=str(tmp_path / "search.db")
    )
    qualify_empty_learning_scope(store)
    yield store
    store.conn.close()


@pytest.fixture
def switch(storage: SQLiteStorage) -> Switch:
    switch = Switch()
    storage.profile_tuning_enabled = switch
    return switch


@pytest.fixture
def world(storage: SQLiteStorage, switch: Switch) -> SearchWorld:
    return SearchWorld(storage)


@pytest.fixture
def customer_search() -> Iterator[None]:
    """Run the test inside an HTTP search request, as the customer's agent does."""
    token = search_runtime._scope.set(search_runtime.SearchScope(http_owned=True))
    try:
        yield
    finally:
        search_runtime._scope.reset(token)


def search(
    storage: SQLiteStorage,
    query: str | None,
    mode: SearchMode = SearchMode.FTS,
    *,
    user_id: str = USER,
    embedding: list[float] | None = None,
    top_k: int = 5,
    **request: Any,
) -> list[UserProfile]:
    if embedding is None and mode != SearchMode.FTS:
        embedding = _embed(storage, query or "")
    return storage.search_user_profile(
        SearchUserProfileRequest(
            user_id=user_id, query=query, top_k=top_k, search_mode=mode, **request
        ),
        query_embedding=embedding,
    )


def _ids(profiles: list[UserProfile]) -> list[str]:
    return [profile.profile_id for profile in profiles]


def assert_served(
    storage: SQLiteStorage, proposal_id: uuid.UUID, fresh_user: int
) -> None:
    """The correction is served once, in place of the predecessor, in every mode."""
    for mode in MODES:
        results = search(storage, "coffee", mode)
        assert _ids(results) == [PROFILE], mode
        (served,) = results
        assert served.content == "Drinks coffee."
        # The lineage its confirmed successor will carry: root and citations.
        assert served.generated_from_request_id == "r-fresh"
        assert served.source_interaction_ids == [fresh_user]
        assert served.custom_features is not None
        assert served.custom_features[PROVISIONAL_PROFILE_FEATURE] == {
            "status": "provisional",
            "proposal_id": str(proposal_id),
        }
        # The predecessor's text and vector no longer reach the profile.
        assert search(storage, "tea", mode) == [], mode


def assert_canonical(storage: SQLiteStorage) -> None:
    """Only the stored profile is served; the correction is unreachable."""
    for mode in MODES:
        assert search(storage, "coffee", mode) == [], mode
        (canonical,) = search(storage, "tea", mode)
        assert canonical.profile_id == PROFILE
        assert canonical.content == "Drinks tea."
        assert PROVISIONAL_PROFILE_FEATURE not in (canonical.custom_features or {})


@pytest.mark.usefixtures("customer_search")
def test_pending_correction_is_served_in_place_of_its_predecessor(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    assert_canonical(storage)
    correction = world.pending(world.load())
    assert_served(storage, correction.operation_id, world.fresh_user)
    # A recency listing with neither query text nor vector serves it too.
    (listed,) = search(storage, None)
    assert listed.content == "Drinks coffee."
    assert listed.custom_features is not None
    assert PROVISIONAL_PROFILE_FEATURE in listed.custom_features
    # Canonical reads are untouched: the stored profile keeps its text.
    (stored,) = storage.get_user_profile(USER)
    assert stored.content == "Drinks tea."
    assert PROVISIONAL_PROFILE_FEATURE not in (stored.custom_features or {})


@pytest.mark.usefixtures("customer_search")
def test_served_correction_ranks_beside_other_profiles(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.add_profile("profile-other", "Walks a dog named Coffee.", [world.anchor])
    correction = world.pending(world.load())
    for mode in MODES:
        results = search(storage, "coffee", mode)
        assert sorted(_ids(results)) == [PROFILE, "profile-other"], mode
        served = {profile.profile_id: profile for profile in results}
        marker = (served[PROFILE].custom_features or {})[PROVISIONAL_PROFILE_FEATURE]
        assert marker["proposal_id"] == str(correction.operation_id)
        assert PROVISIONAL_PROFILE_FEATURE not in (
            served["profile-other"].custom_features or {}
        )


@pytest.mark.usefixtures("customer_search")
def test_unicode_query_finds_the_correction_and_not_its_predecessor(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    storage.add_user_profile(
        USER,
        [
            UserProfile(
                profile_id=PROFILE,
                user_id=USER,
                content="Mag Grüntee.",
                last_modified_timestamp=world.modified,
                generated_from_request_id="r-anchor",
                source_interaction_ids=[world.anchor],
            )
        ],
    )
    correction = world.pending(world.load(), content="Trinkt Kaffee täglich.")
    (served,) = search(storage, "täglich")
    marker = (served.custom_features or {})[PROVISIONAL_PROFILE_FEATURE]
    assert marker["proposal_id"] == str(correction.operation_id)
    assert search(storage, "Grüntee") == []


@pytest.mark.usefixtures("customer_search")
def test_rejected_correction_is_never_served(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    assert storage.reject_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )
    assert_canonical(storage)


@pytest.mark.usefixtures("customer_search")
def test_confirmed_correction_is_served_as_the_canonical_profile(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    correction = world.pending(world.load())
    # The publisher writes the successor and confirms in one commit.
    with storage.commit_scope():
        assert storage.mark_profile_tuning_confirmed(
            user_id=USER, proposal_id=correction.operation_id
        )
    storage.add_user_profile(
        USER,
        [
            UserProfile(
                profile_id=PROFILE,
                user_id=USER,
                content="Drinks coffee.",
                last_modified_timestamp=world.now,
                generated_from_request_id="r-fresh",
            )
        ],
    )
    for mode in MODES:
        (served,) = search(storage, "coffee", mode)
        assert (served.profile_id, served.content) == (PROFILE, "Drinks coffee.")
        assert PROVISIONAL_PROFILE_FEATURE not in (served.custom_features or {})


@pytest.mark.usefixtures("customer_search")
@pytest.mark.parametrize(
    "change",
    [
        "UPDATE profiles SET tags = '[\"edited\"]' WHERE profile_id = ?",
        # A re-embedded predecessor (same text, new vector) is a drift too.
        "UPDATE profiles SET embedding = json_array(1.0) WHERE profile_id = ?",
    ],
)
def test_changed_predecessor_stops_serving(
    world: SearchWorld, storage: SQLiteStorage, change: str
) -> None:
    """A proposal saved earlier is served only while the predecessor is unchanged."""
    world.pending(world.load())
    storage.conn.execute(change, (PROFILE,))
    storage.conn.commit()
    if "embedding" in change:
        # The tea vector is gone, so only lexical retrieval can find the row.
        assert search(storage, "coffee") == []
        (canonical,) = search(storage, "tea")
        assert canonical.content == "Drinks tea."
        assert PROVISIONAL_PROFILE_FEATURE not in (canonical.custom_features or {})
    else:
        assert_canonical(storage)


@pytest.mark.usefixtures("customer_search")
def test_changed_evidence_stops_serving(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    storage.conn.execute(
        "UPDATE interactions SET content = 'edited' WHERE interaction_id = ?",
        (world.fresh_user,),
    )
    storage.conn.commit()
    assert_canonical(storage)


@pytest.mark.usefixtures("customer_search")
def test_deleted_predecessor_serves_nothing(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    storage.delete_user_profile(
        DeleteUserProfileRequest(user_id=USER, profile_id=PROFILE)
    )
    for mode in MODES:
        assert search(storage, "coffee", mode) == [], mode


@pytest.mark.usefixtures("customer_search")
def test_erasure_stops_serving(world: SearchWorld, storage: SQLiteStorage) -> None:
    world.pending(world.load())
    world.erase()
    for mode in MODES:
        assert search(storage, "coffee", mode) == [], mode


@pytest.mark.usefixtures("customer_search")
def test_user_clear_removes_the_correction(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    storage.clear_user_data(USER)
    for mode in MODES:
        assert search(storage, "coffee", mode) == [], mode
    (remaining,) = storage.conn.execute(
        "SELECT count(*) FROM profile_tuning_attempts"
    ).fetchone()
    assert remaining == 0


@pytest.mark.usefixtures("customer_search")
def test_no_cross_user_leakage(world: SearchWorld, storage: SQLiteStorage) -> None:
    world.add_profile("profile-b", "Drinks tea too.", [world.anchor], user=OTHER_USER)
    world.pending(world.load())
    for mode in MODES:
        assert search(storage, "coffee", mode, user_id=OTHER_USER) == [], mode
        (own,) = search(storage, "tea", mode, user_id=OTHER_USER)
        assert own.profile_id == "profile-b"
        assert PROVISIONAL_PROFILE_FEATURE not in (own.custom_features or {})


@pytest.mark.usefixtures("customer_search")
def test_switch_off_hides_without_deleting(
    world: SearchWorld, storage: SQLiteStorage, switch: Switch
) -> None:
    correction = world.pending(world.load())
    switch.on = False
    assert_canonical(storage)
    assert storage.get_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )
    switch.on = True
    assert_served(storage, correction.operation_id, world.fresh_user)


@pytest.mark.usefixtures("customer_search")
def test_unreadable_switch_serves_canonical_only(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.pending(world.load())

    def broken() -> bool:
        raise OSError("switch unavailable")

    storage.profile_tuning_enabled = broken
    assert_canonical(storage)


def test_internal_reads_see_canonical_profiles_only(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    """Extraction and consolidation search outside a customer search request."""
    correction = world.pending(world.load())
    assert search_runtime.current() is None
    assert_canonical(storage)
    with search_runtime.bounded_operation(30):
        assert_canonical(storage)
    token = search_runtime._scope.set(search_runtime.SearchScope(http_owned=True))
    try:
        assert_served(storage, correction.operation_id, world.fresh_user)
        # A provenance lookup reads stored lineage, never a proposal.
        (canonical,) = search(storage, "tea", generated_from_request_id="r-anchor")
        assert canonical.content == "Drinks tea."
    finally:
        search_runtime._scope.reset(token)


def test_configurator_binds_the_saved_switch(tmp_path) -> None:
    configurator = DefaultConfigurator(
        org_id=f"org-{uuid.uuid4().hex[:8]}", base_dir=str(tmp_path)
    )
    storage = configurator.get_current_storage_configuration()
    created = configurator.create_storage(storage)
    assert isinstance(created, SQLiteStorage)
    try:
        enabled = created.profile_tuning_enabled
        assert enabled is not None
        assert enabled() is False
        # Another process saves the switch: the next search sees it.
        configurator._offline_tuner_store().save_offline_tuner_config(
            OfflineTunerConfig(enabled=True)
        )
        assert enabled() is True
        configurator._offline_tuner_store().save_offline_tuner_config(
            OfflineTunerConfig(enabled=False)
        )
        assert enabled() is False
    finally:
        created.conn.close()


@pytest.mark.usefixtures("customer_search")
def test_a_strong_correction_outranks_a_weak_profile_match(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.add_profile("profile-weak", "Mentions coffee once.", [world.anchor])
    correction = world.pending(world.load(), content="Drinks black coffee daily.")
    (first,) = search(storage, "black coffee daily", top_k=1)
    assert first.profile_id == PROFILE
    marker = (first.custom_features or {})[PROVISIONAL_PROFILE_FEATURE]
    assert marker["proposal_id"] == str(correction.operation_id)
    # Equal coverage keeps the profile index's own order first.
    (first,) = search(storage, "coffee", top_k=1)
    assert first.profile_id == "profile-weak"


@pytest.mark.usefixtures("customer_search")
def test_a_commit_between_overlay_and_candidate_reads_is_invisible(
    world: SearchWorld, storage: SQLiteStorage, tmp_path, monkeypatch
) -> None:
    """Another connection changes the predecessor after the overlay is read.

    One read snapshot serves the state before that commit throughout: the
    correction with the predecessor it was bound to, never the correction on
    top of a predecessor it was not validated against.
    """
    world.pending(world.load())
    other = SQLiteStorage(org_id=storage.org_id, db_path=storage.db_path)
    read_overlay = storage._servable_profile_tunings

    def overlay_then_commit(user_id: str, *, now: int):
        served = read_overlay(user_id, now=now)
        other.conn.execute(
            "UPDATE profiles SET tags = '[\"edited\"]' WHERE profile_id = ?",
            (PROFILE,),
        )
        other.conn.commit()
        return served

    monkeypatch.setattr(storage, "_servable_profile_tunings", overlay_then_commit)
    try:
        for mode in MODES:
            other.conn.execute("UPDATE profiles SET tags = NULL")
            other.conn.commit()
            (served,) = search(storage, "coffee", mode)
            assert served.content == "Drinks coffee."
            assert not served.tags, mode
    finally:
        other.conn.close()
    # Once committed, the change is seen: the correction is no longer served.
    monkeypatch.undo()
    assert search(storage, "coffee") == []


@pytest.mark.usefixtures("customer_search")
def test_many_corrections_bind_one_parameter(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.add_profile("profile-c", "Drinks tea at night.", [world.anchor])
    world.pending(world.load())
    second = storage.load_profile_tuning_input(
        user_id=USER, profile_id="profile-c", now=world.now
    )
    assert second is not None
    world.pending(second, content="Drinks coffee at night.")
    # FTS query, expiry, user, the served set and the limit: five, at most.
    storage.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 5)
    results = search(storage, "coffee")
    assert sorted(_ids(results)) == [PROFILE, "profile-c"]


def test_validating_corrections_honors_the_search_deadline(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    expired = search_runtime.SearchScope(http_owned=True)
    expired.cancelled = True
    token = search_runtime._scope.set(expired)
    try:
        with pytest.raises(search_runtime.SearchDeadlineError):
            storage._servable_profile_tunings(USER, now=world.now)
    finally:
        search_runtime._scope.reset(token)


@pytest.mark.usefixtures("customer_search")
def test_corrections_compete_on_coverage_before_the_limit(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.add_profile("profile-c", "Drinks tea at night.", [world.anchor])
    world.pending(world.load(), content="Black, daily.")
    second = storage.load_profile_tuning_input(
        user_id=USER, profile_id="profile-c", now=world.now
    )
    assert second is not None
    filler = " ".join(f"note{index}" for index in range(60))
    world.pending(second, content=f"Drinks black coffee daily. {filler}")
    (first,) = search(storage, "black coffee daily", top_k=1)
    assert first.profile_id == "profile-c"


@pytest.mark.usefixtures("customer_search")
def test_coverage_uses_the_index_stemming(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.add_profile("profile-shoes", "Likes running shoes.", [world.anchor])
    world.pending(world.load(), content="Runs and swims daily.")
    (first,) = search(storage, "running swimming", top_k=1)
    assert first.profile_id == PROFILE


@pytest.mark.usefixtures("customer_search")
def test_a_served_marker_is_never_stored(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    (served,) = search(storage, "coffee")
    assert served.custom_features is not None
    assert PROVISIONAL_PROFILE_FEATURE in served.custom_features
    marked = dict(served.custom_features)
    # A client writes the served profile back unchanged, then edits it.
    storage.add_user_profile(USER, [served])
    (stored,) = storage.get_user_profile(USER)
    assert PROVISIONAL_PROFILE_FEATURE not in (stored.custom_features or {})
    edited = stored.model_copy(
        update={
            "content": "Drinks coffee, edited.",
            "custom_features": marked,
        }
    )
    assert storage.update_user_profile_by_id(USER, PROFILE, edited)
    (stored,) = storage.get_user_profile(USER)
    assert PROVISIONAL_PROFILE_FEATURE not in (stored.custom_features or {})
    # Nor does the marker reach the index: its words find nothing.
    assert search(storage, "provisional") == []


@pytest.mark.usefixtures("customer_search")
def test_custom_feature_filter_ignores_the_served_marker(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.pending(world.load())
    assert search(storage, "coffee", custom_feature="provisional") == []


@pytest.mark.usefixtures("customer_search")
def test_coverage_keeps_the_final_token_prefix_match(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    world.add_profile("profile-colors", "Likes black colors.", [world.anchor])
    world.pending(world.load(), content="Drinks black coffee.")
    (first,) = search(storage, "black coff", top_k=1)
    assert first.profile_id == PROFILE
