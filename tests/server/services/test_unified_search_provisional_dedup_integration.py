"""Session dedup of provisional profile corrections, through unified search.

SQLite profile search serves a pending profile-tuner correction under its
predecessor's ``profile_id``, marked provisional. Session dedup must treat the
correction as new content: a session already shown the predecessor sees the
correction once, never twice, and the canonical state after a decision follows
the ordinary rule (a new ``profile_id`` is served once; a profile already seen
is not served again).
"""

from __future__ import annotations

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import uuid
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from reflexio.models.api_schema.retriever_schema import UnifiedSearchRequest
from reflexio.models.api_schema.service_schemas import UserProfile
from reflexio.models.config_schema import SearchMode
from reflexio.server import search_runtime
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from reflexio.server.services.offline_tuner.profile.publish import (
    confirm_profile_tuning,
)
from reflexio.server.services.offline_tuner.profile.records import (
    PROVISIONAL_PROFILE_FEATURE,
)
from reflexio.server.services.pre_retrieval import ReformulationResult
from reflexio.server.services.retrieval.session_dedup import session_seen_cache
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.unified_search_service import run_unified_search
from reflexio.test_support.learning_transition import qualify_empty_learning_scope
from tests.server.services.storage.sqlite_storage.test_profile_tuning_integration import (
    PROFILE,
    USER,
)
from tests.server.services.storage.sqlite_storage.test_profile_tuning_search_integration import (
    SearchWorld,
    Switch,
    _embed,
)

QUERY = "drinks"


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
    store.profile_tuning_enabled = Switch()
    yield store
    store.conn.close()


@pytest.fixture
def world(storage: SQLiteStorage) -> SearchWorld:
    return SearchWorld(storage)


@pytest.fixture(autouse=True)
def fresh_sessions() -> Iterator[None]:
    session_seen_cache.clear()
    with patch(
        "reflexio.server.services.unified_search_service.QueryReformulator"
    ) as reformulator:
        reformulator.return_value.rewrite.return_value = ReformulationResult(
            standalone_query=QUERY
        )
        yield
    session_seen_cache.clear()


def search(storage: SQLiteStorage, session_id: str) -> list[UserProfile]:
    """One customer HTTP search whose response is accepted.

    Provisional corrections are served only inside an HTTP search request,
    which records what it served once the response is accepted.
    """
    scope = search_runtime.SearchScope(http_owned=True)
    token = search_runtime._scope.set(scope)
    try:
        response = _unified_search(storage, session_id)
    finally:
        search_runtime._scope.reset(token)
    for _order, _name, context, callback in sorted(
        scope.success_callbacks, key=lambda item: item[0]
    ):
        context.run(callback)
    return response


def _unified_search(storage: SQLiteStorage, session_id: str) -> list[UserProfile]:
    response = run_unified_search(
        request=UnifiedSearchRequest(
            query=QUERY,
            user_id=USER,
            top_k=5,
            entity_types=["profiles"],
            search_mode=SearchMode.FTS,
            session_id=session_id,
        ),
        org_id=storage.org_id,
        storage=storage,
        llm_client=MagicMock(),
        prompt_manager=MagicMock(),
    )
    assert response.success
    return response.profiles or []


def served(profiles: list[UserProfile]) -> list[tuple[str, str, bool]]:
    return [
        (
            profile.profile_id,
            profile.content,
            PROVISIONAL_PROFILE_FEATURE in (profile.custom_features or {}),
        )
        for profile in profiles
    ]


def test_pending_correction_is_served_once_to_a_session_that_saw_its_predecessor(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    assert served(search(storage, "s1")) == [(PROFILE, "Drinks tea.", False)]
    assert search(storage, "s1") == []

    world.pending(world.load())
    # The corrected text is new to the session, so it is served once ...
    assert served(search(storage, "s1")) == [(PROFILE, "Drinks coffee.", True)]
    # ... and not again while it stays pending.
    assert search(storage, "s1") == []
    # A session that saw nothing gets the correction too.
    assert served(search(storage, "s2")) == [(PROFILE, "Drinks coffee.", True)]


def test_rejected_correction_does_not_reserve_a_seen_predecessor(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    assert served(search(storage, "seen-both"))[0][1] == "Drinks tea."
    correction = world.pending(world.load())
    assert served(search(storage, "seen-both"))[0][1] == "Drinks coffee."
    assert served(search(storage, "seen-provisional"))[0][1] == "Drinks coffee."

    assert storage.reject_pending_profile_tuning(
        user_id=USER, proposal_id=correction.operation_id
    )
    # The predecessor text is back. A session that already saw it is not shown
    # it again; one that only saw the withdrawn correction is shown it once.
    assert search(storage, "seen-both") == []
    assert served(search(storage, "seen-provisional")) == [
        (PROFILE, "Drinks tea.", False)
    ]
    assert search(storage, "seen-provisional") == []


class _SavedSwitchOn:
    def get_offline_tuner_config(self, *, read_saved: bool = False):
        assert read_saved
        return OfflineTunerConfig(enabled=True)


def test_confirmed_correction_is_served_once_as_its_successor(
    world: SearchWorld, storage: SQLiteStorage
) -> None:
    assert served(search(storage, "seen-both"))[0][1] == "Drinks tea."
    assert served(search(storage, "seen-predecessor"))[0][1] == "Drinks tea."
    correction = world.pending(world.load())
    assert served(search(storage, "seen-both"))[0][1] == "Drinks coffee."

    review = confirm_profile_tuning(
        storage,
        user_id=USER,
        proposal_id=correction.operation_id,
        configurator=_SavedSwitchOn(),
    )
    assert review.outcome == "confirmed", review
    assert review.profile_id is not None
    assert review.profile_id != PROFILE
    # The confirmed successor is a new canonical profile: every session is
    # shown it once (unmarked, so a client sees the correction is now final),
    # then never again.
    for session in ("seen-both", "seen-predecessor"):
        assert served(search(storage, session)) == [
            (review.profile_id, "Drinks coffee.", False)
        ]
        assert search(storage, session) == []
