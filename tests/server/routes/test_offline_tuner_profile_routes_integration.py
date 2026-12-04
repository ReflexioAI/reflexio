"""``/api/offline_tuner/profiles`` on a local app over real SQLite."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from reflexio.server.api import create_app
from reflexio.server.extensions import CapabilityRegistry
from reflexio.server.route_inventory import api_route_contexts
from reflexio.server.routes.offline_tuner import get_local_tuner_context
from reflexio.test_support.learning_transition import qualify_empty_learning_scope
from tests.server.services.local_offline_tuner.support import host_cli, local_context
from tests.server.services.offline_tuner.profile.test_publish_integration import (
    business_state,
)
from tests.server.services.storage.sqlite_storage.test_profile_tuning_integration import (
    PROFILE,
    USER,
    World,
)

BASE = "/api/offline_tuner/profiles"
#: A fixed id, so parametrized test ids match across xdist workers.
ANY_ID = "00000000-0000-4000-8000-000000000000"


@pytest.fixture
def setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, Any, World]]:
    model = host_cli(monkeypatch, tmp_path, "claude-code")
    context = local_context(
        tmp_path, monkeypatch, f"local-profiles-{uuid4().hex}", generation_model=model
    )
    storage = context.storage
    qualify_empty_learning_scope(storage)
    world = World(storage)
    app = create_app()
    app.dependency_overrides[get_local_tuner_context] = lambda: context
    yield TestClient(app), storage, world
    storage.conn.close()


def _post(client: TestClient, proposal_id: Any, action: str, user_id: str = USER):
    return client.post(f"{BASE}/{proposal_id}/{action}", json={"user_id": user_id})


def test_list_then_confirm_is_idempotent(setup) -> None:
    client, storage, world = setup
    correction = world.pending(world.load())

    listed = client.get(BASE)
    assert listed.status_code == 200, listed.text
    body = listed.json()
    assert body["next_cursor"] is None
    (item,) = body["items"]
    assert item["proposal_id"] == str(correction.operation_id)
    assert (item["user_id"], item["profile_id"]) == (USER, PROFILE)
    assert (item["current_content"], item["proposed_content"]) == (
        "Drinks tea.",
        "Drinks coffee.",
    )
    assert item["evidence"] == [
        {
            "interaction_id": world.fresh_user,
            "request_id": "r-fresh",
            "quote": "I switched to coffee.",
        }
    ]
    assert item["served_model"] == "m-1"

    confirmed = _post(client, correction.operation_id, "confirm")
    assert confirmed.status_code == 200, confirmed.text
    answer = confirmed.json()
    assert answer["status"] == "confirmed"
    assert answer["proposal_id"] == str(correction.operation_id)
    successor = answer["profile_id"]
    assert storage.conn.execute(
        "SELECT content FROM profiles WHERE profile_id = ?", (successor,)
    ).fetchone()["content"] == ("Drinks coffee.")

    before = business_state(storage)
    again = _post(client, correction.operation_id, "confirm")
    assert again.status_code == 200, again.text
    assert again.json() == answer
    assert business_state(storage) == before
    assert client.get(BASE).json() == {"items": [], "next_cursor": None}


def test_list_pages_by_cursor(setup) -> None:
    client, _storage, world = setup
    world.pending(world.load())

    first = client.get(BASE, params={"limit": 1}).json()
    assert len(first["items"]) == 1 and first["next_cursor"] is not None
    rest = client.get(BASE, params={"limit": 1, "after": first["next_cursor"]})
    assert rest.json() == {"items": [], "next_cursor": None}
    for params in ({"limit": 0}, {"limit": 101}, {"after": -1}, {"after": 2**63}):
        assert client.get(BASE, params=params).status_code == 422, params


def test_reject_is_idempotent_and_closes_the_proposal(setup) -> None:
    client, storage, world = setup
    selected = world.load()
    correction = world.pending(selected)

    for _ in range(2):
        rejected = _post(client, correction.operation_id, "reject")
        assert rejected.status_code == 200, rejected.text
        assert rejected.json() == {
            "status": "rejected",
            "proposal_id": str(correction.operation_id),
        }
    assert client.get(BASE).json()["items"] == []
    assert not storage.reserve_profile_tuning(world.load())

    closed = _post(client, correction.operation_id, "confirm")
    assert closed.status_code == 409, closed.text
    assert closed.json()["detail"]["code"] == "proposal_closed"


@pytest.mark.parametrize("action", ["confirm", "reject"])
def test_unknown_proposal_is_404(setup, action: str) -> None:
    client, _storage, world = setup
    correction = world.pending(world.load())
    for proposal_id, user_id in (
        (uuid4(), USER),
        (correction.operation_id, "other"),
        # Any owner id publishing accepts is a valid id to review under.
        (correction.operation_id, "u" * 4096),
    ):
        missing = _post(client, proposal_id, action, user_id)
        assert missing.status_code == 404, missing.text
        assert missing.json()["detail"]["code"] == "proposal_not_found"


@pytest.mark.parametrize("action", ["confirm", "reject"])
def test_a_changed_predecessor_is_409_and_writes_nothing(setup, action: str) -> None:
    client, storage, world = setup
    correction = world.pending(world.load())
    storage.conn.execute(
        "UPDATE profiles SET content = 'Drinks water.' WHERE profile_id = ?",
        (PROFILE,),
    )
    storage.conn.commit()
    before = business_state(storage)

    refused = _post(client, correction.operation_id, action)

    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"]["code"] == "proposal_changed"
    assert business_state(storage) == before


@pytest.mark.parametrize("action", ["confirm", "reject"])
def test_an_erasing_subject_is_409_and_writes_nothing(setup, action: str) -> None:
    client, storage, world = setup
    correction = world.pending(world.load())
    world.erase()
    before = business_state(storage)

    refused = _post(client, correction.operation_id, action)

    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"]["code"] == "subject_erasing"
    assert business_state(storage) == before


def test_confirm_needs_the_switch_on(setup) -> None:
    client, storage, world = setup
    correction = world.pending(world.load())
    assert client.put(
        "/api/offline_tuner/config", json={"enabled": False}
    ).status_code == (200)
    before = business_state(storage)

    refused = _post(client, correction.operation_id, "confirm")

    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"]["code"] == "offline_tuner_disabled"
    assert business_state(storage) == before


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (f"{BASE}/not-a-uuid/confirm", {"user_id": USER}),
        (f"{BASE}/{ANY_ID}/confirm", {}),
        (f"{BASE}/{ANY_ID}/reject", {"user_id": ""}),
        (f"{BASE}/{ANY_ID}/reject", {"user_id": USER, "extra": 1}),
    ],
)
def test_malformed_requests_are_422(setup, path: str, body: dict) -> None:
    client, _storage, _world = setup
    assert client.post(path, json=body).status_code == 422


def test_routes_are_mounted_only_on_a_local_app() -> None:
    local = {route.path for route in api_route_contexts(create_app())}
    composed = {
        route.path
        for route in api_route_contexts(
            create_app(capabilities=CapabilityRegistry(capabilities=[]))
        )
    }
    review_paths = {
        BASE,
        f"{BASE}/{{proposal_id}}/confirm",
        f"{BASE}/{{proposal_id}}/reject",
    }
    assert review_paths <= local
    assert not review_paths & composed
