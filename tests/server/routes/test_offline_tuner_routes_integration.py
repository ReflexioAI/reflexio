"""``/api/offline_tuner/{run,status}`` on a local app over real SQLite.

The model routes are the ones a local install runs: host CLIs on a
subscription login (no API key anywhere) and an API-key provider. Only the
physical model dispatch is faked; the request, the freeze, the analyst
transport, the runner and publication are the real local path.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from reflexio.models.config_schema import APIKeyConfig, OpenAIConfig
from reflexio.server.api import create_app
from reflexio.server.extensions import CapabilityRegistry
from reflexio.server.llm.providers.embedding_service_provider import (
    EmbeddingUnavailableError,
)
from reflexio.server.route_inventory import api_route_contexts
from reflexio.server.routes import offline_tuner as offline_tuner_routes
from reflexio.server.routes.offline_tuner import get_local_tuner_context
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from tests.server.services.local_offline_tuner.support import (
    EMBEDDING,
    PROVIDER_KEYS,
    fake_dispatch,
    host_cli,
    local_context,
    refuse_network,
    seed_served_playbook,
)


def _client(context: Any) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_local_tuner_context] = lambda: context
    return TestClient(app)


@pytest.fixture
def org_id() -> str:
    return f"local-routes-{uuid4().hex}"


@pytest.fixture
def contexts() -> Iterator[list[Any]]:
    opened: list[Any] = []
    yield opened
    for context in opened:
        context.storage.conn.close()


def _assert_published(client: TestClient, response: Any, playbook_id: int) -> None:
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["status"] == "accepted"
    assert body["tuner"] == "playbook"
    assert body["user_playbook_id"] == playbook_id

    # The background half has run by the time the test client returns.
    status = client.get("/api/offline_tuner/status")
    assert status.status_code == 200, status.text
    read = status.json()
    assert read["enabled"] is True
    assert read["playbook"]["running"] is None
    assert read["playbook"]["remaining_today"] == 0
    (latest, *_rest) = read["playbook"]["recent"]
    assert (latest["user_playbook_id"], latest["outcome"], latest["job_id"]) == (
        playbook_id,
        "published",
        body["job_id"],
    )


@pytest.mark.parametrize("host", ["claude-code", "codex"])
def test_run_now_publishes_through_a_host_cli_with_no_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    org_id: str,
    contexts: list[Any],
    host: str,
) -> None:
    model = host_cli(monkeypatch, tmp_path, host)
    refuse_network(monkeypatch)
    context = local_context(tmp_path, monkeypatch, org_id, generation_model=model)
    contexts.append(context)
    assert context.configurator.get_config().api_key_config is None
    playbook_id = seed_served_playbook(context.storage)
    dispatched = fake_dispatch(monkeypatch, model=model, provider="local-cli", now=0)
    client = _client(context)

    response = client.post("/api/offline_tuner/run", json={"tuner": "playbook"})

    _assert_published(client, response, playbook_id)
    assert dispatched and set(dispatched) == {model}


def test_run_now_publishes_through_an_api_key_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    org_id: str,
    contexts: list[Any],
) -> None:
    for name in PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    refuse_network(monkeypatch)
    model = "gpt-4o-2024-08-06"
    context = local_context(
        tmp_path,
        monkeypatch,
        org_id,
        generation_model=model,
        api_key_config=APIKeyConfig(openai=OpenAIConfig(api_key="test-key")),
    )
    contexts.append(context)
    playbook_id = seed_served_playbook(context.storage)
    dispatched = fake_dispatch(monkeypatch, model=model, provider="openai", now=0)
    client = _client(context)

    response = client.post("/api/offline_tuner/run", json={"tuner": "playbook"})

    _assert_published(client, response, playbook_id)
    assert dispatched and set(dispatched) == {model}


def test_run_refusals_answer_409_with_their_own_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    org_id: str,
    contexts: list[Any],
) -> None:
    model = host_cli(monkeypatch, tmp_path, "codex")
    refuse_network(monkeypatch)
    context = local_context(
        tmp_path, monkeypatch, org_id, generation_model=model, enabled=False
    )
    contexts.append(context)
    seed_served_playbook(context.storage)
    dispatched = fake_dispatch(monkeypatch, model=model, provider="local-cli", now=0)
    client = _client(context)

    disabled = client.post("/api/offline_tuner/run", json={"tuner": "playbook"})
    assert disabled.status_code == 409, disabled.text
    assert disabled.json()["detail"]["code"] == "offline_tuner_disabled"
    assert client.get("/api/offline_tuner/status").json()["enabled"] is False

    context.configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))

    def embeddings_off(*_args: Any, **_kwargs: Any) -> list[float]:
        raise EmbeddingUnavailableError("Embedding provider is disabled")

    monkeypatch.setattr(context.storage.llm_client, "get_embedding", embeddings_off)
    no_embeddings = client.post("/api/offline_tuner/run", json={"tuner": "playbook"})
    assert no_embeddings.status_code == 409, no_embeddings.text
    assert no_embeddings.json()["detail"]["code"] == "needs_embeddings"

    # Admission past its share of the HTTP timeout freezes nothing.
    monkeypatch.setattr(
        context.storage.llm_client, "get_embedding", lambda *_a, **_k: list(EMBEDDING)
    )
    monkeypatch.setattr(offline_tuner_routes, "_ADMISSION_SHARE_OF_BACKSTOP", 0.0)
    late = client.post("/api/offline_tuner/run", json={"tuner": "playbook"})
    assert late.status_code == 409, late.text
    assert late.json()["detail"]["code"] == "admission_timed_out"

    assert dispatched == []
    status = client.get("/api/offline_tuner/status").json()
    assert status["playbook"]["recent"] == []
    assert status["playbook"]["running"] is None


def test_unknown_or_missing_tuner_is_422(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    org_id: str,
    contexts: list[Any],
) -> None:
    model = host_cli(monkeypatch, tmp_path, "claude-code")
    context = local_context(tmp_path, monkeypatch, org_id, generation_model=model)
    contexts.append(context)
    client = _client(context)

    for body in (
        {"tuner": "nope"},
        {},
        {"tuner": "playbook", "x": 1},
    ):
        response = client.post("/api/offline_tuner/run", json=body)
        assert response.status_code == 422, (body, response.text)


def test_an_empty_queue_answers_200_and_starts_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    org_id: str,
    contexts: list[Any],
) -> None:
    model = host_cli(monkeypatch, tmp_path, "claude-code")
    context = local_context(tmp_path, monkeypatch, org_id, generation_model=model)
    contexts.append(context)
    client = _client(context)

    response = client.post("/api/offline_tuner/run", json={"tuner": "playbook"})

    assert response.status_code == 200, response.text
    assert response.json() == {"status": "queue_empty", "tuner": "playbook"}
    assert client.get("/api/offline_tuner/status").json()["playbook"] == {
        "running": None,
        "remaining_today": 0,
        "recent": [],
    }


def test_an_app_with_capabilities_does_not_mount_the_local_routes() -> None:
    app = create_app(capabilities=CapabilityRegistry(capabilities=[]))
    paths = {route.path for route in api_route_contexts(app)}

    assert "/api/offline_tuner/run" not in paths
    assert "/api/offline_tuner/status" not in paths
    assert "/api/offline_tuner/run" in {
        route.path for route in api_route_contexts(create_app())
    }


def test_the_config_route_saves_the_shared_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    org_id: str,
    contexts: list[Any],
) -> None:
    model = host_cli(monkeypatch, tmp_path, "claude-code")
    context = local_context(
        tmp_path, monkeypatch, org_id, generation_model=model, enabled=False
    )
    contexts.append(context)
    client = _client(context)

    for enabled in (True, False, True):
        saved = client.put("/api/offline_tuner/config", json={"enabled": enabled})
        assert saved.status_code == 200, saved.text
        assert saved.json() == {"enabled": enabled}
        assert client.get("/api/offline_tuner/status").json()["enabled"] is enabled
        sidecar = context.configurator.config_storage.offline_tuner_config_file
        assert f'"enabled":{str(enabled).lower()}' in Path(sidecar).read_text()

    for body in ({}, {"enabled": "yes"}, {"enabled": 1}, {"enabled": True, "x": 1}):
        rejected = client.put("/api/offline_tuner/config", json=body)
        assert rejected.status_code == 422, (body, rejected.text)
    assert context.configurator.get_offline_tuner_config(read_saved=True).enabled


def test_the_local_receipt_issuer_stays_with_the_local_app() -> None:
    from reflexio.server.extensions import register_service
    from reflexio.server.services.search_exposure import (
        SEARCH_EXPOSURE_RECORDER,
        search_exposure_caller,
        search_exposure_receipt_issuer,
    )

    local = create_app()
    shared = create_app(capabilities=CapabilityRegistry(capabilities=[]))

    issuer = search_exposure_receipt_issuer(local.state)
    assert issuer is not None and search_exposure_caller("internal", issuer)
    # Building the local app installed nothing process-wide.
    assert search_exposure_receipt_issuer(shared.state) is None
    assert not search_exposure_caller("internal", None)
    # A composition that owns exposure through a recorder keeps that path.
    register_service(SEARCH_EXPOSURE_RECORDER, object())
    assert search_exposure_receipt_issuer(local.state) is None


def test_an_unreceiptable_local_search_still_answers() -> None:
    from reflexio.models.api_schema.domain import UserPlaybook
    from reflexio.server.services.search_exposure import (
        SearchExposureBatch,
        search_exposure_batch_admitted,
    )

    playbook = UserPlaybook(
        user_playbook_id=7,
        user_id=" padded ",
        playbook_name="p",
        agent_version="v1",
        request_id="r",
        content="c",
    )
    batch = SearchExposureBatch(
        org_id="org",
        request_id=None,
        session_id="s",
        interaction_id=None,
        user_id=" padded ",
        user_playbooks=(playbook,),
    )

    assert search_exposure_batch_admitted(batch, "internal") is False
    with pytest.raises(ValueError, match="owner"):
        search_exposure_batch_admitted(batch, "production_agent")
