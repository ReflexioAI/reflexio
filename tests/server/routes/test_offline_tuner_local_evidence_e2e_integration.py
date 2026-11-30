"""A local install tunes a playbook from evidence its own routes collected.

Nothing is seeded behind the API except the playbook itself: the ordinary
search route returns served-version receipts, the ordinary publish route
carries them back and records the exposure, the tuner queue then holds the
playbook, and run-now publishes a successor through ``local-cli/claude-code``
on a subscription login with no API key. Only the host CLI's physical dispatch
is faked; every network connection is refused.

All data is synthetic.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from reflexio.models.api_schema.domain import UserPlaybook
from reflexio.models.config_schema import LLMConfig
from reflexio.server.api import create_app
from reflexio.server.cache.reflexio_cache import (
    get_reflexio,
    invalidate_reflexio_cache,
)
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from tests.server.services.local_offline_tuner.support import (
    EMBEDDING,
    OWNER,
    SESSIONS,
    fake_dispatch,
    host_cli,
    refuse_network,
)


def test_search_and_publish_collect_the_evidence_run_now_tunes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    org_id = f"local-e2e-{uuid4().hex}"
    model = host_cli(monkeypatch, tmp_path, "claude-code")
    refuse_network(monkeypatch)
    monkeypatch.setattr(
        SQLiteStorage, "_get_embedding", lambda *_a, **_k: list(EMBEDDING)
    )
    monkeypatch.setattr(
        LiteLLMClient, "get_embedding", lambda *_a, **_k: list(EMBEDDING)
    )
    try:
        configurator = get_reflexio(org_id).request_context.configurator
        config = configurator.get_config()
        config.llm_config = LLMConfig(generation_model_name=model)
        configurator.set_config(config)
        client = TestClient(create_app(get_org_id=lambda: org_id))

        switched = client.put("/api/offline_tuner/config", json={"enabled": True})
        assert switched.status_code == 200, switched.text
        assert switched.json() == {"enabled": True}

        storage = get_reflexio(org_id).request_context.storage
        assert storage is not None
        storage.save_user_playbooks(
            [
                UserPlaybook(
                    user_id=OWNER,
                    playbook_name="local-playbook",
                    agent_version="v1",
                    request_id="local-seed",
                    content="Retry the call at once zqincumbent.",
                    trigger="service unavailable",
                )
            ]
        )

        playbook_id = None
        for index in range(1, SESSIONS + 1):
            session_id = f"e2e-session-{index}"
            found = client.post(
                "/api/search",
                json={
                    "query": "zqincumbent",
                    "user_id": OWNER,
                    "session_id": session_id,
                    "entity_types": ["user_playbooks"],
                    "search_mode": "fts",
                },
            )
            assert found.status_code == 200, found.text
            (served,) = found.json()["user_playbooks"]
            receipt = served["exposure_receipt"]
            assert isinstance(receipt, str) and receipt.startswith("v1."), served
            playbook_id = served["user_playbook_id"]

            published = client.post(
                "/api/publish_interaction",
                json={
                    "user_id": OWNER,
                    "session_id": session_id,
                    "request_id": f"e2e-request-{index}",
                    "skip_aggregation": True,
                    "interaction_data_list": [
                        {
                            "role": "User",
                            "content": "The service is unavailable. Please fix it.",
                        },
                        {
                            "role": "Assistant",
                            "content": "I retried immediately without checking.",
                            "retrieved_learnings": [
                                {
                                    "kind": "user_playbook",
                                    "learning_id": str(playbook_id),
                                    "exposure_receipt": receipt,
                                }
                            ],
                        },
                    ],
                },
            )
            assert published.status_code == 200, published.text
            assert published.json()["success"] is True, published.text

        status = client.get("/api/offline_tuner/status").json()
        assert status["enabled"] is True
        assert status["playbook"]["remaining_today"] == 1, status

        dispatched = fake_dispatch(
            monkeypatch, model=model, provider="local-cli", now=0
        )
        run = client.post("/api/offline_tuner/run", json={"tuner": "playbook"})

        assert run.status_code == 202, run.text
        assert run.json()["user_playbook_id"] == playbook_id
        assert dispatched and set(dispatched) == {model}
        (latest, *_rest) = client.get("/api/offline_tuner/status").json()["playbook"][
            "recent"
        ]
        assert (latest["user_playbook_id"], latest["outcome"]) == (
            playbook_id,
            "published",
        )
    finally:
        invalidate_reflexio_cache(org_id=org_id)
