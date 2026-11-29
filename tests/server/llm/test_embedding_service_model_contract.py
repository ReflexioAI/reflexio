from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from reflexio.server.llm import embedding_service
from reflexio.server.llm.embedding_service import create_embedding_app


@pytest.fixture(autouse=True)
def isolated_daemon_model(monkeypatch):
    """Each test represents a separate daemon process with its own model."""
    monkeypatch.setattr(embedding_service, "_ACTIVE_MODEL", None)


@pytest.mark.parametrize("query_only", [False, True])
def test_factory_exposes_pinned_identity_and_actual_workload(monkeypatch, query_only):
    monkeypatch.setenv("REFLEXIO_RERANK_ENABLED", "false")
    identity = {
        "model": "custom/pinned",
        "revision": "immutable-revision",
        "dimensions": 2,
        "workload": "untrusted-metadata",
    }
    app = create_embedding_app(
        default_model="custom/pinned",
        allowed_models={"custom/pinned"},
        model_encoders={"custom/pinned": lambda texts: [[1.0, 0.0] for _ in texts]},
        fixed_dimensions={"custom/pinned": 2},
        model_contract=lambda: identity,
        query_only=query_only,
    )
    with TestClient(app) as client:
        response = client.get("/health/model")
    assert response.status_code == 200
    assert response.json() == {
        **identity,
        "workload": "query" if query_only else "shared",
    }
    assert identity["workload"] == "untrusted-metadata"


def test_factory_does_not_invent_an_unconfigured_revision(monkeypatch):
    monkeypatch.setenv("REFLEXIO_RERANK_ENABLED", "false")
    with TestClient(create_embedding_app()) as client:
        response = client.get("/health/model")
    assert response.status_code == 503
    assert response.json()["detail"] == "Pinned model identity is not configured"


def test_health_exposes_configured_model(monkeypatch) -> None:
    configured_model = "custom/enterprise-model"
    monkeypatch.setattr(
        embedding_service,
        "_embed_texts",
        lambda _model, texts, **_kwargs: [[1.0, 0.0] for _ in texts],
    )
    app = create_embedding_app(
        default_model=configured_model,
        allowed_models={configured_model},
    )

    with TestClient(app) as client:
        assert client.get("/health").json()["configured_model"] == configured_model
        response = client.post(
            "/v1/embeddings",
            json={"model": configured_model, "input": ["中文", "English"]},
        )

    assert response.status_code == 200
    assert response.json()["model"] == configured_model
    assert len(response.json()["data"]) == 2


def test_dedicated_service_rejects_model_other_than_baked_model(monkeypatch) -> None:
    configured_model = "custom/enterprise-model"
    monkeypatch.setattr(
        embedding_service,
        "_embed_texts",
        lambda _model, texts, **_kwargs: [[1.0, 0.0] for _ in texts],
    )
    app = create_embedding_app(
        default_model=configured_model,
        allowed_models={configured_model},
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings",
            json={"model": "local/nomic-embed-text-v1.5", "input": "hello"},
        )

    assert response.status_code == 400
    assert "Unsupported model" in response.json()["detail"]


def test_extension_model_rejects_non_storage_dimensions(monkeypatch) -> None:
    configured_model = "custom/enterprise-model"
    monkeypatch.setattr(
        embedding_service,
        "_embed_texts",
        lambda _model, texts, **_kwargs: [[1.0] * 512 for _ in texts],
    )
    app = create_embedding_app(
        default_model=configured_model,
        allowed_models={configured_model},
        fixed_dimensions={configured_model: 512},
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings",
            json={"model": configured_model, "input": "中文", "dimensions": 384},
        )

    assert response.status_code == 400
    assert "fixed 512-dimension" in response.json()["detail"]


def test_extension_model_rejects_wrong_encoder_output_dimensions(monkeypatch) -> None:
    configured_model = "custom/enterprise-model"
    monkeypatch.setattr(embedding_service, "_ACTIVE_MODEL", None)
    app = create_embedding_app(
        allowed_models={configured_model},
        model_encoders={configured_model: lambda _texts: [[1.0] * 384]},
        fixed_dimensions={configured_model: 512},
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings",
            json={"model": configured_model, "input": "中文"},
        )

    assert response.status_code == 500
    assert "returned 384 dimensions; expected 512" in response.json()["detail"]


def test_default_local_service_rejects_multilingual_e5(monkeypatch) -> None:
    monkeypatch.setattr(
        embedding_service,
        "_embed_texts",
        lambda _model, texts, **_kwargs: [[1.0, 0.0] for _ in texts],
    )

    with TestClient(create_embedding_app()) as client:
        response = client.post(
            "/v1/embeddings",
            json={"model": "local/multilingual-e5-small", "input": "中文"},
        )

    assert response.status_code == 400


def test_extension_encoder_runs_through_embedding_service(monkeypatch) -> None:
    configured_model = "custom/enterprise-model"
    calls: list[list[str]] = []
    monkeypatch.setattr(embedding_service, "_ACTIVE_MODEL", None)

    def encode(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return [[1.0, 0.0] for _ in texts]

    app = create_embedding_app(
        allowed_models={configured_model},
        model_encoders={configured_model: encode},
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings",
            json={"model": configured_model, "input": ["中文", "English"]},
        )

    assert response.status_code == 200
    assert calls == [["中文", "English"]]
    assert [row["index"] for row in response.json()["data"]] == [0, 1]


@pytest.mark.parametrize(
    "workload,published",
    [
        ("shared", {"interactive": 16, "bulk": 34}),
        ("query", {"interactive": 1}),
        ("search", {"interactive": 1}),
    ],
)
def test_health_advertises_workload_owned_batch_sizes(monkeypatch, workload, published):
    monkeypatch.setenv("REFLEXIO_RERANK_ENABLED", "false")
    app = create_embedding_app(
        workload=workload,
        preferred_embedding_batch_sizes={"interactive": 16, "bulk": 34},
    )
    with TestClient(app) as client:
        response = client.get("/health")
    response.raise_for_status()
    assert response.json()["preferred_embedding_batch_sizes"] == published


def test_default_health_omits_unavailable_batch_guidance(monkeypatch):
    monkeypatch.setenv("REFLEXIO_RERANK_ENABLED", "false")
    with TestClient(create_embedding_app()) as client:
        response = client.get("/health")
    response.raise_for_status()
    assert "preferred_embedding_batch_sizes" not in response.json()


@pytest.mark.parametrize(
    "workload,purpose,priority,expected",
    [
        ("shared", "document", "bulk", "34"),
        ("shared", "document", "interactive", "16"),
        ("shared", "query", "bulk", "16"),
        ("query", "query", "bulk", "1"),
    ],
)
def test_successful_embedding_advertises_receiver_size_for_actual_priority(
    monkeypatch, workload, purpose, priority, expected
):
    from reflexio.embedding_requests import PREFERRED_EMBEDDING_BATCH_SIZE_HEADER

    monkeypatch.setenv("REFLEXIO_RERANK_ENABLED", "false")
    model = "custom/fixture"
    app = create_embedding_app(
        allowed_models={model},
        model_encoders={model: lambda texts: [[1.0] for _ in texts]},
        workload=workload,
        preferred_embedding_batch_sizes={"bulk": 34, "interactive": 16},
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings",
            json={
                "model": model,
                "input": ["text"],
                "purpose": purpose,
                "priority": priority,
            },
        )
        response.raise_for_status()
        assert response.headers[PREFERRED_EMBEDDING_BATCH_SIZE_HEADER] == expected
        invalid = client.post(
            "/v1/embeddings",
            json={"model": "bad", "input": ["text"], "purpose": purpose},
        )
        assert invalid.status_code == 400
        assert PREFERRED_EMBEDDING_BATCH_SIZE_HEADER not in invalid.headers


def test_colocated_daemon_advertises_its_existing_model_turn(monkeypatch):
    from reflexio.embedding_requests import PREFERRED_EMBEDDING_BATCH_SIZE_HEADER

    monkeypatch.setenv("REFLEXIO_RERANK_ENABLED", "false")
    monkeypatch.setenv("REFLEXIO_EMBED_BATCH_SIZE", "4")
    monkeypatch.setattr(
        embedding_service.LocalEmbedder,
        "embed",
        lambda _self, texts: [[1.0] for _ in texts],
    )
    model = embedding_service.MINILM_MODEL
    with TestClient(create_embedding_app(default_model=model)) as client:
        health = client.get("/health")
        response = client.post(
            "/v1/embeddings", json={"model": model, "input": ["one", "two"]}
        )

    health.raise_for_status()
    response.raise_for_status()
    assert health.json()["preferred_embedding_batch_sizes"] == {
        "bulk": 4,
        "interactive": 4,
    }
    assert response.headers[PREFERRED_EMBEDDING_BATCH_SIZE_HEADER] == "4"


def test_colocated_opaque_encoder_leaves_batch_guidance_unset(monkeypatch):
    monkeypatch.setenv("REFLEXIO_RERANK_ENABLED", "false")
    model = embedding_service.MINILM_MODEL

    class OpaqueEncoder:
        def __len__(self):
            return 0

        def __call__(self, texts):
            return [[1.0] for _ in texts]

    app = create_embedding_app(
        default_model=model, model_encoders={model: OpaqueEncoder()}
    )
    with TestClient(app) as client:
        response = client.get("/health")
    response.raise_for_status()
    assert "preferred_embedding_batch_sizes" not in response.json()
