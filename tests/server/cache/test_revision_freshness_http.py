"""Real config-file and HTTP-route refresh under uncertain revision probes."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reflexio.client import ReflexioClient
from reflexio.models.config_schema import Config, LLMConfig, StorageConfigSQLite
from reflexio.server.auth import default_get_org_id
from reflexio.server.cache import reflexio_cache as cache
from reflexio.server.routes.config import router
from reflexio.server.services.configurator.configurator import DefaultConfigurator
from reflexio.server.services.configurator.local_file_config_storage import (
    LocalFileConfigStorage,
)

pytestmark = pytest.mark.integration


def test_http_config_reload_is_fresh_or_fails_without_replacing_originals(
    tmp_path, monkeypatch
):
    org = "cache-http-org"
    storage = LocalFileConfigStorage(org, base_dir=str(tmp_path))
    storage.save_config(Config(storage_config=None, enable_document_expansion=False))
    monkeypatch.setattr(
        DefaultConfigurator, "_select_config_storage", lambda *_: storage
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[default_get_org_id] = lambda: org
    cache.clear_reflexio_cache()
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            first = client.get("/api/get_config")
            assert first.status_code == 200
            assert first.json()["enable_document_expansion"] is False
            assert cache.get_cache_stats()["current_size"] == 1
            storage.save_config(
                Config(storage_config=None, enable_document_expansion=True)
            )
            original = Path(storage.config_file).read_bytes()

            def fail_probe():
                raise OSError("synthetic metadata unavailable")

            with monkeypatch.context() as patch:
                patch.setattr(storage, "get_version", fail_probe)
                changed = client.get("/api/get_config")
                assert changed.status_code == 200
                assert changed.json()["enable_document_expansion"] is True
                assert cache.get_cache_stats()["current_size"] == 0
            recovered = client.get("/api/get_config")
            assert recovered.status_code == 200
            assert recovered.json()["enable_document_expansion"] is True
            assert cache.get_cache_stats()["current_size"] == 1

            def fail_load():
                raise OSError("synthetic config unavailable")

            with monkeypatch.context() as patch:
                patch.setattr(storage, "get_version", fail_probe)
                patch.setattr(storage, "load_config", fail_load)
                refused = client.get("/api/get_config")
                assert refused.status_code == 500
                assert cache.get_cache_stats()["current_size"] == 0
                assert Path(storage.config_file).read_bytes() == original
            final = client.get("/api/get_config")
            assert final.status_code == 200
            assert final.json()["enable_document_expansion"] is True
    finally:
        cache.clear_reflexio_cache()


def test_legacy_http_settings_roundtrip_keeps_and_can_restore_a_dormant_model(
    tmp_path, monkeypatch
):
    org = "legacy-eligibility-http"
    storage = LocalFileConfigStorage(org, base_dir=str(tmp_path))
    storage.save_config(
        Config(
            storage_config=StorageConfigSQLite(db_path=str(tmp_path / "data.sqlite")),
            llm_config=LLMConfig(
                should_run_model_name="openai/original",
                generation_model_name="openai/generator",
            ),
        )
    )
    monkeypatch.setattr(
        DefaultConfigurator, "_select_config_storage", lambda *_: storage
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[default_get_org_id] = lambda: org
    cache.clear_reflexio_cache()
    v2 = {"Reflexio-Config-Format": "eligibility-selector"}
    try:
        with TestClient(app) as client:
            settings = client.get("/api/get_config").json()
            assert settings["skip_should_run_check"] is False
            settings["skip_should_run_check"] = True
            settings["llm_config"]["should_run_model_name"] = "openai/changed"
            response = client.post("/api/set_config", json=settings)
            assert response.status_code == 200 and response.json()["success"], (
                response.text
            )
            legacy = client.get("/api/get_config").json()
            assert legacy["skip_should_run_check"] is True
            assert legacy["llm_config"]["should_run_model_name"] == "openai/changed"
            current = client.get("/api/get_config", headers=v2).json()
            assert "skip_should_run_check" not in current
            assert current["llm_config"]["should_run_model_name"] is False

            patch = client.post(
                "/api/update_config", json={"skip_should_run_check": False}
            )
            assert patch.status_code == 200 and patch.json()["success"], patch.text
            restored = client.get("/api/get_config", headers=v2).json()["llm_config"]
            assert restored["should_run_model_name"] == "openai/changed"
            assert restored["generation_model_name"] == "openai/generator"

            rejected = client.post(
                "/api/update_config", json={"skip_should_run_check": True}, headers=v2
            )
            assert rejected.status_code == 422

            path = Path(storage.config_file)
            before = path.stat().st_mtime_ns, path.read_bytes()
            noop = client.post(
                "/api/update_config", json={"skip_should_run_check": False}
            )
            assert noop.json() == {"success": True, "msg": "Configuration unchanged"}
            assert (path.stat().st_mtime_ns, path.read_bytes()) == before
    finally:
        cache.clear_reflexio_cache()


@pytest.mark.parametrize(
    "legacy_writer", [False, True], ids=["upgraded-writer", "legacy-writer"]
)
def test_sdk_save_after_upgrade_preserves_the_current_dormant_model(
    tmp_path, monkeypatch, legacy_writer
):
    org = "eligibility-format-upgrade"
    storage = LocalFileConfigStorage(org, base_dir=str(tmp_path))
    storage.save_config(
        Config(
            storage_config=StorageConfigSQLite(db_path=str(tmp_path / "data.sqlite"))
        )
    )
    monkeypatch.setattr(
        DefaultConfigurator, "_select_config_storage", lambda *_: storage
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[default_get_org_id] = lambda: org
    cache.clear_reflexio_cache()
    try:
        with TestClient(app) as server:
            sdk = ReflexioClient(api_key="test", url_endpoint=str(server.base_url))
            legacy_read = True

            def request(method, url, **kwargs):
                headers = kwargs.get("headers", {})
                if legacy_read and method == "GET":
                    # Emulate a predecessor that ignores format negotiation.
                    kwargs["headers"] = {
                        key: value
                        for key, value in headers.items()
                        if key.lower() != "reflexio-config-format"
                    }
                if legacy_writer and method == "POST":
                    # The predecessor can receive this save after the probe
                    # already reached the current server. It cannot decode
                    # a boolean selector or a missing bypass on a full save.
                    payload = kwargs["json"]
                    assert payload["skip_should_run_check"] is True
                    assert isinstance(
                        payload["llm_config"]["should_run_model_name"], str
                    )
                kwargs.pop("timeout", None)
                return server.request(method, url, **kwargs)

            monkeypatch.setattr(sdk.session, "request", request)
            assert server.post(
                "/api/update_config",
                json={
                    "skip_should_run_check": True,
                    "llm_config": {"should_run_model_name": "openai/before-upgrade"},
                },
            ).json()["success"]
            config = sdk.get_config()
            assert config.extraction_eligibility_disabled

            legacy_read = False
            assert server.post(
                "/api/update_config",
                json={
                    "skip_should_run_check": True,
                    "llm_config": {"should_run_model_name": "openai/after-upgrade"},
                },
            ).json()["success"]
            config.profile_window_size = 25
            assert sdk.set_config(config)["success"]

            saved = server.get("/api/get_config").json()
            assert saved["profile_window_size"] == 25
            assert saved["skip_should_run_check"] is True
            assert (
                saved["llm_config"]["should_run_model_name"] == "openai/after-upgrade"
            )
    finally:
        cache.clear_reflexio_cache()
