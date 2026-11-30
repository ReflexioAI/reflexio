"""Unit tests for ``ReflexioClient`` config round-tripping."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from reflexio.client import ConfigResponse, OfflineTunerConfigResponse, ReflexioClient
from reflexio.models.config_schema import Config, LLMConfig, StorageConfigSQLite


def _json_response(payload: dict) -> MagicMock:
    response = MagicMock()
    response.json.return_value = payload
    response.content = b"{}"
    response.headers = {"Content-Type": "application/json"}
    return response


@patch("reflexio.client.client.httpx.Client")
def test_client_get_config_accepts_unknown_overlay(mock_session_class) -> None:
    mock_session = MagicMock()
    mock_session_class.return_value = mock_session
    payload = Config(
        storage_config=StorageConfigSQLite(db_path="/tmp/test.db")
    ).model_dump()
    payload["x_extension_config"] = {
        "enabled": True,
        "version": "extension-v1",
    }
    mock_session.request.return_value = _json_response(payload)

    client = ReflexioClient(api_key="test_key", url_endpoint="http://localhost:8000")
    result = client.get_config()

    assert isinstance(result, ConfigResponse)
    assert result.storage_config == StorageConfigSQLite(db_path="/tmp/test.db")
    assert result.model_dump()["x_extension_config"] == payload["x_extension_config"]


@patch("reflexio.client.client.httpx.Client")
def test_current_sdk_reads_legacy_bypass_without_exposing_the_old_switch(mock_session):
    session = mock_session.return_value
    session.request.return_value = _json_response(
        {
            "storage_config": None,
            "llm_config": {"should_run_model_name": "openai/dormant"},
            "skip_should_run_check": True,
        }
    )
    config = ReflexioClient(
        api_key="test", url_endpoint="http://localhost"
    ).get_config()

    assert config.extraction_eligibility_disabled
    assert "skip_should_run_check" not in config.model_dump()
    assert (
        session.request.call_args.kwargs["headers"]["Reflexio-Config-Format"]
        == "eligibility-selector"
    )


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("rollback", [False, True], ids=["same-format", "rollback"])
@patch("reflexio.client.client.httpx.Client")
def test_get_edit_set_uses_the_pre_upgrade_server_format(mock_session, reset, rollback):
    session = mock_session.return_value
    predecessor = {
        "storage_config": None,
        "llm_config": {"should_run_model_name": "openai/dormant"},
        "skip_should_run_check": True,
    }
    current = {
        "storage_config": None,
        "llm_config": {"should_run_model_name": False},
    }
    session.request.side_effect = [
        _json_response(current if rollback else predecessor),
        _json_response(predecessor),
        _json_response({"success": True}),
    ]
    client = ReflexioClient(api_key="test", url_endpoint="http://localhost")
    config = client.get_config()
    config.profile_window_size = 25
    assert config.llm_config is not None
    if reset:
        config.llm_config.should_run_model_name = None

    assert client.set_config(config)["success"]
    request = session.request.call_args.kwargs
    assert "Reflexio-Config-Format" not in request["headers"]
    assert request["json"]["skip_should_run_check"] is not reset
    assert request["json"]["llm_config"]["should_run_model_name"] == (
        None if reset else "openai/dormant"
    )
    assert request["json"]["profile_window_size"] == 25


@pytest.mark.parametrize("selector_error", [False, True], ids=["unrelated", "selector"])
@patch("reflexio.client.client.httpx.Client")
def test_full_save_handles_mixed_server_formats_without_retrying_other_errors(
    mock_session, selector_error
):
    legacy = {
        "storage_config": None,
        "llm_config": {"should_run_model_name": "openai/dormant"},
        "skip_should_run_check": True,
    }
    current = {"storage_config": None, "llm_config": {"should_run_model_name": False}}
    bad_response = httpx.Response(
        422,
        request=httpx.Request("POST", "http://localhost/api/set_config"),
        json={
            "detail": [
                {
                    "type": "string_type",
                    "loc": [
                        "should_run_model_name" if selector_error else "other_field"
                    ],
                    "input": False,
                }
            ]
        },
    )
    session = mock_session.return_value
    session.request.side_effect = [
        _json_response(legacy),
        _json_response(current),
        bad_response,
        _json_response({"success": True}),
    ]
    client = ReflexioClient(api_key="test", url_endpoint="http://localhost")
    config = client.get_config()
    config.profile_window_size = 25

    if not selector_error:
        with pytest.raises(httpx.HTTPStatusError):
            client.set_config(config)
        assert session.request.call_count == 3
        return
    assert client.set_config(config)["success"]
    read, probe, rejected, successful = session.request.call_args_list
    assert [call.args[0] for call in (read, probe, rejected, successful)] == [
        "GET",
        "GET",
        "POST",
        "POST",
    ]
    assert rejected.kwargs["json"]["llm_config"]["should_run_model_name"] is False
    payload = successful.kwargs["json"]
    assert payload["skip_should_run_check"] is True
    assert payload["profile_window_size"] == 25
    assert payload["llm_config"]["should_run_model_name"] == "openai/dormant"


@pytest.mark.parametrize("kind", ["set_config", "update_config"])
@pytest.mark.parametrize("selector", [None, False, "openai/explicit"])
@patch("reflexio.client.client.httpx.Client")
def test_explicit_eligibility_writes_use_the_pre_upgrade_protocol(
    mock_session, kind, selector
):
    session = mock_session.return_value
    session.request.side_effect = [
        _json_response(
            {
                "storage_config": None,
                "llm_config": {"should_run_model_name": "openai/dormant"},
                "skip_should_run_check": True,
            }
        ),
        _json_response({"success": True}),
    ]
    client = ReflexioClient(api_key="test", url_endpoint="http://localhost")
    payload = {
        "storage_config": None,
        "llm_config": {"should_run_model_name": selector},
    }

    assert getattr(client, kind)(payload)["success"]
    probe, write = session.request.call_args_list
    assert probe.args[0] == "GET"
    assert write.args[0] == "POST"
    assert write.args[1].endswith(f"/api/{kind}")
    assert "Reflexio-Config-Format" not in write.kwargs["headers"]
    assert write.kwargs["json"]["skip_should_run_check"] is (selector is False)
    assert write.kwargs["json"]["llm_config"]["should_run_model_name"] == (
        "openai/dormant" if selector is False else selector
    )


@patch("reflexio.client.client.httpx.Client")
def test_explicit_legacy_update_transmits_both_values_without_a_probe(mock_session):
    session = mock_session.return_value
    session.request.return_value = _json_response({"success": True})
    client = ReflexioClient(api_key="test", url_endpoint="http://localhost")
    payload = {
        "skip_should_run_check": True,
        "llm_config": {"should_run_model_name": "openai/dormant"},
    }

    assert client.update_config(payload)["success"]

    session.request.assert_called_once()
    request = session.request.call_args
    assert request.args == ("POST", "http://localhost/api/update_config")
    assert request.kwargs["json"] == payload
    assert "Reflexio-Config-Format" not in request.kwargs["headers"]


@patch("reflexio.client.client.httpx.Client")
def test_raw_full_save_keeps_a_pre_upgrade_bypass_when_the_selector_is_omitted(
    mock_session,
):
    session = mock_session.return_value
    session.request.side_effect = [
        _json_response(
            {
                "storage_config": None,
                "llm_config": {"should_run_model_name": "openai/dormant"},
                "skip_should_run_check": True,
            }
        ),
        _json_response({"success": True}),
    ]
    client = ReflexioClient(api_key="test", url_endpoint="http://localhost")

    assert client.set_config({"storage_config": None, "profile_window_size": 26})[
        "success"
    ]
    payload = session.request.call_args.kwargs["json"]
    assert payload["skip_should_run_check"] is True
    assert payload["llm_config"] is None
    assert payload["profile_window_size"] == 26


@patch("reflexio.client.client.httpx.Client")
def test_client_get_config_types_offline_tuner_overlay(mock_session_class) -> None:
    mock_session = MagicMock()
    mock_session_class.return_value = mock_session
    payload = Config(
        storage_config=StorageConfigSQLite(db_path="/tmp/test.db")
    ).model_dump()
    payload["offline_tuner_config"] = {"enabled": False}
    mock_session.request.return_value = _json_response(payload)

    client = ReflexioClient(api_key="test_key", url_endpoint="http://localhost:8000")
    result = client.get_config()

    assert isinstance(result.offline_tuner_config, OfflineTunerConfigResponse)
    assert result.offline_tuner_config.enabled is False


@patch("reflexio.client.client.httpx.Client")
def test_client_set_config_does_not_send_response_overlay(mock_session_class) -> None:
    mock_session = MagicMock()
    mock_session_class.return_value = mock_session
    get_payload = Config(
        storage_config=StorageConfigSQLite(db_path="/tmp/test.db")
    ).model_dump()
    get_payload["x_extension_config"] = {
        "enabled": True,
        "version": "extension-v1",
    }
    get_payload["offline_tuner_config"] = {"enabled": False}
    mock_session.request.side_effect = [
        _json_response(get_payload),
        _json_response(get_payload),
        _json_response({"success": True, "msg": "Configuration set successfully"}),
    ]

    client = ReflexioClient(api_key="test_key", url_endpoint="http://localhost:8000")
    config = client.get_config()
    response = client.set_config(config)

    assert response == {"success": True, "msg": "Configuration set successfully"}
    assert mock_session.request.call_count == 3
    args, kwargs = mock_session.request.call_args
    assert args[0] == "POST"
    assert args[1].endswith("/api/set_config")
    assert "x_extension_config" not in kwargs["json"]
    assert "offline_tuner_config" not in kwargs["json"]


@pytest.mark.parametrize("shape", ["raw", "typed", "mixed", "copied"])
@pytest.mark.parametrize("explicit", [False, True])
@patch("reflexio.client.client.httpx.Client")
def test_set_config_distinguishes_model_resets_from_omission(
    mock_session_class, shape, explicit
):
    client = ReflexioClient(api_key="test_key", url_endpoint="http://localhost:8000")
    session = mock_session_class.return_value
    session.request.return_value = _json_response({"success": True})
    llm: dict[str, str | None] = {"generation_model_name": "openai/gpt-4o"}
    if explicit:
        llm["evaluation_model_name"] = None
        llm["should_run_model_name"] = None
    raw: dict[str, object] = {"storage_config": None, "llm_config": llm}

    if shape == "mixed":
        raw["llm_config"] = LLMConfig.model_validate(llm)
    if shape == "copied":
        copied = Config(storage_config=None).model_copy(update={"llm_config": llm})
        with pytest.warns(UserWarning, match="Pydantic serializer warnings"):
            client.set_config(copied)
    else:
        client.set_config(Config.model_validate(raw) if shape == "typed" else raw)

    sent = session.request.call_args.kwargs["json"]["llm_config"]
    assert ("evaluation_model_name" in sent) is explicit
    assert ("should_run_model_name" in sent) is explicit
    if explicit:
        assert sent["evaluation_model_name"] is None
        assert sent["should_run_model_name"] is None
