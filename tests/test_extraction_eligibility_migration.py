"""Legacy extraction eligibility keeps evidence needed by existing windows."""

import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from reflexio.config_migration import (
    StoredConfigurationError,
    retire_extraction_eligibility_switch,
)


@pytest.mark.parametrize("skip", [False, True, "false", "true"])
@pytest.mark.parametrize("model", [None, "", "off", "openai/example"])
def test_projection_preserves_the_effective_legacy_policy(skip, model):
    payload = {
        "skip_should_run_check": skip,
        "llm_config": {"should_run_model_name": model, "extension": {"keep": 5}},
    }
    original = deepcopy(payload)
    current, historical_override = retire_extraction_eligibility_switch(payload)
    disabled = skip in (True, "true")
    assert "skip_should_run_check" not in current
    assert current["llm_config"]["should_run_model_name"] == (
        False if disabled else model
    )
    assert historical_override == ((model or None) if disabled else None)
    assert current["llm_config"]["extension"] == {"keep": 5}
    assert payload == original
    assert retire_extraction_eligibility_switch(current) == (current, None)


def test_absent_llm_policy_remains_sparse_until_bypass_is_explicit():
    assert retire_extraction_eligibility_switch({"skip_should_run_check": False}) == (
        {},
        None,
    )
    assert retire_extraction_eligibility_switch({"skip_should_run_check": True}) == (
        {"llm_config": {"should_run_model_name": False}},
        None,
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"skip_should_run_check": "invalid"},
        {"skip_should_run_check": True, "llm_config": []},
        {"skip_should_run_check": True, "llm_config": {"should_run_model_name": False}},
        {"skip_should_run_check": False, "llm_config": {"should_run_model_name": 0}},
    ],
)
def test_invalid_historical_policy_never_becomes_current(payload):
    with pytest.raises(
        StoredConfigurationError, match="Invalid historical eligibility"
    ):
        retire_extraction_eligibility_switch(payload)


def test_historical_gateway_model_has_precedence_over_ignored_model_override():
    payload = {
        "skip_should_run_check": True,
        "api_key_config": {
            "custom_endpoint": {
                "api_base": "https://example.invalid/v1",
                "model": "openai/gateway",
                "api_key": "fixture",
            }
        },
        "llm_config": {"should_run_model_name": "openai/ignored"},
    }
    current, historical_override = retire_extraction_eligibility_switch(payload)
    assert current["llm_config"]["should_run_model_name"] is False
    assert historical_override == "openai/gateway"
    payload["llm_config"]["should_run_model_name"] = False
    with pytest.raises(
        StoredConfigurationError, match="Invalid historical eligibility model"
    ):
        retire_extraction_eligibility_switch(payload)


@pytest.mark.parametrize(
    ("selector", "disabled"),
    [(False, True), (None, False), ("off", False), ("openai/example", False)],
)
def test_current_policy_has_one_selector(selector, disabled):
    from reflexio.models.config_schema import Config

    config = Config.model_validate_json(
        json.dumps(
            {"storage_config": None, "llm_config": {"should_run_model_name": selector}}
        )
    )
    assert config.llm_config is not None
    assert type(config.llm_config.should_run_model_name) is type(selector)
    assert config.llm_config.should_run_model_name == selector
    assert config.extraction_eligibility_disabled is disabled
    assert "skip_should_run_check" not in config.model_dump()


@pytest.mark.parametrize("selector", [True, 0, 0.0, 1, {}])
def test_runtime_rejects_noncanonical_selectors(selector):
    from reflexio.models.config_schema import Config

    with pytest.raises(ValidationError, match="Expected a model name"):
        Config.model_validate(
            {"storage_config": None, "llm_config": {"should_run_model_name": selector}}
        )


def test_legacy_key_requires_preparation(tmp_path):
    from reflexio.config_file import LocalConfigFile

    file_path = tmp_path / "config.json"
    raw = json.dumps(
        {
            "_reflexio_config_file": {"version": 17},
            "storage_config": {"type": "sqlite"},
            "llm_config": {
                "generation_model_name": "openai/gpt-4o",
                "should_run_model_name": "openai/gpt-4.1-mini",
            },
            "skip_should_run_check": True,
        }
    )
    file_path.write_text(raw)
    config_file = LocalConfigFile(file_path)
    with pytest.raises(StoredConfigurationError, match="requires generation18"):
        config_file.read_config()
    with pytest.raises(ValidationError, match="skip_should_run_check"):
        from reflexio.models.config_schema import Config

        Config.model_validate(json.loads(raw))

    assert config_file.prepare()
    config = config_file.read_config()
    assert config.extraction_eligibility_disabled
    assert config.llm_config is not None
    assert config.llm_config.generation_model_name == "openai/gpt-4o"
    assert config._legacy_eligibility_model == "openai/gpt-4.1-mini"
    assert "_legacy_eligibility_model" not in config.model_dump()
    assert "legacy_eligibility_model" not in config_file.read_document()
    assert not config_file.prepare()
    config_file.publish_document(config.model_dump_json())
    assert config_file.read_config()._legacy_eligibility_model == "openai/gpt-4.1-mini"
    assert [
        path.read_text()
        for path in (tmp_path / ".config-migrations" / "config.json").glob("*.json")
    ] == [raw]


def test_explicit_offline_conversion_keeps_older_model_evidence(tmp_path):
    from reflexio.cli.config_upgrade import convert_config_file
    from reflexio.config_file import LocalConfigFile

    original = tmp_path / "original.json"
    converted = tmp_path / "converted.json"
    copy_path = tmp_path / "copy.json"
    raw = json.dumps(
        {
            "_reflexio_config_file": {"version": 17},
            "storage_config": {"type": "sqlite"},
            "profile_stride_size": 8,
            "llm_config": {"should_run_model_name": "openai/example"},
            "skip_should_run_check": True,
        }
    )
    original.write_text(raw)
    historical = LocalConfigFile(original).read_document_for_conversion()
    assert historical["llm_config"]["should_run_model_name"] == "openai/example"
    convert_config_file(original, converted)
    convert_config_file(converted, copy_path)
    assert original.read_text() == raw
    for file_path in (converted, copy_path):
        config = LocalConfigFile(file_path).read_config()
        assert config.extraction_eligibility_disabled
        assert config._legacy_eligibility_model == "openai/example"


@pytest.mark.parametrize("skip", [True, False])
def test_document_conversion_handles_legacy_bypass_without_a_custom_route(skip):
    from reflexio.config_migration import canonicalize_config_document
    from reflexio.models.config_schema import validate_stored_config

    data = {"storage_config": None, "skip_should_run_check": skip}
    current = canonicalize_config_document(data)
    assert "skip_should_run_check" not in current
    assert validate_stored_config(current).extraction_eligibility_disabled is skip


def test_raw_edit_cannot_promote_a_disabled_value_from_an_old_file(tmp_path):
    from reflexio.config_file import LocalConfigFile

    path = tmp_path / "config.json"
    raw = json.dumps(
        {
            "_reflexio_config_file": {"version": 17},
            "storage_config": {"type": "sqlite"},
            "llm_config": {"should_run_model_name": False},
        }
    )
    path.write_text(raw)

    def edit(_data):
        pytest.fail("Unprepared file reached the storage edit callback")

    with pytest.raises(StoredConfigurationError, match="requires generation18"):
        LocalConfigFile(path).edit_document(edit)
    assert path.read_text() == raw


def test_generation_17_replacement_keeps_original_and_storage_edit_requires_preparation(
    tmp_path,
):
    from reflexio.config_file import LocalConfigFile

    path = tmp_path / "config.json"
    original = '{"_reflexio_config_file":{"version":17},"storage_config":null}'
    path.write_text(original)
    owner = LocalConfigFile(path)

    with pytest.raises(StoredConfigurationError, match="generation18"):
        owner.edit_document(lambda _data: pytest.fail("old file reached the editor"))
    assert path.read_text() == original
    assert not (tmp_path / ".config-migrations").exists()

    assert owner.publish_document('{"storage_config":null,"profile_window_size":23}')
    assert owner.read_document()["profile_window_size"] == 23
    assert [
        p.read_text()
        for p in (tmp_path / ".config-migrations/config.json").glob("*.json")
    ] == [original]
