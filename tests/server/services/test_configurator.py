from pathlib import Path

import pytest

from reflexio.config_file import LocalConfigFile
from reflexio.models.config_schema import (
    Config,
    LLMConfig,
    ProfileExtractorConfig,
    StorageConfigSQLite,
)
from reflexio.server.services.configurator.configurator import DefaultConfigurator


@pytest.fixture
def temp_dir(tmp_path):
    return str(tmp_path)


@pytest.fixture
def test_org_id():
    return "test_org"


@pytest.fixture
def configurator(temp_dir, test_org_id):
    return DefaultConfigurator(org_id=test_org_id, base_dir=temp_dir)


def test_init_creates_config_file(temp_dir, test_org_id):
    # Test that initialization creates config file if it doesn't exist
    _config = DefaultConfigurator(org_id=test_org_id, base_dir=temp_dir)
    config_file = Path(temp_dir) / "configs" / f"config_{test_org_id}.json"

    assert config_file.exists()
    loaded_config = Config.model_validate(LocalConfigFile(config_file).read_document())
    assert isinstance(loaded_config.storage_config, StorageConfigSQLite)
    assert loaded_config.profile_extractor_config is not None
    assert loaded_config.profile_extractor_config.extraction_definition_prompt
    assert loaded_config.user_playbook_extractor_config is not None
    assert loaded_config.user_playbook_extractor_config.extraction_definition_prompt


def test_get_config_with_default(configurator):
    # Test getting non-existent config returns default value
    config = configurator.get_config()
    # Since get_config() returns the full Config object, we can check if a field exists
    # or has a default value by accessing it directly
    assert hasattr(config, "storage_config")
    assert isinstance(config.storage_config, StorageConfigSQLite)


def test_set_and_get_config_by_name(configurator):
    # Test setting and getting config values using set_config_by_name
    test_cases = [
        (
            "storage_config",
            StorageConfigSQLite(
                db_path="/tmp/test.db",  # noqa: S108
            ),
        ),
        (
            "profile_extractor_config",
            ProfileExtractorConfig(
                should_extract_profile_prompt_override="test",
                context_prompt="test",
                extraction_definition_prompt="test",
                tagging_definition_prompt="test",
            ),
        ),
    ]

    for key, value in test_cases:
        configurator.set_config_by_name(key, value)
        config = configurator.get_config()
        assert getattr(config, key) == value


def test_config_persistence(temp_dir, test_org_id):
    # Test that config values persist after recreating the configurator
    config1 = DefaultConfigurator(org_id=test_org_id, base_dir=temp_dir)
    new_config = Config(
        storage_config=StorageConfigSQLite(
            db_path="/tmp/test.db",  # noqa: S108
        ),
        profile_extractor_config=None,
    )
    config1.set_config(new_config)

    # Create new instance to read from the same file
    config2 = DefaultConfigurator(org_id=test_org_id, base_dir=temp_dir)
    assert isinstance(config2.config.storage_config, StorageConfigSQLite)
    assert config2.config.storage_config.db_path == "/tmp/test.db"  # noqa: S108


def test_llm_config_persists_pre_retrieval_model_name(temp_dir, test_org_id):
    configurator = DefaultConfigurator(org_id=test_org_id, base_dir=temp_dir)
    new_config = Config(
        storage_config=StorageConfigSQLite(db_path="/tmp/test.db"),  # noqa: S108
        llm_config=LLMConfig(pre_retrieval_model_name="gpt-5.4-nano"),
    )

    configurator.set_config(new_config)

    reloaded = DefaultConfigurator(org_id=test_org_id, base_dir=temp_dir)
    assert reloaded.config.llm_config is not None
    assert reloaded.config.llm_config.pre_retrieval_model_name == "gpt-5.4-nano"


if __name__ == "__main__":
    pytest.main(["-v", __file__, "-k", "test_init_creates_config_file"])


def test_manual_window_round_trip_does_not_acquire_automatic_stride_gate(
    configurator, temp_dir, test_org_id
):
    from reflexio.server.services.extractor_interaction_utils import (
        get_extractor_window_params,
    )

    config = configurator.get_config()
    profile = config.profile_extractor_config
    assert profile is not None
    # Manual-only selects zero cadence; no dormant automatic value is hidden.
    configurator.set_config(
        configurator.prepare_config_patch(
            {"profile_window_size": 2, "profile_stride_size": 0}
        )
    )
    reloaded = DefaultConfigurator(org_id=test_org_id, base_dir=temp_dir).get_config()
    window = get_extractor_window_params(reloaded, "profile")
    assert window == (2, 0)
    assert reloaded.profile_extractor_config is not None
    assert reloaded.profile_stride_size == 0
    with pytest.raises(ValueError, match="stride_size must be <= window_size"):
        window.require_automatic()


def test_omitting_the_selector_does_not_resume_eligibility(configurator):
    configurator.set_config(
        configurator.get_config().model_copy(
            update={
                "llm_config": LLMConfig(
                    should_run_model_name=False,
                    evaluation_model_name="openai/evaluator",
                )
            }
        )
    )

    candidate = configurator.prepare_config_patch(
        {"llm_config": {"generation_model_name": "openai/generation"}}
    )
    assert candidate.extraction_eligibility_disabled
    assert candidate.llm_config.evaluation_model_name == "openai/evaluator"
    assert candidate.llm_config.generation_model_name == "openai/generation"
    configurator.set_config(candidate)
    assert configurator.config_storage.load_config().extraction_eligibility_disabled
    assert not configurator.prepare_config_patch(
        {"llm_config": {"should_run_model_name": None}}
    ).extraction_eligibility_disabled
    cleared = configurator.prepare_config_patch({"llm_config": None})
    assert cleared.extraction_eligibility_disabled
    assert cleared.llm_config.evaluation_model_name is None
    assert cleared.llm_config.generation_model_name is None
    full = configurator.normalize_config_payload({"storage_config": None})
    assert full["llm_config"] == {
        "should_run_model_name": False,
        "evaluation_model_name": None,
    }
    assert configurator.normalize_config_payload(full) == full

    preserved = configurator.normalize_config_payload(
        {"llm_config": LLMConfig(generation_model_name="openai/edited")}
    )
    assert preserved["llm_config"]["should_run_model_name"] is False
    assert preserved["llm_config"]["generation_model_name"] == "openai/edited"
    assert preserved["llm_config"]["evaluation_model_name"] == "openai/evaluator"
    reset = configurator.normalize_config_payload(
        {
            "llm_config": LLMConfig(
                should_run_model_name=None, evaluation_model_name=None
            )
        }
    )
    assert reset["llm_config"]["should_run_model_name"] is None
    assert reset["llm_config"]["evaluation_model_name"] is None
