"""The completed rollout is standard execution, not a deployment-mode choice."""

import json

import litellm
import pytest

from reflexio.models.config_schema import UserPlaybookExtractorConfig
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.services.durable_learning.window_executor import WindowExecutor
from tests.server.services.test_durable_window_pipeline import payload
from tests.server.services.test_durable_window_pipeline import pipeline as pipeline


def _rejected_or_empty_window(params, kind, *, input_tokens):
    message = {"role": "assistant", "content": "false"}
    finish_reason = "stop"
    if kind == "playbook":
        names = {tool["function"]["name"] for tool in params.get("tools", [])}
        name = "finish_batch"
        arguments = {"status": "complete", "reason": "No supported changes."}
        if "return_procedural_batch" in names:
            arguments = {
                "calls": [{"id": "finish", "name": name, "arguments": arguments}]
            }
            name = "return_procedural_batch"
        assert name in names
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "terminal-noop",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        }
        finish_reason = "tool_calls"
    return litellm.ModelResponse(
        model=params["model"],
        choices=[{"message": message, "finish_reason": finish_reason}],
        usage={
            "prompt_tokens": input_tokens,
            "completion_tokens": 1,
            "total_tokens": input_tokens + 1,
        },
    )


@pytest.mark.parametrize("mode", ["platform", "self_host"])
@pytest.mark.parametrize("kind", ["profile", "playbook"])
@pytest.mark.parametrize("obsolete_value", [None, "false", "true"])
def test_new_text_uses_saved_protocol_regardless_of_obsolete_rollout_assignment(
    pipeline, monkeypatch, mode, kind, obsolete_value
):
    engine, _, http = pipeline
    monkeypatch.setenv("DEPLOYMENT_MODE", mode)
    monkeypatch.setenv(
        "REFLEXIO_GOVERNANCE_REF_SECRET", "isolated-standard-admission-" + "x" * 40
    )
    monkeypatch.setenv("MOCK_LLM_RESPONSE", "false")
    if obsolete_value is None:
        monkeypatch.delenv("REFLEXIO_EXTRACTION_OVERFLOW_ENABLED", raising=False)
    else:
        monkeypatch.setenv("REFLEXIO_EXTRACTION_OVERFLOW_ENABLED", obsolete_value)
    if kind == "playbook":
        configurator = engine.request_context.configurator
        configurator.set_config(
            configurator.get_config().model_copy(
                update={
                    "profile_extractor_config": None,
                    "user_playbook_extractor_config": UserPlaybookExtractorConfig(
                        extraction_definition_prompt="Learn recurring practices"
                    ),
                }
            )
        )
    calls = []

    def respond(_client, params, _timeout):
        calls.append(params)
        return _rejected_or_empty_window(params, kind, input_tokens=100)

    monkeypatch.setattr(LiteLLMClient, "_completion_with_hard_timeout", respond)
    assert http.post("/api/publish_interaction", json=payload("standard-text")).json()[
        "success"
    ]
    storage = engine.get_storage()
    user, token = storage.claim_extraction("standard-admission", 300)
    window = storage.prepare_extraction(user, token)
    assert window.kind == kind
    WindowExecutor(
        engine.request_context,
        LiteLLMClient(
            LiteLLMConfig(model="gpt-4o", max_tokens=8192, fallback_models=[])
        ),
    ).execute(window, token)
    parent = storage.get_agent_run(f"window:{window.window_id}")
    assert parent is not None
    manifest = parent.generation_request_snapshot["overflow"]
    assert manifest["version"] == 1
    if kind == "playbook":
        assert manifest["checkpoint"]["procedural_playbook_v1"]["output"] is not None
    else:
        assert manifest["checkpoint"]["stage"] == "gated_false"
    assert len(manifest["attempts"]) == len(calls) == 1
    assert storage.extraction_status("u", "standard-text") == {
        "status": "done",
        "reason": "covered",
    }
    assert storage.count_all_profiles() == 0
    assert not storage.get_user_playbooks(user_id="u")


@pytest.mark.parametrize("kind", ["profile", "playbook"])
@pytest.mark.parametrize("model", ["local-cli/codex", "openclaw/default"])
def test_opaque_cli_provider_retains_its_existing_extraction_adapter(
    pipeline, monkeypatch, kind, model
):
    from reflexio.lib._base import create_generation_litellm_client
    from reflexio.models.config_schema import LLMConfig

    if model.startswith("local-cli/"):
        monkeypatch.setenv("REFLEXIO_NATIVE_CLI_MODEL", model)
    engine, _, http = pipeline
    monkeypatch.setenv("MOCK_LLM_RESPONSE", "false")
    monkeypatch.setenv("REFLEXIO_EXTRACTION_OVERFLOW_ENABLED", "true")
    configurator = engine.request_context.configurator
    updates: dict[str, object] = {
        "llm_config": LLMConfig(
            generation_model_name=model, should_run_model_name=model
        )
    }
    if kind == "playbook":
        updates.update(
            profile_extractor_config=None,
            user_playbook_extractor_config=UserPlaybookExtractorConfig(
                extraction_definition_prompt="Learn recurring practices"
            ),
        )
    configurator.set_config(configurator.get_config().model_copy(update=updates))
    calls = []

    def respond(_client, params, _timeout):
        calls.append(params)
        return _rejected_or_empty_window(params, kind, input_tokens=0)

    monkeypatch.setattr(LiteLLMClient, "_completion_with_hard_timeout", respond)
    assert http.post(
        "/api/publish_interaction", json=payload("cli-compatibility")
    ).json()["success"]
    storage = engine.get_storage()
    user, token = storage.claim_extraction("cli-compatibility", 300)
    window = storage.prepare_extraction(user, token)
    assert window is not None and window.kind == kind
    client = create_generation_litellm_client(engine.request_context)
    assert client.get_model() == model
    WindowExecutor(engine.request_context, client).execute(window, token)
    assert len(calls) == 1 and calls[0]["model"] == model
    parent = storage.get_agent_run(f"window:{window.window_id}")
    if kind == "playbook":
        assert parent is not None
        saved = parent.generation_request_snapshot["overflow"]["checkpoint"]
        assert saved["procedural_playbook_v1"]["adapter"] == "inline"
    else:
        assert parent is None or "overflow" not in parent.generation_request_snapshot
    assert storage.extraction_status("u", "cli-compatibility") == {
        "status": "done",
        "reason": "covered",
    }
    assert storage.count_all_profiles() == 0
    assert not storage.get_user_playbooks(user_id="u")


@pytest.mark.parametrize(
    "provider,model",
    [
        ("xai", "xai/grok-4.3"),
        ("moonshot", "moonshot/moonshot-v1-8k"),
        ("zai", "zai/glm-5.2"),
    ],
)
def test_native_only_provider_keeps_existing_adapter_without_agent_role(
    pipeline, monkeypatch, provider, model
):
    from reflexio.lib._base import create_generation_litellm_client
    from reflexio.models.config_schema import APIKeyConfig, LLMConfig
    from reflexio.server.llm.model_defaults import provider_env_vars

    engine, _, http = pipeline
    monkeypatch.setenv("MOCK_LLM_RESPONSE", "false")
    for name in provider_env_vars():
        monkeypatch.delenv(name, raising=False)
    configurator = engine.request_context.configurator
    configurator.set_config(
        configurator.get_config().model_copy(
            update={
                "api_key_config": APIKeyConfig.model_validate(
                    {provider: {"api_key": "synthetic-native-provider-key"}}
                ),
                "llm_config": LLMConfig(
                    generation_model_name=model,
                    should_run_model_name=model,
                    generation_max_output_tokens=256,
                ),
            }
        )
    )
    # This synthetic adapter-selection test does not qualify a provider's live
    # model catalog. Supply the selected fixture model's capacity while keeping
    # the real reservation and input-budget checks in the execution path.
    real_model_info = litellm.get_model_info

    def fixture_model_info(name, *args, **kwargs):
        if name == model:
            return {"max_input_tokens": 16384, "max_output_tokens": 256}
        return real_model_info(name, *args, **kwargs)

    monkeypatch.setattr(litellm, "get_model_info", fixture_model_info)
    calls = []

    def respond(_client, params, _timeout):
        calls.append(params)
        return litellm.ModelResponse(
            model=params["model"],
            choices=[
                {
                    "message": {"role": "assistant", "content": "false"},
                    "finish_reason": "stop",
                }
            ],
            usage={"prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101},
        )

    monkeypatch.setattr(LiteLLMClient, "_completion_with_hard_timeout", respond)
    assert http.post(
        "/api/publish_interaction", json=payload("native-only-gate")
    ).json()["success"]
    storage = engine.get_storage()
    user, token = storage.claim_extraction("native-only-gate", 300)
    window = storage.prepare_extraction(user, token)
    assert window is not None
    WindowExecutor(
        engine.request_context, create_generation_litellm_client(engine.request_context)
    ).execute(window, token)
    assert len(calls) == 1 and calls[0]["model"] == model
    assert calls[0]["max_tokens"] == 256
    parent = storage.get_agent_run(f"window:{window.window_id}")
    assert parent is None or "overflow" not in parent.generation_request_snapshot
    assert storage.extraction_status("u", "native-only-gate") == {
        "status": "done",
        "reason": "covered",
    }
