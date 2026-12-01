"""Tests for model_defaults module — auto-detection and resolution of LLM models."""

from __future__ import annotations

from typing import Any

import pytest

from reflexio.models.config_schema import (
    AnthropicConfig,
    OpenAIConfig,
)
from reflexio.server.llm.model_defaults import (
    _PROVIDER_DEFAULTS,
    GENERATION_CAPABLE_PROVIDERS,
    ModelRole,
    detect_available_providers,
    resolve_model_name,
    validate_llm_availability,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove all LLM API key env vars to isolate each test."""
    from reflexio.server.llm.providers import local_embedding_provider as local

    # Credential-detection cases use a host without local inference installed.
    # Dependency-present behavior is exercised explicitly in the policy tests.
    monkeypatch.setattr(
        local, "are_local_embedding_dependencies_available", lambda: False
    )
    for key in [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
        "MINIMAX_API_KEY",
        "DASHSCOPE_API_KEY",
        "XAI_API_KEY",
        "MOONSHOT_API_KEY",
        "ZAI_API_KEY",
        "REFLEXIO_NATIVE_CLI_MODEL",
        "CLAUDE_SMART_USE_LOCAL_CLI",
        "CLAUDE_SMART_CLI_PATH",
        "CLAUDE_SMART_CLI_TIMEOUT",
        "CLAUDE_SMART_USE_LOCAL_EMBEDDING",
        "REFLEXIO_LLM_FALLBACK_MODELS",
    ]:
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# detect_available_providers
# ---------------------------------------------------------------------------


def _no_cli_on_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """A controlled PATH holding no native CLI (no mocked lookup, which the
    Windows PATH walk would bypass)."""
    empty = tmp_path / "empty-bin"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(empty))


def _cli_on_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """A controlled PATH holding a stub ``claude`` for this platform."""
    from tests.server.llm.test_native_launch_identity import stub_executable

    stub_executable(tmp_path / "cli-bin")
    monkeypatch.setenv("PATH", str(tmp_path / "cli-bin"))


class TestDetectAvailableProviders:
    def test_no_keys(self) -> None:
        assert detect_available_providers() == []

    def test_single_provider_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        assert detect_available_providers() == ["openai"]

    def test_multiple_providers_priority_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        providers = detect_available_providers()
        assert providers[0] == "deepseek"
        assert "openai" in providers

    def test_empty_env_var_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "")
        assert detect_available_providers() == []

    def test_api_key_config_detected(self) -> None:
        from reflexio.models.config_schema import APIKeyConfig

        config = APIKeyConfig(anthropic=AnthropicConfig(api_key="ant-test"))
        providers = detect_available_providers(config)
        assert providers == ["anthropic"]

    def test_api_key_config_plus_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from reflexio.models.config_schema import APIKeyConfig

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        config = APIKeyConfig(anthropic=AnthropicConfig(api_key="ant-test"))
        providers = detect_available_providers(config)
        assert providers[0] == "anthropic"
        assert "openai" in providers

    def test_claude_code_needs_env_and_cli(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """Configured native intent is reserved even when its binary is missing."""
        monkeypatch.setenv("REFLEXIO_NATIVE_CLI_MODEL", "local-cli/claude-code")
        _no_cli_on_path(monkeypatch, tmp_path)
        assert detect_available_providers() == ["local-cli"]

        _cli_on_path(monkeypatch, tmp_path)
        assert detect_available_providers() == ["local-cli"]

    def test_claude_code_not_detected_without_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """Without CLAUDE_SMART_USE_LOCAL_CLI=1, the CLI alone is not enough."""
        _cli_on_path(monkeypatch, tmp_path)
        assert detect_available_providers() == []

    def test_claude_code_takes_priority_over_anthropic(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        monkeypatch.setenv("REFLEXIO_NATIVE_CLI_MODEL", "local-cli/claude-code")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        _cli_on_path(monkeypatch, tmp_path)
        providers = detect_available_providers()
        assert providers[0] == "local-cli"
        assert "anthropic" in providers

    def test_claude_code_respects_cli_path_override(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """CLAUDE_SMART_CLI_PATH should be honoured when `claude` is not on PATH."""
        fake_cli = tmp_path / "claude"
        fake_cli.write_text("#!/bin/sh\n")
        fake_cli.chmod(0o755)
        monkeypatch.setenv("REFLEXIO_NATIVE_CLI_MODEL", "local-cli/claude-code")
        monkeypatch.setenv("CLAUDE_SMART_CLI_PATH", str(fake_cli))
        _no_cli_on_path(monkeypatch, tmp_path)
        assert "local-cli" in detect_available_providers()


# ---------------------------------------------------------------------------
# resolve_model_name
# ---------------------------------------------------------------------------


class TestResolveModelName:
    def test_config_override_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = resolve_model_name(
            ModelRole.GENERATION,
            site_var_value="minimax/MiniMax-M2.5",
            config_override="custom/my-model",
        )
        assert result == "custom/my-model"

    def test_site_var_wins_over_auto_detect(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = resolve_model_name(
            ModelRole.GENERATION,
            site_var_value="minimax/MiniMax-M2.5",
        )
        assert result == "minimax/MiniMax-M2.5"

    def test_empty_site_var_falls_through(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = resolve_model_name(
            ModelRole.GENERATION,
            site_var_value="",
        )
        assert result == _PROVIDER_DEFAULTS["openai"].generation

    def test_none_site_var_falls_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = resolve_model_name(ModelRole.GENERATION)
        assert result == _PROVIDER_DEFAULTS["openai"].generation

    def test_auto_detect_openai(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        for role in ModelRole:
            result = resolve_model_name(role)
            expected = (
                _PROVIDER_DEFAULTS["local"].embedding
                if role == ModelRole.EMBEDDING
                else getattr(_PROVIDER_DEFAULTS["openai"], role.value)
            )
            assert result == expected, f"Mismatch for {role}"

    def test_auto_detect_anthropic(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        # Generation should use anthropic
        result = resolve_model_name(ModelRole.GENERATION)
        assert result == _PROVIDER_DEFAULTS["anthropic"].generation
        # Embedding falls back to local when ONNX dependencies are importable.
        from reflexio.server.llm.providers import local_embedding_provider as lep

        monkeypatch.setattr(lep.importlib.util, "find_spec", lambda _name: object())
        assert (
            resolve_model_name(ModelRole.EMBEDDING)
            == _PROVIDER_DEFAULTS["local"].embedding
        )

    def test_no_keys_raises(self) -> None:
        with pytest.raises(RuntimeError, match="No LLM provider available"):
            resolve_model_name(ModelRole.GENERATION)

    def test_embedding_cross_provider_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Anthropic primary for generation, OpenAI for embeddings."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        # Anthropic > OpenAI in priority, so anthropic is primary for generation
        result = resolve_model_name(ModelRole.GENERATION)
        assert result == _PROVIDER_DEFAULTS["anthropic"].generation

    def test_embedding_config_default_ignores_cloud_api_keys(self) -> None:
        """Embedding defaults to the OSS local model unless config overrides it."""
        from reflexio.models.config_schema import APIKeyConfig

        config = APIKeyConfig(
            anthropic=AnthropicConfig(api_key="ant-test"),
            openai=OpenAIConfig(api_key="sk-test"),
        )
        result = resolve_model_name(
            ModelRole.EMBEDDING,
            api_key_config=config,
        )
        assert result == _PROVIDER_DEFAULTS["local"].embedding

    def test_gemini_embedding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
        result = resolve_model_name(ModelRole.EMBEDDING)
        assert result == _PROVIDER_DEFAULTS["local"].embedding

    def test_embedding_fallback_to_local_when_no_cloud(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Anthropic key + ONNX dependencies available → fall back to local embedder."""
        from reflexio.server.llm.providers import local_embedding_provider as lep

        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        monkeypatch.setattr(lep.importlib.util, "find_spec", lambda _name: object())
        result = resolve_model_name(ModelRole.EMBEDDING)
        assert result == _PROVIDER_DEFAULTS["local"].embedding

    def test_embedding_fallback_skipped_when_cloud_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Local default still wins when cloud embedding keys are available."""
        from reflexio.server.llm.providers import local_embedding_provider as lep

        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(lep.importlib.util, "find_spec", lambda _name: object())
        result = resolve_model_name(ModelRole.EMBEDDING)
        assert result == _PROVIDER_DEFAULTS["local"].embedding

    def test_embedding_default_does_not_probe_local_dependencies(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Saved config owns overrides; default model selection does not inspect imports."""
        from reflexio.server.llm.providers import local_embedding_provider as lep

        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        monkeypatch.setattr(lep.importlib.util, "find_spec", lambda _name: None)
        assert (
            resolve_model_name(ModelRole.EMBEDDING)
            == _PROVIDER_DEFAULTS["local"].embedding
        )


# ---------------------------------------------------------------------------
# validate_llm_availability
# ---------------------------------------------------------------------------


class TestValidateLlmAvailability:
    def test_no_keys_raises(self) -> None:
        with pytest.raises(RuntimeError, match="No LLM provider available"):
            validate_llm_availability()

    def test_no_embedding_provider_falls_back_to_local(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Anthropic key + ONNX dependencies importable → local fallback, no raise."""
        from reflexio.server.llm.providers import local_embedding_provider as lep

        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        monkeypatch.setattr(lep.importlib.util, "find_spec", lambda _name: object())
        validate_llm_availability()  # should not raise

    def test_no_embedding_provider_uses_colocated_service_without_local_dependencies(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Model packages live in the child service, not the API worker."""
        from reflexio.server.llm.providers import local_embedding_provider as lep

        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        monkeypatch.setattr(lep.importlib.util, "find_spec", lambda _name: None)
        validate_llm_availability()

    def test_openai_only_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        validate_llm_availability()  # should not raise

    def test_anthropic_plus_openai_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        validate_llm_availability()

    def test_api_key_config_passes(self) -> None:
        from reflexio.models.config_schema import APIKeyConfig

        config = APIKeyConfig(openai=OpenAIConfig(api_key="sk-test"))
        validate_llm_availability(config)

    def test_gemini_only_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
        validate_llm_availability()

    def test_embedding_only_provider_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``providers == ["local"]`` (embedder-only, no LLM key) must raise.

        The local ONNX embedder satisfies the embedding role but has no
        generation model, so any extraction call would crash inside the
        role resolver. Failing fast at startup keeps the user out of
        that footgun.
        """
        from reflexio.server.llm.providers import local_embedding_provider as lep

        # Installed embedding capability never authorizes generation.
        monkeypatch.setattr(
            lep, "are_local_embedding_dependencies_available", lambda: True
        )
        with pytest.raises(
            RuntimeError, match="No generation-capable LLM provider available"
        ):
            validate_llm_availability()


def test_configured_fallback_without_provider_key_raises(monkeypatch):
    from reflexio.server.llm import model_defaults as md

    monkeypatch.setenv("MINIMAX_API_KEY", "x")  # primary provider present
    monkeypatch.setenv("REFLEXIO_LLM_FALLBACK_MODELS", "zai/glm-5.2")
    monkeypatch.delenv("ZAI_API_KEY", raising=False)  # fallback key MISSING
    with pytest.raises(RuntimeError, match=r"fallback model.*zai"):
        md.validate_llm_availability()


def test_configured_fallback_unknown_provider_warns_not_raises(monkeypatch, caplog):
    """A fallback naming a provider reflexio cannot validate at boot (outside
    ``_ENV_TO_PROVIDER`` — e.g. bedrock, vertex_ai, azure, groq, ollama,
    together_ai, all authenticated via non-``<PROVIDER>_API_KEY`` means) must
    not crash the server: it warns and lets the failure surface at request
    time instead, preserving pre-PR boot behavior for these providers."""
    import logging

    from reflexio.server.llm import model_defaults as md

    monkeypatch.setenv("MINIMAX_API_KEY", "x")  # primary provider present
    monkeypatch.setenv("REFLEXIO_LLM_FALLBACK_MODELS", "bedrock/anthropic.claude-v2")
    with caplog.at_level(logging.WARNING):
        md.validate_llm_availability()  # should not raise
    assert any("bedrock" in r.message.lower() for r in caplog.records)


def test_configured_fallback_provider_case_insensitive(monkeypatch):
    """An upper/mixed-case provider prefix (e.g. ``ZAI/glm-5.2``) must resolve
    to the same known provider as its lowercase form, not be treated as an
    unknown provider that skips the fallback-key check."""
    from reflexio.server.llm import model_defaults as md

    monkeypatch.setenv("MINIMAX_API_KEY", "x")  # primary provider present
    monkeypatch.setenv("REFLEXIO_LLM_FALLBACK_MODELS", "ZAI/glm-5.2")
    monkeypatch.delenv("ZAI_API_KEY", raising=False)  # fallback key MISSING
    with pytest.raises(RuntimeError, match=r"fallback model.*ZAI"):
        md.validate_llm_availability()


# ---------------------------------------------------------------------------
# All providers have defaults defined
# ---------------------------------------------------------------------------


class TestProviderDefaults:
    def test_all_priority_providers_have_defaults(self) -> None:
        from reflexio.server.llm.model_defaults import _PROVIDER_PRIORITY

        # Native defaults are the operator-owned reference, not a static
        # model constant that could silently replace that selection.
        assert set(_PROVIDER_PRIORITY) == set(_PROVIDER_DEFAULTS) | {"local-cli"}

    def test_all_roles_have_values(self) -> None:
        """Every provider must support either generation+evaluation or embedding.

        Embedding-only providers (e.g. ``local``) have None for the
        generation/evaluation/should_run/pre_retrieval slots; the role
        resolver falls through to the next provider in priority order.
        Generation-only providers (e.g. ``claude-code``) have None for
        embedding and fall back to an embedding-capable provider.
        """
        for provider, defaults in _PROVIDER_DEFAULTS.items():
            has_generation = defaults.generation is not None
            has_embedding = defaults.embedding is not None
            assert has_generation or has_embedding, (
                f"{provider} supports neither generation nor embedding"
            )
            if has_generation:
                # A provider that advertises generation must advertise
                # every generation-family role.
                for role in (
                    ModelRole.GENERATION,
                    ModelRole.EVALUATION,
                    ModelRole.SHOULD_RUN,
                    ModelRole.PRE_RETRIEVAL,
                ):
                    value = getattr(defaults, role.value)
                    assert value, f"{provider}.{role.value} is empty"

    def test_local_provider_is_embedding_only(self) -> None:
        """Pin the contract the generation-fallback filter relies on.

        ``_build_completion_params`` (in ``_litellm_text_generation``) drops every
        ``local/*`` model from text-generation fallback lists on the assumption
        that ``local`` is an in-process EMBEDDING provider with no litellm
        completion route (that blanket filter fixes the production
        PYTHON-FASTAPI-CV). If a local *generation* model is ever added, this
        assertion fails loudly so that filter — and the whole ``local/`` naming
        scheme — is revisited before a legitimate local generation fallback gets
        silently dropped.
        """
        assert _PROVIDER_DEFAULTS["local"].generation is None
        assert "local" not in GENERATION_CAPABLE_PROVIDERS


# ---------------------------------------------------------------------------
# EXTRACTION_AGENT role (drives the always-on resumable extraction loop)
# ---------------------------------------------------------------------------


class TestExtractionAgentRole:
    def test_anthropic_defaults_map_to_sonnet(self) -> None:
        anthropic = _PROVIDER_DEFAULTS["anthropic"]
        assert anthropic.generation == "claude-sonnet-5"
        assert anthropic.evaluation == "claude-sonnet-5"
        assert anthropic.extraction_agent is not None
        assert anthropic.extraction_agent == "claude-sonnet-5"

    def test_openai_defaults_map_to_gpt5(self) -> None:
        openai = _PROVIDER_DEFAULTS["openai"]
        assert openai.extraction_agent == "gpt-5.5"

    def test_native_reference_covers_extraction_agent(self, monkeypatch) -> None:
        monkeypatch.setenv("REFLEXIO_NATIVE_CLI_MODEL", "local-cli/codex/owned")
        assert resolve_model_name(ModelRole.EXTRACTION_AGENT) == "local-cli/codex/owned"

    def test_unpopulated_providers_default_to_none(self) -> None:
        """Providers without an extraction_agent fall through to next priority provider."""
        local = _PROVIDER_DEFAULTS["local"]
        assert local.extraction_agent is None

    def test_resolve_extraction_agent_with_anthropic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        name = resolve_model_name(role=ModelRole.EXTRACTION_AGENT)
        assert "sonnet" in name.lower()


class TestMinimaxExtractionAgentRole:
    """MiniMax must expose extraction_agent so the resumable extraction loop
    works for MiniMax-only configurations.

    Surfaced by an e2e run where publish on a MiniMax-only VPS emitted
    'No provider in [\'minimax\'] supports role=extraction_agent' and
    silently skipped profile creation.
    """

    def test_minimax_has_extraction_agent(self):
        from reflexio.server.llm.model_defaults import _PROVIDER_DEFAULTS

        assert _PROVIDER_DEFAULTS["minimax"].extraction_agent is not None
        assert _PROVIDER_DEFAULTS["minimax"].extraction_agent.startswith("minimax/")

    def test_minimax_only_resolves_extraction_agent(self):
        """Auto-detect must return a MiniMax model when only MINIMAX_API_KEY
        is configured and the role is extraction_agent."""
        from reflexio.server.llm.model_defaults import (
            ModelRole,
            _auto_detect_model,
        )

        result = _auto_detect_model(ModelRole.EXTRACTION_AGENT, providers=["minimax"])
        assert result == "minimax/MiniMax-M3"


# ---------------------------------------------------------------------------
# Regression: MiniMax-only env must NOT silently resolve to OpenAI defaults
# ---------------------------------------------------------------------------


class TestMinimaxOnlyEnvRegression:
    """Guards against a fresh setup-init with only MINIMAX_API_KEY in env
    having the extractor pick gpt-5.4-mini at runtime.

    The contract this class locks in: when the only LLM env var in scope
    is MINIMAX_API_KEY, every generation-family role (the slots that
    profile_extractor / playbook_extractor / agent_success_evaluator
    resolve at construction time) must resolve to ``minimax/MiniMax-M3``,
    not to any OpenAI default. This is the runtime expectation the
    setup-init wizard documents to MiniMax-only users.

    Failure mode this guards against: a future provider-priority edit
    that drops MiniMax below OpenAI in ``_PROVIDER_PRIORITY``, or a
    rename of ``MINIMAX_API_KEY`` in ``_ENV_TO_PROVIDER`` that silently
    falls through to the empty-key OpenAI default.
    """

    def test_generation_role_resolves_to_minimax(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``default_generation_model_name`` must be the MiniMax model."""
        monkeypatch.setenv("MINIMAX_API_KEY", "mm-test")
        result = resolve_model_name(ModelRole.GENERATION)
        assert result == "minimax/MiniMax-M3", (
            f"Expected minimax/MiniMax-M3, got {result!r}. If this fails, "
            "MiniMax-only users will hit OpenAI auth errors at extraction time."
        )

    def test_should_run_role_resolves_to_minimax(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``should_run_model_name`` must also resolve to the MiniMax model."""
        monkeypatch.setenv("MINIMAX_API_KEY", "mm-test")
        result = resolve_model_name(ModelRole.SHOULD_RUN)
        assert result == "minimax/MiniMax-M3"

    def test_all_generation_roles_resolve_to_minimax(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every non-embedding role must resolve to a MiniMax model.

        Catches regressions where the ``extraction_agent`` role gets
        re-introduced without MiniMax coverage.
        """
        monkeypatch.setenv("MINIMAX_API_KEY", "mm-test")
        for role in (
            ModelRole.GENERATION,
            ModelRole.EVALUATION,
            ModelRole.SHOULD_RUN,
            ModelRole.PRE_RETRIEVAL,
            ModelRole.EXTRACTION_AGENT,
        ):
            result = resolve_model_name(role)
            assert result.startswith("minimax/"), (
                f"Role {role.value} resolved to {result!r}, expected a "
                "minimax/ model. MiniMax-only users would hit a "
                "provider-mismatch error for this role."
            )

    def test_minimax_with_empty_openai_key_still_resolves_to_minimax(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty ``OPENAI_API_KEY=`` placeholder line must NOT promote OpenAI.

        A bundled ``.env`` template may ship ``OPENAI_API_KEY=`` (no
        value); ``load_dotenv`` interprets this as
        ``os.environ['OPENAI_API_KEY'] = ''``. ``detect_available_providers``
        relies on truthiness, so an empty string must be treated as
        "key not set" and the OpenAI provider must NOT appear in the
        priority list.
        """
        monkeypatch.setenv("OPENAI_API_KEY", "")
        monkeypatch.setenv("MINIMAX_API_KEY", "mm-test")
        providers = detect_available_providers()
        assert "openai" not in providers, (
            f"Empty OPENAI_API_KEY must not promote OpenAI; got {providers}"
        )
        assert resolve_model_name(ModelRole.GENERATION) == "minimax/MiniMax-M3"

    def test_minimax_with_local_dependencies_resolves_embedding_to_local(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mirror of the e2e Mode A path: MiniMax + ONNX dependencies → local embedder.

        MiniMax has no embedding endpoint, so the embedding role must
        fall through to the local ONNX embedder via Path 3 of
        ``_auto_detect_model``. This is the configuration the e2e
        reproducer uses.
        """
        from reflexio.server.llm.providers import local_embedding_provider as lep

        monkeypatch.setenv("MINIMAX_API_KEY", "mm-test")
        monkeypatch.setattr(lep.importlib.util, "find_spec", lambda _name: object())
        result = resolve_model_name(ModelRole.EMBEDDING)
        assert result == "local/minilm-l6-v2"


# ---------------------------------------------------------------------------
# zai provider defaults (glm-5.2 is the live-verified flagship)
# ---------------------------------------------------------------------------


def test_zai_defaults_to_glm_5_2():
    from reflexio.server.llm.model_defaults import _PROVIDER_DEFAULTS

    z = _PROVIDER_DEFAULTS["zai"]
    assert z.generation == "zai/glm-5.2"
    assert z.evaluation == "zai/glm-5.2"
    assert z.should_run == "zai/glm-5.2"
    assert z.pre_retrieval == "zai/glm-5.2"


# ---------------------------------------------------------------------------
# moonshot provider defaults (moonshot-v1 is deprecated upstream)
# ---------------------------------------------------------------------------


def test_moonshot_defaults_to_current_kimi_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every Moonshot role uses kimi-k3.1-pro, a current catalog entry whose
    fixed temperature the provider adapter never receives."""
    import json
    from pathlib import Path

    import litellm
    from litellm.utils import get_optional_params

    from reflexio.server.llm.model_defaults import _PROVIDER_DEFAULTS

    m = _PROVIDER_DEFAULTS["moonshot"]
    roles = {m.generation, m.evaluation, m.should_run, m.pre_retrieval}
    assert roles == {"moonshot/kimi-k3.1-pro"}

    bundled = json.loads(
        (
            Path(litellm.__file__).parent
            / "model_prices_and_context_window_backup.json"
        ).read_text()
    )
    # Judge the wheel's catalog; a downloaded map must not mask a gap.
    monkeypatch.setattr(litellm, "model_cost", bundled)
    entry = bundled["moonshot/kimi-k3.1-pro"]
    assert "deprecation_date" not in entry
    assert entry["supports_response_schema"] is True

    # K3 series fixes temperature at 1.0 and rejects any other value.
    params = get_optional_params(
        model="kimi-k3.1-pro",
        custom_llm_provider="moonshot",
        temperature=0.7,
        drop_params=True,
    )
    assert "temperature" not in params
