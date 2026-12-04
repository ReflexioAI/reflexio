"""Temperature-restricted models: qualify the temperature the provider receives.

Some models (``gpt-5*``, ``gemini-3-*-preview``) accept only temperature 1.0,
and the shared LLM layer sends 1.0 whatever was requested. The analyst's exact
request guard used to demand the qualified ``temperature=0`` and so refused
every such request. The qualified settings -- and every identity derived from
them -- now carry what actually crosses the wire for those models; routes that
already accepted 0 are pinned unchanged by ``test_qualified_settings_pin.py``.
"""

from __future__ import annotations

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import hashlib
from dataclasses import replace
from typing import Any
from unittest.mock import MagicMock

import litellm
import pytest

from reflexio.server.llm import ProviderRequestGuardError
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.services.offline_tuner.evidence.manifests import (
    canonical_json_bytes,
)
from reflexio.server.services.offline_tuner.open_world import analyst
from reflexio.server.services.offline_tuner.open_world.analyst import (
    ChatMessage,
    _require_qualification_fixture_model_client,
    compose_litellm_open_world_model_client,
    qualification_fixture_model_client,
)
from reflexio.server.services.offline_tuner.open_world.models import DiscoveryMemo
from reflexio.server.services.offline_tuner.open_world.qualification import (
    load_qualification_suite,
)
from reflexio.server.services.offline_tuner.open_world.rule_evidence_authority import (
    qualify_rule_evidence_method,
)

_IDEMPOTENCY_KEY = "a" * 64
_MEMO = DiscoveryMemo(
    decision="abstain",
    hypothesis="The frozen sessions do not support a bounded hypothesis.",
    observations=("Restricted-temperature transport test.",),
    citations=(),
    relevance_to_success="Not established.",
    alternative_explanations=("The evidence is insufficient.",),
    counterevidence=(),
    scope="None.",
    uncertainties=("Historical evidence is observational.",),
)
_RESTRICTED = (
    ("gpt-5.5", "openai"),
    ("gemini/gemini-3-flash-preview", "gemini"),
)
_BASE_DIGEST = hashlib.sha256(
    canonical_json_bytes(analyst._GENERATION_SETTINGS)
).hexdigest()
_RESTRICTED_DIGEST = hashlib.sha256(
    canonical_json_bytes({**analyst._GENERATION_SETTINGS, "temperature": 1})
).hexdigest()


def _serve(model: str, provider: str, sent: list[dict[str, Any]]) -> Any:
    def completion(**kwargs: Any) -> MagicMock:
        sent.append(kwargs)
        choice = MagicMock()
        choice.message.content = _MEMO.model_dump_json()
        choice.message.refusal = None
        choice.finish_reason = "stop"
        response = MagicMock()
        response.choices = [choice]
        response.model = model
        response._hidden_params = {"custom_llm_provider": provider}
        response.usage = None
        return response

    return completion


def _transport(model: str) -> Any:
    return compose_litellm_open_world_model_client(
        LiteLLMClient(LiteLLMConfig(model=model))
    )


def _complete(transport: Any) -> Any:
    return transport.complete(
        messages=(ChatMessage("system", "policy"), ChatMessage("user", "data")),
        response_format=DiscoveryMemo,
        model_revision=transport.transport_identity.model_revision,
        idempotency_key=_IDEMPOTENCY_KEY,
    )


@pytest.mark.parametrize(
    ("model", "provider", "temperature"),
    [*((model, provider, 1.0) for model, provider in _RESTRICTED)]
    + [("gpt-4o-2024-08-06", "openai", 0)],
)
def test_the_analyst_request_reaches_the_provider(
    monkeypatch: pytest.MonkeyPatch, model: str, provider: str, temperature: float
) -> None:
    """Through the real request path: guard, LLM layer, fake transport."""
    sent: list[dict[str, Any]] = []
    transport = _transport(model)
    monkeypatch.setattr(litellm, "completion", _serve(model, provider, sent))

    assert _complete(transport).value == _MEMO
    assert [call["temperature"] for call in sent] == [temperature]


@pytest.mark.parametrize(("model", "provider"), _RESTRICTED)
def test_restricted_identities_record_the_received_temperature(
    model: str, provider: str
) -> None:
    del provider
    assert analyst.generation_settings_digest(model) == _RESTRICTED_DIGEST
    assert analyst.generation_settings_digest("gpt-4o") == _BASE_DIGEST
    restricted = qualify_rule_evidence_method(_transport(model))
    base = qualify_rule_evidence_method(_transport("gpt-4o"))
    # The restricted digest feeds the method authority: the two routes differ
    # in the settings component even with provider and model held aside.
    assert (
        restricted.diagnostic.generation_settings_digest
        != base.diagnostic.generation_settings_digest
    )


def test_a_restricted_production_identity_qualifies() -> None:
    model = "gpt-5.5"
    transport = _transport(model)
    gate = analyst._FROZEN_REFERENCE_IDENTITIES["discovery"]
    identity = replace(
        gate,
        provider=transport.transport_identity.provider,
        immutable_model_revision=model,
        generation_settings_digest=_RESTRICTED_DIGEST,
    )
    suite = load_qualification_suite()

    client = qualification_fixture_model_client(
        suite=suite, role="discovery", identity=identity, subject_transport=transport
    )
    assert (
        _require_qualification_fixture_model_client(
            client, suite=suite, role="discovery", identity=identity
        )
        is client
    )
    # Claiming the temperature-0 digest for a model that never receives it is
    # refused: the identity must name the request actually sent.
    with pytest.raises(ValueError, match="packaged gate contract"):
        qualification_fixture_model_client(
            suite=suite,
            role="discovery",
            identity=replace(identity, generation_settings_digest=_BASE_DIGEST),
            subject_transport=transport,
        )


def test_an_unqualified_normalization_is_still_refused_before_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard still pins the temperature the analyst derived.

    A client whose normalization diverges from the LLM layer's definition (here,
    one instance treating ``gpt-4o`` as restricted) must not reach the wire.
    """
    lite = LiteLLMClient(LiteLLMConfig(model="gpt-4o"))
    monkeypatch.setattr(lite, "_is_temperature_restricted_model", lambda _: True)
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(litellm, "completion", _serve("gpt-4o", "openai", sent))

    with pytest.raises(ProviderRequestGuardError, match="qualified settings"):
        _complete(compose_litellm_open_world_model_client(lite))
    assert sent == []


def test_restricted_qualification_still_pins_the_other_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the temperature may differ from the packaged settings digest."""
    model = "gpt-5.5"
    transport = _transport(model)
    monkeypatch.setattr(
        analyst, "_GENERATION_SETTINGS", {**analyst._GENERATION_SETTINGS, "seed": 7}
    )
    identity = replace(
        analyst._FROZEN_REFERENCE_IDENTITIES["discovery"],
        provider=transport.transport_identity.provider,
        immutable_model_revision=model,
        generation_settings_digest=analyst.generation_settings_digest(model),
    )
    with pytest.raises(ValueError, match="packaged gate contract"):
        qualification_fixture_model_client(
            suite=load_qualification_suite(),
            role="discovery",
            identity=identity,
            subject_transport=transport,
        )
