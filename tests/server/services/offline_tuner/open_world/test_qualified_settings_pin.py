"""Pin: routes that already accept temperature 0 keep every qualified value."""

from __future__ import annotations

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import litellm
import pytest

from reflexio.models.structured_output import StrictStructuredOutput
from reflexio.server.llm._native_model_ref import ENV_NATIVE_MODEL
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.prompt.prompt_manager import PromptManager
from reflexio.server.services.offline_tuner.open_world import (
    analyst,
    rule_evidence_authority,
)
from reflexio.server.services.offline_tuner.open_world.rule_evidence_authority import (
    qualify_rule_evidence_method,
)
from reflexio.server.services.offline_tuner.open_world.rule_evidence_v1_authority import (
    qualify_rule_evidence_v1,
)
from reflexio.server.services.playbook.rule_evidence.trigger_maintenance import (
    TriggerBatch,
    TriggerGate,
)
from reflexio.server.services.playbook.rule_evidence.wire import (
    BoundedTargetDiagnostic,
    GlobalRuleAudit,
)
from tests.server.llm.test_native_launch_identity import (
    own_launch_environment,
    set_home,
    stub_executable,
)

_SCHEMAS: tuple[type[StrictStructuredOutput], ...] = (
    *analyst._OUTPUT_TYPES.values(),
    BoundedTargetDiagnostic,
    GlobalRuleAudit,
    TriggerGate,
    TriggerBatch,
)


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=repr).encode()
    ).hexdigest()


def _compose(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str) -> Any:
    # The pins describe the default endpoints; an operator endpoint override
    # adds ``api_base`` to the request without touching any sampling setting.
    monkeypatch.setattr(litellm, "api_base", None)
    for name in list(os.environ):
        if name.endswith(("_API_BASE", "_BASE_URL")):
            monkeypatch.delenv(name)
    # Observability metadata is not a qualified setting.
    monkeypatch.delenv("BRAINTRUST_API_KEY", raising=False)
    if model.startswith("local-cli/"):
        own_launch_environment(monkeypatch)
        monkeypatch.setenv(ENV_NATIVE_MODEL, model)
        set_home(monkeypatch, tmp_path / "home")
        for binary in ("claude", "codex", "opencode"):
            stub_executable(tmp_path / "bin", binary)
        monkeypatch.setenv("PATH", str(tmp_path / "bin"))
        # The launch digest binds machine paths; fix it so the pin is portable.
        monkeypatch.setattr(analyst, "native_launch_identity_digest", lambda: "0" * 64)
    return analyst.compose_litellm_open_world_model_client(
        LiteLLMClient(LiteLLMConfig(model=model))
    )


def _method_authority_digest(transport: Any) -> str:
    """The rule-evidence method authority digest, minus its source binding.

    The trigger components bind the bytes of their implementation files,
    ``analyst.py`` among them (``TRIGGER_CODE_DEPENDENCIES``), so ANY edit to
    those files -- this one included -- rotates the authority on every route
    by design: reconciliation opens a new epoch, and an attempt already bound
    to the previous one does not resume under it. That fence is
    `test_trigger_code_identity.py`'s to guard. Holding the source input fixed
    pins everything else the authority records for a route.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            rule_evidence_authority, "_trigger_implementation_digest", lambda: "0" * 64
        )
        return qualify_rule_evidence_method(transport).digest


def _observed(transport: Any) -> dict[str, str]:
    options = {}
    native = {}
    for schema in _SCHEMAS:
        settings, profile, sent = transport._generation_options(schema, "a" * 64)
        # The params the LLM layer actually hands the provider.
        params = transport._client._build_completion_params(
            messages=[{"role": "user", "content": "evidence"}], **sent
        )[0]
        native[schema.__name__] = {
            key: value
            for key, value in params.items()
            if key not in {"api_key", "response_format"}
        }
        sent = {**sent, "response_format": schema.__name__}
        options[schema.__name__] = _digest([settings, profile, sent])
    return {
        "generation_settings_digest": analyst.generation_settings_digest(
            transport.transport_identity.model_revision
        ),
        "generation_options": _digest(options),
        "method_authority_digest": _method_authority_digest(transport),
        "v1_method_authority_digest": qualify_rule_evidence_v1(transport).digest,
        "provider": transport.transport_identity.provider,
        "native_request": _digest(native),
        "component_identities": _digest(
            {
                role: analyst.component_identity_for_adapter(
                    prompt_manager=PromptManager(),
                    role=role,
                    provider=transport.transport_identity.provider,
                    immutable_model_revision=transport.transport_identity.model_revision,
                    qualification_suite_version="v1",
                ).__dict__
                for role in analyst._OUTPUT_TYPES
            }
        ),
    }


#: Recorded on unmodified ``main`` (48032231), before restricted-temperature
#: support existed. Every value must stay byte-identical for these routes.
_PINNED: dict[str, dict[str, str]] = {
    "minimax/MiniMax-M3": {
        "generation_settings_digest": "72290a7c72173e8e799ec3cf05e7559f475683b3564fc183b66875bd807f4725",
        "generation_options": "82268449f6430d4afb9dbf249de35f6056356f0593e3500b39c505250c3259f2",
        "method_authority_digest": "d9ab91040b59ab1b5213bfb69b05aa72728b860696f54488706bd3e41f6574c1",
        "v1_method_authority_digest": "3ecaae4a625f105a001513116100fe377d323507111ace398d4c09ed1a4e3c42",
        "provider": "litellm:minimax:2395dc492766774abcdcec359cf0e54214c1aa063cfdd8b8444ad74a9fc483f4",
        "native_request": "22cbde8817a6190c83e943f40c0ece518622788a0ce64c18b8959662abf1a8ad",
        "component_identities": "990a13a9ec89189a79d8ab96ef2ddb0ff9268679ee28d7661e8ffaf83aa5613b",
    },
    "minimax/MiniMax-M2.7": {
        "generation_settings_digest": "72290a7c72173e8e799ec3cf05e7559f475683b3564fc183b66875bd807f4725",
        "generation_options": "fbae9b4f1911e765c252ee0110abc681030765be33286920359dcd5513b74d2e",
        "method_authority_digest": "d285bcdc5205e04b45645862d56df33a734459b0fededcf0bdb7c0576abff952",
        "v1_method_authority_digest": "c6e7327a4edc8ccb97cd9c90503b4d1447df386fa814b4a97fe1066830917855",
        "provider": "litellm:minimax:4701fb05a55471a84324ca146e47874a8c79cddb1975983c4f0d4101679966ba",
        "native_request": "d607ed0dd352acd2f8034349849455bdbcbdaf416abff26c920c5c5ce8c1c6a1",
        "component_identities": "5b514361dbf2b3d4658047b9ad23daf1aa2a4647e162082c01bd2f84cf6e4214",
    },
    "gpt-4o": {
        "generation_settings_digest": "72290a7c72173e8e799ec3cf05e7559f475683b3564fc183b66875bd807f4725",
        "generation_options": "59fab058f13f25b5cd47f698a9873b68b00dcaba1f7c32d28dedca3b13c445ff",
        "method_authority_digest": "31688651053fe94ad75001d95538264131e615e63646cf5b64cf3bd5c4ed3c77",
        "v1_method_authority_digest": "957d5fa32ef3e6acb11a1454a4f8912fa8622ae2adc37b8b1c4ee844e0fb32a3",
        "provider": "litellm:openai-default:34feb85be62f049b2c162705dbf7c70ef12d912630ea8bbf878f82924394fd8c",
        "native_request": "d15ffd251519e5d4cec556d446ab76415bc4e2a8de2bfe089eeecff93f57db23",
        "component_identities": "a87c0718e735b27326081dc4560ecc1d0174b251a1f4a24b32374a2198d23062",
    },
    "gpt-4o-2024-08-06": {
        "generation_settings_digest": "72290a7c72173e8e799ec3cf05e7559f475683b3564fc183b66875bd807f4725",
        "generation_options": "604686a4b3a58b3577ba035b2c0374b2381b8e65971e59ab6b5eb7e1089844ba",
        "method_authority_digest": "1fb4ec99835d30eef7382732598124037ac203e8e665478c53b809d2b35b8aa0",
        "v1_method_authority_digest": "f50a68b88427a0917d8869ec88bdf363597e25073b7ab4b3c37d6b144abd6b26",
        "provider": "litellm:openai-default:f05c8f5beaf0f14550ab8d2e5b42501c1243b41a63678ba7c3b149331090e8a0",
        "native_request": "484f3fc0f3cf9b55653365394d531cd533ca230dbbf721cdad6f0bf1d1dd264c",
        "component_identities": "d0f7bd12e0922356a27ed4c1fcb07be5e62411519123cf322d85d44822f0a9a2",
    },
    "local-cli/claude-code": {
        "generation_settings_digest": "72290a7c72173e8e799ec3cf05e7559f475683b3564fc183b66875bd807f4725",
        "generation_options": "8935f4f6a992187b0cf67ac7d08dd88fc5c129c3be8b1a42b2518b3d14fa3c7a",
        "method_authority_digest": "383b1c0035f9b9f749a0760afc3ba827f306c361d392a57baed6b46335163c24",
        "v1_method_authority_digest": "a7f16d407b03bc114d0cbe4274131c680177a7d05a824875ca6b75e8ec911712",
        "provider": "litellm:local-cli:fa4864d27b5892029b7e08d54692c6e1ba5da14fb8b8aaadd535f54f42c50630",
        "native_request": "28cac62dc51afc75bf5b5a9f4113f1fe907df8fe185e86cf4d84eff3e8ebb1fa",
        "component_identities": "8917c98e5851f24fefd047894c305f377482a0554afd46ffa16348225f87335e",
    },
    "local-cli/codex": {
        "generation_settings_digest": "72290a7c72173e8e799ec3cf05e7559f475683b3564fc183b66875bd807f4725",
        "generation_options": "49a7f8a67cdbd265c1cd073c8e222bb8cfc9729245f280affc3b27163b056987",
        "method_authority_digest": "16c085891145bb4e67f6106ba63dfc527564f0eaeb01025dce7a96ca156dbb73",
        "v1_method_authority_digest": "d2f6ebfdf47e785fb0c2de7ee9c252dd0247d2b9f5894684d193b1e2b63bb585",
        "provider": "litellm:local-cli:56ba7d652d4ee9c60198712a5035cec43c0a7fa9a7da58ef8937fef5e2d7418e",
        "native_request": "9ebe5058f497a1c34f96868313f474e5967dffd3839e8b13f7bc7f89fe272c82",
        "component_identities": "1f221ac9d01ced68ab3be069781671f99a62bcab3c99db20f1ac414209b70edd",
    },
    "local-cli/opencode": {
        "generation_settings_digest": "72290a7c72173e8e799ec3cf05e7559f475683b3564fc183b66875bd807f4725",
        "generation_options": "bd137dc29d9d5f6d404c547c93ec7dbec6733a42b2bc061ee971e278ef51afcc",
        "method_authority_digest": "7c9e699914e03d343da32c2c6562561ab415b1b5e19d909782abe1188f0bafb5",
        "v1_method_authority_digest": "3ad8ecd55c464395b07071e33e47520e41ce4689e231f88ea763aa85832f8652",
        "provider": "litellm:local-cli:197fc0584ec9fd4d81fadf4123953fd48059959f4a550ba8378dbc2999da742c",
        "native_request": "4cc908e2b3414e0a31998d39cc81fbf0a1750328bc24d880cec2846baafcac02",
        "component_identities": "5a7528ed0326a680ef724152eaee9fbda81746c036916650bbff0c3ec467e03d",
    },
}


@pytest.mark.parametrize("model", sorted(_PINNED))
def test_unrestricted_routes_keep_every_qualified_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str
) -> None:
    assert _observed(_compose(monkeypatch, tmp_path, model)) == _PINNED[model]
