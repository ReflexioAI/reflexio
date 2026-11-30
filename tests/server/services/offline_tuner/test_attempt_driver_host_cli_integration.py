"""A host-CLI generation route runs a whole attempt: freeze, run, complete.

A ``local-cli/<host>`` route delegates its model and its context window to the
host CLI, so LiteLLM's catalogue has no entry for it. This drives the real
driver on SQLite -- the real builder, the real ``_LiteLLMOpenWorldModelClient``
and the real runner -- with only the CLI process itself faked at the lowest
dispatch seam, and no provider key in the environment.
"""

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import litellm
import pytest

from reflexio.models.config_schema import EMBEDDING_DIMENSIONS
from reflexio.server.llm._native_model_ref import ENV_NATIVE_MODEL
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.services.offline_tuner import attempt_driver as driver
from reflexio.server.services.offline_tuner.evidence.compaction import CompactionError
from reflexio.server.services.offline_tuner.evidence.native_capacity import (
    verified_native_context,
)
from reflexio.server.services.offline_tuner.evidence.open_world_store import (
    OpenWorldEvidenceBundleStore,
)
from reflexio.server.services.offline_tuner.evidence.shared_compaction_checkpoint import (
    PROTOCOL_KEY,
)
from reflexio.server.services.playbook.publication import (
    incumbent_user_playbook_semantic_digest,
)
from reflexio.test_support.open_world_attempt_contract import (
    GroundedTransport,
    _events,
)
from reflexio.test_support.open_world_exposure_contract import _owned_playbook
from tests.server.llm.test_native_launch_identity import (
    own_launch_environment,
    set_home,
    stub_executable,
)
from tests.server.services.storage.test_open_world_port_contract import (
    port_harness as port_harness,
)

_PROVIDER_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "MINIMAX_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "ZAI_API_KEY",
)


class _Embedding:
    def get_embedding(
        self, text: str, model: str | None = None, dimensions: int | None = None
    ) -> list[float]:
        del text, model, dimensions
        return [0.25] * EMBEDDING_DIMENSIONS


def _host_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: str) -> str:
    """Own the launch: target, HOME, cwd, the host binaries, and no API keys."""
    model = f"local-cli/{host}"
    own_launch_environment(monkeypatch)
    for name in _PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(ENV_NATIVE_MODEL, model)
    set_home(monkeypatch, tmp_path / "home")
    for binary in ("claude", "codex", "opencode"):
        stub_executable(tmp_path / "bin", binary)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.chdir(tmp_path)
    return model


def _fake_cli(monkeypatch: pytest.MonkeyPatch, model: str, *, now: int) -> list[str]:
    """Answer every physical dispatch as the host CLI would, grounded.

    The lowest seam: the transport's reviewed request building, guards and
    served-model admission all run unchanged.
    """
    grounded = GroundedTransport(called_at=now)
    dispatched: list[str] = []

    def dispatch(self: Any, params: dict[str, Any], deadline: Any) -> Any:
        del self, deadline
        dispatched.append(params["model"])
        # The transport hands the CLI its reviewed structured-output schema.
        schema = params["response_format"]
        answer = grounded.complete(
            messages=[SimpleNamespace(content=params["messages"][-1]["content"])],
            response_format=schema,
        )
        response = litellm.ModelResponse(
            model=model,
            choices=[
                {
                    "message": {
                        "role": "assistant",
                        "content": answer.value.model_dump_json(),
                    },
                    "finish_reason": "stop",
                }
            ],
            usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        )
        response._hidden_params = {"reflexio_provider": "local-cli"}
        return response

    monkeypatch.setattr(LiteLLMClient, "_run_completion", dispatch)
    return dispatched


def _seed(harness: Any) -> tuple[Any, Any]:
    """One owned playbook and five failed sessions that served it."""
    storage = harness.storage
    owner = f"owner-{harness.now()}"
    playbook = _owned_playbook(harness, owner)
    incumbent = storage.get_user_playbook_by_id(playbook.user_playbook_id)
    assert incumbent is not None and incumbent.content
    subject_ref = harness.register_subject(owner)
    snapshot = _events(storage, incumbent, subject_ref, at=harness.now())
    served = incumbent_user_playbook_semantic_digest(
        content_digest=sha256(incumbent.content.encode()).hexdigest(),
        trigger=incumbent.trigger,
    )
    snapshot = replace(
        snapshot,
        events=tuple(
            replace(event, served_semantic_digest=served) for event in snapshot.events
        ),
    )
    return incumbent, snapshot


@pytest.mark.parametrize("host", ["codex", "claude-code"])
def test_a_host_cli_route_completes_an_attempt_without_a_catalogue_entry(
    port_harness: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    host: str,
) -> None:
    model = _host_cli(monkeypatch, tmp_path, host)
    # The precondition this test exists for: no verified catalogue context.
    with pytest.raises(CompactionError, match="verified"):
        verified_native_context(model)
    storage = port_harness.storage
    now = port_harness.now()
    incumbent, snapshot = _seed(port_harness)
    monkeypatch.setattr(
        storage, "load_open_world_evidence_snapshot", lambda **_kwargs: snapshot
    )
    dispatched = _fake_cli(monkeypatch, model, now=now)

    pipeline = driver.build_open_world_pipeline(
        org_id=storage.org_id,
        storage=storage,
        prompt_manager=cast(Any, None),
        embedding_model_resolver=lambda: "test-provider/test-embedding-model",
        generation_client=LiteLLMClient(
            LiteLLMConfig(model=model, max_tokens=512, fallback_models=[])
        ),
        embedding_client=_Embedding(),
        clock=lambda: now,
        _authorization=driver._IN_PROCESS_SEAM_TOKEN,
    )
    freeze = driver.freeze_open_world_attempt(
        org_id=storage.org_id,
        storage=storage,
        user_playbook_id=incumbent.user_playbook_id,
        now=now,
        compaction_model=driver.resolve_compaction_model(pipeline),
        generation_model=driver.resolve_generation_model(pipeline),
    )

    def _no_project() -> str:
        raise AssertionError("an attempt that compacts nothing asks no project")

    result = driver.complete_open_world_attempt(
        pipeline=pipeline,
        storage=storage,
        freeze=freeze,
        project_id=_no_project,
        now=lambda: now,
    )

    assert result.decision == "accept", result
    assert result.terminal_reason is None
    assert result.published is True
    # The route owns its capacity, so the attempt froze without the shared
    # compaction protocol that would price requests against a catalogue.
    metadata = json.loads(freeze.frozen.job.metadata_json or "{}")
    assert PROTOCOL_KEY not in metadata
    assert dispatched and set(dispatched) == {model}


@pytest.mark.parametrize(
    "generation_model", [None, "minimax/MiniMax-M2.7", "gpt-4o-2024-08-06"]
)
def test_a_catalogue_route_freezes_exactly_as_before(
    port_harness: Any, monkeypatch: pytest.MonkeyPatch, generation_model: str | None
) -> None:
    """A route with a catalogue context keeps the shared protocol, unchanged.

    The freeze is compared with one taken straight through the store, which
    is what every attempt froze as before the generation route was consulted.
    """
    storage = port_harness.storage
    now = port_harness.now()
    incumbent, snapshot = _seed(port_harness)
    monkeypatch.setattr(
        storage, "load_open_world_evidence_snapshot", lambda **_kwargs: snapshot
    )

    freeze = driver.freeze_open_world_attempt(
        org_id=storage.org_id,
        storage=storage,
        user_playbook_id=incumbent.user_playbook_id,
        now=now,
        generation_model=generation_model,
    )

    metadata = json.loads(freeze.frozen.job.metadata_json or "{}")
    assert metadata[PROTOCOL_KEY] == "shared-session-compaction-v1"
    expected = OpenWorldEvidenceBundleStore._metadata_json(
        freeze.frozen.bundle, shared_compaction=True
    )
    assert freeze.frozen.job.metadata_json == expected
