"""Shared setup for the local offline-tuner tests: real SQLite, faked model I/O.

A local org is built the way the server builds one (``RequestContext`` over a
``DefaultConfigurator`` and SQLite in a temp directory). Its owner's sessions
are served a playbook with exposure receipts and then judged, so the evidence
snapshot, selection and freeze are the real local path. Only the physical model
dispatch is faked, at the lowest seam, and every network connection is refused.

All data is synthetic.
"""

from __future__ import annotations

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import socket
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import litellm
import pytest
from pydantic import BaseModel

from reflexio.models.api_schema.domain import (
    Interaction,
    Request,
    RetrievedLearning,
    UserPlaybook,
)
from reflexio.models.api_schema.retriever_schema import SearchUserPlaybookRequest
from reflexio.models.api_schema.service_schemas import (
    SessionOutcomeKind,
    SetSessionOutcomeRequest,
)
from reflexio.models.config_schema import (
    EMBEDDING_DIMENSIONS,
    APIKeyConfig,
    LLMConfig,
    OpenAIConfig,
    SearchMode,
)
from reflexio.server.api_endpoints.request_context import RequestContext
from reflexio.server.llm._native_model_ref import ENV_NATIVE_MODEL
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.services.configurator.configurator import DefaultConfigurator
from reflexio.server.services.local_offline_tuner import gates
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from reflexio.server.services.offline_tuner.exposure_receipts import (
    ExposureReceiptIssuer,
    receipt_project_id,
)
from reflexio.server.services.search_exposure import SearchExposureBatch
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.test_support.open_world_attempt_contract import GroundedTransport
from tests.server.llm.test_native_launch_identity import (
    own_launch_environment,
    set_home,
    stub_executable,
)

OWNER = "local-owner"
SESSIONS = 5
EMBEDDING = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)

#: Provider keys a subscription-login host CLI run must not see.
PROVIDER_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "MINIMAX_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "ZAI_API_KEY",
)


#: Codex allowance a host-CLI test reports unless it sets its own.
CODEX_ALLOWANCE_LEFT = 80.0


def idle_clock() -> float:
    """A clock past the idle window of every request a test just seeded.

    Scheduled turns run only after ``gates.IDLE_SECONDS`` without a request,
    and seeding writes requests stamped "now". The gates read this clock; the
    freeze keeps the real one, so the evidence is unchanged.
    """
    return time.time() + gates.IDLE_SECONDS + 60


def report_codex_allowance(
    monkeypatch: pytest.MonkeyPatch, remaining: float | None
) -> None:
    """Answer the gates' Codex allowance read without launching a CLI."""
    monkeypatch.setattr(
        gates, "read_codex_remaining_percent", lambda _route, **_kwargs: remaining
    )


def refuse_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the local tuner opened a network connection")

    monkeypatch.setattr(socket, "create_connection", refuse)


def host_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: str) -> str:
    """Own a host-CLI launch on a subscription login: no provider API keys."""
    model = f"local-cli/{host}"
    own_launch_environment(monkeypatch)
    for name in PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(ENV_NATIVE_MODEL, model)
    report_codex_allowance(monkeypatch, CODEX_ALLOWANCE_LEFT)
    set_home(monkeypatch, tmp_path / "home")
    for binary in ("claude", "codex", "opencode"):
        stub_executable(tmp_path / "bin", binary)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    return model


def _subclasses(cls: type) -> Iterator[type]:
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses(sub)


def _requested_model(client: Any, params: dict[str, Any]) -> type[BaseModel]:
    """The output model a request asks for, on either structured-output wire.

    A host CLI is handed the model class itself. A JSON-schema provider gets
    the provider wire form, so the class is the one (of those with the wire
    name) the client's own conversion turns into exactly that form. Bounded
    output models are built per request, so several may share a name.
    """
    response_format = params["response_format"]
    if isinstance(response_format, type):
        return response_format
    name = response_format["json_schema"]["name"]
    matches = [
        cls
        for cls in _subclasses(BaseModel)
        if cls.__name__ == name
        and any(
            client._provider_response_format(  # noqa: SLF001
                response_format=cls,
                model=params["model"],
                strict_response_format=strict,
            )
            == response_format
            for strict in (True, False)
        )
    ]
    assert matches, f"no output model renders as the requested {name}"
    return matches[-1]


def fake_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: str,
    provider: str,
    now: int,
) -> list[str]:
    """Answer every physical dispatch with a grounded reply; record the model.

    Replaces only ``LiteLLMClient._run_completion`` -- request building,
    guards, admission and the completion hooks above it all run unchanged.
    """
    grounded = GroundedTransport(called_at=now)
    dispatched: list[str] = []

    def dispatch(self: Any, params: dict[str, Any], deadline: Any) -> Any:
        del deadline
        dispatched.append(params["model"])
        answer = grounded.complete(
            messages=[SimpleNamespace(content=params["messages"][-1]["content"])],
            response_format=_requested_model(self, params),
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
        # Where each route's provenance arrives: the host-CLI bridge stamps its
        # route; LiteLLM labels an API provider's response with its family.
        response._hidden_params = (
            {"reflexio_provider": provider}
            if provider == "local-cli"
            else {"custom_llm_provider": provider}
        )
        return response

    monkeypatch.setattr(LiteLLMClient, "_run_completion", dispatch)
    return dispatched


def local_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    org_id: str,
    *,
    generation_model: str,
    api_key_config: APIKeyConfig | None = None,
    enabled: bool = True,
) -> Any:
    """A local org with the given generation model and the switch set.

    Returns:
        Any: A ``RequestContext`` whose ``storage`` is a ``SQLiteStorage``
        (typed ``Any`` so tests reach SQLite-only members without casts).
    """
    base_dir = str(tmp_path / "reflexio")
    configurator = DefaultConfigurator(org_id, base_dir=base_dir)
    config = configurator.get_config()
    config.llm_config = LLMConfig(generation_model_name=generation_model)
    config.api_key_config = api_key_config
    configurator.set_config(config)
    configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=enabled))
    monkeypatch.setattr(
        SQLiteStorage, "_get_embedding", lambda *_a, **_k: list(EMBEDDING)
    )
    context = RequestContext(org_id=org_id, storage_base_dir=base_dir)
    storage = context.storage
    assert isinstance(storage, SQLiteStorage)
    monkeypatch.setattr(
        storage.llm_client, "get_embedding", lambda *_a, **_k: list(EMBEDDING)
    )
    return context


#: The routes every local-tuner property is held on: each host CLI on its
#: subscription login, and an API-key provider.
ROUTES = (
    "local-cli/claude-code",
    "local-cli/codex",
    "local-cli/opencode",
    "gpt-4o-2024-08-06",
)


def route_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contexts: list[Any],
    route: str,
    *,
    prefix: str,
    enabled: bool = True,
) -> tuple[Any, list[str]]:
    """A local org on ``route``: a host CLI on a subscription login, or an API key.

    Returns:
        tuple[Any, list[str]]: The context and the list every faked physical
        dispatch appends its model to.
    """
    refuse_network(monkeypatch)
    if route.startswith("local-cli/"):
        model = host_cli(monkeypatch, tmp_path, route.removeprefix("local-cli/"))
        api_keys, provider = None, "local-cli"
    else:
        for name in PROVIDER_KEYS:
            monkeypatch.delenv(name, raising=False)
        model = route
        api_keys = APIKeyConfig(openai=OpenAIConfig(api_key="test-key"))
        provider = "openai"
    context = local_context(
        tmp_path,
        monkeypatch,
        f"{prefix}-{uuid4().hex}",
        generation_model=model,
        api_key_config=api_keys,
        enabled=enabled,
    )
    contexts.append(context)
    dispatched = fake_dispatch(monkeypatch, model=model, provider=provider, now=0)
    return context, dispatched


def _served(storage: SQLiteStorage, query: str) -> list[UserPlaybook]:
    return storage.search_user_playbooks(
        SearchUserPlaybookRequest(
            query=query, user_id=OWNER, search_mode=SearchMode.FTS
        )
    )


def seed_served_playbook(storage: Any) -> int:
    """One owned playbook, served with receipts in five sessions that failed.

    Returns:
        int: The incumbent's ``user_playbook_id``.
    """
    storage.save_user_playbooks(
        [
            UserPlaybook(
                user_id=OWNER,
                playbook_name="local-playbook",
                agent_version="v1",
                request_id="local-seed",
                content="Retry the call at once zqincumbent.",
                trigger="service unavailable",
            )
        ]
    )
    (seeded,) = _served(storage, "zqincumbent")
    issuer = ExposureReceiptIssuer(project_id=receipt_project_id)
    for index in range(1, SESSIONS + 1):
        session_id, request_id = f"local-session-{index}", f"local-request-{index}"
        (served,) = _served(storage, "zqincumbent")
        receipt = issuer.issue(
            SearchExposureBatch(
                org_id=storage.org_id,
                request_id=None,
                session_id=session_id,
                interaction_id=None,
                user_id=OWNER,
                user_playbooks=(served,),
            )
        )[served.user_playbook_id]
        with storage.commit_scope():
            storage.add_request(
                Request(request_id=request_id, user_id=OWNER, session_id=session_id)
            )
            storage.add_user_interactions_bulk(
                OWNER,
                [
                    Interaction(
                        user_id=OWNER,
                        request_id=request_id,
                        role="User",
                        content="The service is unavailable. Please fix it.",
                        embedding=list(EMBEDDING),
                    ),
                    Interaction(
                        user_id=OWNER,
                        request_id=request_id,
                        role="Assistant",
                        content="I retried immediately without checking the state.",
                        retrieved_learnings=[
                            RetrievedLearning(
                                kind="user_playbook",
                                learning_id=str(served.user_playbook_id),
                                exposure_receipt=receipt,
                            )
                        ],
                        embedding=list(EMBEDDING),
                    ),
                ],
                embeddings_prepared=True,
            )
        occurred_at = int(time.time())
        recorded = storage.record_session_outcome(
            SetSessionOutcomeRequest(
                session_id=session_id,
                outcome=SessionOutcomeKind.FAILURE,
                occurred_at=occurred_at,
            ),
            created_at=occurred_at,
            expected_context=storage.get_session_outcome_context(session_id),
        )
        assert recorded.recorded, recorded
    return seeded.user_playbook_id
