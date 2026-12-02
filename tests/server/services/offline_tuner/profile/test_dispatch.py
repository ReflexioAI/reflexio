"""Profile tuner dispatch across every model route a local install can use.

The store is an in-memory fake of ``ProfileTuningStore``; the switch is a real
``DefaultConfigurator`` on a temp directory, so "re-read the saved switch" reads
the saved file. Only the physical model dispatch is faked, at
``LiteLLMClient._run_completion`` -- request building, the completion hook and
provenance all run unchanged -- and every network connection is refused.

All data is synthetic.
"""

from __future__ import annotations

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

import contextlib
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import litellm
import pytest
from litellm.exceptions import (
    APIConnectionError,
    APIError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

from reflexio.models.api_schema.domain.entities import UserProfile
from reflexio.server.llm import ProviderRequestGuardError
from reflexio.server.llm._provider_concurrency import ProviderCapSaturatedError
from reflexio.server.llm.completion_io import _completion_io
from reflexio.server.llm.compute_admission import admit_external_compute
from reflexio.server.llm.litellm_client import (
    LiteLLMClient,
    LiteLLMClientError,
    LiteLLMConfig,
)
from reflexio.server.llm.providers.embedding_service_provider import (
    EmbeddingUnavailableError,
)
from reflexio.server.services.configurator.configurator import DefaultConfigurator
from reflexio.server.services.embedding_text import embedding_text
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
from reflexio.server.services.offline_tuner.profile.dispatch import (
    accept_profile_tuning_decision,
    dispatch_profile_tuning,
    parse_profile_tuning_reply,
    profile_tuning_messages,
    refused_before_answer,
)
from reflexio.server.services.offline_tuner.profile.method import (
    prepare_decision_request,
)
from reflexio.server.services.offline_tuner.profile.records import (
    MultiSourceProfileCorrection,
    ProfileTuningDispatchUnavailableError,
    ProfileTuningInput,
)
from tests.server.services.local_offline_tuner.support import (
    PROVIDER_KEYS,
    host_cli,
    refuse_network,
)

from .test_identity_golden import _selected

VECTOR = [0.25, 0.5, 0.75]


@dataclass(frozen=True)
class Route:
    model: str
    provider: str
    served: str
    key: str | None = None
    temperature: float = 0

    @property
    def host(self) -> str | None:
        return self.model.split("/", 1)[1] if self.provider == "local-cli" else None


ROUTES = [
    Route("openai/gpt-4o-mini", "openai", "gpt-4o-mini-2024-07-18", "OPENAI_API_KEY"),
    Route(
        "anthropic/claude-sonnet-4-5",
        "anthropic",
        "claude-sonnet-4-5-20250929",
        "ANTHROPIC_API_KEY",
    ),
    # Temperature-restricted: the shared client substitutes 1.0.
    Route("openai/gpt-5.5", "openai", "gpt-5.5", "OPENAI_API_KEY", temperature=1.0),
    Route(
        "gemini/gemini-3-pro-preview",
        "gemini",
        "gemini-3-pro-preview",
        "GEMINI_API_KEY",
        temperature=1.0,
    ),
    Route("local-cli/claude-code", "local-cli", "claude-opus-4-1"),
    Route("local-cli/codex", "local-cli", "gpt-5-codex"),
    Route("local-cli/opencode", "local-cli", "opencode-served-model"),
]


@dataclass
class FakeStore:
    """An in-memory ``ProfileTuningStore`` with the members dispatch uses."""

    reserve_result: bool = True
    on_reserve: Callable[[], None] | None = None
    scope_error: Exception | None = None
    reserved: list[str] = field(default_factory=list)
    scopes: list[str] = field(default_factory=list)
    finished: list[dict[str, Any]] = field(default_factory=list)
    released: list[str] = field(default_factory=list)
    in_scope: bool = False

    def reserve_profile_tuning(self, selected: ProfileTuningInput) -> bool:
        self.reserved.append(selected.packet.packet_id)
        if self.on_reserve is not None:
            self.on_reserve()
        return self.reserve_result

    @contextmanager
    def profile_tuning_dispatch_scope(
        self, selected: ProfileTuningInput
    ) -> Iterator[None]:
        assert self.reserved == [selected.packet.packet_id]
        if self.scope_error is not None:
            raise self.scope_error
        self.scopes.append(selected.packet.packet_id)
        self.in_scope = True
        try:
            yield
        finally:
            self.in_scope = False

    def finish_profile_tuning(
        self,
        selected: ProfileTuningInput,
        outcome: Any,
        *,
        embedding: Sequence[float] | None = None,
        served_model: str | None = None,
    ) -> bool:
        assert not self.in_scope
        assert self.reserved == [selected.packet.packet_id]
        self.finished.append(
            {"outcome": outcome, "embedding": embedding, "served_model": served_model}
        )
        return True

    def release_profile_tuning_reservation(self, selected: ProfileTuningInput) -> bool:
        assert not self.in_scope
        assert self.reserved == [selected.packet.packet_id]
        assert not self.finished
        self.released.append(selected.packet.packet_id)
        return True

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"dispatch must not call {name}")


@dataclass
class Harness:
    route: Route
    client: LiteLLMClient
    configurator: DefaultConfigurator
    saved_switch: DefaultConfigurator
    replies: list[str]
    failures: list[BaseException]
    calls: list[dict[str, Any]]
    embedded: list[str]
    store: FakeStore
    embed: Callable[[str], Sequence[float]]

    def run(self, selected: ProfileTuningInput | None = None, **kwargs: Any) -> Any:
        return dispatch_profile_tuning(
            self.store,  # type: ignore[arg-type]
            self.client,
            self.embed,
            selected or _selected(),
            configurator=self.configurator,
            **kwargs,
        )

    def switch_off(self) -> None:
        # A separate configurator on the same files: only a re-read sees it.
        self.saved_switch.set_offline_tuner_config(OfflineTunerConfig(enabled=False))


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content)
    return content


@pytest.fixture(params=ROUTES, ids=lambda route: route.model)
def harness(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Harness:
    route: Route = request.param
    for name in PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    if route.host is not None:
        assert host_cli(monkeypatch, tmp_path, route.host) == route.model
    else:
        assert route.key is not None
        monkeypatch.setenv(route.key, "test-key-not-real")
    refuse_network(monkeypatch)

    replies: list[str] = []
    failures: list[BaseException] = []
    calls: list[dict[str, Any]] = []

    def dispatch(_self: Any, params: dict[str, Any], _deadline: Any) -> Any:
        calls.append(params)
        if failures:
            raise failures.pop(0)
        if replies and replies[0] == TRANSIENT:
            replies.pop(0)
            raise InternalServerError(
                "upstream overloaded", llm_provider=route.provider, model=route.model
            )
        response = litellm.ModelResponse(
            model=route.served,
            choices=[
                {
                    "message": {"role": "assistant", "content": replies.pop(0)},
                    "finish_reason": "stop",
                }
            ],
            usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        )
        response._hidden_params = (
            {"reflexio_provider": "local-cli", "reflexio_served_model": route.served}
            if route.provider == "local-cli"
            else {"custom_llm_provider": route.provider}
        )
        return response

    monkeypatch.setattr(LiteLLMClient, "_run_completion", dispatch)

    base_dir = str(tmp_path / "reflexio")
    configurator = DefaultConfigurator("profile-dispatch-org", base_dir=base_dir)
    configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))
    saved_switch = DefaultConfigurator("profile-dispatch-org", base_dir=base_dir)
    embedded: list[str] = []

    def embed(text: str) -> list[float]:
        embedded.append(text)
        return list(VECTOR)

    return Harness(
        route=route,
        client=LiteLLMClient(LiteLLMConfig(model=route.model)),
        configurator=configurator,
        saved_switch=saved_switch,
        replies=replies,
        failures=failures,
        calls=calls,
        embedded=embedded,
        store=FakeStore(),
        embed=embed,
    )


def _evidence(role: str) -> list[str]:
    return [
        item.evidence_id for item in _selected().packet.evidence if item.role == role
    ]


def _repair(content: str = "Prefers coffee over tea", **overrides: Any) -> str:
    return json.dumps(
        {
            "action": "repair",
            "content": content,
            "evidence_ids": _evidence("user")[-1:],
            "reason": "The user switched to coffee.",
        }
        | overrides
    )


PRESERVE = json.dumps({"action": "preserve", "reason": "Still accurate."})
#: A queued reply that makes the fake provider fail with a retryable error.
TRANSIENT = "<transient provider error>"


def _assert_failed(h: Harness, result: Any) -> None:
    assert result.outcome == "failed"
    assert result.served_model == h.route.served
    assert len(h.calls) == 1
    assert h.store.finished == [
        {"outcome": "failed", "embedding": None, "served_model": h.route.served}
    ]
    assert h.embedded == ["profile tuner embedding probe"]


def test_repair_is_embedded_and_settled_with_the_served_model(h: Harness) -> None:
    h.replies.append(_repair())

    result = h.run()

    assert (result.outcome, result.served_model, result.saved) == (
        "repair",
        h.route.served,
        True,
    )
    assert len(h.calls) == 1
    (finished,) = h.store.finished
    correction = finished["outcome"]
    assert isinstance(correction, MultiSourceProfileCorrection)
    assert correction.content == "Prefers coffee over tea"
    assert finished["embedding"] == VECTOR
    assert finished["served_model"] == h.route.served
    projected = UserProfile.model_validate(
        _selected().packet.profiles[0].native
    ).model_copy(update={"content": "Prefers coffee over tea", "embedding": []})
    assert h.embedded == ["profile tuner embedding probe", embedding_text(projected)]
    # The request and the correction's embedding each ran inside the scope.
    assert len(h.store.scopes) == 2


def test_preserve_is_settled_with_the_served_model(h: Harness) -> None:
    h.replies.append(PRESERVE)

    result = h.run()

    assert (result.outcome, result.served_model) == ("preserve", h.route.served)
    assert h.store.finished == [
        {"outcome": "preserve", "embedding": None, "served_model": h.route.served}
    ]
    assert h.embedded == ["profile tuner embedding probe"]


def test_request_is_the_method_request_on_the_configured_model(h: Harness) -> None:
    h.replies.append(PRESERVE)

    h.run()

    (params,) = h.calls
    selected = _selected()
    expected = profile_tuning_messages(
        prepare_decision_request(
            selected.packet,
            identity="actor-" + selected.packet.packet_id,
            observation_time=selected.packet.cutoff,
            source_order=selected.source_order,
        )
    )
    assert [(m["role"], _text(m["content"])) for m in params["messages"]] == [
        (m["role"], m["content"]) for m in expected
    ]
    assert params["model"] == h.route.model
    assert params["temperature"] == h.route.temperature
    assert "response_format" not in params
    assert not params.get("tools")


@pytest.mark.parametrize(
    "reply",
    ["not json", '{"action": "preserve"}', '{"action": "delete", "reason": "x"}'],
    ids=["prose", "missing-reason", "unknown-action"],
)
def test_invalid_reply_fails_without_a_second_call(h: Harness, reply: str) -> None:
    # A second reply is queued: a retry or corrective turn would consume it.
    h.replies.extend([reply, PRESERVE])

    _assert_failed(h, h.run())
    assert h.replies == [PRESERVE]


def test_empty_reply_fails_without_a_second_call(h: Harness) -> None:
    h.replies.extend(["", PRESERVE])

    _assert_failed(h, h.run())
    assert h.replies == [PRESERVE]


def test_a_reissue_by_the_client_never_reaches_the_provider(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Whatever the shared client's retry policy becomes, one input is one
    # call: simulate a client that re-sends every request once.
    send = LiteLLMClient._completion_with_hard_timeout

    def resend(self: Any, params: dict[str, Any], hard_timeout: float) -> Any:
        send(self, params, hard_timeout)
        return send(self, params, hard_timeout)

    monkeypatch.setattr(LiteLLMClient, "_completion_with_hard_timeout", resend)
    h.replies.extend([PRESERVE, PRESERVE])

    result = h.run()

    assert (result.outcome, result.served_model) == ("failed", None)
    assert len(h.calls) == 1
    assert h.replies == [PRESERVE]


def test_provider_error_is_not_retried(h: Harness) -> None:
    h.replies.extend([TRANSIENT, PRESERVE])

    result = h.run()

    assert (result.outcome, result.served_model) == ("failed", None)
    assert len(h.calls) == 1
    assert h.replies == [PRESERVE]
    assert h.store.finished == [
        {"outcome": "failed", "embedding": None, "served_model": None}
    ]


@pytest.mark.parametrize("tag", ["json", ""])
def test_one_surrounding_fence_is_accepted(h: Harness, tag: str) -> None:
    h.replies.append(f"```{tag}\n{_repair()}\n```\n")

    result = h.run()

    assert result.outcome == "repair"
    assert h.store.finished[0]["served_model"] == h.route.served


@pytest.mark.parametrize(
    "reply",
    [
        f"```json\n{PRESERVE}\n```\n```json\n{PRESERVE}\n```",
        f"Here is my decision:\n```json\n{PRESERVE}\n```",
        f"```json\n{PRESERVE}\n```\nDone.",
        f"```json\n```json\n{PRESERVE}\n```\n```",
        f"```python\n{PRESERVE}\n```",
    ],
    ids=["two-fences", "prose-before", "prose-after", "nested", "other-language"],
)
def test_anything_but_one_fence_fails(h: Harness, reply: str) -> None:
    h.replies.extend([reply, PRESERVE])

    _assert_failed(h, h.run())
    assert h.replies == [PRESERVE]


@pytest.mark.parametrize(
    "evidence", ["assistant", "unknown"], ids=["non-user", "not-supplied"]
)
def test_uncited_evidence_fails(h: Harness, evidence: str) -> None:
    cited = _evidence("assistant") if evidence == "assistant" else ["evidence-x"]
    assert cited
    h.replies.append(_repair(evidence_ids=cited))

    _assert_failed(h, h.run())


@pytest.mark.parametrize(
    "content",
    [
        "Prefers tea over coffee",
        "  Prefers tea over coffee\n",
        "Prefers  tea\tover coffee",
        "   ",
    ],
    ids=["identical", "padded", "inner-whitespace", "blank"],
)
def test_no_op_repair_fails(h: Harness, content: str) -> None:
    h.replies.append(_repair(content))

    _assert_failed(h, h.run())


def _refusal(kind: str, route: Route) -> BaseException:
    """A provider failure of ``kind``, shaped the way LiteLLM raises it."""
    provider, model = route.provider, route.model
    if kind == "rate-limit":
        return RateLimitError("slow down", llm_provider=provider, model=model)
    if kind == "unavailable":
        return ServiceUnavailableError("down", llm_provider=provider, model=model)
    if kind == "overloaded":
        return APIError(529, "overloaded", llm_provider=provider, model=model)
    if kind == "cap-saturated":
        return ProviderCapSaturatedError("no permit")
    if kind == "timeout":
        return Timeout("timed out", model=model, llm_provider=provider)
    if kind == "gateway-timeout":
        return APIError(504, "gateway timeout", llm_provider=provider, model=model)
    if kind == "connection":
        return APIConnectionError("reset", llm_provider=provider, model=model)
    assert kind == "server-error"
    return InternalServerError("boom", llm_provider=provider, model=model)


@pytest.mark.parametrize("kind", ["rate-limit", "overloaded", "cap-saturated"])
def test_a_refusal_before_any_answer_releases_the_reservation(
    h: Harness, kind: str
) -> None:
    """Retry later: the packet is not spent on a provider that said no."""
    h.failures.append(_refusal(kind, h.route))
    h.replies.append(PRESERVE)

    result = h.run()

    assert (result.outcome, result.served_model, result.saved) == (
        "released",
        None,
        True,
    )
    assert len(h.calls) == 1
    assert h.store.released == [_selected().packet.packet_id]
    assert h.store.finished == []


@pytest.mark.parametrize(
    # LiteLLM can report an ambiguous upstream 500 as a 503.
    "kind",
    ["unavailable", "timeout", "gateway-timeout", "connection", "server-error"],
)
def test_an_ambiguous_provider_failure_stays_terminal(h: Harness, kind: str) -> None:
    """The provider may have read the request: the packet is spent."""
    h.failures.append(_refusal(kind, h.route))

    result = h.run()

    assert (result.outcome, result.served_model) == ("failed", None)
    assert h.store.released == []
    assert h.store.finished == [
        {"outcome": "failed", "embedding": None, "served_model": None}
    ]


class _WalkingClient:
    """A client whose walk sends ``first`` and then tries one more attempt.

    The walk's final error is built from the second attempt alone, the way
    a fallback or credential-retry rung reports it, so the first physical
    call's failure is not in its chain.
    """

    def __init__(self, first: BaseException, second: str) -> None:
        self.first, self.second, self.sent = first, second, 0

    def generate_chat_response_with_provenance(self, *_: Any, **__: Any) -> Any:
        hook = _completion_io.get()
        assert hook is not None

        def send() -> Any:
            self.sent += 1
            raise self.first

        # The walk moves on to its next attempt.
        with contextlib.suppress(BaseException):
            hook({}, 1.0, send)
        if self.second == "cap-saturated":
            raise LiteLLMClientError("walk exhausted") from ProviderCapSaturatedError(
                "no permit"
            )
        try:
            hook({}, 1.0, send)
        except ProviderRequestGuardError as vetoed:
            raise vetoed from None
        raise AssertionError("the dispatcher sends one physical call")


@pytest.mark.parametrize(
    ("first", "second", "released"),
    [
        # A sent request timed out; the next rung found the cap full.
        ("timeout", "cap-saturated", False),
        # The only request sent was refused; its credential retry was vetoed.
        ("rate-limit", "credential-retry", True),
        ("timeout", "credential-retry", False),
    ],
)
def test_release_is_decided_by_the_physical_call(
    h: Harness, first: str, second: str, released: bool
) -> None:
    client = _WalkingClient(_refusal(first, h.route), second)
    h.client = client  # type: ignore[assignment]

    result = h.run()

    assert client.sent == 1
    assert result.outcome == ("released" if released else "failed")
    assert bool(h.store.released) is released


def test_a_correction_the_store_rejects_is_settled_failed(h: Harness) -> None:
    """A wrong-size vector must not leave the packet reserved forever."""
    h.replies.append(_repair())
    rejected: list[Any] = []
    finish = h.store.finish_profile_tuning

    def strict_finish(selected: Any, outcome: Any, **kwargs: Any) -> bool:
        if not isinstance(outcome, str):
            rejected.append(outcome)
            raise ValueError("Profile tuner correction requires a 4-dim embedding")
        return finish(selected, outcome, **kwargs)

    h.store.finish_profile_tuning = strict_finish  # type: ignore[method-assign]

    result = h.run()

    assert len(rejected) == 1
    assert (result.outcome, result.served_model) == ("failed", h.route.served)
    assert h.store.finished == [
        {"outcome": "failed", "embedding": None, "served_model": h.route.served}
    ]


def test_a_refusal_after_an_answer_stays_terminal(h: Harness) -> None:
    """The embedding provider refuses after the model answered: no retry."""
    h.replies.append(_repair())
    probes = 0

    def embed(text: str) -> list[float]:
        nonlocal probes
        probes += 1
        if probes > 1:
            raise LiteLLMClientError("embedding refused") from _refusal(
                "rate-limit", h.route
            )
        return list(VECTOR)

    h.embed = embed

    result = h.run()

    assert (result.outcome, result.served_model) == ("failed", h.route.served)
    assert h.store.released == []
    assert h.store.finished == [
        {"outcome": "failed", "embedding": None, "served_model": h.route.served}
    ]


@pytest.mark.parametrize(
    ("error_type", "status", "released"),
    [
        ("RateLimitError", None, True),
        ("ServiceUnavailableError", None, False),
        (None, 503, False),
        (None, 429, True),
        (None, 529, True),
        ("Timeout", None, False),
        ("APIConnectionError", None, False),
        ("InternalServerError", None, False),
        (None, 504, False),
    ],
)
def test_refusal_is_read_across_the_subprocess_boundary(
    error_type: str | None, status: int | None, released: bool
) -> None:
    """A subprocess call keeps only the upstream type name and status."""
    error = LiteLLMClientError(
        "provider failed", upstream_error_type=error_type, upstream_status_code=status
    )
    assert refused_before_answer(error) is released


def test_switch_off_between_reserve_and_dispatch_releases_the_packet(
    h: Harness,
) -> None:
    """No model was asked, so the packet is not spent: a later run decides it."""
    h.store.on_reserve = h.switch_off
    h.replies.append(PRESERVE)

    result = h.run()

    assert (result.outcome, result.served_model, result.saved) == (
        "released",
        None,
        True,
    )
    assert h.calls == []
    assert h.store.finished == []
    assert h.store.released == [_selected().packet.packet_id]


def test_stop_flag_between_reserve_and_dispatch_releases_the_packet(
    h: Harness,
) -> None:
    stop = False

    def reserve() -> None:
        nonlocal stop
        stop = True

    h.store.on_reserve = reserve
    h.replies.append(PRESERVE)

    result = h.run(should_stop=lambda: stop)

    assert result.outcome == "released"
    assert h.calls == []
    assert h.store.finished == []
    assert h.store.released == [_selected().packet.packet_id]


def test_reserve_false_makes_no_call(h: Harness) -> None:
    h.store.reserve_result = False
    h.replies.append(PRESERVE)

    result = h.run()

    assert (result.outcome, result.refusal) == ("refused", "not_reserved")
    assert h.calls == []
    assert h.store.finished == []


def test_disabled_switch_reserves_nothing(h: Harness) -> None:
    h.switch_off()

    result = h.run()

    assert (result.outcome, result.refusal) == ("refused", "offline_tuner_disabled")
    assert h.store.reserved == [] and h.calls == []


@pytest.mark.parametrize("failure", ["empty", "unavailable", "provider-error"])
def test_no_embedding_provider_refuses_before_reserving(
    h: Harness, failure: str
) -> None:
    def embed(_text: str) -> list[float]:
        if failure == "unavailable":
            raise EmbeddingUnavailableError("no embedding provider")
        if failure == "provider-error":
            # What a hosted embedding endpoint's timeout or bad key raises.
            raise LiteLLMClientError("embedding request failed")
        return []

    h.embed = embed

    result = h.run()

    assert (result.outcome, result.refusal) == ("refused", "needs_embeddings")
    assert h.store.reserved == [] and h.calls == []


def test_unavailable_reservation_is_settled_without_a_call(h: Harness) -> None:
    h.store.scope_error = ProfileTuningDispatchUnavailableError("evidence changed")

    result = h.run()

    assert result.outcome == "not_dispatched"
    assert h.calls == []
    assert h.store.finished[0] == {
        "outcome": "failed",
        "embedding": None,
        "served_model": None,
    }


def test_switch_off_while_entering_the_embedding_scope_sends_nothing(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    enter = FakeStore.profile_tuning_dispatch_scope

    @contextmanager
    def scope(self: FakeStore, selected: ProfileTuningInput) -> Iterator[None]:
        if self.scopes:  # the second scope: the correction's embedding
            h.switch_off()
        with enter(self, selected):
            yield

    monkeypatch.setattr(FakeStore, "profile_tuning_dispatch_scope", scope)
    h.replies.append(_repair())

    result = h.run()

    assert (result.outcome, result.served_model) == ("failed", h.route.served)
    assert h.embedded == ["profile tuner embedding probe"]
    assert h.store.finished[0]["outcome"] == "failed"


def test_switch_off_during_the_embedding_probe_reserves_nothing(h: Harness) -> None:
    def embed(_text: str) -> list[float]:
        h.switch_off()
        return list(VECTOR)

    h.embed = embed

    result = h.run()

    assert (result.outcome, result.refusal) == ("refused", "offline_tuner_disabled")
    assert h.store.reserved == [] and h.calls == []


def test_a_response_the_client_rejects_still_records_its_model(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The client accepts a response only within its deadline; one that comes
    # back too late was still served by the provider.
    from reflexio.server.llm import _litellm_text_generation as generation

    real = generation.time.monotonic
    h.replies.append(PRESERVE)
    # The fixture's fake, called with ``self`` once patched onto the class.
    dispatch: Any = LiteLLMClient._run_completion

    def slow(self: Any, params: dict[str, Any], deadline: Any) -> Any:
        response = dispatch(self, params, deadline)
        # Every later clock read is past every deadline.
        monkeypatch.setattr(generation.time, "monotonic", lambda: real() + 10_000)
        return response

    monkeypatch.setattr(LiteLLMClient, "_run_completion", slow)

    result = h.run()

    assert (result.outcome, result.served_model) == ("failed", h.route.served)
    assert h.store.finished[0]["served_model"] == h.route.served


def test_switch_off_during_embedding_capacity_wait_sends_nothing(h: Harness) -> None:
    uploaded: list[str] = []

    def embed(text: str) -> list[float]:
        if text != "profile tuner embedding probe":
            # The transport waited for a provider slot; the switch went off.
            h.switch_off()
        admit_external_compute()
        uploaded.append(text)
        return list(VECTOR)

    h.embed = embed
    h.replies.append(_repair())

    result = h.run()

    assert (result.outcome, result.served_model) == ("failed", h.route.served)
    assert uploaded == ["profile tuner embedding probe"]
    assert h.store.finished[0]["outcome"] == "failed"


def test_switch_off_while_the_probe_waits_sends_nothing(h: Harness) -> None:
    sent: list[str] = []

    def embed(text: str) -> list[float]:
        h.switch_off()  # while the transport waited for a provider slot
        admit_external_compute()
        sent.append(text)
        return list(VECTOR)

    h.embed = embed

    result = h.run()

    assert (result.outcome, result.refusal) == ("refused", "offline_tuner_disabled")
    assert sent == [] and h.store.reserved == []


def test_the_clients_output_cap_is_sent(h: Harness) -> None:
    h.client = LiteLLMClient(LiteLLMConfig(model=h.route.model, max_tokens=321))
    h.replies.append(PRESERVE)

    h.run()

    (params,) = h.calls
    assert params["max_tokens"] == 321


def test_correction_without_a_vector_fails(h: Harness) -> None:
    vectors = [list(VECTOR), []]
    h.embed = lambda _text: vectors.pop(0)
    h.replies.append(_repair())

    result = h.run()

    assert (result.outcome, result.served_model) == ("failed", h.route.served)
    assert h.store.finished[0]["outcome"] == "failed"


@pytest.mark.parametrize(
    "cited", [_evidence("assistant"), ["evidence-x"]], ids=["non-user", "unknown"]
)
def test_accept_requires_user_evidence(cited: list[str]) -> None:
    selected = _selected()
    prepared = prepare_decision_request(
        selected.packet,
        identity="actor",
        observation_time=selected.packet.cutoff,
        source_order=selected.source_order,
    )
    accepted = accept_profile_tuning_decision(prepared, _repair())
    assert accepted.action == "repair"

    with pytest.raises(ValueError):
        accept_profile_tuning_decision(prepared, _repair(evidence_ids=cited))


# ``h`` is the per-route harness; the short name keeps the matrix readable.
@pytest.fixture
def h(harness: Harness) -> Harness:
    return harness


@pytest.mark.parametrize(
    ("reply", "decoded"),
    [
        ('{"a": 1}', {"a": 1}),
        ('  {"a": 1}\n', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('```\n{"a": 1}\n```', {"a": 1}),
        ('\n```json\n{"a": 1}\n```\n', {"a": 1}),
    ],
)
def test_parse_accepts_bare_json_and_one_fence(reply: str, decoded: Any) -> None:
    assert parse_profile_tuning_reply(reply) == decoded


@pytest.mark.parametrize(
    "reply",
    [
        '```json\n{"a": 1}\n```\n```json\n{"a": 1}\n```',
        'Answer:\n```json\n{"a": 1}\n```',
        '```json {"a": 1}```',
        '```JSON\n{"a": 1}\n```',
        '```json\n{"a": 1}',
        '{"action": "preserve", "action": "repair"}',
    ],
)
def test_parse_rejects_everything_else(reply: str) -> None:
    with pytest.raises(ValueError):
        parse_profile_tuning_reply(reply)


# ---------------------------------------------------------------------------
# The host's call gate and settle seams
# ---------------------------------------------------------------------------


class _GateClosedError(ProviderRequestGuardError):
    """A host gate's refusal: nothing was sent."""


def test_a_call_gate_sends_the_one_call(h: Harness) -> None:
    seen: list[tuple[str, float]] = []

    def gate(params: dict[str, Any], hard_timeout: float, send: Any) -> Any:
        seen.append((params["model"], hard_timeout))
        return send.within(hard_timeout)

    h.replies.append(PRESERVE)

    result = h.run(call_gate=gate)

    assert result.outcome == "preserve"
    assert len(seen) == 1 and len(h.calls) == 1
    assert seen[0][0] == h.calls[0]["model"]


def test_a_call_gate_refusal_sends_nothing_and_releases_the_packet(
    h: Harness,
) -> None:
    offered: list[str] = []

    def gate(params: dict[str, Any], hard_timeout: float, send: Any) -> Any:
        del hard_timeout, send
        offered.append(params["model"])
        raise _GateClosedError("the daily cap is reached; nothing was sent")

    h.replies.append(PRESERVE)

    result = h.run(call_gate=gate)

    assert (result.outcome, result.saved) == ("released", True)
    assert h.calls == [], "a refused call reached the provider"
    assert len(offered) == 1, "a refused call was offered to the gate again"
    assert h.store.released == [_selected().packet.packet_id]
    assert h.store.finished == []


def test_a_failure_after_the_gate_sent_stays_terminal(h: Harness) -> None:
    """Only a refusal BEFORE sending releases; a sent call that fails is judged
    by its own failure, as without a gate."""
    h.failures.append(RuntimeError("the provider broke mid-call"))

    result = h.run(call_gate=lambda _params, _timeout, send: send())

    assert result.outcome == "failed"
    assert len(h.calls) == 1
    assert h.store.released == []


def test_settle_takes_every_decided_answer_and_the_store_every_failure(
    h: Harness,
) -> None:
    handed: list[Any] = []

    def settle(selected: Any, outcome: Any, **kwargs: Any) -> bool:
        handed.append((outcome, kwargs))
        return True

    h.replies.append(_repair())
    repaired = h.run(settle=settle)

    assert (repaired.outcome, repaired.saved) == ("repair", True)
    ((correction, kwargs),) = handed
    assert isinstance(correction, MultiSourceProfileCorrection)
    assert kwargs == {"embedding": VECTOR, "served_model": h.route.served}
    assert h.store.finished == []

    # A failure is settled in the store, never handed onward.
    h.store.reserved.clear()
    h.replies.append("not json")
    failed = h.run(settle=settle)

    assert failed.outcome == "failed"
    assert len(handed) == 1
    assert [item["outcome"] for item in h.store.finished] == ["failed"]


def test_a_refused_call_is_never_offered_to_the_gate_again() -> None:
    """A client that re-issued the call after a gate refusal sends nothing."""
    from reflexio.server.services.offline_tuner.profile.dispatch import _OneCall

    offered: list[int] = []
    sent: list[int] = []

    def gate(params: dict[str, Any], hard_timeout: float, send: Any) -> Any:
        del params, hard_timeout, send
        offered.append(1)
        raise _GateClosedError("closed")

    call = _OneCall(lambda: True, gate)
    for _ in range(2):
        with pytest.raises(ProviderRequestGuardError):
            call.admit({}, 1.0, lambda: sent.append(1))

    assert (offered, sent, call.dispatched) == ([1], [], False)
