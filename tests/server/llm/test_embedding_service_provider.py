from __future__ import annotations

import json
import threading
import time
from typing import Any
from unittest.mock import Mock

import httpx
import pytest

from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.llm.providers import embedding_service_provider as provider
from reflexio.server.llm.providers.embedding_service_provider import (
    CUSTOM_EMBEDDING_MODEL,
    EmbeddingUnavailableError,
    embedding_provider_mode,
    get_service_embeddings,
    remote_inference_service_configured,
    resolve_inference_service_capabilities,
    resolve_service_configured_model,
    resolve_service_configured_reranker_model,
)


class _Response:
    def __init__(self, body: dict[str, Any], status_code: int = 200) -> None:
        self._body = body
        self.status_code = status_code
        self.request = httpx.Request("GET", "http://inference/health")
        self.text = str(body)
        self.headers = httpx.Headers()

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "failed",
                request=self.request,
                response=httpx.Response(self.status_code, request=self.request),
            )

    def json(self) -> dict[str, Any]:
        return self._body


@pytest.fixture(autouse=True)
def _isolate_response_guidance():
    provider._embedding_batch_guidance.cache_clear()
    yield
    provider._embedding_batch_guidance.cache_clear()


def _reset_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provider, "_configured_model_cache", {})


@pytest.mark.parametrize(
    "active_search,prefix,priority,budget",
    [
        (False, "passage: ", "bulk", 30000),
        (False, "query: ", "interactive", 2000),
        (True, "passage: ", "interactive", 250),
    ],
)
def test_cpu_bulk_budget_never_extends_searches(
    monkeypatch, active_search, prefix, priority, budget
):
    monkeypatch.setenv("REFLEXIO_EMBEDDING_BULK_TIMEOUT_MS", "30000")
    monkeypatch.setattr(
        provider, "current", lambda: object() if active_search else None
    )
    monkeypatch.setattr(
        provider,
        "remaining",
        lambda timeout: min(timeout, 0.25) if active_search else timeout,
    )
    client = Mock()
    client.post.return_value = _Response(
        {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}
    )
    monkeypatch.setattr(provider, "_http_client", lambda: client)
    assert provider._post_embedding_batch(
        "http://inference/v1/embeddings",
        model="custom",
        texts=[prefix + "example"],
        dimensions=None,
        timeout=2,
        mode="internal_service",
    ) == [[1.0, 0.0]]
    payload = client.post.call_args.kwargs["json"]
    assert payload["priority"] == priority
    assert payload["timeout_ms"] == budget
    assert client.post.call_args.kwargs["timeout"] == budget / 1000


def test_local_models_always_route_to_separate_service(monkeypatch) -> None:
    monkeypatch.delenv("REFLEXIO_EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("REFLEXIO_EMBEDDING_SERVICE_URL", raising=False)

    assert embedding_provider_mode("local/minilm-l6-v2") == "local_service"
    assert embedding_provider_mode("local/nomic-embed-text-v1.5") == "local_service"
    assert embedding_provider_mode(CUSTOM_EMBEDDING_MODEL) == "local_service"


def test_whitespace_service_url_is_treated_as_unset(monkeypatch) -> None:
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "  \t")
    monkeypatch.delenv("REFLEXIO_EMBEDDING_PROVIDER", raising=False)

    assert embedding_provider_mode(CUSTOM_EMBEDDING_MODEL) == "local_service"
    assert remote_inference_service_configured() is False


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:8072", False),
        ("http://[::1]:8072", False),
        ("http://localhost:8072", False),
        ("http://inference.internal:8089", True),
    ],
)
def test_remote_inference_service_detection(
    monkeypatch, url: str, expected: bool
) -> None:
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", url)

    assert remote_inference_service_configured() is expected


def test_removed_inprocess_mode_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "inprocess")

    with pytest.raises(EmbeddingUnavailableError, match="Invalid"):
        embedding_provider_mode("local/minilm-l6-v2")


def test_explicit_cloud_models_bypass_configured_service(monkeypatch) -> None:
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")

    assert embedding_provider_mode("text-embedding-3-small") == "cloud"


def test_cloud_embedding_configuration_still_routes_custom_to_shared_service(
    monkeypatch,
) -> None:
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "cloud")
    monkeypatch.delenv("REFLEXIO_EMBEDDING_SERVICE_URL", raising=False)

    assert embedding_provider_mode(CUSTOM_EMBEDDING_MODEL) == "local_service"
    assert embedding_provider_mode("text-embedding-3-small") == "cloud"


def test_one_health_request_caches_both_models(monkeypatch) -> None:
    calls = 0

    class _Client:
        def get(self, *_args, **_kwargs) -> _Response:
            nonlocal calls
            calls += 1
            return _Response(
                {
                    "configured_model": "local/multilingual-e5-small",
                    "configured_reranker_model": (
                        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
                    ),
                    "reranker_enabled": True,
                    "reranker_ready": True,
                }
            )

    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")
    monkeypatch.delenv("REFLEXIO_EMBEDDING_PROVIDER", raising=False)
    _reset_cache(monkeypatch)
    monkeypatch.setattr(provider, "_http_client", lambda: _Client())

    assert resolve_service_configured_model() == "local/multilingual-e5-small"
    assert resolve_service_configured_reranker_model() == (
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    )
    capabilities = resolve_inference_service_capabilities()
    assert capabilities.reranker_ready is True
    assert calls == 1


@pytest.mark.parametrize(
    "hint,override,prefix,expected",
    [
        ({"bulk": 34, "interactive": 16}, None, "passage: ", [34, 6]),
        ({"bulk": 34, "interactive": 16}, "", "query: ", [16, 16, 8]),
        ({"bulk": 8, "interactive": 16}, None, "query: ", [16, 16, 8]),
        ({"bulk": 34, "interactive": 16}, None, ("query: ", "passage: "), [32, 8]),
        ({"bulk": 34, "interactive": 16}, "10", "passage: ", [10] * 4),
        ({"bulk": True, "interactive": "16"}, None, "passage: ", [32, 8]),
        (None, None, "passage: ", [32, 8]),
    ],
)
def test_embedding_request_sizes_use_the_cached_receiver_contract(
    monkeypatch, hint, override, prefix, expected
):
    _reset_cache(monkeypatch)
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")
    if override is None:
        monkeypatch.delenv(
            "REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", raising=False
        )
    else:
        monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", override)
    posted = []
    texts = [
        f"{prefix if isinstance(prefix, str) else prefix[i >= 32]}{i}"
        for i in range(40)
    ]

    def receive(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "configured_model": CUSTOM_EMBEDDING_MODEL,
                    "preferred_embedding_batch_sizes": hint,
                },
            )
        payload = json.loads(request.content)
        chunk = payload["input"]
        posted.append(len(chunk))
        assert payload["priority"] == (
            "interactive" if chunk[0].startswith("query: ") else "bulk"
        )
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [float(text.split()[-1])]}
                    for i, text in enumerate(chunk)
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        monkeypatch.setattr(provider, "_http_client", lambda: client)
        resolve_inference_service_capabilities()
        assert get_service_embeddings(texts, model=CUSTOM_EMBEDDING_MODEL) == [
            [float(i)] for i in range(40)
        ]
    assert posted == expected


def test_explicit_model_learns_batch_guidance_without_health(monkeypatch):
    from reflexio.embedding_requests import PREFERRED_EMBEDDING_BATCH_SIZE_HEADER

    _reset_cache(monkeypatch)
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "local_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://explicit-receiver")
    monkeypatch.delenv(
        "REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", raising=False
    )
    model = "local/minilm-l6-v2"
    texts = [str(index) for index in range(12)]
    posted = []
    advertise = True

    def receive(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        payload = json.loads(request.content)
        batch = payload["input"]
        posted.append((payload["model"], payload["priority"], len(batch)))
        return httpx.Response(
            200,
            headers={PREFERRED_EMBEDDING_BATCH_SIZE_HEADER: "4"} if advertise else {},
            json={
                "data": [
                    {"index": index, "embedding": [float(text)]}
                    for index, text in enumerate(batch)
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        monkeypatch.setattr(provider, "_http_client", lambda: client)
        expected = [[float(index)] for index in range(12)]
        assert get_service_embeddings(texts, model=model) == expected
        assert posted == [(model, "bulk", 12)]
        assert get_service_embeddings(texts, model=model) == expected
        assert posted[1:] == [(model, "bulk", 4)] * 3
        assert get_service_embeddings(texts, model=model, purpose="query") == expected
        assert posted[-1] == (model, "interactive", 12)
        other = "local/independent"
        assert get_service_embeddings(texts, model=other) == expected
        assert posted[-1] == (other, "bulk", 12)
        monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", "5")
        before = len(posted)
        assert get_service_embeddings(texts, model=model) == expected
        assert posted[before:] == [(model, "bulk", size) for size in (5, 5, 2)]
        monkeypatch.delenv("REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST")
        advertise = False
        before = len(posted)
        assert get_service_embeddings(texts, model=model) == expected
        assert posted[before:] == [(model, "bulk", 4)] * 3
        assert get_service_embeddings(texts, model=model) == expected
        assert posted[-1] == (model, "bulk", 12)


def test_withdrawing_response_guidance_does_not_restore_initial_health_hint(
    monkeypatch,
):
    from reflexio.embedding_requests import PREFERRED_EMBEDDING_BATCH_SIZE_HEADER

    _reset_cache(monkeypatch)
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://explicit-receiver")
    monkeypatch.delenv(
        "REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", raising=False
    )
    model = "local/minilm-l6-v2"
    texts = [str(index) for index in range(12)]
    advice = None
    posted = []

    def receive(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "configured_model": model,
                    "preferred_embedding_batch_sizes": {"bulk": 4},
                },
            )
        batch = json.loads(request.content)["input"]
        posted.append(len(batch))
        return httpx.Response(
            200,
            headers={PREFERRED_EMBEDDING_BATCH_SIZE_HEADER: advice} if advice else {},
            json={
                "data": [
                    {"index": index, "embedding": [float(text)]}
                    for index, text in enumerate(batch)
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        monkeypatch.setattr(provider, "_http_client", lambda: client)
        resolve_inference_service_capabilities()
        get_service_embeddings(texts, model=model)
        get_service_embeddings(texts, model=model)
        assert posted == [4, 4, 4] * 2

        advice = "6"
        get_service_embeddings(texts, model=model)
        advice = None
        posted.clear()
        get_service_embeddings(texts, model=model)
        assert posted == [6, 6]
        posted.clear()
        get_service_embeddings(texts, model=model)
        assert posted == [12]


def test_cached_capability_keeps_independent_immutable_batch_guidance():
    hinted = {"bulk": 34}
    capabilities = provider.InferenceServiceCapabilities(
        "custom", None, False, False, preferred_embedding_batch_sizes=hinted
    )
    hinted["bulk"] = 2
    assert capabilities.preferred_embedding_batch_sizes == {"bulk": 34}
    assert isinstance(hash(capabilities), int)


def test_health_cache_is_scoped_by_service_url(monkeypatch) -> None:
    calls: list[str] = []

    class _Client:
        def get(self, url: str, **_kwargs) -> _Response:
            calls.append(url)
            model = "local/a" if "first" in url else "local/b"
            return _Response({"configured_model": model})

    _reset_cache(monkeypatch)
    monkeypatch.setattr(provider, "_http_client", lambda: _Client())
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://first")
    assert resolve_service_configured_model() == "local/a"
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://second")
    assert resolve_service_configured_model() == "local/b"
    assert calls == ["http://first/health", "http://second/health"]


def test_missing_reranker_model_does_not_break_embedding_discovery(monkeypatch) -> None:
    class _Client:
        def get(self, *_args, **_kwargs) -> _Response:
            return _Response({"configured_model": "local/minilm-l6-v2"})

    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")
    _reset_cache(monkeypatch)
    monkeypatch.setattr(provider, "_http_client", lambda: _Client())

    assert resolve_service_configured_model() == "local/minilm-l6-v2"
    with pytest.raises(EmbeddingUnavailableError, match="configured_reranker_model"):
        resolve_service_configured_reranker_model()


def test_embedding_response_model_is_ignored_and_indices_are_ordered(
    monkeypatch,
) -> None:
    class _Client:
        def post(self, url: str, *, json: dict[str, Any], timeout: float) -> _Response:
            assert url == "http://inference/v1/embeddings"
            assert json["model"] == "local/multilingual-e5-small"
            assert timeout == 2
            return _Response(
                {
                    "model": "ignored/model",
                    "data": [
                        {"index": 1, "embedding": [0.3, 0.4]},
                        {"index": 0, "embedding": [0.1, 0.2]},
                    ],
                }
            )

    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")
    monkeypatch.delenv("REFLEXIO_EMBEDDING_PROVIDER", raising=False)
    monkeypatch.setattr(provider, "_http_client", lambda: _Client())

    assert get_service_embeddings(
        ["中文", "English"], model="local/multilingual-e5-small"
    ) == [[0.1, 0.2], [0.3, 0.4]]


def test_embedding_service_failure_never_constructs_local_model(monkeypatch) -> None:
    class _Client:
        def post(self, *_args, **_kwargs) -> _Response:
            raise httpx.ConnectError("down")

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "local_service")
    monkeypatch.setattr(provider, "_http_client", lambda: _Client())
    monkeypatch.setattr(provider.time, "sleep", lambda _seconds: None)

    with pytest.raises(EmbeddingUnavailableError, match="unavailable"):
        get_service_embeddings(["text"], model="local/minilm-l6-v2")


def test_litellm_local_model_uses_http_provider(monkeypatch) -> None:
    calls: list[tuple[list[str], str]] = []
    monkeypatch.setattr(
        "reflexio.server.llm._litellm_embedding.get_service_embeddings",
        lambda texts, *, model, dimensions, purpose: (  # noqa: ARG005
            calls.append((texts, model)) or [[0.1, 0.2]]
        ),
    )
    client = LiteLLMClient(LiteLLMConfig(model="gpt-4o"))

    assert client.get_embedding("hello", model="local/minilm-l6-v2") == [0.1, 0.2]
    assert calls == [(["hello"], "local/minilm-l6-v2")]


@pytest.mark.parametrize(
    "data",
    [
        None,
        [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}],
        [{"index": "0", "embedding": [1.0]}],
        [{"index": 0, "embedding": "bad"}],
        [{"index": 0, "embedding": []}],
        [],
        [{"index": 1, "embedding": [1.0]}],
    ],
)
def test_malformed_embedding_response_fails_closed(monkeypatch, data: Any) -> None:
    class _Client:
        def post(self, *_args, **_kwargs) -> _Response:
            return _Response({"data": data})

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "local_service")
    monkeypatch.setattr(provider, "_http_client", lambda: _Client())

    with pytest.raises(EmbeddingUnavailableError):
        get_service_embeddings(["text"], model="local/minilm-l6-v2")


def test_capability_discovery_honours_off_mode(monkeypatch) -> None:
    """`off` must short-circuit discovery, not attempt a connection.

    The mode was derived locally here, so `off` -- a validated member of
    _VALID_MODES -- could not reach this path: callers that had explicitly
    disabled embedding still got a connection error against the service they
    had just turned off. Asserts on the message because the failure mode being
    guarded is a *misleading* error, not merely an error.
    """
    from reflexio.server.llm.providers import embedding_service_provider as provider

    monkeypatch.setattr(provider, "_configured_model_cache", {})
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "off")

    def _fail_if_called(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("discovery attempted an HTTP call while provider=off")

    monkeypatch.setattr(provider, "_http_client", _fail_if_called)

    with pytest.raises(provider.EmbeddingUnavailableError, match="disabled"):
        provider.resolve_inference_service_capabilities()


@pytest.mark.parametrize("scope_kind", ["enabled", "disabled", "unscoped"])
def test_embedding_retry_backoff_uses_shared_search_budget(monkeypatch, scope_kind):
    from reflexio.server import search_runtime

    clock = [100.0]
    sleeps = []
    calls = []
    monkeypatch.setattr(provider.time, "monotonic", lambda: clock[0])

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds + 0.001

    class Client:
        def post(self, *_args, **_kwargs):
            calls.append(True)
            if len(calls) == 1:
                raise httpx.ConnectError("stale connection")
            return _Response({"data": [{"index": 0, "embedding": [0.1]}]})

    monkeypatch.setattr(provider.time, "sleep", sleep)
    monkeypatch.setattr(provider, "_http_client", lambda: Client())
    scope = (
        None
        if scope_kind == "unscoped"
        else search_runtime.SearchScope(
            deadline=100.02 if scope_kind == "enabled" else None
        )
    )
    token = search_runtime._scope.set(scope)
    try:

        def request():
            return provider._post_embedding_batch(
                "http://test/v1/embeddings",
                model="local/test",
                texts=["text"],
                dimensions=None,
                timeout=2,
                mode="local_service",
            )

        if scope_kind == "enabled":
            with pytest.raises(search_runtime.SearchDeadlineError):
                request()
            assert len(calls) == 1
            assert sleeps == [pytest.approx(0.02)]
        else:
            assert request() == [[0.1]]
            assert len(calls) == 2
            assert sleeps == [provider._EMBEDDING_RETRY_BACKOFF_SECONDS]
    finally:
        search_runtime._scope.reset(token)


@pytest.mark.parametrize("endpoint", [None, "http://reserved"])
@pytest.mark.parametrize("advertised", [None, {"configured_model": "local/pinned"}])
def test_cold_capability_lock_is_bounded_by_search_deadline(
    monkeypatch, endpoint, advertised
):
    from reflexio.server import search_runtime

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://shared")
    _reset_cache(monkeypatch)
    lock = threading.Lock()
    monkeypatch.setattr(provider, "_configured_model_lock", lock)
    monkeypatch.setattr(
        provider,
        "_http_client",
        lambda: pytest.fail("Lock admission failure must not fetch health"),
    )
    lock.acquire()
    started = time.monotonic()
    token = search_runtime._scope.set(
        search_runtime.SearchScope(deadline=started + 0.02)
    )
    try:
        with pytest.raises(EmbeddingUnavailableError, match="discovery is busy"):
            resolve_inference_service_capabilities(
                advertised=advertised, service_url=endpoint
            )
        assert time.monotonic() - started < 0.3
    finally:
        lock.release()
        search_runtime._scope.reset(token)


@pytest.mark.parametrize("endpoint", [None, "http://reserved"])
def test_capability_http_timeout_uses_budget_remaining_after_lock(
    monkeypatch, endpoint
):
    from reflexio.server import search_runtime

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://shared")
    _reset_cache(monkeypatch)
    clock = [100.0]
    monkeypatch.setattr(provider.time, "monotonic", lambda: clock[0])

    class Lock:
        def acquire(self, *, timeout):
            assert timeout == pytest.approx(0.05)
            clock[0] += 0.01
            return True

        def release(self):
            pass

    client = Mock()
    client.get.return_value = _Response({"configured_model": "local/pinned"})
    monkeypatch.setattr(provider, "_configured_model_lock", Lock())
    monkeypatch.setattr(provider, "_http_client", lambda: client)
    token = search_runtime._scope.set(search_runtime.SearchScope(deadline=100.05))
    try:
        assert (
            resolve_inference_service_capabilities(
                service_url=endpoint
            ).configured_model
            == "local/pinned"
        )
        assert client.get.call_args.kwargs["timeout"] == pytest.approx(0.04)
    finally:
        search_runtime._scope.reset(token)


@pytest.mark.parametrize(
    "status,retry_after,count_error",
    [
        (413, None, False),
        (413, "15", False),
        (422, None, False),
        (503, None, False),
        (422, None, True),
        (422, "15", True),
    ],
)
def test_only_permanent_size_refusal_splits_the_unaccepted_batch(
    monkeypatch, status, retry_after, count_error
):
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", "3")
    texts = ["first", "second", "third", "query: fourth", "fifth", "sixth"]
    attempts = []
    accepted = []

    def receive(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        chunk = payload["input"]
        attempts.append(chunk)
        assert payload["priority"] == "bulk"
        assert payload["dimensions"] == 2
        if chunk == texts[3:]:
            headers = {"Retry-After": retry_after} if retry_after else None
            error: dict[str, Any] = {"error": "fixture refusal"}
            if count_error:
                error["detail"] = [
                    {
                        "type": "too_long",
                        "loc": ["body", "input"],
                        "ctx": {
                            "field_type": "List",
                            "max_length": 2,
                            "actual_length": 3,
                        },
                    }
                ]
            return httpx.Response(status, headers=headers, json=error)
        accepted.extend(chunk)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [float(texts.index(text)), 0.0]}
                    for index, text in reversed(list(enumerate(chunk)))
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        monkeypatch.setattr(provider, "_http_client", lambda: client)
        if retry_after is None and (status == 413 or count_error):
            assert get_service_embeddings(
                texts, model=CUSTOM_EMBEDDING_MODEL, dimensions=2
            ) == [[float(index), 0.0] for index in range(6)]
            split = 5 if count_error else 4
            assert attempts == [texts[:3], texts[3:], texts[3:split], texts[split:]]
            assert accepted == texts
        else:
            with pytest.raises(EmbeddingUnavailableError, match="fixture refusal"):
                get_service_embeddings(
                    texts, model=CUSTOM_EMBEDDING_MODEL, dimensions=2
                )
            assert attempts == [texts[:3], texts[3:]]
            assert accepted == texts[:3]


@pytest.mark.parametrize("caller_budget", [None, 1.0])
def test_size_refusal_never_dispatches_a_child_after_the_batch_deadline(
    monkeypatch, caller_budget
):
    from reflexio.server.llm import call_deadline

    now = 100.0
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_TIMEOUT_MS", "2000")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_BULK_TIMEOUT_MS", "2000")
    monkeypatch.setattr(provider, "monotonic", lambda: now)
    monkeypatch.setattr(call_deadline, "monotonic", lambda: now)
    attempts = 0

    def receive(_request: httpx.Request) -> httpx.Response:
        nonlocal now, attempts
        attempts += 1
        now = 103.0
        return httpx.Response(413)

    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        monkeypatch.setattr(provider, "_http_client", lambda: client)
        if caller_budget is None:
            with pytest.raises(
                EmbeddingUnavailableError, match="split deadline exceeded"
            ):
                get_service_embeddings(
                    ["first", "second"], model=CUSTOM_EMBEDDING_MODEL
                )
        else:
            with (
                call_deadline.model_deadline(now + caller_budget),
                pytest.raises(call_deadline.CallDeadlineExceededError),
            ):
                get_service_embeddings(
                    ["first", "second"], model=CUSTOM_EMBEDDING_MODEL
                )
    assert attempts == 1


@pytest.mark.parametrize("client_wait", [0.0, 0.25, 1.0])
def test_split_worker_budget_uses_time_after_admission_and_client_lookup(
    monkeypatch, client_wait
):
    from reflexio.server.llm import compute_admission

    now = 100.0
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_TIMEOUT_MS", "2000")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_BULK_TIMEOUT_MS", "2000")
    monkeypatch.setattr(provider, "monotonic", lambda: now)
    budgets = []

    def admit() -> None:
        nonlocal now
        now += 0.25

    def receive(request: httpx.Request) -> httpx.Response:
        nonlocal now
        payload = json.loads(request.content)
        budgets.append((payload["timeout_ms"], request.extensions["timeout"]["read"]))
        if len(payload["input"]) == 2:
            now += 0.5
            return httpx.Response(413)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    monkeypatch.setattr(compute_admission, "admit_external_compute", admit)
    with httpx.Client(transport=httpx.MockTransport(receive)) as client:

        def get_client():
            nonlocal now
            if budgets:
                now += client_wait
            return client

        monkeypatch.setattr(provider, "_http_client", get_client)
        if client_wait == 1.0:
            with pytest.raises(
                EmbeddingUnavailableError, match="split deadline exceeded"
            ):
                get_service_embeddings(
                    ["first", "second"], model=CUSTOM_EMBEDDING_MODEL
                )
            assert budgets == [(2000, 2.0)]
        else:
            assert get_service_embeddings(
                ["first", "second"], model=CUSTOM_EMBEDDING_MODEL
            ) == [[1.0], [1.0]]
            remaining = (1.0 - client_wait, 0.75 - 2 * client_wait)
            assert budgets == [
                (2000, 2.0),
                *((int(left * 1000), left) for left in remaining),
            ]


@pytest.mark.parametrize("serialization_time", [0.5, 3.0])
def test_serializing_a_split_child_consumes_its_deadline(
    monkeypatch, serialization_time
):
    now = 100.0
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_TIMEOUT_MS", "2000")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_BULK_TIMEOUT_MS", "2000")
    monkeypatch.setattr(provider, "monotonic", lambda: now)
    sent = []
    dumps = json.dumps

    def serialize(*args, **kwargs):
        nonlocal now
        result = dumps(*args, **kwargs)
        now += serialization_time
        return result

    def receive(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        sent.append(
            (
                payload["input"],
                payload["timeout_ms"],
                request.extensions["timeout"]["read"],
            )
        )
        if len(payload["input"]) == 2:
            return httpx.Response(413)
        return httpx.Response(200, content=b'{"data":[{"index":0,"embedding":[1.0]}]}')

    monkeypatch.setattr(provider.json, "dumps", serialize)
    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        monkeypatch.setattr(provider, "_http_client", lambda: client)
        if serialization_time > 2.0:
            with pytest.raises(
                EmbeddingUnavailableError, match="split deadline exceeded"
            ):
                get_service_embeddings(
                    ["first", "second"], model=CUSTOM_EMBEDDING_MODEL
                )
            assert sent == [(["first", "second"], 2000, 2.0)]
        else:
            assert get_service_embeddings(
                ["first", "second"], model=CUSTOM_EMBEDDING_MODEL
            ) == [[1.0], [1.0]]
            assert sent == [
                (["first", "second"], 2000, 2.0),
                (["first"], 1500, 1.5),
                (["second"], 1000, 1.0),
            ]


def test_count_refusal_limits_later_batches_without_changing_their_priority(
    monkeypatch,
):
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://inference")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", "4")
    texts = [
        *(str(i) for i in range(4)),
        *(f"query: {i}" for i in range(4, 8)),
        *(str(i) for i in range(8, 12)),
    ]
    attempts = []

    def receive(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        batch = body["input"]
        attempts.append((len(batch), body["priority"]))
        if len(batch) > 2 and body["priority"] == "bulk":
            return httpx.Response(
                422,
                json={
                    "detail": [
                        {
                            "type": "too_long",
                            "loc": ["body", "input"],
                            "ctx": {
                                "field_type": "List",
                                "max_length": 2,
                                "actual_length": len(batch),
                            },
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [float(text.removeprefix("query: "))]}
                    for index, text in enumerate(batch)
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        monkeypatch.setattr(provider, "_http_client", lambda: client)
        assert get_service_embeddings(texts, model=CUSTOM_EMBEDDING_MODEL) == [
            [float(i)] for i in range(12)
        ]
    assert attempts == [
        (4, "bulk"),
        (2, "bulk"),
        (2, "bulk"),
        (4, "interactive"),
        (2, "bulk"),
        (2, "bulk"),
    ]


def test_embedding_response_with_wrong_dimensions_fails_closed(monkeypatch) -> None:
    class _Client:
        def post(self, *_args, **_kwargs) -> _Response:
            return _Response({"data": [{"index": 0, "embedding": [1.0, 2.0]}]})

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "local_service")
    monkeypatch.setattr(provider, "_http_client", lambda: _Client())

    with pytest.raises(EmbeddingUnavailableError, match="expected 3"):
        get_service_embeddings(["text"], model="local/minilm-l6-v2", dimensions=3)
