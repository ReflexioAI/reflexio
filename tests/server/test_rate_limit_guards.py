"""Rate-limit guards around the SDK limiter: tracing, policy audit, errors."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from reflexio.server import rate_limit, tracing


@pytest.fixture(autouse=True)
def clean_rate_environment(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("RATELIMIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(tracing, "_tracer", None)


def _limiter():
    return type(rate_limit.limiter)(key_func=lambda: "guards")


class _Strategy:
    def __init__(self) -> None:
        self.hits: list[tuple] = []

    def hit(self, item, *identifiers, cost=1) -> bool:
        self.hits.append((item, identifiers, cost))
        return True


class RedisStorage:  # Named like an external backend; only the name is read.
    pass


class _RecordingTracer:
    def __init__(self) -> None:
        self.spans: list[tuple[str, dict]] = []

    def span(self, name, **data):
        self.spans.append((name, data))
        return _NullContext()


class _NullContext:
    def __enter__(self):
        return SimpleNamespace(set_data=lambda _key, _value: None)

    def __exit__(self, *args):
        return None


def test_backend_name_is_unknown_without_storage():
    assert rate_limit._storage_backend_name(SimpleNamespace()) == "unknown"  # type: ignore[arg-type]


def test_external_backend_hits_are_traced_once_and_forwarded():
    strategy = _Strategy()
    limiter = SimpleNamespace(_storage=RedisStorage(), limiter=strategy)
    tracer = _RecordingTracer()
    tracing.configure_tracer(tracer)  # type: ignore[arg-type]

    rate_limit._trace_external_rate_limit_backend(limiter)  # type: ignore[arg-type]
    wrapped = strategy.hit
    rate_limit._trace_external_rate_limit_backend(limiter)  # type: ignore[arg-type]

    assert strategy.hit is wrapped  # Already traced: not wrapped twice.
    assert strategy.hit("rule", "key-a", cost=3) is True
    assert strategy.hits == [("rule", ("key-a",), 3)]
    assert tracer.spans == [
        (
            "rate_limit.backend_hit",
            {"storage_backend": "RedisStorage", "strategy": "_Strategy", "cost": 3},
        )
    ]


@pytest.mark.parametrize(
    "limiter",
    [
        SimpleNamespace(_storage=type("MemoryStorage", (), {})(), limiter=_Strategy()),
        SimpleNamespace(_storage=RedisStorage(), limiter=None),
    ],
)
def test_memory_backend_or_missing_strategy_is_left_untouched(limiter):
    original = getattr(limiter.limiter, "hit", None)

    rate_limit._trace_external_rate_limit_backend(limiter)  # type: ignore[arg-type]

    assert getattr(limiter.limiter, "hit", None) == original


def test_unknown_upstream_configuration_key_requires_audit():
    limiter = _limiter()

    with pytest.raises(RuntimeError, match="audit required"):
        limiter.get_app_config("RATELIMIT_SOMETHING_NEW")


def test_rate_limited_endpoint_requires_a_request_object():
    limiter = _limiter()

    @limiter.limit("5/minute")
    def endpoint(request):
        return request

    with pytest.raises(TypeError, match="requires a Request"):
        endpoint(request="not-a-request")


class _QuotaBackendDownError(Exception):
    pass


def _middleware_app(limiter, monkeypatch) -> FastAPI:
    def failing_check(*_args, **_kwargs):
        raise _QuotaBackendDownError("backend unavailable")

    monkeypatch.setattr(limiter, "_check_request_limit", failing_check)
    app = FastAPI()
    app.state.limiter = limiter

    @app.get("/guarded")
    async def guarded(request: Request):
        return {"ok": True}

    app.add_middleware(rate_limit.RateLimitMiddleware)
    return app


@pytest.mark.parametrize("asynchronous", [False, True])
def test_middleware_formats_quota_errors_with_the_app_handler(
    monkeypatch, asynchronous
):
    limiter = _limiter()
    app = _middleware_app(limiter, monkeypatch)

    def sync_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"error": str(exc), "via": "sync"}, status_code=503)

    async def async_handler(request: Request, exc: Exception) -> JSONResponse:
        return sync_handler(request, exc).__class__(
            {"error": str(exc), "via": "async"}, status_code=503
        )

    app.add_exception_handler(
        _QuotaBackendDownError, async_handler if asynchronous else sync_handler
    )

    with TestClient(app) as client:
        response = client.get("/guarded")

    assert response.status_code == 503
    assert response.json() == {
        "error": "backend unavailable",
        "via": "async" if asynchronous else "sync",
    }


def test_middleware_reraises_quota_errors_without_a_handler(monkeypatch):
    app = _middleware_app(_limiter(), monkeypatch)

    with TestClient(app) as client, pytest.raises(_QuotaBackendDownError):
        client.get("/guarded")
