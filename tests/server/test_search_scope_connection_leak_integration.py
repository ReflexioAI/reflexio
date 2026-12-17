"""A search scope must not outlive its HTTP request on a keep-alive connection.

The middleware's body reader calls uvicorn's ``receive``, which resumes socket
reading from inside the request's context (cpython #140947). asyncio copies that
context into the re-added reader callback, so every later request on the same
connection starts with the earlier request's ``SearchScope`` already set. These
tests drive a real uvicorn server (h11, asyncio loop) over one persistent
connection, with ``reset_contextvars`` both off and on.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
import uvicorn

from reflexio.server import search_runtime as runtime
from reflexio.server.middleware import CorrelationIdMiddleware

SEARCH_TIMEOUT = 0.3


async def _inner(scope, receive, send) -> None:
    """Report the scope this request runs under, then honour its deadline."""
    if scope["type"] != "http":
        return
    while True:
        message = await receive()
        if message["type"] != "http.request" or not message.get("more_body"):
            break
    state = runtime.current()
    try:
        runtime.checkpoint()
        expired = False
    except runtime.SearchDeadlineError:
        expired = True
    body = json.dumps(
        {
            "scope_id": None if state is None else id(state),
            "timing_id": None if state is None else state.timing_id,
            "expired": expired,
        }
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


@dataclass
class Live:
    port: int
    reset_contextvars: bool
    # The scope each request saw before SearchRuntimeMiddleware ran.
    ingress: list[runtime.SearchScope | None] = field(default_factory=list)


def _serve(app, **config) -> Iterator[int]:
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=0,
            lifespan="off",
            log_level="warning",
            http="h11",
            loop="asyncio",
            **config,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.02)
    try:
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture(params=[False, True], ids=["uvicorn_default", "reset_contextvars"])
def live(request: pytest.FixtureRequest) -> Iterator[Live]:
    # Default config: the middleware alone must discard the leaked scope. With
    # reset_contextvars, as every OSS launch passes, nothing leaks at all; the
    # ingress probe checks that without the middleware's help.
    ingress: list[runtime.SearchScope | None] = []
    # create_app's order: correlation runs outside the search middleware.
    middleware = CorrelationIdMiddleware(
        runtime.SearchRuntimeMiddleware(_inner, timeout=SEARCH_TIMEOUT)
    )

    async def app(scope, receive, send) -> None:
        if scope["type"] == "http":
            ingress.append(runtime.current())
        await middleware(scope, receive, send)

    for port in _serve(app, reset_contextvars=request.param):
        yield Live(port=port, reset_contextvars=request.param, ingress=ingress)


# uvicorn pauses reading once a request's buffered body passes 64 KiB, and the
# middleware's receive call resumes it. A search carrying a long
# ``conversation_history`` can cross that line; whether it does depends on how
# TCP chunks the body, so only the reset run asserts on ingress for it.
LARGE_BODY = json.dumps({"query": "q", "padding": "x" * 200_000}).encode()


def _post(
    conn: http.client.HTTPConnection, path: str = "/api/search", body: bytes = b"{}"
) -> dict:
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    assert response.status == 200
    return json.loads(response.read())


def _pipelined(port: int, *paths: str) -> list[dict]:
    """Send every request in one write, then read the responses in order.

    Bytes buffered behind a complete request always pause uvicorn's reading,
    and it starts the next request from inside the previous response's send,
    so without a context reset the leak happens on every run.
    """
    wire = b"".join(
        f"POST {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n"
        f"Content-Length: 2\r\n\r\n{{}}".encode()
        for path in paths
    )
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(wire)
        stream = sock.makefile("rb")
        bodies = []
        for _ in paths:
            status = stream.readline().split()[1]
            assert status == b"200"
            headers = {}
            while (line := stream.readline()) not in (b"\r\n", b""):
                name, _, value = line.partition(b":")
                headers[name.strip().lower()] = value.strip().decode()
            body = json.loads(stream.read(int(headers[b"content-length"])))
            bodies.append({**body, "correlation_id": headers[b"x-correlation-id"]})
        return bodies


def test_pipelined_search_gets_a_fresh_scope(live: Live) -> None:
    first, second = _pipelined(live.port, "/api/search", "/api/search")
    assert second["scope_id"] is not None
    assert second["timing_id"] != first["timing_id"]
    assert second["correlation_id"] != first["correlation_id"]
    assert second["correlation_id"] == second["timing_id"]
    assert not second["expired"]
    assert live.ingress[0] is None
    # The leak reaches ingress exactly when uvicorn does not reset the context.
    assert (live.ingress[1] is not None) is not live.reset_contextvars


def test_pipelined_non_search_route_does_not_inherit_the_search_scope(
    live: Live,
) -> None:
    first, other = _pipelined(live.port, "/api/search", "/api/publish_interaction")
    assert other["scope_id"] is None
    assert other["correlation_id"] != first["correlation_id"]
    assert not other["expired"]
    assert (live.ingress[1] is not None) is not live.reset_contextvars


@pytest.mark.parametrize("first_body", [b"{}", LARGE_BODY], ids=["small", "large"])
def test_search_after_the_old_deadline_gets_a_fresh_scope(
    live: Live, first_body: bytes
) -> None:
    """The production shape: a later search after the earlier budget expired."""
    conn = http.client.HTTPConnection("127.0.0.1", live.port, timeout=10)
    try:
        first = _post(conn, body=first_body)
        assert first["scope_id"] is not None and not first["expired"]
        time.sleep(SEARCH_TIMEOUT * 2)
        second = _post(conn)
    finally:
        conn.close()
    assert second["scope_id"] is not None
    assert second["timing_id"] != first["timing_id"]
    assert not second["expired"]
    if live.reset_contextvars:
        assert live.ingress == [None, None]
