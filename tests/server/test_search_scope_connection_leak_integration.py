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

import pytest
import uvicorn

from reflexio.server import search_runtime as runtime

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
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _serve(app, **config) -> Iterator[int]:
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=_free_port(),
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
def port(request: pytest.FixtureRequest) -> Iterator[int]:
    # Default config: the middleware alone must discard the leaked scope. With
    # reset_contextvars, as every OSS launch passes, nothing leaks at all.
    yield from _serve(
        runtime.SearchRuntimeMiddleware(_inner, timeout=SEARCH_TIMEOUT),
        reset_contextvars=request.param,
    )


# uvicorn pauses reading once a request's buffered body passes 64 KiB, and the
# middleware's receive call resumes it. A search carrying a long
# ``conversation_history`` crosses that line; a small body does not pause.
LARGE_BODY = json.dumps({"query": "q", "padding": "x" * 200_000}).encode()


def _post(
    conn: http.client.HTTPConnection, path: str = "/api/search", body: bytes = b"{}"
) -> dict:
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    assert response.status == 200
    return json.loads(response.read())


@pytest.mark.parametrize("first_body", [b"{}", LARGE_BODY], ids=["small", "large"])
def test_second_search_on_same_connection_gets_a_fresh_scope(
    port: int, first_body: bytes
) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        first = _post(conn, body=first_body)
        assert first["scope_id"] is not None and not first["expired"]
        # Outlive the first request's whole search budget.
        time.sleep(SEARCH_TIMEOUT * 2)
        second = _post(conn)
    finally:
        conn.close()
    assert second["scope_id"] is not None
    assert second["timing_id"] != first["timing_id"]
    assert not second["expired"]


def test_non_search_route_does_not_inherit_an_earlier_search_scope(
    port: int,
) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        _post(conn, body=LARGE_BODY)
        other = _post(conn, "/api/publish_interaction")
    finally:
        conn.close()
    assert other["scope_id"] is None
    assert not other["expired"]
