"""The durable aggregation client preserves admission and polling identities."""

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from reflexio import ReflexioClient


def test_admission_json_and_typed_poll_preserve_operation_identity(monkeypatch):
    operation_id = "operation/segment?tenant=other"
    queued = {
        "operation_id": operation_id,
        "request_id": "stable-request",
        "agent_version": "v1",
        "status": "queued",
        "created_at": 1,
        "updated_at": 1,
    }
    succeeded = {
        **queued,
        "status": "succeeded",
        "updated_at": 2,
        "completed_at": 2,
        "result": {
            "clusters_found": 1,
            "user_playbooks_processed": 2,
            "playbooks_generated": 1,
        },
    }
    responses = []
    for status, payload in ((202, queued), (200, succeeded)):
        response = MagicMock()
        response.status_code = status
        response.content = b"{}"
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = payload
        responses.append(response)
    session = MagicMock()
    session.request.side_effect = responses
    monkeypatch.setattr(
        "reflexio.client.client.httpx.Client", lambda **_kwargs: session
    )
    client = ReflexioClient(api_key="test-key", url_endpoint="http://localhost:8000")

    admitted = client.submit_playbook_aggregation(
        request_id="stable-request", agent_version="v1"
    )
    terminal = client.get_playbook_aggregation_operation(admitted.operation_id)

    post, poll = session.request.call_args_list
    assert post.args == (
        "POST",
        "http://localhost:8000/api/playbook_aggregation_operations",
    )
    assert json.loads(json.dumps(post.kwargs["json"])) == {
        "request_id": "stable-request",
        "agent_version": "v1",
    }
    assert poll.args == (
        "GET",
        "http://localhost:8000/api/playbook_aggregation_operations/operation%2Fsegment%3Ftenant%3Dother",
    )
    assert admitted.status == "queued" and terminal.status == "succeeded"
    assert terminal.operation_id == admitted.operation_id == operation_id
    assert terminal.request_id == "stable-request"
    assert terminal.result is not None and terminal.result.playbooks_generated == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "detail", "fallback"),
    [
        (404, "Not Found", True),
        (403, "This API key role cannot access interactions or profiles", True),
        (503, "Durable aggregation is unavailable on this storage", True),
        (404, "Project not found", False),
        (403, "Forbidden", False),
        (503, "Worker unavailable", False),
        (500, "Internal Server Error", False),
        (409, {"message": "Already submitted"}, False),
        (
            409,
            {"message": "request_id parameters changed", "operation_id": "one"},
            False,
        ),
        (None, None, False),
    ],
)
async def test_background_aggregation_uses_legacy_only_on_definite_rejection(
    monkeypatch,
    status,
    detail,
    fallback,
):
    client = ReflexioClient(api_key="test-key", url_endpoint="http://localhost:8000")
    request = httpx.Request(
        "POST", "http://localhost:8000/api/playbook_aggregation_operations"
    )
    if status is None:
        failure = httpx.ReadTimeout("Response lost", request=request)
    else:
        failure = httpx.HTTPStatusError(
            "Request rejected",
            request=request,
            response=httpx.Response(status, request=request, json={"detail": detail}),
        )
    send = AsyncMock(side_effect=[failure, {"success": True}])
    dispatch = MagicMock()
    monkeypatch.setattr(client, "_make_async_request", send)
    monkeypatch.setattr(client, "_fire_and_forget", dispatch)

    assert client.run_playbook_aggregation(agent_version="v2") is None
    work, payload = dispatch.call_args.args
    if fallback:
        await work(payload)
        assert send.await_count == 2
        legacy = send.await_args_list[1]
        assert legacy.args == ("POST", "/api/run_playbook_aggregation")
        assert legacy.kwargs["json"]["agent_version"] == "v2"
    else:
        with pytest.raises(type(failure)):
            await work(payload)
        assert send.await_count == 1

    first = send.await_args_list[0]
    assert first.args == ("POST", "/api/playbook_aggregation_operations")
    assert first.kwargs["json"]["agent_version"] == "v2"
    assert first.kwargs["json"]["request_id"]


@pytest.mark.asyncio
async def test_background_aggregation_coalesces_with_existing_work(monkeypatch):
    client = ReflexioClient(api_key="test-key", url_endpoint="http://localhost:8000")
    request = httpx.Request(
        "POST", "http://localhost:8000/api/playbook_aggregation_operations"
    )
    send = AsyncMock(
        side_effect=httpx.HTTPStatusError(
            "Operation active",
            request=request,
            response=httpx.Response(
                409,
                request=request,
                json={
                    "detail": {
                        "message": "aggregation operation already active",
                        "operation_id": "active-operation",
                    }
                },
            ),
        )
    )
    dispatch = MagicMock()
    monkeypatch.setattr(client, "_make_async_request", send)
    monkeypatch.setattr(client, "_fire_and_forget", dispatch)

    assert client.run_playbook_aggregation(agent_version="v2") is None
    work, payload = dispatch.call_args.args
    await work(payload)

    assert send.await_count == 1


@pytest.mark.asyncio
async def test_background_aggregation_preserves_legacy_version_validation(monkeypatch):
    client = ReflexioClient(api_key="test-key", url_endpoint="http://localhost:8000")
    send = AsyncMock(return_value={"success": True})
    dispatch = MagicMock()
    monkeypatch.setattr(client, "_make_async_request", send)
    monkeypatch.setattr(client, "_fire_and_forget", dispatch)
    legacy_version = "v" * 201

    assert client.run_playbook_aggregation(agent_version=legacy_version) is None
    work, payload = dispatch.call_args.args
    await work(payload)

    send.assert_awaited_once()
    call = send.await_args
    assert call is not None
    assert call.args == ("POST", "/api/run_playbook_aggregation")
    assert call.kwargs["json"]["agent_version"] == legacy_version
