"""Every facade delete waits, checks success, and keeps the client cache honest."""

from __future__ import annotations

import types

import pytest

_SCOPED = "mem0-user-v1-"


@pytest.fixture
def operation_error(mem0_stub):
    """The facade's error type, importable only once the mem0 stub is installed."""
    from reflexio.mem0 import ReflexioOperationError

    return ReflexioOperationError


def _success():
    return types.SimpleNamespace(success=True)


# --- blocking facade ---------------------------------------------------------

_SYNC_CASES = [
    # facade method, facade kwargs, client method, expected positional args, kwargs
    (
        "delete_interaction",
        {"user_id": "u1", "interaction_id": 5, "app_id": "app"},
        "delete_interaction",
        (_SCOPED, 5),
        {"wait_for_response": True},
    ),
    (
        "delete_user_playbook",
        {"user_playbook_id": 4},
        "delete_user_playbook",
        (4,),
        {"wait_for_response": True},
    ),
    (
        "delete_request",
        {"request_id": "r1"},
        "delete_request",
        ("r1",),
        {"wait_for_response": True},
    ),
    ("delete_requests_by_ids", {"request_ids": ["r1"]}, None, (["r1"],), {}),
    ("delete_profiles_by_ids", {"profile_ids": ["p1"]}, None, (["p1"],), {}),
    ("delete_agent_playbooks_by_ids", {"agent_playbook_ids": [3]}, None, ([3],), {}),
    ("delete_user_playbooks_by_ids", {"user_playbook_ids": [7]}, None, ([7],), {}),
]


@pytest.mark.parametrize(
    ("method", "kwargs", "client_method", "args", "client_kwargs"), _SYNC_CASES
)
def test_sync_delete_calls_the_client_and_checks_success(
    wrapped_cls, reflexio_mock, method, kwargs, client_method, args, client_kwargs
):
    target = getattr(reflexio_mock, client_method or method)
    target.return_value = _success()
    client = wrapped_cls(api_key="mk", reflexio_client=reflexio_mock)

    response = getattr(client.reflexio, method)(**kwargs)

    assert response.success is True
    (call,) = target.call_args_list
    assert len(call.args) == len(args)
    for actual, expected in zip(call.args, args, strict=True):
        if expected == _SCOPED:
            assert actual.startswith(_SCOPED)
        else:
            assert actual == expected
    assert call.kwargs == client_kwargs


@pytest.mark.parametrize(
    ("method", "kwargs", "client_method"),
    [(case[0], case[1], case[2] or case[0]) for case in _SYNC_CASES],
)
def test_sync_delete_reports_an_unsuccessful_response(
    wrapped_cls, reflexio_mock, operation_error, method, kwargs, client_method
):
    getattr(reflexio_mock, client_method).return_value = types.SimpleNamespace(
        success=False
    )
    client = wrapped_cls(api_key="mk", reflexio_client=reflexio_mock)

    with pytest.raises(operation_error, match=f"{method} failed"):
        getattr(client.reflexio, method)(**kwargs)


def test_sync_transport_error_is_wrapped_without_its_message(
    wrapped_cls, reflexio_mock, operation_error
):
    reflexio_mock.delete_profiles_by_ids.side_effect = RuntimeError("token=secret")
    client = wrapped_cls(api_key="mk", reflexio_client=reflexio_mock)

    with pytest.raises(operation_error) as raised:
        client.reflexio.delete_profiles_by_ids(["p1"])

    assert "secret" not in str(raised.value)
    assert isinstance(raised.value.__cause__, RuntimeError)


# --- async facade -------------------------------------------------------------

_ASYNC_CASES = [
    # facade method, kwargs, HTTP method, endpoint, expected json, cache action
    (
        "clear_user_data",
        {"user_id": "u1", "app_id": "app"},
        "POST",
        "/api/clear_user_data",
        {"user_id": _SCOPED},
        ("clear",),
    ),
    (
        "delete_profile",
        {"user_id": "u1", "profile_id": "p1", "app_id": "app"},
        "DELETE",
        "/api/delete_profile",
        {"user_id": _SCOPED, "profile_id": "p1"},
        ("invalidate", "get_profiles"),
    ),
    (
        "delete_interaction",
        {"user_id": "u1", "interaction_id": 5},
        "DELETE",
        "/api/delete_interaction",
        {"user_id": "u1", "interaction_id": 5},  # No app: the user is not rescoped.
        None,
    ),
    (
        "delete_request",
        {"request_id": "r1"},
        "DELETE",
        "/api/delete_request",
        {"request_id": "r1"},
        None,
    ),
    (
        "delete_user_playbook",
        {"user_playbook_id": 4},
        "DELETE",
        "/api/delete_user_playbook",
        {"user_playbook_id": 4},
        None,
    ),
    (
        "delete_agent_playbook",
        {"agent_playbook_id": 3},
        "DELETE",
        "/api/delete_agent_playbook",
        {"agent_playbook_id": 3},
        ("invalidate", "get_agent_playbooks"),
    ),
    (
        "delete_requests_by_ids",
        {"request_ids": ["r1"]},
        "DELETE",
        "/api/delete_requests_by_ids",
        {"request_ids": ["r1"]},
        None,
    ),
    (
        "delete_profiles_by_ids",
        {"profile_ids": ["p1"]},
        "DELETE",
        "/api/delete_profiles_by_ids",
        {"profile_ids": ["p1"]},
        ("invalidate", "get_profiles"),
    ),
    (
        "delete_agent_playbooks_by_ids",
        {"agent_playbook_ids": [3]},
        "DELETE",
        "/api/delete_agent_playbooks_by_ids",
        {"agent_playbook_ids": [3]},
        ("invalidate", "get_agent_playbooks"),
    ),
    (
        "delete_user_playbooks_by_ids",
        {"user_playbook_ids": [7]},
        "DELETE",
        "/api/delete_user_playbooks_by_ids",
        {"user_playbook_ids": [7]},
        None,
    ),
]


def _cache_calls(reflexio_mock) -> list[tuple]:
    cache = reflexio_mock._cache
    return [("clear",) for _ in cache.clear.call_args_list] + [
        ("invalidate", *call.args) for call in cache.invalidate.call_args_list
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "kwargs", "http_method", "endpoint", "body", "cache"), _ASYNC_CASES
)
async def test_async_delete_sends_its_request_and_refreshes_the_cache(
    async_wrapped_cls, reflexio_mock, method, kwargs, http_method, endpoint, body, cache
):
    client = async_wrapped_cls(api_key="mk", reflexio_client=reflexio_mock)

    response = await getattr(client.reflexio, method)(**kwargs)

    assert response.success is True
    (call,) = reflexio_mock._make_async_request.await_args_list
    assert call.args == (http_method, endpoint)
    sent = call.kwargs["json"]
    for key, expected in body.items():
        if expected == _SCOPED:
            assert sent[key].startswith(_SCOPED)
        else:
            assert sent[key] == expected
    assert _cache_calls(reflexio_mock) == ([cache] if cache else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "kwargs"), [(c[0], c[1]) for c in _ASYNC_CASES])
async def test_async_failed_delete_raises_and_leaves_the_cache(
    async_wrapped_cls, reflexio_mock, operation_error, method, kwargs
):
    reflexio_mock._make_async_request.return_value = {"success": False}
    client = async_wrapped_cls(api_key="mk", reflexio_client=reflexio_mock)

    with pytest.raises(operation_error, match=f"{method} failed"):
        await getattr(client.reflexio, method)(**kwargs)
    assert _cache_calls(reflexio_mock) == []
