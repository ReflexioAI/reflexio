"""The shared HTTP budget retains custom values without server imports."""

import pytest

from reflexio.embedding_requests import embedding_request_max_texts


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        (None, 32),
        ("", 32),
        ("  ", 32),
        ("2", 2),
        ("64", 64),
        (" 17 ", 17),
        ("0", 32),
        ("-1", 32),
        ("nan", 32),
        ("1.5", 32),
    ],
)
def test_embedding_request_capacity(monkeypatch, saved, expected):
    if saved is None:
        monkeypatch.delenv(
            "REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", raising=False
        )
    else:
        monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", saved)
    assert embedding_request_max_texts() == expected


def test_sdk_http_caller_uses_the_shared_capacity(monkeypatch):
    import json

    import httpx

    from reflexio.server.llm.providers import embedding_service_provider as service

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "internal_service")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_URL", "http://offline")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST", "2")
    monkeypatch.delenv("REFLEXIO_QUERY_EMBEDDING_SERVICE_URL", raising=False)
    batches = []

    def respond(request):
        texts = json.loads(request.content)["input"]
        batches.append(texts)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [float(value)]}
                    for i, value in enumerate(texts)
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(service, "_http_client", lambda: client)
        result = service.get_service_embeddings(
            ["0", "1", "2", "3", "4"], model="local/synthetic"
        )
    assert result == [[float(i)] for i in range(5)]
    assert [len(batch) for batch in batches] == [2, 2, 1]


@pytest.mark.parametrize(
    "location,kind,ctx,expected",
    [
        (
            ["body", "input"],
            "too_long",
            {"field_type": "List", "max_length": 2, "actual_length": 3},
            2,
        ),
        (
            ["body", "input", 0],
            "too_long",
            {"field_type": "String", "max_length": 2, "actual_length": 3},
            None,
        ),
        (["body", "input"], "string_type", {}, None),
        (
            ["body", "input"],
            "too_long",
            {"field_type": "List", "max_length": True, "actual_length": 3},
            None,
        ),
        (
            ["body", "input"],
            "too_long",
            {"field_type": "List", "max_length": 2, "actual_length": 4},
            None,
        ),
    ],
)
def test_recognizes_only_a_matching_input_list_length_rejection(
    location, kind, ctx, expected
):
    import json

    from reflexio.embedding_requests import rejected_embedding_input_limit

    issue = {"type": kind, "loc": location, "ctx": ctx}
    assert (
        rejected_embedding_input_limit(json.dumps({"detail": [issue]}), 3) == expected
    )
    assert (
        rejected_embedding_input_limit(json.dumps({"detail": [issue, issue]}), 3)
        is None
    )


@pytest.mark.parametrize("list_node", ["list[str]", "list[constrained-str]"])
@pytest.mark.parametrize("string_node", ["str", "constrained-str"])
def test_accepts_only_the_expected_string_or_list_validation_alternatives(
    list_node, string_node
):
    import json

    from reflexio.embedding_requests import rejected_embedding_input_limit

    inputs = ["a", "b", "c"]
    issue = {
        "type": "too_long",
        "loc": ["body", "input", list_node],
        "ctx": {"field_type": "List", "max_length": 2, "actual_length": 3},
    }
    scalar = {"type": "string_type", "loc": ["body", "input", string_node]}
    for detail in ([scalar, issue], [issue, scalar]):
        assert rejected_embedding_input_limit(json.dumps({"detail": detail}), 3) == 2
    item_issue = {**issue, "loc": [*issue["loc"], 0]}
    assert (
        rejected_embedding_input_limit(json.dumps({"detail": [scalar, item_issue]}), 3)
        is None
    )
    unrelated = {"type": "string_type", "loc": ["body", "model"]}
    assert (
        rejected_embedding_input_limit(json.dumps({"detail": [issue, unrelated]}), 3)
        is None
    )

    field = {
        **issue,
        "loc": ["body", "input"],
        "input": inputs,
        "ctx": {**issue["ctx"], "field_type": "Value"},
    }
    assert rejected_embedding_input_limit(json.dumps({"detail": [field]}), 3) == 2
    union_value = {**field, "loc": ["body", "input", "sequence-validator"]}
    assert (
        rejected_embedding_input_limit(json.dumps({"detail": [union_value, scalar]}), 3)
        == 2
    )
    assert (
        rejected_embedding_input_limit(
            json.dumps({"detail": [{**union_value, "input": ["a"]}, scalar]}), 3
        )
        is None
    )
    assert (
        rejected_embedding_input_limit(
            json.dumps({"detail": [{**field, "input": "abc"}]}), 3
        )
        is None
    )
