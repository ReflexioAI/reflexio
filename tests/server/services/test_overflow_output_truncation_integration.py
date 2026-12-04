"""A request cut off by its output limit is not resent unchanged until quota runs out."""

import json
import logging
import re
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from reflexio.models.config_schema import LLMConfig
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.services.extraction.overflow_coordinator import (
    MAX_TRUNCATED_REQUEST_DISPATCHES,
)
from tests.server.services.test_durable_window_pipeline import payload
from tests.server.services.test_durable_window_pipeline import pipeline as pipeline
from tests.server.services.test_overflow_policy_revalidation import (
    _make_due,
    _respond,
)
from tests.server.services.test_overflow_policy_revalidation import (
    _state as _current_state,
)

_TURNS = 8
# The checkpoint of each window the worker skipped, as it stood just before the
# skip closed it (closing replaces it with ``{"stage": "retired"}``).
_SKIPPED_CHECKPOINTS: dict[str, dict[str, Any]] = {}


def _state(storage, window_id) -> tuple[Any, Any, dict[str, Any]]:
    cursor, run, checkpoint = _current_state(storage, window_id)
    skipped = _SKIPPED_CHECKPOINTS.get(window_id)
    return cursor, run, checkpoint if skipped is None else skipped


def _extraction_request(params) -> bool:
    """Profile extraction, as opposed to the deduplication call ``_respond`` serves."""
    schema = getattr(params.get("response_format"), "__name__", "") or json.dumps(
        params.get("response_format"), default=str
    )
    return "ProfileDeduplicationOutput" not in schema and not any(
        "unique_ids" in str(message.get("content", ""))
        for message in params["messages"]
    )


def _failing_extraction(finish_reason: str, content: str):
    """Answer every extraction call with a body that cannot parse."""

    def respond(params, hard_timeout):
        if not _extraction_request(params):
            return _respond(params, hard_timeout)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=content, tool_calls=None, refusal=None
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=8192,
                total_tokens=8292,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
            model="minimax/MiniMax-M3",
            _hidden_params={"custom_llm_provider": "minimax"},
        )

    return respond


def _run(pipeline, monkeypatch, respond):
    engine, worker, client = pipeline
    storage = engine.get_storage()
    monkeypatch.setenv("MOCK_LLM_RESPONSE", "false")
    monkeypatch.setenv(
        "REFLEXIO_LLM_CONTEXT_LIMITS_JSON",
        '{"minimax/MiniMax-M3":1000000,"gpt-4o":65536}',
    )
    monkeypatch.setattr(
        "reflexio.server.llm.input_budget.litellm.token_counter", lambda **_: 100
    )
    dispatch = Mock(side_effect=respond)
    monkeypatch.setattr(LiteLLMClient, "_completion_with_hard_timeout", dispatch)
    _SKIPPED_CHECKPOINTS.clear()
    skip = storage.skip_extraction_window

    def capture_then_skip(window, token, reason, error):
        run = storage.get_agent_run(f"window:{window.window_id}")
        _SKIPPED_CHECKPOINTS[window.window_id] = run.generation_request_snapshot[
            "overflow"
        ]["checkpoint"]
        return skip(window, token, reason, error)

    monkeypatch.setattr(storage, "skip_extraction_window", capture_then_skip)
    assert client.post(
        "/api/publish_interaction", json=payload("truncated", force=True)
    ).json()["success"]
    worker.drain_org(storage.org_id, 1, 300)
    for _ in range(_TURNS):
        _make_due(storage)
        worker.drain_org(storage.org_id, 1, 300)
    with storage._stream_sql(read_only=True) as db:
        window_id = db.query(
            "SELECT window_id FROM extraction_windows "
            "WHERE user_id='u' AND kind='profile' ORDER BY end_seq LIMIT 1"
        )[0]["window_id"]
    return storage, window_id, dispatch


def _request_counts(dispatch) -> dict[str, int]:
    counts: dict[str, int] = {}
    for call in dispatch.call_args_list:
        params = call.args[0]
        if _extraction_request(params):
            # The thinking mode is part of a request's identity: the
            # thinking-disabled resend has its own truncation budget.
            key = json.dumps(
                [
                    params.get("model"),
                    params.get("messages"),
                    params.get("max_tokens"),
                    _thinking_disabled(params),
                ],
                sort_keys=True,
                default=str,
            )
            counts[key] = counts.get(key, 0) + 1
    return counts


def test_truncated_request_is_skipped_after_bounded_dispatches(
    pipeline, monkeypatch, caplog
):
    storage, window_id, dispatch = _run(
        pipeline, monkeypatch, _failing_extraction("length", "")
    )
    cursor, run, checkpoint = _state(storage, window_id)
    counts = _request_counts(dispatch)
    assert counts
    assert max(counts.values()) == MAX_TRUNCATED_REQUEST_DISPATCHES
    manifest = run.generation_request_snapshot["overflow"]
    # Each distinct truncated request spent at most its bounded dispatches,
    # not the remaining 128-attempt budget.
    assert len(manifest["attempts"]) == sum(counts.values())
    assert len(manifest["attempts"]) <= MAX_TRUNCATED_REQUEST_DISPATCHES * len(counts)
    assert max(checkpoint["truncated_requests"].values()) == (
        MAX_TRUNCATED_REQUEST_DISPATCHES
    )
    # The capacity hold skips the window rather than parking it.
    assert window_id in _SKIPPED_CHECKPOINTS
    assert cursor["window_id"] is None and cursor["last_error"] is None
    assert storage.extraction_status("u", "truncated") == {
        "status": "skipped",
        "reason": "input_budget_exceeded",
    }
    assert storage.count_all_profiles() == 0
    assert "error=OutputTruncatedRequestError" in caplog.text


@pytest.mark.parametrize(
    ("finish_reason", "content"), [("stop", "not json"), ("stop", "")]
)
def test_other_parse_failures_keep_retrying(
    pipeline, monkeypatch, caplog, finish_reason, content
):
    storage, window_id, dispatch = _run(
        pipeline, monkeypatch, _failing_extraction(finish_reason, content)
    )
    cursor, run, checkpoint = _state(storage, window_id)
    assert "truncated_requests" not in checkpoint
    assert max(_request_counts(dispatch).values()) > MAX_TRUNCATED_REQUEST_DISPATCHES
    assert "OutputTruncatedRequestError" not in caplog.text


def test_request_that_finishes_after_transient_truncation_is_learned(
    pipeline, monkeypatch, caplog
):
    """Reasoning truncation is often transient; a later identical dispatch can finish.

    A profile chunk child halves its batch after each cut-off reply
    (``profile_write_batches``). At a single profile it resends the identical
    request within the turn, and the coordinator still bounds it at
    ``MAX_TRUNCATED_REQUEST_DISPATCHES``; here it finishes on its last allowed
    dispatch. Each truncated turn spends a child step, so only the first page
    at each size is cut off. The stub's one profile is then written, so the
    next page answers that none remain.
    """
    truncate = _failing_extraction("length", "")
    none_remain = _failing_extraction("stop", '{"profiles": []}')
    sent: dict[str, int] = {}

    def respond(params, hard_timeout):
        first_page = "Earlier replies" not in json.dumps(params["messages"])
        if _extraction_request(params) and not first_page:
            return none_remain(params, hard_timeout)
        if _extraction_request(params):
            key = json.dumps(params.get("messages"), sort_keys=True, default=str)
            sent[key] = sent.get(key, 0) + 1
            # Every request is cut off until its last allowed dispatch.
            if sent[key] < MAX_TRUNCATED_REQUEST_DISPATCHES:
                return truncate(params, hard_timeout)
        return _respond(params, hard_timeout)

    storage, window_id, dispatch = _run(pipeline, monkeypatch, respond)
    # Thinking modes combined: on a route that can disable thinking, the
    # later dispatches are the thinking-disabled form of the same request.
    assert max(sent.values()) == MAX_TRUNCATED_REQUEST_DISPATCHES
    assert MAX_TRUNCATED_REQUEST_DISPATCHES > 2
    assert storage.extraction_status("u", "truncated")["status"] == "done"
    assert storage.count_all_profiles() > 0
    # The single-profile request was resent within the turn: no charged
    # window retry.
    assert "event=profile_write_batch_truncated" in caplog.text
    assert "size=1 next_size=1" in caplog.text
    assert "Extraction window failed" not in caplog.text
    assert "event=extraction_window_skipped" not in caplog.text


def _thinking_disabled(params) -> bool:
    return (params.get("extra_body") or {}).get("thinking") == {"type": "disabled"}


def _select_minimax_m3(pipeline, monkeypatch) -> None:
    """Pin the model the thinking-disabled resend applies to.

    Without this the generation model follows whichever provider credential the
    environment holds, so the resend path runs only where MiniMax is configured.
    """
    engine, _worker, _client = pipeline
    monkeypatch.setenv("MINIMAX_API_KEY", "mm-test-key")
    configurator = engine.request_context.configurator
    configurator.set_config(
        configurator.get_config().model_copy(
            update={"llm_config": LLMConfig(generation_model_name="minimax/MiniMax-M3")}
        )
    )


def test_thinking_disabled_resend_has_its_own_truncation_budget(pipeline, monkeypatch):
    """Thinking-on is sent once; the thinking-disabled form spends its own cap.

    The window is held only after the thinking-disabled request itself was
    truncated ``MAX_TRUNCATED_REQUEST_DISPATCHES`` times, never because the
    thinking-on dispatches used up a shared count first. A profile chunk child
    asks for a smaller batch after each cut-off reply, so each batch size is
    its own request: every thinking-on form is sent once and recorded as
    reasoning-exhausted, and only the final single-profile request, resent by
    re-armed turns, reaches the cap in its thinking-disabled form.
    """
    _select_minimax_m3(pipeline, monkeypatch)
    storage, window_id, dispatch = _run(
        pipeline, monkeypatch, _failing_extraction("length", "")
    )
    cursor, _run_row, checkpoint = _state(storage, window_id)
    extraction = [
        call.args[0]
        for call in dispatch.call_args_list
        if _extraction_request(call.args[0])
    ]

    def identity(params) -> str:
        return json.dumps(params.get("messages"), sort_keys=True, default=str)

    thinking_on = [params for params in extraction if not _thinking_disabled(params)]
    resends = [params for params in extraction if _thinking_disabled(params)]
    on_counts = {identity(params) for params in thinking_on}
    assert len(on_counts) == len(thinking_on)
    resend_counts: dict[str, int] = {}
    for params in resends:
        resend_counts[identity(params)] = resend_counts.get(identity(params), 0) + 1
    assert max(resend_counts.values()) == MAX_TRUNCATED_REQUEST_DISPATCHES
    assert max(checkpoint["truncated_requests"].values()) == (
        MAX_TRUNCATED_REQUEST_DISPATCHES
    )
    assert len(checkpoint["reasoning_exhausted_requests"]) == len(thinking_on)
    assert window_id in _SKIPPED_CHECKPOINTS and cursor["window_id"] is None


def test_thinking_disabled_resend_answer_flows_through(pipeline, monkeypatch, caplog):
    """Thinking exhausts every budget; the direct answer completes the window."""
    _select_minimax_m3(pipeline, monkeypatch)
    truncate = _failing_extraction("length", "")

    def respond(params, hard_timeout):
        if _extraction_request(params) and not _thinking_disabled(params):
            return truncate(params, hard_timeout)
        return _respond(params, hard_timeout)

    # The recovered resend logs at INFO (a failed one stays WARNING).
    with caplog.at_level(logging.INFO):
        storage, _window_id, dispatch = _run(pipeline, monkeypatch, respond)
    assert storage.extraction_status("u", "truncated")["status"] == "done"
    assert storage.count_all_profiles() > 0
    resends = [
        call.args[0]
        for call in dispatch.call_args_list
        if _extraction_request(call.args[0]) and _thinking_disabled(call.args[0])
    ]
    assert resends
    # Each resend answered at once; no request approached the truncation cap.
    assert max(_request_counts(dispatch).values()) < MAX_TRUNCATED_REQUEST_DISPATCHES
    assert "OutputTruncatedRequestError" not in caplog.text
    assert "outcome=succeeded" in caplog.text
    assert "event=llm_structured_repair_attempted" not in caplog.text


def test_turn_suspended_before_resend_resumes_thinking_disabled(
    pipeline, monkeypatch, caplog
):
    """A turn the truncated call used up resumes with the thinking-disabled form.

    Production shape: one 8,192-token reasoning call spends most of the 240s
    turn, so the guard suspends the turn before the in-turn resend is sent.
    Without the durable record the next turn re-sent the thinking-on request,
    each counting toward the truncation cap, until the window was held without
    a thinking-disabled request ever reaching the provider.
    """
    from reflexio.server.services.extraction.overflow_coordinator import (
        current_overflow_coordinator,
    )

    _select_minimax_m3(pipeline, monkeypatch)
    truncate = _failing_extraction("length", "")

    def respond(params, hard_timeout):
        if _extraction_request(params) and not _thinking_disabled(params):
            coordinator = current_overflow_coordinator.get()
            assert coordinator is not None
            coordinator._deadline = time.monotonic()  # the call used the turn
            return truncate(params, hard_timeout)
        return _respond(params, hard_timeout)

    with caplog.at_level(logging.INFO):
        storage, _window_id, dispatch = _run(pipeline, monkeypatch, respond)
    extraction = [
        call.args[0]
        for call in dispatch.call_args_list
        if _extraction_request(call.args[0])
    ]
    thinking_on = [params for params in extraction if not _thinking_disabled(params)]
    assert len(thinking_on) == 1
    assert len(extraction) > len(thinking_on)
    assert storage.extraction_status("u", "truncated")["status"] == "done"
    assert storage.count_all_profiles() > 0
    assert "OutputTruncatedRequestError" not in caplog.text
    suspended = [
        record
        for record in caplog.records
        if "event=extraction_turn_suspended " in record.getMessage()
    ]
    assert suspended
    # Suspension is routine continuation: INFO, never a warning.
    assert all(record.levelno == logging.INFO for record in suspended)
    assert "reason=turn_budget" in suspended[0].getMessage()
    assert re.search(r"request_fingerprint=[0-9a-f]{64} ", suspended[0].getMessage())
    assert "first_attempt=skipped_recorded_exhaustion" in caplog.text
