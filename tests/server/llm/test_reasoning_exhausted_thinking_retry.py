"""A reasoning-exhausted answer is resent once with thinking disabled.

MiniMax counts thinking tokens toward ``max_tokens``; a body cut off by the
limit after reasoning spent the budget (blank, or a barely started answer) is
resent ONCE with ``thinking: disabled`` instead of the same-cap repair turn,
and only on routes that accept disabling thinking.
"""

import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from reflexio.server.llm._litellm_types import (
    CategorizedValidationMessage,
    log_safe_validation_error_category,
)
from reflexio.server.llm._model_compat import (
    MINIMAX_PREVIEW_MODEL,
    reasoning_exhausted_retry_extra_body,
)
from reflexio.server.llm.input_budget import extraction_reasoning_exhaustion
from reflexio.server.llm.litellm_client import (
    LiteLLMClient,
    LiteLLMClientError,
    LiteLLMConfig,
    StructuredOutputRepairError,
)
from reflexio.server.services.extraction.profile_package_preparation import (
    _digest,
    _is_thinking_disabled_retry,
)

M3 = "minimax/MiniMax-M3"
VALID = '{"answer": "ok", "score": 42}'
EXHAUSTED = ("\n\n", "length")
# The production shape that parked windows: reasoning took nearly the whole
# 8,192-token budget and the JSON answer was cut off after a few characters.
CUT_AFTER_REASONING = ('{"answer": "o', "length")
DISABLED = {"thinking": {"type": "disabled"}}


class Answer(BaseModel):
    answer: str
    score: int


def _validator(output: BaseModel) -> list[str]:
    assert isinstance(output, Answer)
    return [] if output.score == 42 else [f"score must be 42, got {output.score}"]


def _response(
    content: str, finish_reason: str, reasoning_tokens: int = 8191
) -> MagicMock:
    choice = MagicMock()
    choice.message.content = content
    choice.message.tool_calls = None
    choice.message.refusal = None
    choice.message.stop_reason = None
    choice.stop_reason = None
    choice.finish_reason = finish_reason
    resp = MagicMock()
    resp.choices = [choice]
    resp.model = "served-model"
    resp.stop_reason = None
    resp.usage = MagicMock(prompt_tokens=10, completion_tokens=8192, total_tokens=1)
    resp.usage.completion_tokens_details = MagicMock(reasoning_tokens=reasoning_tokens)
    resp.usage.prompt_tokens_details = None
    resp.usage.cache_creation_input_tokens = None
    resp.usage.cache_read_input_tokens = None
    return resp


def _run(
    model: str,
    responses: list[tuple[str, str] | tuple[str, str, int]],
    caplog: pytest.LogCaptureFixture,
    validator: Any = _validator,
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], Any]:
    """Serve ``responses`` in order; return the sent params and the result/error.

    ``validator=None`` serves the plain (no-validator) rung.
    """
    calls: list[dict[str, Any]] = []

    def fake_completion(**params: Any) -> MagicMock:
        calls.append(params)
        content, finish_reason, *reasoning_tokens = responses[len(calls) - 1]
        return _response(content, finish_reason, *reasoning_tokens)

    client = LiteLLMClient(LiteLLMConfig(model=model, fallback_models=[]))
    with (
        patch("litellm.completion", side_effect=fake_completion),
        caplog.at_level(logging.INFO),
    ):
        try:
            outcome: Any = client.generate_chat_response_with_provenance(
                [{"role": "user", "content": "extract"}],
                response_format=Answer,
                max_tokens=8192,
                fallback_models=[],
                **(
                    {"structured_output_validator": validator}
                    if validator is not None
                    else {}
                ),
                **kwargs,
            )
        except LiteLLMClientError as exc:
            outcome = exc
    return calls, outcome


def _events(caplog: pytest.LogCaptureFixture, event: str) -> list[str]:
    return [
        r.getMessage() for r in caplog.records if f"event={event} " in r.getMessage()
    ]


def _levels(caplog: pytest.LogCaptureFixture, event: str) -> list[int]:
    return [r.levelno for r in caplog.records if f"event={event} " in r.getMessage()]


def test_exhausted_answer_is_resent_once_without_thinking(caplog):
    calls, result = _run(M3, [EXHAUSTED, (VALID, "stop")], caplog)

    assert len(calls) == 2
    assert calls[0].get("extra_body") is None
    assert calls[1]["extra_body"] == DISABLED
    # The ORIGINAL prompt, not a repair conversation, at the same cap.
    assert calls[1]["messages"] == calls[0]["messages"]
    assert calls[1]["max_tokens"] == calls[0]["max_tokens"] == 8192
    assert result.value == Answer(answer="ok", score=42)
    assert result.thinking_disabled is True
    assert not _events(caplog, "llm_structured_repair_attempted")
    (line,) = _events(caplog, "llm_reasoning_exhausted_retry")
    assert "thinking=disabled outcome=succeeded" in line
    assert "reasoning_tokens=8191" in line
    # A recovered answer is routine: INFO, so it does not count as a warning.
    assert _levels(caplog, "llm_reasoning_exhausted_retry") == [logging.INFO]


def test_answer_cut_off_after_reasoning_is_resent_without_thinking(caplog):
    """A partial answer behind a spent reasoning budget is not repaired at the cap.

    Before the fix this was classified ``parse`` and sent to the same-cap
    repair turn with thinking on, which truncated again; four such
    dispatches of the same request parked the extraction window.
    """
    calls, result = _run(M3, [CUT_AFTER_REASONING, (VALID, "stop")], caplog)

    assert len(calls) == 2
    assert calls[0].get("extra_body") is None
    assert calls[1]["extra_body"] == DISABLED
    assert calls[1]["messages"] == calls[0]["messages"]
    assert result.value == Answer(answer="ok", score=42)
    assert result.thinking_disabled is True
    assert not _events(caplog, "llm_structured_repair_attempted")
    (line,) = _events(caplog, "llm_reasoning_exhausted_retry")
    assert "thinking=disabled outcome=succeeded" in line


@pytest.mark.parametrize("reasoning_tokens", [0, 4096], ids=["none", "half"])
def test_answer_cut_off_by_its_own_length_still_repairs(caplog, reasoning_tokens):
    """Disabling thinking frees nothing when the answer itself used the budget."""
    calls, result = _run(
        M3,
        [('{"answer": "o', "length", reasoning_tokens), (VALID, "stop")],
        caplog,
    )

    assert len(calls) == 2
    assert all(call.get("extra_body") is None for call in calls)
    assert result.thinking_disabled is False
    (line,) = _events(caplog, "llm_structured_repair_attempted")
    assert "failure_kind=parse" in line
    assert not _events(caplog, "llm_reasoning_exhausted_retry")


def test_caller_extra_body_is_kept_beside_disabled_thinking(caplog):
    calls, result = _run(
        M3, [EXHAUSTED, (VALID, "stop")], caplog, extra_body={"reasoning_split": True}
    )

    assert calls[1]["extra_body"] == {"reasoning_split": True, **DISABLED}
    assert result.thinking_disabled is True


@pytest.mark.parametrize(
    ("retry", "outcome"),
    [
        (EXHAUSTED, "reasoning_exhausted"),
        (("not json", "stop"), "parse"),
        (('{"answer": "bad", "score": 1}', "stop"), "semantic"),
    ],
)
def test_failed_resend_falls_through_without_another_call(caplog, retry, outcome):
    calls, error = _run(M3, [EXHAUSTED, retry], caplog)

    assert len(calls) == 2
    assert isinstance(error, StructuredOutputRepairError)
    assert error.failure_kind == ("semantic" if outcome == "semantic" else "parse")
    assert not _events(caplog, "llm_structured_repair_attempted")
    (line,) = _events(caplog, "llm_reasoning_exhausted_retry")
    assert f"thinking=disabled outcome={outcome}" in line
    # A resend that did not recover the answer stays a WARNING.
    assert _levels(caplog, "llm_reasoning_exhausted_retry") == [logging.WARNING]


@pytest.mark.parametrize(
    "first",
    [("not json", "stop"), ('{"answer": "bad", "score": 1}', "stop")],
    ids=["parse", "semantic"],
)
def test_parse_and_semantic_failures_still_repair(caplog, first):
    calls, result = _run(M3, [first, (VALID, "stop")], caplog)

    assert len(calls) == 2
    assert all(call.get("extra_body") is None for call in calls)
    # The repair turn echoes the answer and names the errors, as before.
    assert len(calls[1]["messages"]) == len(calls[0]["messages"]) + 2
    assert result.thinking_disabled is False
    assert len(_events(caplog, "llm_structured_repair_attempted")) == 1
    assert not _events(caplog, "llm_reasoning_exhausted_retry")


@pytest.mark.parametrize(
    ("model", "kwargs"),
    [
        (MINIMAX_PREVIEW_MODEL, {}),
        ("gpt-4o", {}),
        (M3, {"extra_body": {"thinking": {"type": "adaptive"}}}),
    ],
    ids=["flash-rejects-disabled", "other-provider", "caller-chose-thinking"],
)
def test_routes_that_cannot_disable_thinking_keep_the_repair(caplog, model, kwargs):
    calls, result = _run(model, [EXHAUSTED, (VALID, "stop")], caplog, **kwargs)

    assert len(calls) == 2
    assert all(
        (call.get("extra_body") or {}).get("thinking") != {"type": "disabled"}
        for call in calls
    )
    assert result.thinking_disabled is False
    (line,) = _events(caplog, "llm_structured_repair_attempted")
    assert "failure_kind=reasoning_exhausted" in line
    assert not _events(caplog, "llm_reasoning_exhausted_retry")


def test_retry_body_is_offered_only_where_documented():
    assert reasoning_exhausted_retry_extra_body({"model": M3}) == DISABLED
    assert (
        reasoning_exhausted_retry_extra_body({"model": MINIMAX_PREVIEW_MODEL}) is None
    )
    assert (
        reasoning_exhausted_retry_extra_body({"model": "minimax/MiniMax-M2.7"}) is None
    )
    assert (
        reasoning_exhausted_retry_extra_body(
            {"model": M3, "thinking": {"type": "adaptive"}}
        )
        is None
    )


def _contract(params: dict[str, Any]) -> str:
    return _digest(LiteLLMClient._completion_request_contract_from_params(params))


def test_pinned_profile_contract_admits_only_the_derived_resend():
    expected = {"model": M3, "max_tokens": 8192, "temperature": 0, "messages": []}
    resend = {**expected, "extra_body": DISABLED}

    assert _is_thinking_disabled_retry(LiteLLMClient, expected, _contract(resend))
    for drifted in (
        {**expected, "extra_body": {"thinking": {"type": "adaptive"}}},
        {**resend, "temperature": 1},
        {**resend, "max_tokens": 4096},
    ):
        assert not _is_thinking_disabled_retry(
            LiteLLMClient, expected, _contract(drifted)
        )
    flash = {**expected, "model": MINIMAX_PREVIEW_MODEL}
    assert not _is_thinking_disabled_retry(
        LiteLLMClient, flash, _contract({**flash, "extra_body": DISABLED})
    )


@pytest.mark.parametrize(
    "first", [EXHAUSTED, CUT_AFTER_REASONING], ids=["blank", "cut"]
)
def test_plain_path_resends_without_thinking(caplog, first):
    """The no-validator rung's one retry is the thinking-disabled resend.

    It must not re-issue the request byte-identically, thinking on, at the
    same cap -- the reply that had just reasoned the whole budget away.
    """
    calls, result = _run(M3, [first, (VALID, "stop")], caplog, validator=None)

    assert len(calls) == 2
    assert calls[0].get("extra_body") is None
    assert calls[1]["extra_body"] == DISABLED
    assert calls[1]["messages"] == calls[0]["messages"]
    assert result.value == Answer(answer="ok", score=42)
    assert result.thinking_disabled is True
    assert not _events(caplog, "llm_parse_retry")
    (line,) = _events(caplog, "llm_reasoning_exhausted_retry")
    assert "thinking=disabled outcome=succeeded" in line
    assert _levels(caplog, "llm_reasoning_exhausted_retry") == [logging.INFO]


def test_plain_path_failed_resend_makes_no_further_call(caplog):
    calls, result = _run(M3, [EXHAUSTED, ("not json", "stop")], caplog, validator=None)

    assert len(calls) == 2
    assert calls[1]["extra_body"] == DISABLED
    assert isinstance(result, LiteLLMClientError)
    (line,) = _events(caplog, "llm_reasoning_exhausted_retry")
    assert "thinking=disabled outcome=parse" in line
    assert _levels(caplog, "llm_reasoning_exhausted_retry") == [logging.WARNING]


def test_plain_path_keeps_identical_reissue_where_thinking_stays_on(caplog):
    calls, result = _run(
        MINIMAX_PREVIEW_MODEL, [EXHAUSTED, (VALID, "stop")], caplog, validator=None
    )

    assert len(calls) == 2
    assert all(call.get("extra_body") is None for call in calls)
    assert result.thinking_disabled is False
    (line,) = _events(caplog, "llm_parse_retry")
    assert "failure_kind=reasoning_exhausted" in line
    assert not _events(caplog, "llm_reasoning_exhausted_retry")


def test_repair_attempt_and_recovery_log_at_info(caplog):
    """A repair that recovers is routine (most do): neither line is a warning."""
    calls, result = _run("gpt-4o", [("not json", "stop"), (VALID, "stop")], caplog)

    assert len(calls) == 2
    assert not isinstance(result, LiteLLMClientError)
    assert _levels(caplog, "llm_structured_repair_attempted") == [logging.INFO]
    assert _levels(caplog, "llm_structured_repair_succeeded") == [logging.INFO]
    assert not _events(caplog, "llm_structured_repair_exhausted")


def test_repair_that_does_not_recover_still_warns(caplog):
    """The attempt is INFO, but an exhausted repair is the actionable WARNING."""
    calls, error = _run("gpt-4o", [("not json", "stop"), ("still not", "stop")], caplog)

    assert len(calls) == 2
    assert isinstance(error, StructuredOutputRepairError)
    assert _levels(caplog, "llm_structured_repair_attempted") == [logging.INFO]
    assert _levels(caplog, "llm_structured_repair_exhausted") == [logging.WARNING]


class _RecordedExhaustion:
    """A scoped extraction journal that already recorded this request."""

    def record_reasoning_exhausted(self) -> None:
        raise AssertionError("the recorded request must not be recorded again")

    def reasoning_exhausted(self, params: Any) -> bool:
        return True


def _run_recorded(
    responses: list[tuple[str, str] | tuple[str, str, int]],
    caplog: pytest.LogCaptureFixture,
    validator: Any = _validator,
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], Any]:
    """``_run`` after an earlier turn recorded the request's reasoning exhaustion."""
    token = extraction_reasoning_exhaustion.set(_RecordedExhaustion())
    try:
        return _run(M3, responses, caplog, validator=validator, **kwargs)
    finally:
        extraction_reasoning_exhaustion.reset(token)


BAD_REPLIES = [
    pytest.param(("not json", "stop"), "parse", id="parse"),
    pytest.param(('{"answer": "bad", "score": 1}', "stop"), "semantic", id="semantic"),
]


@pytest.mark.parametrize(("first", "kind"), BAD_REPLIES)
def test_recorded_exhaustion_repairs_a_written_reply_once(caplog, first, kind):
    """Production shape: every attempt after the journal entry was ONE sample.

    With thinking skipped, a written reply that failed parse or validation
    raised at once, so each retry of the window re-drew the same uncorrected
    single sample. The thinking-off call is the rung's first call, so it keeps
    the normal repair turn -- still thinking-off.
    """
    calls, result = _run_recorded(
        [first, (VALID, "stop"), (VALID, "stop")],
        caplog,
        extra_headers={"Idempotency-Key": "attempt-key"},
    )

    assert len(calls) == 2
    assert all(call["extra_body"] == DISABLED for call in calls)
    # The repair echoes the reply and names the errors after the ORIGINAL prompt.
    assert calls[1]["messages"][:-2] == calls[0]["messages"]
    assert calls[1]["messages"][-2] == {"role": "assistant", "content": first[0]}
    assert calls[1]["messages"][-1]["role"] == "user"
    # Re-keyed again: the thinking-off call already used the corrective key.
    keys = [call["extra_headers"]["Idempotency-Key"] for call in calls]
    assert len({"attempt-key", *keys}) == 3
    assert result.value == Answer(answer="ok", score=42)
    assert result.thinking_disabled is True
    (attempted,) = _events(caplog, "llm_structured_repair_attempted")
    assert f"failure_kind={kind} thinking=disabled" in attempted
    assert "first_attempt=skipped_recorded_exhaustion" in attempted
    assert _levels(caplog, "llm_structured_repair_succeeded") == [logging.INFO]
    assert not _events(caplog, "llm_reasoning_exhausted_retry")


@pytest.mark.parametrize(("first", "kind"), BAD_REPLIES)
@pytest.mark.parametrize(
    ("repair", "repair_kind"),
    [
        (("still not json", "stop"), "parse"),
        (('{"answer": "bad", "score": 2}', "stop"), "semantic"),
        (EXHAUSTED, "reasoning_exhausted"),
    ],
    ids=["repair-parse", "repair-semantic", "repair-blank"],
)
def test_recorded_exhaustion_failed_repair_raises_after_two_calls(
    caplog, first, kind, repair, repair_kind
):
    calls, error = _run_recorded([first, repair, (VALID, "stop")], caplog)

    assert len(calls) == 2
    assert isinstance(error, StructuredOutputRepairError)
    assert error.failure_kind == ("semantic" if repair_kind == "semantic" else "parse")
    assert error.raw_content == repair[0]
    if kind == "semantic" or repair_kind == "semantic":
        # Roll-forward keeps the latest reply that parsed.
        assert error.parsed_output is not None
    (line,) = _events(caplog, "llm_reasoning_exhausted_retry")
    assert f"outcome={repair_kind} repair=failed" in line
    assert _levels(caplog, "llm_reasoning_exhausted_retry") == [logging.WARNING]


@pytest.mark.parametrize(
    "first",
    [EXHAUSTED, CUT_AFTER_REASONING, ("", "stop"), ('{"answer": "o', "length", 0)],
    ids=["blank", "cut", "empty", "cut-by-own-length"],
)
def test_recorded_exhaustion_unwritten_reply_is_not_repaired(caplog, first):
    """Only a finished reply is corrected: the rung fails on one call otherwise."""
    calls, error = _run_recorded([first, (VALID, "stop")], caplog)

    assert len(calls) == 1
    assert isinstance(error, StructuredOutputRepairError)
    assert not _events(caplog, "llm_structured_repair_attempted")
    assert _levels(caplog, "llm_reasoning_exhausted_retry") == [logging.WARNING]


def test_recorded_exhaustion_plain_path_is_unchanged(caplog):
    """The plain rung has no validator and keeps its one thinking-off call."""
    calls, error = _run_recorded(
        [("not json", "stop"), (VALID, "stop")], caplog, validator=None
    )

    assert len(calls) == 1
    assert isinstance(error, LiteLLMClientError)


def test_thinking_off_failure_logs_carry_no_content(caplog):
    """The failure lines name which rule failed, never the reply or user text."""
    reply_secret = "REPLY-SECRET-5c1e"
    validator_secret = "VALIDATOR-SECRET-90ab"

    def validator(output: BaseModel) -> list[str]:
        return [
            CategorizedValidationMessage(
                f"quote {validator_secret!r} is not in the source", "quote_not_exact"
            ),
            f"unseen ref {validator_secret}\nWARNING event=FABRICATED",
        ]

    calls, error = _run_recorded(
        [
            (f'{{"answer": "{reply_secret}"}}', "stop"),
            (f'{{"answer": "{reply_secret}", "score": 7}}', "stop"),
        ],
        caplog,
        validator=validator,
    )

    assert len(calls) == 2
    assert isinstance(error, StructuredOutputRepairError)
    # The validator's full messages still reach the caller and the repair prompt.
    assert validator_secret in error.validation_errors[0]
    (attempted,) = _events(caplog, "llm_structured_repair_attempted")
    # Parse failure: pydantic's location and tag, never the input.
    assert "errors=score: missing" in attempted
    (line,) = _events(caplog, "llm_reasoning_exhausted_retry")
    assert (
        "repair semantic_error_count=2 "
        "semantic_error_categories=quote_not_exact,uncategorized"
    ) in line
    for secret in (reply_secret, validator_secret, "FABRICATED"):
        assert secret not in caplog.text
    assert all("\n" not in record.getMessage() for record in caplog.records)


def test_categorized_message_is_a_fixed_identifier_that_survives_pickling():
    import pickle

    message = CategorizedValidationMessage("text", "quote_not_exact")
    restored = pickle.loads(pickle.dumps(message))  # noqa: S301 - own bytes
    assert restored == "text"
    assert log_safe_validation_error_category(restored) == "quote_not_exact"
    assert log_safe_validation_error_category("text") == "uncategorized"
    with pytest.raises(ValueError):
        CategorizedValidationMessage("text", "has spaces: customer text")
    message.category = "customer text"
    assert log_safe_validation_error_category(message) == "uncategorized"


def test_refused_thinking_off_repair_keeps_first_parsed_provenance(caplog):
    """Salvage callers pair the first parsed reply with its model attribution."""
    calls, error = _run_recorded(
        [('{"answer": "bad", "score": 1}', "stop"), ("", "content_filter")],
        caplog,
    )

    assert len(calls) == 2
    assert isinstance(error, StructuredOutputRepairError)
    assert error.failure_kind == "refusal"
    assert error.first_parsed_provenance is not None
    (line,) = _events(caplog, "llm_reasoning_exhausted_retry")
    assert "outcome=refusal repair=refused" in line
