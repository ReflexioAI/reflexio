"""Paging rules for a profile chunk child's write (profile_write_batches)."""

import pytest

from reflexio.server.llm._litellm_text_generation import (
    _provider_default_max_tokens,
)
from reflexio.server.llm._litellm_types import (
    ModelProvenance,
    StructuredOutputParseError,
    StructuredOutputRepairError,
)
from reflexio.server.llm.failure import output_was_truncated
from reflexio.server.llm.input_budget import (
    ExtractionInputIntegrityError,
    InputBudgetExceededError,
    OutputTruncatedRequestError,
)
from reflexio.server.services.extraction.profile_write_batches import (
    PROFILE_WRITE_BATCH_SIZE,
    PROFILE_WRITE_MAX_BATCHES,
    ProfileWriteBatches,
    strip_request_suffix,
)
from reflexio.server.services.profile.profile_generation_service_utils import (
    StructuredProfilesOutput,
)


def _reply(*indices: int) -> StructuredProfilesOutput:
    return StructuredProfilesOutput.model_validate(
        {
            "profiles": [
                {"content": f"fact {i}", "source_span": f"quote {i}"} for i in indices
            ]
        }
    )


def test_full_batch_continues_and_short_batch_finishes():
    state = ProfileWriteBatches()
    assert not state.accept(_reply(*range(PROFILE_WRITE_BATCH_SIZE)))
    assert state.accept(_reply(PROFILE_WRITE_BATCH_SIZE))
    assert len(state.output().profiles or []) == PROFILE_WRITE_BATCH_SIZE + 1


def test_repeated_profiles_are_kept_once_and_end_the_write():
    state = ProfileWriteBatches(size=2)
    assert not state.accept(_reply(0, 1))
    # The model returned only what it already wrote: nothing new remains.
    assert state.accept(_reply(1, 0))
    assert [p["content"] for p in state.profiles] == ["fact 0", "fact 1"]


def test_a_repeat_that_adds_a_storage_instruction_is_kept():
    state = ProfileWriteBatches(size=2)
    state.accept(_reply(0))
    with_deadline = StructuredProfilesOutput.model_validate(
        {
            "profiles": [
                {
                    "content": "fact 0",
                    "source_span": "quote 0",
                    "explicit_storage_deadline": {
                        "deadline_utc": "2027-01-01T00:00:00Z",
                        "source_quote": "quote 0",
                    },
                }
            ]
        }
    )
    state.accept(with_deadline)
    profiles = state.output().profiles or []
    assert len(profiles) == 2
    assert profiles[1].explicit_storage_deadline is not None


def test_each_profile_keeps_the_model_that_wrote_it():
    state = ProfileWriteBatches(size=1)
    fallback = ModelProvenance(model_name="fallback", provider="b")
    primary = ModelProvenance(model_name="primary", provider="a")
    assert not state.accept(_reply(0), fallback)
    assert state.accept(_reply(), primary)  # the empty final page
    output, child, authored = state.completion(None, primary)
    assert [p.content for p in output.profiles or []] == ["fact 0"]
    assert authored == [fallback]
    assert child == fallback
    restored = ProfileWriteBatches.restore(state.snapshot())
    assert restored.provenances() == [fallback]


def test_suffix_lists_written_profiles_and_the_current_size():
    state = ProfileWriteBatches(size=4)
    assert "Earlier replies" not in state.request_suffix()[0]["content"]
    state.accept(_reply(0, 1, 2, 3))
    text = state.request_suffix()[0]["content"]
    assert "Return at most 4 profiles" in text
    assert '"fact 0"' in text and '"fact 3"' in text


def test_shrink_halves_then_fails_fast_at_one_profile():
    state = ProfileWriteBatches()
    sizes = [state.size]
    while state.size > 1:
        state.shrink()
        sizes.append(state.size)
    assert sizes == [8, 4, 2, 1]
    with pytest.raises(OutputTruncatedRequestError):
        state.shrink()


def test_batch_allowance_is_bounded_before_the_next_dispatch():
    state = ProfileWriteBatches(size=1)
    for index in range(PROFILE_WRITE_MAX_BATCHES):
        state.request_suffix()
        assert not state.accept(_reply(index))
    # The last accepted page is kept (and saved by the caller); the refusal
    # comes before another request, also after a restore.
    assert len(state.profiles) == PROFILE_WRITE_MAX_BATCHES
    with pytest.raises(InputBudgetExceededError):
        state.request_suffix()
    with pytest.raises(InputBudgetExceededError):
        ProfileWriteBatches.restore(state.snapshot()).request_suffix()


def test_restore_round_trips_and_refuses_tampered_state():
    state = ProfileWriteBatches(size=4)
    state.accept(_reply(0, 1, 2, 3))
    assert ProfileWriteBatches.restore(state.snapshot()) == state
    assert ProfileWriteBatches.restore(None) == ProfileWriteBatches()
    for tampered in (
        {**state.snapshot(), "size": 0},
        {**state.snapshot(), "size": PROFILE_WRITE_BATCH_SIZE + 1},
        {**state.snapshot(), "extra": 1},
        {**state.snapshot(), "profiles": [{"content": None}]},
        {**state.snapshot(), "models": []},
        {**state.snapshot(), "models": [{"unknown": 1}] * 4},
        [],
    ):
        with pytest.raises(ExtractionInputIntegrityError):
            ProfileWriteBatches.restore(tampered)


def test_strip_request_suffix_keeps_tool_turns_and_refuses_changes():
    sent = [{"role": "user", "content": "seed"}]
    suffix = [{"role": "user", "content": "batch"}]
    tool_turn = [{"role": "assistant", "content": None}, {"role": "tool"}]
    assert strip_request_suffix([*sent, *suffix, *tool_turn], sent, suffix) == [
        *sent,
        *tool_turn,
    ]
    with pytest.raises(ExtractionInputIntegrityError):
        strip_request_suffix([*sent, *tool_turn], sent, suffix)


def test_output_was_truncated_sees_a_cut_off_repair_ladder():
    cut = StructuredOutputRepairError(
        "Structured output repair exhausted",
        failure_kind="parse",
        model="m",
        finish_reason="length",
    )
    assert output_was_truncated(cut)
    parse = StructuredOutputParseError("bad", finish_reason="length")
    assert not output_was_truncated(RuntimeError("unrelated"))
    try:
        raise RuntimeError("loop failed") from parse
    except RuntimeError as wrapped:
        assert output_was_truncated(wrapped)
    assert not output_was_truncated(
        StructuredOutputRepairError(
            "Structured output repair exhausted",
            failure_kind="semantic",
            model="m",
            finish_reason="stop",
        )
    )


def test_step_cap_raises_only_the_provider_default():
    # MiniMax's provider default is raised for the request...
    assert _provider_default_max_tokens("minimax/MiniMax-M3", 16_384) == 16_384
    assert _provider_default_max_tokens("minimax/MiniMax-M3", None) == 8_192
    # ...never lowered, and a route with no provider default keeps none, so
    # its advertised maximum (or configured cap) still decides.
    assert _provider_default_max_tokens("minimax/MiniMax-M3", 1_024) == 8_192
    assert _provider_default_max_tokens("openai/gpt-4o", 16_384) is None


def test_a_later_transport_failure_is_not_read_as_truncation():
    """The thinking-off resend that follows a cut-off can itself time out."""
    try:
        raise StructuredOutputParseError("cut off", finish_reason="length")
    except StructuredOutputParseError:
        try:
            raise TimeoutError("resend timed out")
        except TimeoutError as latest:
            assert not output_was_truncated(latest)


def test_step_cap_respects_the_advertised_output_maximum():
    # A MiniMax fallback that advertises 8,192 keeps 8,192.
    assert _provider_default_max_tokens("minimax/MiniMax-M2.5", 16_384) == 8_192


def test_a_later_reply_that_fit_is_not_read_as_truncation():
    """A thinking-off resend that ended with ``stop`` but still failed fit."""
    try:
        raise StructuredOutputParseError("cut off", finish_reason="length")
    except StructuredOutputParseError:
        try:
            raise StructuredOutputRepairError(
                "Structured output repair exhausted",
                failure_kind="semantic",
                model="m",
                finish_reason="stop",
            )
        except StructuredOutputRepairError as latest:
            assert not output_was_truncated(latest)


def test_exclusion_list_lets_a_later_page_add_a_storage_instruction():
    state = ProfileWriteBatches(size=1)
    state.accept(_reply(0))
    text = state.request_suffix()[0]["content"]
    assert '"has_storage_deadline": false' in text
    assert "only to add an explicit storage deadline or forget quote" in text
