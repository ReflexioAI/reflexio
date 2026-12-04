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
)
from reflexio.server.services.extraction.profile_write_batches import (
    PROFILE_WRITE_BATCH_SIZE,
    PROFILE_WRITE_MAX_BATCHES,
    PROFILE_WRITE_MAX_REPEATED_REPLIES,
    ProfileWriteBatches,
    ProfileWriteRepeatedError,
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


def test_a_duplicate_only_reply_does_not_end_the_write():
    """#1264 item 1: only an explicit empty reply means "done"."""
    state = ProfileWriteBatches(size=2)
    assert not state.accept(_reply(0, 1))
    # The model repeated what it already wrote while more remain. Ending here
    # published an incomplete set; it gets a correction request instead.
    assert not state.accept(_reply(1, 0))
    assert (
        "added no profile that is not already listed"
        in (state.request_suffix()[0]["content"])
    )
    assert not state.accept(_reply(2, 3))
    # A progress page clears the correction.
    assert (
        "added no profile that is not already listed"
        not in (state.request_suffix()[0]["content"])
    )
    assert state.accept(_reply())
    assert [p["content"] for p in state.profiles] == [f"fact {i}" for i in range(4)]
    assert state.batches == 2  # pages that added profiles


def test_a_short_duplicate_only_reply_does_not_end_the_write():
    state = ProfileWriteBatches(size=4)
    assert not state.accept(_reply(0, 1, 2, 3))
    assert not state.accept(_reply(0))  # fewer than size, but nothing new
    assert state.accept(_reply(4))
    assert len(state.profiles) == 5


def test_a_short_reply_with_a_repeat_keeps_its_new_profile_and_continues():
    state = ProfileWriteBatches(size=4)
    assert not state.accept(_reply(0, 1, 2, 3))
    # Short, but it repeats "fact 0": the model is not following the list.
    assert not state.accept(_reply(0, 4))
    assert state.accept(_reply(5))
    assert [p["content"] for p in state.profiles] == [f"fact {i}" for i in range(6)]


def test_repeated_duplicate_only_replies_are_bounded_and_never_finish():
    state = ProfileWriteBatches(size=1)
    state.accept(_reply(0))
    for _ in range(PROFILE_WRITE_MAX_REPEATED_REPLIES):
        assert not state.accept(_reply(0))
    saved = state.snapshot()
    # One more fails the turn (an ordinary retry), and records nothing: the
    # retry resends the same correction request from the saved state.
    with pytest.raises(ProfileWriteRepeatedError):
        state.accept(_reply(0))
    restored = ProfileWriteBatches.restore(saved)
    assert restored.repeated == PROFILE_WRITE_MAX_REPEATED_REPLIES
    assert (
        "added no profile that is not already listed"
        in (restored.request_suffix()[0]["content"])
    )
    assert restored.accept(_reply())
    assert [p["content"] for p in restored.profiles] == ["fact 0"]


def test_an_oversized_reply_is_charged_by_size_and_loses_nothing():
    """#1264 item 4: the size is enforced against the allowance, not dropped."""
    state = ProfileWriteBatches(size=2)
    # Five new profiles at size 2: all kept (they are validated, and nothing
    # makes the model return them again), charged as three pages, and the
    # reply never ends the write.
    assert not state.accept(_reply(0, 1, 2, 3, 4))
    assert [p["content"] for p in state.profiles] == [f"fact {i}" for i in range(5)]
    assert len(state.models) == 5
    assert state.batches == 3
    # Even when the next reply says none remain, nothing was dropped.
    assert state.accept(_reply())
    assert len(state.output().profiles or []) == 5


def test_an_oversized_reply_cannot_exceed_the_allowance():
    state = ProfileWriteBatches(size=1)
    for index in range(PROFILE_WRITE_MAX_BATCHES - 1):
        state.accept(_reply(index))
    before = state.snapshot()
    with pytest.raises(InputBudgetExceededError):
        state.accept(_reply(100, 101))
    assert state.snapshot() == before


def test_a_salvaged_cut_off_reply_is_kept_but_never_ends_the_write():
    """A reply cut off by its output limit can parse as a short page."""
    state = ProfileWriteBatches(size=8)
    assert not state.accept(_reply(0), cut_off=True)
    assert [p["content"] for p in state.profiles] == ["fact 0"]
    assert state.accept(_reply(1, 2))
    assert len(state.profiles) == 3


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


def test_shrink_halves_then_stays_at_one_profile():
    """#1264 item 2: a cut-off single profile is resent, not failed at once.

    The identical single-profile request is bounded by the coordinator's
    ``MAX_TRUNCATED_REQUEST_DISPATCHES`` guard and the child's step budget.
    """
    state = ProfileWriteBatches()
    sizes = [state.size]
    for _ in range(4):
        state.shrink()
        sizes.append(state.size)
    assert sizes == [8, 4, 2, 1, 1]


def test_the_last_full_batch_gets_its_final_empty_reply_check():
    """#1264 item 3: exactly the allowance still completes."""
    state = ProfileWriteBatches(size=1)
    for index in range(PROFILE_WRITE_MAX_BATCHES):
        state.request_suffix()
        assert not state.accept(_reply(index))
    assert len(state.profiles) == PROFILE_WRITE_MAX_BATCHES
    restored = ProfileWriteBatches.restore(state.snapshot())
    restored.request_suffix()  # the final check is dispatched
    assert restored.accept(_reply())
    assert len(restored.output().profiles or []) == PROFILE_WRITE_MAX_BATCHES


def test_a_page_beyond_the_batch_allowance_is_refused():
    state = ProfileWriteBatches(size=1)
    for index in range(PROFILE_WRITE_MAX_BATCHES):
        state.accept(_reply(index))
    with pytest.raises(InputBudgetExceededError):
        state.accept(_reply(PROFILE_WRITE_MAX_BATCHES))
    assert len(state.profiles) == PROFILE_WRITE_MAX_BATCHES
    # A repeat at the limit is a correction, not a capacity verdict.
    assert not state.accept(_reply(0))


def test_restore_round_trips_and_refuses_tampered_state():
    state = ProfileWriteBatches(size=4)
    state.accept(_reply(0, 1, 2, 3))
    assert ProfileWriteBatches.restore(state.snapshot()) == state
    assert ProfileWriteBatches.restore(None) == ProfileWriteBatches()
    # State saved before the correction counter existed still restores.
    assert "repeated" not in state.snapshot()
    state.accept(_reply(0))
    assert ProfileWriteBatches.restore(state.snapshot()) == state
    for tampered in (
        {**state.snapshot(), "size": 0},
        {**state.snapshot(), "size": PROFILE_WRITE_BATCH_SIZE + 1},
        {**state.snapshot(), "batches": PROFILE_WRITE_MAX_BATCHES + 1},
        {**state.snapshot(), "repeated": PROFILE_WRITE_MAX_REPEATED_REPLIES + 1},
        {**state.snapshot(), "repeated": True},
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


def test_record_turn_reads_a_salvaged_cut_off_from_the_finish_reason():
    from reflexio.server.llm.tools import ToolLoopResult, ToolLoopTrace

    state = ProfileWriteBatches()
    result = ToolLoopResult(
        ctx=None,
        trace=ToolLoopTrace(),
        finished_reason="structured_output",
        structured_output=_reply(0),
        finish_reason="length",
    )
    assert state.record_turn(result, completed=True, log_context="") == "progress"
    assert state.size == PROFILE_WRITE_BATCH_SIZE // 2  # it did not fit
    stopped = result.model_copy(
        update={"structured_output": _reply(1), "finish_reason": "stop"}
    )
    assert state.record_turn(stopped, completed=True, log_context="") == "finished"
    assert len(state.profiles) == 2


def test_a_cut_off_repeat_shrinks_before_it_counts_as_a_repeat():
    """The cut-off may have hidden the new profiles: ask for fewer first."""
    state = ProfileWriteBatches(size=4)
    state.accept(_reply(0, 1, 2, 3))
    state.repeated = PROFILE_WRITE_MAX_REPEATED_REPLIES
    assert not state.accept(_reply(0), cut_off=True)
    assert state.repeated == PROFILE_WRITE_MAX_REPEATED_REPLIES
    # At a single profile there is nothing smaller to ask for, so it is a
    # repeat again, and bounded as one.
    state.size = 1
    with pytest.raises(ProfileWriteRepeatedError):
        state.accept(_reply(0), cut_off=True)


def test_a_cut_off_empty_page_does_not_end_the_write():
    """An empty list parsed from an unfinished reply is not "none remain"."""
    state = ProfileWriteBatches(size=2)
    state.accept(_reply(0, 1))
    assert not state.accept(_reply(), cut_off=True)  # shrink path
    state.size = 1
    assert not state.accept(_reply(), cut_off=True)  # a bounded repeat
    assert state.repeated == 1
    assert state.accept(_reply())
