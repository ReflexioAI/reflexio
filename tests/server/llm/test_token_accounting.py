"""Unit tests for the OSS per-run token accounting helpers.

Covers ``RunTokenTotals.add`` (including the ``int(x or 0)`` None->0 coercion),
``sum_trace_tokens`` (the missing/empty ``turns`` guard and summation across
turns), and the run-scoped ``RunTokenCapture`` — whose three load-bearing
properties are the absent-by-default ContextVar, the fresh object per run, and
the observation COUNT that distinguishes "saw nothing" from "saw zeros".
"""

import contextvars
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from reflexio.server.llm import token_accounting
from reflexio.server.llm.token_accounting import (
    USAGE_RECORD_FIELDS,
    RunTokenCapture,
    RunTokenTotals,
    begin_run_token_capture,
    is_usage_record,
    recordable_reasoning_tokens,
    reported_reasoning_tokens,
    run_token_capture,
    sum_trace_tokens,
)


def test_run_token_totals_default_zero() -> None:
    """A fresh RunTokenTotals starts at zero on both counters."""
    totals = RunTokenTotals()
    assert totals.prompt_tokens == 0
    assert totals.completion_tokens == 0


def test_add_accumulates_across_calls() -> None:
    """Repeated .add calls accumulate prompt and completion tokens independently."""
    totals = RunTokenTotals()
    totals.add(prompt_tokens=10, completion_tokens=3)
    totals.add(prompt_tokens=5, completion_tokens=7)
    assert totals.prompt_tokens == 15
    assert totals.completion_tokens == 10


def test_add_coerces_none_to_zero() -> None:
    """None token values are coerced to 0 via int(x or 0), not raising."""
    totals = RunTokenTotals(prompt_tokens=4, completion_tokens=2)
    totals.add(prompt_tokens=None, completion_tokens=None)
    assert totals.prompt_tokens == 4
    assert totals.completion_tokens == 2


def test_add_mixed_none_and_value() -> None:
    """A None on one axis coerces to 0 while the other axis still accumulates."""
    totals = RunTokenTotals()
    totals.add(prompt_tokens=None, completion_tokens=9)
    totals.add(prompt_tokens=6, completion_tokens=None)
    assert totals.prompt_tokens == 6
    assert totals.completion_tokens == 9


def test_sum_trace_tokens_empty_turns() -> None:
    """A trace whose turns list is empty folds to zeros."""
    trace = SimpleNamespace(turns=[])
    totals = sum_trace_tokens(trace)
    assert totals.prompt_tokens == 0
    assert totals.completion_tokens == 0


def test_sum_trace_tokens_missing_turns_attribute() -> None:
    """A trace with no ``turns`` attribute at all folds to zeros (getattr default)."""
    trace = SimpleNamespace()
    totals = sum_trace_tokens(trace)
    assert totals.prompt_tokens == 0
    assert totals.completion_tokens == 0


def test_sum_trace_tokens_none_turns() -> None:
    """A trace whose ``turns`` is None folds to zeros via the ``or []`` guard."""
    trace = SimpleNamespace(turns=None)
    totals = sum_trace_tokens(trace)
    assert totals.prompt_tokens == 0
    assert totals.completion_tokens == 0


def test_sum_trace_tokens_sums_multiple_turns() -> None:
    """Token counts are summed across multiple turns."""
    trace = SimpleNamespace(
        turns=[
            SimpleNamespace(prompt_tokens=10, completion_tokens=2),
            SimpleNamespace(prompt_tokens=20, completion_tokens=5),
            SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        ]
    )
    totals = sum_trace_tokens(trace)
    assert totals.prompt_tokens == 31
    assert totals.completion_tokens == 8


def test_sum_trace_tokens_turn_missing_token_attrs() -> None:
    """Turns missing token attributes contribute 0 (getattr default -> None -> 0)."""
    trace = SimpleNamespace(
        turns=[
            SimpleNamespace(prompt_tokens=4, completion_tokens=3),
            SimpleNamespace(),  # no prompt_tokens / completion_tokens
        ]
    )
    totals = sum_trace_tokens(trace)
    assert totals.prompt_tokens == 4
    assert totals.completion_tokens == 3


def test_sum_trace_tokens_turn_none_token_values() -> None:
    """Turns with explicit None token values contribute 0 via .add coercion."""
    trace = SimpleNamespace(
        turns=[
            SimpleNamespace(prompt_tokens=None, completion_tokens=None),
            SimpleNamespace(prompt_tokens=8, completion_tokens=6),
        ]
    )
    totals = sum_trace_tokens(trace)
    assert totals.prompt_tokens == 8
    assert totals.completion_tokens == 6


# ── The run-scoped capture (Change 1) ───────────────────────────────────────


def test_cache_buckets_accumulate_separately_from_prompt_tokens() -> None:
    """The cache fields are carried alongside, never folded into, prompt_tokens.

    LiteLLM has already added cache-creation and cache-read into prompt_tokens
    before we see them, so adding them again here would double-count the most
    expensive half of the bill.
    """
    totals = RunTokenTotals()
    totals.add(
        prompt_tokens=1000,
        completion_tokens=50,
        cache_read_input_tokens=800,
        cache_write_input_tokens=100,
    )
    assert totals.prompt_tokens == 1000
    assert totals.cache_read_input_tokens == 800
    assert totals.cache_write_input_tokens == 100


def test_capture_counts_observations_not_just_tokens() -> None:
    """A completion reporting 0/0 still counts as an observation.

    ``claude_code`` and ``openclaw`` genuinely return ``Usage(0, 0)``. Inferring
    "nothing was observed" from all-zero totals would make those runs fall back
    to another producer, which is the bug this counter exists to prevent.
    """
    capture = RunTokenCapture()
    assert capture.completions == 0
    capture.observe(prompt_tokens=0, completion_tokens=0)
    assert capture.completions == 1
    assert capture.totals.prompt_tokens == 0


def test_begin_run_token_capture_installs_a_fresh_object_each_time() -> None:
    """Each run gets a NEW object, so a leaked writer cannot reach the next run.

    ``_execute_extractor`` does not cancel its worker on a timeout, so an
    orphaned thread can keep calling ``observe`` after the parent has moved on.
    It holds the old object; replacing rather than zeroing is what makes those
    late writes harmless.
    """
    first = begin_run_token_capture()
    first.observe(prompt_tokens=10, completion_tokens=1)

    second = begin_run_token_capture()
    assert second is not first
    assert second.completions == 0
    assert second.totals.prompt_tokens == 0

    # The "orphan" writes into the object it still holds; the live run is unmoved.
    first.observe(prompt_tokens=999, completion_tokens=999)
    assert run_token_capture.get() is second
    assert second.totals.prompt_tokens == 0


def test_capture_is_absent_by_default() -> None:
    """Outside a generation run there is no capture at all — not a shared one.

    A mutable ContextVar default would be one process-global object collecting
    tokens across organisations, because a worker submitted to a bare
    ThreadPoolExecutor never copies the context.
    """

    def read_in_uncopied_worker() -> RunTokenCapture | None:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(run_token_capture.get).result()

    begin_run_token_capture()
    # The worker inherits nothing: a new thread starts from an empty context.
    assert read_in_uncopied_worker() is None


def test_copied_context_shares_the_capture_object() -> None:
    """The install must precede ``copy_context()`` — this pins why.

    A copied context shares the object, so a worker's ``observe`` is visible to
    the parent. It does NOT share a later ``set()``, which is why installing the
    capture inside the worker would silently produce zero.
    """
    capture = begin_run_token_capture()
    ctx = contextvars.copy_context()

    def work() -> None:
        inner = run_token_capture.get()
        assert inner is not None
        assert inner is capture
        inner.observe(prompt_tokens=7, completion_tokens=2)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(ctx.run, work).result()

    assert capture.totals.prompt_tokens == 7
    assert capture.completions == 1


# ---------------------------------------------------------------------------
# reasoning_tokens: recorded when reported, absent (never 0) when not
# ---------------------------------------------------------------------------

_BILLED = {
    "prompt_tokens": 10,
    "completion_tokens": 8,
    "cache_read_input_tokens": 0,
    "cache_write_input_tokens": 0,
}


def test_reported_reasoning_tokens_reads_object_and_dict_usage() -> None:
    """The count is read from either usage shape, at either nesting level."""
    as_object = SimpleNamespace(
        completion_tokens_details=SimpleNamespace(reasoning_tokens=7)
    )
    as_dict = {"completion_tokens_details": {"reasoning_tokens": 7}}
    assert reported_reasoning_tokens(as_object) == 7
    assert reported_reasoning_tokens(as_dict) == 7
    assert (
        reported_reasoning_tokens(
            SimpleNamespace(completion_tokens_details={"reasoning_tokens": 0})
        )
        == 0
    )


def test_reported_reasoning_tokens_is_none_when_unreported_or_invalid() -> None:
    """Missing, null, bool or negative counts are unreported, never 0."""
    for usage in (
        None,
        SimpleNamespace(),
        SimpleNamespace(completion_tokens_details=None),
        SimpleNamespace(completion_tokens_details=SimpleNamespace()),
        {"completion_tokens_details": {"reasoning_tokens": None}},
        {"completion_tokens_details": {"reasoning_tokens": True}},
        {"completion_tokens_details": {"reasoning_tokens": -1}},
        {"completion_tokens_details": {"reasoning_tokens": 3.0}},
    ):
        assert reported_reasoning_tokens(usage) is None, usage


def test_reasoning_stays_none_until_a_completion_reports_it() -> None:
    """Unreported reasoning is not summed as 0; reported counts accumulate."""
    totals = RunTokenTotals()
    totals.add(prompt_tokens=1, completion_tokens=2)
    assert totals.reasoning_tokens is None
    totals.add(prompt_tokens=1, completion_tokens=5, reasoning_tokens=4)
    totals.add(prompt_tokens=1, completion_tokens=3, reasoning_tokens=None)
    totals.add(prompt_tokens=1, completion_tokens=6, reasoning_tokens=0)
    assert totals.reasoning_tokens == 4
    assert totals.completion_tokens == 16


def test_capture_forwards_reasoning_tokens() -> None:
    """A run capture records the reported reasoning share of its completions."""
    capture = RunTokenCapture()
    capture.observe(prompt_tokens=5, completion_tokens=9, reasoning_tokens=8)
    assert capture.totals.reasoning_tokens == 8


def test_new_counts_are_held_back_until_the_floor_is_lifted(monkeypatch) -> None:
    """While previous readers may resume a window, no NEW count is recorded.

    A previous image refuses a fifth usage key, so a reported count reaches
    logs only. Lifting the floor lets it into durable records.
    """
    usage = {"completion_tokens_details": {"reasoning_tokens": 6}}
    assert recordable_reasoning_tokens(usage) is None
    monkeypatch.setattr(token_accounting, "PERSIST_REASONING_TOKENS", True)
    assert recordable_reasoning_tokens(usage) == 6
    assert recordable_reasoning_tokens({"completion_tokens_details": {}}) is None


def test_usage_record_omits_unreported_reasoning() -> None:
    """The durable record is exactly the billed fields when nothing was reported."""
    totals = RunTokenTotals(prompt_tokens=10, completion_tokens=8)
    assert totals.usage_record() == _BILLED
    assert tuple(totals.usage_record()) == USAGE_RECORD_FIELDS
    totals.add(prompt_tokens=0, completion_tokens=0, reasoning_tokens=6)
    assert totals.usage_record() == {**_BILLED, "reasoning_tokens": 6}


def test_usage_record_carries_a_count_already_on_disk_forward() -> None:
    """Whatever the floor, a record that holds a count keeps it on re-save.

    A window saved by a later release and resumed by this one must not lose
    the count: the checkpoint store rejects a cumulative field that shrinks.
    """
    loaded = RunTokenTotals(**{**_BILLED, "reasoning_tokens": 6})
    loaded.add(prompt_tokens=1, completion_tokens=1)
    assert loaded.usage_record() == {
        **_BILLED,
        "prompt_tokens": 11,
        "completion_tokens": 9,
        "reasoning_tokens": 6,
    }


def test_is_usage_record_accepts_old_and_new_records() -> None:
    """Records saved before reasoning was recorded stay valid beside new ones."""
    assert is_usage_record(_BILLED)
    assert is_usage_record({**_BILLED, "reasoning_tokens": 0})
    assert is_usage_record({**_BILLED, "reasoning_tokens": 7})


def test_is_usage_record_rejects_malformed_records() -> None:
    """Missing billed fields, unknown keys, and non-count values are refused."""
    missing = dict(_BILLED)
    del missing["cache_write_input_tokens"]
    for record in (
        None,
        [],
        missing,
        {**_BILLED, "unknown_tokens": 1},
        {**_BILLED, "reasoning_tokens": None},
        {**_BILLED, "reasoning_tokens": True},
        {**_BILLED, "reasoning_tokens": -1},
        {**_BILLED, "prompt_tokens": 1.0},
    ):
        assert not is_usage_record(record), record
