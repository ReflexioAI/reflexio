"""Plain, dependency-free per-run token accounting (OSS-safe).

Two producers feed the same ``RunTokenTotals`` shape, and which one is
authoritative depends on the path:

* **Live runs** use the :data:`run_token_capture` ContextVar. A generation run
  installs a fresh capture before it starts and every in-process completion adds
  into it (``_litellm_text_generation._log_token_usage``), so the total covers
  the whole run — extraction, consolidation/dedup, the playbook aggregator and
  reviewer, the should-run precheck — not just the extractor's own tool loop.
* **Durable procedural resume** retains native-observed cumulative totals in
  its owned execution checkpoint. A new worker adds its fresh capture to that
  retained earlier-worker prefix. Older checkpoints fall back to
  :func:`sum_trace_tokens`, folding available per-turn counts already on a
  ToolLoopTrace; that fallback cannot recover cache breakdowns or observations
  that an older checkpoint never recorded.

**Overlapping current-run trace and capture totals are never summed.**
Summing those would double-count extraction tokens, because in a live run the
capture sees the extractor's completions *and* the ones after it. A resumed
procedural window is different: its previously retained worker observations are
disjoint from the new worker's fresh capture. That earlier prefix is added to the current
capture, preserving completed earlier stages and additional current observations
without adding the overlapping cumulative extractor trace. But a capture that observed ZERO completions has no
opinion rather than an answer of zero, so the trace fold still stands. That is
what keeps a caller who supplies ``token_totals`` by some other route from
silently billing 0, and it is why :class:`RunTokenCapture` counts observations
instead of inferring emptiness from all-zero totals.

The enterprise billing layer converts this into a TokenUsage; OSS never imports
reflexio_ext.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

#: The fields every persisted usage record carries. A durable record (an
#: overflow attempt's ``usage``, a procedural ``observed_usage``) is exactly
#: these plus, optionally, :data:`REASONING_TOKENS`.
USAGE_RECORD_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "cache_read_input_tokens",
    "cache_write_input_tokens",
)

#: The one optional usage-record field. Written only when a provider reported
#: it, so records from providers that do not (and every record written before
#: the field existed) keep exactly :data:`USAGE_RECORD_FIELDS`.
REASONING_TOKENS = "reasoning_tokens"

#: Whether a NEWLY observed reasoning count enters durable records (overflow
#: attempt ``usage``, procedural ``observed_usage``, trace turns). Readers
#: accept the key either way, and a count already on disk is always carried
#: forward: this gates only new counts, never what a record already holds.
#:
#: **A compatibility floor, not a feature switch.** A record written here is
#: read back by whichever image resumes the window: mid-rollout, or after a
#: rollback, that is the previous one. Images before this field existed refuse
#: a usage record with a fifth key (``validate_extraction_overflow_manifest``
#: compares the exact key set; procedural resume splats ``observed_usage`` into
#: ``RunTokenTotals``) and silently drop an unknown trace-turn key, which the
#: procedural checkpoint then rejects as rewritten retained work. Tolerance
#: alone cannot protect this first addition, because the image that must
#: tolerate it is the one already deployed (the same reasoning as
#: ``window_codec._PERSISTED_TOKEN_FIELDS``). While the floor holds, the count
#: is still logged on every call (``Token usage ... reasoning: N``).
#:
#: Removal condition: once every image that can resume a window -- serving,
#: rolling back to, or self-hosted -- includes the tolerant readers shipped
#: beside this constant, set it to True, then delete it in the same change.
PERSIST_REASONING_TOKENS = False


def recordable_reasoning_tokens(usage: Any) -> int | None:
    """The reported reasoning count, if new counts may enter durable records.

    Use for values that will be accumulated or persisted; use
    :func:`reported_reasoning_tokens` for logs and in-memory diagnostics.

    Args:
        usage: The response's ``usage`` (object or dict), or None.

    Returns:
        int | None: The reported count, or None when unreported or while
        :data:`PERSIST_REASONING_TOKENS` holds new counts back.
    """
    return reported_reasoning_tokens(usage) if PERSIST_REASONING_TOKENS else None


def reported_reasoning_tokens(usage: Any) -> int | None:
    """Read a response's ``completion_tokens_details.reasoning_tokens``.

    Accepts a provider usage object or its dict form, at either level. Returns
    None when the provider did not report the count -- never a guessed 0.

    Args:
        usage: The response's ``usage`` (object or dict), or None.

    Returns:
        int | None: The reported nonnegative count, or None when unreported.
    """
    details = (
        usage.get("completion_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "completion_tokens_details", None)
    )
    raw = (
        details.get(REASONING_TOKENS)
        if isinstance(details, dict)
        else getattr(details, REASONING_TOKENS, None)
    )
    return raw if type(raw) is int and raw >= 0 else None


def is_usage_record(value: Any) -> bool:
    """Whether ``value`` is a well-formed persisted usage record.

    Exactly :data:`USAGE_RECORD_FIELDS`, optionally plus
    :data:`REASONING_TOKENS`, every value a nonnegative ``int``. Records
    written before reasoning was recorded have no such key and stay valid.

    Args:
        value: The decoded record.

    Returns:
        bool: True when the record is well formed.
    """
    return (
        isinstance(value, dict)
        and set(USAGE_RECORD_FIELDS) <= value.keys()
        and value.keys() <= {*USAGE_RECORD_FIELDS, REASONING_TOKENS}
        and all(type(amount) is int and amount >= 0 for amount in value.values())
    )


@dataclass(slots=True)
class RunTokenTotals:
    """Accumulated token counts for a single generation run.

    The cache fields are **inclusive sub-buckets of ``prompt_tokens``**, not
    additional tokens: LiteLLM folds cache-creation and cache-read counts into
    ``prompt_tokens`` before we ever see them
    (``litellm/llms/anthropic/chat/transformation.py``), matching OpenTelemetry's
    rule that ``gen_ai.usage.cache_read.input_tokens`` SHOULD be included in
    ``gen_ai.usage.input_tokens``. They are carried separately only because the
    provider prices them differently — Anthropic charges cache-read at 0.1x and
    cache-write at 1.25x base input, a 12.5x spread hidden inside one number.

    **Never add a cache field to ``prompt_tokens``**, and never sum the four
    fields into a "total": both double-count.

    ``reasoning_tokens`` is likewise an inclusive sub-bucket, of
    ``completion_tokens``: the hidden reasoning a provider counts against the
    output limit. It is diagnostic, never a price input, and it is ``None``
    until an observed completion actually reports it. Only reported counts are
    summed, so across several completions it is the reasoning those providers
    reported, never an estimate for the ones that reported none.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    reasoning_tokens: int | None = None

    def add(
        self,
        *,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        cache_read_input_tokens: int | None = None,
        cache_write_input_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> None:
        """Accumulate token counts, treating None as 0 for the billed fields.

        Args:
            prompt_tokens: Prompt token count for one completion, or None.
            completion_tokens: Completion token count for one completion, or None.
            cache_read_input_tokens: Cached-prompt tokens read for this
                completion, or None. A sub-bucket of ``prompt_tokens``.
            cache_write_input_tokens: Prompt tokens written to the cache for this
                completion, or None. A sub-bucket of ``prompt_tokens``.
            reasoning_tokens: Reasoning tokens the provider reported for this
                completion, or None when it reported none. A sub-bucket of
                ``completion_tokens``; None leaves the total unchanged rather
                than counting as 0.
        """
        self.prompt_tokens += int(prompt_tokens or 0)
        self.completion_tokens += int(completion_tokens or 0)
        self.cache_read_input_tokens += int(cache_read_input_tokens or 0)
        self.cache_write_input_tokens += int(cache_write_input_tokens or 0)
        if reasoning_tokens is not None:
            self.reasoning_tokens = (self.reasoning_tokens or 0) + int(reasoning_tokens)

    def usage_record(self) -> dict[str, int]:
        """Serialise for a durable usage record; see :func:`is_usage_record`.

        ``reasoning_tokens`` is written only when known, so an unreported count
        is absent rather than a fabricated 0.

        Returns:
            dict[str, int]: The record.
        """
        record = {name: getattr(self, name) for name in USAGE_RECORD_FIELDS}
        if self.reasoning_tokens is not None:
            record[REASONING_TOKENS] = self.reasoning_tokens
        return record


@dataclass(slots=True)
class RunTokenCapture:
    """A run's accumulator plus how many completions it actually observed.

    ``completions`` is not decoration. A run that observed zero completions is
    NOT the same as one that observed completions reporting zero tokens — the
    ``claude_code`` and ``openclaw`` providers really do return ``Usage(0, 0)``.
    Only the first case means "this capture has no opinion", which is what lets
    a caller fall back to another producer without ever summing the two.
    """

    totals: RunTokenTotals = field(default_factory=RunTokenTotals)
    completions: int = 0

    def observe(
        self,
        *,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        cache_read_input_tokens: int | None = None,
        cache_write_input_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> None:
        """Record one completion's usage, counting the observation itself."""
        self.completions += 1
        self.totals.add(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            cache_write_input_tokens=cache_write_input_tokens,
            reasoning_tokens=reasoning_tokens,
        )


#: The run-scoped capture, or None when no run has installed one.
#:
#: ``default=None`` is load-bearing: a mutable default would be ONE object
#: shared by every context that never installs its own — including workers
#: submitted to a bare ``ThreadPoolExecutor`` that does not copy the context
#: (``agent_success_evaluation/regen_jobs.py``) — and that object would
#: accumulate across organizations. A None default makes those sites contribute
#: nothing, which is the correct answer for work outside a generation run.
run_token_capture: ContextVar[RunTokenCapture | None] = ContextVar(
    "reflexio_run_token_capture", default=None
)


def begin_run_token_capture() -> RunTokenCapture:
    """Install a FRESH capture for the run that is about to start.

    Returns the object so the caller can read it back at the end of the run.

    Replacing the object rather than zeroing the previous one is deliberate.
    A worker that outlived its parent — ``_execute_extractor`` does not cancel
    the thread on ``FuturesTimeoutError`` — keeps a reference to the OLD object
    and can keep adding to it. Because the next run reads a different object,
    those late writes cannot contaminate it.

    Must be called BEFORE any ``contextvars.copy_context()`` that the run
    performs: a copied context shares the capture *object*, but not a later
    ``set()``, so a capture installed inside the worker would not propagate
    back out.

    Returns:
        RunTokenCapture: The newly installed, zeroed capture.
    """
    capture = RunTokenCapture()
    run_token_capture.set(capture)
    return capture


def sum_trace_tokens(trace: Any) -> RunTokenTotals:
    """Fold a ToolLoopTrace's per-turn token counts into one RunTokenTotals.

    Used by durable resume and its retained earlier-worker prefix — see the
    module docstring. The trace
    carries no cache breakdown, so those fields stay 0.

    Args:
        trace: A ToolLoopTrace (or duck-typed equivalent) with a ``turns`` attribute.
            Each turn may have ``prompt_tokens`` and ``completion_tokens`` attributes.

    Returns:
        RunTokenTotals with the summed prompt and completion tokens across all turns.
    """
    totals = RunTokenTotals()
    for turn in getattr(trace, "turns", []) or []:
        totals.add(
            prompt_tokens=getattr(turn, "prompt_tokens", None),
            completion_tokens=getattr(turn, "completion_tokens", None),
        )
    return totals
