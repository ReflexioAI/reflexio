"""Shared types + exceptions for the ``litellm_client`` facade (Tier-2.5 leaf).

Stateless leaf module: the config dataclass, the tool-calling response dataclass,
and shared client/capacity/integrity exceptions. The facade and concern mixins import
these, so keeping them in a dependency-free leaf prevents a mixin<->facade cycle.

Bodies are moved VERBATIM from the former monolithic ``litellm_client.py`` — no
behavior change. ``LiteLLMConfig``/``ToolCallingChatResponse``/``LiteLLMClientError``
are re-exported by import binding from the facade (SINK-2, identity-preserving)
so the ~102 importers are unchanged.
"""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from reflexio.models.config_schema import APIKeyConfig
from reflexio.server.llm._provider_errors import (
    ProviderRequestGuardError as ProviderRequestGuardError,
)


class InputBudgetConfigurationError(ProviderRequestGuardError):
    """A safe effective model/endpoint capacity could not be established.

    Raise it only where capacity is established in the input-budget dispatcher. An
    extraction whose frozen inputs are unavailable, changed or malformed raises
    :class:`ExtractionInputIntegrityError` instead;
    ``tests/server/llm/test_capacity_error_raise_guard.py`` enforces the split.
    """


class ExtractionInputIntegrityError(InputBudgetConfigurationError):
    """An extraction's frozen inputs are unavailable, changed or malformed.

    Not a capacity failure: a binding, scope, witness, answer or saved output
    no longer matches what the extraction was admitted with. It subclasses
    :class:`InputBudgetConfigurationError` so every existing handler treats it
    the same way: the window retries with backoff to the attempt ceiling, and
    the cursor's ``last_error`` and the public learning-status ``reason`` stay
    ``input_budget_configuration_error``. Only the internal label differs:
    ``classify_window_failure`` reports it as ``input_integrity_error`` in logs
    and metrics.
    """


class SavedOutputIncompatibleError(ExtractionInputIntegrityError):
    """Saved extraction output fails the current contract; retrying cannot fix it.

    The worker holds the window for an operator instead of retrying it.
    """


class ComputationEvidenceChangedError(ExtractionInputIntegrityError):
    """Evidence a cached extraction computation was based on has changed.

    The refusal is correct, but retrying the same cached computation cannot
    pass. The worker discards that computation and recomputes it against
    current evidence, consuming the window's existing provider attempt budget.
    """


class RetainedMethodFailureError(Exception):
    """A method failure saved in the window's checkpoint was replayed.

    The replay calls no model: every later attempt raises the same saved
    outcome, so the worker parks the window at once instead of spending its
    remaining attempts. Mixed into the replayed error's own type.
    """


ProviderRequestGuard = Callable[[dict[str, Any], float, tuple[str, ...], bool], None]


@dataclass(frozen=True)
class ModelProvenance:
    """Observed model and provider attribution for one completion."""

    model_name: str | None = None
    provider: str | None = None


@dataclass(frozen=True)
class CompletionResult[T]:
    """Completion value paired with its non-serializing provenance."""

    value: T
    provenance: ModelProvenance
    # Final provider response only; earlier retry/fallback usage is not included.
    usage: Any | None = None
    # True when this value came from the reasoning-exhausted retry, which
    # resent the request with thinking disabled. Kept for quality audits.
    thinking_disabled: bool = False
    finish_reason: str | None = None
    has_tool_calls: bool = False


@dataclass
class LiteLLMConfig:
    """
    Configuration for LiteLLM client.

    Args:
        model: Model name to use (e.g., 'gpt-4o', 'claude-3-5-sonnet-20241022').
        temperature: Temperature for response generation (0.0 to 2.0).
        max_tokens: Maximum tokens to generate.
        timeout: Request timeout in seconds.
        max_retries: Maximum same-model retry attempts. Used by the embedding
            path (litellm's num_retries) and clamped in _build_completion_params.
            NOT used on the chat-completion path — that forces num_retries=0 so a
            hung primary can't be retried before the fallback (PYTHON-FASTAPI-62).
            Default 3.
        retry_delay: Currently unused — LiteLLM owns retry backoff. Kept for
            backward compatibility; remove in a follow-up sweep.
        top_p: Top-p sampling parameter.
        api_key_config: Optional API key configuration from Config (overrides env vars).
        fallback_models: Models reflexio walks in order, one rung at a time,
            after the primary's single attempt fails. NOT passed to litellm's
            fallbacks param — the client owns the walk (`[primary, *fallbacks]`)
            and rebuilds request params (structured-output strategy, api_base,
            per-rung timeout) for each rung, so entries may mix providers and
            transports freely; a native-JSON-schema primary can fall back to a
            prompt-backed provider. `num_retries` is forced to 0 on every rung
            so a hung primary can't be retried before the fallback advances
            (PYTHON-FASTAPI-62). For opted-in structured-output repair, the
            first eligible network entry is also used as the final repair
            escalation model after same-model repair fails.
            Default is an empty list (no fallback) so local reflexio and the
            claude-smart integration are never silently routed to an unintended
            provider. Production opts in via the env var
            REFLEXIO_LLM_FALLBACK_MODELS (comma-separated, e.g. "gpt-5.4-mini").
            Self-references are deduped at request time.
    """

    model: str
    temperature: float = 0.7
    max_tokens: int | None = None
    timeout: int = 120
    max_retries: int = 3
    retry_delay: float = 1.0
    top_p: float = 1.0
    api_key_config: APIKeyConfig | None = None
    fallback_models: list[str] = field(
        default_factory=lambda: [
            m.strip()
            for m in os.environ.get("REFLEXIO_LLM_FALLBACK_MODELS", "").split(",")
            if m.strip()
        ]
    )


@dataclass
class ToolCallingChatResponse:
    """Response from a chat call that was routed in tool-calling mode.

    Returned instead of ``str | BaseModel`` whenever the caller passes
    ``tools=...`` to ``generate_chat_response``. Callers inspect
    ``tool_calls`` to drive a tool loop; ``content`` is set on the
    terminal (non-tool) turn.

    Args:
        content: Text content from the model, or None when the model emitted tool calls.
        tool_calls: List of tool call objects from the model, or None on the terminal turn.
        finish_reason: The stop reason reported by the provider (e.g. "tool_calls", "stop").
        usage: Raw usage object from the LLM response (provider-dependent shape), or None.
        cost_usd: Estimated cost in USD for this call via litellm price table, or None when
            the provider is not in the table (local ONNX, claude-code CLI, etc.).
        parsed_output: When ``response_format`` is passed alongside ``tools`` and the model
            ends the turn with a plain (non-tool) response, the content parsed into the
            ``response_format`` schema. None when the turn emitted tool calls, when no
            ``response_format`` was requested, or when the content was not parseable.
        reasoning_content: Provider reasoning text to replay in tool history.
        thinking_blocks: Signed or redacted thinking blocks to replay unchanged.
        provider_specific_fields: Opaque provider metadata for conversation continuity.
        reasoning_items: Responses API reasoning items, including encrypted content.
    """

    content: str | None
    tool_calls: list[Any] | None
    finish_reason: str | None
    usage: Any | None = None
    cost_usd: float | None = None
    parsed_output: BaseModel | None = None
    reasoning_content: str | None = None
    thinking_blocks: list[Any] | None = None
    provider_specific_fields: dict[str, Any] | None = None
    reasoning_items: list[Any] | None = None


def completion_metadata(message: Any, response: Any = None) -> dict[str, Any]:
    """Select typed continuation fields, ignoring absent attributes/test doubles."""
    metadata: dict[str, Any] = {
        name: value
        for name, expected_type in (
            ("reasoning_content", str),
            ("thinking_blocks", list),
            ("provider_specific_fields", dict),
            ("reasoning_items", list),
        )
        if isinstance(value := getattr(message, name, None), expected_type)
    }
    hidden = getattr(response, "_hidden_params", None)
    original = hidden.get("original_response") if isinstance(hidden, dict) else None
    if isinstance(original, list) and metadata.get("thinking_blocks"):
        # The original block sequence is needed: separating thinking and tools
        # loses interleaving, which invalidates position-bound signatures.
        metadata["provider_specific_fields"] = {
            **metadata.get("provider_specific_fields", {}),
            "reflexio_anthropic_content": original,
        }
    return metadata


class LiteLLMClientError(Exception):
    """Custom exception for LiteLLM client errors.

    ``first_parsed_provenance`` is populated when a later structured-output
    repair transport failure leaves a parsed response available to a caller.
    """

    def __init__(
        self,
        message: str,
        *,
        first_parsed_provenance: ModelProvenance | None = None,
        upstream_error_type: str | None = None,
        upstream_status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.first_parsed_provenance = first_parsed_provenance
        self.upstream_error_type = upstream_error_type
        self.upstream_status_code = upstream_status_code
        # Set by the client on a provider failure: the route whose breaker
        # decides whether durable work is charged for it.
        self.circuit_route: str | None = None
        self.quota_exhausted = False


class StructuredOutputRepairError(LiteLLMClientError):
    """Raised when an opted-in structured-output repair ladder is exhausted.

    Field pairing caveat: ``raw_content``/``validation_errors`` describe the
    LAST attempt (as does ``finish_reason``), while ``parsed_output`` falls back
    to the most recent attempt that parsed at all.
    ``parsed_output_finish_reason`` belongs to that parsed
    output, not necessarily the final response. Missing metadata remains None.
    ``first_parsed_provenance`` is the first parse across the whole multi-rung walk (not merely the final rung), so salvage callers can
    pair it with the first accepted parsed content from a shared validator
    closure.
    """

    def __init__(
        self,
        message: str,
        *,
        failure_kind: Literal["parse", "semantic", "refusal"],
        model: str,
        raw_content: str | None = None,
        parsed_output: BaseModel | None = None,
        finish_reason: str | None = None,
        parsed_output_finish_reason: str | None = None,
        validation_errors: tuple[str, ...] = (),
        first_parsed_provenance: ModelProvenance | None = None,
    ) -> None:
        super().__init__(message, first_parsed_provenance=first_parsed_provenance)
        self.failure_kind = failure_kind
        self.model = model
        self.raw_content = raw_content
        self.parsed_output = parsed_output
        self.finish_reason = finish_reason
        self.parsed_output_finish_reason = parsed_output_finish_reason
        self.validation_errors = validation_errors


_VALIDATION_ERROR_CATEGORY = re.compile(r"[a-z][a-z0-9_]{0,47}")


def log_safe_validation_error_category(message: str) -> str:
    """The fixed category a semantic validator message names, or ``uncategorized``.

    A message's text can quote model or customer content, so log sinks never
    read it. They read only this category: a fixed identifier the validator's
    author attached (``CategorizedValidationMessage``), re-checked here so a
    mutated attribute cannot carry text into a log line.
    """
    category = getattr(message, "category", None)
    if (
        isinstance(message, CategorizedValidationMessage)
        and isinstance(category, str)
        and _VALIDATION_ERROR_CATEGORY.fullmatch(category)
    ):
        return category
    return "uncategorized"


class CategorizedValidationMessage(str):
    """A semantic validator message tagged with the fixed rule it reports.

    Behaves as the plain message everywhere a validator error goes (the repair
    prompt, ``StructuredOutputRepairError.validation_errors``). The category is
    a constant the validator's author chooses per rule, such as
    ``quote_not_exact_substring``; it must never be derived from the output or
    the input, because it is the only part of the message logs may carry.
    """

    category: str

    def __new__(cls, message: str, category: str) -> "CategorizedValidationMessage":
        if not _VALIDATION_ERROR_CATEGORY.fullmatch(category):
            raise ValueError("Validation error category must be a fixed identifier")
        instance = super().__new__(cls, message)
        instance.category = category
        return instance

    def __reduce__(self) -> tuple[Any, tuple[str, str]]:
        return (CategorizedValidationMessage, (str(self), self.category))


class StructuredOutputParseError(Exception):
    """Raised when a structured-output LLM call returns content that cannot be parsed.

    Caught by the retry loop in ``_make_request`` so a malformed response
    burns a retry attempt rather than silently returning unparsed content.
    """

    def __init__(
        self,
        message: str,
        *,
        raw_content: str | None = None,
        finish_reason: str | None = None,
        provenance: ModelProvenance | None = None,
        validation_errors: tuple[str, ...] = (),
        validation_error_locations: tuple[tuple[tuple[str | int, ...], str], ...] = (),
        empty_response: bool = False,
    ) -> None:
        super().__init__(message)
        self.raw_content = raw_content
        self.finish_reason = finish_reason
        self.provenance = provenance
        self.validation_errors = validation_errors
        # The same errors as ``validation_errors`` but TYPED: pydantic's own
        # ``loc`` tuple (an int is a list index, a str is a key) and its error
        # tag. Joined into a string the two kinds look alike, so only this form
        # can tell a list position from a model-chosen numeric key. Log sinks
        # read this; the retry prompt reads the joined strings.
        self.validation_error_locations = validation_error_locations
        # True when the body was ``None`` or whitespace-only: nothing was
        # written, so there is nothing to correct -- only to re-issue.
        self.empty_response = empty_response
        # Content-free response diagnostics, stamped by the request path once
        # the response is in hand (the parser never sees usage or params).
        self.completion_tokens: int | None = None
        self.reasoning_tokens: int | None = None
        self.max_tokens: int | None = None
        self.content_len: int | None = None

    @property
    def failure_kind(self) -> Literal["reasoning_exhausted", "empty", "parse"]:
        """Classify the failure from finish reason and token counts, never content.

        ``reasoning_exhausted`` is a body cut off by the output limit after
        hidden reasoning spent the budget: either nothing was written, or
        reasoning took most of the output tokens and the answer had barely
        started (MiniMax-M3 in production: 7,913-8,183 of 8,192 tokens were
        reasoning, ~540 characters of JSON). Disabling thinking frees that
        budget; a same-cap repair turn does not. ``empty`` is any other blank
        body; ``parse`` is a body that was written but did not parse or
        validate, including an answer the limit cut off by its own length.
        """
        if self.finish_reason == "length" and (
            self.empty_response or self._reasoning_spent_most_of_output()
        ):
            return "reasoning_exhausted"
        return "empty" if self.empty_response else "parse"

    def _reasoning_spent_most_of_output(self) -> bool:
        """Whether reasoning tokens are more than half of the completion."""
        reasoning, completion = self.reasoning_tokens, self.completion_tokens
        return (
            reasoning is not None
            and completion is not None
            and completion > 0
            and 2 * reasoning > completion
        )

    def log_fields(self) -> str:
        """Render the content-free response diagnostics as ``key=value`` fields.

        ``failure_kind`` is not included: every event that carries these
        fields logs its own ``failure_kind`` beside them.
        """
        return (
            f"finish_reason={self.finish_reason} "
            f"completion_tokens={self.completion_tokens} "
            f"reasoning_tokens={self.reasoning_tokens} "
            f"max_tokens={self.max_tokens} content_len={self.content_len}"
        )


class LLMHardTimeoutError(TimeoutError):
    """Raised when an LLM call exceeds the client-side wall-clock timeout."""


#: Invoked with the observed provenance of EVERY physical provider response,
#: before that response is parsed or can trigger a re-issue or corrective turn.
#: Raising ``ProviderRequestGuardError`` ends the walk without another dispatch.
ProviderResponseGuard = Callable[[ModelProvenance], None]
