"""Text-generation concern for ``LiteLLMClient`` — the largest bucket (Tier-2.5).

``TextGenerationMixin`` holds the chat/response entry points
(``generate_response``, ``generate_chat_response``), completion-param building,
the subprocess hard-timeout path, observability, the ``_make_request``
orchestrator, prompt caching, multimodal image handling, and
``_compute_cost_usd`` (kept as a retained method here — verbatim billing
exception->None semantics; called only by two text-gen methods, so no separate
cost module).

LLM-mock: every litellm call is via the shared ``litellm`` module attr
(``litellm.completion``) so the global ``patch("litellm.completion")`` mock and
the fork-inherited subprocess worker still intercept — NEVER ``from litellm
import completion``.

SINK-1 (patch-where-used): ``resolve_model_name`` is imported HERE for the
model-role path in ``_build_completion_params``; it is also imported into
``_litellm_embedding`` for the embedding path — the two are independent bindings.

Per-mixin TYPE_CHECKING stubs (Tier-1b idiom) self-type the foreign members these
methods read: the client-core attributes/creds resolver (``config``, ``logger``,
``_api_key``/``_api_base``/``_api_version``, ``_resolve_api_key`` on the facade)
and the two cross-mixin edges resolved via MRO at runtime
(``_provider_response_format`` + ``_maybe_parse_structured_output`` on
``StructuredOutputMixin`` — which is why structured-output moves first).

Bodies moved VERBATIM from the former monolithic ``litellm_client.py``.
"""

import base64
import hashlib
import logging
import multiprocessing
import os
import queue
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from reflexio.removed_env import reject_removed_env
from reflexio.server import search_runtime
from reflexio.server.error_reporting import set_error_tags
from reflexio.server.exception_detail import exception_detail
from reflexio.server.llm._azure_transport import normalize_azure_v1_endpoints
from reflexio.server.llm._litellm_subprocess import (
    _litellm_completion_worker,
    _raise_completion_error,
    require_private_provider_rules,
    retire_completion_worker,
    start_completion_worker,
)
from reflexio.server.llm._litellm_types import (
    CompletionResult,
    LiteLLMClientError,
    LLMHardTimeoutError,
    ModelProvenance,
    ProviderRequestGuard,
    ProviderRequestGuardError,
    ProviderResponseGuard,
    StructuredOutputParseError,
    StructuredOutputRepairError,
    ToolCallingChatResponse,
    completion_metadata,
    log_safe_validation_error_category,
)
from reflexio.server.llm._minimax_quota import (
    backup_credentials,
    implicit_api_base,
    quota_exhausted,
)
from reflexio.server.llm._model_compat import (
    apply_model_request_policy,
    ensure_model_capabilities,
    reasoning_exhausted_retry_extra_body,
)
from reflexio.server.llm._native_cli import (
    NATIVE_CLI_REQUEST,
    NativeCLIOwner,
)
from reflexio.server.llm._native_model_ref import NativeModelRef, authorize_native_model
from reflexio.server.llm._provider_concurrency import (
    ProviderCapSaturatedError,
    provider_slot,
)
from reflexio.server.llm.call_deadline import model_call_deadline, remaining_call_time
from reflexio.server.llm.completion_io import (
    intercept_completion_io,
    require_no_completion_io_hook,
)
from reflexio.server.llm.failure import (
    TRANSIENT_ERROR_NAMES,
    TRANSIENT_UPSTREAM_STATUS_CODES,
    LLMFailureVerdict,
    OutageWait,
    Transient,
    classify_llm_failure,
    exception_chain,
)
from reflexio.server.llm.image_utils import (
    SUPPORTED_IMAGE_MIME_TYPES,
    ImageEncodingError,
)
from reflexio.server.llm.image_utils import (
    encode_image_to_base64 as _encode_image_to_base64,
)
from reflexio.server.llm.input_budget import (
    check_model_input_budget,
    extraction_failure_observer,
    extraction_provider_guard,
    extraction_reasoning_exhaustion,
    extraction_request_identity,
    extraction_usage_observer,
    prepare_model_input_budget,
    reserve_model_output_tokens,
)
from reflexio.server.llm.llm_utils import is_pydantic_model
from reflexio.server.llm.model_defaults import (
    ModelRole,
    default_completion_api_base,
    default_max_tokens_for_model,
    resolve_model_name,
)
from reflexio.server.llm.provider_circuit import circuit_route, provider_circuit
from reflexio.server.llm.token_accounting import (
    RunTokenTotals,
    recordable_reasoning_tokens,
    reported_reasoning_tokens,
    run_token_capture,
)
from reflexio.server.operational_metrics import record_health

if TYPE_CHECKING:
    from reflexio.server.llm._litellm_types import LiteLLMConfig


# A response of the wrong SHAPE spends one error slot per required field before
# it names a single unexpected key. Live evidence: an open-world discovery call
# echoed its own input payload back, and the nine required ``DiscoveryMemo``
# fields reported ``missing`` before one ``manifest_role: extra_forbidden``. At
# eight the corrective turn dropped exactly the line that says "you returned a
# different object" -- the one error that explains the other nine. The character
# budget below, not this count, is what actually bounds the volume.
_MAX_REPAIR_ERRORS = 12
_MAX_REPAIR_ERROR_CHARS = 4000
_MAX_REPAIR_ECHO_CHARS = 4000

# The corrective turn a validator-less ("plain") rung appends before its one
# same-model retry.
#
# Why it carries no model output
# ------------------------------
# The validated rung's repair turn echoes the malformed response back
# (``_echo_content``). The plain rung deliberately does NOT: its callers include
# the open-world analyst, whose prompt frames evidence as untrusted input, and
# re-injecting the model's own unframed output into a qualified prompt is a
# content-safety and attestation hazard both. Field paths and pydantic error
# tags are enough to steer a re-emit, and they are content-free by construction
# (``_safe_validation_errors``).
#
# The assistant placeholder exists only to keep the turn alternating for
# providers that require it; it is a fixed string, never the response.
STRUCTURED_OUTPUT_CORRECTION_PLACEHOLDER = "(previous response withheld)"
STRUCTURED_OUTPUT_CORRECTION_PREFIX = "Your previous response did not satisfy schema "
_MAX_CORRECTION_CHARS = 8000

# Wall-clock budget for a whole ladder walk, ENFORCED. The walk starts one
# deadline and every turn -- each rung and each repair turn -- is clamped to what
# remains (`_prepare_turn`), and a failed rung advances only while positive
# time remains. It matches the generation service's
# outer 600 s guard (`base_generation_service.py`, FALLBACK_EXTRACTOR_TIMEOUT
# "staying below the 600-second outer generation-service guard"): a walk that
# outlives the guard is abandoned by its caller anyway, while still holding a
# provider slot.
#
# It is enforced, not advisory. Summing the per-rung hard timeouts and only
# warning when the sum exceeds the budget fires on every structured call -- with
# a 300 s generation timeout on two rungs that sum is 610 s -- while the real
# worst case (repair turns get their own timeouts) is higher still.
_LADDER_WALL_CLOCK_BUDGET_SECONDS = 600.0

StructuredOutputValidator = Callable[[BaseModel], Sequence[str]]

# Models that only support temperature=1.0 (custom values cause errors or
# degraded performance). Matched by prefix on the routed name with any provider
# prefix stripped, so ``gpt-5`` covers ``gpt-5.5`` and ``openai/gpt-5-mini``.
TEMPERATURE_RESTRICTED_MODELS = frozenset(
    {
        "gpt-5",
        "gpt-5.4-mini",
        "gpt-5-nano",
        "gpt-5-codex",
        "gemini-3-flash-preview",
        "gemini-3-pro-preview",
    }
)
RESTRICTED_MODEL_TEMPERATURE = 1.0


def is_temperature_restricted_model(model: str) -> bool:
    """Return whether ``model`` only accepts ``RESTRICTED_MODEL_TEMPERATURE``.

    Args:
        model (str): Routed model name, with or without provider prefixes
            (e.g. ``openrouter/openai/gpt-5-nano``).

    Returns:
        bool: True when the model has a temperature restriction.
    """
    model_name = model.lower().rsplit("/", 1)[-1]
    return any(
        model_name.startswith(restricted)
        for restricted in TEMPERATURE_RESTRICTED_MODELS
    )


def provider_temperature(model: str, requested: float | None) -> float | None:
    """Return the temperature the provider receives when ``requested`` is asked.

    Mirrors the substitution ``_build_completion_params`` applies, from the
    same model list and value, so a caller that must attest the exact request
    (the offline tuner's qualified analyst) derives it instead of copying the
    list.

    Args:
        model (str): Routed model name the request is sent to.
        requested (float | None): Temperature the caller asked for.

    Returns:
        float | None: ``RESTRICTED_MODEL_TEMPERATURE`` for a restricted model,
        otherwise ``requested`` unchanged.
    """
    if is_temperature_restricted_model(model):
        return RESTRICTED_MODEL_TEMPERATURE
    return requested


def _provider_default_max_tokens(model: str, floor: int | None) -> int | None:
    """The provider-level default output cap, raised to ``floor`` for one request.

    Never above the model's advertised output maximum (a fallback such as
    ``minimax/MiniMax-M2.5`` advertises 8,192), and never below the default.
    """
    default = default_max_tokens_for_model(model)
    if default is None or floor is None or floor <= default:
        return default
    import litellm

    try:
        advertised = litellm.get_model_info(model).get("max_output_tokens")
    except Exception as exc:  # unmapped model: no advertised maximum to respect
        logging.getLogger(__name__).debug(
            "No advertised output maximum: %s", exception_detail(exc)
        )
        advertised = None
    if type(advertised) is int and advertised > 0:
        floor = min(floor, advertised)
    return max(default, floor)


class LadderBudgetExhaustedError(LiteLLMClientError):
    """The walk's wall-clock budget ran out before a turn could start.

    A ``LiteLLMClientError`` so the walker treats it as the rung's final failure,
    but its own type so ``_call_and_parse`` re-raises it untouched instead of
    logging it as a failed provider request -- nothing was sent.
    """


def _uses_native_transport(
    model: str, custom_llm_provider: str | None, provider_key: str
) -> bool:
    """Respect LiteLLM's explicit transport before interpreting a model prefix."""
    if custom_llm_provider:
        return custom_llm_provider == provider_key
    return model.startswith(f"{provider_key}/")


def _bounded_repair_errors(errors: Sequence[str]) -> tuple[str, ...]:
    """Clamp a validation-error list to the repair-prompt budget.

    Args:
        errors (Sequence[str]): Content-free error summaries, longest-lived
            shape being ``"field.path: error_type"``

    Returns:
        tuple[str, ...]: The bounded list, with a trailing count line when
            anything was dropped
    """
    bounded: list[str] = []
    remaining = _MAX_REPAIR_ERROR_CHARS
    for error in errors[:_MAX_REPAIR_ERRORS]:
        text = str(error)
        if len(text) > remaining:
            text = text[: max(0, remaining)] + "...(truncated)"
        bounded.append(text)
        remaining -= len(text)
        if remaining <= 0:
            break
    if len(errors) > len(bounded):
        bounded.append(f"...({len(errors) - len(bounded)} more errors)")
    return tuple(bounded)


def _detach_request_state(value: Any) -> Any:
    """Return ``value`` with every mutable container copied, recursively.

    litellm's provider transports mutate the request state they are handed IN
    PLACE and hand the same object onward. The reproduced instance is
    ``OpenAIGPTConfig.validate_environment``, which does::

        headers["Authorization"] = f"Bearer {api_key}"
        headers["Content-Type"] = "application/json"

    on whatever ``extra_headers`` dict it received. Every route dispatched
    through litellm's own HTTP handler inherits that method -- ``minimax/*``
    among them. (The plain ``openai`` SDK routes do not, which is why the
    exposure looks provider-specific from any single call site. It is not.)

    That matters because ``_make_request`` treats the caller's kwargs as the
    STANDING description of the request: it rebuilds params for every rung of
    the ladder, and ``_corrective_kwargs`` re-reads ``extra_headers`` to derive
    the corrective retry's idempotency key. Handing the transport a reference
    to those objects means attempt 1's provider writes the provider's own
    headers into the caller's dict, and attempt 2 then carries them as though
    the caller had asked for them. A caller-supplied
    ``provider_request_guard`` that pins the exact request -- correctly --
    refuses that second crossing, which silently kills the one corrective
    retry the client exists to make.

    Copying is done at the point the params are BUILT rather than at the one
    call site that was observed to break, because the exposure belongs to any
    mutable value forwarded into ``params``, not to ``extra_headers``
    specifically. Only containers are copied: classes (``response_format``),
    callables, and pydantic models pass through by identity, both because the
    transport does not mutate them and because ``response_format`` must stay
    the caller's exact type for ``type(result.value) is response_format``
    checks downstream.

    Args:
        value (Any): Any request value about to be handed to the transport

    Returns:
        Any: An equal value sharing no mutable container with ``value``
    """
    if isinstance(value, dict):
        return {key: _detach_request_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_detach_request_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach_request_state(item) for item in value)
    return value


def structured_output_correction_turn(
    *, schema_name: str, errors: Sequence[str]
) -> list[dict[str, str]]:
    """Build the corrective turn a plain rung appends before its one retry.

    The turn carries the failing field paths and pydantic error tags and
    NOTHING else -- no fragment of the model's own response. See
    ``STRUCTURED_OUTPUT_CORRECTION_PLACEHOLDER`` for why.

    Args:
        schema_name (str): Name of the response schema that was violated
        errors (Sequence[str]): Content-free validation-error summaries

    Returns:
        list[dict[str, str]]: An assistant placeholder followed by the
            correction instruction, ready to append to the rung's messages
    """
    error_lines = "\n".join(f"- {error}" for error in _bounded_repair_errors(errors))
    correction = (
        f"{STRUCTURED_OUTPUT_CORRECTION_PREFIX}{schema_name}. Each line below is a "
        f"field path in that schema and the validation error it produced:\n"
        f"{error_lines}\n\n"
        "Reply again with only a JSON object that satisfies the schema. A "
        "'missing' line means that field was absent; an 'extra_forbidden' line "
        "means you returned a key the schema does not define, which usually "
        "means the object you returned was not the requested one."
    )
    return [
        {"role": "assistant", "content": STRUCTURED_OUTPUT_CORRECTION_PLACEHOLDER},
        {"role": "user", "content": correction[:_MAX_CORRECTION_CHARS]},
    ]


def is_structured_output_correction_turn(
    base_messages: Sequence[Any], messages: Sequence[Any]
) -> bool:
    """Return whether ``messages`` is ``base_messages`` plus one corrective turn.

    Exists so a caller-supplied ``provider_request_guard`` can tell this
    client's own bounded correction from a genuinely different second question
    without re-implementing (and drifting from) the construction above.

    Args:
        base_messages (Sequence[Any]): The messages sent on the first attempt
        messages (Sequence[Any]): The messages about to be sent

    Returns:
        bool: True only for an exact prefix match followed by the fixed
            assistant placeholder and a bounded correction instruction
    """
    if len(messages) != len(base_messages) + 2:
        return False
    if list(messages[: len(base_messages)]) != list(base_messages):
        return False
    placeholder, correction = messages[-2], messages[-1]
    if placeholder != {
        "role": "assistant",
        "content": STRUCTURED_OUTPUT_CORRECTION_PLACEHOLDER,
    }:
        return False
    if not isinstance(correction, dict) or set(correction) != {"role", "content"}:
        return False
    content = correction["content"]
    return (
        correction["role"] == "user"
        and isinstance(content, str)
        and content.startswith(STRUCTURED_OUTPUT_CORRECTION_PREFIX)
        and len(content) <= _MAX_CORRECTION_CHARS
    )


_VALIDATION_REPAIR_PREFIX = "Your previous response failed validation for schema "
_VALIDATION_REPAIR_SUFFIX = (
    "\n\nReply with a corrected response that satisfies the schema. "
    "Respond only with the corrected structured output."
)
_MAX_REPAIR_ECHO_MARKER_CHARS = len(
    f"\n...(omitted {sys.maxsize} characters from previous response)...\n"
)
_MAX_REPAIR_ERROR_FRAMING_CHARS = (
    3 * _MAX_REPAIR_ERRORS
    + len("...(truncated)")
    + len(f"\n- ...({sys.maxsize} more errors)")
)


def _validation_repair_correction(schema_name: str, errors: Sequence[str]) -> str:
    error_lines = "\n".join(f"- {error}" for error in _bounded_repair_errors(errors))
    return f"{_VALIDATION_REPAIR_PREFIX}{schema_name}:\n{error_lines}{_VALIDATION_REPAIR_SUFFIX}"


def _is_structured_output_validation_repair_turn(
    base_messages: Sequence[Any], messages: Sequence[Any], *, schema_name: str
) -> bool:
    """Recognize the separate validated-rung repair, leaving plain checks strict.

    This is a request-shape check, not evidence or model-output authorization.
    The caller independently binds the exact original logical request, schema,
    generation policy, real token budget and cumulative attempt allocation.
    """
    if len(messages) != len(base_messages) + 2 or list(messages[:-2]) != list(
        base_messages
    ):
        return False
    echo, correction = messages[-2:]
    if any(
        not isinstance(message, dict)
        or set(message) != {"role", "content"}
        or not isinstance(message["content"], str)
        for message in (echo, correction)
    ):
        return False
    if echo["role"] != "assistant" or correction["role"] != "user":
        return False
    text = echo["content"]
    if not text.strip():
        return False
    if len(text) > _MAX_REPAIR_ECHO_CHARS:
        if len(text) > _MAX_REPAIR_ECHO_CHARS + _MAX_REPAIR_ECHO_MARKER_CHARS:
            return False
        half = _MAX_REPAIR_ECHO_CHARS // 2
        middle = text[half:-half]
        if (
            re.fullmatch(
                r"\n\.\.\.\(omitted [1-9][0-9]* characters from previous response\)\.\.\.\n",
                middle,
            )
            is None
        ):
            return False
    content = correction["content"]
    prefix = f"{_VALIDATION_REPAIR_PREFIX}{schema_name}:\n"
    # Bound exactly the native error framing, including line prefixes, one
    # truncation marker and the optional count of additional errors.
    return (
        content.startswith(prefix)
        and content[len(prefix) :].startswith("- ")
        and content.endswith(_VALIDATION_REPAIR_SUFFIX)
        and len(content)
        <= len(prefix)
        + len(_VALIDATION_REPAIR_SUFFIX)
        + _MAX_REPAIR_ERROR_CHARS
        + _MAX_REPAIR_ERROR_FRAMING_CHARS
    )


def structured_output_repair_idempotency_key(base_key: str) -> str:
    """Derive a distinct provider idempotency key for a corrective retry.

    A corrective retry is a DIFFERENT request, so it must not reuse the key of
    the attempt it is correcting: a provider honouring ``Idempotency-Key`` is
    entitled to replay the first answer for a repeated key, which would turn
    the correction into a silent no-op -- the whole defect this path exists to
    fix. This repository has been bitten by exactly that shape before, on a
    payment retry that reused its key and replayed a cached decline.

    Args:
        base_key (str): The idempotency key the first attempt sent

    Returns:
        str: A 64-character hex key, matching the width provider clients
            require, derived deterministically so a replayed request stays
            idempotent with itself
    """
    return hashlib.sha256(
        b"reflexio/llm/structured-output-correction-key/v1\x00" + base_key.encode()
    ).hexdigest()


# Bounds for the log rendering of pydantic validation errors. ``loc`` is built
# from ``str(part)`` in ``_safe_validation_errors`` with no clamp of its own, so
# an ``extra_forbidden`` entry carries a MODEL-CHOSEN key straight into the
# string. Whatever a log line renders bridges to external telemetry, so both the
# COUNT and the CONTENT of each entry are bounded here.
MAX_LOGGED_VALIDATION_ERRORS = 5
MAX_LOGGED_ERROR_LENGTH = 128

# The pydantic error tag (``missing``, ``extra_forbidden``, ...) and the one
# non-tag shape ``_safe_validation_errors`` emits, for a JSON syntax error.
_LOG_SAFE_ERROR_TYPE = re.compile(
    r"[a-z_]{1,64}|json_invalid at line \d{1,9} column \d{1,9}"
)
_REDACTED_VALIDATION_ERROR = "<redacted>"


def _schema_field_names(schema: Any) -> frozenset[str]:
    """Every property name the schema (and each model nested in it) declares.

    These are the only location components a log line may name: they come from
    the code's own schema, never from the provider. Fails closed -- a schema
    that cannot be introspected owns no names, so every component is redacted.

    Args:
        schema (Any): The call's ``response_format``, normally a Pydantic model

    Returns:
        frozenset[str]: Declared property names, by their wire (alias) spelling
    """
    try:
        document = schema.model_json_schema()
    except Exception:
        return frozenset()
    names: set[str] = set()
    definitions = document.get("$defs") if isinstance(document, dict) else None
    nodes = [document, *(definitions.values() if isinstance(definitions, dict) else ())]
    for node in nodes:
        properties = node.get("properties") if isinstance(node, dict) else None
        if isinstance(properties, dict):
            names.update(name for name in properties if isinstance(name, str))
    return frozenset(names)


def _log_safe_validation_error(
    location: tuple[str | int, ...], error_type: str, owned: frozenset[str]
) -> str:
    """Render one TYPED error with only schema-owned location parts.

    Decided from pydantic's typed ``loc``, never from string shape: an ``int``
    component is a list index pydantic itself produced, and a ``str`` component
    is a key -- kept only when the schema declares it. A model-chosen key is
    therefore redacted whatever it looks like, digits included (joined into a
    string, ``"1234"`` the key and ``1234`` the index are indistinguishable).
    Every token emitted is schema-owned, an index, or fixed. Pydantic's
    internal union tags are not declared properties and are redacted too --
    the cost of a rule that never has to judge provider text.
    """
    if not _LOG_SAFE_ERROR_TYPE.fullmatch(error_type):
        return _REDACTED_VALIDATION_ERROR
    components = [
        str(part)
        if type(part) is int or (isinstance(part, str) and part in owned)
        else _REDACTED_VALIDATION_ERROR
        for part in location
    ] or ["<root>"]
    rendered = f"{'.'.join(components)}: {error_type}"
    if len(rendered) > MAX_LOGGED_ERROR_LENGTH:
        return _REDACTED_VALIDATION_ERROR
    return rendered


def _log_safe_validation_errors(exc: StructuredOutputParseError, schema: Any) -> str:
    """Render a parse failure's validation errors for a log sink.

    Reads ONLY the typed ``validation_error_locations``; see
    ``_log_safe_validation_error`` for what survives. An error carrying only
    joined strings (no typed form) renders each entry as ``<redacted>``: a
    string cannot say which of its parts the model chose. The RETRY PROMPT
    still receives the unclamped strings: they go back to the provider that
    produced them, which is a different trust boundary from a log sink, and
    clamping there would blunt the correction the corrective retry depends on.

    Args:
        exc (StructuredOutputParseError): The failure whose errors to render
        schema (Any): The ``response_format`` the errors were raised against

    Returns:
        str: A comma-joined, bounded rendering naming only schema-owned
            fields, list indices and error tags, with a trailing count
            standing in for anything past the cap
    """
    owned = _schema_field_names(schema)
    typed = exc.validation_error_locations
    total = len(typed) if typed else len(exc.validation_errors)
    rendered = (
        [
            _log_safe_validation_error(location, error_type, owned)
            for location, error_type in typed[:MAX_LOGGED_VALIDATION_ERRORS]
        ]
        if typed
        else [_REDACTED_VALIDATION_ERROR] * min(total, MAX_LOGGED_VALIDATION_ERRORS)
    )
    if total > len(rendered):
        rendered.append(f"...({total - len(rendered)} more)")
    return ",".join(rendered)


def _semantic_error_diagnostics(errors: Sequence[str]) -> str:
    """Content-free log fields for a semantic validator's errors.

    The messages themselves can quote model or customer content and never
    reach a log line; each contributes only its fixed category
    (``log_safe_validation_error_category``), bounded like the parse errors.

    Args:
        errors (Sequence[str]): The validator's messages for one reply

    Returns:
        str: `` semantic_error_count=N semantic_error_categories=a,b`` with a
            leading space, or an empty string when there are no errors
    """
    if not errors:
        return ""
    categories = [
        log_safe_validation_error_category(error)
        for error in errors[:MAX_LOGGED_VALIDATION_ERRORS]
    ]
    if len(errors) > len(categories):
        categories.append(f"...({len(errors) - len(categories)} more)")
    return (
        f" semantic_error_count={len(errors)}"
        f" semantic_error_categories={','.join(categories)}"
    )


def _admit_any_response(provenance: ModelProvenance) -> None:
    """The default response guard: every response is admitted."""
    del provenance


def _nonempty_string(value: Any) -> str | None:
    """Return trustworthy string metadata without coercing mocks or objects."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _response_hidden_params(response: Any) -> dict[str, Any]:
    hidden = getattr(response, "_hidden_params", None)
    return hidden if isinstance(hidden, dict) else {}


@dataclass
class _StructuredAttempt:
    value: str | BaseModel | ToolCallingChatResponse
    raw_content: str | None
    parsed_output: BaseModel | None
    finish_reason: str | None
    model: str
    provenance: ModelProvenance | None = None
    usage: Any | None = None
    has_tool_calls: bool = False


# A timeout is evidence of a provider outage only when the attempt was given at
# least this long. Under a shorter caller budget (document expansion allows
# 25 s and degrades to plain full-text search) it says the provider was slower
# than that caller allowed, not that it is down for callers that wait longer.
_OUTAGE_EVIDENCE_MIN_TIMEOUT_SECONDS = 60.0


def _upstream_http_status(error: BaseException) -> int | None:
    status = getattr(error, "upstream_status_code", None)
    if status is None:
        status = getattr(error, "status_code", None)
    return status if type(status) is int and 100 <= status <= 599 else None


def _private_provider_failure(
    error: Exception, verdict: LLMFailureVerdict
) -> LiteLLMClientError:
    error_type = getattr(error, "upstream_error_type", None) or type(error).__name__
    status = _upstream_http_status(error)
    if isinstance(verdict, Transient):
        if verdict.timed_out:
            error_type = "APITimeoutError"
        else:
            error_type = next(
                (
                    name
                    for link in exception_chain(error)
                    if (
                        name := getattr(link, "upstream_error_type", None)
                        or type(link).__name__
                    )
                    in TRANSIENT_ERROR_NAMES
                ),
                "APIConnectionError",
            )
        status = next(
            (
                status
                for link in exception_chain(error)
                if (status := _upstream_http_status(link))
                in TRANSIENT_UPSTREAM_STATUS_CODES
            ),
            status,
        )
    return LiteLLMClientError(
        "Provider request failed",
        upstream_error_type=error_type,
        upstream_status_code=status,
    )


def _reserved_attempt_id(unreserved: dict[str, Any] | None) -> str | None:
    """The durable attempt the guards just reserved for this dispatch, if any.

    A durable guard publishes a fresh identity per reserved attempt; an
    unchanged one means nothing was reserved.
    """
    reserved = extraction_request_identity.get()
    if reserved is None or reserved is unreserved:
        return None
    attempt_id = reserved.get("attempt_id")
    return attempt_id if isinstance(attempt_id, str) else None


def _report_reserved_failure(attempt_id: str | None, failure: BaseException) -> None:
    """Let the durable scope settle what a failed reserved dispatch costs."""
    observer = extraction_failure_observer.get()
    if attempt_id is None or observer is None:
        return
    try:
        observer(attempt_id, failure)
    except ProviderRequestGuardError:
        raise
    except Exception as exc:
        raise ProviderRequestGuardError(
            "Durable extraction attempt settlement failed"
        ) from exc


def _token_count(value: Any) -> int | None:
    """Return ``value`` when it is a real token count, else ``None``."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _stamp_parse_failure(
    exc: StructuredOutputParseError,
    *,
    content: Any,
    finish_reason: str | None,
    provenance: ModelProvenance | None,
    response: Any,
    turn_params: dict[str, Any],
) -> None:
    """Attach the response's content-free diagnostics to a parse failure.

    The parser sees only the body; whether a blank body was a reasoning model
    spending its whole ``max_tokens`` on hidden reasoning is only answerable
    with the finish reason and token counts beside it. Only counts, lengths
    and the finish reason are recorded -- never the content.
    """
    exc.finish_reason = finish_reason
    if exc.raw_content is None and isinstance(content, str):
        exc.raw_content = content
    exc.provenance = provenance
    usage = getattr(response, "usage", None)
    exc.completion_tokens = _token_count(getattr(usage, "completion_tokens", None))
    exc.reasoning_tokens = reported_reasoning_tokens(usage)
    exc.max_tokens = _token_count(turn_params.get("max_tokens"))
    exc.content_len = len(content) if isinstance(content, str) else None


def _rung_reason(error: Exception | None) -> str:
    """Classify why the ladder advanced past a rung, for the fallback signal.

    Distinguishes a broken-but-reachable primary (``parse_exhausted``) from an
    outage (``transport_error``) or a saturated fail-closed provider cap
    (``cap_saturated``) so alerting can page differently on each.

    Args:
        error: The failure that caused the previous rung to be abandoned.

    Returns:
        str: ``"parse_exhausted"``, ``"cap_saturated"``, or ``"transport_error"``.
    """
    if isinstance(error, StructuredOutputParseError | StructuredOutputRepairError):
        return "parse_exhausted"
    if isinstance(error, ProviderCapSaturatedError):
        return "cap_saturated"
    return "transport_error"


def record_terminal_llm_failure() -> None:
    """Count one terminal LLM failure (``llm.failures``).

    For a caller that passed ``caller_reports_repair_failure=True`` and could
    not recover the reply. The client counts every other terminal failure.
    """
    record_health("llm.failures")


_embedded_completion_workers = False


def configure_embedded_completion_workers() -> None:
    """Select physical worker ownership for this dedicated listener process."""
    global _embedded_completion_workers
    _embedded_completion_workers = True


def _run_isolated_completion(params: dict[str, Any], deadline: float) -> Any:
    """Own physical execution until receipt or the single attempt deadline."""
    provider_timeout = params.get("timeout")
    hard_timeout = deadline - time.monotonic()
    payload = None
    if _embedded_completion_workers:
        from reflexio.server.llm._embedded_completion import capture_embedded_call

        process_context = multiprocessing.get_context("spawn")
        payload = capture_embedded_call(params, deadline)
        native_owner = NativeCLIOwner(deadline)
        process, result_queue = native_owner.create_embedded_worker(process_context)
    else:
        process_context = multiprocessing.get_context()
        native_owner = NativeCLIOwner(deadline)
        process, result_queue = native_owner.create_worker(
            process_context, _litellm_completion_worker, params
        )
    try:
        if time.monotonic() >= deadline:
            raise LLMHardTimeoutError("LLM request deadline expired before startup")
        start_completion_worker(process)
        native_owner.worker_started()
        if payload is not None:
            native_owner.send_embedded_input(payload)
        # Drain the result queue BEFORE joining the child. A large completion
        # payload overflows the OS pipe buffer, so the child's queue-feeder
        # thread blocks on ``put`` until a reader drains it — and the child
        # cannot exit while that thread is blocked. Joining first would then
        # deadlock the parent against a child that finished but is wedged on a
        # full pipe, tripping a *false* hard timeout (a large-but-successful
        # result reported as a wall-clock kill). Reading here unblocks the
        # feeder so the child can exit. The read is bounded by the
        # ``hard_timeout`` budget.
        # Startup spends this same budget. An already available response
        # may be drained after expiry so the caller can record its usage;
        # public acceptance below rejects the late output after accounting.
        result: tuple[str, Any] | None = None
        while result is None:
            remaining = deadline - time.monotonic()
            try:
                result = result_queue.get(timeout=max(0.0, min(0.1, remaining)))
            except queue.Empty:
                # ``queue.Empty`` is only how this poll notices the deadline or
                # a dead child; it is never the cause. Each raise below severs
                # it (``from None``) so callers that locate a failure by its
                # root cause (the durable worker's ``cause=``/``at=``) report
                # the timeout or the exit here, not ``multiprocessing/queues.py``.
                if remaining <= 0:
                    # True wall-clock timeout: the child ran past the hard
                    # bound without producing a result. Kill it (if still
                    # alive) and surface the timeout; a child that exited
                    # without a result is a distinct failure.
                    if process.is_alive():
                        raise LLMHardTimeoutError(
                            f"LLM request exceeded hard timeout of {hard_timeout:.3f}s "
                            f"(provider timeout={provider_timeout!r})"
                        ) from None
                    raise LiteLLMClientError(
                        "LLM request process exited without returning a result "
                        f"(exitcode={process.exitcode})"
                    ) from None
                if not process.is_alive():
                    # The child exited before the deadline. Give the queue one
                    # last read in case the feeder flushed the payload just
                    # before exit; otherwise it died without a result.
                    try:
                        queue_timeout = max(0.0, min(1.0, deadline - time.monotonic()))
                        result = result_queue.get(timeout=queue_timeout)
                    except queue.Empty:
                        raise LiteLLMClientError(
                            "LLM request process exited without returning a result "
                            f"(exitcode={process.exitcode})"
                        ) from None

            if result is not None and result[0] == NATIVE_CLI_REQUEST:
                native_owner.dispatch(result[1])
                result = None

        # The loop only exits with a drained result (every no-result path
        # above raises); the assert makes that invariant explicit for pyright.
        assert result is not None  # noqa: S101
        status, payload = result
        if status == "ok":
            return payload
        if status == "input_timeout":
            raise LLMHardTimeoutError("LLM input exceeded the completion deadline")
        if status != "error":
            raise LiteLLMClientError("Unknown isolated completion result kind")
        _raise_completion_error(payload)
    finally:
        try:
            native_owner.close()
        finally:
            retire_completion_worker(process, result_queue, native_owner)


class TextGenerationMixin:
    """Chat/response generation, completion-param build, hard-timeout, cost, multimodal.

    Mixed into ``LiteLLMClient`` (first in the MRO); the ``self`` members these
    methods read are owned by the client-core ``__init__`` on the facade and by
    ``StructuredOutputMixin``. The stubs below (Tier-1b idiom) give pyright the
    foreign-member types without introducing shared class-level mutable state —
    NEVER assign the annotation-only members here.
    """

    _run_completion = staticmethod(_run_isolated_completion)

    SUPPORTED_IMAGE_FORMATS: set[str] = set(SUPPORTED_IMAGE_MIME_TYPES.keys())

    # Base-owned attributes these methods read (init'd in the facade ``__init__``).
    config: "LiteLLMConfig"
    logger: logging.Logger
    _api_key: str | None
    _api_base: str | None
    _api_version: str | None

    if TYPE_CHECKING:
        # Client-core credential resolver (stays on the facade per the split).
        def _resolve_api_key(
            self, model: str | None = ..., for_embedding: bool = ...
        ) -> tuple[str | None, str | None, str | None]: ...

        # Concrete on ``StructuredOutputMixin`` (resolved via MRO); declared
        # type-only so pyright can resolve these ``self.`` calls.
        def _provider_response_format(
            self, *, response_format: Any, model: str, strict_response_format: bool
        ) -> Any: ...

        @classmethod
        def _structured_output_strategy(
            cls, *, model: str, strict_response_format: bool
        ) -> str: ...

        def _prompt_schema_directive(
            self, *, response_format: type[BaseModel], tools_available: bool
        ) -> str: ...

        def _maybe_parse_structured_output(
            self,
            content: Any,
            response_format: Any,
            parse_structured_output: bool,
        ) -> "str | BaseModel": ...

    def generate_response(
        self,
        prompt: str,
        system_message: str | None = None,
        images: list[str | bytes | dict] | None = None,
        image_media_type: str | None = None,
        **kwargs: Any,
    ) -> str | BaseModel | ToolCallingChatResponse:
        """
        Generate a response using the configured LLM.

        Args:
            prompt: The user prompt/message.
            system_message: Optional system message to set context.
            images: Optional list of images (file paths, bytes, or pre-formatted content blocks).
            image_media_type: Media type for images if passing bytes (e.g., 'image/png').
            **kwargs: Additional parameters including:
                - response_format: Pydantic BaseModel class for structured output
                - parse_structured_output: Whether to parse structured output (default True)
                - temperature: Override config temperature
                - max_tokens: Override config max_tokens

        Returns:
            Generated response content. Returns string for text responses,
            or BaseModel instance for Pydantic model responses.

        Raises:
            LiteLLMClientError: If the API call fails after all retries,
                or if response_format is not a Pydantic BaseModel class.
        """
        return self.generate_response_with_provenance(
            prompt,
            system_message,
            images,
            image_media_type,
            **kwargs,
        ).value

    def generate_response_with_provenance(
        self,
        prompt: str,
        system_message: str | None = None,
        images: list[str | bytes | dict] | None = None,
        image_media_type: str | None = None,
        **kwargs: Any,
    ) -> CompletionResult[str | BaseModel | ToolCallingChatResponse]:
        """Generate a response paired with observed model provenance."""
        response_format = kwargs.get("response_format")
        if response_format is not None and not is_pydantic_model(response_format):
            raise LiteLLMClientError(
                "response_format must be a Pydantic BaseModel class, "
                f"got {type(response_format).__name__}"
            )

        user_content = self._build_user_content(prompt, images, image_media_type)

        # Build messages list
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": user_content})

        return self._make_request(messages, **kwargs)

    def generate_chat_response(
        self,
        messages: list[dict[str, Any]],
        system_message: str | None = None,
        *,
        tools: list[Any] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        model_role: ModelRole | None = None,
        max_retries: int | None = None,
        fallback_models: list[str] | None = None,
        structured_output_validator: StructuredOutputValidator | None = None,
        provider_request_guard: ProviderRequestGuard | None = None,
        provider_response_guard: ProviderResponseGuard | None = None,
        caller_reports_repair_failure: bool = False,
        **kwargs: Any,
    ) -> str | BaseModel | ToolCallingChatResponse:
        """
        Generate a response from a list of chat messages.

        Args:
            messages: List of messages in chat format [{"role": "...", "content": "..."}].
            system_message: Optional system message to prepend.
            tools: Optional list of tool definitions for tool-calling mode.
                When provided, the return type is ``ToolCallingChatResponse``.
            tool_choice: Optional tool choice control ("auto", "none", "required",
                or a dict specifying a particular tool). Forwarded to the provider.
            model_role: Role-based selection for standard provider requests.
                Selected custom gateways and native OpenClaw routes keep their
                request/client model; the role does not retarget those routes.
            max_retries (int | None): Optional per-call override for the number of
                retry attempts. When ``None`` (the default), the value falls back to
                ``LiteLLMConfig.max_retries``.
            fallback_models (list[str] | None): Optional per-call override for the
                fallback model chain. When ``None`` (the default), the value falls
                back to ``LiteLLMConfig.fallback_models``.
            structured_output_validator: Optional semantic validator for parsed
                structured output. Passing one opts the call into the corrective
                repair ladder for parse, blank, and semantic failures.
            provider_request_guard: Optional internal guard invoked on the exact
                built params immediately before each provider attempt.
            provider_response_guard: Optional internal guard invoked on the
                observed provenance of each provider response, before it is
                parsed or can trigger a re-issue or corrective turn.
            caller_reports_repair_failure: Set by a caller that salvages
                ``StructuredOutputRepairError``. The client then leaves the
                terminal ``llm.failures`` count to the caller, which records it
                only when it cannot recover, so a salvaged reply never pages.
            **kwargs: Additional parameters including:
                - response_format: Pydantic BaseModel class for structured output
                - parse_structured_output: Whether to parse structured output (default True)
                - temperature: Override config temperature
                - max_tokens: Override config max_tokens

        Returns:
            Generated response content. Returns string for text responses,
            ``BaseModel`` instance for Pydantic model responses, or
            ``ToolCallingChatResponse`` when ``tools`` is provided.

        Raises:
            LiteLLMClientError: If the API call fails after all retries,
                or if response_format is not a Pydantic BaseModel class.
        """
        return self.generate_chat_response_with_provenance(
            messages,
            system_message,
            tools=tools,
            tool_choice=tool_choice,
            model_role=model_role,
            max_retries=max_retries,
            fallback_models=fallback_models,
            structured_output_validator=structured_output_validator,
            provider_request_guard=provider_request_guard,
            provider_response_guard=provider_response_guard,
            caller_reports_repair_failure=caller_reports_repair_failure,
            **kwargs,
        ).value

    def generate_chat_response_with_provenance(
        self,
        messages: list[dict[str, Any]],
        system_message: str | None = None,
        *,
        tools: list[Any] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        model_role: ModelRole | None = None,
        max_retries: int | None = None,
        fallback_models: list[str] | None = None,
        structured_output_validator: StructuredOutputValidator | None = None,
        provider_request_guard: ProviderRequestGuard | None = None,
        provider_response_guard: ProviderResponseGuard | None = None,
        caller_reports_repair_failure: bool = False,
        **kwargs: Any,
    ) -> CompletionResult[str | BaseModel | ToolCallingChatResponse]:
        """Generate a chat response paired with observed model provenance."""
        response_format = kwargs.get("response_format")
        if response_format is not None and not is_pydantic_model(response_format):
            raise LiteLLMClientError(
                "response_format must be a Pydantic BaseModel class, "
                f"got {type(response_format).__name__}"
            )

        # Prepend system message if provided
        final_messages = list(messages)
        if system_message:
            # Check if first message is already a system message
            if final_messages and final_messages[0].get("role") == "system":
                # Merge with existing system message. Replace the slot with a NEW
                # dict rather than mutating in place — ``list(messages)`` is a
                # shallow copy that shares the caller's dict objects, so an
                # in-place edit would corrupt the caller's list (and re-prepend on
                # reuse/retry).
                final_messages[0] = {
                    **final_messages[0],
                    "content": f"{system_message}\n\n{final_messages[0]['content']}",
                }
            else:
                final_messages.insert(0, {"role": "system", "content": system_message})

        # Forward tool-calling and model-role kwargs into _make_request
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if model_role is not None:
            kwargs["model_role"] = model_role
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        if fallback_models is not None:
            kwargs["fallback_models"] = fallback_models
        if structured_output_validator is not None:
            kwargs["structured_output_validator"] = structured_output_validator
        if provider_request_guard is not None:
            kwargs["provider_request_guard"] = provider_request_guard
        if provider_response_guard is not None:
            kwargs["provider_response_guard"] = provider_response_guard
        if caller_reports_repair_failure:
            kwargs["caller_reports_repair_failure"] = caller_reports_repair_failure

        return self._make_request(final_messages, **kwargs)

    def _build_completion_params(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> tuple[dict[str, Any], Any, bool, int, list[str]]:
        """Build completion request parameters from messages and kwargs.

        Args:
            messages: List of messages to send
            **kwargs: Additional parameters (response_format, max_retries, model, etc.)

        Returns:
            Tuple of (params dict, response_format, parse_structured_output,
            max_retries, fallback_models). ``fallback_models`` already has any
            entry equal to the primary model removed.
        """
        response_format = kwargs.pop("response_format", None)
        strict_response_format = kwargs.pop("strict_response_format", True)
        parse_structured_output = kwargs.pop("parse_structured_output", True)
        max_retries_arg = kwargs.pop("max_retries", self.config.max_retries)
        try:
            max_retries = max(1, int(max_retries_arg))
        except (TypeError, ValueError):
            max_retries = max(1, int(self.config.max_retries))

        # Per-call fallback_models wins over config when explicitly provided.
        # Use sentinel-style check so an explicit empty list disables fallback
        # for the call even when the config has fallbacks set.
        if "fallback_models" in kwargs:
            fallback_models_raw = kwargs.pop("fallback_models") or []
        else:
            fallback_models_raw = list(self.config.fallback_models)

        # Pop tool-calling kwargs before the final params.update(kwargs) so they
        # don't leak into the params dict twice.
        tools = kwargs.pop("tools", None)
        tool_choice = kwargs.pop("tool_choice", None)
        model_role: ModelRole | None = kwargs.pop("model_role", None)

        # An explicit ``model=None`` means "use the config default" — callers
        # like the eval judges forward an optional model straight through, and
        # a literal None would crash on ``.lower()`` during key resolution.
        # ``_resolve_primary_model`` applies the same model_role /
        # custom_endpoint precedence the fallback ladder resolution uses, so the
        # two never drift.
        actual_model = self._resolve_primary_model(
            kwargs.pop("model", None),
            model_role,
            custom_llm_provider=kwargs.get("custom_llm_provider"),
        )
        if _uses_native_transport(
            actual_model, kwargs.get("custom_llm_provider"), "openclaw"
        ):
            from reflexio.server.llm.providers.openclaw_provider import (
                reject_retired_openclaw_timeout,
                resolve_openclaw_model,
            )

            # Parameter preparation is outside provider retry/fallback catches.
            # An ambiguous retired default must never dispatch another model.
            resolve_openclaw_model(actual_model)
            reject_retired_openclaw_timeout()
        if _uses_native_transport(
            actual_model, kwargs.get("custom_llm_provider"), "local-cli"
        ):
            from reflexio.server.llm.providers.native_cli_provider import (
                resolve_cli_request_timeout,
                validate_native_selection,
            )

            # Preparation errors stop the walk before retries or paid fallback.
            target = cast(
                NativeModelRef,
                authorize_native_model(actual_model, kwargs.get("custom_llm_provider")),
            )
            validate_native_selection(target.host)
            resolve_cli_request_timeout(kwargs.get("timeout", self.config.timeout))
        ensure_model_capabilities(actual_model)

        if actual_model != self.config.model:
            api_key, api_base, api_version = self._resolve_api_key(actual_model)
        else:
            api_key, api_base, api_version = (
                self._api_key,
                self._api_base,
                self._api_version,
            )
        # LiteLLM otherwise resolves these inside the child, after admission.
        # Freeze the effective override per attempt without replacing native
        # defaults or changing caller > configured > global > environment order.
        if (
            actual_model.lower().startswith("minimax/")
            and not (api_base or kwargs.get("api_base") or kwargs.get("base_url"))
            and (implicit_base := implicit_api_base())
        ):
            kwargs["api_base"] = implicit_base

        params: dict[str, Any] = {
            "model": actual_model,
            "messages": messages,
            "timeout": kwargs.pop("timeout", self.config.timeout),
        }

        # Drop any fallback entry that points back at the primary — sending the
        # same broken endpoint twice never helps. Also drop in-process ``local/*``
        # embedding models: they have no litellm completion route (they are served
        # in-process by ``_litellm_embedding.py``), so litellm would raise
        # ``BadRequestError: LLM Provider NOT provided`` deep inside its fallback
        # ladder if one ever landed in this list.
        fallback_models = [
            m
            for m in fallback_models_raw
            if m != actual_model and not m.startswith("local/")
        ]

        from reflexio.removed_env import reject_removed_env

        reject_removed_env(os.environ, {"REFLEXIO_LLM_SEED": ""})
        temperature = kwargs.pop("temperature", self.config.temperature)
        if self._is_temperature_restricted_model(actual_model):
            params["temperature"] = RESTRICTED_MODEL_TEMPERATURE
        else:
            params["temperature"] = temperature

        # Sampling belongs to the request. Explicit seed kwargs are forwarded
        # below, independently of the configured or request temperature.
        params["drop_params"] = True

        max_tokens = kwargs.pop("max_tokens", self.config.max_tokens)
        # A request may raise the provider-level default for itself only; it
        # never replaces a configured or explicit cap, and a custom endpoint
        # (which inherits no provider default) is unaffected.
        provider_default_floor = kwargs.pop("provider_default_max_tokens", None)
        explicit_output_policy = (
            max_tokens is not None or kwargs.get("max_completion_tokens") is not None
        )
        # An opaque gateway cannot inherit a native provider output/cost policy.
        custom_extraction = extraction_provider_guard.get() is not None and (
            (self.config.api_key_config and self.config.api_key_config.custom_endpoint)
            or kwargs.get("api_base")
            or kwargs.get("base_url")
        )
        if max_tokens is None and not custom_extraction:
            # Provider-level guard: some providers (MiniMax-M3) stall into the
            # request timeout when max_tokens is omitted. See model_defaults.
            max_tokens = _provider_default_max_tokens(
                actual_model, provider_default_floor
            )
        if max_tokens:
            params["max_tokens"] = max_tokens
        if self.config.top_p != 1.0:
            params["top_p"] = self.config.top_p
        allowed_openai_params = list(kwargs.pop("allowed_openai_params", None) or [])
        self._apply_structured_output_transport(
            params=params,
            messages=messages,
            response_format=response_format,
            model=actual_model,
            strict_response_format=strict_response_format,
            tools_available=tools is not None,
            allowed_openai_params=allowed_openai_params,
        )
        if allowed_openai_params:
            params["allowed_openai_params"] = allowed_openai_params
        if tools is not None:
            params["tools"] = tools
        if tool_choice is not None:
            params["tool_choice"] = tool_choice

        if api_key:
            params["api_key"] = api_key
        if api_base:
            params["api_base"] = api_base
        elif not (kwargs.get("api_base") or kwargs.get("base_url")) and (
            native_api_base := default_completion_api_base(actual_model)
        ):
            params["api_base"] = native_api_base
        if api_version:
            params["api_version"] = api_version

        params.update(kwargs)
        normalize_azure_v1_endpoints(params)

        # Braintrust metadata for observability (no-op if callback not registered)
        if os.environ.get("BRAINTRUST_API_KEY"):
            params["metadata"] = {
                **params.get("metadata", {}),
                "project_name": os.environ.get("BRAINTRUST_PROJECT_NAME", "reflexio"),
            }
        params["messages"] = self._apply_prompt_caching(
            params["messages"], params["model"]
        )
        # Apply only to scoped extraction, after endpoint/caller resolution.
        # Every fallback rung is rebuilt independently and reserves its own cap.
        if extraction_provider_guard.get() is not None:
            reserve_model_output_tokens(params)
        prepare_model_input_budget(
            params, explicit_output_policy=explicit_output_policy
        )
        # Apply after caller overrides.
        apply_model_request_policy(params)

        return (
            params,
            response_format,
            parse_structured_output,
            max_retries,
            fallback_models,
        )

    @staticmethod
    def _inject_system_instruction(
        messages: list[dict[str, Any]], instruction: str
    ) -> list[dict[str, Any]]:
        """Return a copied message list with ``instruction`` in the system turn."""
        final_messages = [dict(message) for message in messages]
        if final_messages and final_messages[0].get("role") == "system":
            existing = final_messages[0].get("content")
            final_messages[0]["content"] = (
                f"{existing}\n\n{instruction}" if existing else instruction
            )
        else:
            final_messages.insert(0, {"role": "system", "content": instruction})
        return final_messages

    def _resolve_primary_model(
        self,
        model: str | None,
        model_role: ModelRole | None,
        *,
        custom_llm_provider: str | None = None,
    ) -> str:
        """Resolve work separately from the endpoint supplying its credentials.

        Applies the same precedence used by ``_build_completion_params`` so the
        ladder walker and the per-rung param builder never disagree on which
        model is the primary: an explicit ``model`` (or the config default),
        overridden by ``model_role`` resolution on standard providers. Custom
        gateways and selected OpenClaw routes retain their client/request model;
        generic role detection must not retarget that opaque native selection.

        Args:
            model: Explicit per-call model, or ``None`` for the config default.
            model_role: Role override for standard provider selection.
            custom_llm_provider: Existing per-call explicit transport override.

        Returns:
            str: The resolved primary model name.
        """
        actual_model = model or self.config.model
        native_target = authorize_native_model(actual_model, custom_llm_provider)
        if native_target is not None:
            return native_target.reference
        if self.config.api_key_config and self.config.api_key_config.custom_endpoint:
            return actual_model
        if _uses_native_transport(actual_model, custom_llm_provider, "openclaw"):
            return actual_model
        if model_role is not None:
            actual_model = resolve_model_name(
                role=model_role,
                site_var_value=None,
                config_override=None,
                api_key_config=self.config.api_key_config,
            )
        return actual_model

    def _resolve_ladder(self, **kwargs: Any) -> list[str]:
        """Return ``[primary, *fallbacks]`` deduped, self-refs and local/* dropped.

        The reflexio-owned walk consumes this once and then rebuilds transport
        params per rung; ``local/*`` in-process embedding models have no litellm
        completion route and self-referential entries
        would just retry the same broken endpoint, so both are filtered here.

        Custom endpoints retain their existing single-rung policy. A process's
        provider fallback list is not evidence that those model IDs are valid
        on an unrelated gateway; a model-authority upgrade must not activate it.

        Args:
            **kwargs: The original per-call kwargs (``model``, ``model_role``,
                and optionally ``fallback_models``).

        Returns:
            list[str]: The ordered, deduped rung list beginning with the primary.
        """
        primary = self._resolve_primary_model(
            kwargs.get("model"),
            kwargs.get("model_role"),
            custom_llm_provider=kwargs.get("custom_llm_provider"),
        )
        ce = (
            self.config.api_key_config.custom_endpoint
            if self.config.api_key_config
            else None
        )
        if ce and ce.api_key and ce.api_base:
            return [primary]
        if "fallback_models" in kwargs:
            fallback_raw = kwargs.get("fallback_models") or []
        else:
            fallback_raw = list(self.config.fallback_models)
        ladder: list[str] = [primary]
        for m in fallback_raw:
            if m and m != primary and not m.startswith("local/") and m not in ladder:
                ladder.append(m)
        return ladder

    def _apply_structured_output_transport(
        self,
        *,
        params: dict[str, Any],
        messages: list[dict[str, Any]],
        response_format: Any,
        model: str,
        strict_response_format: bool,
        tools_available: bool,
        allowed_openai_params: list[str],
    ) -> None:
        """Apply the provider-facing format while retaining local Pydantic parsing."""
        if not response_format:
            return
        strategy = (
            self._structured_output_strategy(
                model=model,
                strict_response_format=strict_response_format,
            )
            if is_pydantic_model(response_format)
            else "pydantic_passthrough"
        )
        if strategy != "prompt_json_object":
            params["response_format"] = self._provider_response_format(
                response_format=response_format,
                model=model,
                strict_response_format=strict_response_format,
            )
            return

        directive = self._prompt_schema_directive(
            response_format=response_format,
            tools_available=tools_available,
        )
        params["messages"] = self._inject_system_instruction(messages, directive)
        if not tools_available:
            params["response_format"] = {"type": "json_object"}
            if "response_format" not in allowed_openai_params:
                allowed_openai_params.append("response_format")

    def _compute_cost_usd(self, response: Any, model: str | None) -> float | None:
        """Compute call cost in USD via the litellm price table.

        Falls back to None when the provider is not mapped (local ONNX,
        claude-code CLI, etc.) rather than failing the request.

        Args:
            response: Raw LLM response object.
            model: Fully-qualified model name used for the call.

        Returns:
            float | None: Cost in USD, or None when unavailable.
        """
        try:
            import litellm

            cost = litellm.completion_cost(completion_response=response, model=model)
            return float(cost) if cost else None
        except Exception:
            return None

    def _coerce_timeout_seconds(self, params: dict[str, Any]) -> float:
        """Coerce ``params['timeout']`` to a float, falling back to the config
        default when it is missing or non-numeric."""
        try:
            return float(params.get("timeout", self.config.timeout))
        except (TypeError, ValueError):
            return float(self.config.timeout)

    @intercept_completion_io
    def _completion_with_hard_timeout(
        self, params: dict[str, Any], hard_timeout: float
    ) -> Any:
        """Run ``litellm.completion`` with a client-side wall-clock bound.

        Some providers can exceed LiteLLM's ``timeout`` kwarg. Run the blocking
        call in a child process so the caller can fail, release locks, and
        terminate the in-flight provider request instead of waiting indefinitely.

        ``hard_timeout`` is the wall-clock kill bound for the whole subprocess.
        This call dispatches exactly ONE rung (``fallbacks`` is never passed to
        LiteLLM — the reflexio-owned walk advances between rungs itself), so the
        caller sizes ``hard_timeout`` to a single attempt on one rung, not the
        whole ladder. A hung primary is killed at its own bound and the walk
        then starts the next rung fresh — preserving the timeout-regression
        property (a hung primary must not block the fallback) per rung.
        """
        from reflexio.server import search_runtime

        reject_removed_env(os.environ, {"REFLEXIO_LLM_HARD_TIMEOUT_GRACE_SECONDS": ""})
        started = time.monotonic()
        hard_timeout = remaining_call_time(hard_timeout)
        search_scope = search_runtime.current()
        if search_scope is not None:
            hard_timeout = search_runtime.remaining(hard_timeout)
            params = {
                **params,
                "timeout": search_runtime.remaining(
                    self._coerce_timeout_seconds(params)
                ),
            }
        deadline = started + hard_timeout
        if search_scope is not None and search_scope.deadline is not None:
            deadline = min(deadline, search_scope.deadline)
        caller_deadline = model_call_deadline.get()
        if caller_deadline is not None:
            deadline = min(deadline, caller_deadline)
        if time.monotonic() >= deadline:
            raise LLMHardTimeoutError("LLM request deadline expired before dispatch")

        return self._run_completion(params, deadline)

    def _log_token_usage(self, params: dict[str, Any], response: Any) -> None:
        """Log token usage with cache statistics and cost from an LLM response.

        Args:
            params: Request parameters (for model name)
            response: LLM response object
        """
        usage = getattr(response, "usage", None)
        if not usage:
            return

        cache_info = ""
        details = getattr(usage, "prompt_tokens_details", None)
        if details:
            cached = getattr(details, "cached_tokens", 0)
            if cached:
                cache_info = f", cached: {cached}"
        cache_creation = getattr(usage, "cache_creation_input_tokens", None)
        cache_read = getattr(usage, "cache_read_input_tokens", None)
        if cache_creation or cache_read:
            cache_info = (
                f", cache_write: {cache_creation or 0}, cache_read: {cache_read or 0}"
            )
        # A sub-bucket of the output count, logged and recorded only when the
        # provider reports it: it tells an output-limit cut-off spent on hidden
        # reasoning from one spent on the answer.
        reasoning = reported_reasoning_tokens(usage)
        reasoning_info = f", reasoning: {reasoning}" if reasoning is not None else ""
        recordable_reasoning = recordable_reasoning_tokens(usage)

        # Accumulate into the run-scoped total, if a run installed one. This is
        # the single chokepoint: `_completion_with_hard_timeout` is the only
        # wrapper around `litellm.completion` in this module and has exactly one
        # call site, three lines above the call to this method. Accumulating here
        # rather than at 19 call sites means every future stage is counted by
        # construction. `.get()` returns None outside a generation run (and in a
        # worker whose context was not copied), where contributing nothing is the
        # correct answer.
        capture = run_token_capture.get()
        if capture is not None:
            capture.observe(
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                # Two providers report the same quantity in two places. Anthropic
                # puts cache reads at the top level; OpenAI nests them under
                # `prompt_tokens_details.cached_tokens` -- which this method
                # already reads, ten lines up, for the log line. Passing only the
                # top-level value recorded 0 for every OpenAI call while the log
                # beside it printed the real count.
                #
                # SELECT, never sum: they are the same tokens, and both are
                # sub-buckets of `prompt_tokens`, so adding would double-count
                # the most expensive half of the bill.
                cache_read_input_tokens=(
                    cache_read
                    if cache_read is not None
                    else getattr(details, "cached_tokens", None)
                ),
                cache_write_input_tokens=cache_creation,
                reasoning_tokens=recordable_reasoning,
            )

        observer = extraction_usage_observer.get()
        if observer is not None:
            observed = RunTokenTotals()
            observed.add(
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                cache_read_input_tokens=(
                    cache_read
                    if cache_read is not None
                    else getattr(details, "cached_tokens", None)
                ),
                cache_write_input_tokens=cache_creation,
                reasoning_tokens=recordable_reasoning,
            )
            choices = getattr(response, "choices", None)
            finish_reason = (
                getattr(choices[0], "finish_reason", None)
                if isinstance(choices, list) and choices
                else None
            )
            try:
                observer(
                    self._build_model_provenance(response),
                    observed,
                    finish_reason=finish_reason,
                )
            except ProviderRequestGuardError:
                raise
            except Exception as exc:
                raise ProviderRequestGuardError(
                    "Durable extraction usage checkpoint failed"
                ) from exc

        cost = self._compute_cost_usd(response, params.get("model"))
        cost_suffix = f", cost: ${cost:.6f}" if cost is not None else ""

        self.logger.info(
            "Token usage - model: %s, input: %s, output: %s, total: %s%s%s%s",
            params.get("model"),
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            reasoning_info,
            cache_info,
            cost_suffix,
        )

    def _build_model_provenance(self, response: Any) -> ModelProvenance:
        """Build attribution only from metadata observed on the response.

        Model name is taken only from fields that represent the served completion,
        not request-side LiteLLM routing metadata. ``_hidden_params["model"]`` is
        intentionally ignored: LiteLLM often echoes the requested model there, which
        would record a configured route as if it had been observed.

        Native CLI routes construct ``ModelResponse.model`` from the requested
        route. Observed model is only an independently established bridge stamp
        ``reflexio_served_model`` — never ``response.model``, which would launder
        the requested route as observed when the CLI does not report a served model.
        """
        hidden = _response_hidden_params(response)
        route_provider = _nonempty_string(hidden.get("reflexio_provider"))
        served_provider = _nonempty_string(hidden.get("reflexio_served_provider"))
        stamped_served = _nonempty_string(hidden.get("reflexio_served_model"))

        if route_provider in {"local-cli", "openclaw"}:
            provider = served_provider
            model_name = stamped_served
        else:
            # Prefer an explicit bridge stamp, then the provider response body field.
            # Do not fall back to request-side hidden model / model_id keys.
            model_name = stamped_served or _nonempty_string(
                getattr(response, "model", None)
            )
            provider = (
                served_provider
                or _nonempty_string(hidden.get("custom_llm_provider"))
                or _nonempty_string(hidden.get("llm_provider"))
                or _nonempty_string(hidden.get("provider"))
            )

        return ModelProvenance(
            model_name=model_name,
            provider=provider,
        )

    def _emit_fallback_signal(
        self, primary_model: str, served_model: str, *, reason: str
    ) -> None:
        """Record that a fallback rung served the request (authoritative, loop-driven).

        The reflexio-owned walk knows exactly which rung served the call, so no
        response-model diffing is needed. Keeps the wire format —
        ``event=llm_fallback_used`` plus the ``llm.fallback_used`` /
        ``llm.primary_model`` / ``llm.fallback_model`` error-reporting tags — so
        dashboards and alerts keep working; adds ``llm.fallback_reason`` so alerting can page
        on a broken-but-reachable primary (``parse_exhausted``) differently from an
        outage (``transport_error`` / ``cap_saturated``).

        Args:
            primary_model: The originally requested primary model (ladder head).
            served_model: The fallback rung that actually served the request.
            reason: Why the ladder advanced past the primary (see ``_rung_reason``).
        """
        record_health("llm.fallback", reason=reason)
        self.logger.info(
            "event=llm_fallback_used primary_model=%s served_model=%s reason=%s",
            primary_model,
            served_model,
            reason,
        )
        set_error_tags(
            **{
                "llm.fallback_used": "true",
                "llm.primary_model": primary_model,
                "llm.fallback_model": served_model,
                "llm.fallback_reason": reason,
            }
        )

    def _make_request(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> CompletionResult[str | BaseModel | ToolCallingChatResponse]:
        """Measure the complete fallback walk, not individual provider rungs."""
        caller_reports_repair_failure = kwargs.pop(
            "caller_reports_repair_failure", False
        )
        started = time.monotonic()
        outcome = "success"
        try:
            return self._make_request_inner(messages, **kwargs)
        except ProviderRequestGuardError:
            outcome = "cancelled"
            raise
        except LiteLLMClientError as error:
            # ``llm.failures`` counts failures a person may need to act on. A
            # provider outage is retried by its caller and reported once, when
            # sustained, by the provider circuit.
            if isinstance(classify_llm_failure(error), OutageWait | Transient):
                outcome = "provider_unavailable"
            else:
                outcome = "failure"
                if not (
                    caller_reports_repair_failure
                    and isinstance(error, StructuredOutputRepairError)
                ):
                    record_terminal_llm_failure()
            raise
        except BaseException:
            outcome = "aborted"
            raise
        finally:
            record_health("llm.requests", outcome=outcome)
            record_health(
                "llm.duration",
                time.monotonic() - started,
                kind="distribution",
                unit="second",
                outcome=outcome,
            )

    def _make_request_inner(  # noqa: C901
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> CompletionResult[str | BaseModel | ToolCallingChatResponse]:
        """
        Make a request to the LLM via a reflexio-owned per-rung fallback walk.

        Fallback is NOT delegated to ``litellm.completion`` — the ``fallbacks``
        kwarg is never passed. Instead the client walks ``[primary, *fallbacks]``
        one rung at a time (``_resolve_ladder``), rebuilding transport params per
        rung so each provider gets its own structured-output strategy, api_base,
        and a per-single-attempt hard timeout. ``num_retries`` is forced to 0 on
        every rung: same-model retry of a *hung* primary is what made the fallback
        unreachable and produced 490-second requests. Each rung is
        entered at most once per logical request; within a rung the primary keeps
        exactly one same-model parse-retry (plain path) or one same-model
        corrective repair turn (validator path). A rung reached via the repair
        path receives the ORIGINAL prompt, never the prior rung's repair
        conversation.

        Args:
            messages: List of messages to send.
            **kwargs: Additional parameters (response_format, max_retries,
                fallback_models, tools, etc.).

        Returns:
            Response content as string, BaseModel instance, or
            ToolCallingChatResponse when the request was in tool-calling mode.

        Raises:
            LiteLLMClientError: If every rung of the ladder fails.
            StructuredOutputRepairError: If the final rung's validator/repair
                budget is exhausted (typed so callers can keep the latest parse).
        """
        reject_removed_env(os.environ, {"REFLEXIO_LLM_HARD_TIMEOUT_GRACE_SECONDS": ""})
        structured_output_validator: StructuredOutputValidator | None = kwargs.pop(
            "structured_output_validator", None
        )
        provider_request_guard: ProviderRequestGuard | None = kwargs.pop(
            "provider_request_guard", None
        )
        provider_response_guard: ProviderResponseGuard = (
            kwargs.pop("provider_response_guard", None) or _admit_any_response
        )
        redact_provider_errors = kwargs.pop("redact_provider_errors", False)
        if redact_provider_errors and (
            kwargs.get("parse_structured_output") is not False
            or kwargs.get("tools") is not None
            or kwargs.get("client") is not None
        ):
            raise ValueError("Private requests require plain responses and native IO")
        if redact_provider_errors:
            require_private_provider_rules()
            require_no_completion_io_hook()
        original_kwargs = dict(kwargs)

        def _finish(
            attempt: _StructuredAttempt,
            *,
            thinking_disabled: bool = False,
        ) -> CompletionResult[str | BaseModel | ToolCallingChatResponse]:
            search_runtime.checkpoint()
            if time.monotonic() >= walk_deadline:
                raise LadderBudgetExhaustedError(
                    "LLM deadline expired before accepting the completed output"
                )
            assert attempt.provenance is not None  # noqa: S101
            return CompletionResult(
                attempt.value,
                attempt.provenance,
                usage=attempt.usage,
                thinking_disabled=thinking_disabled,
                finish_reason=attempt.finish_reason,
                has_tool_calls=attempt.has_tool_calls,
            )

        if structured_output_validator is not None and (
            original_kwargs.get("response_format") is None
            or not original_kwargs.get("parse_structured_output", True)
        ):
            raise ValueError(
                "structured_output_validator requires response_format and "
                "parse_structured_output=True"
            )

        # One deadline for the whole walk, shared by every turn below. Set when
        # the walk starts; `_prepare_turn` reads it at call time.
        walk_deadline = time.monotonic() + _LADDER_WALL_CLOCK_BUDGET_SECONDS
        walk_bound = f"{_LADDER_WALL_CLOCK_BUDGET_SECONDS:.0f}s"
        # A caller with its own cutoff (the generation service's per-extractor
        # timeout, `call_deadline.model_deadline`) shortens the walk, so the walk
        # stops itself -- no new rung or repair turn, and a running turn's kill
        # bound clamped -- before that caller abandons it mid-call.
        caller_deadline = model_call_deadline.get()
        if caller_deadline is not None and caller_deadline < walk_deadline:
            walk_deadline = caller_deadline
            walk_bound = "caller deadline"

        def _clamp_to_walk(
            turn_params: dict[str, Any], hard_timeout: float
        ) -> tuple[dict[str, Any], float]:
            """Re-size a prepared turn to what the walk has left, at dispatch time."""
            remaining = walk_deadline - time.monotonic()
            if remaining <= 0:
                raise LadderBudgetExhaustedError(
                    f"LLM ladder budget exhausted ({walk_bound}) "
                    f"while waiting to dispatch {turn_params.get('model')}"
                )
            if hard_timeout <= remaining:
                return turn_params, hard_timeout
            clamped = {
                **turn_params,
                "timeout": min(
                    self._coerce_timeout_seconds(turn_params),
                    remaining,
                ),
            }
            return clamped, remaining

        def _prepare_turn(
            turn_messages: list[dict[str, Any]], turn_kwargs: dict[str, Any]
        ) -> tuple[dict[str, Any], Any, bool, float]:
            """Build single-rung completion params (never any ``fallbacks``).

            ``num_retries`` is forced to 0 and the hard (wall-clock) timeout is
            sized to a SINGLE attempt on this rung — the
            walk, not litellm, owns advancing to the next rung.

            Every mutable value is DETACHED from the caller's objects before
            it is built into ``params``: litellm's transports mutate request
            state in place (see ``_detach_request_state``), and this walk
            re-reads the caller's kwargs on the next rung and on the
            corrective retry. ``dict(turn_kwargs)`` alone was not enough — it
            copies the top level and leaves ``extra_headers`` shared.
            """
            (
                params,
                response_format,
                parse_structured_output,
                _max_retries,
                _fallbacks,
            ) = self._build_completion_params(
                _detach_request_state(turn_messages),
                **_detach_request_state(dict(turn_kwargs)),
            )
            params["num_retries"] = 0
            if redact_provider_errors:
                # Strip per-request hooks before the worker arguments are
                # serialized. The child clears inherited global hooks.
                for name in (
                    "callbacks",
                    "input_callback",
                    "success_callback",
                    "failure_callback",
                    "logger_fn",
                    "litellm_logging_obj",
                ):
                    params.pop(name, None)
                params["no-log"] = True
                params["reflexio_private_provider_io"] = True
            params.pop("fallbacks", None)  # owned walk: never delegate to litellm
            per_attempt = self._coerce_timeout_seconds(params)
            remaining = walk_deadline - time.monotonic()
            if remaining <= 0:
                # LiteLLMClientError propagates out of the rung to the walker,
                # which treats it as that rung's final failure.
                raise LadderBudgetExhaustedError(
                    f"LLM ladder budget exhausted ({walk_bound}): "
                    f"{remaining:.1f}s left, not attempting {params.get('model')}"
                )
            hard_timeout = min(per_attempt, remaining)
            params["timeout"] = hard_timeout
            return params, response_format, parse_structured_output, hard_timeout

        def _is_refusal(response: Any, message: Any) -> bool:
            refusal = getattr(message, "refusal", None)
            if isinstance(refusal, str) and refusal.strip():
                return True
            choice = response.choices[0]  # type: ignore[reportAttributeAccessIssue]
            stop_reason = (
                getattr(message, "stop_reason", None)
                or getattr(choice, "stop_reason", None)
                or getattr(response, "stop_reason", None)
            )
            # LiteLLM normalizes Anthropic's refusal stop reason to the
            # OpenAI-compatible content_filter finish reason. Snapshots retain
            # finish_reason even when provider-specific stop_reason is absent.
            return stop_reason == "refusal" or getattr(
                choice, "finish_reason", None
            ) in ("refusal", "content_filter")

        def _call_and_parse_once(
            turn_params: dict[str, Any],
            turn_response_format: Any,
            turn_parse_structured_output: bool,
            turn_hard_timeout: float,
            *,
            detect_refusal: bool,
        ) -> _StructuredAttempt:
            # Refused before any slot wait or log line: an open breaker sends
            # nothing, and the walk treats the refusal as this rung's failure.
            circuit_call = provider_circuit.admit(
                circuit_route(turn_params), model=str(turn_params.get("model"))
            )
            request_start = time.perf_counter()
            # What the provider was actually given once every deadline (walk,
            # caller, search scope) applied; set at dispatch.
            dispatch_allowance: float | None = None
            # The durable extraction attempt reserved for this dispatch, if any.
            reserved_attempt_id: str | None = None
            self.logger.info(
                "event=llm_request_start model=%s timeout=%s has_response_format=%s num_retries=0 hard_timeout=%.3f",
                turn_params.get("model"),
                turn_params.get("timeout"),
                turn_response_format is not None,
                turn_hard_timeout,
            )
            try:
                # The slot wait is bounded by what the walk has left, and the
                # turn is re-clamped once the slot is held: a saturated
                # provider can hold a turn here long after `_prepare_turn`
                # sized it, and dispatching with the stale remainder would
                # overrun the budget by the length of the wait.
                slot_budget = walk_deadline - time.monotonic()
                with provider_slot(
                    turn_params["model"], max_wait=max(0.0, slot_budget)
                ):
                    turn_params, turn_hard_timeout = _clamp_to_walk(
                        turn_params, turn_hard_timeout
                    )
                    turn_deadline = min(
                        walk_deadline, time.monotonic() + turn_hard_timeout
                    )
                    scope = search_runtime.current()
                    if scope is not None and scope.deadline is not None:
                        turn_deadline = min(turn_deadline, scope.deadline)
                    dispatch_allowance = min(
                        self._coerce_timeout_seconds(turn_params),
                        turn_deadline - time.monotonic(),
                    )

                    def check_turn_deadline() -> None:
                        search_runtime.checkpoint()
                        if time.monotonic() >= turn_deadline:
                            raise LLMHardTimeoutError(
                                "LLM completion exceeded its attempt deadline"
                            )

                    check_model_input_budget(turn_params)
                    from reflexio.server.llm.compute_admission import (
                        check_learning_compute,
                    )

                    check_learning_compute()
                    unreserved = extraction_request_identity.get()
                    if provider_request_guard is not None:
                        provider_request_guard(
                            turn_params,
                            turn_hard_timeout,
                            tuple(ladder),
                            turn_parse_structured_output,
                        )
                    scoped_guard = extraction_provider_guard.get()
                    if (
                        scoped_guard is not None
                        and scoped_guard is not provider_request_guard
                    ):
                        scoped_guard(
                            turn_params,
                            turn_hard_timeout,
                            tuple(ladder),
                            turn_parse_structured_output,
                        )
                    reserved_attempt_id = _reserved_attempt_id(unreserved)
                    check_turn_deadline()
                    from reflexio.server.llm.compute_admission import (
                        admit_external_compute,
                        record_compute_result,
                    )

                    admit_external_compute()
                    response = self._completion_with_hard_timeout(
                        turn_params, turn_deadline - time.monotonic()
                    )
                    # The provider answered; what the answer holds is not a
                    # question of availability.
                    circuit_call.succeeded()
                    record_compute_result()
                # BEFORE any read of the response body. This call is what
                # accumulates the run-scoped provider total, and everything
                # below it can raise: `response.choices[0]` on an empty or
                # malformed `choices` throws, `_make_request` catches it as a
                # `LiteLLMClientError` and may advance to the next fallback rung
                # -- whose usage IS captured. The run then bills the fallback's
                # tokens while the provider charged for both.
                #
                # Nothing here needs the parsed body: `_log_token_usage` reads
                # only `response.usage`, and returns early when it is absent.
                self._log_token_usage(turn_params, response)
                provenance = self._build_model_provenance(response)
                # Every physical response, before it is parsed and before the
                # deadline check: a response the caller refuses must not be
                # able to trigger a re-issue, a corrective turn, or (arriving
                # late) a fallback rung whose answer would then be accepted.
                provider_response_guard(provenance)
                check_turn_deadline()
                message = response.choices[0].message  # type: ignore[reportAttributeAccessIssue]
                content = message.content
                finish_reason = response.choices[0].finish_reason  # type: ignore[reportAttributeAccessIssue]
                if redact_provider_errors:
                    finish_reason = _response_hidden_params(response).get(
                        "reflexio_provider_finish_reason"
                    )
                self.logger.info(
                    "event=llm_request_end model=%s timeout=%s has_response_format=%s elapsed_seconds=%.3f success=%s",
                    turn_params.get("model"),
                    turn_params.get("timeout"),
                    turn_response_format is not None,
                    time.perf_counter() - request_start,
                    True,
                )

                if detect_refusal and _is_refusal(response, message):
                    raise StructuredOutputRepairError(
                        "Structured output repair stopped on provider refusal",
                        failure_kind="refusal",
                        finish_reason=finish_reason,
                        model=str(turn_params.get("model")),
                        raw_content=content if isinstance(content, str) else None,
                    )

                if "tools" in turn_params:
                    raw_usage = getattr(response, "usage", None)
                    call_cost = self._compute_cost_usd(
                        response, turn_params.get("model")
                    )
                    tool_calls = getattr(message, "tool_calls", None)
                    parsed_output: BaseModel | None = None
                    if turn_response_format is not None and not tool_calls:
                        try:
                            parsed = self._maybe_parse_structured_output(
                                content,  # type: ignore[reportArgumentType]
                                turn_response_format,
                                turn_parse_structured_output,
                            )
                        except StructuredOutputParseError as exc:
                            _stamp_parse_failure(
                                exc,
                                content=content,
                                finish_reason=finish_reason,
                                provenance=provenance,
                                response=response,
                                turn_params=turn_params,
                            )
                            raise
                        if isinstance(parsed, BaseModel):
                            parsed_output = parsed
                    value = ToolCallingChatResponse(
                        content=content,
                        tool_calls=tool_calls,
                        finish_reason=finish_reason,
                        usage=raw_usage,
                        cost_usd=call_cost,
                        parsed_output=parsed_output,
                        **completion_metadata(message, response),
                    )
                    check_turn_deadline()
                    return _StructuredAttempt(
                        value=value,
                        raw_content=content if isinstance(content, str) else None,
                        parsed_output=parsed_output,
                        finish_reason=finish_reason,
                        model=str(turn_params.get("model")),
                        provenance=provenance,
                        usage=getattr(response, "usage", None),
                        has_tool_calls=bool(tool_calls),
                    )

                try:
                    value = self._maybe_parse_structured_output(
                        content,  # type: ignore[reportArgumentType]
                        turn_response_format,
                        turn_parse_structured_output,
                    )
                except StructuredOutputParseError as exc:
                    _stamp_parse_failure(
                        exc,
                        content=content,
                        finish_reason=finish_reason,
                        provenance=provenance,
                        response=response,
                        turn_params=turn_params,
                    )
                    raise
                check_turn_deadline()
                return _StructuredAttempt(
                    value=value,
                    raw_content=content if isinstance(content, str) else None,
                    parsed_output=value if isinstance(value, BaseModel) else None,
                    finish_reason=finish_reason,
                    model=str(turn_params.get("model")),
                    provenance=provenance,
                    usage=getattr(response, "usage", None),
                    has_tool_calls=bool(getattr(message, "tool_calls", None)),
                )
            except (
                ProviderRequestGuardError,
                search_runtime.SearchDeadlineError,
                LadderBudgetExhaustedError,
            ):
                raise
            except (
                StructuredOutputParseError,
                StructuredOutputRepairError,
                ProviderCapSaturatedError,
            ) as e:
                # Advance-worthy rung failures owned by the walk: parse/repair
                # exhaustion and a saturated fail-closed provider cap must reach
                # the walker UNWRAPPED so it can classify the reason and advance.
                # Saturation means calls to this provider are backing up: the
                # same availability evidence as a failed call.
                if isinstance(e, ProviderCapSaturatedError):
                    circuit_call.failed()
                    e.circuit_route = circuit_call.route
                raise
            except Exception as e:
                exhausted = str(turn_params.get("model", "")).lower().startswith(
                    "minimax/"
                ) and quota_exhausted(e)
                # Breaker evidence must not depend on the breaker's own state.
                verdict = classify_llm_failure(e, consult_breaker=False)
                # A saturated cap (OutageWait) is fed by its own handler above.
                provider_failed = isinstance(verdict, Transient)
                transient = exhausted or provider_failed
                allowance = (
                    dispatch_allowance
                    if dispatch_allowance is not None
                    else self._coerce_timeout_seconds(turn_params)
                )
                if transient and not (
                    isinstance(verdict, Transient)
                    and verdict.timed_out
                    and allowance < _OUTAGE_EVIDENCE_MIN_TIMEOUT_SECONDS
                ):
                    circuit_call.failed(quota_exhausted=exhausted)
                status = _upstream_http_status(e)
                if transient:
                    # This is a physical attempt, not the logical operation's
                    # outcome: another credential/rung or the caller may recover.
                    # Provider exception text can contain credentials/content and
                    # makes a handled WARNING look like an exception alarm.
                    self.logger.warning(
                        "event=llm_request_end model=%s elapsed_seconds=%.3f success=False "
                        "error_type=%s reason=%s upstream_status_code=%s",
                        turn_params.get("model"),
                        time.perf_counter() - request_start,
                        type(e).__name__,
                        "quota_exhausted" if exhausted else "transient_provider_error",
                        status,
                    )
                else:
                    self.logger.error(
                        "event=llm_request_end model=%s elapsed_seconds=%.3f success=False error_type=%s error=%s",
                        turn_params.get("model"),
                        time.perf_counter() - request_start,
                        type(e).__name__,
                        "redacted" if redact_provider_errors else e,
                    )
                failure = (
                    _private_provider_failure(e, verdict)
                    if redact_provider_errors
                    else LiteLLMClientError(f"API call failed: {e}")
                )
                # Which breaker decides whether durable work is charged for it.
                failure.circuit_route = circuit_call.route
                failure.quota_exhausted = exhausted
                if not redact_provider_errors:
                    failure.__cause__ = e  # classify before it is raised
                    _report_reserved_failure(reserved_attempt_id, failure)
                    raise failure from e
            finally:
                circuit_call.close()
            _report_reserved_failure(reserved_attempt_id, failure)
            raise failure from None

        def _call_and_parse(
            turn_params: dict[str, Any],
            turn_response_format: Any,
            turn_parse_structured_output: bool,
            turn_hard_timeout: float,
            *,
            detect_refusal: bool,
        ) -> _StructuredAttempt:
            credentials = backup_credentials(turn_params)
            if credentials is not None:
                # Materialize the implicit environment key so circuit identity
                # cannot conflate it with the backup or another credential.
                turn_params = {**turn_params, "api_key": credentials[0]}
            try:
                return _call_and_parse_once(
                    turn_params,
                    turn_response_format,
                    turn_parse_structured_output,
                    turn_hard_timeout,
                    detect_refusal=detect_refusal,
                )
            except LiteLLMClientError as exc:
                if credentials is None or not getattr(exc, "quota_exhausted", False):
                    raise
            # Exactly one credential retry, with the same model, prompt, guards
            # and shared caller/walk deadline. Both routes keep their own breaker.
            self.logger.info(
                "event=llm_credential_fallback model=%s credential_slot=backup reason=quota_exhausted",
                turn_params.get("model"),
            )
            return _call_and_parse_once(
                {**turn_params, "api_key": credentials[1]},
                turn_response_format,
                turn_parse_structured_output,
                turn_hard_timeout,
                detect_refusal=detect_refusal,
            )

        def _echo_content(
            raw_content: str | None,
            finish_reason: str | None,
            turn_params: dict[str, Any],
        ) -> str:
            if finish_reason == "length":
                token_limit = turn_params.get("max_tokens")
                if raw_content is None or not raw_content.strip():
                    # Reasoning exhausted: the budget went to hidden reasoning
                    # and no answer was written, so "truncated" would misstate
                    # it as a partial answer.
                    limit = (
                        f"the {token_limit}-token output limit"
                        if token_limit
                        else "the model output limit"
                    )
                    return (
                        f"(empty response: {limit} was reached before any "
                        "answer was written)"
                    )
                if token_limit:
                    return f"(output truncated at {token_limit} tokens)"
                return "(output truncated at the model output limit)"
            if raw_content is None or not raw_content.strip():
                return "(empty response)"
            if len(raw_content) <= _MAX_REPAIR_ECHO_CHARS:
                return raw_content
            half = _MAX_REPAIR_ECHO_CHARS // 2
            omitted = len(raw_content) - (half * 2)
            return (
                raw_content[:half]
                + f"\n...(omitted {omitted} characters from previous response)...\n"
                + raw_content[-half:]
            )

        def _repair_messages(
            base_messages: list[dict[str, Any]],
            *,
            raw_content: str | None,
            finish_reason: str | None,
            turn_params: dict[str, Any],
            schema_name: str,
            errors: Sequence[str],
        ) -> list[dict[str, Any]]:
            return [
                *base_messages,
                {
                    "role": "assistant",
                    "content": _echo_content(raw_content, finish_reason, turn_params),
                },
                {
                    "role": "user",
                    "content": _validation_repair_correction(schema_name, errors),
                },
            ]

        def _validate_attempt(
            attempt: _StructuredAttempt,
        ) -> tuple[bool, tuple[str, ...], str]:
            if (
                isinstance(attempt.value, ToolCallingChatResponse)
                and attempt.value.tool_calls
            ):
                return True, (), "semantic"
            parsed = attempt.parsed_output
            if parsed is None and isinstance(attempt.value, BaseModel):
                parsed = attempt.value
            if parsed is None:
                return False, ("Response was empty or did not parse.",), "parse"
            if structured_output_validator is None:
                raise RuntimeError("structured_output_validator is not configured")
            errors = tuple(structured_output_validator(parsed))
            if errors:
                return False, errors, "semantic"
            return True, (), "semantic"

        def _repair_error(
            *,
            failure_kind: str,
            attempt: _StructuredAttempt | None,
            errors: Sequence[str],
            model: str,
            first_parsed_provenance: ModelProvenance | None = None,
            parsed_output_finish_reason: str | None = None,
        ) -> StructuredOutputRepairError:
            return StructuredOutputRepairError(
                "Structured output repair exhausted",
                # Empty and reasoning-exhausted bodies are parse failures to
                # callers; the finer kind lives on the log lines only.
                failure_kind=(
                    "parse"
                    if failure_kind in ("parse", "empty", "reasoning_exhausted")
                    else "semantic"
                ),
                model=model,
                raw_content=attempt.raw_content if attempt else None,
                parsed_output=attempt.parsed_output if attempt else None,
                finish_reason=attempt.finish_reason if attempt else None,
                parsed_output_finish_reason=parsed_output_finish_reason,
                validation_errors=tuple(errors),
                first_parsed_provenance=first_parsed_provenance,
            )

        def _corrective_kwargs(rung_kwargs: dict[str, Any]) -> dict[str, Any]:
            """Re-key a corrective retry so a provider cannot replay attempt 1.

            Only the idempotency header moves. Everything else -- model,
            sampling, timeout, response format -- is left exactly as the first
            attempt sent it, because the request being corrected is still the
            same question.

            ``headers`` is the CALLER's dict and is spread verbatim, so it must
            hold only what the caller asked for. That is guaranteed by
            ``_prepare_turn`` detaching request state before the transport ever
            sees it (``_detach_request_state``); without that, attempt 1's
            provider-injected ``Authorization``/``Content-Type`` would be
            spread into the corrective retry as caller intent.
            """
            headers = rung_kwargs.get("extra_headers")
            if not isinstance(headers, dict):
                return rung_kwargs
            base_key = headers.get("Idempotency-Key")
            if not isinstance(base_key, str) or not base_key:
                return rung_kwargs
            return {
                **rung_kwargs,
                "extra_headers": {
                    **headers,
                    "Idempotency-Key": structured_output_repair_idempotency_key(
                        base_key
                    ),
                },
            }

        def _run_rung_plain(
            rung_messages: list[dict[str, Any]], rung_kwargs: dict[str, Any]
        ) -> CompletionResult[str | BaseModel | ToolCallingChatResponse]:
            """Serve one rung with no validator: initial call + one same-model retry.

            The retry is CORRECTIVE whenever the parse failure produced
            content-free validation errors: the rung's original messages plus a
            bounded turn naming the field paths and pydantic error tags that
            failed. A byte-identical retry at ``temperature=0`` would be two
            identical attempts at a schema the model has already misread -- the
            second could only fail the same way. When the failure names
            nothing (the deliberate "appears truncated" diagnostic, or an empty
            or whitespace-only body, whose ``validation_errors`` are empty), the
            retry is a byte-identical re-issue.

            Raises ``StructuredOutputParseError`` when both attempts return a
            malformed body (the walk catches it and advances), or
            ``LiteLLMClientError`` / ``ProviderCapSaturatedError`` on transport
            failure (likewise advance-worthy).
            """
            params, rf, parse_so, hard_timeout = _prepare_turn(
                rung_messages, rung_kwargs
            )
            schema_name = getattr(rf, "__name__", "structured output")
            if _known_reasoning_exhausted(params):
                retried = _retry_without_thinking(
                    rung_messages=rung_messages,
                    rung_kwargs=rung_kwargs,
                    params=params,
                    exc=None,
                    schema_name=schema_name,
                    validated=False,
                )
                if retried is not None:
                    return retried
            try:
                return _finish(
                    _call_and_parse(
                        params, rf, parse_so, hard_timeout, detect_refusal=False
                    )
                )
            except StructuredOutputParseError as exc:
                if exc.failure_kind == "reasoning_exhausted":
                    # The plain path's one retry, sent thinking-off: an
                    # identical re-issue at the same cap reasons the budget
                    # away again.
                    retried = _retry_without_thinking(
                        rung_messages=rung_messages,
                        rung_kwargs=rung_kwargs,
                        params=params,
                        exc=exc,
                        schema_name=schema_name,
                        validated=False,
                    )
                    if retried is not None:
                        return retried
                if not exc.validation_errors:
                    # Empty and truncated bodies carry no validation errors:
                    # nothing written can be corrected, so re-issue instead.
                    self.logger.warning(
                        "event=llm_parse_retry model=%s failure_kind=%s %s — "
                        "unusable structured output, re-issuing once on the "
                        "same model",
                        params.get("model"),
                        exc.failure_kind,
                        exc.log_fields(),
                    )
                    # REBUILD, never reuse ``params``. ``_prepare_turn`` detaches
                    # request state from the CALLER's objects, which protects the
                    # caller and every later rung -- but within this rung the one
                    # ``params`` dict has already crossed to the transport, and
                    # litellm's in-process route (``litellm.completion(**params)``)
                    # lets ``validate_environment`` write ``Authorization`` /
                    # ``Content-Type`` into ``params["extra_headers"]``. Passing
                    # the same object again sends those provider-injected headers
                    # as CALLER intent, which a ``provider_request_guard`` pinning
                    # the exact request correctly refuses -- killing the re-issue
                    # on the one branch (empty ``validation_errors``: the
                    # "appears truncated" diagnostic) that still needs it.
                    #
                    # The rebuilt turn is deliberately BYTE-IDENTICAL to attempt
                    # 1, idempotency key included. It is not re-keyed: nothing
                    # about the request has changed, and the qualified caller
                    # this path exists for pins ``extra_headers`` to the exact
                    # key it issued while budgeting a bounded number of
                    # IDENTICAL re-issues. Deriving a fresh key here would make
                    # the re-issue fail that pin -- trading a replay risk this
                    # branch does not carry (a truncated body is a transport
                    # /decoding outcome, not a decision the provider caches)
                    # for a guaranteed refusal.
                    (
                        reissue_params,
                        reissue_rf,
                        reissue_parse_so,
                        reissue_timeout,
                    ) = _prepare_turn(rung_messages, rung_kwargs)
                    return _finish(
                        _call_and_parse(
                            reissue_params,
                            reissue_rf,
                            reissue_parse_so,
                            reissue_timeout,
                            detect_refusal=False,
                        )
                    )
                # The errors go into the retry prompt verbatim, back to the
                # provider that produced them. This LOG line reaches external
                # telemetry via the logging bridge, and an ``extra_forbidden``
                # entry puts a MODEL-CHOSEN key in the pydantic ``loc`` -- so
                # here they pass through ``_log_safe_validation_errors``, which
                # bounds the count and keeps only location components the
                # schema itself declares (``loc`` is built from ``str(part)``
                # with no clamp of its own). The rendered field
                # paths are what make a rejected reply diagnosable at all: the
                # count alone says how many fields failed, never which.
                self.logger.warning(
                    "event=llm_parse_retry_corrective model=%s schema=%s "
                    "validation_error_count=%d failure_kind=%s %s errors=%s — "
                    "malformed structured output, retrying once on the same "
                    "model with the validation errors fed back",
                    params.get("model"),
                    schema_name,
                    len(exc.validation_errors),
                    exc.failure_kind,
                    exc.log_fields(),
                    _log_safe_validation_errors(
                        exc, original_kwargs.get("response_format")
                    ),
                )
                (
                    retry_params,
                    retry_rf,
                    retry_parse_so,
                    retry_timeout,
                ) = _prepare_turn(
                    [
                        *rung_messages,
                        *structured_output_correction_turn(
                            schema_name=schema_name, errors=exc.validation_errors
                        ),
                    ],
                    _corrective_kwargs(rung_kwargs),
                )
                return _finish(
                    _call_and_parse(
                        retry_params,
                        retry_rf,
                        retry_parse_so,
                        retry_timeout,
                        detect_refusal=False,
                    )
                )

        def _known_reasoning_exhausted(params: dict[str, Any]) -> bool:
            """Whether an earlier turn found ``params`` reasoning-exhausted.

            Only a scoped extraction keeps that durable journal; any other
            caller always sends its request as built.
            """
            journal = extraction_reasoning_exhaustion.get()
            return (
                journal is not None
                and reasoning_exhausted_retry_extra_body(params) is not None
                and journal.reasoning_exhausted(params)
            )

        def _retry_without_thinking(
            *,
            rung_messages: list[dict[str, Any]],
            rung_kwargs: dict[str, Any],
            params: dict[str, Any],
            exc: StructuredOutputParseError | None,
            schema_name: str,
            validated: bool = True,
        ) -> CompletionResult[str | BaseModel | ToolCallingChatResponse] | None:
            """Resend a reasoning-exhausted request ONCE with thinking disabled.

            Replaces the same-cap repair turn (or the plain path's identical
            re-issue) for this one failure kind: a body cut off by the output
            limit after hidden reasoning spent the budget (blank, or a barely
            started answer), and echoing it back at the same cap does not
            change that. Returns None when the route cannot disable thinking
            (``reasoning_exhausted_retry_extra_body``), so the caller keeps its
            existing retry. When the thinking-on request was sent in this rung
            (``exc`` given), the resend IS the rung's one extra turn: a valid
            answer returns, and any failure raises the rung's error with no
            further call -- ``_repair_error`` when ``validated``, the resend's
            own parse error on the plain path.

            ``exc`` is the first attempt's failure; it is first recorded in the
            scoped extraction's journal, durably, so a turn that ends before
            this resend is dispatched resumes with it. ``exc=None`` means the
            journal already holds that record and the thinking-on request is
            not sent again. The resend is then the rung's FIRST call, so a
            validated rung keeps its normal repair turn: a written answer
            (non-blank, ``finish_reason=stop``) that fails to parse or validate
            is echoed back with its errors once, still thinking-off. Either way
            a rung dispatches at most two requests, each through the same
            deadline and dispatch guards as any other turn.
            """
            retry_body = reasoning_exhausted_retry_extra_body(params)
            if retry_body is None:
                return None
            journal = extraction_reasoning_exhaustion.get()
            if exc is not None and journal is not None:
                journal.record_reasoning_exhausted()
            # Re-keyed: the resend is a different request, and a provider
            # honouring attempt 1's key could replay the empty answer.
            retry_params, retry_rf, retry_parse, retry_timeout = _prepare_turn(
                rung_messages,
                {**_corrective_kwargs(rung_kwargs), "extra_body": retry_body},
            )
            model = str(retry_params.get("model"))
            diagnostics = (
                f" first_attempt {exc.log_fields()}"
                if exc is not None
                else " first_attempt=skipped_recorded_exhaustion"
            )
            try:
                attempt = _call_and_parse(
                    retry_params,
                    retry_rf,
                    retry_parse,
                    retry_timeout,
                    detect_refusal=validated,
                )
            except StructuredOutputParseError as retry_exc:
                if not validated:
                    self.logger.warning(
                        "event=llm_reasoning_exhausted_retry model=%s schema=%s "
                        "thinking=disabled outcome=%s%s retry %s",
                        model,
                        schema_name,
                        retry_exc.failure_kind,
                        diagnostics,
                        retry_exc.log_fields(),
                    )
                    raise
                attempt, errors, failure_kind, retry_diagnostics = (
                    _thinking_off_parse_failure(retry_exc, model)
                )
                diagnostics += f" retry {retry_diagnostics}"
            except StructuredOutputRepairError as retry_exc:
                self.logger.warning(
                    "event=llm_reasoning_exhausted_retry model=%s schema=%s "
                    "thinking=disabled outcome=%s%s",
                    model,
                    schema_name,
                    retry_exc.failure_kind,
                    diagnostics,
                )
                raise
            except (LiteLLMClientError, ProviderCapSaturatedError) as retry_exc:
                self.logger.warning(
                    "event=llm_reasoning_exhausted_retry model=%s schema=%s "
                    "thinking=disabled outcome=transport_error error_type=%s%s",
                    model,
                    schema_name,
                    type(retry_exc).__name__,
                    diagnostics,
                )
                raise
            else:
                # The plain path has no validator: a body that parsed is valid.
                valid, errors, failure_kind = (
                    _validate_attempt(attempt) if validated else (True, (), "")
                )
                if valid:
                    # The resend recovered the answer: an expected path, not
                    # a fault. Failed resends below stay WARNING.
                    self.logger.info(
                        "event=llm_reasoning_exhausted_retry model=%s schema=%s "
                        "thinking=disabled outcome=succeeded%s",
                        model,
                        schema_name,
                        diagnostics,
                    )
                    return _finish(attempt, thinking_disabled=True)
                if failure_kind == "semantic":
                    diagnostics += " retry" + _semantic_error_diagnostics(errors)
            first_parsed_provenance = (
                attempt.provenance if attempt.parsed_output is not None else None
            )
            if (
                exc is None
                and failure_kind in ("parse", "semantic")
                and attempt.finish_reason == "stop"
                and attempt.raw_content is not None
                and attempt.raw_content.strip()
            ):
                return _repair_thinking_off(
                    rung_messages=rung_messages,
                    rung_kwargs=rung_kwargs,
                    retry_body=retry_body,
                    retry_params=retry_params,
                    attempt=attempt,
                    errors=errors,
                    failure_kind=failure_kind,
                    schema_name=schema_name,
                    diagnostics=diagnostics,
                    first_parsed_provenance=first_parsed_provenance,
                )
            self.logger.warning(
                "event=llm_reasoning_exhausted_retry model=%s schema=%s "
                "thinking=disabled outcome=%s%s",
                model,
                schema_name,
                failure_kind,
                diagnostics,
            )
            raise _repair_error(
                failure_kind=failure_kind,
                attempt=attempt,
                parsed_output_finish_reason=(
                    attempt.finish_reason if attempt.parsed_output is not None else None
                ),
                errors=errors,
                model=model,
                first_parsed_provenance=first_parsed_provenance,
            )

        def _thinking_off_parse_failure(
            parse_exc: StructuredOutputParseError, model: str
        ) -> tuple[_StructuredAttempt, tuple[str, ...], str, str]:
            """The attempt, repair errors, kind and log fields of an unparsed reply.

            The log fields are content-free: the response diagnostics plus the
            pydantic error locations and tags (``_log_safe_validation_errors``).
            """
            attempt = _StructuredAttempt(
                value="",
                raw_content=parse_exc.raw_content,
                parsed_output=None,
                finish_reason=parse_exc.finish_reason,
                model=model,
                provenance=getattr(parse_exc, "provenance", None),
            )
            log_fields = parse_exc.log_fields()
            if parse_exc.validation_errors:
                log_fields += " errors=" + _log_safe_validation_errors(
                    parse_exc, original_kwargs.get("response_format")
                )
            return (
                attempt,
                parse_exc.validation_errors or (str(parse_exc),),
                parse_exc.failure_kind,
                log_fields,
            )

        def _repair_thinking_off(
            *,
            rung_messages: list[dict[str, Any]],
            rung_kwargs: dict[str, Any],
            retry_body: dict[str, Any],
            retry_params: dict[str, Any],
            attempt: _StructuredAttempt,
            errors: tuple[str, ...],
            failure_kind: str,
            schema_name: str,
            diagnostics: str,
            first_parsed_provenance: ModelProvenance | None,
        ) -> CompletionResult[str | BaseModel | ToolCallingChatResponse]:
            """The validated rung's one repair turn after a thinking-off first call.

            The same repair ``_run_rung_validated`` sends after a failed first
            call: the rung's original prompt, the reply echoed back and the
            validator's errors. Thinking stays disabled (the journal recorded
            that this request exhausts its reasoning budget), and the request
            is re-keyed once more: the thinking-off call already used the
            corrective key, so reusing it would let a provider replay the reply
            being repaired. Returns the repaired answer; any failure raises the
            rung's ``_repair_error`` with no further call.
            """
            model = attempt.model
            try:
                repair_params, repair_rf, repair_parse, repair_timeout = _prepare_turn(
                    _repair_messages(
                        rung_messages,
                        raw_content=attempt.raw_content,
                        finish_reason=attempt.finish_reason,
                        turn_params=retry_params,
                        schema_name=schema_name,
                        errors=errors,
                    ),
                    {
                        **_corrective_kwargs(_corrective_kwargs(rung_kwargs)),
                        "extra_body": retry_body,
                    },
                )
            except LadderBudgetExhaustedError as budget_exc:
                budget_exc.first_parsed_provenance = first_parsed_provenance
                raise
            # INFO, like the regular path's repair: most repairs recover.
            self.logger.info(
                "event=llm_structured_repair_attempted model=%s repair_target_model=%s "
                "schema=%s failure_kind=%s thinking=disabled%s",
                model,
                repair_params.get("model"),
                schema_name,
                failure_kind,
                diagnostics,
            )
            latest_parsed_output = attempt.parsed_output
            latest_parsed_finish_reason = (
                attempt.finish_reason if latest_parsed_output is not None else None
            )
            try:
                repair_attempt = _call_and_parse(
                    repair_params,
                    repair_rf,
                    repair_parse,
                    repair_timeout,
                    detect_refusal=True,
                )
            except StructuredOutputParseError as repair_exc:
                repair_attempt, errors, failure_kind, repair_fields = (
                    _thinking_off_parse_failure(
                        repair_exc, str(repair_params.get("model"))
                    )
                )
                repair_diagnostics = f" {repair_fields}"
            except StructuredOutputRepairError as repair_exc:
                # A refusal is a LiteLLMClientError too: keep the first parsed
                # reply's attribution, as the regular repair path does.
                repair_exc.first_parsed_provenance = first_parsed_provenance
                self.logger.warning(
                    "event=llm_reasoning_exhausted_retry model=%s schema=%s "
                    "thinking=disabled outcome=%s repair=refused%s",
                    model,
                    schema_name,
                    repair_exc.failure_kind,
                    diagnostics,
                )
                raise
            except (LiteLLMClientError, ProviderCapSaturatedError) as repair_exc:
                repair_exc.first_parsed_provenance = first_parsed_provenance
                self.logger.warning(
                    "event=llm_reasoning_exhausted_retry model=%s schema=%s "
                    "thinking=disabled outcome=transport_error repair=failed "
                    "error_type=%s%s",
                    model,
                    schema_name,
                    type(repair_exc).__name__,
                    diagnostics,
                )
                raise
            else:
                valid, errors, failure_kind = _validate_attempt(repair_attempt)
                if valid:
                    self.logger.info(
                        "event=llm_structured_repair_succeeded model=%s "
                        "repair_target_model=%s schema=%s thinking=disabled",
                        model,
                        repair_params.get("model"),
                        schema_name,
                    )
                    return _finish(repair_attempt, thinking_disabled=True)
                repair_diagnostics = (
                    _semantic_error_diagnostics(errors)
                    if failure_kind == "semantic"
                    else ""
                )
                if (
                    repair_attempt.parsed_output is not None
                    and first_parsed_provenance is None
                ):
                    first_parsed_provenance = repair_attempt.provenance
            # Within-rung roll-forward, as on the regular repair path.
            parsed_output_finish_reason = (
                repair_attempt.finish_reason
                if repair_attempt.parsed_output is not None
                else latest_parsed_finish_reason
            )
            repair_attempt.parsed_output = (
                repair_attempt.parsed_output or latest_parsed_output
            )
            self.logger.warning(
                "event=llm_reasoning_exhausted_retry model=%s schema=%s "
                "thinking=disabled outcome=%s repair=failed%s%s",
                model,
                schema_name,
                failure_kind,
                diagnostics,
                f" repair{repair_diagnostics}" if repair_diagnostics else "",
            )
            raise _repair_error(
                failure_kind=failure_kind,
                attempt=repair_attempt,
                parsed_output_finish_reason=parsed_output_finish_reason,
                errors=errors,
                model=repair_attempt.model,
                first_parsed_provenance=first_parsed_provenance,
            )

        def _run_rung_validated(
            rung_messages: list[dict[str, Any]], rung_kwargs: dict[str, Any]
        ) -> CompletionResult[str | BaseModel | ToolCallingChatResponse]:
            """Serve one rung with the validator: initial call + one same-model repair turn.

            The corrective turn is built from ``rung_messages`` (this rung's
            ORIGINAL prompt, never a prior rung's repair conversation). Raises
            ``StructuredOutputRepairError`` when this rung's own repair budget is
            exhausted (the walk catches it and advances).
            """
            params, rf, parse_so, hard_timeout = _prepare_turn(
                rung_messages, rung_kwargs
            )
            schema_name = getattr(rf, "__name__", "structured output")
            if _known_reasoning_exhausted(params):
                retried = _retry_without_thinking(
                    rung_messages=rung_messages,
                    rung_kwargs=rung_kwargs,
                    params=params,
                    exc=None,
                    schema_name=schema_name,
                )
                if retried is not None:
                    return retried
            latest_parsed_output: BaseModel | None
            first_parsed_provenance: ModelProvenance | None = None
            try:
                first_attempt = _call_and_parse(
                    params, rf, parse_so, hard_timeout, detect_refusal=True
                )
            except StructuredOutputParseError as exc:
                failure_kind = exc.failure_kind
                parse_diagnostics = f" {exc.log_fields()}"
                errors: tuple[str, ...] = exc.validation_errors or (str(exc),)
                if exc.validation_errors:
                    self.logger.warning(
                        "event=llm_structured_schema_validation_failed model=%s schema=%s failure_kind=%s %s errors=%s",
                        params.get("model"),
                        schema_name,
                        failure_kind,
                        exc.log_fields(),
                        _log_safe_validation_errors(
                            exc, original_kwargs.get("response_format")
                        ),
                    )
                if failure_kind == "reasoning_exhausted":
                    retried = _retry_without_thinking(
                        rung_messages=rung_messages,
                        rung_kwargs=rung_kwargs,
                        params=params,
                        exc=exc,
                        schema_name=schema_name,
                    )
                    if retried is not None:
                        return retried
                raw_content = exc.raw_content
                finish_reason = exc.finish_reason
                latest_parsed_output = None
                latest_parsed_finish_reason = None
            else:
                parse_diagnostics = ""
                valid, errors, failure_kind = _validate_attempt(first_attempt)
                if valid:
                    return _finish(first_attempt)
                raw_content = first_attempt.raw_content
                finish_reason = first_attempt.finish_reason
                latest_parsed_output = first_attempt.parsed_output
                latest_parsed_finish_reason = (
                    first_attempt.finish_reason
                    if latest_parsed_output is not None
                    else None
                )
                if first_attempt.parsed_output is not None:
                    first_parsed_provenance = first_attempt.provenance

            repair_base = _repair_messages(
                rung_messages,
                raw_content=raw_content,
                finish_reason=finish_reason,
                turn_params=params,
                schema_name=schema_name,
                errors=errors,
            )
            # Re-keyed through ``_corrective_kwargs``, exactly as the plain
            # rung's corrective retry is. The repair is a STRICTLY LARGER
            # change to the request than that one -- ``_repair_messages`` echoes the model's own raw
            # output back alongside the correction -- so reusing attempt 1's
            # ``Idempotency-Key`` would entitle a provider honouring the header
            # to replay the very answer being repaired, turning the repair into
            # the silent no-op ``structured_output_repair_idempotency_key``
            # exists to prevent.
            try:
                repair_params, repair_rf, repair_parse, repair_timeout = _prepare_turn(
                    repair_base, _corrective_kwargs(rung_kwargs)
                )
            except LadderBudgetExhaustedError as exc:
                # The first attempt DID parse; salvage attributes that content
                # to its model, so the budget stop must carry that provenance.
                exc.first_parsed_provenance = first_parsed_provenance
                raise
            # The diagnostics suffix is present only when attempt 1 failed to
            # parse: a semantic failure has a parsed body and nothing to add.
            # INFO, like ``_succeeded``: most repairs recover, so the attempt
            # is routine. ``llm_structured_repair_exhausted`` is the WARNING.
            self.logger.info(
                "event=llm_structured_repair_attempted model=%s repair_target_model=%s schema=%s failure_kind=%s%s",
                params.get("model"),
                repair_params.get("model"),
                schema_name,
                failure_kind,
                parse_diagnostics,
            )
            # Content-free diagnostics of the final repair response, carried to
            # the unconditional exhaustion warning: a blank body has no
            # validation errors, so the per-attempt validation log is skipped.
            repair_diagnostics = ""
            try:
                repair_attempt = _call_and_parse(
                    repair_params,
                    repair_rf,
                    repair_parse,
                    repair_timeout,
                    detect_refusal=True,
                )
            except StructuredOutputParseError as exc:
                repair_attempt = _StructuredAttempt(
                    value="",
                    raw_content=exc.raw_content,
                    parsed_output=None,
                    finish_reason=exc.finish_reason,
                    model=str(repair_params.get("model")),
                    provenance=getattr(exc, "provenance", None),
                )
                errors = exc.validation_errors or (str(exc),)
                failure_kind = exc.failure_kind
                repair_diagnostics = f" {exc.log_fields()}"
                if exc.validation_errors:
                    self.logger.warning(
                        "event=llm_structured_schema_validation_failed model=%s schema=%s failure_kind=%s %s errors=%s",
                        repair_params.get("model"),
                        schema_name,
                        failure_kind,
                        exc.log_fields(),
                        _log_safe_validation_errors(
                            exc, original_kwargs.get("response_format")
                        ),
                    )
            except (LiteLLMClientError, ProviderCapSaturatedError) as exc:
                # Cap saturation is not a LiteLLMClientError subclass; still stamp
                # first-parsed so the ladder outer handler can salvage attribution.
                exc.first_parsed_provenance = first_parsed_provenance
                raise
            else:
                valid, errors, failure_kind = _validate_attempt(repair_attempt)
                if valid:
                    self.logger.info(
                        "event=llm_structured_repair_succeeded model=%s repair_target_model=%s schema=%s",
                        params.get("model"),
                        repair_params.get("model"),
                        schema_name,
                    )
                    return _finish(repair_attempt)
                if (
                    repair_attempt.parsed_output is not None
                    and first_parsed_provenance is None
                ):
                    first_parsed_provenance = repair_attempt.provenance

            # Within-rung roll-forward: keep the most recent output that parsed
            # (e.g. a semantic-fail before a final parse-fail) on the typed error.
            parsed_output_finish_reason = (
                repair_attempt.finish_reason
                if repair_attempt.parsed_output is not None
                else latest_parsed_finish_reason
            )
            repair_attempt.parsed_output = (
                repair_attempt.parsed_output or latest_parsed_output
            )
            # Caller validators may include unquoted model or customer content.
            # Keep their full errors for repair/programmatic handling, never logs.
            semantic_diagnostics = (
                _semantic_error_diagnostics(errors)
                if failure_kind == "semantic"
                else ""
            )
            self.logger.warning(
                "event=llm_structured_repair_exhausted model=%s schema=%s failure_kind=%s%s%s",
                repair_attempt.model,
                schema_name,
                failure_kind,
                repair_diagnostics,
                semantic_diagnostics,
            )
            raise _repair_error(
                failure_kind=failure_kind,
                attempt=repair_attempt,
                parsed_output_finish_reason=parsed_output_finish_reason,
                errors=errors,
                model=repair_attempt.model,
                first_parsed_provenance=first_parsed_provenance,
            )

        # Reflexio-owned per-rung walk. Each rung is entered at most once; the
        # walk (never litellm) owns cross-rung advancement.
        ladder = self._resolve_ladder(**original_kwargs)

        last_error: Exception | None = None
        primary_error: Exception | None = None
        # First accepted parse across the whole walk — not per-rung. Consolidator
        # salvage keeps the first parsed *content* via a shared validator closure;
        # this field must match that content's served model, not the last rung's.
        ladder_first_parsed_provenance: ModelProvenance | None = None
        for index, rung in enumerate(ladder):
            rung_kwargs = {**original_kwargs, "model": rung, "fallback_models": []}
            # ``model_role`` is already resolved into ``ladder``; leaving it in
            # per-rung kwargs would make every rung re-resolve to the same role
            # model and defeat the walk.
            rung_kwargs.pop("model_role", None)
            is_last = index == len(ladder) - 1
            try:
                if structured_output_validator is None:
                    value = _run_rung_plain(messages, rung_kwargs)
                else:
                    value = _run_rung_validated(messages, rung_kwargs)
            except (
                LiteLLMClientError,
                ProviderCapSaturatedError,
                StructuredOutputParseError,
            ) as exc:
                first_parsed = (
                    exc.provenance
                    if isinstance(exc, StructuredOutputParseError)
                    else exc.first_parsed_provenance
                )
                if first_parsed is not None and ladder_first_parsed_provenance is None:
                    ladder_first_parsed_provenance = first_parsed
                last_error = exc
                if index == 0:
                    primary_error = exc
                if not is_last:
                    left = walk_deadline - time.monotonic()
                    if left > 0:
                        continue
                    # A real, per-occurrence event: this walk ran out of budget
                    # with rungs left. Handled below as the final failure.
                    self.logger.warning(
                        "event=llm_ladder_budget_exhausted model=%s rungs_left=%d "
                        "seconds_left=%.1f budget_seconds=%.0f bound=%s",
                        rung,
                        len(ladder) - index - 1,
                        left,
                        _LADDER_WALL_CLOCK_BUDGET_SECONDS,
                        walk_bound,
                    )
                # Final rung failed. Preserve the typed repair error (callers keep
                # the latest parse) and already-wrapped client errors as-is; wrap a
                # raw plain-path parse exhaustion (litellm saw a 200, so no turn
                # logged a request-end failure) and a cap-saturation. Always stamp
                # ladder-wide first-parsed so consolidator salvage keeps matching
                # model attribution.
                if isinstance(exc, StructuredOutputRepairError | LiteLLMClientError):
                    if ladder_first_parsed_provenance is not None:
                        exc.first_parsed_provenance = ladder_first_parsed_provenance
                    raise
                if isinstance(exc, StructuredOutputParseError):
                    # ``errors=`` names the final attempt's failing field paths,
                    # clamped exactly as on the corrective-retry line. WARNING,
                    # like the sibling ``llm_structured_repair_exhausted`` line:
                    # the wrapped ``LiteLLMClientError`` below reaches the
                    # caller, which owns whether the failure is fatal and
                    # reports it, and ``llm.failures`` still counts it.
                    self.logger.warning(
                        "event=llm_request_end model=%s success=False error_type=%s failure_kind=%s %s errors=%s error=%s",
                        rung,
                        type(exc).__name__,
                        exc.failure_kind,
                        exc.log_fields(),
                        _log_safe_validation_errors(
                            exc, original_kwargs.get("response_format")
                        ),
                        exc,
                    )
                wrapped = LiteLLMClientError(
                    f"API call failed: {exc}",
                    first_parsed_provenance=ladder_first_parsed_provenance,
                )
                raise wrapped from exc
            else:
                if index > 0:
                    self._emit_fallback_signal(
                        ladder[0], rung, reason=_rung_reason(primary_error)
                    )
                return value

        # A non-empty ladder always returns or raises above; guard the empty case.
        raise LiteLLMClientError(  # pragma: no cover
            f"All fallback rungs failed; last: {last_error}",
            first_parsed_provenance=ladder_first_parsed_provenance,
        )

    def _apply_prompt_caching(
        self, messages: list[dict[str, Any]], model: str
    ) -> list[dict[str, Any]]:
        """
        Apply prompt caching markers for supported providers.

        For Anthropic models, transforms the system message content into content-block
        format with cache_control markers to enable prefix caching.
        For other providers, returns messages unchanged.

        Args:
            messages: List of chat messages.
            model: Model name to determine provider.

        Returns:
            list[dict]: Messages with cache control applied where appropriate.
        """
        model_lower = model.lower()
        # Native CLI messages have no Anthropic HTTP cache-control protocol.
        # An old label passed explicitly through HTTP remains opaque and keeps
        # its previous wire shape; native execution under that label is denied
        # before parameter preparation, independently of this formatting rule.
        if model_lower.startswith(("local-cli/", "claude-code/")):
            return messages
        is_anthropic = "claude" in model_lower or "anthropic" in model_lower

        if not is_anthropic:
            return messages

        result = []
        for msg in messages:
            if msg.get("role") == "system" and isinstance(msg.get("content"), str):
                # Transform system message to content-block format with cache_control
                result.append(
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": msg["content"],
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    }
                )
            else:
                result.append(msg)

        return result

    def _build_user_content(
        self,
        prompt: str,
        images: list[str | bytes | dict] | None = None,
        image_media_type: str | None = None,
    ) -> str | list[dict[str, Any]]:
        """
        Build user content with optional images.

        Args:
            prompt: Text prompt.
            images: Optional list of images.
            image_media_type: Media type for byte images.

        Returns:
            String for text-only, or list of content blocks for multi-modal.
        """
        if not images:
            return prompt

        content_blocks = [{"type": "text", "text": prompt}]

        for image in images:
            if isinstance(image, dict):
                # Already formatted content block
                content_blocks.append(image)
            elif isinstance(image, bytes):
                # Raw bytes
                media_type = image_media_type or "image/png"
                base64_data = base64.b64encode(image).decode("utf-8")
                content_blocks.append(
                    self._create_image_content_block(base64_data, media_type)
                )
            elif isinstance(image, str):
                # File path or URL
                if image.startswith(("http://", "https://")):
                    # URL - use directly
                    content_blocks.append(
                        {"type": "image_url", "image_url": {"url": image}}  # type: ignore[reportArgumentType]
                    )
                else:
                    # File path
                    base64_data, media_type = self.encode_image_to_base64(image)
                    content_blocks.append(
                        self._create_image_content_block(base64_data, media_type)
                    )

        return content_blocks

    def _create_image_content_block(
        self, base64_data: str, media_type: str
    ) -> dict[str, Any]:
        """
        Create an image content block for the API.

        Args:
            base64_data: Base64-encoded image data.
            media_type: MIME type of the image.

        Returns:
            Image content block dictionary.
        """
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{base64_data}"},
        }

    def encode_image_to_base64(self, image_path: str) -> tuple[str, str]:
        """
        Encode an image file to base64.

        Delegates to :func:`reflexio.server.llm.image_utils.encode_image_to_base64`
        and wraps errors as :class:`LiteLLMClientError`.

        Args:
            image_path (str): Path to the image file.

        Returns:
            tuple[str, str]: ``(base64_data, media_type)`` pair.

        Raises:
            LiteLLMClientError: If the image cannot be read or format is unsupported.
        """
        try:
            return _encode_image_to_base64(image_path)
        except ImageEncodingError as exc:
            raise LiteLLMClientError(str(exc)) from exc

    def _is_temperature_restricted_model(self, model: str) -> bool:
        """Check if a model only supports ``RESTRICTED_MODEL_TEMPERATURE``.

        Args:
            model: Model name to check.

        Returns:
            True if the model has temperature restrictions.
        """
        return is_temperature_restricted_model(model)
