"""Bounded return-only declarations through the product's owned LLM client."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from copy import deepcopy
from enum import Enum
from functools import reduce
from hashlib import sha256
from operator import or_
from typing import Annotated, Any, Literal, cast

import yaml
from pydantic import BaseModel, Field, JsonValue, ValidationError, create_model

from reflexio.server.llm._litellm_text_generation import _uses_native_transport
from reflexio.server.llm._litellm_types import (
    ExtractionInputIntegrityError,
    ModelProvenance,
    ProviderRequestGuardError,
    RetainedMethodFailureError,
    completion_metadata,
)
from reflexio.server.llm._model_compat import (
    ANTHROPIC_MODELS,
    qualified_model_id,
    reasoning_exhausted_retry_extra_body,
)
from reflexio.server.llm.input_budget import (
    InputBudgetExceededError,
    OutputTruncatedRequestError,
)
from reflexio.server.llm.litellm_client import LiteLLMClient, ToolCallingChatResponse
from reflexio.server.llm.token_accounting import recordable_reasoning_tokens
from reflexio.server.llm.tools import (
    ToolLoopTrace,
    ToolLoopTurn,
)

from . import review
from .models import ContractError, Finish, Model, Text

MAX_CALLS = 6
BATCH_TOOL = "return_procedural_batch"


def _request_contract_digest(contract: dict[str, Any]) -> str:
    """Bind effective native policy without retaining credential-bearing routes."""
    try:
        payload = json.dumps(
            contract,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        raise ContractError("Procedural request contract is not hashable") from None
    return sha256(payload.encode()).hexdigest()


class _EvidenceDumper(yaml.SafeDumper):
    """Preserve source strings without JSON escaping or line folding."""


def _evidence_string(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    return dumper.represent_scalar(
        "tag:yaml.org,2002:str",
        value,
        style='"' if "\x85" in value else "|" if "\n" in value else None,
    )


_EvidenceDumper.add_representer(str, _evidence_string)


def _input_instructions(stage: str) -> str:
    contract = ""
    if stage != "source":
        contract += (
            "\nThe user payload is YAML data; block scalars retain verbatim text. "
            "YAML anchors and aliases denote the same supplied value, not new evidence. "
            "Returned function arguments remain JSON."
        )
    if stage == "review":
        contract += (
            "\nA resulting source_span.verbatim_concatenation denotes the exact ordered "
            "concatenation of its parts: incumbent_source_span=P refers only to "
            "source.existing[P].source_span; literal is exact additional text. "
            "Read all referenced evidence as part of the full resulting provenance. "
            "This representation does not change the resulting instruction or add evidence."
        )
    return contract


def _input_content(stage: str, body: dict[str, Any]) -> str:
    if stage == "source":
        return json.dumps(body, ensure_ascii=False)
    view = review.input_view(body) if stage == "review" else body
    rendered = yaml.dump(
        view,
        Dumper=_EvidenceDumper,
        allow_unicode=True,
        sort_keys=False,
        width=1_000_000,
    )
    if yaml.safe_load(rendered) != view:
        raise ExtractionInputIntegrityError(
            "Procedural input encoding changed supplied evidence"
        )
    return rendered


class IncompleteBatchError(ContractError):
    """A valid adverse declaration: never a structural-repair opportunity."""


# Raised for a reply that ended without a complete tool call for any reason other
# than the output limit. Releases before the output limit was classified stored
# every such reply under ``UNCLASSIFIED_DELIVERY`` instead; see native.py.
INCOMPLETE_DELIVERY = (
    "Procedural delivery ended without a complete terminal tool-call response"
)
UNCLASSIFIED_DELIVERY = (
    "Procedural delivery requires a complete terminal tool-call response"
)


class RetainedContractError(ContractError, RetainedMethodFailureError):
    """A saved invalid-declaration outcome, replayed without a model call."""


class RetainedIncompleteBatchError(IncompleteBatchError, RetainedMethodFailureError):
    """A saved explicit incomplete batch, replayed without a model call."""


def retained_failure(error_type: str, reason: str) -> ContractError:
    """Rebuild a saved stage failure for replay, keeping its original type."""
    failure = (
        RetainedIncompleteBatchError
        if error_type == "IncompleteBatchError"
        else RetainedContractError
    )
    return failure("Retained procedural method failure: " + reason)


class ProceduralAllowanceExhaustedError(InputBudgetExceededError):
    """The operation's physical dispatch allowance is already spent.

    A capacity overrun, not a model answer: held for an operator like any
    other, never retained as a method outcome. A guard error, so the inline
    continuation re-raises it to the window owner as before.
    """


class ProceduralOutputTruncatedError(OutputTruncatedRequestError):
    """Every admissible form of a stage request was cut off by its output limit.

    Not a method outcome: the model never finished its answer, so callers do
    not retain it as a failed step. Like any output truncation it holds the
    window for an operator, because resending the same request repeats it.
    """


def _return_call(raw: Any) -> dict[str, Any]:
    """Read SDK wire fields without repairing malformed provider envelopes."""

    def field(value: Any, name: str) -> Any:
        return (
            value.get(name) if isinstance(value, dict) else getattr(value, name, None)
        )

    function = field(raw, "function")
    return {
        "id": field(raw, "id"),
        "type": field(raw, "type"),
        "function": {
            "name": field(function, "name"),
            "arguments": field(function, "arguments"),
        },
    }


def _declarations(
    calls: list[dict[str, Any]],
    models: dict[str, type[BaseModel]],
    evidence_choices: list[str] | None,
) -> list[tuple[str, BaseModel]]:
    functions = [call.get("function", {}) for call in calls]
    endings = [
        i
        for i, function in enumerate(functions)
        if function.get("name") == "finish_batch"
    ]
    if endings and endings != [len(calls) - 1]:
        raise ContractError("Completion must occur exactly once at the end")
    if endings:
        Finish.model_validate_json(functions[-1].get("arguments", ""))
    batch = []
    for call in calls[:-1] if endings else calls:
        function = call.get("function", {})
        name, arguments = function.get("name"), function.get("arguments")
        if (
            call.get("type") != "function"
            or name not in models
            or not isinstance(arguments, str)
        ):
            raise ContractError("Only declared data-return functions are allowed")
        parsed = models[name].model_validate_json(arguments)
        if (
            evidence_choices is not None
            and "evidence" in models[name].model_fields
            and (getattr(parsed, "evidence", None) not in evidence_choices)
        ):
            raise ContractError("Evidence must be exactly one offered witness")
        batch.append((name, parsed))
    return batch


class _BatchMember(Model):
    id: Text
    name: Text
    arguments: BaseModel


class _ProceduralBatch(Model):
    calls: list[_BatchMember] = Field(min_length=1)


def _single_call_schema(
    models: dict[str, type[BaseModel]], evidence_choices: list[str] | None
) -> type[_ProceduralBatch]:
    """Carry the same typed declarations through a provider's one-tool turn."""
    members = []
    # A shared enum becomes one $defs entry instead of repeating every offered
    # source address in each declaration. Original models still validate output.
    witness = (
        Enum(
            "OriginalSourceWitness",
            {f"W{i}": choice for i, choice in enumerate(evidence_choices)},
            type=str,
        )
        if evidence_choices
        else None
    )
    for name, original in {**models, "finish_batch": Finish}.items():
        arguments = original
        if evidence_choices is not None and "evidence" in original.model_fields:
            choices: list[JsonValue] = list(evidence_choices)
            extra: dict[str, JsonValue] = {"enum": choices}
            arguments = create_model(
                "Bound" + original.__name__,
                __base__=original,
                evidence=(cast(Any, witness), ...)
                if witness is not None
                else (Text, Field(json_schema_extra=extra)),
            )
        members.append(
            create_model(
                "Return" + original.__name__,
                __base__=_BatchMember,
                id=(Text, ...),
                name=(cast(Any, Literal)[name], ...),
                arguments=(arguments, ...),
            )
        )
    member = cast(Any, Annotated)[reduce(or_, members), Field(discriminator="name")]
    return create_model(
        "ProceduralBatch",
        __base__=_ProceduralBatch,
        calls=(cast(Any, list)[member], Field(min_length=1)),
    )


def _single_call_batch(
    calls: list[dict[str, Any]], schema: type[_ProceduralBatch]
) -> list[dict[str, Any]]:
    if (
        len(calls) != 1
        or calls[0].get("type") != "function"
        or calls[0]["function"].get("name") != BATCH_TOOL
    ):
        raise ContractError(
            "Single-call transport requires exactly one complete procedural batch"
        )
    raw = calls[0]["function"].get("arguments")
    if not isinstance(raw, str):
        raise ContractError("Procedural batch arguments must be a JSON object string")
    payload = json.loads(raw)
    members = payload.get("calls") if isinstance(payload, dict) else None
    terminal = members[-1] if isinstance(members, list) and members else None
    if (
        isinstance(terminal, dict)
        and terminal.get("name") == "finish_batch"
        and isinstance(terminal.get("id"), str)
        and terminal["id"].strip()
    ):
        try:
            finish = Finish.model_validate(terminal.get("arguments"))
        except ValidationError:
            pass
        else:
            if finish.status == "incomplete":
                raise IncompleteBatchError(
                    "Incomplete extraction is a method failure, not NOOP"
                )
    value = schema.model_validate(payload)
    resolved = [
        {
            "id": item.id,
            "type": "function",
            "function": {
                "name": item.name,
                "arguments": item.arguments.model_dump_json(),
            },
        }
        for item in value.calls
    ]
    identities = [item["id"] for item in resolved]
    if len(set(identities)) != len(identities):
        raise ContractError("Procedural batch members need unique return IDs")
    if resolved[-1]["function"]["name"] != "finish_batch":
        raise ContractError("Single-call procedural batch must end with finish_batch")
    return resolved


def _used(usage: Any, name: str) -> int | None:
    raw = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    return raw if type(raw) is int and raw >= 0 else None


class StageClient:
    """One V8 operation; no returned function is a tool with execution authority.

    Native provider routing, credentials, guards, deadlines and token accounting
    remain with LiteLLMClient. Normal configured provider fallbacks remain owned
    there; they cannot exceed this operation's physical dispatch ceiling.
    """

    def __init__(self, client: LiteLLMClient, model: str) -> None:
        self.client = client
        self.calls = 0
        self.physical_calls = 0
        self.latest_provenance: ModelProvenance | None = None
        self.trace = ToolLoopTrace()
        compiler = (
            "minimax/MiniMax-M3.1-Flash" if model == "minimax/MiniMax-M3" else model
        )
        max_tokens = client.config.max_tokens
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
            raise ContractError("Invalid configured procedural output limit")
        output_limit = min(16_384, max_tokens) if max_tokens is not None else 16_384
        timeout = min(240, client.config.timeout)
        self.profiles: dict[str, dict[str, Any]] = {
            stage: {
                "model": compiler if stage == "maintain" else model,
                "temperature": 0.7,
                "max_tokens": output_limit,
                "timeout": timeout,
                "seed": 42,
                **(
                    {"reasoning_effort": "low"}
                    if stage == "maintain" and compiler != model
                    else {}
                ),
            }
            for stage in ("source", "maintain", "review")
        }
        # Freeze resolved native ladders, not only the preferred model name.
        self.model_ladders = {
            stage: list(client.get_completion_model_ladder(**options))
            for stage, options in self.profiles.items()
        }
        self.single_call: dict[str, bool] = {}
        self.tool_choices: dict[str, str] = {}
        # Rungs that document a thinking-off request, for a stage whose primary
        # route is the provider's own endpoint and does; a gateway serving the
        # same model name is not that provider's documented contract. MiniMax-M3 reasons up to whatever output cap it is given
        # (``REASONING_EXHAUSTED_RETRY_MODELS``); its thinking-off form is the
        # one request change that frees that budget on the same model.
        self.thinking_off_ladders: dict[str, list[str] | None] = {}
        self.request_contracts: dict[str, dict[str, Any]] = {}
        for stage, options in self.profiles.items():
            primary = client.get_completion_request_contract(**options)
            if not isinstance(primary, dict) or not isinstance(
                primary.get("model"), str
            ):
                raise ContractError(
                    "Procedural completion transport identity unavailable"
                )
            # StageClient supplies no explicit transport override to fallback
            # rungs. Custom gateways already have a single-rung native ladder.
            routes = [
                (primary["model"], primary.get("custom_llm_provider")),
                *[(model, None) for model in self.model_ladders[stage][1:]],
            ]
            thinking_off = [
                rung
                for rung in self.model_ladders[stage]
                if reasoning_exhausted_retry_extra_body({"model": rung}) is not None
            ]
            self.thinking_off_ladders[stage] = (
                thinking_off
                if all(
                    primary.get(field) is None
                    for field in ("custom_llm_provider", "api_base", "base_url")
                )
                and reasoning_exhausted_retry_extra_body(options) is not None
                and thinking_off[:1] == self.model_ladders[stage][:1]
                else None
            )
            self.single_call[stage] = (
                stage == "maintain" and compiler == "minimax/MiniMax-M3.1-Flash"
            ) or any(
                _uses_native_transport(model, provider, kind)
                for model, provider in routes
                for kind in ("local-cli", "openclaw")
            )
            self.tool_choices[stage] = (
                "auto"
                if any(
                    qualified_model_id(model) in ANTHROPIC_MODELS for model, _ in routes
                )
                else "required"
            )
            # Profiles bind explicit overrides, but inherited provider options
            # (top_p, extensions, routing) also affect a resumed completion.
            # Rebuild each rung exactly as the native ladder does. Descriptor
            # URLs may contain credentials, so only their safe hashes escape.
            self.request_contracts[stage] = {
                "primary": _request_contract_digest(
                    client.get_completion_request_contract(
                        **options, tool_choice=self.tool_choices[stage]
                    )
                ),
                "rungs": [
                    _request_contract_digest(
                        client.get_completion_request_contract(
                            **{
                                **options,
                                "model": rung,
                                "fallback_models": [],
                                "tool_choice": self.tool_choices[stage],
                            }
                        )
                    )
                    for rung in self.model_ladders[stage]
                ],
            }

    def _dispatch_guard(self, *_args: Any) -> None:
        if self.physical_calls >= MAX_CALLS:
            raise ProviderRequestGuardError(
                "Procedural operation dispatch allowance exhausted"
            )
        self.physical_calls += 1

    def ask[T](
        self,
        stage: str,
        prompt: str,
        body: dict[str, Any],
        models: dict[str, type[BaseModel]],
        assemble: Callable[[list[tuple[str, Any]]], T],
        validate: Callable[[T], Any],
        *,
        evidence_choices: list[str] | None = None,
        thinking_disabled: bool = False,
        on_reasoning_exhausted: Callable[[], None] | None = None,
    ) -> T:
        """Return one validated stage result within the operation's call allowance.

        A reply cut off by its output limit is resent once with thinking
        disabled where the stage's route documents that form; the caller's
        ``on_reasoning_exhausted`` records it first, so a later turn passes
        ``thinking_disabled`` and does not resend the request that already
        reasoned its budget away. A cut-off with no such form left raises
        :class:`ProceduralOutputTruncatedError`.
        """
        if stage not in self.profiles:
            raise ContractError("Unknown procedural stage")
        if max(self.calls, self.physical_calls) >= MAX_CALLS:
            # Spent dispatches, not a model answer: held as a capacity overrun
            # rather than retained and replayed as a method outcome.
            raise ProceduralAllowanceExhaustedError(
                "Procedural allowance exhausted before review"
            )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "Submit data without executing a tool or changing stored state.",
                    "parameters": model.model_json_schema(),
                },
            }
            for name, model in {**models, "finish_batch": Finish}.items()
        ]
        if evidence_choices is not None:
            for tool in tools:
                properties = tool["function"]["parameters"]["properties"]
                if "evidence" in properties:
                    properties["evidence"] = {
                        "type": "string",
                        "enum": evidence_choices,
                        "description": "Exactly one offered original-source witness identifier.",
                    }
        contract = (
            "Return all proposal declarations in one terminal provider function-call batch. "
            "For a nonempty proposal batch, no extra finish_batch is needed: the provider's "
            "complete tool_calls response ends delivery, not a claim of perfect lesson coverage. "
            "For NOOP return only finish_batch(status=complete); declare incomplete explicitly "
            "when you cannot finish. Truncated responses are failures. Nothing executes. "
            "Each evidence field is exactly ONE offered enum value, with no SEGMENT, "
            "request/session labels, numbers, commentary or joined values. In compilation, "
            "cite_evidence adds another offered witness to an existing change group."
        )
        batch_schema = None
        if self.single_call[stage]:
            batch_schema = _single_call_schema(models, evidence_choices)
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": BATCH_TOOL,
                        "description": "Return one complete inert procedural declaration batch; nothing executes.",
                        "parameters": batch_schema.model_json_schema(),
                    },
                }
            ]
            contract += (
                "\nThis configured transport returns one outer function: return_procedural_batch. "
                "Its calls list losslessly carries every declaration with a unique id, its declared "
                "name and typed arguments. Include all related entries/resources and end the list "
                "with finish_batch(status=complete), including for NOOP. If unable to finish, "
                "end with finish_batch(status=incomplete). The wrapper executes nothing."
            )
        contract += _input_instructions(stage)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prompt + "\n" + contract},
            {
                "role": "user",
                "content": _input_content(stage, body),
            },
        ]
        thinking_off = (
            thinking_disabled and self.thinking_off_ladders[stage] is not None
        )
        repaired = False
        while True:
            value = self._complete(
                stage, messages, tools, repaired=repaired, thinking_off=thinking_off
            )
            if (
                isinstance(value, ToolCallingChatResponse)
                and value.finish_reason == "length"
            ):
                self._require_thinking_off_resend(
                    stage, thinking_off, on_reasoning_exhausted
                )
                thinking_off = True
                continue
            if (
                not isinstance(value, ToolCallingChatResponse)
                or value.finish_reason != "tool_calls"
            ):
                raise ContractError(INCOMPLETE_DELIVERY)
            calls = [_return_call(call) for call in (value.tool_calls or [])]
            # A valid terminal incomplete wins over malformed prior declarations.
            if calls and calls[-1].get("type") == "function":
                terminal = calls[-1].get("function", {})
                if terminal.get("name") == "finish_batch":
                    try:
                        finish = Finish.model_validate_json(
                            terminal.get("arguments", "")
                        )
                    except ValidationError:
                        pass
                    else:
                        if finish.status == "incomplete":
                            raise IncompleteBatchError(
                                "Incomplete extraction is a method failure, not NOOP"
                            )
            identities = [call.get("id") for call in calls]
            if (
                not calls
                or any(not isinstance(key, str) or not key for key in identities)
                or len(set(identities)) != len(identities)
            ):
                raise ContractError("Procedural calls need unique nonempty return IDs")
            try:
                declarations = (
                    _single_call_batch(calls, batch_schema)
                    if batch_schema is not None
                    else calls
                )
                batch = _declarations(declarations, models, evidence_choices)
                result = assemble(batch)
                validate(result)
            except IncompleteBatchError:
                raise
            except (ValidationError, ContractError, json.JSONDecodeError) as error:
                if repaired or self.calls >= MAX_CALLS:
                    if isinstance(error, json.JSONDecodeError):
                        raise ContractError(
                            "Malformed procedural batch JSON after bounded structural repair"
                        ) from None
                    raise
                feedback = (
                    error.errors(include_input=False, include_url=False)
                    if isinstance(error, ValidationError)
                    else str(error)
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": value.content,
                        "tool_calls": calls,
                        **completion_metadata(value),
                    }
                )
                messages.extend(
                    {
                        "role": "tool",
                        "tool_call_id": identity,
                        "content": "No changes applied. Correct only structural/binding defects "
                        "against original source and return the complete replacement batch. "
                        + json.dumps(feedback, default=str),
                    }
                    for identity in identities
                )
                repaired = True
                continue
            return result

    def _require_thinking_off_resend(
        self,
        stage: str,
        thinking_off: bool,
        on_reasoning_exhausted: Callable[[], None] | None,
    ) -> None:
        """Admit the one thinking-off resend after an output-limit cut-off.

        Raises :class:`ProceduralOutputTruncatedError` when the cut-off reply
        was already thinking-off, the route has no such form, or no call is
        left. The exhaustion is recorded before the allowance check, so a
        re-armed window starts from the thinking-off form.
        """
        if thinking_off or self.thinking_off_ladders[stage] is None:
            raise ProceduralOutputTruncatedError(
                "Procedural stage output was cut off by its output limit"
            )
        if on_reasoning_exhausted is not None:
            on_reasoning_exhausted()
        # One walk can spend several physical dispatches (fallback rungs), so
        # the physical count decides whether the resend can still dispatch.
        if max(self.calls, self.physical_calls) >= MAX_CALLS:
            raise ProceduralOutputTruncatedError(
                "Procedural stage output was cut off by its output limit "
                "and no call remains for its thinking-off form"
            )

    def _complete(
        self,
        stage: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        repaired: bool,
        thinking_off: bool,
    ) -> Any:
        """Dispatch one stage turn and trace it; return the response value."""
        options = dict(self.profiles[stage])
        fallbacks = list(self.model_ladders[stage][1:])
        if thinking_off:
            ladder = self.thinking_off_ladders[stage]
            retry_body = reasoning_exhausted_retry_extra_body(options)
            if ladder is None or retry_body is None:
                # A code invariant, not a model outcome: never retained.
                raise ExtractionInputIntegrityError(
                    "Procedural stage has no thinking-off form"
                )
            options["extra_body"] = retry_body
            fallbacks = list(ladder[1:])
        self.calls += 1
        started = time.monotonic()
        response = self.client.generate_chat_response_with_provenance(
            messages=deepcopy(messages),
            tools=tools,
            tool_choice=self.tool_choices[stage],
            fallback_models=fallbacks,
            provider_request_guard=self._dispatch_guard,
            **options,
        )
        self.latest_provenance = response.provenance
        usage = response.usage
        self.trace.turns.append(
            ToolLoopTurn(
                tool_name="procedural_" + stage,
                args={},
                result={
                    "structural_repair": repaired,
                    **({"thinking": "disabled"} if thinking_off else {}),
                },
                latency_ms=round((time.monotonic() - started) * 1000),
                model=response.provenance.model_name,
                prompt_tokens=_used(usage, "prompt_tokens"),
                completion_tokens=_used(usage, "completion_tokens"),
                total_tokens=_used(usage, "total_tokens"),
                reasoning_tokens=recordable_reasoning_tokens(usage),
            )
        )
        return response.value
