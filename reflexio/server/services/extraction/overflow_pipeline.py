"""Full-source chunk extraction followed by one source-verified reconciliation."""

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from pydantic import BaseModel

from reflexio.server.llm._litellm_types import (
    ModelProvenance,
    ProviderRequestGuardError,
)
from reflexio.server.llm.failure import output_was_truncated
from reflexio.server.llm.input_budget import (
    ExtractionInputIntegrityError,
    SavedOutputIncompatibleError,
)
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.llm.model_defaults import ModelRole
from reflexio.server.llm.tools import ToolLoopTrace
from reflexio.server.services.extraction.input_preparation import (
    SourceSpan,
    resolve_evidence_span,
    resolve_visible_quote,
)
from reflexio.server.services.extraction.overflow_coordinator import OverflowCoordinator
from reflexio.server.services.extraction.overflow_presentation import (
    current_overflow_presentation,
    present_extraction_chunk,
    protected_quote_view,
    protected_source_origins,
)
from reflexio.server.services.extraction.profile_write_batches import (
    PROFILE_WRITE_MAX_TOKENS,
    ProfileWriteBatches,
)
from reflexio.server.services.extraction.protected_record import ProtectedRecord
from reflexio.server.services.extraction.resumable_agent import (
    AgentRunResult,
    decode_committed_output,
    encode_committed_output,
)
from reflexio.server.services.playbook.playbook_evidence import (
    resolve_verbatim_source_span,
)
from reflexio.server.services.profile.committed_output import (
    read_saved_structured_output,
)
from reflexio.server.services.profile.profile_generation_service_utils import (
    StructuredProfilesOutput,
)
from reflexio.server.services.storage.storage_base import AgentRunStatus

_ops_logger = logging.getLogger("reflexio.ops")


@dataclass(frozen=True)
class OverflowExtractionCall:
    messages: list[dict[str, Any]]
    schema: type[BaseModel]
    validator: Callable[[BaseModel], Sequence[str]] | None = None
    # Same template and source, rendered with an empty mutable-context slot.
    # Only the hash is persisted; existing profile text is never copied here.
    context_free_messages: list[dict[str, Any]] | None = None
    template_identities: dict[str, dict[str, str]] | None = None


def _carried_evidence_errors(
    output: BaseModel,
    *,
    field: str,
    candidates: list[dict[str, Any]],
    protected: ProtectedRecord,
    protected_spans: tuple[SourceSpan, ...],
) -> list[str]:
    """Reconciliation can reuse shown proof, never discover unshown evidence."""
    refs = {ref.strip() for item in candidates for ref in item.get("evidence_refs", [])}
    quotes: dict[str, list[str]] = {}
    profile_quotes = [
        item["source_span"] for item in candidates if item.get("source_span")
    ]
    for item in candidates:
        for evidence in item.get("evidence", []):
            quotes.setdefault(evidence["turn_ref"].strip(), []).append(
                evidence["source_span"]
            )
    by_ref = {span.evidence_ref: span for span in protected_spans}
    for evidence in protected.evidence:
        refs.update(evidence.evidence_refs)
        first = by_ref[evidence.evidence_refs[0]]
        quotes.setdefault(f"T{first.source_order}", []).append(evidence.quote)
        profile_quotes.append(evidence.quote)
    errors = []
    for index, candidate in enumerate(output.model_dump(mode="json").get(field) or []):
        if field == "profiles":
            quote = candidate.get("source_span")
            if not quote or not any(quote in shown for shown in profile_quotes):
                errors.append(
                    f"profiles[{index}]: cite one contiguous carried original quotation."
                )
        else:
            if any(
                ref.strip() not in refs for ref in candidate.get("evidence_refs", [])
            ):
                errors.append(
                    f"playbooks[{index}]: cite only carried original evidence references."
                )
            if any(
                not item.get("source_span")
                or resolve_verbatim_source_span(
                    item["source_span"].strip(),
                    tuple(quotes.get(item.get("turn_ref", "").strip(), [])),
                )
                is None
                for item in candidate.get("evidence", [])
            ):
                errors.append(
                    f"playbooks[{index}]: cite a carried quotation from the same original turn."
                )
    return errors


def _candidate_source_spans(
    candidates: list[dict[str, Any]], field: str, visible: tuple[SourceSpan, ...]
) -> tuple[SourceSpan, ...]:
    """Retain only physical proof actually cited in each raw child call."""
    selected = {}
    for candidate in candidates:
        if field == "profiles":
            quotes = [candidate["source_span"]]
            deadline = candidate.get("explicit_storage_deadline")
            if deadline is not None:
                quotes.append(deadline["source_quote"])
            if candidate.get("explicit_forget_quote") is not None:
                quotes.append(candidate["explicit_forget_quote"])
            for quote in quotes:
                spans = resolve_visible_quote(quote, visible, require_unique=False)
                selected.update({span.evidence_ref: span for span in spans})
        else:
            for ref in candidate.get("evidence_refs", []):
                span = resolve_evidence_span(ref.strip(), visible)
                selected[span.evidence_ref] = span
            for item in candidate.get("evidence", []):
                turn = item["turn_ref"].strip()
                texts = tuple(
                    span.text for span in visible if f"T{span.source_order}" == turn
                )
                quote = (
                    resolve_verbatim_source_span(item["source_span"].strip(), texts)
                    or item["source_span"]
                )
                spans = resolve_visible_quote(quote, visible, turn_ref=turn)
                selected.update({span.evidence_ref: span for span in spans})
    return tuple(selected.values())


def _saved_raw_candidates(
    coordinator: OverflowCoordinator,
    field: str,
    build_call: Callable[[], OverflowExtractionCall],
) -> tuple[list[dict[str, Any]], tuple[SourceSpan, ...]]:
    """Recover proof only from frozen children of the current prepared plan."""
    candidates = []
    selected = {}
    checkpoint = coordinator.checkpoint
    children = checkpoint.get("extraction_children", {})
    receipts = checkpoint.get("completed_steps", {})
    for chunk in coordinator.require_prepared().chunks:
        contract = children.get(coordinator.candidate_key(chunk.text), {})
        receipt = receipts.get(contract.get("key"))
        if (
            contract.get("policy") != checkpoint.get("extraction_policy")
            or receipt is None
        ):
            raise ProviderRequestGuardError(
                "Saved extraction child proof is unavailable"
            )
        with present_extraction_chunk(
            coordinator.require_prepared(), chunk, coordinator.record
        ):
            call = build_call()
            output = read_saved_structured_output(
                call.schema, receipt["output"]["output"]
            )
            if call.validator is not None and call.validator(output):
                raise ProviderRequestGuardError(
                    "Saved child lacks visible original evidence"
                )
            presentation = current_overflow_presentation.get()
            if presentation is None:
                raise ExtractionInputIntegrityError(
                    "Saved child presentation is unavailable"
                )
            raw = output.model_dump(mode="json").get(field) or []
            spans = _candidate_source_spans(raw, field, presentation.visible_spans)
            selected.update({span.evidence_ref: span for span in spans})
            candidates.extend(raw)
    return candidates, tuple(selected.values())


def _recover_saved_output(
    coordinator: OverflowCoordinator,
    build_call: Callable[[], OverflowExtractionCall],
    final_validator: Callable[[BaseModel], Sequence[str]] | None,
) -> AgentRunResult:
    """Replay verified output without changing its observed attribution.

    The saved policy hash covers the full prompt text and schema JSON, so a
    wording-only change also moves it. A changed hash therefore does not refuse
    the output on its own: the output must pass every check the fresh path
    applies (child validators, carried evidence, the final validator, coverage
    and attribution) under the CURRENT contract. If it does, the current hash
    is adopted. If it does not, retrying cannot change the outcome, so
    ``SavedOutputIncompatibleError`` holds the window for an operator.
    """
    prepared = coordinator.require_prepared()
    field = "profiles" if coordinator.window.kind == "profile" else "playbooks"
    saved_run = coordinator.saved_run
    if saved_run is None or saved_run.committed_output is None:
        raise ExtractionInputIntegrityError("Saved extraction output is unavailable")
    if not prepared.chunks:
        raise ExtractionInputIntegrityError("Extraction has no prepared chunks")
    with present_extraction_chunk(prepared, prepared.chunks[0], coordinator.record):
        cached_call = build_call()
    stored_schema = saved_run.generation_request_snapshot.get("output_schema_name")
    if stored_schema != cached_call.schema.__name__ and not (
        coordinator.window.kind == "profile"
        and stored_schema is None
        and cached_call.schema.__name__ == "StructuredProfilesOutput"
    ):
        raise ExtractionInputIntegrityError("Saved extraction schema is incompatible")
    checkpoint = coordinator.checkpoint
    saved_policy = checkpoint.get("extraction_policy")
    protocol_output = bool(saved_policy)
    current_policy = saved_policy
    if protocol_output:
        with present_extraction_chunk(prepared, prepared.chunks[0], coordinator.record):
            current_policy = _extraction_policy(coordinator, cached_call)
    try:
        payload, cached_provenance = decode_committed_output(saved_run.committed_output)
        output = read_saved_structured_output(cached_call.schema, payload)
        coverage = [coordinator.candidate_key(chunk.text) for chunk in prepared.chunks]
        evidence = checkpoint.get("candidate_evidence", {})
        if protocol_output:
            protected, protected_spans = protected_quote_view(
                prepared, coordinator.record
            )
            raw_candidates, raw_spans = _saved_raw_candidates(
                coordinator, field, build_call
            )
            coordinator.carried_source_spans = (*raw_spans, *protected_spans)
            if _carried_evidence_errors(
                output,
                field=field,
                candidates=raw_candidates,
                protected=protected,
                protected_spans=protected_spans,
            ):
                raise ProviderRequestGuardError(
                    "Saved candidates exceed their carried evidence"
                )
        if final_validator is not None and final_validator(output):
            raise ProviderRequestGuardError("Saved candidates lack original evidence")
        if (protocol_output and checkpoint.get("source_coverage") != coverage) or (
            not protocol_output
            and (
                checkpoint.get("protected_coverage") != coverage
                or any(
                    not evidence.get(f"C{index}", {}).get("evidence")
                    for index, _ in enumerate(payload.get(field) or [], 1)
                )
            )
        ):
            raise ProviderRequestGuardError(
                "Saved candidates lack complete verified evidence scan"
            )
        keys = {
            coordinator.candidate_key(candidate)
            for candidate in output.model_dump(mode="json").get(field) or []
        }
        if (
            "candidate_models" in checkpoint
            and set(checkpoint["candidate_models"]) != keys
        ):
            raise ExtractionInputIntegrityError(
                "Saved candidate attribution contract changed"
            )
    except (ProviderRequestGuardError, ValueError) as exc:
        if current_policy == saved_policy:
            raise
        raise SavedOutputIncompatibleError(
            "Extraction policy changed after checkpoint and saved output "
            "fails the current contract"
        ) from exc
    if current_policy != saved_policy:
        _adopt_current_policy(checkpoint, saved_policy, current_policy)
        _ops_logger.warning(
            "event=extraction_policy_revalidated window_id=%s kind=%s "
            "old_policy=%s new_policy=%s",
            coordinator.window.window_id,
            coordinator.window.kind,
            (saved_policy or "")[:12],
            (current_policy or "")[:12],
        )
    if cached_call.context_free_messages is not None:
        with present_extraction_chunk(prepared, prepared.chunks[0], coordinator.record):
            checkpoint["extraction_instruction_contract"] = _instruction_contract(
                coordinator, cached_call
            )
    if "candidate_models" not in checkpoint:
        # Legacy envelopes only have scalar attribution. New protocol
        # outputs retain the observed model of each unchanged child.
        checkpoint["candidate_models"] = {
            key: asdict(cached_provenance or ModelProvenance()) for key in keys
        }
    checkpoint["source_coverage"] = coverage
    checkpoint["stage"] = "recovered"
    coordinator.save_checkpoint(checkpoint)
    return AgentRunResult(
        run_id=saved_run.id,
        output=output,
        pending_tool_call_ids=saved_run.pending_tool_call_ids,
        messages=[],
        trace=ToolLoopTrace.model_validate(
            saved_run.committed_output.get("trace", {"finished": True})
        ),
        finished_reason="structured_output",
        model_provenance=cached_provenance,
        execution_run=saved_run,
    )


def _adopt_current_policy(
    checkpoint: dict[str, Any], saved_policy: str | None, current_policy: str | None
) -> None:
    """Re-pin a revalidated checkpoint and its frozen children to one policy.

    ``_saved_raw_candidates`` requires every child contract to carry the
    checkpoint's policy, so both move together or a later replay would refuse
    its own children.
    """
    checkpoint["extraction_policy"] = current_policy
    for contract in checkpoint.get("extraction_children", {}).values():
        if contract.get("policy") == saved_policy:
            contract["policy"] = current_policy


def _instruction_contract(
    coordinator: OverflowCoordinator, call: OverflowExtractionCall
) -> str | None:
    if call.context_free_messages is None:
        return None
    if call.template_identities is None:
        raise ExtractionInputIntegrityError(
            "Extraction template identities unavailable"
        )
    return coordinator.step_key(
        "extraction-instructions-v1",
        {
            "policy": _extraction_policy(
                coordinator, replace(call, messages=call.context_free_messages)
            ),
            "templates": call.template_identities,
        },
    )


def _pin_extraction_policy(
    coordinator: OverflowCoordinator, call: OverflowExtractionCall, policy: str
) -> None:
    """Restart context-only work; never relabel old receipts or refund quota.

    A missing legacy instruction witness cannot prove a context-only change,
    and changed instructions stay held. A context-only change abandons an open
    ``active_child`` along with the child mapping, so its chunk reruns under
    the current context:

    - The child's key hashes its seed messages, context included, so the open
      child cannot be continued under the current call, and finishing it under
      its old binding would leave one child pinned to a stale policy, which
      ``_saved_raw_candidates`` refuses on every later replay.
    - Nothing is published before the window commit. Profile batches held in
      ``active_child`` are dropped with it, and only the rerun child's output
      is written, so no profile is written twice.
    - Attempts already spent stay in the manifest, completed receipts stay
      immutable, and ``require_remaining_work`` charges the rerun against the
      same attempt budget. Only the abandoned child's own step allowance
      starts over, as it does for any rerun chunk.

    A continuation that involves human answers stays held: a ``waiting_child``,
    any ``answer_witnesses``/``answer_dependencies`` on the window, or any
    tool dependency of the parent run. A pending question is a
    ``_run_tool_dependencies`` row of the parent run that window finalization
    would still wait on, and answers are recorded per window, not per child,
    so the answers only the abandoned child used cannot be told apart from the
    ones the rerun relies on at publication.
    """
    checkpoint = coordinator.checkpoint
    previous = checkpoint.get("extraction_policy")
    instructions = _instruction_contract(coordinator, call)
    saved_instructions = checkpoint.get("extraction_instruction_contract")
    if saved_instructions is not None and saved_instructions != instructions:
        raise ExtractionInputIntegrityError("Extraction instructions changed")
    changed = previous != policy
    if previous is not None and changed:
        if instructions is None or saved_instructions != instructions:
            raise ExtractionInputIntegrityError(
                "Extraction policy changed after checkpoint"
            )
        if checkpoint.get("active_child") or checkpoint.get("waiting_child"):
            # The parent's tool dependency is committed before the child saves
            # ``waiting_child``, so a question asked just before an interrupted
            # turn shows only in storage.
            if (
                checkpoint.get("waiting_child")
                or checkpoint.get("answer_witnesses")
                or checkpoint.get("answer_dependencies")
                or coordinator.saved_run is None
                or coordinator.storage.list_run_tool_dependencies(
                    coordinator.saved_run.id
                )
            ):
                raise ExtractionInputIntegrityError(
                    "Extraction context changed during a continuation with "
                    "human answers"
                )
            active: dict[str, Any] = checkpoint.pop("active_child")
            batches = active.get("profile_batches") or {}
            _ops_logger.warning(
                "event=extraction_continuation_abandoned window_id=%s kind=%s "
                "steps_remaining=%s batch_profiles=%d old_policy=%s new_policy=%s",
                coordinator.window.window_id,
                coordinator.window.kind,
                active.get("max_steps_remaining"),
                len(batches.get("profiles") or []),
                (previous or "")[:12],
                policy[:12],
            )
        # Old outputs stay immutable and content-addressed in completed_steps.
        # Removing only the active mapping makes every affected chunk runnable;
        # require_remaining_work below still charges the original attempt budget.
        checkpoint.pop("extraction_children", None)
    checkpoint["extraction_policy"] = policy
    if instructions is not None and saved_instructions is None:
        checkpoint["extraction_instruction_contract"] = instructions
        changed = True
    if changed:
        coordinator.save_checkpoint(checkpoint)


def extract_overflow_window(
    *,
    coordinator: OverflowCoordinator,
    client: LiteLLMClient,
    build_call: Callable[[], OverflowExtractionCall],
    execute_call: Callable[[OverflowExtractionCall], AgentRunResult],
    final_validator: Callable[[BaseModel], Sequence[str]] | None,
) -> AgentRunResult:
    """No child can finalize; every original chunk precedes reconciliation."""
    prepared = coordinator.require_prepared()
    field = "profiles" if coordinator.window.kind == "profile" else "playbooks"
    saved_run = coordinator.saved_run
    if saved_run is not None and saved_run.committed_output is not None:
        return _recover_saved_output(coordinator, build_call, final_validator)
    candidates: list[dict[str, Any]] = []
    carried = {}
    coordinator.carried_source_spans = None
    models: dict[str, ModelProvenance] = {}
    schema: type[BaseModel] | None = None
    policy_key: str | None = None
    for index, chunk in enumerate(prepared.chunks):
        with present_extraction_chunk(prepared, chunk, coordinator.record):
            call = build_call()
            if schema is not None and schema is not call.schema:
                raise ExtractionInputIntegrityError(
                    "Extraction schema changed between chunks"
                )
            schema = call.schema
            current_policy = _extraction_policy(coordinator, call)
            if policy_key is not None and policy_key != current_policy:
                raise ExtractionInputIntegrityError(
                    "Extraction policy changed after checkpoint"
                )
            _pin_extraction_policy(coordinator, call, current_policy)
            policy_key = current_policy
            coordinator.require_remaining_work(
                coordinator.unfinished_extraction_chunks(prepared, start=index)
            )
            result = execute_call(call)
            if (
                result.output is not None
                and call.validator is not None
                and call.validator(result.output)
            ):
                raise ProviderRequestGuardError(
                    "Extraction child lacks visible original evidence"
                )
            if result.output is not None:
                presentation = current_overflow_presentation.get()
                if presentation is None:
                    raise ExtractionInputIntegrityError(
                        "Extraction child presentation is unavailable"
                    )
                spans = _candidate_source_spans(
                    result.output.model_dump(mode="json").get(field) or [],
                    field,
                    presentation.visible_spans,
                )
                carried.update({span.evidence_ref: span for span in spans})
        if result.output is None:
            raise ProviderRequestGuardError("Extraction chunk lacks completed output")
        authored = result.candidate_provenance or []
        for index, candidate in enumerate(
            result.output.model_dump(mode="json").get(field) or []
        ):
            candidates.append(candidate)
            models.setdefault(
                coordinator.candidate_key(candidate),
                authored[index]
                if index < len(authored)
                else result.model_provenance or ModelProvenance(),
            )
    if schema is None:
        raise ExtractionInputIntegrityError("Extraction has no prepared chunks")
    protected, protected_spans = protected_quote_view(prepared, coordinator.record)
    coordinator.carried_source_spans = (*carried.values(), *protected_spans)

    def validate_final(output: BaseModel) -> Sequence[str]:
        return [
            *(final_validator(output) if final_validator is not None else []),
            *_carried_evidence_errors(
                output,
                field=field,
                candidates=candidates,
                protected=protected,
                protected_spans=protected_spans,
            ),
        ]

    if not candidates:
        output = schema.model_validate({field: []})
        provenance = ModelProvenance()
    elif len(prepared.chunks) == 1:
        output = read_saved_structured_output(schema, {field: candidates})
        provenance = next(iter(models.values()))
    else:
        messages = [
            {
                "role": "system",
                "content": (
                    "Reconcile source-grounded extraction candidates from a fully scanned window. "
                    "Preserve distinct supported lessons, scoped approvals, contradictions and uncertainty. "
                    "Merge exact duplicates and compatible partial lessons only when original quoted evidence supports every clause. "
                    "Do not invent evidence, widen permission, turn reported success into observed success, or discard a supported lesson merely to shorten output. "
                    "Return the supplied extraction schema. Cite only original evidence references/quotations already carried by candidates or protected context."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "protected_record": protected.model_dump(mode="json"),
                        "human_answers": coordinator.checkpoint.get(
                            "answer_witnesses", {}
                        ),
                        "candidates": candidates,
                        **protected_source_origins(
                            prepared,
                            protected,
                            source_spans=coordinator.carried_source_spans or (),
                        ),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            },
        ]
        key = coordinator.step_key(
            "reconcile-paged-v1"
            if schema is StructuredProfilesOutput
            else "reconcile-v1",
            {"messages": messages, "schema": schema.model_json_schema()},
        )
        saved = coordinator.completed_step(key)
        if saved is None:
            output, provenance = _request_reconciliation(
                coordinator, client, key, messages, schema, validate_final
            )
            coordinator.complete_step(key, output.model_dump(mode="json"), provenance)
        else:
            output = read_saved_structured_output(schema, saved["output"])
            provenance = ModelProvenance(**saved["model_provenance"])
    if validate_final(output):
        raise ProviderRequestGuardError("Reconciled candidates lack original evidence")
    checkpoint = coordinator.checkpoint
    checkpoint["candidate_models"] = {
        coordinator.candidate_key(candidate): asdict(
            models.get(coordinator.candidate_key(candidate), provenance)
        )
        for candidate in output.model_dump(mode="json").get(field) or []
    }
    checkpoint["source_coverage"] = [
        coordinator.candidate_key(chunk.text) for chunk in prepared.chunks
    ]
    checkpoint["stage"] = "extracted"
    checkpoint.pop("reconcile_batches", None)
    coordinator.save_checkpoint(checkpoint)
    run_id = f"window:{coordinator.window.window_id}"
    envelope = encode_committed_output(output, provenance)
    from reflexio.server.services.durable_learning.user_lease import (
        owned_agent_run_write,
    )

    if coordinator.saved_run is None:
        raise ProviderRequestGuardError("Extraction parent execution unavailable")
    with owned_agent_run_write(coordinator.storage, coordinator.saved_run):
        coordinator.storage.fence_user_extraction(
            coordinator.window.user_id, coordinator.token
        )
        coordinator.storage.validate_extraction_source_digest(
            coordinator.window, coordinator.source_digest
        )
        stored = coordinator.storage.update_agent_run_status(
            run_id,
            AgentRunStatus.AGENT_COMPLETED,
            committed_output=envelope,
            expected_statuses=(AgentRunStatus.RUNNING, AgentRunStatus.FAILED),
        )
    if stored is None:
        raise ProviderRequestGuardError("Extraction parent completion lost ownership")
    coordinator.saved_run = stored
    payload, observed = decode_committed_output(envelope)
    return AgentRunResult(
        run_id=run_id,
        output=read_saved_structured_output(schema, payload),
        pending_tool_call_ids=[],
        messages=[],
        trace=ToolLoopTrace(finished=True),
        finished_reason="structured_output",
        model_provenance=observed,
        execution_run=stored,
    )


def _request_reconciliation(
    coordinator: OverflowCoordinator,
    client: LiteLLMClient,
    key: str,
    messages: list[dict[str, Any]],
    schema: type[BaseModel],
    validate_final: Callable[[BaseModel], Sequence[str]],
) -> tuple[BaseModel, ModelProvenance]:
    """Ask for the reconciled set; profiles are written in bounded pages."""
    if schema is StructuredProfilesOutput:
        # Attributed as one step, as before, so a replay of the saved step
        # attributes its profiles exactly as the fresh run did.
        return _reconcile_profile_pages(
            coordinator, client, key, messages, validate_final
        )
    coordinator.require_remaining_work(1)
    response = client.generate_chat_response_with_provenance(
        messages=messages,
        model_role=ModelRole.EXTRACTION_AGENT,
        response_format=schema,
        structured_output_validator=validate_final,
    )
    if not isinstance(response.value, schema):
        raise ProviderRequestGuardError("Reconciliation lacks structured output")
    if validate_final(response.value):
        raise ProviderRequestGuardError(
            "Reconciled candidates exceed their carried evidence"
        )
    return response.value, response.provenance


def _reconcile_profile_pages(
    coordinator: OverflowCoordinator,
    client: LiteLLMClient,
    key: str,
    messages: list[dict[str, Any]],
    validate_final: Callable[[BaseModel], Sequence[str]],
) -> tuple[BaseModel, ModelProvenance]:
    """Write the reconciled profiles in bounded pages (``profile_write_batches``).

    One reply grows with the reconciled set, and a reply cut off by its output
    limit parses as only the profiles that fit, so a single request silently
    drops the rest (#1271). Each page carries the unchanged reconciliation
    request plus the chunk children's paging instruction. The page state is
    saved under ``reconcile_batches`` after every accepted page or shrink, so a
    retried window resumes it and never re-requests a page it holds.
    """
    saved = coordinator.checkpoint.get("reconcile_batches")
    # State of another request (the candidates or prompt changed) does not apply.
    batches = ProfileWriteBatches.restore(
        saved["state"] if isinstance(saved, dict) and saved.get("key") == key else None
    )
    provenance: ModelProvenance | None = None
    while True:
        coordinator.require_remaining_work(1)
        try:
            response = client.generate_chat_response_with_provenance(
                messages=[*messages, *batches.request_suffix()],
                model_role=ModelRole.EXTRACTION_AGENT,
                response_format=StructuredProfilesOutput,
                structured_output_validator=validate_final,
                # Replaces only the provider default (MiniMax: 8,192); an
                # operator-configured cap still wins.
                provider_default_max_tokens=PROFILE_WRITE_MAX_TOKENS,
            )
        except Exception as error:
            # A page cut off with nothing salvaged asks for fewer profiles. At a
            # single profile the error is the window's ordinary retry, which the
            # coordinator's truncated-request guard bounds.
            if batches.size == 1 or not output_was_truncated(error):
                raise
            batches.shrink()
            _save_reconcile_batches(coordinator, key, batches)
            continue
        if not isinstance(response.value, StructuredProfilesOutput):
            raise ProviderRequestGuardError("Reconciliation lacks structured output")
        if validate_final(response.value):
            raise ProviderRequestGuardError(
                "Reconciled candidates exceed their carried evidence"
            )
        provenance = response.provenance
        cut_off = response.finish_reason == "length"
        finished = batches.accept(response.value, provenance, cut_off=cut_off)
        if cut_off:
            batches.shrink()
        _ops_logger.info(
            "event=reconcile_profile_batch window_id=%s batch=%d returned=%d "
            "cut_off=%s total=%d next_size=%d finished=%s",
            coordinator.window.window_id,
            batches.batches,
            batches.last_returned,
            cut_off,
            len(batches.profiles),
            batches.size,
            finished,
        )
        if finished:
            output, provenance, _ = batches.completion(validate_final, provenance)
            return output, provenance
        _save_reconcile_batches(coordinator, key, batches)


def _save_reconcile_batches(
    coordinator: OverflowCoordinator, key: str, batches: ProfileWriteBatches
) -> None:
    checkpoint = coordinator.checkpoint
    checkpoint["reconcile_batches"] = {"key": key, "state": batches.snapshot()}
    coordinator.save_checkpoint(checkpoint)


def _extraction_policy(
    coordinator: OverflowCoordinator, call: OverflowExtractionCall
) -> str:
    """Use the same complete prompt contract for fresh and cached output."""
    presentation = current_overflow_presentation.get()
    if presentation is None or not presentation.is_present_in(call.messages):
        raise ExtractionInputIntegrityError("Extraction template omits prepared source")
    return coordinator.step_key(
        "extraction-policy-v1",
        {
            "messages": _stable_messages(call.messages, presentation.text),
            "schema": call.schema.model_json_schema(),
        },
    )


def _stable_messages(
    messages: list[dict[str, Any]], frame: str
) -> list[dict[str, Any]]:
    """Remove only the complete prepared frame from text or multimodal content."""
    variants = (frame, json.dumps(frame, ensure_ascii=False)[1:-1])

    def normalize(value: str) -> str:
        for variant in variants:
            value = value.replace(variant, "<prepared-source>")
        return value

    stable = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            content = normalize(content)
        elif isinstance(content, list):
            content = [
                {**part, "text": normalize(part["text"])}
                if isinstance(part, dict) and isinstance(part.get("text"), str)
                else part
                for part in content
            ]
        stable.append({**message, "content": content})
    return stable
