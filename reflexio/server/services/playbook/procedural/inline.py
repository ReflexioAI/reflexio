"""Inline/manual adapter using the existing retained-output publication owner."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from typing import Any

from reflexio.server.llm._litellm_types import (
    ExtractionInputIntegrityError,
    ProviderRequestGuardError,
)
from reflexio.server.llm.token_accounting import sum_trace_tokens
from reflexio.server.llm.tools import ToolLoopResult, describe_tool_loop_error
from reflexio.server.services.deferred_learning_plan import (
    ExtractorBookmarkPosition,
    PlaybookWritePlan,
)
from reflexio.server.services.extraction.agent_run_records import (
    build_extractor_agent_run_record,
)
from reflexio.server.services.extraction.history_inputs import (
    HistoricalInputs,
    history_from_output,
)
from reflexio.server.services.extraction.prior_answer_search import (
    MAX_KNOWLEDGE_QUERY_CHARS,
)
from reflexio.server.services.extraction.resumable_agent import (
    AgentRunResult,
    ResumableExtractionAgent,
    decode_committed_output,
)
from reflexio.server.services.extraction.source_inputs import (
    capture_source_inputs,
    require_source_inputs,
)
from reflexio.server.services.extractor_config_utils import get_extractor_name
from reflexio.server.services.playbook.components.consolidator import (
    PlaybookConsolidator,
)
from reflexio.server.services.playbook.components.overflow_evidence import (
    historical_playbook_digest,
)
from reflexio.server.services.playbook.playbook_service_utils import (
    build_playbook_prompt_context,
)
from reflexio.server.services.storage.storage_base import (
    AgentRunRecord,
    build_scope_hash,
)
from reflexio.server.services.write_plan_codec import (
    decode_write_plan,
    encode_write_plan,
)

from .continuation import ContinuingClient
from .input_scope import native_display_fields
from .library import cached_holders, live_name_holders
from .models import Input, Source
from .native import ProceduralOutput, receipt_to_plan
from .workflow import VERSION, digest, run_pipeline


def retained_plan(run: AgentRunRecord) -> PlaybookWritePlan | None:
    """Validate the exact retained inline result; callers still own publication."""
    if (
        run.binding.extractor_kind != "playbook"
        or run.generation_request_snapshot.get("output_schema_name")
        != ProceduralOutput.__name__
        or not isinstance(run.committed_output, dict)
    ):
        raise ExtractionInputIntegrityError(
            "Procedural inline output schema unavailable"
        )
    raw, provenance = decode_committed_output(run.committed_output)
    output = ProceduralOutput.model_validate(raw)
    publication = run.committed_output.get("publication", {})
    sources = publication.get("source_inputs")
    require_source_inputs(sources, run)
    history = history_from_output(run.committed_output)
    if (
        output.source_digest != build_scope_hash(sources)
        or output.source_coverage != [output.source_digest]
        or output.historical_playbooks != history.playbooks
        or output.plan_sha256 != digest(output.write_plan)
        or set(output.receipt["old_state"]) != set(history.playbooks)
    ):
        raise ExtractionInputIntegrityError(
            "Procedural inline input/plan binding changed"
        )
    plan = decode_write_plan(output.write_plan, "playbook")
    if plan is not None and not isinstance(plan, PlaybookWritePlan):
        raise ExtractionInputIntegrityError("Unexpected procedural plan kind")
    settings = run.service_config_snapshot
    if not isinstance(settings, dict):
        raise ExtractionInputIntegrityError(
            "Procedural publication settings unavailable"
        )
    if plan is not None and (
        plan.output_pending_status != settings.get("output_pending_status", False)
        or plan.skip_aggregation != settings.get("skip_aggregation", False)
    ):
        raise ExtractionInputIntegrityError("Procedural publication options changed")
    expected = receipt_to_plan(
        output.receipt,
        user_id=run.binding.user_id or "",
        agent_version=run.binding.agent_version or "",
        request_id=run.binding.request_id,
        source=run.binding.source,
        output_pending_status=plan.output_pending_status if plan else False,
        skip_aggregation=plan.skip_aggregation if plan else False,
        provenance=provenance,
    )
    if (plan is None) != (expected is None):
        raise ExtractionInputIntegrityError("Procedural plan completeness changed")
    if plan is not None and expected is not None:
        # Embeddings/timestamps belong to native preparation. Every business
        # field, consumed identity and lineage remains the reviewed value.
        def business(value: PlaybookWritePlan) -> dict[str, Any]:
            encoded = encode_write_plan(value)
            if encoded is None:
                raise ExtractionInputIntegrityError(
                    "Procedural business plan unavailable"
                )
            for row in encoded["new_playbooks"]:
                if row["user_playbook_id"] not in (None, 0):
                    raise ExtractionInputIntegrityError(
                        "Procedural output already has a stored identity"
                    )
                row.pop("embedding", None)
                row.pop("created_at", None)
            return encoded

        if business(plan) != business(expected):
            raise ExtractionInputIntegrityError(
                "Procedural saved rows differ from reviewed result"
            )
    return plan


def reviewed_plan_payload(plan: PlaybookWritePlan | None) -> dict[str, Any] | None:
    """Native preparation may add vectors, never rewrite reviewed business data."""
    value = encode_write_plan(plan)
    if value is not None:
        for row in value["new_playbooks"]:
            row.pop("embedding", None)
    return value


def run_inline(extractor: Any, groups: list[Any]) -> AgentRunResult:
    """Retain source, history and reviewed native plan before inline publication."""
    storage = extractor.request_context.storage
    if storage is None:
        raise ExtractionInputIntegrityError("Procedural extraction requires storage")
    current = extractor.service_config
    run = build_extractor_agent_run_record(
        org_id=extractor.request_context.org_id,
        extractor_kind="playbook",
        user_id=current.user_id,
        generation_request_id=current.request_id,
        agent_version=current.agent_version,
        source=current.source,
        request_interaction_data_models=groups,
        extractor_config=extractor.config,
        service_config=current,
        agent_context=extractor.agent_context,
        output_schema_name=ProceduralOutput.__name__,
    )
    window_id = getattr(current, "extraction_window_id", None)
    if window_id is not None:
        run = replace(run, id=f"window:{window_id}")
    if window_id is not None:
        from reflexio.server.services.extraction.input_preparation import (
            prepare_initial_extraction_input,
        )
        from reflexio.server.services.extraction.overflow_coordinator import (
            OverflowCoordinator,
        )

        from .native import KEY, initial_contract

        prepared, chunk_tokens = prepare_initial_extraction_input(
            groups, user_id=current.user_id
        )
        manifest = OverflowCoordinator.initial_manifest(prepared.source_digest)
        manifest.update(
            {
                "preparation_version": 5,
                "input_chunk_tokens": chunk_tokens,
                "chunk_digests": [
                    OverflowCoordinator.candidate_key(chunk.text)
                    for chunk in prepared.chunks
                ],
            }
        )
        descriptor = initial_contract(run)
        descriptor["adapter"] = "inline"
        manifest["checkpoint"][KEY] = descriptor
        run.generation_request_snapshot["overflow"] = manifest
    sources = capture_source_inputs(storage, run, groups)
    context = build_playbook_prompt_context(groups, label_turns=True)
    visible = {
        row.interaction_id: list(row.evidence_texts)
        for row in context.evidence_sources.values()
        if row.evidence_texts
    }
    if not any(piece.strip() for pieces in visible.values() for piece in pieces):
        # Keep blank pieces byte-exact when useful text is also present, but a
        # wholly blank projection contains nothing for a model to read.
        visible = {}
    originals = {
        row.interaction_id: (row, group.request)
        for group in groups
        for row in group.interactions
    }
    query = "\n\n".join(piece for pieces in visible.values() for piece in pieces)[
        -MAX_KNOWLEDGE_QUERY_CHARS:
    ]
    from reflexio.models.api_schema.domain.entities import UserPlaybook

    known = storage.get_agent_run(run.id) if window_id is not None else None
    checkpoint = (
        known.generation_request_snapshot.get("procedural_execution") if known else None
    )
    old = (
        [UserPlaybook.model_validate(row) for row in checkpoint["contract"]["existing"]]
        if checkpoint is not None
        else (
            PlaybookConsolidator(
                extractor.request_context,
                extractor.client,
                extractor.config.deduplication_config,
            ).retrieve_existing_playbooks(
                [
                    UserPlaybook(
                        user_id=current.user_id,
                        agent_version=current.agent_version,
                        request_id=current.request_id,
                        trigger=query,
                    )
                ],
                user_id=current.user_id,
                agent_version=current.agent_version,
            )
            if visible
            else []
        )
    )
    history = HistoricalInputs(
        playbooks={
            str(row.user_playbook_id): historical_playbook_digest(row) for row in old
        }
    )
    data = Input(
        owner=current.user_id,
        sources=[
            Source(
                interaction_id=row.interaction_id,
                request_id=row.request_id,
                owner=current.user_id,
                role=row.role,
                request_source=row.request_source or "",
                text="\n\n".join(visible[row.interaction_id]),
                created_at=originals[row.interaction_id][0].created_at,
                request_created_at=originals[row.interaction_id][1].created_at,
                piece_fields=native_display_fields(originals[row.interaction_id][0])
                if any(
                    field != "content"
                    for field in native_display_fields(originals[row.interaction_id][0])
                )
                else None,
            )
            for row in context.evidence_sources.values()
            if row.interaction_id in visible
        ],
        existing=[row.model_dump(mode="json", exclude={"embedding"}) for row in old],
        agent_context=extractor.agent_context,
        definition=extractor.config.extraction_definition_prompt
        or "Extract useful supported procedural guidance.",
        tool_context="",
    )
    stage_client = ContinuingClient(
        extractor.client, extractor.default_generation_model_name
    )

    def execute(_run: AgentRunRecord) -> ToolLoopResult:
        try:
            stage_client.bind(
                storage,
                _run,
                {
                    "method": VERSION,
                    "source_inputs": sources,
                    "history": asdict(history),
                    "input_sha256": digest(
                        {
                            "input": data.model_dump(mode="json"),
                            "source_fields": [
                                source.piece_fields for source in data.sources
                            ],
                            "visible": visible,
                        }
                    ),
                    "existing": data.existing,
                    "profiles": stage_client.profiles,
                    "model_ladders": stage_client.model_ladders,
                    "request_contracts": stage_client.request_contracts,
                },
            )
            receipt = run_pipeline(
                data,
                visible,
                stage_client,
                cached_holders(
                    lambda: deepcopy(stage_client.checkpoint.get("live_holders", {})),
                    lambda value: stage_client.retain("live_holders", value),
                    lambda names: live_name_holders(
                        storage,
                        user_id=current.user_id,
                        agent_version=current.agent_version,
                        names=names,
                        retrieved={row["user_playbook_id"] for row in data.existing},
                    ),
                ),
            )
            plan = receipt_to_plan(
                receipt,
                user_id=current.user_id,
                agent_version=current.agent_version,
                request_id=current.request_id,
                source=current.source,
                output_pending_status=getattr(current, "output_pending_status", False),
                skip_aggregation=getattr(current, "skip_aggregation", False),
                provenance=stage_client.latest_provenance,
            )
            encoded = encode_write_plan(plan)
            source_digest = build_scope_hash(sources)
            output = ProceduralOutput(
                source_digest=source_digest,
                source_coverage=[source_digest],
                historical_playbooks=history.playbooks,
                receipt=receipt,
                write_plan=encoded,
                plan_sha256=digest(encoded),
            )
            stage_client.trace.finished = True
            return ToolLoopResult(
                ctx=None,
                trace=stage_client.trace,
                finished_reason="structured_output",
                structured_output=output,
                provenance=stage_client.latest_provenance,
            )
        except ExtractionInputIntegrityError:
            raise
        except ProviderRequestGuardError as error:
            if window_id is not None:
                raise
            # Manual UUID operations have no background continuation owner.
            # Retain the partial checkpoint as a failed operation, never a
            # completed NOOP or an automatically reissued request.
            return ToolLoopResult(
                ctx=None,
                trace=stage_client.trace,
                finished_reason="error",
                error=error,
                error_type=type(error).__name__,
                error_detail="procedural_provider_interrupted",
            )
        except Exception as error:
            # Same type-only classification as the tool loop, so the failure
            # label names the cause (class and kind) without tenant text.
            error_type, error_detail = describe_tool_loop_error(error)
            return ToolLoopResult(
                ctx=None,
                trace=stage_client.trace,
                finished_reason="error",
                error=error,
                error_type=error_type,
                error_detail=error_detail,
            )

    return ResumableExtractionAgent(client=extractor.client, storage=storage).start(
        run=run,
        publication_origin="initial_window"
        if window_id is not None
        else "initial_inline",
        bookmark_position=ExtractorBookmarkPosition(
            get_extractor_name(extractor.config),
            [item.interaction_id for group in groups for item in group.interactions],
            max(item.created_at for group in groups for item in group.interactions),
            current.user_id,
        )
        if window_id is None
        else None,
        messages=[],
        history_inputs=history,
        output_schema=ProceduralOutput,
        source_inputs=sources,
        workflow=execute,
    )


def extract_inline(extractor: Any, groups: list[Any]) -> list[Any]:
    """Expose normal extraction metadata through the existing extractor outcome."""
    result = run_inline(extractor, groups)
    extractor._last_resumable_run_id = result.run_id
    extractor._last_resumable_run = result.execution_run
    extractor._last_resumable_token_totals = sum_trace_tokens(result.trace)
    extractor._last_model_provenance = result.model_provenance
    if result.output is None or result.execution_run is None:
        # Error trackers group by message: name the cause, never tenant text.
        raise RuntimeError(
            f"Procedural playbook extraction did not complete: {result.failure_label}"
        ) from result.error
    plan = retained_plan(result.execution_run)
    return plan.new_playbooks if plan is not None else []
