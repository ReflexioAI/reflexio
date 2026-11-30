"""Should-run precheck helpers for ``BaseGenerationService`` (Tier-1b decomposition).

``ShouldRunPrecheckMixin`` holds the pre-extraction ``should_run`` gate and its
template hooks: ``_should_run_before_extraction`` (the gate), the overridable
``_build_should_run_prompt`` / ``_collect_scoped_interactions_for_precheck`` /
``_get_precheck_interaction_query_kwargs`` hooks, and ``_resolve_should_run_model``
(the enterprise string-path patch target — it stays MRO-resolvable on the base
because the base is ahead of this mixin in every subclass MRO and the module path
``base_generation_service`` + the ``BaseGenerationService`` class name are unchanged).

``_collect_scoped_interactions_for_precheck`` writes ``self._last_precheck_sessions``
— the Precheck→Billing (INV-3) seam that ``_extraction_input_text`` later reads. The
cheap pre-filter helper ``_cheap_should_run_reject`` remains a module function in
``base_generation_service`` (tests pin it there); the gate imports it function-locally
to avoid a circular import and to keep the ``base_generation_service`` string-path
patch effective. Method bodies are moved verbatim from the former monolithic
``base_generation_service.py``.
"""

import logging
import time
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from reflexio.models.api_schema.internal_schema import RequestInteractionDataModel
from reflexio.models.extraction_window import ExtractionWindow
from reflexio.server.api_endpoints.request_context import RequestContext
from reflexio.server.env_utils import env_bool
from reflexio.server.llm.input_budget import model_input_budget
from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.services.extractor_config_utils import get_extractor_name
from reflexio.server.services.extractor_interaction_utils import (
    get_effective_source_filter,
)
from reflexio.server.services.service_utils import log_llm_messages, log_model_response
from reflexio.server.services.storage.storage_base import BaseStorage

logger = logging.getLogger(__name__)

TExtractorConfig = TypeVar("TExtractorConfig")
TGenerationServiceConfig = TypeVar("TGenerationServiceConfig")


class ShouldRunPrecheckMixin(Generic[TExtractorConfig, TGenerationServiceConfig]):  # noqa: UP046
    """Pre-extraction ``should_run`` gate + precheck template hooks.

    Mixed into ``BaseGenerationService`` ahead of ``ABC``; the per-run ``self``
    attributes these methods read (``service_config``, ``storage``, ``client``,
    ``request_context``, ``_last_precheck_sessions``) are initialised on the base
    ``__init__`` — the annotation-only stubs below give pyright the types without
    introducing shared class-level mutable state.
    """

    # Annotation-only stubs for base-owned attributes these helpers read (init'd in
    # the base ``__init__``). NEVER assign here — a class-level default would be a
    # shared-state footgun on a mixin.
    service_config: TGenerationServiceConfig | None
    storage: BaseStorage | None
    client: LiteLLMClient
    request_context: RequestContext
    # The Precheck→Billing (INV-3) seam: written by
    # ``_collect_scoped_interactions_for_precheck``, read by ``_extraction_input_text``.
    _last_precheck_sessions: list[Any] | None
    # The specific reason this gate skipped, when it is more precise than the
    # caller's generic ``should_skip``. Read via ``getattr`` by the caller, since
    # a subclass may override the gate entirely and never set it.
    _last_gate_skip_outcome: str | None

    if TYPE_CHECKING:
        # Abstract on the base ABC (stays there per SINK-2); declared here type-only
        # so pyright can resolve the ``self._get_service_name()`` call. No runtime
        # attribute is added, so ``__abstractmethods__`` is unaffected.
        def _get_service_name(self) -> str: ...
        def _get_extraction_window(self) -> ExtractionWindow: ...

    def _should_run_before_extraction(self, extractor_config: TExtractorConfig) -> bool:
        """
        Pre-extraction check called before extractor execution.

        Template method that:
        1. Skips for non-auto runs and mock mode
        2. Returns True immediately when service_config.force_extraction=True
           (bypasses cheap pre-filter and LLM should_run vote)
        3. Collects scoped interactions via _collect_scoped_interactions_for_precheck
        4. Delegates prompt building to _build_should_run_prompt (subclass hook)
        5. Makes a single LLM call to determine if extraction should proceed

        Override _build_should_run_prompt in subclasses to provide service-specific
        criteria and prompt construction. Default returns True (always run) when
        no prompt hook is provided.

        Args:
            extractor_config: Enabled extractor config that will be run

        Returns:
            bool: True if extraction should proceed, False to skip
        """
        # Cleared on every entry: a value left over from an earlier call would
        # mislabel this decision.
        self._last_gate_skip_outcome = None

        # Skip for non-auto runs (rerun/manual flows always run)
        if not getattr(self.service_config, "auto_run", True):
            return True

        # Skip for mock mode
        if env_bool("MOCK_LLM_RESPONSE", default=False):
            return True

        # `force_extraction=True` is the caller's explicit "no gates" signal —
        # corrections, manual /learn, anything time-sensitive. Bypass the
        # cheap pre-filter (slash-only / too-short rejects) and the LLM
        # should_run vote so the extractor always runs on this batch.
        if getattr(self.service_config, "force_extraction", False):
            return True

        if self._skip_eligibility_check():
            logger.info(
                "Eligibility model is bypassed for %s",
                self._get_service_name(),
            )
            return True

        # Collect scoped interactions
        session_data_models, scoped_config = (
            self._collect_scoped_interactions_for_precheck(extractor_config)
        )
        if not session_data_models:
            logger.info(
                "No interactions found for consolidated should_generate check for %s",
                self._get_service_name(),
            )
            return False

        from reflexio.server.services.extraction.chunk_gate import (
            judge_extraction_chunks,
        )
        from reflexio.server.services.extraction.overflow_coordinator import (
            current_overflow_coordinator,
        )

        coordinator = current_overflow_coordinator.get()
        if coordinator is not None:
            prepared = coordinator.require_prepared()
            return judge_extraction_chunks(
                coordinator=coordinator,
                prepared=prepared,
                record=coordinator.record,
                client=self.client,
                model=self._resolve_should_run_model(),
                build_prompt=lambda: self._build_should_run_prompt(
                    scoped_config, session_data_models
                ),
                minimum_after_positive=len(prepared.chunks) + 3,
            )

        # Cheap pre-filter: apply user-text-only heuristics (slash-commands,
        # extractor-prompt echoes) without burning a 5–7s LLM
        # call. Batches with no non-empty user text bypass these heuristics;
        # stride/window eligibility was already evaluated independently.
        from reflexio.server.services.base_generation_service import (
            _cheap_should_run_reject,
        )

        reject_reason = _cheap_should_run_reject(session_data_models)
        if reject_reason is not None:
            logger.info(
                "Cheap pre-filter rejected %s should_run: reason=%s identifier=%s",
                self._get_service_name(),
                reject_reason,
                getattr(self.service_config, "user_id", None) or "unknown",
            )
            # Report WHICH heuristic rejected, not just that we skipped: the
            # caller's bare ``should_skip`` cannot distinguish "the cheap
            # pre-filter rejected on slash-command turns" from "the LLM
            # gate voted no", and the cheap path never reaches the LLM so there
            # is no token spend to infer it from either.
            #
            # Handed to the caller rather than emitted here, deliberately. The
            # caller records an outcome for this return unconditionally, so
            # emitting our own would produce TWO events for one decision -- and
            # the second would read as an LLM verdict that never happened,
            # double-counting the skip in exactly the metric this exists to
            # make trustworthy.
            self._last_gate_skip_outcome = f"skip_cheap_{reject_reason}"
            return False

        # Build prompt via subclass hook
        prompt = self._build_should_run_prompt(scoped_config, session_data_models)
        if not prompt:
            return True  # No prompt means no check needed, proceed

        # Resolve model and make LLM call
        should_run_model = self._resolve_should_run_model()
        identifier = getattr(self.service_config, "user_id", None) or "unknown"
        try:
            should_start = time.perf_counter()
            logger.info(
                "event=consolidated_should_run_start service=%s identifier=%s model=%s extractor=%s",
                self._get_service_name(),
                identifier,
                should_run_model,
                get_extractor_name(extractor_config),
            )
            log_llm_messages(
                logger,
                "Should extract check",
                [{"role": "user", "content": prompt}],
            )

            with model_input_budget():
                content = self.client.generate_chat_response(
                    messages=[{"role": "user", "content": prompt}],
                    model=should_run_model,
                )
            log_model_response(
                logger,
                f"Consolidated {self._get_service_name()} should_run response",
                content,
            )
            if not isinstance(content, str) or content.strip().lower() not in {
                "true",
                "false",
            }:
                raise ValueError("Extraction gate returned no valid boolean decision")
            decision = content.strip().lower() == "true"
            logger.info(
                "event=consolidated_should_run_end service=%s identifier=%s elapsed_seconds=%.3f decision=%s",
                self._get_service_name(),
                identifier,
                time.perf_counter() - should_start,
                decision,
            )
            return decision
        except Exception as exc:
            from reflexio.server.services.durable_learning.learning_admission import (
                learning_transition_is_held,
            )

            if (
                learning_transition_is_held(exc)
                or getattr(self.service_config, "window_interactions", None) is not None
            ):
                raise
            logger.error(
                "Consolidated should_generate check failed for %s: %s, defaulting to run",
                self._get_service_name(),
                str(exc),
            )
            return True

    def _build_should_run_prompt(
        self,
        scoped_config: TExtractorConfig,  # noqa: ARG002
        session_data_models: list[RequestInteractionDataModel],  # noqa: ARG002
    ) -> str | None:
        """
        Build the prompt for the consolidated should_run LLM check.

        Override in subclasses to provide service-specific criteria building
        and prompt rendering. Return None if no check is needed (always proceed).

        Args:
            scoped_config: Extractor config that had scoped interactions
            session_data_models: Deduplicated request interaction data models

        Returns:
            Optional[str]: The rendered prompt string, or None to skip the check
        """
        return None

    def _collect_scoped_interactions_for_precheck(
        self, extractor_config: TExtractorConfig
    ) -> tuple[list[RequestInteractionDataModel], TExtractorConfig]:
        """
        Collect interactions for consolidated pre-check using extractor-scoped filters.

        Mirrors each extractor's source/window scope so the consolidated gate
        does not skip valid extraction because of an unrelated fixed interaction slice.

        Args:
            extractor_config: Enabled extractor config after request-level filtering

        Returns:
            tuple: (session data models, extractor config)
        """
        explicit = getattr(self.service_config, "window_interactions", None)
        if explicit is not None:
            self._last_precheck_sessions = explicit
            return explicit, extractor_config

        extra_kwargs = self._get_precheck_interaction_query_kwargs()

        should_skip, effective_source = get_effective_source_filter(
            extractor_config, getattr(self.service_config, "source", None)
        )
        if should_skip:
            # Stash for the billing path to reuse (same window the gate saw).
            self._last_precheck_sessions = []
            return [], extractor_config

        window_size, _ = self._get_extraction_window()
        session_data_models, _ = self.storage.get_last_k_interactions_grouped(  # type: ignore[reportOptionalMemberAccess]
            user_id=getattr(self.service_config, "user_id", None),
            k=window_size,
            sources=effective_source,
            start_time=getattr(self.service_config, "rerun_start_time", None),
            end_time=getattr(self.service_config, "rerun_end_time", None),
            **extra_kwargs,
        )

        # Stash for the billing path (_extraction_input_text) to reuse instead of
        # re-querying storage for billing_input_tokens.
        self._last_precheck_sessions = session_data_models
        return session_data_models, extractor_config

    def _get_precheck_interaction_query_kwargs(self) -> dict:
        """
        Return extra keyword arguments for get_last_k_interactions_grouped in precheck.

        Override in subclasses that need additional query parameters
        (e.g., agent_version for playbook services).

        Returns:
            dict: Extra kwargs to pass to get_last_k_interactions_grouped
        """
        return {}

    def _skip_eligibility_check(self) -> bool:
        """Use the admitted window decision, or live policy for an unbound run."""
        frozen_skip = getattr(self, "_window_skip_should_run", None)
        if frozen_skip is not None:
            return bool(frozen_skip)
        root_config = self.request_context.configurator.get_config()
        return root_config is not None and root_config.extraction_eligibility_disabled

    def _resolve_should_run_model(self) -> str:
        """
        Resolve the model name for should_run/should_generate LLM checks.

        Uses the configured role, gateway generation model, or provider default.

        Returns:
            str: Model name for the should_run check
        """
        from reflexio.server.llm.model_defaults import ModelRole, resolve_model_name

        root_config = self.request_context.configurator.get_config()
        llm_config = root_config.llm_config if root_config else None
        api_key_config = root_config.api_key_config if root_config else None

        # The legacy override preserves routing for admitted work and selection
        # of the compatibility adapter. A new, explicit model takes precedence.
        legacy_model = (
            self.request_context.configurator.get_org_config()._legacy_eligibility_model
            if root_config and root_config.extraction_eligibility_disabled
            else None
        )
        return resolve_model_name(
            ModelRole.SHOULD_RUN,
            config_override=legacy_model,
            llm_config=llm_config,
            api_key_config=api_key_config,
        )
