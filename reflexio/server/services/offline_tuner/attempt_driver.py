"""Build one tenant's open-world pipeline and drive one attempt through it.

The per-attempt driver of the open-world offline tuner, shared by every
deployment that runs it. It owns three things and asks no permission
questions about any of them:

``build_open_world_pipeline`` constructs the object graph for one tenant -- the
reviewed LiteLLM transport, the qualified rule-evidence method, the analysis
store, the candidate search projector and the provisional publisher. It makes
no provider call: the method is qualified against packaged structural
fixtures, and transport composition only reads and hashes the LiteLLM client's
configuration.

``freeze_open_world_attempt`` is the FAST half of one attempt: one evidence
snapshot read, pure selection, one freeze transaction under a lease. Given the
pipeline, it first activates the qualified authority. No model call happens
there, so it is safe to run inside a request.

``complete_open_world_attempt`` is the SLOW half: the qualified analyst calls
against the frozen evidence, then publication of what they accept.

Whether a tenant MAY run the tuner is the caller's question, answered before
any of this is reached. The builder therefore refuses unless the caller
presents one of two authorization tokens, which is what keeps "constructible"
from being "callable by accident"; see the commentary next to
``_GATED_COMPOSITION_TOKEN``.

Everything deployment-specific arrives as an argument rather than being read
here: the generation model comes from the tenant's ``Config`` through the
shared model resolver, the embedding model from an injected resolver, the
compaction route from ``compaction_model``, and the project a durable write is
scoped to from an injected ``project_id`` provider. This module reads no
environment variable and names no provider, host or model.

Construction is lazy, per tenant and per job, never at import or boot: the
graph is per-TENANT (storage, embedding client and generation model are all the
tenant's), and composing a transport for a tenant that never runs is pure cost.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Any, Protocol, cast

from reflexio.models.api_schema.domain import UserPlaybook
from reflexio.models.config_schema import Config
from reflexio.server.exception_detail import exception_detail
from reflexio.server.llm._native_model_ref import PROVIDER_KEY as NATIVE_CLI_ROUTE
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.llm.model_defaults import ModelRole, resolve_model_name
from reflexio.server.prompt.prompt_manager import PromptManager
from reflexio.server.services.offline_tuner.candidate_projector import (
    DEFAULT_TRANSFORM_LABEL,
    OpenWorldCandidateSearchProjector,
)
from reflexio.server.services.offline_tuner.config import TUNER_OUTCOME_LOG_LEVEL
from reflexio.server.services.offline_tuner.evidence.open_world_models import (
    OpenWorldCoverageCounts,
    OpenWorldEvidenceBundle,
    OpenWorldEvidenceSnapshot,
    OpenWorldExpectedManifest,
    OpenWorldTargetIdentity,
    OpenWorldTaskContext,
    unattributed_role_census,
)
from reflexio.server.services.offline_tuner.evidence.open_world_policy import (
    PRODUCTION_OPEN_WORLD_READ_LIMITS,
)
from reflexio.server.services.offline_tuner.evidence.open_world_selection import (
    select_open_world_evidence,
)
from reflexio.server.services.offline_tuner.evidence.open_world_store import (
    FrozenOpenWorldEvidence,
    OpenWorldEvidenceBundleStore,
    OpenWorldEvidenceConflictError,
    incumbent_published_at,
)
from reflexio.server.services.offline_tuner.open_world.analyst import (
    compose_litellm_open_world_model_client,
)
from reflexio.server.services.offline_tuner.open_world.evidence_documents import (
    rehydrate_frozen_evidence,
)
from reflexio.server.services.offline_tuner.open_world.models import (
    OutcomeContractDescriptor,
)
from reflexio.server.services.offline_tuner.open_world.publication import (
    OpenWorldProvisionalPublisher,
)
from reflexio.server.services.offline_tuner.open_world.rule_evidence_authority import (
    RuleEvidenceMethod,
    qualify_rule_evidence_method,
)
from reflexio.server.services.offline_tuner.open_world.rule_evidence_runtime import (
    RuleEvidenceAnalysisStore,
    RuleEvidenceAttemptRunner,
)
from reflexio.server.services.offline_tuner.open_world.runner import AttemptLease
from reflexio.server.services.offline_tuner.open_world_port import (
    OpenWorldStoragePort,
)
from reflexio.server.services.offline_tuner.open_world_records import (
    OpenWorldEvidenceSourceReadLimitError,
)
from reflexio.server.services.playbook.publication import (
    incumbent_user_playbook_semantic_digest,
)
from reflexio.server.services.search_exposure import (
    user_playbook_full_version_fingerprint,
)
from reflexio.server.services.storage.storage_base import BaseStorage

logger = logging.getLogger(__name__)


class OpenWorldStorageSurfaceError(TypeError):
    """The storage cannot serve the open-world attempt and publication reads."""


class OpenWorldAuthorityActivationError(RuntimeError):
    """An eligible attempt could not activate its qualified tuner authority."""


class OpenWorldCompositionUnauthorizedError(RuntimeError):
    """``build_open_world_pipeline`` was called without naming an authorization.

    Neither the deployment's answer nor the organization's -- this one says the
    CALLER did not declare which of the two ways of reaching the builder it is.
    """


# The builder's barrier. Read this before adding a third token.
#
# `build_open_world_pipeline` is deliberately UNGATED: it asks no deployment or
# tenant permission question, so whatever gate a deployment puts in front of the
# tuner can be shut without making the in-process seam unrunnable. It is also
# the sole way to obtain an `OpenWorldPipeline`, and `freeze_open_world_attempt`
# / `complete_open_world_attempt` both take one -- so a single unconsidered call
# could select a real tenant's evidence, write durable job rows under a lease,
# and make PAID provider calls over real transcripts.
#
# The builder therefore refuses unless the caller presents one of exactly two
# tokens, and the two say different things:
#
#   _GATED_COMPOSITION_TOKEN -- held only by a deployment's gate function, and
#       therefore reachable only once that gate has admitted the tenant. This
#       is the production path.
#
#   _IN_PROCESS_SEAM_TOKEN -- the explicit, greppable escape hatch for the
#       measurement seam (tests and operator scripts).
#       `grep -rn _IN_PROCESS_SEAM_TOKEN` enumerates every ungated construction
#       in the tree, and a new production call site cannot acquire one without
#       importing a private name that says, at the call site, that it is not
#       production.
#
# Why not pass a resolved capability status in and refuse `available=False`:
# that would make the builder reference the gate, turning the seam from gated
# into unrunnable while every refusal test still passed; and a status is inert
# data any caller can spell, so `available=True` would authorize itself. A
# token cannot be spelled; it can only be named.
#
# What it is NOT. Not a security boundary. Anything in this process can import
# a private module attribute. The barrier is against ACCIDENT and against drift:
# refuse-by-default, so reaching a provider is never the result of not having
# thought about it.
_GATED_COMPOSITION_TOKEN = object()
_IN_PROCESS_SEAM_TOKEN = object()


def protocol_members(protocol: type) -> frozenset[str]:
    """Every public member a protocol declares, its bases included.

    ``typing.get_protocol_members`` is 3.13+, so this walks ``__mro__`` itself:
    methods and properties from each protocol class's namespace, data members
    from its annotations.
    """
    members: set[str] = set()
    for klass in protocol.__mro__:
        if not getattr(klass, "_is_protocol", False) or klass is Protocol:
            continue
        members.update(vars(klass))
        members.update(vars(klass).get("__annotations__", {}))
    return frozenset(name for name in members if not name.startswith("_"))


#: The names ``require_open_world_storage_surface`` checks by default, DERIVED
#: from ``OpenWorldStoragePort`` rather than kept by hand.
REQUIRED_OPEN_WORLD_STORAGE_ATTRIBUTES: tuple[str, ...] = tuple(
    sorted(protocol_members(OpenWorldStoragePort))
)


def require_open_world_storage_surface(
    storage: Any,
    required: tuple[str, ...] = REQUIRED_OPEN_WORLD_STORAGE_ATTRIBUTES,
) -> None:
    """Refuse a storage backend missing any name the open-world path calls.

    THIS IS A NAME CHECK, NOT A CAPABILITY CHECK. It is a ``hasattr`` loop, so
    it proves only that an attribute of that name resolves on the object -- not
    that it accepts the right arguments, not that it returns the right type,
    not that the tenant SQL it delegates to has been applied. The signatures
    are checked by the storage-port conformance tests for the storages that
    ship, not here.

    What it DOES buy is attribution: the failure names the missing method at
    composition time, before a lease is taken, instead of surfacing as an
    ``AttributeError`` from inside a half-finished attempt.

    Args:
        storage (Any): The tenant's storage boundary.
        required (tuple[str, ...]): The names to require. Defaults to the
            shared port; a deployment with a wider port passes its own.

    Raises:
        OpenWorldStorageSurfaceError: Any required name is missing.
    """
    missing = sorted(name for name in required if not hasattr(storage, name))
    if missing:
        raise OpenWorldStorageSurfaceError(
            f"{type(storage).__name__} cannot serve the open-world attempt and "
            f"publication reads; missing: {', '.join(missing)}"
        )


class OpenWorldMethodNotReadyError(RuntimeError):
    """The tenant's storage cannot yet serve the rule-evidence method.

    Raised before any open-world object is constructed and before any evidence
    or job row is read, so a tenant whose rule-evidence schema is not installed
    pays for nothing and writes nothing.
    """


def rule_evidence_method_ready(storage: Any) -> bool:
    """Whether ``storage`` reports the rule-evidence method as servable.

    A failed readiness read answers ``False`` rather than raising: an
    unreadable catalog is "not ready", never an API failure. The fault is
    logged by class and raise site only, never by message, because a driver
    message can carry a connection string.
    """
    try:
        return bool(storage.rule_evidence_method_ready())
    except Exception as exc:  # noqa: BLE001 - a failed readiness read stays unavailable
        logger.warning(
            "event=offline_tuner_method_readiness_failed %s", exception_detail(exc)
        )
        return False


def require_rule_evidence_method_ready(storage: Any) -> None:
    """Refuse the tuner while the rule-evidence method is not servable.

    Raises:
        OpenWorldMethodNotReadyError: ``storage`` is not ready.
    """
    if not rule_evidence_method_ready(storage):
        raise OpenWorldMethodNotReadyError(
            "the rule-evidence method is not ready on this storage"
        )


@dataclass(frozen=True)
class OpenWorldPipeline:
    """Every object one organization needs to run one open-world attempt."""

    org_id: str
    transport: Any
    method: RuleEvidenceMethod
    analysis_store: RuleEvidenceAnalysisStore
    projector: OpenWorldCandidateSearchProjector
    publisher: OpenWorldProvisionalPublisher
    compaction_generation_client: LiteLLMClient | None = None
    #: The configured compaction route. ``"auto"`` compacts with the
    #: generation client's own model; anything else names a model explicitly.
    #: Read by ``resolve_compaction_model`` only.
    compaction_model: str = "auto"


def open_world_generation_client(config: Config | None) -> LiteLLMClient:
    """Build the exact reviewed LiteLLM client the analyst transport requires.

    ``storage.llm_client`` is NOT usable here: it is pinned to the EMBEDDING
    model (``sqlite_storage/_base.py`` builds it from
    ``self.embedding_model_name``), which is not a chat model. The projector
    wants that one; the analysts want a generation client, so this builds a
    second, separate one.

    The model is whatever ``resolve_model_name(ModelRole.GENERATION, ...)``
    answers for this tenant's configuration -- an API-key provider's model or
    a ``local-cli/<host>`` route alike. Nothing here names one.

    Args:
        config (Config | None): The organization's resolved configuration, or
            ``None`` to use provider auto-detection.

    Returns:
        LiteLLMClient: The exact ``LiteLLMClient`` type
        ``compose_litellm_open_world_model_client`` demands -- it checks
        ``type(client) is LiteLLMClient``, so this must not be subclassed or
        wrapped.
    """
    llm_config = config.llm_config if config is not None else None
    api_key_config = config.api_key_config if config is not None else None
    model = resolve_model_name(
        ModelRole.GENERATION,
        llm_config=llm_config,
        api_key_config=api_key_config,
    )
    return LiteLLMClient(LiteLLMConfig(model=model, api_key_config=api_key_config))


def build_open_world_pipeline(
    *,
    org_id: str,
    storage: BaseStorage,
    prompt_manager: PromptManager,
    embedding_model_resolver: Callable[[], str | None],
    config: Config | None = None,
    generation_client: LiteLLMClient | None = None,
    embedding_client: Any | None = None,
    compaction_model: str = "auto",
    projector_transform_label: str = DEFAULT_TRANSFORM_LABEL,
    clock: Callable[[], int] = lambda: int(time.time()),
    _authorization: object | None = None,
) -> OpenWorldPipeline:
    """Construct and seal the whole open-world pipeline for one organization.

    UNGATED: nothing here consults a deployment or tenant gate, so closing one
    does not make the in-process seam unrunnable.

    It is not, however, callable by accident. ``_authorization`` must be one of
    the two module tokens -- ``_GATED_COMPOSITION_TOKEN``, which only a
    deployment's gate function holds, or ``_IN_PROCESS_SEAM_TOKEN``, the
    declared measurement seam. See the commentary next to their definitions for
    why a token and not the resolved capability status.

    No provider call is made. The two actual rule-evidence components are bound
    to packaged prompts/schemas and native structural-contract fixtures; the
    reviewed transport binds the LiteLLM configuration. Tenant method-schema
    readiness is required even for the declared in-process seam.

    Args:
        org_id (str): The organization this pipeline belongs to.
        storage (BaseStorage): The org's storage boundary. Carries the durable
            qualification cache, the attempt state, the publication store and
            the playbook loader.
        prompt_manager (PromptManager): Retained call signature; this method
            reads its two prompts from the OSS rule_evidence package.
        embedding_model_resolver (Callable[[], str | None]): Answers the
            embedding model id the tenant's live search index uses. Called by
            the projector per build, never here.
        config (Config | None): The org's resolved configuration, used to pick
            the generation model.
        generation_client (LiteLLMClient | None): Override for the analyst
            transport's LiteLLM client. Defaults to
            ``open_world_generation_client(config)``.
        embedding_client (Any | None): Override for the projector's embedding
            client. Defaults to ``storage.llm_client``, which is pinned to the
            embedding model.
        compaction_model (str): The configured compaction route; ``"auto"``
            uses the generation model. Carried on the pipeline.
        projector_transform_label (str): The label the projector's code
            digests key this deployment's projection transforms by. Part of
            every persisted projection digest, so a deployment with stored
            publications passes the label they were derived under; the default
            suits a deployment with none.
        clock (Callable[[], int]): Unix-seconds clock for the publisher.
        _authorization (object | None): ``_GATED_COMPOSITION_TOKEN`` or
            ``_IN_PROCESS_SEAM_TOKEN``. Anything else is refused.

    Returns:
        OpenWorldPipeline: The constructed, sealed pipeline.

    Raises:
        OpenWorldCompositionUnauthorizedError: No recognized authorization
            token was presented.
        OpenWorldStorageSurfaceError: ``storage`` cannot serve an attempt.
        OpenWorldMethodNotReadyError: The rule-evidence method is not ready.
    """
    # First, before the storage surface check and before anything is
    # constructed. An unauthorized caller must not learn whether its storage
    # would have worked, and must not pay for a transport composition.
    if (
        _authorization is not _GATED_COMPOSITION_TOKEN
        and _authorization is not _IN_PROCESS_SEAM_TOKEN
    ):
        raise OpenWorldCompositionUnauthorizedError(
            "build_open_world_pipeline is not directly callable: reach it "
            "through the deployment's gate, or present "
            "_IN_PROCESS_SEAM_TOKEN to declare an in-process measurement run"
        )
    if not isinstance(storage, BaseStorage):
        raise TypeError("open-world composition requires a real BaseStorage boundary")
    require_open_world_storage_surface(storage)
    require_rule_evidence_method_ready(storage)
    # Every port member is proven present by the check on the line above.
    open_world_storage = cast(OpenWorldStoragePort, storage)

    resolved_generation_client = (
        generation_client
        if generation_client is not None
        else open_world_generation_client(config)
    )
    transport = compose_litellm_open_world_model_client(resolved_generation_client)
    # The readiness check above binds this method to the installed v2 SQL closure.
    # Completion evaluation remains an independent capability.
    del prompt_manager  # retained builder argument for existing callers
    method = qualify_rule_evidence_method(transport)
    analysis_store = RuleEvidenceAnalysisStore(
        storage=open_world_storage, method=method, transport=transport, clock=clock
    )
    projector = OpenWorldCandidateSearchProjector(
        embedding_client=(
            embedding_client
            if embedding_client is not None
            else open_world_storage.llm_client
        ),
        embedding_model_resolver=embedding_model_resolver,
        transform_label=projector_transform_label,
    )
    return OpenWorldPipeline(
        org_id=org_id,
        transport=transport,
        method=method,
        analysis_store=analysis_store,
        projector=projector,
        compaction_generation_client=resolved_generation_client,
        compaction_model=compaction_model,
        publisher=OpenWorldProvisionalPublisher(
            analysis_store=analysis_store,
            publication_store=open_world_storage,
            playbook_loader=open_world_storage,
            projector=projector,
            clock=clock,
        ),
    )


# ---------------------------------------------------------------------------
# Driving ONE attempt
# ---------------------------------------------------------------------------
#
# Everything below turns a built pipeline into a durable attempt, in a fixed
# order: derive the target, load one snapshot, select, freeze into a job +
# artifact under a lease, run Phase 3, publish.

#: How long one admin-triggered attempt may hold its evidence lease. The slow
#: half runs after the HTTP response, so the lease must outlive it -- several
#: analyst calls, each of which can take about a minute on a slow provider --
#: while still expiring on its own if the process dies mid-attempt, so a wedged
#: attempt is recoverable by waiting rather than by a manual unlock.
ADMIN_ATTEMPT_LEASE_SECONDS = 3_600

#: Attempt identity is quantized to the UTC day. ``_discovery_key`` hashes the
#: whole target payload INCLUDING ``frozen_at``, so an unquantized
#: ``int(time.time())`` would give two clicks one second apart two different
#: discovery keys, two different jobs and two concurrent runs -- the leases
#: would not collide because they are per-JOB. Quantizing makes repeat clicks
#: within a day resolve to the SAME attempt identity, which is what lets the
#: storage lease refuse the second one. It also makes the evidence window a
#: reproducible day boundary rather than a per-request one.
ATTEMPT_CYCLE_SECONDS = 86_400

#: A syntactically valid digest that identifies nothing, used only for the
#: probe target that loads the snapshot. ``load_open_world_evidence_snapshot``
#: does not read ``success_definition_digest``. Before selection, the final
#: target binds the explicitly missing historical task context; outcome-label
#: contracts are not an admission prerequisite.
_PROBE_SUCCESS_DEFINITION_DIGEST = "0" * 64


class OpenWorldAttemptNotEligibleError(RuntimeError):
    """Selection abstained: this playbook's evidence does not warrant a run.

    Coverage below the source policy, absent agent evidence or invalid
    governance can refuse before a job exists. Completion-label counts and
    an outcome-contract row are not prerequisites for this method.

    Raised BEFORE any job row exists, so nothing durable is created.

    ``unattributed_roles`` is diagnostics, never part of the reason code. It is
    populated only when the abstain was caused by the agent-turn gate starving
    discovery, and it names -- case-folded and charset-clamped by
    ``unattributed_role_census``, so it carries no tenant free text -- the
    stored ``role`` values the server refused to attribute to a speaker.
    Without it, "this org's agent never spoke" and "this org's agent turns are
    all labelled with a role we do not recognise" are the SAME observable --
    which is exactly how an allowlist that knew only ``assistant``
    misclassified every production agent turn fleet-wide without anyone
    noticing. The reason code is unchanged so callers that match on it keep
    working.

    Reading this attribute is the CALLER's job and is not optional. The route
    rebuilds its 409 detail from ``reason`` rather than rendering ``str(exc)``,
    so a census that lives only in the message reaches nobody; the raise site
    therefore also logs it, and a caller should carry it as structured data.


    ``unregistered_subjects`` is the other diagnostic, and it is the one the
    sweep DISPATCHES on rather than merely logs. It names the governance
    subject refs this abstain's own evidence touches that have no row in the
    epoch vector the freeze just read -- i.e. the subjects
    ``_governance_is_valid`` failed closed on. Populated only for the two
    coverage reasons an unregistered subject can produce, and scoped to the
    events the failing ratio was computed over: the whole snapshot for the
    GLOBAL label, this playbook's events for the TARGET one.

    Why it exists: both coverage labels are RATIOS, and ordinary thin evidence
    lands on them exactly as a missing epoch row does. A caller deciding
    whether an abstain is the playbook's own fact or an artefact of a registry
    nobody has repaired cannot tell from the reason code, and every proxy for
    it -- "the bootstrap failed", "the registry is empty", "the pass registered
    rows" -- is a correlation with its own false positives and its own blind
    spot. This is the question itself.

    ``coverage`` is the FAILING ratio itself, and it is what makes a coverage
    fault diagnosable. Populated only for the two ``insufficient_*``
    reconstructability reasons (an empty ``0/0`` ratio takes
    ``awaiting_counted_evidence`` instead and carries nothing): the global
    counts for the global label, the target counts for the target one. Counts
    and per-event reason codes only -- no tenant content. The sweep appends
    ``coverage=<numerator>/<denominator>`` to the tick-outcome WARNING, so "3
    of 40 events reconstructed" and "39 of 53" stop reading the same.
    """

    def __init__(
        self,
        reason: str,
        *,
        unattributed_roles: tuple[tuple[str, int], ...] = (),
        unregistered_subjects: tuple[str, ...] = (),
        coverage: OpenWorldCoverageCounts | None = None,
    ) -> None:
        self.reason = reason
        self.unattributed_roles = unattributed_roles
        self.unregistered_subjects = unregistered_subjects
        self.coverage = coverage
        message = f"open-world evidence is not eligible: {reason}"
        if unattributed_roles:
            census = ", ".join(f"{role}={count}" for role, count in unattributed_roles)
            message = (
                f"{message} (unattributed stored roles: {census}; these turns "
                f"were refused because no allowlisted speaker matched, which is "
                f"NOT the same as the agent never speaking)"
            )
        super().__init__(message)


class OpenWorldAttemptConflictError(RuntimeError):
    """Another attempt already holds this target's evidence lease."""

    def __init__(self, message: str, *, job_id: int | None = None) -> None:
        self.job_id = job_id
        super().__init__(message)


@dataclass(frozen=True)
class OpenWorldAttemptFreeze:
    """A durable, claimed attempt whose slow half has NOT run yet.

    Produced synchronously. Its existence means the evidence is frozen, the job
    and artifact rows are written and the lease is held -- it does NOT mean the
    playbook was tuned. ``complete_open_world_attempt`` is the half that costs
    minutes.
    """

    job_id: int
    user_playbook_id: int
    bundle_digest: str
    target: OpenWorldTargetIdentity
    frozen: FrozenOpenWorldEvidence
    snapshot: OpenWorldEvidenceSnapshot
    outcome_contract: OutcomeContractDescriptor | None
    incumbent: UserPlaybook
    #: The lease duration this freeze was taken under, carried so the slow half
    #: can RENEW for the same duration rather than for a constant restated at
    #: the runner. The caller's choice is the only correct source: the sweep and
    #: the admin route need not pass the same value.
    lease_seconds: int = ADMIN_ATTEMPT_LEASE_SECONDS


@dataclass(frozen=True)
class OpenWorldAttemptResult:
    """What the slow half actually did, read back from runner and publisher.

    Three ways an attempt legitimately publishes nothing, kept separate because
    they mean different things to whoever reads them:

    * ``decision is None`` -- the runner returned an ``AttemptTerminalFailure``;
      ``terminal_reason`` carries its persisted reason code.
    * ``decision == "abstain"`` -- the analysts ran and declined;
      ``abstain_reason`` carries which of the two abstentions it was.
    * ``decision == "accept"`` with ``published`` false -- accepted but no
      candidate identity was produced, which is a contradiction worth seeing
      rather than a state to publish through.

    No reason CODE is minted here. Both fields carry vocabularies the runner
    and the decision models already own.
    """

    job_id: int
    user_playbook_id: int
    decision: str | None
    terminal_reason: str | None
    abstain_reason: str | None
    published: bool
    deployment_lifecycle_id: int | None
    successor_user_playbook_id: int | None
    #: The provider rate-limited this attempt and the backoff budget was spent.
    #:
    #: For a scheduler's outcome labelling, and it changes one thing: the
    #: day's progress record stays retry-eligible instead of being spent. See
    #: ``AttemptTerminalFailure.rate_limited`` for why this is a flag beside
    #: ``terminal_reason`` rather than a value inside it.
    rate_limited: bool = False
    policy_transition: bool = False
    #: ``AttemptTerminalFailure.output_rejected``: the model's complete reply
    #: failed the method schema. For a scheduler's outcome labelling.
    output_rejected: bool = False
    #: ``AttemptTerminalFailure.failure_detail``: which refusal or fault ended
    #: the attempt, for the outcome log lines only. Never persisted.
    failure_detail: str | None = None


def _snapshot_for_frozen_manifest(
    snapshot: OpenWorldEvidenceSnapshot, frozen: Any
) -> OpenWorldEvidenceSnapshot:
    """Narrow a whole-org snapshot to exactly the events the freeze selected.

    ``_rehydrate_frozen_evidence`` compares the snapshot's event ids to the
    frozen manifests' union and rejects any difference, so handing it the probe
    snapshot fails for every org that has evidence beyond this one attempt.
    Filtering rather than re-reading preserves the reason the freeze-time
    snapshot is reused at all: a fresh read would see later evidence and
    disagree with the frozen bundle.

    Args:
        snapshot (OpenWorldEvidenceSnapshot): The freeze-time probe snapshot.
        frozen (Any): The frozen evidence whose manifests name the selection.

    Returns:
        OpenWorldEvidenceSnapshot: The same snapshot carrying only the frozen
            events, in their original order.
    """
    bundle = frozen.bundle
    wanted = {
        event_id
        for manifest in (bundle.discovery, bundle.held_out, bundle.safety_only)
        for session in manifest.sessions
        for event_id in session.exposure_event_ids
    }
    return OpenWorldEvidenceSnapshot(
        tenant_id=snapshot.tenant_id,
        events=tuple(
            event for event in snapshot.events if event.exposure_event_id in wanted
        ),
        population_limit_exceeded=snapshot.population_limit_exceeded,
    )


#: Cap on the refs carried out of an abstain. The set is diagnostics plus one
#: boolean decision, and an org with thousands of unregistered subjects needs neither
#: all of them in a log line nor all of them in memory to answer "any?".
_UNREGISTERED_SUBJECT_SAMPLE = 20


def _unregistered_subject_refs(
    events: tuple[Any, ...], epochs: tuple[tuple[str, int], ...]
) -> tuple[str, ...]:
    """The subject refs these events touch that the epoch vector does not name.

    THE EXACT TEST ``_governance_is_valid`` APPLIES, asked one layer up. That
    predicate fails an event unless EVERY ref it carries resolves to a row, and
    absence means "unregistered", not "fine" -- so a ref in this result is a
    subject the selection could not have counted, whatever else was wrong with
    the evidence.

    Sorted and capped, so the answer is stable between two reads of the same
    snapshot and bounded for an org whose registry is empty.

    Args:
        events (tuple[Any, ...]): The events the failing coverage ratio was
            computed over -- NOT necessarily the whole snapshot.
        epochs (tuple[tuple[str, int], ...]): The live vector the freeze read.

    Returns:
        tuple[str, ...]: Up to ``_UNREGISTERED_SUBJECT_SAMPLE`` refs, sorted.
    """
    registered = {str(subject) for subject, _epoch in epochs}
    unregistered = {
        str(ref)
        for event in events
        for ref in getattr(event, "governance_subject_refs", ())
        if str(ref) not in registered
    }
    return tuple(sorted(unregistered))[:_UNREGISTERED_SUBJECT_SAMPLE]


def _target_events(
    snapshot: OpenWorldEvidenceSnapshot, *, user_playbook_id: int
) -> tuple[Any, ...]:
    """The probe snapshot's events that belong to the playbook being tuned.

    The snapshot is read with a probe target and is deliberately whole-org, so
    any diagnostic derived from it must narrow first or it will describe
    playbooks the caller never asked about. Same predicate
    ``build_open_world_evidence_bundle`` applies when it computes the target's
    own coverage, so the two cannot disagree about what "this playbook's
    evidence" means.

    Args:
        snapshot (OpenWorldEvidenceSnapshot): The whole-org probe snapshot.
        user_playbook_id (int): The playbook this attempt targets.

    Returns:
        tuple[Any, ...]: The snapshot's events for that playbook, in order.
    """
    return tuple(
        event
        for event in snapshot.events
        if event.tenant_id == snapshot.tenant_id
        and event.user_playbook_id == user_playbook_id
    )


def _abstain_unregistered_subjects(
    expected: OpenWorldExpectedManifest,
    *,
    reason: str,
    target: OpenWorldTargetIdentity,
    epochs: tuple[tuple[str, int], ...],
) -> tuple[str, ...]:
    """The unregistered subject refs to attach to THIS abstain, if any.

    Two decisions, and both were inline in ``freeze_open_world_attempt`` until
    a mutation run showed that nothing reached them: the tests that consume the
    result stub the freeze, so deleting either one left every assertion green.
    Extracted so they can be perturbed and watched to fail.

    WHICH REASONS. Only the two coverage labels an unregistered subject can
    produce. Every other abstain -- an absent outcome contract, a missing
    fingerprint, too few failed sessions -- has nothing to do with the
    registry, and attaching refs to one of those would let the sweep retry a
    tick with nothing to gain.

    WHICH EVENTS: THE SELECTED MANIFEST, NOT THE PROBE SNAPSHOT. The snapshot
    is a SUPERSET read -- the storage scan is bounded by the policy window
    alone -- and ``select_open_world_evidence`` narrows it twice before either
    ratio is computed: to ``[max(scan_start, published_at,
    version_started_at), frozen_at)`` (INV-2, so a fresh successor -- or an
    in-place edit -- is not judged on the previous version's sessions; the
    version start counts only when every other-version exposure precedes it,
    see ``version_start_bound``) and to the target's own tenant. An event outside that narrowing is in
    NEITHER coverage denominator, so a subject only IT names cannot have caused
    this abstain. Reading the raw snapshot here would bank a governance retry
    against an abstention the registry had nothing to do with -- queue turns
    spent on it, and every other tenant waiting behind them.

    Within the manifest the two labels still take DIFFERENT sets, mirroring
    ``build_open_world_evidence_bundle`` exactly: the global ratio spans the
    whole (windowed, tenant-scoped) manifest, the target ratio spans this
    playbook's events alone. Using the whole manifest for both would attribute
    another playbook's unregistered subject to this abstain.

    Args:
        expected (OpenWorldExpectedManifest): The manifest the failing coverage
            ratio was computed over -- ``selection.bundle.expected``.
        reason (str): The selector's abstain reason, verbatim.
        target (OpenWorldTargetIdentity): The identity the selection ran for;
            its tenant and playbook are the target ratio's own scope.
        epochs (tuple[tuple[str, int], ...]): The live vector the freeze read.

    Returns:
        tuple[str, ...]: Up to ``_UNREGISTERED_SUBJECT_SAMPLE`` refs, sorted,
        or empty for a reason the registry cannot have caused.
    """
    if reason not in GOVERNANCE_ATTRIBUTABLE_ABSTAIN_REASONS:
        return ()
    events: tuple[Any, ...] = (
        tuple(expected.events)
        if reason == "insufficient_global_reconstructability"
        else tuple(
            event
            for event in expected.events
            if event.tenant_id == target.tenant_id
            and event.user_playbook_id == target.user_playbook_id
        )
    )
    return _unregistered_subject_refs(events, epochs)


def _failing_coverage(
    bundle: OpenWorldEvidenceBundle,
) -> OpenWorldCoverageCounts | None:
    """The coverage ratio a reconstructability abstain failed on, or ``None``.

    Global counts for the global label, target counts for the target one --
    the same scoping ``build_open_world_evidence_bundle`` computed each ratio
    over. Every other reason (including ``awaiting_counted_evidence``, the
    ``0/0`` wait) has no failing ratio to report.
    """
    if bundle.reason == "insufficient_global_reconstructability":
        return bundle.global_coverage
    if bundle.reason == "insufficient_target_reconstructability":
        return bundle.target_coverage
    return None


def _quantized_frozen_at(now: int) -> int:
    """The end of the current attempt cycle, not its start.

    Rounding DOWN made the evidence window end at 00:00 UTC today, so evidence
    created today was outside it -- a freshly onboarded org could never be
    tuned on the day it produced data, and a tuner run at 23:00 saw nothing
    from the preceding 23 hours. Measured: with a down-rounded boundary the
    snapshot returned 0 events; with a real ``now`` the same query returned 11.

    Rounding up keeps the property the quantization exists for -- every click
    within the same cycle yields the SAME value, so repeat clicks resolve to
    one attempt identity and the storage lease refuses the second -- while
    putting the window's end ahead of the evidence rather than behind it.
    """
    return ((now // ATTEMPT_CYCLE_SECONDS) + 1) * ATTEMPT_CYCLE_SECONDS


def _incumbent_published_at(storage: Any, *, user_playbook_id: int) -> int | None:
    """When the tuner published THIS version, or ``None`` if it never did.

    Delegates to ``incumbent_published_at`` rather than restating the query.
    The freeze-time bound computed here and the reload-time equality check in
    ``OpenWorldEvidenceBundleStore._validate_attribution_bound`` must agree
    exactly about what "published" means; two copies of one query is precisely
    the shape that drifts.

    ``None`` is also what a reclaimed row gives -- the row is garbage-collected
    with its optimization job -- and that answer is safe because the sweep is
    bounded to make it safe: ``_retention_gc_retired_optimization_jobs`` will
    not reclaim a job whose lifecycle was published within
    ``PRODUCTION_OPEN_WORLD_POLICY.historical_window_seconds`` of the database
    clock. So ``None`` MEANS "published further back than this scan reaches",
    and the scan's own floor is then the tighter bound. It is NOT safe by
    virtue of the lineage grace window being long: that window is an org
    setting with no floor above one day. See ``select_open_world_evidence``'s
    INV-2 note.

    Args:
        storage (Any): Storage exposing ``list_playbook_deployment_lifecycles``.
        user_playbook_id (int): The incumbent version being tuned.

    Returns:
        int | None: The publication epoch, or ``None``.
    """
    return incumbent_published_at(storage, user_playbook_id=user_playbook_id)


def _target_identity(
    playbook: UserPlaybook,
    *,
    org_id: str,
    frozen_at: int,
    governance_epoch_vector: tuple[tuple[str, int], ...],
    success_definition_digest: str,
) -> OpenWorldTargetIdentity:
    if not isinstance(playbook.content, str) or not playbook.content:
        raise OpenWorldAttemptNotEligibleError("incumbent_has_no_content")
    trigger = playbook.trigger
    return OpenWorldTargetIdentity(
        tenant_id=org_id,
        user_playbook_id=playbook.user_playbook_id,
        # Derived exactly as the snapshot's own ``_validated_playbook_identity``
        # derives the digest it compares served events against, so a match here
        # is a match there.
        incumbent_semantic_digest=incumbent_user_playbook_semantic_digest(
            content_digest=sha256(playbook.content.encode()).hexdigest(),
            trigger=str(trigger) if trigger is not None else None,
        ),
        incumbent_full_version_fingerprint=user_playbook_full_version_fingerprint(
            playbook
        ),
        success_definition_digest=success_definition_digest,
        governance_epoch_vector=governance_epoch_vector,
        frozen_at=frozen_at,
    )


def freeze_open_world_attempt(
    *,
    org_id: str,
    storage: BaseStorage,
    user_playbook_id: int,
    owner: str | None = None,
    lease_seconds: int = ADMIN_ATTEMPT_LEASE_SECONDS,
    now: int | None = None,
    compaction_model: str | None = None,
    generation_model: str | None,
    pipeline: OpenWorldPipeline | None = None,
) -> OpenWorldAttemptFreeze:
    """Select this playbook's evidence and freeze it into a claimed attempt.

    The fast half: one snapshot read, pure selection, one freeze transaction. No
    model call happens here, so it is safe to run inside a request.

    ``owner`` defaults to a UNIQUE per-invocation string, and that is the
    concurrency answer. Two admin clicks land on the same quantized target,
    hence the same discovery key and the same job; the second then finds a live
    lease held by a different owner and is refused BY THE STORAGE rather than by
    any in-process lock -- so the refusal holds across processes and across
    tasks. Passing a stable ``owner`` deliberately opts INTO re-attaching to
    one's own in-flight attempt (the lease is renewed), which is what a retry of
    the same logical run wants and what a second concurrent click must not get.

    Args:
        org_id (str): The tenant. Must match the storage's own org.
        storage (BaseStorage): The org's storage boundary, already proven to
            carry the open-world surface by ``build_open_world_pipeline``.
        user_playbook_id (int): The single playbook this invocation tunes.
        owner (str | None): Lease owner. Defaults to a fresh unique owner.
        lease_seconds (int): Lease duration in seconds.
        now (int | None): Unix-seconds clock override.
        compaction_model (str | None): The compaction route. Oversized
            sessions are reserved for compaction only when it has a verified
            context.
        generation_model (str | None): REQUIRED. The route the completing
            pipeline generates on -- pass ``resolve_generation_model`` of that
            pipeline, so the frozen protocol and the completion agree. A
            native CLI route (``local-cli/<host>``) owns its own context
            window, so its attempt freezes without the shared compaction
            protocol, which prices every request against a catalogue context
            the route does not have. ``None`` (no generation client) keeps the
            protocol.
        pipeline (OpenWorldPipeline | None): Qualified method to activate before
            claiming the selected evidence.

    Returns:
        OpenWorldAttemptFreeze: The claimed attempt, ready for the slow half.

    Raises:
        OpenWorldAuthorityActivationError: ``pipeline`` was given and its
            authority could not be activated; nothing was frozen.
        OpenWorldAttemptNotEligibleError: Selection abstained; nothing written.
        OpenWorldAttemptConflictError: Another attempt holds the lease.
        OpenWorldMethodNotReadyError: The rule-evidence method is not ready.
    """
    if type(user_playbook_id) is not int or user_playbook_id <= 0:
        raise ValueError("user_playbook_id must be a positive integer")
    require_rule_evidence_method_ready(storage)
    open_world_storage = cast(OpenWorldStoragePort, storage)
    resolved_now = int(time.time()) if now is None else now
    frozen_at = _quantized_frozen_at(resolved_now)
    lease_owner = (
        f"offline-tuner-admin-run:{uuid.uuid4().hex}" if owner is None else owner
    )

    playbook = open_world_storage.get_user_playbook_by_id(user_playbook_id)
    if playbook is None:
        raise OpenWorldAttemptNotEligibleError("incumbent_not_found")

    # NO SUBJECT BOOTSTRAP HERE, DELIBERATELY. An unregistered subject does
    # fail this read closed, so registering just above would be the obvious
    # place -- but this function is the FAST half and says so: "safe to run
    # inside a request". Registering a tenant's subjects is a discovery scan
    # plus one transaction per subject, which can take tens of seconds. A
    # caller that wants subjects registered runs that pass itself, between its
    # gate and this call.

    # The LIVE vector, not a stored one: ``_governance_is_valid`` compares each
    # subject against the epoch the target DECLARES, so a stale or empty vector
    # marks every event governance-invalid and the selection abstains for a
    # reason that has nothing to do with the evidence.
    epochs = tuple(open_world_storage.list_open_world_governance_epochs())

    probe_target = _target_identity(
        playbook,
        org_id=org_id,
        frozen_at=frozen_at,
        governance_epoch_vector=epochs,
        success_definition_digest=_PROBE_SUCCESS_DEFINITION_DIGEST,
    )
    try:
        snapshot = open_world_storage.load_open_world_evidence_snapshot(
            target=probe_target,
            frozen_at=frozen_at,
            limits=PRODUCTION_OPEN_WORLD_READ_LIMITS,
        )
    except OpenWorldEvidenceSourceReadLimitError as exc:
        raise OpenWorldAttemptNotEligibleError(exc.reason) from exc
    # Preserve a population overflow as its own operational fault before
    # selection: an over-bound snapshot deliberately contains no sampled events.
    # Read defensively because some test doubles expose only `events`.
    if getattr(snapshot, "population_limit_exceeded", False):
        raise OpenWorldAttemptNotEligibleError("evidence_population_limit_exceeded")
    # This is an evidence-context identity, not an invented outcome contract.
    # Historical config is currently absent from native request captures.
    success_definition_digest = OpenWorldTaskContext().digest

    target = _target_identity(
        playbook,
        org_id=org_id,
        frozen_at=frozen_at,
        governance_epoch_vector=epochs,
        success_definition_digest=success_definition_digest,
    )
    # A known route is a prerequisite only for oversized documents. Missing
    # catalogue metadata must not create a job that inevitably fails later.
    from reflexio.server.services.offline_tuner.evidence.compaction import (
        CompactionError,
    )
    from reflexio.server.services.offline_tuner.open_world.compaction import (
        verified_compaction_context,
    )

    compaction_batch_bytes = 128_000
    allow_compaction = False
    if compaction_model is not None:
        try:
            context_tokens = verified_compaction_context(compaction_model)
        except CompactionError:
            pass
        else:
            allow_compaction = True
            compaction_batch_bytes = min(128_000, context_tokens - 48_000)
    selection = select_open_world_evidence(
        snapshot,
        target,
        allow_compaction=allow_compaction,
        compaction_batch_bytes=compaction_batch_bytes,
        # INV-2. Read AFTER the snapshot deliberately: the snapshot scan is the
        # wide policy window and this only narrows the selection, so a slow read
        # here cannot make the storage miss events.
        published_at=_incumbent_published_at(
            open_world_storage, user_playbook_id=user_playbook_id
        ),
    )
    if not selection.eligible:
        reason = str(selection.bundle.reason)
        # Attach the census on exactly the abstain the agent-turn gate causes,
        # and nowhere else -- a coverage or governance abstain says nothing
        # about role vocabulary, so annotating it would be noise. One record per
        # abstained attempt, capped in size by the helper itself.
        #
        # ``_target_events``, NOT ``snapshot.events``: the snapshot is the
        # WHOLE-ORG probe read, and the abstain being explained is this
        # playbook's. Censusing the org would name roles belonging to playbooks
        # that had nothing to do with the refusal -- the same whole-org /
        # target-scoped distinction ``_snapshot_for_frozen_manifest`` exists to
        # make on the freeze path.
        census = (
            unattributed_role_census(
                _target_events(snapshot, user_playbook_id=user_playbook_id)
            )
            if reason == "insufficient_discovery_agent_evidence"
            else ()
        )
        if census:
            # The synchronous half raises straight through to the caller, so a
            # background runner's ``logger.exception`` never sees this. Without
            # a log line here the census reaches an operator only if the caller
            # chooses to render it.
            logger.warning(
                "open-world attempt abstained on unattributable agent turns: "
                "org_id=%s user_playbook_id=%s reason=%s unattributed_roles=%s",
                org_id,
                user_playbook_id,
                reason,
                census,
            )
        # THE CAUSAL FACT THE SWEEP DISPATCHES ON, computed here because this
        # is the only frame holding both halves of it: the evidence that
        # abstained, and the epoch vector it was judged against.
        #
        # ``selection.bundle.expected``, NOT ``snapshot``. The snapshot is the
        # superset the storage returned for the whole policy window; the
        # manifest is what the selection actually judged, after INV-2's
        # ``published_at`` / version-start bound and the tenant filter. Only
        # the second one is the set the failing ratio was computed over, and a
        # ref that reached neither denominator cannot have caused the abstain.
        #
        # The reason filter and the global/target scoping live in the helper so
        # they can be perturbed without an evidence fixture -- see its
        # docstring for why that seam exists.
        unregistered = _abstain_unregistered_subjects(
            selection.bundle.expected,
            reason=reason,
            target=target,
            epochs=epochs,
        )
        if unregistered:
            logger.log(
                TUNER_OUTCOME_LOG_LEVEL,
                "event=open_world_abstain_on_unregistered_subjects org=%s "
                "user_playbook_id=%s reason=%s subjects=%d sample=%s",
                org_id,
                user_playbook_id,
                reason,
                len(unregistered),
                ",".join(unregistered[:3]),
            )
        raise OpenWorldAttemptNotEligibleError(
            reason,
            unattributed_roles=census,
            unregistered_subjects=unregistered,
            coverage=_failing_coverage(selection.bundle),
        )

    # The first eligible attempt can itself be an expired pre-cutover draft.
    # Activate before the freeze so storage can recognize and retire that draft.
    if pipeline is not None:
        try:
            replace(
                pipeline.analysis_store, clock=lambda: resolved_now
            ).reconcile_authority()
        except Exception as exc:  # noqa: BLE001 - bounded by the activation call
            raise OpenWorldAuthorityActivationError(
                "Could not activate offline tuner publication authority"
            ) from exc

    try:
        frozen = OpenWorldEvidenceBundleStore(open_world_storage).freeze(
            selection,
            owner=lease_owner,
            lease_seconds=lease_seconds,
            now=resolved_now,
            shared_compaction=not _is_native_cli_route(generation_model),
        )
    except OpenWorldEvidenceConflictError as exc:
        raise OpenWorldAttemptConflictError(
            "another open-world attempt already holds this target's evidence lease"
        ) from exc
    # A freeze that returns NO claim is the other half of the same refusal: the
    # artifact already existed and its lease is held by somebody else, so the
    # store hands back the record without a writable claim rather than raising.
    # Running without a claim would run unfenced, which is exactly the
    # double-run this endpoint must not cause.
    if frozen.claim is None:
        raise OpenWorldAttemptConflictError(
            "open-world attempt is already claimed by another owner",
            job_id=frozen.job.job_id,
        )

    return OpenWorldAttemptFreeze(
        job_id=frozen.job.job_id,
        user_playbook_id=user_playbook_id,
        bundle_digest=frozen.bundle.digest,
        target=target,
        frozen=frozen,
        snapshot=snapshot,
        outcome_contract=None,
        incumbent=playbook,
        lease_seconds=lease_seconds,
    )


def _log_absorbed_rate_limits(pipeline: OpenWorldPipeline, *, job_id: int) -> None:
    """Emit ONE line naming the rate limits this attempt slept off, if any.

    The transport RECORDS them and this logs them, rather than the transport
    doing both. ``open_world/`` may not import ``offline_tuner.config``, whose
    ``TUNER_OUTCOME_LOG_LEVEL`` every tuner problem line must go through -- its
    approved first-party imports are dependency-free leaves and ``config.py``
    is not one. Hand-rolling the level at the call site
    instead is the exact drift that constant exists to prevent.

    ONE line per attempt, not one per backoff. A fleet-wide limit would
    otherwise emit a WARNING per sleep per org, which is an unbounded signal for
    an event whose whole significance is "this attempt waited".

    Silent when nothing was absorbed: a line saying zero on every successful
    attempt is noise, and the interesting fact is the non-zero case.

    Args:
        pipeline (OpenWorldPipeline): The attempt's sealed pipeline. Its
            ``transport`` is read defensively -- every test double in this
            repository supplies a bare object there.
        job_id (int): The optimizer job, so the line joins the attempt trail.
    """
    absorbed = getattr(pipeline.transport, "absorbed_rate_limits", ())
    if not absorbed:
        return
    logger.log(
        TUNER_OUTCOME_LOG_LEVEL,
        "event=open_world_provider_rate_limited org=%s job_id=%s crossings=%s "
        "shapes=%s budget_remaining_seconds=%s",
        pipeline.org_id,
        job_id,
        len(absorbed),
        ",".join(sorted(set(absorbed))),
        getattr(pipeline.transport, "rate_limit_budget_remaining", None),
    )


def resolve_compaction_model(pipeline: OpenWorldPipeline) -> str | None:
    """Resolve the frozen capacity route without making a provider call.

    ``pipeline.compaction_model`` names the route explicitly; ``"auto"`` takes
    the generation client's own model, whatever provider or host that is.
    """
    model = getattr(pipeline, "compaction_model", "auto")
    if model != "auto":
        return model
    generation = getattr(pipeline, "compaction_generation_client", None)
    return generation.config.model if generation is not None else None


def _is_native_cli_route(model: str | None) -> bool:
    """A ``local-cli/<host>`` route: the host CLI owns model and context.

    Exactly the routes whose provenance the analyst transport admits without
    a catalogue entry; any other uncatalogued route still fails closed.
    """
    return model is not None and model.partition("/")[0] == NATIVE_CLI_ROUTE


def resolve_generation_model(pipeline: OpenWorldPipeline) -> str | None:
    """The route the analysts' requests are generated on, without a provider call."""
    generation = getattr(pipeline, "compaction_generation_client", None)
    return generation.config.model if generation is not None else None


def _compaction_preparer(
    pipeline: OpenWorldPipeline,
    storage: Any,
    freeze: OpenWorldAttemptFreeze,
    now: Callable[[], int] = lambda: int(time.time()),
    *,
    project_id: Callable[[], str],
) -> Any:
    """Construct paid work only when the frozen manifest reserves compaction.

    ``project_id`` is asked only when compaction actually writes, so a caller
    with no project bound pays nothing on an attempt that needs no compaction.
    """
    from reflexio.server.services.offline_tuner.evidence.shared_compaction_checkpoint import (
        protocol_from_metadata,
    )

    protocol = protocol_from_metadata(
        json.loads(freeze.frozen.job.metadata_json or "{}")
    )
    if protocol is not None:
        from reflexio.server.services.offline_tuner.open_world.shared_compaction_preparer import (
            prepare_shared_evidence,
        )

        def shared_prepare(evidence: Any, _frozen: Any, before_call: Any) -> Any:
            model = resolve_compaction_model(pipeline)
            if model is None:
                raise ValueError("compaction model is unavailable")
            return prepare_shared_evidence(
                pipeline=pipeline,
                storage=storage,
                freeze=freeze,
                evidence=evidence,
                before_call=before_call,
                now=now,
                model=model,
                # Asked only once the evidence actually needs compressing.
                project_id=project_id,
            )

        return shared_prepare
    if not any(e.compaction_required for e in freeze.frozen.bundle.expected.events):
        return None
    from dataclasses import replace
    from types import MappingProxyType

    from reflexio.server.services.offline_tuner.open_world.compaction import (
        SessionCompactor,
    )

    def prepare(evidence: Any, frozen: Any, before_call: Any) -> Any:
        from reflexio.server.services.offline_tuner.evidence.compaction import (
            CompactionError,
        )

        generation = pipeline.compaction_generation_client
        if generation is None:
            raise CompactionError("compaction generation client is unavailable")
        model = resolve_compaction_model(pipeline)
        if model is None:
            raise CompactionError("compaction model is unavailable")
        compactor = SessionCompactor(
            LiteLLMClient(
                LiteLLMConfig(
                    model=model,
                    api_key_config=generation.config.api_key_config,
                    fallback_models=[],
                )
            ),
            project_id=project_id(),
        )
        documents = dict(evidence.documents_by_session)
        claim = frozen.claim
        if claim is None:
            raise CompactionError("compaction requires a live claim")
        for key, document in documents.items():
            events = [
                e
                for e in frozen.bundle.expected.events
                if (e.user_id, e.session_id) == key
            ]
            if not any(e.compaction_required for e in events):
                continue
            progress = [0]

            def read_receipt(identity: str, progress: list[int] = progress) -> Any:
                before_call()
                receipt = storage.session_compaction_checkpoint(
                    job_id=freeze.job_id,
                    identity=identity,
                    fence=claim.fence,
                    now=now(),
                )
                if receipt:
                    progress[0] = receipt["batches"]
                return receipt

            def checkpoint(
                identity: str, batches: int, value: Any, progress: list[int] = progress
            ) -> None:
                before_call()
                if batches != -1:
                    progress[0] = batches
                storage.session_compaction_checkpoint(
                    job_id=freeze.job_id,
                    identity=identity,
                    fence=claim.fence,
                    now=now(),
                    receipt={
                        "identity": identity,
                        "batches": progress[0],
                        "complete": batches == -1,
                        "compaction": value.model_dump(mode="json"),
                    },
                )

            documents[key] = compactor.compact(
                document,
                through_request_id=events[0].trajectory_through_request_id,
                governance_epochs=frozen.bundle.target.governance_epoch_vector,
                before_call=before_call,
                checkpoint=checkpoint,
                cached=read_receipt,
            )
        return replace(evidence, documents_by_session=MappingProxyType(documents))

    return prepare


def complete_open_world_attempt(
    *,
    pipeline: OpenWorldPipeline,
    storage: BaseStorage,
    freeze: OpenWorldAttemptFreeze,
    project_id: Callable[[], str],
    now: Callable[[], int] = lambda: int(time.time()),
) -> OpenWorldAttemptResult:
    """Run Phase 3 against the frozen evidence and publish what it accepts.

    The slow half: several qualified analyst calls, each a real provider round
    trip. Runs after the HTTP response has been sent.

    Failure is never silent. ``RuleEvidenceAttemptRunner.run`` converts preparation
    and analysis failures into a durable ``AttemptTerminalFailure`` with a persisted
    diagnostic rather than raising, so a run that decided nothing is readable
    from storage afterwards -- which is the only place the caller can read it,
    because the response was sent before this started.

    Args:
        pipeline (OpenWorldPipeline): The org's sealed pipeline.
        storage (BaseStorage): The same storage the freeze was taken on.
        freeze (OpenWorldAttemptFreeze): The claimed attempt.
        project_id (Callable[[], str]): Answers the project this attempt's
            compaction checkpoints are written under. Asked only when the
            frozen manifest needs compaction.
        now (Callable[[], int]): Unix-seconds clock.

    Returns:
        OpenWorldAttemptResult: Decision, terminal reason, and publication ids.
    """
    open_world_storage = cast(OpenWorldStoragePort, storage)
    claim = freeze.frozen.claim
    if claim is None:
        raise OpenWorldAttemptConflictError(
            "open-world attempt has no claim", job_id=freeze.job_id
        )
    store = replace(pipeline.analysis_store, clock=now)
    lease = AttemptLease(claim=claim)

    def prepare_evidence(before_call: Callable[[], None]) -> Any:
        # Every preparation stage shares the runner's fenced failure boundary.
        # Renew and revalidate before rehydration and each compaction/checkpoint
        # callback, so long sessions do not consume an unrenewed lease.
        store.reconcile_authority()
        before_call()
        evidence = rehydrate_frozen_evidence(
            freeze.frozen, _snapshot_for_frozen_manifest(freeze.snapshot, freeze.frozen)
        )
        prepare = _compaction_preparer(
            pipeline, open_world_storage, freeze, now, project_id=project_id
        )
        return (
            prepare(evidence, freeze.frozen, before_call)
            if prepare is not None
            else evidence
        )

    result = RuleEvidenceAttemptRunner(
        store=store,
        lease=lease,
        lease_seconds=freeze.lease_seconds,
    ).run(frozen=freeze.frozen, incumbent=freeze.incumbent, evidence=prepare_evidence)
    _log_absorbed_rate_limits(pipeline, job_id=freeze.job_id)
    # ``Phase3RunResult`` is ``AttemptDecisionEnvelope | AttemptTerminalFailure``.
    # A terminal failure is a legitimate outcome, not an exception: the analysts
    # may decide the evidence warrants no change. Publishing anyway raises a
    # lease conflict that reads like a publication bug and is really "no
    # candidate was ever accepted".
    decision = getattr(result, "decision", None)
    if decision is None:
        return OpenWorldAttemptResult(
            job_id=freeze.job_id,
            user_playbook_id=freeze.user_playbook_id,
            decision=None,
            terminal_reason=str(getattr(result, "reason", None)),
            abstain_reason=None,
            published=False,
            deployment_lifecycle_id=None,
            successor_user_playbook_id=None,
            rate_limited=bool(getattr(result, "rate_limited", False)),
            policy_transition=bool(getattr(result, "policy_transition", False)),
            output_rejected=bool(getattr(result, "output_rejected", False)),
            failure_detail=getattr(result, "failure_detail", None),
        )
    verdict = str(decision.decision)
    # The candidate's identity lives on the ENVELOPE as ``candidate_digest``,
    # not on the inner decision. ``getattr(decision, "candidate", None)`` -- the
    # natural expression at this point -- is always None here:
    # ``AcceptDecision`` is a strict, ``extra="forbid"`` model carrying only
    # ``decision`` and ``reason``. Reading it that way turns every accepted
    # attempt into "no candidate" and publishes nothing, which is exactly the
    # failure this branch exists to prevent.
    if verdict != "accept" or getattr(result, "candidate_digest", None) is None:
        return OpenWorldAttemptResult(
            job_id=freeze.job_id,
            user_playbook_id=freeze.user_playbook_id,
            decision=verdict,
            terminal_reason=None,
            abstain_reason=(
                str(decision.reason) if decision.reason is not None else None
            ),
            published=False,
            deployment_lifecycle_id=None,
            successor_user_playbook_id=None,
        )
    published = replace(pipeline.publisher, analysis_store=store, clock=now).publish(
        job_id=freeze.job_id, claim=lease.claim
    )
    return OpenWorldAttemptResult(
        job_id=freeze.job_id,
        user_playbook_id=freeze.user_playbook_id,
        decision=verdict,
        terminal_reason=None,
        abstain_reason=None,
        published=True,
        deployment_lifecycle_id=published.deployment_lifecycle_id,
        successor_user_playbook_id=published.successor_user_playbook_id,
    )


#: The abstain reasons an UNREGISTERED governance subject can produce.
#:
#: ``reconstructability_reason`` marks every event touching an unresolved
#: subject ``governance_invalid`` (``evidence/open_world_selection.py``), and
#: ``build_open_world_evidence_bundle`` rolls a failing coverage ratio up into
#: exactly these two labels. They are NOT governance-only -- ordinary thin
#: evidence lands here too -- so the reason alone cannot decide a retry, or a
#: genuinely evidence-poor playbook would retry three times a day forever.
#:
#: This set is therefore a PREFILTER, not the decision. It says which abstains
#: an unregistered subject could possibly explain; whether one actually did is
#: answered by ``_abstain_unregistered_subjects`` naming refs the epoch vector
#: does not carry. Conditioning the retry on what the bootstrap pass did
#: instead would be a proxy with both a false positive
#: (a transient fault against an already-complete registry) and a blind spot
#: (an org already registered, where the pass writes nothing).
GOVERNANCE_ATTRIBUTABLE_ABSTAIN_REASONS: frozenset[str] = frozenset(
    {
        "insufficient_global_reconstructability",
        "insufficient_target_reconstructability",
    }
)
