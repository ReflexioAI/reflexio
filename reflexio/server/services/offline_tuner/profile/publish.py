"""Publish and review profile tuner corrections.

Two publications, two owners:

**Provisional** -- :func:`publish_profile_decision` settles one decided
answer through ``ProfileTuningStore.finish_profile_tuning``: a validated
correction becomes a stored ``pending`` proposal only while the packet is
still ``reserved``, its predecessor and every evidence row are unchanged and
the subject's erasure has not begun; a packet already settled writes
nothing. The daily scheduler step calls it with the dispatch's answer::

    publish_profile_decision(
        store, selected, outcome, *, embedding=None, served_model=None
    ) -> bool

**Canonical** -- a reviewer confirms a pending correction, which
writes it as the predecessor's successor in the profile store, or rejects it::

    confirm_profile_tuning(
        storage, *, user_id, proposal_id, configurator, now=None
    ) -> ProfileTuningReview
    reject_profile_tuning(storage, *, user_id, proposal_id) -> ProfileTuningReview

``proposal_id`` is the correction's ``operation_id``. Each settlement runs in
one storage writer scope, so every check holds until its write commits. A
confirmation that would publish also holds the owner's extraction lease
(busy: ``profile_work_busy``, nothing written), claimed only after a replay,
an unknown or closed proposal, the switch and the learning hold have been
answered without it, all inside the same writer scope, and fenced before
and after the writes, so a lost lease rolls the confirmation back:

* Confirmation re-reads the proposal with ``lock=True`` (its predecessor and
  every evidence row unchanged), checks the predecessor's version, then in
  the same commit writes the successor (new profile, same lifecycle deadline,
  cited messages as its sources, the proposal's stored embedding), supersedes
  the predecessor with a forward link to it (``superseded_by``), moves the
  proposal to ``confirmed`` and records a receipt under
  :func:`profile_repair_receipt_prefix`. A repeated confirmation reads the
  receipt and returns the same successor, also after the superseded
  predecessor and its attempt were deleted. Subject erasure removes the
  receipts with the proposals.
* Rejection moves the proposal to ``rejected``. Its packet stays recorded, so
  the same profile version and evidence are never reserved or proposed again;
  a repeated rejection answers ``rejected`` again.
* ``not_found``: the owner has no proposal with that id. ``conflict``: it
  exists but cannot be settled this way -- the subject is being erased, the
  proposal is closed, its predecessor or evidence changed, or (confirmation
  only) the saved offline-tuner switch is off or the dataset's learning
  authority holds learning. A conflict writes nothing.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast
from uuid import UUID, uuid4

from reflexio.models.api_schema.domain.entities import LineageContext, UserProfile
from reflexio.profile_authoring_protocol import PROFILE_AUTHORING_POLICY
from reflexio.server.services.durable_learning.user_lease import (
    UserLeaseBusyError,
    fence_explicit_extraction,
    user_extraction_lease,
)
from reflexio.server.services.offline_tuner.profile.dispatch import (
    OfflineTunerSwitch,
)
from reflexio.server.services.offline_tuner.profile.receipt import (
    profile_correction_input_digests,
    profile_repair_receipt_prefix,
)
from reflexio.server.services.offline_tuner.profile.records import (
    MultiSourceProfileCorrection,
    ProfileTuningInput,
)
from reflexio.server.services.offline_tuner.profile.store import ProfileTuningStore
from reflexio.server.services.profile import lifecycle
from reflexio.server.services.profile.lifecycle_deadlines import (
    PAYLOAD_FIELDS,
    profile_version,
)
from reflexio.server.services.storage.error import SubjectWriteBarrierError
from reflexio.server.services.storage.storage_base import EntityType, LeaseLostError
from reflexio.server.services.storage.storage_base.learning_transition import (
    LearningPolicyAuthority,
    LearningTransitionBlockedError,
)
from reflexio.server.work_scope import current_project_id

if TYPE_CHECKING:
    from reflexio.server.services.storage.storage_base import BaseStorage

#: The lineage actor recorded on a confirmed successor.
PROFILE_TUNER_ACTOR = "profile_offline_tuner"

ReviewOutcome = Literal["confirmed", "rejected", "not_found", "conflict"]
ConflictCode = Literal[
    "offline_tuner_disabled",
    "learning_held",
    "profile_work_busy",
    "subject_erasing",
    "proposal_closed",
    "proposal_changed",
]

#: Settled decisions that never held a correction: not proposals.
_NOT_PROPOSALS = frozenset({"reserved", "preserve", "failed"})


@dataclass(frozen=True)
class ProfileTuningReview:
    """What one confirmation or rejection did.

    ``profile_id`` names the confirmed successor. ``conflict`` says why a
    ``conflict`` wrote nothing.
    """

    outcome: ReviewOutcome
    profile_id: str | None = None
    conflict: ConflictCode | None = None


class ProfileTuningPublisherStorage(ProfileTuningStore, Protocol):
    """The storage members a review uses: the tuner port plus profile writes."""

    def commit_scope(self) -> AbstractContextManager[None]: ...

    def read_learning_policy_authority(self) -> LearningPolicyAuthority | None: ...

    def governance_subject_ref_for_user(self, user_id: str) -> str: ...

    def get_operation_state(self, service_name: str) -> dict | None: ...

    def create_operation_state(
        self, service_name: str, operation_state: dict
    ) -> None: ...

    def profile_lifecycle_rows(
        self,
        user_id: str,
        project_id: str,
        *,
        after_profile_id: str = "",
        profile_id: str | None = None,
        lock: bool = False,
    ) -> list[dict[str, Any]]: ...

    def add_user_profile(
        self,
        user_id: str,
        user_profiles: list[UserProfile],
        *,
        skip_embedding: bool = False,
        lineage_contexts: list[LineageContext] | None = None,
    ) -> None: ...

    def supersede_record(
        self,
        *,
        entity_type: EntityType,
        incumbent_id: str,
        successor_id: str,
        context: LineageContext,
    ) -> bool: ...


def _conflict(code: ConflictCode) -> ProfileTuningReview:
    return ProfileTuningReview("conflict", conflict=code)


def _stored_profile(row: dict[str, Any]) -> UserProfile:
    """A lifecycle row as a profile, decoded the way ``profile_version`` reads it."""
    value = {key: row[key] for key in PAYLOAD_FIELDS if key in row}
    for key in ("custom_features", "extractor_names", "tags", "source_interaction_ids"):
        if isinstance(value.get(key), str):
            value[key] = json.loads(value[key])
    value["source_interaction_ids"] = value.get("source_interaction_ids") or []
    return UserProfile.model_validate(value)


def profile_tuning_successor(
    predecessor: UserProfile,
    correction: MultiSourceProfileCorrection,
    embedding: Sequence[float],
    *,
    profile_id: str,
    now: int,
) -> UserProfile:
    """The canonical successor a confirmed correction writes. No I/O.

    Keeps the predecessor's owner, source, lifecycle deadline and other
    payload; replaces its content, cites the correction's evidence as its
    sources and adds the predecessor to its lifecycle ancestry.

    Raises:
        ValueError: The correction does not change the content, the
            predecessor carries an explicit forget instruction, or the merged
            lifecycle would move the predecessor's storage deadline.
    """
    evidence = tuple(correction.evidence)
    if (
        not evidence
        or not correction.content.strip()
        or correction.content == predecessor.content
    ):
        raise ValueError("Profile correction requires changed content and evidence")
    if lifecycle.metadata(predecessor).get("explicit_forget_quote"):
        raise ValueError("Profile correction cannot replace a forget instruction")
    features = lifecycle.merge_features(
        [predecessor],
        inherited_features=predecessor.custom_features,
        existing_profiles=[predecessor],
    )
    if lifecycle.expiration_for(features) != predecessor.expiration_timestamp:
        raise ValueError("Profile correction must keep the storage deadline")
    source_span = evidence[0].quote
    if len(evidence) > 1:
        # Same text convention as native profile consolidation.
        source_span = "Original source evidence values (separate excerpts):\n" + (
            "\n\n--- Separate source evidence value ---\n\n".join(
                item.quote for item in evidence
            )
        )
    return predecessor.model_copy(
        update={
            "profile_id": profile_id,
            "content": correction.content,
            "generated_from_request_id": correction.request_id,
            "last_modified_timestamp": now,
            "custom_features": features,
            "source_interaction_ids": [item.interaction_id for item in evidence],
            "source_span": source_span,
            "embedding": [float(value) for value in embedding],
            "expanded_terms": None,
            # Derived from the old content: the tagging pass reclassifies.
            "tags": None,
            "status": None,
            "merged_into": None,
            "superseded_by": None,
        }
    )


def publish_profile_decision(
    store: ProfileTuningStore,
    selected: ProfileTuningInput,
    outcome: Literal["preserve", "failed"] | MultiSourceProfileCorrection,
    *,
    embedding: Sequence[float] | None = None,
    served_model: str | None = None,
) -> bool:
    """Publish one decided answer provisionally: the scheduler step's seam.

    A validated correction becomes ``pending`` (served provisionally); a
    ``preserve`` or ``failed`` is terminal. The store's guards decide: only a
    still-``reserved`` packet settles, once; a changed predecessor or evidence
    settles it ``invalidated`` and an erasing subject writes nothing. Either
    way the answer is False.

    Args:
        store (ProfileTuningStore): The dataset's tuner store.
        selected (ProfileTuningInput): The decided input.
        outcome (Literal["preserve", "failed"] | MultiSourceProfileCorrection):
            The decision; a correction must be ``selected.bind_correction``'s.
        embedding (Sequence[float] | None): The correction's vector.
        served_model (str | None): The model the provider reported.

    Returns:
        bool: Whether the decision was published as given.

    Raises:
        ValueError: The correction does not bind its reserved packet, or its
            embedding does not fit the store.
    """
    return store.finish_profile_tuning(
        selected, outcome, embedding=embedding, served_model=served_model
    )


def _receipt_key(
    storage: ProfileTuningPublisherStorage, user_id: str, proposal_id: UUID
) -> str:
    subject_ref = storage.governance_subject_ref_for_user(user_id)
    return f"{profile_repair_receipt_prefix(subject_ref)}{proposal_id}"


def confirm_profile_tuning(
    storage: ProfileTuningPublisherStorage,
    *,
    user_id: str,
    proposal_id: str | UUID,
    configurator: OfflineTunerSwitch,
    now: int | None = None,
) -> ProfileTuningReview:
    """Publish a pending correction as its predecessor's successor, once.

    Args:
        storage (ProfileTuningPublisherStorage): The bound project's storage.
        user_id (str): The proposal's owner.
        proposal_id (str | UUID): The correction's ``operation_id``.
        configurator (OfflineTunerSwitch): Source of the saved switch; a new
            confirmation needs it on. A repeated one does not.
        now (int | None): Unix seconds for the successor's modification time
            and the expiry check. Defaults to the current time.

    Returns:
        ProfileTuningReview: ``confirmed`` with the successor's ``profile_id``,
        ``not_found``, or ``conflict`` with its code.
    """
    operation_id = UUID(str(proposal_id))
    try:
        # One writer scope holds everything, the lease claim and release
        # included: every refusal, a changed proposal among them, answers
        # before the claim (claiming records user state), no clear can
        # commit between those checks and the claim, and a lease found lost
        # on release rolls the publication back rather than following it.
        with storage.commit_scope():
            refused = _confirm_refusal(storage, user_id, operation_id, configurator)
            if refused is not None:
                return refused
            at = int(time.time()) if now is None else now
            prepared = _prepare_in_scope(storage, user_id, operation_id, at)
            if isinstance(prepared, ProfileTuningReview):
                return prepared
            # The lease keeps an extraction already computing against the
            # predecessor from committing a second replacement after this one.
            with user_extraction_lease(
                cast("BaseStorage", storage), user_id, max_wait_seconds=0
            ):
                return _publish_in_scope(storage, user_id, operation_id, *prepared)
    except SubjectWriteBarrierError:
        return _conflict("subject_erasing")
    except LearningTransitionBlockedError:
        return _conflict("learning_held")
    except (UserLeaseBusyError, LeaseLostError):
        return _conflict("profile_work_busy")


def _confirm_refusal(
    storage: ProfileTuningPublisherStorage,
    user_id: str,
    operation_id: UUID,
    configurator: OfflineTunerSwitch,
) -> ProfileTuningReview | None:
    """Every answer that needs no write, or None when the proposal may publish."""
    status = storage.get_profile_tuning_status(
        user_id=user_id, proposal_id=operation_id
    )
    # The receipt outlives the attempt: deleting the superseded predecessor
    # (lineage reclamation) removes the attempt, never the subject's receipt.
    key = _receipt_key(storage, user_id, operation_id)
    receipt = storage.get_operation_state(key)
    if receipt is not None:
        return ProfileTuningReview(
            "confirmed", profile_id=str(receipt["operation_state"]["profile_id"])
        )
    if status is None or status in _NOT_PROPOSALS:
        return ProfileTuningReview("not_found")
    if status != "pending":
        return _conflict("proposal_closed")
    if not configurator.get_offline_tuner_config(read_saved=True).enabled:
        return _conflict("offline_tuner_disabled")
    # A confirmed successor is a learning write: held while the dataset's
    # learning authority is sealed, armed, absent or on another policy.
    authority = storage.read_learning_policy_authority()
    if (
        authority is None
        or authority.phase != "open"
        or authority.active_policy != PROFILE_AUTHORING_POLICY
    ):
        return _conflict("learning_held")
    return None


def _prepare_in_scope(
    storage: ProfileTuningPublisherStorage,
    user_id: str,
    operation_id: UUID,
    now: int,
) -> tuple[MultiSourceProfileCorrection, UserProfile] | ProfileTuningReview:
    """The locked proposal and its successor, or why it cannot publish."""
    pending = storage.get_pending_profile_tuning(
        user_id=user_id, proposal_id=operation_id, lock=True
    )
    if pending is None:
        return _conflict("proposal_changed")
    correction = pending.correction
    rows = storage.profile_lifecycle_rows(
        user_id,
        current_project_id() or "",
        profile_id=correction.predecessor_id,
        lock=True,
    )
    if (
        not rows
        or rows[0]["status"] is not None
        or rows[0]["expiration_timestamp"] < now
        or profile_version(rows[0]) != correction.predecessor_version
    ):
        return _conflict("proposal_changed")
    try:
        successor = profile_tuning_successor(
            _stored_profile(rows[0]),
            correction,
            pending.embedding,
            profile_id=str(uuid4()),
            now=now,
        )
    except ValueError:
        return _conflict("proposal_changed")
    return correction, successor


def _publish_in_scope(
    storage: ProfileTuningPublisherStorage,
    user_id: str,
    operation_id: UUID,
    correction: MultiSourceProfileCorrection,
    successor: UserProfile,
) -> ProfileTuningReview:
    # The lease must still be ours when the writes commit.
    fence_explicit_extraction(cast("BaseStorage", storage))
    storage.add_user_profile(
        user_id,
        [successor],
        skip_embedding=True,
        lineage_contexts=[
            LineageContext(
                op_kind="create",
                actor=PROFILE_TUNER_ACTOR,
                source_ids=[correction.predecessor_id],
                request_id=correction.request_id,
                reason="reviewed content correction",
            )
        ],
    )
    # Both were proven under the writer just above; a miss aborts the commit.
    if not storage.supersede_record(
        entity_type="profile",
        incumbent_id=correction.predecessor_id,
        successor_id=successor.profile_id,
        context=LineageContext(
            op_kind="revise",
            actor=PROFILE_TUNER_ACTOR,
            source_ids=[correction.predecessor_id],
            request_id=correction.request_id,
            reason="reviewed content correction",
        ),
    ):
        raise RuntimeError("Profile correction predecessor was not superseded")
    if not storage.mark_profile_tuning_confirmed(
        user_id=user_id, proposal_id=operation_id
    ):
        raise RuntimeError("Profile correction proposal was not pending")
    digest = profile_correction_input_digests(correction, tuple(correction.evidence))
    storage.create_operation_state(
        _receipt_key(storage, user_id, operation_id),
        {"input_sha256": digest[0], "profile_id": successor.profile_id},
    )
    # And still ours once every write is staged: a loss rolls them all back.
    fence_explicit_extraction(cast("BaseStorage", storage))
    return ProfileTuningReview("confirmed", profile_id=successor.profile_id)


def reject_profile_tuning(
    storage: ProfileTuningPublisherStorage,
    *,
    user_id: str,
    proposal_id: str | UUID,
) -> ProfileTuningReview:
    """Withdraw a pending correction from serving, for good.

    Args:
        storage (ProfileTuningPublisherStorage): The bound project's storage.
        user_id (str): The proposal's owner.
        proposal_id (str | UUID): The correction's ``operation_id``.

    Returns:
        ProfileTuningReview: ``rejected`` (also when it already was),
        ``not_found``, or ``conflict`` with its code.
    """
    operation_id = UUID(str(proposal_id))
    try:
        # No lease: a rejection writes no profile, only the proposal's status.
        with storage.commit_scope():
            status = storage.get_profile_tuning_status(
                user_id=user_id, proposal_id=operation_id
            )
            if status is None or status in _NOT_PROPOSALS:
                return ProfileTuningReview("not_found")
            if status == "rejected":
                return ProfileTuningReview("rejected")
            if status != "pending":
                return _conflict("proposal_closed")
            if not storage.reject_pending_profile_tuning(
                user_id=user_id, proposal_id=operation_id
            ):
                return _conflict("proposal_changed")
            return ProfileTuningReview("rejected")
    except SubjectWriteBarrierError:
        return _conflict("subject_erasing")


__all__ = [
    "PROFILE_TUNER_ACTOR",
    "ConflictCode",
    "ProfileTuningPublisherStorage",
    "ProfileTuningReview",
    "ReviewOutcome",
    "confirm_profile_tuning",
    "publish_profile_decision",
    "profile_tuning_successor",
    "reject_profile_tuning",
]
