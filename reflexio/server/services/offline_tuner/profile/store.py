"""``ProfileTuningStore``: what the profile tuner asks of one storage backend.

A store is bound to one organization and one project before the tuner calls
it; no member takes either as an argument. This is a separate port from
``BaseStorage`` and from the open-world playbook port: a backend opts in by
implementing these members.

Decision lifecycle, keyed by ``packet_id`` (unique per project)::

    reserved -> preserve | failed | pending | invalidated
    pending  -> confirmed | rejected | invalidated

``reserved``
    Written by ``reserve_profile_tuning`` before any provider I/O. To retry
    the packet, only ``release_profile_tuning_reservation`` removes it, and
    only while it is still ``reserved`` after a provider refusal. Erasure is
    separate: deleting the profile, clearing the user or purging the profile
    removes the profile's attempts in any status, settled ones included.
``preserve``
    The model kept the profile unchanged. Terminal.
``failed``
    No valid decision was obtained. Terminal; the packet is not retried.
``pending``
    A validated correction awaits confirmation. At most one per profile.
``invalidated``
    The evidence or profile changed before settlement, or a newer pending
    correction for the same profile superseded this one. Terminal.
``confirmed``
    The correction was published as the profile's successor. Terminal.
``rejected``
    The owner withdrew the proposal. Terminal. The packet stays recorded, so
    the same profile version and evidence are never proposed again.

Because ``packet_id`` holds no wall-clock value (see ``inputs``), a reserved
packet is never dispatched again, on any later day, unless its reservation
was released because the provider refused before answering.

Once erasure of a subject has begun, no member may dispatch, write or return
that subject's tuning content: writes return False and reads return nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, Protocol
from uuid import UUID

from reflexio.server.services.offline_tuner.profile.records import (
    DailyProfileTuningProgress,
    MultiSourceProfileCorrection,
    PendingProfileTuning,
    ProfileTuningInput,
    ProfileTuningTarget,
)

ProfileTuningStatus = Literal[
    "reserved",
    "preserve",
    "failed",
    "pending",
    "invalidated",
    "confirmed",
    "rejected",
]


@dataclass(frozen=True)
class ProfileTuningOutcome:
    """One decision's current state, for status display."""

    packet_id: str
    operation_id: UUID
    user_id: str
    profile_id: str
    status: ProfileTuningStatus
    served_model: str | None
    reserved_at: datetime


@dataclass(frozen=True)
class PendingProfileTuningReview:
    """One intact ``pending`` correction, as a reviewer sees it."""

    user_id: str
    predecessor_content: str
    proposal: PendingProfileTuning
    served_model: str | None
    reserved_at: datetime


@dataclass(frozen=True)
class PendingProfileTuningPage:
    """One keyset page of pending corrections.

    ``next_cursor`` resumes the scan after this page, or is None once the scan
    reached the end. A page can hold fewer items than its limit, even none,
    while ``next_cursor`` is set: proposals that no longer hold are skipped.
    """

    items: list[PendingProfileTuningReview]
    next_cursor: int | None


class ProfileTuningStore(Protocol):
    """Durable state for the daily profile tuner in one bound project."""

    def page_profile_tuning_targets(
        self, *, now: int, after: ProfileTuningTarget | None = None
    ) -> list[ProfileTuningTarget]:
        """Return the next bounded page of visible profiles with a non-empty owner.

        Ordered by ``(created_at, profile_id)`` strictly after ``after``, and
        limited to profiles created at or before ``now``.
        """
        ...

    def load_profile_tuning_input(
        self, *, user_id: str, profile_id: str, now: int
    ) -> ProfileTuningInput | None:
        """Read the profile's evidence and build it with ``build_profile_tuning_input``.

        Return None when the profile is not visible at ``now`` or no fresh,
        admitted user message exists since its last modification.
        """
        ...

    def read_daily_profile_tuning_progress(
        self, *, day: date
    ) -> DailyProfileTuningProgress:
        """Return the scan cursor for ``day``, or an empty one when none is stored."""
        ...

    def advance_daily_profile_tuning_progress(
        self,
        *,
        day: date,
        expected: DailyProfileTuningProgress,
        after: ProfileTuningTarget | None,
        complete: bool,
    ) -> bool:
        """Compare-and-set the cursor; return False if ``expected`` is stale.

        The project keeps one cursor. A write for the stored day must match its
        ``revision`` and finds it incomplete; a write for a later day replaces
        it only when ``expected.revision`` is 0. A completed day never advances.
        """
        ...

    def profile_tuning_dispatch_scope(
        self, selected: ProfileTuningInput
    ) -> AbstractContextManager[None]:
        """Hold the reservation and evidence stable while the request is sent.

        Raises ``ProfileTuningDispatchUnavailableError`` on entry unless the
        packet is still ``reserved``, its profile and evidence are unchanged,
        the root request's admitted learning work is still current (the durable
        learning fence), and the subject's erasure has not begun. Holds that
        state, including both fences, until the scope exits.
        """
        ...

    def reserve_profile_tuning(self, selected: ProfileTuningInput) -> bool:
        """Atomically insert the ``reserved`` row keyed by ``packet_id``.

        Called before any provider I/O. Returns False, writing nothing, when the
        packet already exists in any status or its evidence no longer matches,
        so the same input is never dispatched twice.
        """
        ...

    def release_profile_tuning_reservation(self, selected: ProfileTuningInput) -> bool:
        """Remove a packet's reservation so it can be dispatched again later.

        Only for a definite refusal before any answer: a rate limit, an
        overloaded provider, an open breaker or a full local compute cap. A
        timeout or a server or gateway error (500/502/503/504) may have reached
        the model and stays terminal. Call it only when no answer was received.
        Atomically removes the packet and its evidence while the packet is
        still ``reserved``; returns False, changing nothing, once it reached
        any other status or no longer exists.
        """
        ...

    def finish_profile_tuning(
        self,
        selected: ProfileTuningInput,
        outcome: Literal["preserve", "failed"] | MultiSourceProfileCorrection,
        *,
        embedding: Sequence[float] | None = None,
        served_model: str | None = None,
    ) -> bool:
        """Settle a ``reserved`` packet once; return False if it was not reserved.

        ``served_model`` records the model the provider reported, or None when
        no provider answered. A correction requires its ``embedding`` and becomes
        ``pending``. A correction or a ``preserve`` whose evidence or reserved
        predecessor changed since the reservation settles the packet as
        ``invalidated`` instead, and returns False.
        """
        ...

    def get_pending_profile_tuning(
        self, *, user_id: str, proposal_id: str | UUID, lock: bool = False
    ) -> PendingProfileTuning | None:
        """Rebuild a ``pending`` correction while its whole packet still holds.

        ``proposal_id`` is the correction's ``operation_id``. Every evidence row
        reserved with the packet, cited or not, must still match its recorded
        content hash and provenance, and the subject must not be erased. With
        ``lock``, also require the predecessor to be unchanged, and hold the
        profile, the evidence rows and the proposal's ``pending`` state until
        the publication commits.
        """
        ...

    def list_pending_profile_tunings(
        self, *, user_id: str
    ) -> list[PendingProfileTuning]:
        """Return what ``get_pending_profile_tuning`` returns for each of the
        owner's ``pending`` proposals, oldest reservation first."""
        ...

    def mark_profile_tuning_confirmed(
        self, *, user_id: str, proposal_id: str | UUID
    ) -> bool:
        """Move a ``pending`` proposal to ``confirmed`` after it was published.

        Returns False unless the proposal was ``pending``. Call it in the same
        commit as the successor profile write; on False that commit must abort.
        """
        ...

    def reject_pending_profile_tuning(
        self, *, user_id: str, proposal_id: str | UUID
    ) -> bool:
        """Move a ``pending`` proposal bound to the current profile to ``rejected``.

        Discards its proposed content. Returns False if nothing changed.
        """
        ...

    def get_profile_tuning_status(
        self, *, user_id: str, proposal_id: str | UUID
    ) -> ProfileTuningStatus | None:
        """Return the status of the owner's decision with this ``operation_id``.

        Returns None when the owner has no such decision. Raises
        ``SubjectWriteBarrierError`` once erasure of the subject has begun.
        Inside the writer scope the answer holds until the scope commits.
        """
        ...

    def page_pending_profile_tunings(
        self, *, after: int = 0, limit: int
    ) -> PendingProfileTuningPage:
        """Return every owner's intact ``pending`` corrections, in reservation order.

        Scans at most ``limit`` pending rows strictly after the ``after``
        cursor (0 starts the scan), and returns those that
        ``get_pending_profile_tuning`` with ``lock`` would return (predecessor
        and evidence unchanged), skipping subjects whose erasure has begun.
        """
        ...

    def recent_profile_tuning_outcomes(
        self, *, limit: int
    ) -> list[ProfileTuningOutcome]:
        """Return up to ``limit`` decisions, newest reservation first."""
        ...
