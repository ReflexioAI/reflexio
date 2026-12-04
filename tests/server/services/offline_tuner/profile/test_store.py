"""``ProfileTuningStore`` stays a small, implementable port."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from typing import Literal
from uuid import UUID

from reflexio.server.services.offline_tuner.profile.records import (
    DailyProfileTuningProgress,
    MultiSourceProfileCorrection,
    PendingProfileTuning,
    ProfileTuningInput,
    ProfileTuningTarget,
)
from reflexio.server.services.offline_tuner.profile.store import (
    PendingProfileTuningPage,
    ProfileTuningOutcome,
    ProfileTuningStatus,
    ProfileTuningStore,
)

MEMBERS = {
    "page_profile_tuning_targets",
    "load_profile_tuning_input",
    "read_daily_profile_tuning_progress",
    "advance_daily_profile_tuning_progress",
    "profile_tuning_dispatch_scope",
    "reserve_profile_tuning",
    "release_profile_tuning_reservation",
    "finish_profile_tuning",
    "get_pending_profile_tuning",
    "list_pending_profile_tunings",
    "mark_profile_tuning_confirmed",
    "reject_pending_profile_tuning",
    "get_profile_tuning_status",
    "page_pending_profile_tunings",
    "recent_profile_tuning_outcomes",
}


class _EmptyStore:
    """Signature-only implementation; pyright checks it against the Protocol."""

    def page_profile_tuning_targets(
        self, *, now: int, after: ProfileTuningTarget | None = None
    ) -> list[ProfileTuningTarget]:
        return []

    def load_profile_tuning_input(
        self, *, user_id: str, profile_id: str, now: int
    ) -> ProfileTuningInput | None:
        return None

    def read_daily_profile_tuning_progress(
        self, *, day: date
    ) -> DailyProfileTuningProgress:
        return DailyProfileTuningProgress()

    def advance_daily_profile_tuning_progress(
        self,
        *,
        day: date,
        expected: DailyProfileTuningProgress,
        after: ProfileTuningTarget | None,
        complete: bool,
    ) -> bool:
        return False

    @contextmanager
    def profile_tuning_dispatch_scope(
        self, selected: ProfileTuningInput
    ) -> Iterator[None]:
        yield

    def reserve_profile_tuning(self, selected: ProfileTuningInput) -> bool:
        return False

    def release_profile_tuning_reservation(self, selected: ProfileTuningInput) -> bool:
        return False

    def finish_profile_tuning(
        self,
        selected: ProfileTuningInput,
        outcome: Literal["preserve", "failed"] | MultiSourceProfileCorrection,
        *,
        embedding: Sequence[float] | None = None,
        served_model: str | None = None,
    ) -> bool:
        return False

    def get_pending_profile_tuning(
        self, *, user_id: str, proposal_id: str | UUID, lock: bool = False
    ) -> PendingProfileTuning | None:
        return None

    def list_pending_profile_tunings(
        self, *, user_id: str
    ) -> list[PendingProfileTuning]:
        return []

    def mark_profile_tuning_confirmed(
        self, *, user_id: str, proposal_id: str | UUID
    ) -> bool:
        return False

    def reject_pending_profile_tuning(
        self, *, user_id: str, proposal_id: str | UUID
    ) -> bool:
        return False

    def get_profile_tuning_status(
        self, *, user_id: str, proposal_id: str | UUID
    ) -> ProfileTuningStatus | None:
        return None

    def page_pending_profile_tunings(
        self, *, after: int = 0, limit: int
    ) -> PendingProfileTuningPage:
        return PendingProfileTuningPage(items=[], next_cursor=None)

    def recent_profile_tuning_outcomes(
        self, *, limit: int
    ) -> list[ProfileTuningOutcome]:
        return []


def test_port_members_are_the_documented_set() -> None:
    declared = {
        name
        for name, value in vars(ProfileTuningStore).items()
        if callable(value) and not name.startswith("_")
    }

    assert declared == MEMBERS


def test_port_is_implementable() -> None:
    store: ProfileTuningStore = _EmptyStore()

    assert store.read_daily_profile_tuning_progress(day=date(2026, 1, 1)) == (
        DailyProfileTuningProgress()
    )
