from typing import ClassVar

from ._base import (
    SQLiteStorageBase,
    _cosine_similarity,
    _effective_search_mode,
    _sanitize_fts_query,
    _true_rrf_merge,
    _vector_rank_rows,
    parse_status,
)
from ._extraction_stream import SQLiteExtractionStreamMixin, SQLiteStreamSQL
from ._extras import ExtrasMixin
from ._lineage import SQLiteLineageMixin
from ._open_world import SQLiteOpenWorldMixin
from ._open_world_attempt import SQLiteOpenWorldAttemptMixin
from ._open_world_evidence import SQLiteOpenWorldEvidenceMixin
from ._open_world_publication import SQLiteOpenWorldPublicationMixin
from ._operations import OperationMixin
from ._profile_lifecycle import SQLiteProfileLifecycleMixin
from ._profile_tuning import (
    ProfileTuningSendInFlightError,
    SQLiteProfileTuningMixin,
    wait_for_profile_tuning_send,
)
from ._requests import RequestMixin
from ._session_outcomes import SessionOutcomeStoreMixin
from ._shadow_verdicts import ShadowVerdictsMixin as SQLiteShadowVerdictsMixin
from ._stall_state import (
    SQLiteStallStateMixin,
    StallReason,
    StallState,
    clear_stall_state,
    get_stall_state,
    init_stall_state_table,
    mark_stall_notified,
    upsert_stall_state,
)
from ._subject_write_gate import SubjectWriteGateMixin
from .agent_run import (
    SQLiteAgentRunStoreMixin,
    SQLitePendingToolCallStoreMixin,
    SQLiteRunToolDependencyStoreMixin,
)
from .base import SQLiteDeletionMixin, SQLiteFtsVecMixin
from .playbook import (
    AgentEvaluationResultStoreMixin,
    AgentPlaybookStoreMixin,
    OptimizationJobStoreMixin,
    PlaybookAggregationStoreMixin,
    PlaybookSourceLinkageMixin,
    UserPlaybookStoreMixin,
)
from .profiles import InteractionStoreMixin, ProfileSearchMixin, ProfileStoreMixin
from .profiles._attention import ProfileAttentionStoreMixin


class SQLiteStorage(
    SQLiteProfileLifecycleMixin,
    SQLiteProfileTuningMixin,
    ProfileAttentionStoreMixin,
    SQLiteExtractionStreamMixin,
    SQLiteAgentRunStoreMixin,
    SQLitePendingToolCallStoreMixin,
    SQLiteRunToolDependencyStoreMixin,
    ProfileStoreMixin,
    InteractionStoreMixin,
    ProfileSearchMixin,
    RequestMixin,
    SessionOutcomeStoreMixin,
    PlaybookAggregationStoreMixin,
    AgentPlaybookStoreMixin,
    UserPlaybookStoreMixin,
    PlaybookSourceLinkageMixin,
    OptimizationJobStoreMixin,
    AgentEvaluationResultStoreMixin,
    SubjectWriteGateMixin,
    SQLiteLineageMixin,
    SQLiteOpenWorldMixin,
    SQLiteOpenWorldEvidenceMixin,
    SQLiteOpenWorldAttemptMixin,
    SQLiteOpenWorldPublicationMixin,
    OperationMixin,
    ExtrasMixin,
    SQLiteStallStateMixin,
    SQLiteShadowVerdictsMixin,
    SQLiteDeletionMixin,
    SQLiteFtsVecMixin,
    SQLiteStorageBase,
):
    """SQLite-based storage with FTS5 and hybrid search."""

    backend_name: ClassVar[str] = "sqlite"

    def ordinary_profile_source_digest(self) -> str | None:
        if type(self) is not SQLiteStorage:
            return super().ordinary_profile_source_digest()
        return None

    def clear_user_data(self, user_id: str) -> dict[str, int]:
        while True:
            # Hold the re-entrant storage lock across the composed clear so a
            # marker cannot land between outcome cleanup and request deletion.
            with self._lock:
                try:
                    return super().clear_user_data(user_id)
                except ProfileTuningSendInFlightError as held:
                    until = held.until
            # Wait outside the lock: the sender needs it to release its hold.
            wait_for_profile_tuning_send(until)


__all__ = [
    "SQLiteStorage",
    "_cosine_similarity",
    "_effective_search_mode",
    "_sanitize_fts_query",
    "_true_rrf_merge",
    "_vector_rank_rows",
    "parse_status",
    "StallReason",
    "StallState",
    "clear_stall_state",
    "get_stall_state",
    "mark_stall_notified",
    "upsert_stall_state",
]
