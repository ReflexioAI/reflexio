from abc import ABC
from collections.abc import Sequence
from typing import ClassVar

from reflexio.models.api_schema.domain import Status


def matches_status_filter(
    item_status: Status | None,
    status_filter: Sequence[Status | None],
) -> bool:
    """Check whether an item's status matches a status filter list (Python-side filtering).

    Args:
        item_status (Status | None): The item's current status
        status_filter (Sequence[Status | None]): Allowed status values

    Returns:
        bool: True if the item passes the filter
    """
    has_none = None in status_filter
    status_strings = [
        s.value for s in status_filter if s is not None and hasattr(s, "value")
    ]
    if has_none and item_status is None:
        return True
    item_val = (
        item_status.value
        if item_status is not None and hasattr(item_status, "value")
        else item_status
    )
    if item_val in status_strings:
        return True
    return has_none and not status_strings and item_status is None


class BaseStorageCore(ABC):  # noqa: B024
    """Base class for storage. Abstract methods are defined in mixin classes."""

    # Capability flag — backends that implement `_get_embedding` set this to True.
    supports_embedding: ClassVar[bool] = False

    # Concrete backends resolve and assign this during initialization. Unified
    # search requires the exact model name to select its retrieval policy; a
    # backend that omits it is incomplete and should fail rather than silently
    # falling back to another model's threshold.
    embedding_model_name: str

    # Capability flag — backends that can serve every unified-search arm in a
    # single database round trip expose a `unified_hybrid_search` method and
    # set this to True (see reflexio.server.services.unified_search_service).
    supports_unified_hybrid_search: ClassVar[bool] = False

    def _can_run_bounded_combined_search(self) -> bool:
        """Whether the request worker can run this store's combined read.

        Opting in requires bounded admission, query execution and cleanup.
        The check itself must not wait or change transaction ownership.
        """
        return False

    def __init__(self, org_id: str, base_dir: str | None = None) -> None:
        self.org_id = org_id
        if base_dir is None:
            from reflexio.server import LOCAL_STORAGE_PATH

            base_dir = LOCAL_STORAGE_PATH
        self.base_dir = base_dir

    @property
    def _query_embedding_cache_identity(self) -> object:
        """Lifetime identity without retaining the storage or its connections."""
        return vars(self).setdefault("_query_embedding_cache_token", object())

    def governance_subject_ref_for_user(self, user_id: str) -> str | None:  # noqa: ARG002
        """Resolve a trusted owner identity; ``None`` for a store keeping no refs.

        A store that stamps governance subject refs on its rows (SQLite and the
        managed backends) overrides this with the same derivation it stores.
        Callers must never infer this identity from a supplied learning row.
        """
        return None

    # Migrate
    def migrate(self) -> bool:
        """Handle migration to transform the storage to the latest format.

        Returns:
            A boolean indicating whether migration is successful.
        """
        return True

    def check_migration_needed(self) -> bool:
        """Check if storage needs migration. Returns False by default (no migration needed).

        Returns:
            bool: True if migration is needed, False otherwise
        """
        return False

    # `count_retention_target_rows` and `delete_oldest_retention_target_rows`
    # are provided by concrete backends via `RetentionMixin`. They are
    # intentionally not declared abstract here so that test doubles can
    # subclass BaseStorage without implementing retention.
