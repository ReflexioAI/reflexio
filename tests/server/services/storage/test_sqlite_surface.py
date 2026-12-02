"""Surface guard: SQLiteStorage public methods vs BaseStorage ABC.

Asserts that SQLiteStorage exposes the full BaseStorage public interface plus
only the explicitly-allowed retention and aggregation-preparation extras.  This is the OSS-side
drop-a-method tripwire for the playbook decomposition.
"""

from __future__ import annotations

from reflexio.server.services.local_offline_tuner.runner import (
    OpenWorldTunerStatusReads,
)
from reflexio.server.services.offline_tuner.open_world_port import (
    OpenWorldStoragePort,
)
from reflexio.server.services.offline_tuner.profile.store import ProfileTuningStore
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.storage.storage_base import BaseStorage

_OPTIONAL_OPTIMIZER_METHODS = frozenset(
    {
        "advance_playbook_optimization_stage",
        "claim_playbook_optimization_job",
        "commit_user_playbook_publication",
        "create_or_get_playbook_optimization_job",
        "get_playbook_optimization_artifact",
        "get_playbook_optimization_job",
        "get_user_playbook_publication_subject_epochs",
        "load_user_playbook_publication_result",
        "reclaim_playbook_optimization_job",
        "renew_playbook_optimization_job_lease",
        "stage_user_playbook_publication",
        "upsert_playbook_optimization_artifact",
        "claim_user_playbook_publication",
    }
)

# RetentionMixin helpers are present on SQLiteStorage but not declared in the
# BaseStorage ABC — intentional; subclasses opt into retention without the ABC
# requiring it.
_RETENTION_MIXIN_METHODS: frozenset[str] = frozenset(
    {
        "count_retention_target_rows",
        "estimate_retention_target_rows",
        "probe_retention_targets",
        "delete_oldest_retention_target_rows",
        "expire_retention_target_rows",
        "gc_retired_optimization_jobs",
    }
)

# The aggregator discovers these paired optional hooks on the concrete backend.
# Keeping them outside the ABC preserves legacy backend behavior and avoids
# advertising prepared persistence on a backend that still computes during save.
_AGGREGATION_PREPARATION_METHODS: frozenset[str] = frozenset(
    {"prepare_agent_playbooks_for_save", "save_prepared_agent_playbooks"}
)
_ALLOWED_EXTRAS = _RETENTION_MIXIN_METHODS | _AGGREGATION_PREPARATION_METHODS


_HELPER_METHODS: frozenset[str] = frozenset({"close", "handle_exceptions"})


def _public_methods(cls: type) -> frozenset[str]:
    return frozenset(
        name
        for name in dir(cls)
        if not name.startswith("_")
        and name not in _HELPER_METHODS
        and callable(getattr(cls, name))
    )


def test_sqlite_surface_matches_base_abc() -> None:
    """SQLiteStorage public surface == ABC plus explicit optional capabilities.

    Fails if any method is dropped from or added to SQLiteStorage without a
    matching update to BaseStorage.  The allowlist captures capabilities intentionally implemented by SQLite
    without requiring them on legacy backend subclasses.
    """
    sqlite_methods = _public_methods(SQLiteStorage)
    base_methods = _public_methods(BaseStorage)
    # Open-world port members SQLite implements. The port is a Protocol, not
    # part of the ABC, so its members are derived from it rather than listed.
    port_members = _public_methods(OpenWorldStoragePort) - base_methods
    # The local tuner's status reads: a separate Protocol, derived the same way.
    status_members = _public_methods(OpenWorldTunerStatusReads) - base_methods
    # The profile tuner store: another Protocol, derived the same way.
    profile_tuning_members = _public_methods(ProfileTuningStore) - base_methods
    allowed = _ALLOWED_EXTRAS | port_members | status_members | profile_tuning_members

    # Membership guard: fail if a retention-allowlisted method is dropped from
    # SQLiteStorage (the subtraction check below stays green in that case).
    assert _ALLOWED_EXTRAS.issubset(sqlite_methods), (
        f"Optional capability allowlist contains methods absent from SQLiteStorage: "
        f"{_ALLOWED_EXTRAS - sqlite_methods}"
    )

    assert sqlite_methods - allowed == base_methods, (
        f"SQLiteStorage method delta vs BaseStorage ABC "
        f"(optional capabilities={_ALLOWED_EXTRAS}, port members):\n"
        f"  extra sqlite (not in allowlist): "
        f"{sqlite_methods - base_methods - allowed}\n"
        f"  extra base (missing in sqlite): {base_methods - sqlite_methods}"
    )


def test_optimizer_capability_is_optional_for_legacy_storage_backends() -> None:
    """A backend implementing the pre-replay ABC remains instantiable."""

    def legacy_implementation(*args: object, **kwargs: object) -> None:
        del args, kwargs

    legacy_methods = dict.fromkeys(
        BaseStorage.__abstractmethods__ - _OPTIONAL_OPTIMIZER_METHODS,
        legacy_implementation,
    )
    legacy_storage_type = type("LegacyStorage", (BaseStorage,), legacy_methods)

    storage = legacy_storage_type(org_id="legacy-org")

    for operation in (
        lambda: storage.get_playbook_optimization_job(1),
        lambda: storage.get_user_playbook_publication_subject_epochs(1),
    ):
        try:
            operation()
        except NotImplementedError as exc:
            assert "does not support" in str(exc)
        else:
            raise AssertionError("optional optimizer operation unexpectedly succeeded")
