"""Shared row-retention policy for storage backends."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from reflexio.removed_env import reject_removed_env
from reflexio.server.env_utils import env_str
from reflexio.server.services.offline_tuner.retention import (
    OPEN_WORLD_TRAJECTORY_RETENTION_SECONDS,
)
from reflexio.server.services.storage.lifecycle_filters import GC_ELIGIBLE_STATUSES

DEFAULT_ROW_RETENTION_LIMIT = 250_000
ROW_RETENTION_DELETE_FRACTION = 0.20
OPEN_WORLD_EVIDENCE_RETENTION_WINDOW_SECONDS = OPEN_WORLD_TRAJECTORY_RETENTION_SECONDS
TOMBSTONE_STATUSES = tuple(sorted(GC_ELIGIBLE_STATUSES))


@dataclass(frozen=True, slots=True)
class RetentionTarget:
    """A physical storage target eligible for row-count retention."""

    name: str
    table_name: str
    order_column: str
    id_columns: tuple[str, ...]
    priority_statuses: tuple[str, ...] = ()
    minimum_age_seconds: int = 0
    fixed_row_limit: int | None = None
    # ``order_column`` holds epoch seconds (an integer), not a timestamp. An age
    # cutoff must be compared in the column's own type: an int against a
    # timestamptz raises on Postgres, and against SQLite's ISO TEXT it silently
    # matches nothing (SQLite orders every INTEGER below every TEXT).
    order_column_epoch: bool = False
    # Raw/event data that expires by the org's plan ``retention_days`` when a
    # ``RetentionPolicy`` sets ``age_days``. Single-key targets only.
    age_retained: bool = False
    # Customer content (raw events and learned knowledge). Under a policy whose
    # ``customer_cap_action`` is ``"alert"`` the row cap on these only alerts.
    customer_data: bool = False
    # Rows are never updated in place after insert. The age pass may then
    # delete by key alone; any other target is deleted only while the row still
    # equals the version that was archived (an upsert mid-archive keeps it).
    append_only: bool = False


@dataclass(frozen=True, slots=True)
class OptimizationRetentionClass:
    """Fixed owner for one optimization artifact lifetime."""

    artifact_class: str
    owner: str


OPTIMIZATION_RETENTION_CLASSES: tuple[OptimizationRetentionClass, ...] = (
    OptimizationRetentionClass("event", "governance_audit"),
    OptimizationRetentionClass("source_reference", "existing_source_retention"),
    OptimizationRetentionClass("staging", "lease_stale_claim"),
    OptimizationRetentionClass("terminal", "lineage_tombstone_grace"),
)


RETENTION_TARGETS: tuple[RetentionTarget, ...] = (
    RetentionTarget(
        "profiles",
        "profiles",
        "created_at",
        ("profile_id",),
        priority_statuses=TOMBSTONE_STATUSES,
        customer_data=True,
    ),
    RetentionTarget(
        "interactions",
        "interactions",
        "created_at",
        ("interaction_id",),
        age_retained=True,
        customer_data=True,
    ),
    RetentionTarget(
        "requests",
        "requests",
        "created_at",
        ("request_id",),
        age_retained=True,
        customer_data=True,
    ),
    RetentionTarget(
        "user_playbooks",
        "user_playbooks",
        "created_at",
        ("user_playbook_id",),
        priority_statuses=TOMBSTONE_STATUSES,
        customer_data=True,
    ),
    RetentionTarget(
        "agent_playbooks",
        "agent_playbooks",
        "created_at",
        ("agent_playbook_id",),
        priority_statuses=TOMBSTONE_STATUSES,
        customer_data=True,
    ),
    RetentionTarget(
        "agent_success_evaluation_result",
        "agent_success_evaluation_result",
        "created_at",
        ("result_id",),
        age_retained=True,
        customer_data=True,
    ),
    # Grouped session target: keyed on (user_id, session_id) — not result_id —
    # so retention always removes whole session snapshots, never a partial
    # per-learning subset. Rows within a session share created_at (earliest
    # request timestamp), so ordering keeps groups adjacent. The session's
    # retrieved-eval _operation_state row is intentionally left in place: it
    # is content-free (digest + counters) and self-heals on the next
    # publish/forced evaluation.
    RetentionTarget(
        "retrieved_learning_evaluation",
        "retrieved_learning_evaluation",
        "created_at",
        ("user_id", "session_id"),
        order_column_epoch=True,
    ),
    RetentionTarget("share_links", "share_links", "created_at", ("id",)),
    # Source links determine source-filtered search and remain valid while both
    # parents survive. Their existing parent cascades own deletion; independent
    # operational eviction would silently remove live playbooks from results.
    RetentionTarget(
        "playbook_optimization_history",
        "playbook_optimization_jobs",
        "created_at",
        ("job_id",),
    ),
    RetentionTarget(
        "user_playbook_exposure_events",
        "user_playbook_exposure_events",
        "ingested_at",
        ("exposure_event_id",),
        minimum_age_seconds=OPEN_WORLD_EVIDENCE_RETENTION_WINDOW_SECONDS,
        fixed_row_limit=DEFAULT_ROW_RETENTION_LIMIT,
        order_column_epoch=True,
        age_retained=True,
        append_only=True,
    ),
    RetentionTarget(
        "skills", "skills", "created_at", ("skill_id",), customer_data=True
    ),
)

# Compatibility for an old adapter or a deferred cursor index. This
# fallback inherits the operational ceiling and has no independent input.
RETRIEVAL_LOG_FALLBACK = RetentionTarget(
    "playbook_retrieval_logs",
    "playbook_retrieval_logs",
    "created_at",
    ("retrieval_log_id",),
)
RETENTION_TARGETS_BY_NAME = {
    target.name: target for target in (*RETENTION_TARGETS, RETRIEVAL_LOG_FALLBACK)
}

# Capacity belongs to complete optimizer histories, rather than independently
# deleting their jobs, candidates, evaluations and events. This physical inventory
# defines accounting units, not independent capacity or lifetime policies.
OPTIMIZATION_HISTORY_TABLES = (
    "playbook_optimization_jobs",
    "playbook_optimization_candidates",
    "playbook_optimization_evaluations",
    "playbook_optimization_events",
)
OPTIMIZATION_HISTORY_TARGET = "playbook_optimization_history"


def optimization_graphs_for_budget(
    rows: Sequence[tuple[int, int]], budget: int
) -> tuple[list[int], int]:
    """Select whole oldest graphs, including one oversize graph for progress.

    Each weight counts the root plus its candidate/evaluation/event rows.
    Callers hold writer locks across reading these weights and deleting roots.
    """
    job_ids: list[int] = []
    physical_rows = 0
    for job_id, weight in rows:
        if physical_rows >= budget:
            break
        job_ids.append(job_id)
        physical_rows += weight
    return job_ids, physical_rows


#: Age-retained targets in the order the age pass visits them. ``interactions``
#: comes before ``requests`` on purpose: the age path deletes a request only once
#: it has no interactions left, so the requests -> interactions cascade can never
#: remove an interaction that was not itself aged out and archived.
AGE_RETAINED_TARGETS: tuple[RetentionTarget, ...] = tuple(
    sorted(
        (target for target in RETENTION_TARGETS if target.age_retained),
        key=lambda target: target.name != "interactions",
    )
)

#: Receives rows the age pass is about to delete, as ``(table_name, rows)``, and
#: returns True only once they are durably stored. Any other outcome -- False or
#: an exception -- leaves the rows in place.
RetentionArchiver = Callable[[str, Sequence[dict[str, Any]]], bool]

CapAction = Literal["delete", "alert"]


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """How one org's data is retained, as resolved by a policy provider.

    The default is OSS behavior, unchanged: no age-based expiry, and every
    target's row cap deletes the oldest 20% when reached.

    Attributes:
        age_days (int | None): Delete ``age_retained`` rows older than this many
            days. ``None`` disables age-based expiry -- the answer whenever the
            org's entitlement is unknown, never a guess.
        enforce_age (bool): False reports what the age pass WOULD delete and
            deletes nothing (``retention.age.would_delete``).
        customer_cap_action (CapAction): What reaching the row cap does to a
            ``customer_data`` target. ``"alert"`` raises an error-level anomaly
            for a human and deletes nothing. Other targets always delete.
        customer_cap_limit (int | None): The row cap for ``customer_data``
            targets under ``"alert"``; ``None`` keeps the env-derived limit.
        archiver (RetentionArchiver | None): Where expiring rows go before they
            are deleted. Enforcement refuses to delete without one.
    """

    age_days: int | None = None
    enforce_age: bool = False
    customer_cap_action: CapAction = "delete"
    customer_cap_limit: int | None = None
    archiver: RetentionArchiver | None = None


#: Applied when no provider is registered (OSS) -- today's behavior.
DEFAULT_RETENTION_POLICY = RetentionPolicy()

#: Applied when a registered provider FAILS. Deletes nothing it was not told to:
#: no age expiry, and customer caps only alert. Falling back to the default
#: instead would turn a provider outage into silent oldest-first deletion.
FAIL_SAFE_RETENTION_POLICY = RetentionPolicy(customer_cap_action="alert")


@dataclass(frozen=True, slots=True)
class CascadeRef:
    """A dependent table that must be cleaned when a retention target's rows
    are deleted.

    Attributes:
        table_name (str): Table whose rows depend on the retention target.
        fk_column (str): Column in ``table_name`` holding the parent target's
            primary key. Always references the first column of the parent
            target's ``id_columns`` (single-key parents only).
    """

    table_name: str
    fk_column: str


# Maps a retention target → its dependent tables that must be deleted first
# when retention removes rows. Keep in sync with the storage backends that
# rely on it (Postgres, Supabase, and the SQLite bespoke implementations).
RETENTION_CASCADES: dict[str, tuple[CascadeRef, ...]] = {
    "requests": (CascadeRef("interactions", "request_id"),),
    "user_playbooks": (
        CascadeRef("agent_playbook_source_user_playbooks", "user_playbook_id"),
    ),
    "agent_playbooks": (
        CascadeRef("agent_playbook_source_user_playbooks", "agent_playbook_id"),
    ),
    "playbook_optimization_history": (
        CascadeRef("playbook_optimization_evaluations", "job_id"),
        CascadeRef("playbook_optimization_events", "job_id"),
        CascadeRef("playbook_optimization_candidates", "job_id"),
    ),
    # Retired writer, live PII — see the RETENTION_TARGETS note above. The
    # cascade only runs when the parent target yielded keys, which requires the
    # parent table to exist, so a dropped pair no-ops without a raw DELETE.
    "playbook_retrieval_logs": (
        CascadeRef("playbook_retrieval_log_items", "retrieval_log_id"),
    ),
}


class RetentionConfigurationError(ValueError):
    """Retention cannot safely reinterpret an invalid or retired policy input."""


def _operational_row_limit(name: str, default: int, env: Mapping[str, str]) -> int:
    raw = env_str(name, env=env)
    if not raw:
        return default
    try:
        limit = int(raw)
    except ValueError:
        limit = -1
    if limit < 0:
        raise RetentionConfigurationError(
            f"{name} must be a nonnegative integer; zero disables row-cap cleanup"
        )
    return limit


def get_row_retention_limits(*, env: Mapping[str, str] | None = None) -> dict[str, int]:
    """Resolve all caps before a sweep can acquire a lease or delete anything.

    Operational targets inherit the shared default unless independently
    overridden. A former-default override plus a custom shared limit is
    ambiguous on upgrade: the previous policy ignored that override. Reject
    it rather than silently activating deletion or lowering the effective cap.
    Customer controls and fixed caps stay independent.
    """
    env = os.environ if env is None else env
    reject_removed_env(
        env,
        {
            "REFLEXIO_ROW_LIMIT_OFFLINE_TUNER_REWARD_LABEL": "",
            "REFLEXIO_ROW_LIMIT_PLAYBOOK_RETRIEVAL_LOGS": "",
        },
    )
    operational_limit = _operational_row_limit(
        "REFLEXIO_OPERATIONAL_ROW_LIMIT", DEFAULT_ROW_RETENTION_LIMIT, env
    )
    limits: dict[str, int] = {}
    reject_removed_env(env, canonical="REFLEXIO_ROW_LIMIT_INTERACTIONS")
    reject_removed_env(env, canonical="REFLEXIO_ROW_LIMIT_AGENT_PLAYBOOKS")
    reject_removed_env(
        env, canonical="REFLEXIO_ROW_LIMIT_PLAYBOOK_OPTIMIZATION_HISTORY"
    )
    for target in RETENTION_TARGETS:
        if target.fixed_row_limit is not None:
            limits[target.name] = target.fixed_row_limit
            continue
        env_name = f"REFLEXIO_ROW_LIMIT_{target.name.upper()}"
        if target.name == OPTIMIZATION_HISTORY_TARGET:
            # Preserve the former combined nominal ceiling, including shared
            # zero-disable, without pretending arbitrary old caps can be summed.
            limits[target.name] = _operational_row_limit(
                env_name, operational_limit * len(OPTIMIZATION_HISTORY_TABLES), env
            )
            continue
        if not target.customer_data:
            limit = _operational_row_limit(env_name, operational_limit, env)
            if (
                env_str(env_name, env=env)
                and limit == DEFAULT_ROW_RETENTION_LIMIT
                and operational_limit != DEFAULT_ROW_RETENTION_LIMIT
            ):
                raise RetentionConfigurationError(
                    f"{env_name} is ambiguous with REFLEXIO_OPERATIONAL_ROW_LIMIT: "
                    "remove the old per-target default to inherit the shared cap, "
                    "or remove the shared setting and configure independent caps."
                )
            limits[target.name] = limit
            continue
        default = DEFAULT_ROW_RETENTION_LIMIT
        limits[target.name] = _get_int_env(env_name, default, env)
    limits[RETRIEVAL_LOG_FALLBACK.name] = operational_limit
    return limits


def delete_count_for_retention(current_count: int) -> int:
    """Return how many rows to delete when a target exceeds its limit."""
    if current_count <= 0:
        return 0
    return max(1, math.ceil(current_count * ROW_RETENTION_DELETE_FRACTION))


def _get_int_env(name: str, default: int, env: Mapping[str, str]) -> int:
    value = env.get(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default
