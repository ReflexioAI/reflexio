"""Retention tuning shares operational policy without overriding customer limits."""

import pytest

from reflexio.server.services.storage import retention

OPERATIONAL = (
    "retrieved_learning_evaluation",
    "share_links",
    "playbook_optimization_history",
)
CUSTOMER = (
    "profiles",
    "interactions",
    "requests",
    "user_playbooks",
    "agent_playbooks",
    "agent_success_evaluation_result",
    "skills",
)
SHARED = "REFLEXIO_OPERATIONAL_ROW_LIMIT"


@pytest.fixture(autouse=True)
def clean_policy_environment(monkeypatch):
    for target in retention.RETENTION_TARGETS:
        monkeypatch.delenv(f"REFLEXIO_ROW_LIMIT_{target.name.upper()}", raising=False)
    monkeypatch.delenv("INTERACTION_CLEANUP_THRESHOLD", raising=False)
    monkeypatch.delenv(SHARED, raising=False)


@pytest.mark.parametrize("raw_cap", [None, "", " "])
def test_default_caps_and_registry_partition_are_preserved(monkeypatch, raw_cap):
    if raw_cap is not None:
        monkeypatch.setenv(SHARED, raw_cap)
    limits = retention.get_row_retention_limits()
    assert set(OPERATIONAL) == {
        t.name
        for t in retention.RETENTION_TARGETS
        if not t.customer_data and t.fixed_row_limit is None
    }
    assert set(CUSTOMER) == {
        t.name for t in retention.RETENTION_TARGETS if t.customer_data
    }
    assert limits["playbook_optimization_history"] == 1_000_000
    assert {
        value
        for name, value in limits.items()
        if name != "playbook_optimization_history"
    } == {250_000}


@pytest.mark.parametrize("value", ["0", "1000"])
def test_old_retrieval_log_cap_removal_keeps_only_the_shared_fallback(value):
    key = "REFLEXIO_ROW_LIMIT_PLAYBOOK_RETRIEVAL_LOGS"
    with pytest.raises(ValueError, match=key):
        retention.get_row_retention_limits(env={key: value})
    assert (
        retention.get_row_retention_limits(env={SHARED: "17"})[
            "playbook_retrieval_logs"
        ]
        == 17
    )


def test_blank_shipped_retrieval_cap_is_inert():
    key = "REFLEXIO_ROW_LIMIT_PLAYBOOK_RETRIEVAL_LOGS"
    assert (
        retention.get_row_retention_limits(env={key: "", SHARED: "17"})[
            "playbook_retrieval_logs"
        ]
        == 17
    )


@pytest.mark.parametrize("cap", [0, 17])
def test_one_operational_cap_keeps_customer_and_fixed_limits(monkeypatch, cap):
    monkeypatch.setenv(SHARED, str(cap))
    monkeypatch.setenv("REFLEXIO_ROW_LIMIT_PROFILES", "9")
    monkeypatch.setenv("REFLEXIO_ROW_LIMIT_INTERACTIONS", "11")
    limits = retention.get_row_retention_limits()
    assert limits["playbook_optimization_history"] == 4 * cap
    assert {
        limits[name] for name in OPERATIONAL if name != "playbook_optimization_history"
    } == {cap}
    assert limits["profiles"] == 9
    assert limits["interactions"] == 11
    assert limits["requests"] == 250_000
    assert limits["user_playbook_exposure_events"] == 250_000


@pytest.mark.parametrize("target", OPERATIONAL)
@pytest.mark.parametrize("value", [0, 7, 250000])
def test_independent_operational_override(monkeypatch, target, value):
    monkeypatch.setenv(f"REFLEXIO_ROW_LIMIT_{target.upper()}", str(value))
    limits = retention.get_row_retention_limits()
    assert limits[target] == value
    assert all(
        limits[name]
        == (1_000_000 if name == "playbook_optimization_history" else 250000)
        for name in OPERATIONAL
        if name != target
    )


@pytest.mark.parametrize("target", OPERATIONAL)
@pytest.mark.parametrize("value", ["-1", "invalid"])
def test_invalid_operational_override_is_not_a_deletion_default(
    monkeypatch, target, value
):
    key = f"REFLEXIO_ROW_LIMIT_{target.upper()}"
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=key):
        retention.get_row_retention_limits()


@pytest.mark.parametrize("shared", [0, 7, 500000])
def test_old_default_and_custom_shared_cap_require_disambiguation(monkeypatch, shared):
    # A per-table override equal to the default (250000) beside a custom
    # shared cap is ambiguous. Do not silently turn an inherited zero/high cap
    # into a smaller deleting override.
    monkeypatch.setenv("REFLEXIO_ROW_LIMIT_SHARE_LINKS", "250000")
    monkeypatch.setenv(SHARED, str(shared))
    with pytest.raises(ValueError, match="REFLEXIO_ROW_LIMIT_SHARE_LINKS.*ambiguous"):
        retention.get_row_retention_limits()


def test_mapping_is_complete_policy_authority(monkeypatch):
    monkeypatch.setenv(SHARED, "bad ambient value")
    assert set(retention.get_row_retention_limits(env={}).values()) == {
        250000,
        1_000_000,
    }
    limits = retention.get_row_retention_limits(
        env={
            SHARED: "17",
            "REFLEXIO_ROW_LIMIT_SHARE_LINKS": "0",
            "REFLEXIO_ROW_LIMIT_PLAYBOOK_OPTIMIZATION_HISTORY": "9",
            "REFLEXIO_ROW_LIMIT_PROFILES": "21",
            "REFLEXIO_ROW_LIMIT_INTERACTIONS": "11",
        }
    )
    assert limits["share_links"] == 0
    assert limits["playbook_optimization_history"] == 9
    assert limits["profiles"] == 21
    assert limits["interactions"] == 11
    assert limits["user_playbook_exposure_events"] == 250000


@pytest.mark.parametrize("value", ["-1", "invalid"])
def test_invalid_shared_policy_does_not_fall_back_to_deletion(monkeypatch, value):
    monkeypatch.setenv(SHARED, value)
    with pytest.raises(ValueError, match=SHARED):
        retention.get_row_retention_limits()


@pytest.mark.integration
@pytest.mark.parametrize("source", ["shared", "override"])
@pytest.mark.parametrize("bad_value", ["invalid", "-1", "250000"])
def test_sqlite_sweep_uses_overrides_and_validates_before_storage_queries(
    tmp_path, monkeypatch, source, bad_value
):
    from reflexio.server.services.storage.retention_sweep import sweep_retention_caps
    from reflexio.server.services.storage.sqlite_storage import SQLiteStorage

    storage = SQLiteStorage(
        org_id="operational-policy", db_path=str(tmp_path / "retention.db")
    )
    storage.migrate()
    # This optional enterprise table exercises the existing generic storage seam.
    storage.conn.execute(
        "CREATE TABLE share_links (id TEXT PRIMARY KEY, created_at INTEGER NOT NULL)"
    )
    storage.conn.executemany(
        "INSERT INTO share_links VALUES (?, ?)",
        [("first", 1), ("second", 2), ("third", 3)],
    )
    storage.conn.commit()
    monkeypatch.setenv(SHARED, "0")
    assert sweep_retention_caps(storage.org_id, storage).deleted == 0
    assert storage.count_retention_target_rows("share_links") == 3
    if source == "shared":
        monkeypatch.setenv(SHARED, "2")
    else:
        monkeypatch.setenv("REFLEXIO_ROW_LIMIT_SHARE_LINKS", "2")
    result = sweep_retention_caps(storage.org_id, storage)
    assert not result.failed
    assert result.deleted == 1
    assert [
        r[0]
        for r in storage.conn.execute(
            "SELECT id FROM share_links ORDER BY created_at LIMIT 10"
        )
    ] == ["second", "third"]

    # Cap validation must finish before storage leases, probes, archiving or deletes.
    monkeypatch.setenv("REFLEXIO_ROW_LIMIT_SHARE_LINKS", "0")
    assert sweep_retention_caps(storage.org_id, storage).deleted == 0
    assert storage.count_retention_target_rows("share_links") == 2
    monkeypatch.setenv("REFLEXIO_ROW_LIMIT_SHARE_LINKS", bad_value)
    queries = []
    storage.conn.set_trace_callback(queries.append)
    result = sweep_retention_caps(storage.org_id, storage)
    storage.conn.set_trace_callback(None)
    assert result.failed
    assert result.deleted == 0
    assert queries == []
    assert storage.count_retention_target_rows("share_links") == 2
    storage.conn.close()


def test_invalid_policy_is_rejected_before_scheduler_start(monkeypatch):
    from unittest.mock import MagicMock

    from reflexio.server.services.lineage.gc_scheduler import maybe_start_lineage_gc

    monkeypatch.setenv("REFLEXIO_ROW_LIMIT_SHARE_LINKS", "invalid")
    factory = MagicMock()
    with pytest.raises(ValueError, match="REFLEXIO_ROW_LIMIT_SHARE_LINKS"):
        maybe_start_lineage_gc(factory, bootstrap_org_id="migration-check")
    factory.assert_not_called()


def test_managed_alert_cap_remains_separate_from_operational_cleanup(monkeypatch):
    from reflexio.server.services.storage.retention_sweep import _effective_limits

    monkeypatch.setenv(SHARED, "17")
    policy = retention.RetentionPolicy(
        customer_cap_action="alert", customer_cap_limit=2_000_000
    )
    limits = _effective_limits(policy)
    assert limits["playbook_optimization_history"] == 68
    assert {
        limits[name] for name in OPERATIONAL if name != "playbook_optimization_history"
    } == {17}
    assert {limits[name] for name in CUSTOMER} == {2_000_000}
    assert limits["user_playbook_exposure_events"] == 250_000


@pytest.mark.parametrize("value", ["", "0", "11"])
def test_removed_interaction_cap_requires_explicit_migration(value):
    with pytest.raises(ValueError, match="INTERACTION_CLEANUP_THRESHOLD"):
        retention.get_row_retention_limits(
            env={
                "INTERACTION_CLEANUP_THRESHOLD": value,
                "REFLEXIO_ROW_LIMIT_INTERACTIONS": "11",
            }
        )


@pytest.mark.parametrize("value", ["", "17"])
def test_retired_reward_label_cap_does_not_configure_cleanup(value):
    key = "REFLEXIO_ROW_LIMIT_OFFLINE_TUNER_REWARD_LABEL"
    with pytest.raises(ValueError, match=key):
        retention.get_row_retention_limits(env={key: value})
    assert "offline_tuner_reward_label" not in retention.get_row_retention_limits(
        env={}
    )


def test_exposure_retention_protects_the_reader_evidence_horizon():
    from reflexio.server.services.offline_tuner.evidence.open_world_policy import (
        PRODUCTION_OPEN_WORLD_POLICY,
    )

    target = next(
        target
        for target in retention.RETENTION_TARGETS
        if target.name == "user_playbook_exposure_events"
    )
    assert (
        target.minimum_age_seconds
        == PRODUCTION_OPEN_WORLD_POLICY.historical_window_seconds
    )
