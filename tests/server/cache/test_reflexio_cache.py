"""
Tests for Reflexio instance cache in reflexio.server.cache.reflexio_cache.

Covers:
1. get_reflexio creates and caches a new instance
2. Cache hit returns the same instance
3. Different cache keys (org_id, storage_base_dir) produce separate entries
4. invalidate_reflexio_cache removes found entries and returns False for missing
5. clear_reflexio_cache empties all entries
6. get_cache_stats returns correct structure and values
7. Version-based auto-invalidation: stale entries are evicted on next get
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from typing import cast
from unittest.mock import MagicMock, patch

import pytest

from reflexio.server.cache.reflexio_cache import (
    clear_reflexio_cache,
    get_cache_stats,
    get_cached_request_context,
    get_reflexio,
    invalidate_reflexio_cache,
)
from reflexio.server.services.configurator.config_storage import (
    CONFIG_VERSION_PROBE_FAILED,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.services.storage.sqlite_storage._base import SQLiteStorageBase
from reflexio.server.tracing import configure_tracer

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture(autouse=True)
def _clean_cache():
    """Clear the module-level cache before and after every test."""
    clear_reflexio_cache()
    configure_tracer(None)
    yield
    clear_reflexio_cache()
    configure_tracer(None)


class _RecordingSpan:
    def __init__(self) -> None:
        self.data: dict[str, object] = {}

    def set_data(self, key: str, value: object) -> None:
        self.data[key] = value


class _RecordingTracer:
    def __init__(self) -> None:
        self.started: list[tuple[str, dict[str, object]]] = []
        self.spans: list[_RecordingSpan] = []

    @contextmanager
    def span(self, name: str, **data: object):
        span = _RecordingSpan()
        self.started.append((name, data))
        self.spans.append(span)
        yield span


# =============================================================================
# get_reflexio Tests
# =============================================================================


class TestGetReflexio:
    """Tests for get_reflexio creation and caching behavior."""

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_creates_new_instance_on_cache_miss(self, mock_reflexio_cls: MagicMock):
        """First call with a given key creates a new Reflexio instance."""
        mock_instance = _stub_reflexio(("db", 1))
        mock_reflexio_cls.return_value = mock_instance

        result = get_reflexio("org-1")
        assert result is mock_instance
        mock_reflexio_cls.assert_called_once_with(org_id="org-1", storage_base_dir=None)

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_cache_hit_returns_same_instance(self, mock_reflexio_cls: MagicMock):
        """Second call with the same key returns the cached instance without constructing again."""
        mock_instance = _stub_reflexio(("db", 1))
        mock_reflexio_cls.return_value = mock_instance

        first = get_reflexio("org-1")
        second = get_reflexio("org-1")

        assert first is second
        mock_reflexio_cls.assert_called_once()

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_different_org_ids_produce_separate_entries(
        self, mock_reflexio_cls: MagicMock
    ):
        """Different org_id values result in separate cache entries."""
        mock_a = _stub_reflexio(("db", 1))
        mock_b = _stub_reflexio(("db", 1))
        mock_reflexio_cls.side_effect = [mock_a, mock_b]

        result_a = get_reflexio("org-a")
        result_b = get_reflexio("org-b")

        assert result_a is not result_b
        assert mock_reflexio_cls.call_count == 2

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_different_storage_base_dirs_produce_separate_entries(
        self, mock_reflexio_cls: MagicMock
    ):
        """Same org_id with different storage_base_dir creates separate entries."""
        mock_a = _stub_reflexio(("db", 1))
        mock_b = _stub_reflexio(("db", 1))
        mock_reflexio_cls.side_effect = [mock_a, mock_b]

        result_a = get_reflexio("org-1", storage_base_dir="/path/a")
        result_b = get_reflexio("org-1", storage_base_dir="/path/b")

        assert result_a is not result_b
        assert mock_reflexio_cls.call_count == 2

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_none_vs_string_storage_base_dir(self, mock_reflexio_cls: MagicMock):
        """storage_base_dir=None and a string value produce different cache entries."""
        mock_a = _stub_reflexio(("db", 1))
        mock_b = _stub_reflexio(("db", 1))
        mock_reflexio_cls.side_effect = [mock_a, mock_b]

        result_a = get_reflexio("org-1", storage_base_dir=None)
        result_b = get_reflexio("org-1", storage_base_dir="/data")

        assert result_a is not result_b
        assert mock_reflexio_cls.call_count == 2

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_passes_storage_base_dir_to_constructor(self, mock_reflexio_cls: MagicMock):
        """storage_base_dir is forwarded to the Reflexio constructor."""
        mock_reflexio_cls.return_value = _stub_reflexio(("db", 1))

        get_reflexio("org-1", storage_base_dir="/custom/dir")
        mock_reflexio_cls.assert_called_once_with(
            org_id="org-1", storage_base_dir="/custom/dir"
        )

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_cache_lookup_and_probe_emit_spans(self, mock_reflexio_cls: MagicMock):
        """Cache misses and hits are visible as separate trace spans."""
        tracer = _RecordingTracer()
        configure_tracer(tracer)
        mock_reflexio_cls.return_value = _stub_reflexio(("config", 1))

        first = get_reflexio("org-1")
        second = get_reflexio("org-1")

        assert first is second
        names = [name for name, _data in tracer.started]
        assert names == [
            "reflexio.cache.lookup",
            "reflexio.cache.construct",
            "reflexio.cache.version_probe",
            "reflexio.cache.store",
            "reflexio.cache.lookup",
            "reflexio.cache.version_probe",
        ]
        assert tracer.spans[0].data == {
            "cache_hit": False,
            "has_cached_version": False,
        }
        assert tracer.started[2][1] == {"cache_state": "miss"}
        assert tracer.spans[4].data == {
            "cache_hit": True,
            "has_cached_version": True,
        }
        assert tracer.started[5][1] == {"cache_state": "hit"}

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_concurrent_cache_miss_constructs_once_per_key(
        self, mock_reflexio_cls: MagicMock
    ):
        """Concurrent misses for one org share one construction path."""
        first_constructor_entered = threading.Event()
        release_constructor = threading.Event()
        constructed = _stub_reflexio(("db", 1))

        def construct(**_kwargs):
            first_constructor_entered.set()
            assert release_constructor.wait(timeout=2)
            return constructed

        mock_reflexio_cls.side_effect = construct

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(get_reflexio, "org-1")
            assert first_constructor_entered.wait(timeout=2)
            second = executor.submit(get_reflexio, "org-1")
            release_constructor.set()

            assert first.result(timeout=2) is constructed
            assert second.result(timeout=2) is constructed

        mock_reflexio_cls.assert_called_once_with(org_id="org-1", storage_base_dir=None)


# =============================================================================
# invalidate_reflexio_cache Tests
# =============================================================================


class TestInvalidateReflexioCache:
    """Tests for invalidate_reflexio_cache."""

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_invalidate_existing_entry_returns_true(self, mock_reflexio_cls: MagicMock):
        """Invalidating an existing cache entry returns True."""
        mock_reflexio_cls.return_value = _stub_reflexio(("db", 1))
        get_reflexio("org-1")

        assert invalidate_reflexio_cache("org-1") is True

    def test_invalidate_missing_entry_returns_false(self):
        """Invalidating a non-existent key returns False."""
        assert invalidate_reflexio_cache("no-such-org") is False

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_invalidated_entry_is_recreated_on_next_get(
        self, mock_reflexio_cls: MagicMock
    ):
        """After invalidation, the next get_reflexio creates a fresh instance."""
        mock_first = _stub_reflexio(("db", 1))
        mock_second = _stub_reflexio(("db", 1))
        mock_reflexio_cls.side_effect = [mock_first, mock_second]

        first = get_reflexio("org-1")
        invalidate_reflexio_cache("org-1")
        second = get_reflexio("org-1")

        assert first is not second
        assert mock_reflexio_cls.call_count == 2

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_invalidate_with_storage_base_dir(self, mock_reflexio_cls: MagicMock):
        """Invalidation uses the full cache key including storage_base_dir."""
        mock_reflexio_cls.return_value = _stub_reflexio(("db", 1))
        get_reflexio("org-1", storage_base_dir="/data")

        # Wrong storage_base_dir should not find the entry
        assert invalidate_reflexio_cache("org-1", storage_base_dir=None) is False
        # Correct storage_base_dir should find and remove it
        assert invalidate_reflexio_cache("org-1", storage_base_dir="/data") is True


# =============================================================================
# clear_reflexio_cache Tests
# =============================================================================


class TestClearReflexioCache:
    """Tests for clear_reflexio_cache."""

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_clear_empties_all_entries(self, mock_reflexio_cls: MagicMock):
        """Clearing the cache removes all entries."""
        mock_reflexio_cls.return_value = _stub_reflexio(("db", 1))
        get_reflexio("org-1")
        get_reflexio("org-2")
        get_reflexio("org-3")

        stats_before = get_cache_stats()
        assert stats_before["current_size"] == 3

        clear_reflexio_cache()

        stats_after = get_cache_stats()
        assert stats_after["current_size"] == 0

    def test_clear_on_empty_cache_is_safe(self):
        """Clearing an already empty cache does not raise."""
        clear_reflexio_cache()
        assert get_cache_stats()["current_size"] == 0


# =============================================================================
# get_cache_stats Tests
# =============================================================================


class TestGetCacheStats:
    """Tests for get_cache_stats."""

    def test_returns_expected_keys(self):
        """Stats dict contains current_size, retained_bytes, and ttl_seconds."""
        stats = get_cache_stats()
        assert "current_size" in stats
        assert "retained_bytes" in stats
        assert "ttl_seconds" in stats

    def test_empty_cache_current_size_is_zero(self):
        """Empty cache reports current_size=0."""
        assert get_cache_stats()["current_size"] == 0

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_current_size_increments(self, mock_reflexio_cls: MagicMock):
        """current_size reflects the number of cached entries."""
        mock_reflexio_cls.return_value = _stub_reflexio(("db", 1))

        get_reflexio("org-1")
        assert get_cache_stats()["current_size"] == 1

        get_reflexio("org-2")
        assert get_cache_stats()["current_size"] == 2

    def test_empty_cache_retains_no_weight(self):
        assert get_cache_stats()["retained_bytes"] == 0

    def test_ttl_matches_constant(self):
        """ttl_seconds reports the independent instance turnover bound."""
        from reflexio.server.cache.reflexio_cache import REFLEXIO_CACHE_TTL_SECONDS

        assert get_cache_stats()["ttl_seconds"] == REFLEXIO_CACHE_TTL_SECONDS


# =============================================================================
# Version-based auto-invalidation tests
# =============================================================================


def _stub_reflexio(version: tuple[str, object] | None) -> MagicMock:
    """Model a captured load stamp and independently mutable current revision.

    Each call to ``current_config_version()`` returns the same tuple,
    matching the contract that the probe is cheap and idempotent
    between out-of-band writes.
    """
    instance = MagicMock()
    instance.loaded_config_version.return_value = version
    instance.current_config_version.return_value = version
    return instance


class TestVersionBasedInvalidation:
    """Tests for auto-eviction when the persisted config version changes."""

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_cache_evicts_when_config_file_modified(self, mock_reflexio_cls: MagicMock):
        """A cached entry whose probed version differs from the cached one is rebuilt."""
        # First instance is constructed at version mtime=100.0 — cached.
        # Then someone edits the file out-of-band, bumping mtime to 200.0.
        # The cached instance now reports the new version when probed.
        first = _stub_reflexio(("file", 100.0))
        second = _stub_reflexio(("file", 200.0))
        mock_reflexio_cls.side_effect = [first, second]

        a = get_reflexio("org-1")
        # Simulate an out-of-band file edit by changing what the cached
        # mock reports on its NEXT probe.
        first.current_config_version.return_value = ("file", 200.0)

        b = get_reflexio("org-1")
        assert a is not b
        assert b is second
        assert mock_reflexio_cls.call_count == 2

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_cache_keeps_when_config_file_unchanged(self, mock_reflexio_cls: MagicMock):
        """Identical probe value across hits leaves the cached instance in place."""
        first = _stub_reflexio(("file", 100.0))
        mock_reflexio_cls.return_value = first

        a = get_reflexio("org-1")
        b = get_reflexio("org-1")
        c = get_reflexio("org-1")

        assert a is b is c
        assert mock_reflexio_cls.call_count == 1
        # Only warm hits probe current storage; cold construction uses its
        # already captured load stamp.
        assert first.current_config_version.call_count >= 2

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_cache_handles_none_version(self, mock_reflexio_cls: MagicMock):
        """Unsupported revision probes keep newly loaded instances uncached."""
        first, second = _stub_reflexio(None), _stub_reflexio(None)
        mock_reflexio_cls.side_effect = [first, second]
        assert get_reflexio("org-1") is first
        assert get_reflexio("org-1") is second
        first.current_config_version.assert_not_called()
        second.current_config_version.assert_not_called()
        assert mock_reflexio_cls.call_count == 2
        assert get_cache_stats()["current_size"] == 0

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_probe_failure_reloads_before_reuse(self, mock_reflexio_cls: MagicMock):
        """A failed hit probe cannot certify the old loaded policy as current."""
        first = _stub_reflexio(("file", 100.0))
        second = _stub_reflexio(("file", 200.0))
        mock_reflexio_cls.side_effect = [first, second]
        assert get_reflexio("org-1") is first
        first.current_config_version.side_effect = OSError("disk gone")
        assert get_reflexio("org-1") is second
        assert mock_reflexio_cls.call_count == 2

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_db_version_tuple_evicts_on_change(self, mock_reflexio_cls: MagicMock):
        """The eviction path is generic — works for ('db', int) tuples too, not just file mtimes."""
        first = _stub_reflexio(("db", 1))
        second = _stub_reflexio(("db", 2))
        mock_reflexio_cls.side_effect = [first, second]

        a = get_reflexio("org-1")
        first.current_config_version.return_value = ("db", 2)

        b = get_reflexio("org-1")
        assert a is not b
        assert b is second

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_construction_probe_failure_does_not_disable_future_eviction(
        self, mock_reflexio_cls: MagicMock
    ):
        """A transient probe failure at construction must not poison the entry.

        Earlier code stamped the entry with ``cached_version=None``
        whenever ``_probe_version_safe`` returned None — which conflated
        "backend can't probe" with "probe raised". That permanently
        disabled auto-eviction for the entry. The fix: don't cache an
        instance whose construction probe raised, so the next request
        re-builds and re-probes successfully, and version-based eviction
        works from then on.
        """
        # First instance's construction-time probe raises. Second
        # instance probes cleanly at version 100, then jumps to 200.
        # Third instance (post-eviction) probes at 200.
        first = MagicMock()
        first.org_id = "org-1"
        first.loaded_config_version.return_value = CONFIG_VERSION_PROBE_FAILED

        second = _stub_reflexio(("file", 100.0))
        third = _stub_reflexio(("file", 200.0))
        mock_reflexio_cls.side_effect = [first, second, third]

        # Request 1: construction-time probe raises → instance returned
        # but NOT cached.
        a = get_reflexio("org-1")
        assert a is first
        assert get_cache_stats()["current_size"] == 0

        # Request 2: backend recovers, second construction succeeds and
        # gets cached at version 100.
        b = get_reflexio("org-1")
        assert b is second
        assert get_cache_stats()["current_size"] == 1

        # Request 3: out-of-band edit bumps version to 200; eviction
        # runs because the entry has a real stamp now.
        second.current_config_version.return_value = ("file", 200.0)
        c = get_reflexio("org-1")
        assert c is third
        assert mock_reflexio_cls.call_count == 3


# =============================================================================
# Memory-pressure admission and resizing
# =============================================================================


def test_admission_and_project_growth_respect_available_bytes(monkeypatch):
    from reflexio.models.config_schema import Config
    from reflexio.server.cache import reflexio_cache as cache

    available = [100_000]
    monkeypatch.setattr(
        cache, "available_memory_for_optional_work", lambda: available[0]
    )
    created = []

    def build(**_kwargs):
        instance = _stub_reflexio(("db", 1))
        config = Config(storage_config=None)
        cfg = instance.request_context.configurator
        cfg.retained_configurations.return_value = (config,)
        created.append(instance)
        return instance

    monkeypatch.setattr(cache, "Reflexio", build)
    first = get_reflexio("org")
    entry = cache._reflexio_cache[("org", None)]
    expires = entry.expires_at
    cfg = cast(MagicMock, first.request_context.configurator)
    (org_config,) = cfg.retained_configurations.return_value
    listener = cfg.set_retention_listener.call_args.args[0]
    small = org_config.model_copy(update={"agent_context_prompt": "a" * 2048})
    cfg.retained_configurations.return_value = (org_config, small)
    before = get_cache_stats()["retained_bytes"]
    listener()
    assert before < get_cache_stats()["retained_bytes"] <= available[0]
    assert cache._reflexio_cache[("org", None)].expires_at == expires

    # The borrower can keep using its configuration after cache eviction.
    big = org_config.model_copy(update={"agent_context_prompt": "a" * available[0]})
    cfg.retained_configurations.return_value = (org_config, big)
    listener()
    assert get_cache_stats()["current_size"] == 0
    replacement = get_reflexio("org")
    assert replacement is not first
    assert cfg.retained_configurations.return_value[1] is big
    listener()
    assert get_reflexio("org") is replacement

    available[0] = 0
    assert get_reflexio("new") is created[-1]
    assert get_cache_stats()["current_size"] == 0
    assert get_cache_stats()["retained_bytes"] == 0


def test_stalled_overlay_sizing_does_not_hold_cache_lock_or_replace_new_weight(
    monkeypatch,
):
    from reflexio.models.config_schema import Config
    from reflexio.server.cache import reflexio_cache as cache

    base = Config(storage_config=None)
    old = base.model_copy(update={"agent_context_prompt": "a" * 3000})
    newer = base.model_copy(update={"agent_context_prompt": "b" * 6000})
    instance = _stub_reflexio(("db", 1))
    cfg = instance.request_context.configurator
    cfg.retained_configurations.return_value = (base,)
    monkeypatch.setattr(cache, "Reflexio", lambda **_: instance)
    monkeypatch.setattr(cache, "available_memory_for_optional_work", lambda: 100_000)
    assert get_reflexio("org") is instance
    before = get_cache_stats()["retained_bytes"]
    listener = cfg.set_retention_listener.call_args.args[0]
    original_weight = cache._entry_weight
    entered = threading.Event()
    released = threading.Event()

    def weight(key, entry, snapshots):
        if snapshots[-1] is old:
            entered.set()
            assert released.wait(timeout=5)
        return original_weight(key, entry, snapshots)

    monkeypatch.setattr(cache, "_entry_weight", weight)
    cfg.retained_configurations.return_value = (base, old)
    with ThreadPoolExecutor(max_workers=2) as workers:
        stale = workers.submit(listener)
        try:
            assert entered.wait(timeout=5)
            cfg.retained_configurations.return_value = (base, newer)
            workers.submit(listener).result(timeout=2)
            latest = get_cache_stats()["retained_bytes"]
            assert latest > before
        finally:
            released.set()
        stale.result(timeout=2)

    assert get_cache_stats()["retained_bytes"] == latest
    assert get_reflexio("org") is instance


def test_retention_refresh_uses_one_expiry_snapshot(monkeypatch):
    from weakref import ref

    from cachetools import TLRUCache

    from reflexio.server.cache import reflexio_cache as cache

    times = iter((0, 9, 11))
    store: TLRUCache[cache.CacheKey, cache._CacheEntry] = TLRUCache(
        maxsize=100_000,
        ttu=lambda _key, item, _now: item.expires_at,
        timer=lambda: next(times, 11),
        getsizeof=lambda item: item.retained_bytes,
    )
    monkeypatch.setattr(cache, "_reflexio_cache", store)
    monkeypatch.setattr(cache, "available_memory_for_optional_work", lambda: 100_000)
    key = ("expiry", None)
    instance = _stub_reflexio(("db", 1))
    instance.request_context.configurator.retained_configurations.return_value = ()
    entry = cache._CacheEntry(instance, ("db", 1), expires_at=10)
    store[key] = entry  # t=0

    cache._refresh_entry_retention(key, ref(entry))  # Freeze t=9 through removal.
    assert key not in store  # t=11, original expiry remains in effect.


def test_sqlite_preflight_releases_expired_holders(monkeypatch):
    from weakref import ref

    from cachetools import TLRUCache

    from reflexio.server.cache import reflexio_cache as cache
    from reflexio.server.services.storage.sqlite_storage import _open_admission

    now = [0]
    store: TLRUCache[cache.CacheKey, cache._CacheEntry] = TLRUCache(
        maxsize=100_000,
        ttu=lambda _key, item, _now: item.expires_at,
        timer=lambda: now[0],
    )
    monkeypatch.setattr(cache, "_reflexio_cache", store)
    entry = cache._CacheEntry(
        _stub_reflexio(("db", 1)),
        ("db", 1),
        expires_at=10,
        file_backed_sqlite=True,
    )
    holder = ref(entry)
    store[("expired", None)] = entry
    del entry
    now[0] = 11
    assert store.get(("expired", None)) is None
    assert holder() is not None
    monkeypatch.setattr(
        _open_admission, "available_file_descriptors", lambda: 2 if holder() else 5
    )

    with _open_admission.sqlite_open_admission("cold.db"):
        assert holder() is None


def test_distinct_sqlite_cold_opens_share_one_descriptor_preflight(
    monkeypatch, tmp_path
):
    from reflexio.server.services.storage.sqlite_storage import _base, _open_admission

    first_started = threading.Event()
    second_waiting = threading.Event()
    allow_first_open = threading.Event()
    reserve = _base.reserve_new_sqlite_dataset

    def free_descriptors():
        if first_started.is_set():
            second_waiting.set()
        return 7

    def start_database(path, org_id):
        if org_id == "first":
            first_started.set()
            assert allow_first_open.wait(5)
        else:
            assert allow_first_open.is_set()
        reserve(path, org_id)

    monkeypatch.setattr(_open_admission, "available_file_descriptors", free_descriptors)
    monkeypatch.setattr(_base, "reserve_new_sqlite_dataset", start_database)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(SQLiteStorage, "first", str(tmp_path / "first.db"))
        try:
            assert first_started.wait(5)
            second = pool.submit(SQLiteStorage, "second", str(tmp_path / "second.db"))
            assert second_waiting.wait(5)
            assert not second.done()
        finally:
            allow_first_open.set()
        first.result(timeout=5).conn.close()
        second.result(timeout=5).conn.close()


def test_sqlite_capacity_rechecks_and_only_rejects_file_opens(monkeypatch, tmp_path):
    from reflexio.server.services.storage.error import ReadinessUnavailableError
    from reflexio.server.services.storage.sqlite_storage import _open_admission

    measure = MagicMock(return_value=0)
    release = MagicMock()
    monkeypatch.setattr(_open_admission, "available_file_descriptors", measure)
    monkeypatch.setattr(_open_admission, "_release_idle_holders", release)
    target = tmp_path / "cold.db"
    with pytest.raises(ReadinessUnavailableError, match="file descriptors"):
        SQLiteStorage("cold", str(target))
    assert not target.exists()
    assert measure.call_count == 2
    release.assert_called_once()

    SQLiteStorage("memory", ":memory:").conn.close()
    assert measure.call_count == 2
    release.assert_called_once()


def test_denied_descriptor_counts_do_not_retain_idle_sqlite(tmp_path, monkeypatch):
    import psutil

    resource = pytest.importorskip("resource")

    def denied(_process):
        raise psutil.AccessDenied()

    monkeypatch.setattr(resource, "getrlimit", lambda _resource: (100, 100))
    monkeypatch.setattr(psutil.Process, "num_fds", denied, raising=False)
    from reflexio.server.cache import reflexio_cache as cache

    def unexpected_collect():
        pytest.fail("Missing telemetry should not force garbage collection")

    with monkeypatch.context() as scope:
        scope.setattr(cache.gc, "collect", unexpected_collect)
        context = get_reflexio("restricted-telemetry", str(tmp_path)).request_context
        assert isinstance(context.storage, SQLiteStorage)
        assert context.storage.conn.execute("SELECT 1").fetchone()[0] == 1
        assert get_cache_stats()["current_size"] == 0


def test_file_backed_sqlite_retention_preserves_descriptor_headroom(monkeypatch):
    from reflexio.server.cache import reflexio_cache as cache

    capacity = [15]
    memory = [100_000]
    monkeypatch.setattr(cache, "available_file_descriptors", lambda: capacity[0])
    monkeypatch.setattr(cache, "available_memory_for_optional_work", lambda: memory[0])

    def create(*, org_id, **_kwargs):
        instance = _stub_reflexio(("db", 1))
        instance.request_context.configurator.retained_configurations.return_value = ()
        if org_id != "cloud":
            # A storage stand-in declares a file-backed SQLite context.
            storage = MagicMock(spec=SQLiteStorage)
            storage.db_path = "test.db"
            storage.conn = MagicMock()
            instance.request_context.storage = storage
        return instance

    monkeypatch.setattr(cache, "Reflexio", create)
    cloud = get_reflexio("cloud")
    borrowed = get_reflexio("first")
    assert get_reflexio("first") is borrowed
    get_reflexio("second")
    assert get_cache_stats()["current_size"] == 3

    capacity[0] = 3
    get_reflexio("third")
    assert get_cache_stats()["current_size"] == 2
    assert get_reflexio("cloud") is cloud
    cast(MagicMock, borrowed.request_context.storage).conn.close.assert_not_called()

    capacity[0] = 0
    get_reflexio("fourth")
    assert get_cache_stats()["current_size"] == 1
    assert get_reflexio("cloud") is cloud

    memory[0] = 0
    get_reflexio("fifth")
    assert get_cache_stats()["retained_bytes"] == 0
    assert get_cache_stats()["current_size"] == 0


# =============================================================================
# get_cached_request_context Tests
# =============================================================================


class TestGetCachedRequestContext:
    """Tests for the scheduler-facing delegating accessor."""

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_returns_same_context_on_hit(self, mock_reflexio_cls: MagicMock):
        """Repeated calls return the identical RequestContext without reconstruction."""
        instance = _stub_reflexio(("db", 1))
        mock_reflexio_cls.return_value = instance

        first = get_cached_request_context("org-1")
        second = get_cached_request_context("org-1")

        assert first is instance.request_context
        assert first is second
        mock_reflexio_cls.assert_called_once_with(org_id="org-1", storage_base_dir=None)

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_shares_cache_entry_with_get_reflexio(self, mock_reflexio_cls: MagicMock):
        """The accessor and get_reflexio hit the same entry — one construction total."""
        instance = _stub_reflexio(("db", 1))
        mock_reflexio_cls.return_value = instance

        reflexio = get_reflexio("org-1")
        context = get_cached_request_context("org-1")

        assert context is reflexio.request_context
        mock_reflexio_cls.assert_called_once()

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_evicts_on_version_change(self, mock_reflexio_cls: MagicMock):
        """A config-version bump yields a fresh context on the next call."""
        first = _stub_reflexio(("db", 1))
        second = _stub_reflexio(("db", 2))
        mock_reflexio_cls.side_effect = [first, second]

        a = get_cached_request_context("org-1")
        first.current_config_version.return_value = ("db", 2)

        b = get_cached_request_context("org-1")
        assert a is not b
        assert b is second.request_context
        assert mock_reflexio_cls.call_count == 2

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_explicit_invalidation_forces_reconstruction(
        self, mock_reflexio_cls: MagicMock
    ):
        """invalidate_reflexio_cache also covers contexts handed to schedulers."""
        first = _stub_reflexio(("db", 1))
        second = _stub_reflexio(("db", 1))
        mock_reflexio_cls.side_effect = [first, second]

        a = get_cached_request_context("org-1")
        invalidate_reflexio_cache("org-1")
        b = get_cached_request_context("org-1")

        assert a is not b
        assert mock_reflexio_cls.call_count == 2

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_passes_storage_base_dir(self, mock_reflexio_cls: MagicMock):
        """storage_base_dir is forwarded to the underlying get_reflexio key."""
        instance = _stub_reflexio(("db", 1))
        mock_reflexio_cls.return_value = instance

        context = get_cached_request_context("org-1", storage_base_dir="/custom/dir")

        assert context is instance.request_context
        mock_reflexio_cls.assert_called_once_with(
            org_id="org-1", storage_base_dir="/custom/dir"
        )

    @patch("reflexio.server.cache.reflexio_cache.Reflexio")
    def test_concurrent_calls_construct_once(self, mock_reflexio_cls: MagicMock):
        """Four threads racing on one cold key share a single construction."""
        constructed = _stub_reflexio(("db", 1))
        first_constructor_entered = threading.Event()
        release_constructor = threading.Event()

        def construct(**_kwargs):
            first_constructor_entered.set()
            assert release_constructor.wait(timeout=2)
            return constructed

        mock_reflexio_cls.side_effect = construct

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(get_cached_request_context, "org-1") for _ in range(4)
            ]
            assert first_constructor_entered.wait(timeout=2)
            release_constructor.set()
            results = [future.result(timeout=2) for future in futures]

        assert all(result is constructed.request_context for result in results)
        mock_reflexio_cls.assert_called_once_with(org_id="org-1", storage_base_dir=None)

    def test_different_orgs_get_their_own_sqlite_file_and_do_not_serialize(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Different orgs under one root resolve to different files.

        Dataset isolation: ``_create_sqlite_storage`` resolves the path from
        the org identity, so four orgs under one ``storage_base_dir`` get four
        files (``reflexio_org-0.db`` ...), four locks, and no contention.

        The property worth pinning: one org's rows must never live in another
        org's file. Most tenant tables here carry no
        ``org_id`` column, so the file boundary IS the tenancy boundary.

        The concurrency assertion is the negative half -- if these ever
        collapse back onto one file they will serialize again, and
        ``max_active`` is what notices. It is asserted as ``>= 2`` rather than
        ``== len(org_ids)``: any overlap disproves serialization, and demanding
        that all four overlap would make the test a timing bet.

        Same-org serialization is covered by the sibling
        ``assert_called_once_with(org_id="org-1", ...)`` case above.
        """
        import reflexio.server.cache.reflexio_cache as cache_mod

        storage_base_dir = str(tmp_path)
        org_ids: list[str] = []
        cache_locks: set[int] = set()
        for index in range(256):
            org_id = f"org-{index}"
            lock = cache_mod._get_construction_lock((org_id, storage_base_dir))
            if id(lock) not in cache_locks:
                org_ids.append(org_id)
                cache_locks.add(id(lock))
            if len(org_ids) == 4:
                break
        assert len(org_ids) == 4

        active = 0
        max_active = 0
        counter_lock = threading.Lock()

        original_migrate = SQLiteStorageBase.migrate

        def slow_migrate(_self: SQLiteStorageBase) -> bool:
            nonlocal active, max_active
            with counter_lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.05)
                return original_migrate(_self)
            finally:
                with counter_lock:
                    active -= 1

        monkeypatch.setattr(SQLiteStorageBase, "migrate", slow_migrate)
        start = threading.Barrier(len(org_ids))

        def construct(org_id: str):
            start.wait(timeout=2)
            return get_cached_request_context(org_id, storage_base_dir)

        with ThreadPoolExecutor(max_workers=len(org_ids)) as executor:
            contexts = list(executor.map(construct, org_ids))

        try:
            # The tenancy property: one file per org, never a shared one.
            db_paths = []
            for context in contexts:
                storage = context.storage
                assert isinstance(storage, SQLiteStorage)
                db_paths.append(str(storage.db_path))
            assert len(set(db_paths)) == len(org_ids), (
                f"orgs share a SQLite file, so their rows commingle: {db_paths}"
            )
            assert len({id(context.storage) for context in contexts}) == len(org_ids)
            # The negative half: distinct files must not contend on one lock.
            assert max_active >= 2, (
                "migrations serialized, so these orgs are back on one file"
            )
        finally:
            # Reflexio construction starts discovery against these connections.
            # Join that owner before closing SQLite, outside the registry lock
            # which discovery itself acquires. Leave other directories intact.
            from reflexio.server.services.durable_learning import local

            with local._lock:
                scheduler = local._schedulers.pop(storage_base_dir, None)
                local._contexts.discard_directory(storage_base_dir)
            if scheduler is not None:
                scheduler.stop()
                assert not scheduler.is_running()
            for context in contexts:
                storage = context.storage
                assert isinstance(storage, SQLiteStorage)
                storage.conn.close()


def test_prefetch_overlaps_independent_work_and_reuses_fresh_version(monkeypatch):
    """One fresh read retains request context and causes normal stale eviction."""
    from contextvars import ContextVar

    from reflexio.server import search_runtime
    from reflexio.server.cache import reflexio_cache as cache

    started = threading.Event()
    release = threading.Event()
    old = MagicMock(org_id="prefetch-org")
    replacement = _stub_reflexio(("db", 2))
    project: ContextVar[str | None] = ContextVar("test_project", default=None)
    project_token = project.set("test-project")

    def version():
        assert search_runtime.current() is scope
        assert project.get() == "test-project"
        started.set()
        assert release.wait(2)
        return ("db", 2)

    old.current_config_version.side_effect = version
    replacement.current_config_version.return_value = ("db", 2)
    cache._reflexio_cache[("prefetch-org", None)] = cache._CacheEntry(old, ("db", 1))
    monkeypatch.setattr(cache, "Reflexio", lambda **_kwargs: replacement)
    scope = search_runtime.SearchScope(deadline=time.monotonic() + 5)
    token = search_runtime._scope.set(scope)
    try:
        future = cache.prefetch_config_version("prefetch-org")
        assert future is not None
        assert started.wait(2)
        assert not future.done()  # independent billing work can run here
        assert future in scope.futures
        release.set()
        search_runtime.result(future)
        assert cache.get_reflexio("prefetch-org") is replacement
        assert old.current_config_version.call_count == 1
    finally:
        release.set()
        search_runtime._scope.reset(token)
        project.reset(project_token)


def test_saturated_search_pool_declines_speculative_prefetch(monkeypatch):
    from reflexio.server import search_runtime
    from reflexio.server.cache import reflexio_cache as cache
    from reflexio.server.services import unified_search_service as search

    org = "saturated-prefetch"
    warmed = _stub_reflexio(("db", 1))
    warmed.current_config_version.return_value = ("db", 2)
    replacement = _stub_reflexio(("db", 2))
    cache._reflexio_cache[(org, None)] = cache._CacheEntry(warmed, ("db", 1))
    monkeypatch.setattr(cache, "Reflexio", lambda **_kwargs: replacement)
    started = threading.Event()
    release = threading.Event()

    def occupied():
        started.set()
        assert release.wait(3)

    executor = search._SearchWorkerPool(
        max_workers=1, thread_name_prefix="prefetch-test"
    )
    with ExitStack() as cleanup:
        cleanup.callback(executor._executor.shutdown)
        cleanup.callback(release.set)
        monkeypatch.setattr(search, "_SEARCH_FANOUT_EXECUTOR", executor)
        pending = executor.submit(occupied)
        assert started.wait(2)
        scope = search_runtime.SearchScope(deadline=time.monotonic() + 2)
        token = search_runtime._scope.set(scope)
        try:
            assert cache.prefetch_config_version(org) is None
            assert not scope.futures
            assert not scope.active
            assert not scope.phase_counts
            warmed.current_config_version.assert_not_called()
            assert cache.get_reflexio(org) is replacement
            assert warmed.current_config_version.call_count == 1
            assert not pending.done()
        finally:
            search_runtime._scope.reset(token)
            release.set()
        pending.result(timeout=2)


def test_prefetch_never_constructs_cold_or_nonsearch_instances(monkeypatch):
    from reflexio.server import search_runtime
    from reflexio.server.cache import reflexio_cache as cache

    constructor = MagicMock()
    monkeypatch.setattr(cache, "Reflexio", constructor)
    assert cache.prefetch_config_version("missing") is None
    token = search_runtime._scope.set(search_runtime.SearchScope())
    try:
        assert cache.prefetch_config_version("missing") is None
        cache._reflexio_cache[("missing", None)] = cache._CacheEntry(MagicMock(), None)
        assert cache.prefetch_config_version("missing") is None
    finally:
        search_runtime._scope.reset(token)
    constructor.assert_not_called()
