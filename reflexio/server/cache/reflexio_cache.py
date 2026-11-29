"""Reflexio instance cache with explicit invalidation and version-based auto-eviction."""

import gc
import logging
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from math import inf
from time import monotonic
from typing import Any
from weakref import ReferenceType, ref

from cachetools import Cache, TLRUCache
from pydantic import BaseModel, SecretStr

from reflexio.lib.reflexio_lib import Reflexio
from reflexio.server.api_endpoints.request_context import RequestContext
from reflexio.server.operation_limiter import (
    available_file_descriptors,
    available_memory_for_optional_work,
)
from reflexio.server.services.configurator.config_storage import (
    CONFIG_VERSION_PROBE_FAILED as _PROBE_FAILED,
)
from reflexio.server.services.configurator.config_storage import ConfigVersionProbe
from reflexio.server.services.configurator.configurator import (
    DefaultConfigurator,
    get_configurator_class,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
from reflexio.server.tracing import profile_step

logger = logging.getLogger(__name__)

# Instances also capture process/file-backed model and prompt defaults that do
# not yet carry a shared revision. Retain their existing turnover bound; this
# clock never certifies a failed or unsupported organization revision.
REFLEXIO_CACHE_TTL_SECONDS = 3600

# Type alias for cache key: (org_id, storage_base_dir)
CacheKey = tuple[str, str | None]


# Sentinel returned by ``_probe_version_safe`` when the underlying probe
# raised an exception. Distinguishing "probe failed transiently" from
# "backend can't probe" matters: the former should NOT promote the entry
# to permanent unprobeable state, otherwise a single transient error
# (e.g. brief Postgres reconnect, file lock contention) would silently
# disable version-based auto-eviction for the lifetime of the entry.
# Type alias for version probe results plus the shared failure sentinel.
# ``None`` means "backend doesn't support probing"
# (permanent), the sentinel means "probe raised this time" (transient).
_ProbeResult = ConfigVersionProbe


@dataclass
class _CacheEntry:
    """Per-org cache entry pairing a Reflexio instance with the config version stamped at load time.

    The ``cached_version`` is captured before the instance loads config,
    so a concurrent write cannot stamp an older config with a newer revision.
    On each cache hit we re-probe and evict the entry if the value changed — this catches
    out-of-band config mutations (file edits, sibling-replica writes,
    direct DB updates) that don't go through ``invalidate_reflexio_cache``.

    Attributes:
        reflexio (Reflexio): The cached Reflexio instance.
        cached_version (tuple[str, Any] | None): The version stamp
            captured at load time. ``None`` means "no probe available";
            only a proven revision is shared across requests. Unsupported or
            failed construction-time probes keep the instance uncached, so
            subsequent requests load current policy again.
    """

    reflexio: Reflexio
    cached_version: tuple[str, Any] | None
    expires_at: float = field(
        default_factory=lambda: monotonic() + REFLEXIO_CACHE_TTL_SECONDS
    )
    retained_bytes: int = 0
    file_backed_sqlite: bool = False


def _configuration_bytes(configs: tuple[BaseModel, ...]) -> int:
    """Measure the Python graph retained by saved configuration snapshots."""
    pending: list[Any] = list(configs)
    seen: set[int] = set()
    size = 0
    while pending:
        value = pending.pop()
        identifier = id(value)
        if identifier in seen:
            continue
        seen.add(identifier)
        size += sys.getsizeof(value)
        if isinstance(value, BaseModel):
            pending.extend((vars(value), value.model_fields_set, value.model_extra))
        elif isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, (tuple, list, set, frozenset)):
            pending.extend(value)
        elif isinstance(value, SecretStr):
            pending.append(value.get_secret_value())
    return size


# Time is absolute for each context, including after a change in retained bytes.
_reflexio_cache: TLRUCache[CacheKey, _CacheEntry] = TLRUCache(
    maxsize=inf,
    ttu=lambda _key, entry, _now: entry.expires_at,
    getsizeof=lambda entry: entry.retained_bytes,
)
_reflexio_cache_lock = threading.Lock()
_sqlite_construction_room = threading.Condition()
_sqlite_constructions = 0
# Managed processes without any file-backed context need no descriptor probe.
_seen_file_backed_sqlite = False
_SQLITE_WAL_FILE_COUNT = 3
_REFLEXIO_CONSTRUCTION_LOCK_STRIPES = 64
_reflexio_construction_locks = tuple(
    threading.Lock() for _ in range(_REFLEXIO_CONSTRUCTION_LOCK_STRIPES)
)


def _get_construction_lock(cache_key: CacheKey) -> threading.Lock:
    """Return a bounded striped lock for cold Reflexio construction."""
    return _reflexio_construction_locks[
        hash(cache_key) % _REFLEXIO_CONSTRUCTION_LOCK_STRIPES
    ]


@contextmanager
def _construction_guard(cache_key: CacheKey) -> Iterator[None]:
    from reflexio.server import search_runtime

    lock = _get_construction_lock(cache_key)
    if search_runtime.current() is None:
        with lock:
            yield
        return

    acquired = False
    try:
        with profile_step("reflexio.cache.construction_wait"):
            # Recheck disconnects while the constructor retains ownership;
            # the caller's existing deadline also bounds every lock attempt.
            while not acquired:
                acquired = lock.acquire(timeout=search_runtime.remaining(0.1))
        search_runtime.checkpoint()
        yield
    finally:
        if acquired:
            lock.release()


def _probe_version_safe(reflexio: Reflexio) -> _ProbeResult:
    """Probe the current config version, distinguishing failure from "no probe".

    A failure or unsupported probe cannot certify a warm entry as fresh.
    Both cause a fresh load; the distinct failure sentinel retains accurate
    diagnostics and keeps failed construction-time probes out of the cache.

    Args:
        reflexio (Reflexio): The cached Reflexio instance to probe.

    Returns:
        ``tuple[str, Any]`` on success, ``None`` when the backend
        intentionally doesn't expose a version (permanent), or the
        ``_PROBE_FAILED`` sentinel when the call raised (transient).
    """
    from reflexio.server.search_runtime import config_version

    try:
        return config_version(
            "reflexio", reflexio, None, reflexio.current_config_version
        )
    except Exception as exc:  # noqa: BLE001 - intentional broad catch
        logger.warning(
            "Failed to probe config version for org %s: %s — refreshing before reuse",
            reflexio.org_id,
            exc,
        )
        return _PROBE_FAILED


def prefetch_config_version(org_id: str) -> Future[Any] | None:
    """Check a warm search instance while independent request reads run.

    This only warms the request memo: eviction and construction remain owned
    by get_reflexio after billing passes. Cold requests and a busy worker pool
    skip speculation and leave freshness validation to the normal cache lookup.
    """
    from reflexio.server import search_runtime
    from reflexio.server.services.unified_search_service import try_submit_search_work

    if search_runtime.current() is None:
        return None
    with _reflexio_cache_lock:
        entry = _reflexio_cache.get((org_id, None))
    if entry is None or entry.cached_version is None:
        return None
    return try_submit_search_work(lambda: _probe_version_safe(entry.reflexio))


def _entry_is_fresh(entry: _CacheEntry) -> bool:
    """Reuse an entry only when its captured revision is still proven current."""
    if entry.cached_version is None:
        return False
    with profile_step("reflexio.cache.version_probe", cache_state="hit") as span:
        current_version = _probe_version_safe(entry.reflexio)
        span.set_data("probe_failed", current_version is _PROBE_FAILED)
        span.set_data(
            "probe_supported",
            current_version is not None and current_version is not _PROBE_FAILED,
        )
    return current_version == entry.cached_version


def _entry_weight(
    cache_key: CacheKey, entry: _CacheEntry, snapshots: tuple[BaseModel, ...]
) -> int:
    return (
        _configuration_bytes(snapshots)
        + sys.getsizeof(entry)
        + sys.getsizeof(entry.reflexio)
        + sys.getsizeof(entry.reflexio.request_context)
        + sum(sys.getsizeof(value) for value in cache_key)
    )


def _sqlite_retention_slots(entry: _CacheEntry) -> int | None:
    if not entry.file_backed_sqlite:
        return None
    free_fds = available_file_descriptors()
    # A SQLite WAL context can hold the database, WAL and shared-memory file.
    return free_fds // _SQLITE_WAL_FILE_COUNT if free_fds is not None else None


def _collect_released_sqlite_connections(sqlite_slots: int | None) -> None:
    if sqlite_slots is not None and sqlite_slots <= 2:
        # SQLite connections can outlive their dropped cache entry due to
        # reference cycles. Reclaim unreachable holders before the next cold
        # open when descriptor room is down to two WAL file families.
        gc.collect()


def _cached_sqlite_files() -> list[tuple[float, CacheKey]]:
    """Inspect cached files without promoting entries in the LRU order."""
    return [
        (item.expires_at, key)
        for key in _reflexio_cache
        if (item := Cache.__getitem__(_reflexio_cache, key)).file_backed_sqlite
    ]


def _reclaim_sqlite_descriptors_before_construction(slots: int) -> None:
    with _reflexio_cache_lock, _reflexio_cache.timer:
        _reflexio_cache.expire()
        for _, key in _cached_sqlite_files():
            del _reflexio_cache[key]
    _collect_released_sqlite_connections(slots)


@contextmanager
def _sqlite_construction_guard() -> Iterator[None]:
    """Reserve room for concurrent WAL opens, reclaiming idle holders under pressure."""
    global _sqlite_constructions  # noqa: PLW0603 - reservations protected by the condition
    if not _seen_file_backed_sqlite and not issubclass(
        get_configurator_class(), DefaultConfigurator
    ):
        yield
        return

    from reflexio.server import search_runtime

    with _sqlite_construction_room:
        while True:
            free_fds = available_file_descriptors()
            if free_fds is None:
                break
            unreserved = free_fds // _SQLITE_WAL_FILE_COUNT - _sqlite_constructions
            if unreserved > 2:
                break
            if _sqlite_constructions == 0:
                _reclaim_sqlite_descriptors_before_construction(unreserved)
                break
            _sqlite_construction_room.wait(timeout=search_runtime.remaining(0.1))
        _sqlite_constructions += 1
    try:
        search_runtime.checkpoint()
        yield
    finally:
        with _sqlite_construction_room:
            _sqlite_constructions -= 1
            _sqlite_construction_room.notify_all()


def _retain_entry(
    cache_key: CacheKey, entry: _CacheEntry, budget: int, sqlite_slots: int | None
) -> bool:
    """Retain optional configuration within observed headroom, with the cache locked."""
    global _seen_file_backed_sqlite  # noqa: PLW0603 - sticky process capability
    with _reflexio_cache.timer as now:
        while _reflexio_cache.currsize > budget:
            _reflexio_cache.popitem()
        if sqlite_slots is not None:
            file_entries = _cached_sqlite_files()
            excess = len(file_entries) + 1 - sqlite_slots
            if excess > 0:
                for _, key in sorted(file_entries, key=lambda pair: pair[0])[:excess]:
                    del _reflexio_cache[key]
            if sqlite_slots == 0:
                return False
        if entry.retained_bytes > budget or now >= entry.expires_at:
            return False
        while _reflexio_cache.currsize + entry.retained_bytes > budget:
            _reflexio_cache.popitem()
        _reflexio_cache[cache_key] = entry
        _seen_file_backed_sqlite |= entry.file_backed_sqlite
        return True


def _refresh_entry_retention(
    cache_key: CacheKey, entry_ref: ReferenceType[_CacheEntry]
) -> None:
    """Account for changes without extending lifetime or reviving an old holder."""
    entry = entry_ref()
    if entry is None:
        return

    configurator = entry.reflexio.request_context.configurator
    snapshots = configurator.retained_configurations()
    size = _entry_weight(cache_key, entry, snapshots)
    budget = available_memory_for_optional_work() or 0
    sqlite_slots = _sqlite_retention_slots(entry)
    with _reflexio_cache_lock, _reflexio_cache.timer:
        if _reflexio_cache.get(cache_key) is not entry:
            return
        current = configurator.retained_configurations()
        if tuple(map(id, current)) != tuple(map(id, snapshots)):
            # The newer publication has its own notification.
            return
        del _reflexio_cache[cache_key]
        entry.retained_bytes = size
        _retain_entry(cache_key, entry, budget, sqlite_slots)
    _collect_released_sqlite_connections(sqlite_slots)


def get_reflexio(org_id: str, storage_base_dir: str | None = None) -> Reflexio:
    """Get or create a cached Reflexio instance.

    On cache hit, the entry's stamped config version is re-probed. If
    the persisted version has changed (e.g. config file mtime bumped,
    sibling replica wrote new DB version), the entry is evicted and a
    fresh instance is constructed.

    Args:
        org_id (str): Organization ID
        storage_base_dir (Optional[str]): Base directory for storage (self-host mode)

    Returns:
        Reflexio: Cached or newly created instance
    """
    cache_key: CacheKey = (org_id, storage_base_dir)

    # Cache lookup — held briefly to extract the entry, then released
    # before doing any I/O (file stat, DB query) for the version probe.
    with profile_step("reflexio.cache.lookup") as span:
        with _reflexio_cache_lock:
            entry: _CacheEntry | None = _reflexio_cache.get(cache_key)
        span.set_data("cache_hit", entry is not None)
        span.set_data(
            "has_cached_version",
            entry is not None and entry.cached_version is not None,
        )

    if entry is not None:
        if _entry_is_fresh(entry):
            return entry.reflexio
        # Stale entry. Evict only the entry we inspected: another thread may have
        # already replaced the entry while we were probing.
        # Do NOT close() the evicted instance here: callers receive
        # instances after the cache lock is released, so another thread
        # may still be using the one being evicted. Closing its client
        # pools would cause spurious mid-request failures; correct
        # cleanup would need refcounting, for no demonstrated leak.
        with profile_step("reflexio.cache.evict_stale") as span:
            with _reflexio_cache_lock, _reflexio_cache.timer:
                existing = _reflexio_cache.get(cache_key)
                evicted = existing is entry
                if evicted:
                    del _reflexio_cache[cache_key]
            span.set_data("evicted", evicted)

    # Cache miss (or just-evicted stale entry). Only one request per cache
    # key may construct at a time; construction can initialize storage and
    # run migrations, so parallel cold starts for the same org are not safe.
    with _construction_guard(cache_key):
        with _reflexio_cache_lock:
            entry = _reflexio_cache.get(cache_key)
        if entry is not None:
            # A constructor we waited behind may have loaded before a sibling
            # replica wrote. Validate its captured stamp just like a warm hit.
            if _entry_is_fresh(entry):
                return entry.reflexio
            with _reflexio_cache_lock:
                _reflexio_cache.pop(cache_key, None)

        logger.info(
            "Constructing Reflexio instance for org %s storage_base_dir=%s",
            org_id,
            storage_base_dir,
        )
        with profile_step("reflexio.cache.construct"), _sqlite_construction_guard():
            reflexio = Reflexio(org_id=org_id, storage_base_dir=storage_base_dir)
        with profile_step("reflexio.cache.version_probe", cache_state="miss") as span:
            new_version = reflexio.loaded_config_version()
            span.set_data("probe_failed", new_version is _PROBE_FAILED)
            span.set_data(
                "probe_supported",
                new_version is not None and new_version is not _PROBE_FAILED,
            )

        # A revision that cannot be established never authorizes cross-request
        # reuse. Returning the newly loaded instance still supports adapters
        # without revision probes; a later request loads their policy again.
        if new_version is None or new_version is _PROBE_FAILED:
            if new_version is _PROBE_FAILED:
                logger.warning(
                    "Constructed uncached Reflexio instance for org %s because config version probe failed",
                    org_id,
                )
            return reflexio

        storage = reflexio.request_context.storage
        new_entry = _CacheEntry(
            reflexio=reflexio,
            cached_version=new_version,
            file_backed_sqlite=isinstance(storage, SQLiteStorage)
            and storage.db_path != ":memory:",
        )

        with profile_step("reflexio.cache.store") as span:
            configurator = reflexio.request_context.configurator
            new_entry.retained_bytes = _entry_weight(
                cache_key, new_entry, configurator.retained_configurations()
            )
            budget = available_memory_for_optional_work() or 0
            sqlite_slots = _sqlite_retention_slots(new_entry)
            with _reflexio_cache_lock:
                stored = _retain_entry(cache_key, new_entry, budget, sqlite_slots)
                if stored:
                    entry_ref = ref(new_entry)
                    configurator.set_retention_listener(
                        lambda: _refresh_entry_retention(cache_key, entry_ref)
                    )
            _collect_released_sqlite_connections(sqlite_slots)
            span.set_data("stored", stored)
            return reflexio


def get_cached_request_context(
    org_id: str, storage_base_dir: str | None = None
) -> RequestContext:
    """Get the RequestContext owned by the cached Reflexio instance.

    For background schedulers that fan out per-org work: delegates to
    :func:`get_reflexio` so they share the same cache entry, per-hit
    config-version eviction, striped construction locks, and every
    existing ``invalidate_reflexio_cache`` call site as the request
    path — instead of rebuilding a ``RequestContext`` (config decrypt,
    storage client pools, LiteLLM client) on every tick.

    Named distinctly from the FastAPI ``get_request_context`` dependency
    in ``api_endpoints/request_context.py`` to avoid collisions.

    Args:
        org_id (str): Organization ID
        storage_base_dir (Optional[str]): Base directory for storage (self-host mode)

    Returns:
        RequestContext: The context of the cached (or newly constructed) instance.
    """
    return get_reflexio(org_id, storage_base_dir).request_context


def invalidate_reflexio_cache(org_id: str, storage_base_dir: str | None = None) -> bool:
    """Invalidate cached Reflexio for specific org.

    Wait for in-flight construction, then evict so the next request reloads.

    Args:
        org_id (str): Organization ID to invalidate
        storage_base_dir (Optional[str]): Base directory for storage

    Returns:
        bool: True if entry was removed, False if not found
    """
    cache_key: CacheKey = (org_id, storage_base_dir)
    with _get_construction_lock(cache_key), _reflexio_cache_lock, _reflexio_cache.timer:
        if cache_key in _reflexio_cache:
            del _reflexio_cache[cache_key]
            return True
        return False


def clear_reflexio_cache() -> None:
    """Clear the cache after fencing all in-flight constructors."""
    with ExitStack() as locks:
        for construction_lock in _reflexio_construction_locks:
            locks.enter_context(construction_lock)
        with _reflexio_cache_lock:
            _reflexio_cache.clear()


def get_cache_stats() -> dict:
    """Get cache statistics for monitoring.

    Returns:
        dict: Entry count, estimated retained bytes, and the turnover bound.
    """
    with _reflexio_cache_lock:
        return {
            "current_size": len(_reflexio_cache),
            "retained_bytes": _reflexio_cache.currsize,
            "ttl_seconds": REFLEXIO_CACHE_TTL_SECONDS,
        }
