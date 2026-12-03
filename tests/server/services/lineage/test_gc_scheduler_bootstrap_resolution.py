"""The lineage-GC bootstrap org is re-resolved every full tick.

Regression for Sentry PYTHON-FASTAPI-1CB: the bootstrap org chosen at process
start was deleted later, and every following tick failed reading its config
("Organization 25 not found") until the process restarted.
"""

import types

import pytest

from reflexio.server.auth import DEFAULT_ORG_ID
from reflexio.server.services.lineage import gc_scheduler
from reflexio.server.services.lineage.gc_scheduler import (
    LineageGCScheduler,
    maybe_start_lineage_gc,
)


@pytest.fixture(autouse=True)
def _isolate_hooks():
    gc_scheduler.clear_global_sweeps()
    gc_scheduler.clear_always_global_sweeps()
    yield
    gc_scheduler.clear_global_sweeps()
    gc_scheduler.clear_always_global_sweeps()


def _fleet(existing: set[str]):
    built: list[str] = []

    def request_context_factory(org_id: str):
        built.append(org_id)
        if org_id not in existing:
            raise RuntimeError(f"Organization {org_id} not found")
        return types.SimpleNamespace(
            configurator=types.SimpleNamespace(get_config=types.SimpleNamespace)
        )

    return request_context_factory, built


def _stub_tick_work(scheduler: LineageGCScheduler, monkeypatch) -> list[list[str]]:
    swept: list[list[str]] = []
    monkeypatch.setattr(scheduler, "_discover_org_ids", lambda _ctx: ["25", "27"])
    monkeypatch.setattr(scheduler, "_org_fanout_workers", lambda _ctx: 1)

    def gc_tick(org_ids: list[str], *, max_workers: int) -> None:
        del max_workers
        swept.append(org_ids)

    monkeypatch.setattr(scheduler, "_gc_tick", gc_tick)
    monkeypatch.setattr(scheduler, "_run_global_sweeps", lambda _cfg: None)
    return swept


def test_deleted_bootstrap_org_is_replaced_on_the_next_tick(monkeypatch):
    existing = {"25", "27"}
    lowest = ["25"]
    factory, built = _fleet(existing)
    scheduler = LineageGCScheduler(
        request_context_factory=factory,  # type: ignore[arg-type]
        bootstrap_org_id="25",
        bootstrap_org_id_resolver=lambda: lowest[0],
    )
    swept = _stub_tick_work(scheduler, monkeypatch)

    first = scheduler._run_once()
    assert first != gc_scheduler._FAILED_TICK_RETRY_SECONDS
    assert built == ["25"]

    # The bootstrap org is deleted while the process keeps running.
    existing.discard("25")
    lowest[0] = "27"
    scheduler._next_full_sweep = None

    second = scheduler._run_once()
    assert second != gc_scheduler._FAILED_TICK_RETRY_SECONDS
    assert built == ["25", "27"]
    assert scheduler.bootstrap_org_id == "27"
    assert len(swept) == 2


def _org_repository_down() -> list[str]:
    raise RuntimeError("org repository unavailable")


def test_a_failed_lookup_keeps_the_last_real_bootstrap_org(monkeypatch):
    """A resolver that falls back to DEFAULT_ORG_ID must not drop a usable org."""
    factory, built = _fleet({"25"})
    scheduler = LineageGCScheduler(
        request_context_factory=factory,  # type: ignore[arg-type]
        bootstrap_org_id="25",
        bootstrap_org_id_resolver=lambda: DEFAULT_ORG_ID,
        org_id_provider=_org_repository_down,
    )
    swept = _stub_tick_work(scheduler, monkeypatch)

    assert scheduler._run_once() != gc_scheduler._FAILED_TICK_RETRY_SECONDS
    assert built == ["25"]
    assert scheduler.bootstrap_org_id == "25"
    assert len(swept) == 1


def test_without_a_resolver_the_startup_org_is_kept(monkeypatch):
    factory, built = _fleet({"25"})
    scheduler = LineageGCScheduler(
        request_context_factory=factory,  # type: ignore[arg-type]
        bootstrap_org_id="25",
    )
    _stub_tick_work(scheduler, monkeypatch)

    scheduler._run_once()
    assert built == ["25"]
    assert scheduler.bootstrap_org_id == "25"


def test_maybe_start_forwards_the_resolver(monkeypatch):
    monkeypatch.setattr(LineageGCScheduler, "start", lambda _self: None)
    gc_scheduler.register_always_global_sweep(lambda _now: 0)
    factory, _built = _fleet({"25"})

    def resolver() -> str:
        return "25"

    scheduler = maybe_start_lineage_gc(
        factory,  # type: ignore[arg-type]
        bootstrap_org_id="25",
        bootstrap_org_id_resolver=resolver,
    )

    assert scheduler is not None
    assert scheduler._bootstrap_org_id_resolver is resolver
