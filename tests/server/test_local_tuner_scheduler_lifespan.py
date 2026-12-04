"""The local tuner scheduler's place in the app lifespan.

Started only by a local app (no enterprise capabilities, which own their own
tuner scheduling) bound to its launch-time dataset, and stopped when the app
shuts down.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from reflexio.server import api
from reflexio.server.extensions import CapabilityRegistry


class _Recorder:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.stopped = 0

    def start(self, org_id: str) -> _Recorder:
        self.started.append(org_id)
        return self

    def stop(self) -> None:
        self.stopped += 1


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    from reflexio.server.api_endpoints import request_context
    from reflexio.server.llm import model_defaults
    from reflexio.server.services import durable_learning, search_metering_worker
    from reflexio.server.services.lineage import gc_scheduler, vector_backfill_sweep
    from reflexio.server.services.local_offline_tuner import scheduler
    from reflexio.server.services.playbook import aggregation_scheduler

    def no_scheduler(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(api, "freeze_startup_heap", lambda: None)
    monkeypatch.setattr(model_defaults, "validate_llm_availability", lambda: None)
    monkeypatch.setattr(
        vector_backfill_sweep, "install_missing_vector_backfill_sweep", lambda: None
    )
    monkeypatch.setattr(gc_scheduler, "maybe_start_lineage_gc", no_scheduler)
    monkeypatch.setattr(durable_learning, "maybe_start_durable_learning", no_scheduler)
    monkeypatch.setattr(request_context, "RequestContext", lambda *, org_id: org_id)
    monkeypatch.setattr(
        aggregation_scheduler,
        "ensure_local_playbook_aggregation_scheduler",
        no_scheduler,
    )
    monkeypatch.setattr(
        search_metering_worker, "start_search_metering_worker", lambda: None
    )
    monkeypatch.setattr(
        search_metering_worker, "stop_search_metering_worker", lambda **_kwargs: 0
    )
    recorded = _Recorder()
    monkeypatch.setattr(
        scheduler, "start_local_offline_tuner_scheduler", recorded.start
    )
    return recorded


def test_a_local_app_starts_the_scheduler_and_stops_it_on_shutdown(
    recorder: _Recorder,
) -> None:
    with TestClient(api.create_app()):
        assert len(recorder.started) == 1
        assert recorder.stopped == 0

    assert recorder.stopped == 1


def test_an_app_with_capabilities_never_starts_it(recorder: _Recorder) -> None:
    with TestClient(api.create_app(capabilities=CapabilityRegistry([]))):
        pass

    assert recorder.started == []


def test_a_custom_org_resolver_never_starts_it(recorder: _Recorder) -> None:
    def org_from_request() -> str:  # pragma: no cover - no request is served
        return "tenant-from-token"

    with TestClient(api.create_app(get_org_id=org_from_request)):
        pass

    assert recorder.started == []
