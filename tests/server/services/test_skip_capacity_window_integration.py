"""A window the input budget can never fit is skipped, not parked.

Real worker, real SQLite storage, mocked model. The skip must close the window
the way an operator retire does -- cursor advanced, nothing published or
billed, spent attempts kept -- under the lease fence and in one transaction,
and the user's next window must then extract normally. Every other hold still
parks.
"""

import json
import logging
import os
from unittest.mock import Mock

import pytest

from reflexio.server.llm._litellm_types import ProviderRequestGuardError
from reflexio.server.llm.input_budget import (
    InputBudgetConfigurationError,
    InputBudgetExceededError,
)
from reflexio.server.services.playbook.procedural.transport import (
    RetainedContractError,
)
from reflexio.server.services.profile.service import ProfileGenerationService
from reflexio.server.services.storage.storage_base._extraction_stream import (
    MAX_EXTRACTION_WINDOW_ATTEMPTS,
    RETRY_EXHAUSTED_PREFIX,
    ExtractionStreamStore,
    LeaseLostError,
)
from tests.server.services.test_durable_window_pipeline import (
    _overflow_coordinator,
    payload,
)
from tests.server.services.test_durable_window_pipeline import pipeline as pipeline
from tests.server.services.test_overflow_policy_revalidation import _make_due


def _cursor(storage):
    with storage._stream_sql(read_only=True) as db:
        return db.query(
            "SELECT completed_seq,window_id,attempts,retry_at,last_error "
            "FROM extraction_cursors WHERE user_id='u' AND kind='profile'"
        )[0]


def _windows(storage):
    with storage._stream_sql(read_only=True) as db:
        return db.query(
            "SELECT window_id,predecessor,end_seq,completed,effects_done,"
            "derived_claimed,outcome,manifest,effects FROM extraction_windows "
            "WHERE user_id='u' AND kind='profile' ORDER BY end_seq"
        )


def _capacity_failure() -> Exception:
    wrapped = ProviderRequestGuardError("Guard rejected the operation")
    wrapped.__cause__ = InputBudgetExceededError("Sensitive request text")
    return wrapped


@pytest.mark.integration
def test_capacity_hold_skips_the_window_and_the_next_one_extracts(
    pipeline, monkeypatch, caplog
):
    engine, worker, client = pipeline
    storage = engine.get_storage()
    real_compute = ProfileGenerationService.compute_generation
    mock_llm = os.environ.get("MOCK_LLM_RESPONSE")
    # The unmocked path creates the window's parent run, as in production.
    monkeypatch.setenv("MOCK_LLM_RESPONSE", "false")
    compute = Mock(side_effect=_capacity_failure())
    monkeypatch.setattr(ProfileGenerationService, "compute_generation", compute)
    assert client.post(
        "/api/publish_interaction", json=payload("too-big", force=True)
    ).json()["success"]

    with caplog.at_level(logging.WARNING):
        assert worker.drain_org("stream-test", 1, 300) == 0
    assert compute.call_count == 1

    # The cursor moved past the window, atomically with the window itself.
    [window] = _windows(storage)
    cursor = _cursor(storage)
    assert cursor["completed_seq"] == window["end_seq"]
    assert cursor["window_id"] is None and cursor["attempts"] == 0
    assert cursor["last_error"] is None and cursor["retry_at"] != float("inf")
    assert window["completed"] == 1 and window["effects_done"] == 1
    assert window["derived_claimed"] == 1 and window["outcome"] is None
    effects = json.loads(window["effects"])
    assert effects["skip_reason"] == "input_budget_exceeded"
    assert effects["error"].startswith("ProviderRequestGuardError@")
    assert effects["billing"] is None and effects["request_ids"] == ["too-big"]
    assert "Sensitive" not in window["effects"]

    # Nothing was learned, published or billed, and the parent is cancelled.
    assert storage.count_all_profiles() == 0
    assert storage.pending_extraction_effects(limit=10) == []
    with storage._stream_sql(read_only=True) as db:
        runs = db.query("SELECT id FROM _agent_runs WHERE user_id='u' LIMIT 2")
    assert len(runs) == 1
    run = storage.get_agent_run(runs[0]["id"])
    assert run is not None and run.status.value == "cancelled", run
    assert run.committed_output is None

    # One value-free WARNING; the request reports skipped, not covered.
    [line] = [
        r.getMessage()
        for r in caplog.records
        if "event=extraction_window_skipped" in r.getMessage()
    ]
    assert "kind=profile reason=input_budget_exceeded" in line
    assert "error=ProviderRequestGuardError@" in line and "inputs=10" in line
    assert "Sensitive" not in line
    assert client.get(
        "/api/learning_status", params={"request_id": "too-big"}
    ).json() == {"status": "skipped", "reason": "input_budget_exceeded"}

    # The user's next window runs normally.
    monkeypatch.setattr(ProfileGenerationService, "compute_generation", real_compute)
    if mock_llm is None:
        monkeypatch.delenv("MOCK_LLM_RESPONSE")
    else:
        monkeypatch.setenv("MOCK_LLM_RESPONSE", mock_llm)
    assert client.post(
        "/api/publish_interaction", json=payload("after-skip", force=True)
    ).json()["success"]
    for _ in range(4):
        _make_due(storage)
        worker.drain_org("stream-test", 1, 300)
    assert storage.extraction_status("u", "after-skip") == {
        "status": "done",
        "reason": "covered",
    }
    profiles = storage.get_all_profiles(user_id="u")
    assert profiles
    assert {p.generated_from_request_id for p in profiles} == {"after-skip"}
    assert storage.extraction_status("u", "too-big")["status"] == "skipped"


@pytest.mark.integration
def test_an_old_reader_sees_an_ordinary_completed_window(pipeline, monkeypatch):
    """A previous image has no skip lookup: it reports done, as for a retire."""
    engine, worker, client = pipeline
    storage = engine.get_storage()
    monkeypatch.setattr(
        ProfileGenerationService,
        "compute_generation",
        Mock(side_effect=_capacity_failure()),
    )
    assert client.post(
        "/api/publish_interaction", json=payload("too-big", force=True)
    ).json()["success"]
    worker.drain_org("stream-test", 1, 300)
    monkeypatch.setattr(
        ExtractionStreamStore, "_skipped_coverage", lambda *_a, **_k: None
    )
    assert storage.extraction_status("u", "too-big") == {
        "status": "done",
        "reason": "covered",
    }


@pytest.mark.integration
def test_skip_keeps_the_spent_attempt_journal(pipeline):
    attempts = [
        {"id": f"paid-{i}", "usage": None, "model_provenance": None} for i in range(5)
    ]
    storage, window, token = _overflow_coordinator(
        pipeline, actual_source=True, attempts=attempts
    )
    storage.skip_extraction_window(
        window, token, "input_budget_exceeded", "InputBudgetExceededError@x.py:1"
    )
    run = storage.get_agent_run(f"window:{window.window_id}")
    assert run is not None and run.status.value == "cancelled"
    overflow = run.generation_request_snapshot["overflow"]
    assert overflow["attempts"] == attempts
    assert overflow["checkpoint"] == {"stage": "retired"}
    assert storage.count_all_profiles() == 0
    assert storage.pending_extraction_effects(limit=10) == []


@pytest.mark.integration
def test_a_stale_lease_cannot_skip(pipeline):
    storage, window, token = _overflow_coordinator(pipeline, actual_source=True)
    before = (_cursor(storage), _windows(storage))
    with pytest.raises(LeaseLostError):
        storage.skip_extraction_window(
            window, "stale-lease", "input_budget_exceeded", "E@x.py:1"
        )
    assert (_cursor(storage), _windows(storage)) == before
    # A non-capacity reason is refused before any write, even with the lease.
    with pytest.raises(ValueError, match="capacity"):
        storage.skip_extraction_window(
            window, token, "input_budget_configuration_error", "E@x.py:1"
        )
    assert (_cursor(storage), _windows(storage)) == before
    # Once skipped, the same window cannot be skipped again.
    storage.skip_extraction_window(window, token, "input_budget_exceeded", "E@x.py:1")
    with pytest.raises(LeaseLostError):
        storage.skip_extraction_window(
            window, token, "input_budget_exceeded", "E@x.py:1"
        )


@pytest.mark.integration
def test_skip_is_one_transaction(pipeline):
    """A window that cannot close rolls the cursor advance back with it."""
    storage, window, token = _overflow_coordinator(pipeline, actual_source=True)
    before = _cursor(storage)
    with storage._stream_sql() as db:
        db.query(
            "UPDATE extraction_windows SET invalidated=1 WHERE window_id=?",
            (window.window_id,),
        )
    with pytest.raises(LeaseLostError, match="not active"):
        storage.skip_extraction_window(
            window, token, "input_budget_exceeded", "E@x.py:1"
        )
    assert _cursor(storage) == before


def _drain_failing(pipeline, monkeypatch, error, *, attempts=0):
    engine, worker, client = pipeline
    storage = engine.get_storage()
    monkeypatch.setattr(
        ProfileGenerationService, "compute_generation", Mock(side_effect=error)
    )
    assert client.post(
        "/api/publish_interaction", json=payload("held", force=True)
    ).json()["success"]
    if attempts:
        # Prepare the window, then put its cursor one failure from the ceiling.
        user, token = storage.claim_extraction("ceiling-test", 300)
        assert storage.prepare_extraction(user, token) is not None
        with storage._stream_sql() as db:
            db.query(
                "UPDATE extraction_cursors SET attempts=? WHERE user_id='u'",
                (attempts,),
            )
        storage.release_user_extraction(user, token)
        _make_due(storage)
    worker.drain_org("stream-test", 1, 300)
    return storage


@pytest.mark.integration
@pytest.mark.parametrize(
    ("error", "attempts", "last_error"),
    [
        (
            RetainedContractError("Retained procedural method failure"),
            0,
            RETRY_EXHAUSTED_PREFIX + "RetainedContractError@",
        ),
        (
            ValueError("ordinary"),
            MAX_EXTRACTION_WINDOW_ATTEMPTS - 1,
            RETRY_EXHAUSTED_PREFIX + "ValueError@",
        ),
        (
            InputBudgetConfigurationError("configuration"),
            MAX_EXTRACTION_WINDOW_ATTEMPTS - 1,
            RETRY_EXHAUSTED_PREFIX + "input_budget_configuration_error",
        ),
    ],
    ids=["retained-contract", "retry-ceiling", "configuration-ceiling"],
)
def test_other_holds_still_park(pipeline, monkeypatch, error, attempts, last_error):
    storage = _drain_failing(pipeline, monkeypatch, error, attempts=attempts)
    [window] = _windows(storage)
    cursor = _cursor(storage)
    assert window["completed"] == 0
    assert cursor["completed_seq"] == window["predecessor"]
    assert cursor["window_id"] == window["window_id"]
    assert cursor["retry_at"] == float("inf")
    assert cursor["last_error"].startswith(last_error)
    assert storage.extraction_status("u", "held")["status"] == "failed"


@pytest.mark.integration
def test_a_capacity_error_from_a_reopened_revision_does_not_skip(pipeline, monkeypatch):
    """Seal and reopen during execution: the skip is fenced by the old revision."""
    from reflexio.server.services.durable_learning.worker import DurableLearningWorker
    from reflexio.server.services.storage.storage_base.learning_transition import (
        _change_learning_policy_authority_db,
    )
    from tests.server.services.durable_learning.test_learning_admission_integration import (
        seal,
    )

    engine, worker, client = pipeline
    storage = engine.get_storage()

    def reopened_then_capacity(_service, _request):
        state = seal(storage)
        with storage._learning_policy_authority_scope() as (db, _root):
            _change_learning_policy_authority_db(
                db,
                action="abort",
                operation_id="release",
                expected_nonce=state.authority_nonce,
                expected_generation=state.generation,
            )
        raise _capacity_failure()

    monkeypatch.setattr(
        ProfileGenerationService, "compute_generation", reopened_then_capacity
    )
    original = DurableLearningWorker._handle_window_failure
    outcomes = []

    def record(*args):
        outcomes.append(original(*args))
        return outcomes[-1]

    monkeypatch.setattr(
        DurableLearningWorker, "_handle_window_failure", staticmethod(record)
    )
    assert client.post(
        "/api/publish_interaction", json=payload("reopened", force=True)
    ).json()["success"]
    worker.drain_org("stream-test", 1, 300)
    assert outcomes == ["transition_held"]
    [window] = _windows(storage)
    cursor = _cursor(storage)
    assert window["completed"] == 0
    assert cursor["window_id"] == window["window_id"]
    assert cursor["completed_seq"] == window["predecessor"]
