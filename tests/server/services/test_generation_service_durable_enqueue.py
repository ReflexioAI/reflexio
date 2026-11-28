"""Tests for the durable atomic enqueue path (REFLEXIO_DURABLE_LEARNING_QUEUE=true).

Uses SQLite-backed GenerationService — no real LLM/embedding calls needed.
"""

from __future__ import annotations

import datetime
import tempfile
from datetime import UTC
from unittest.mock import Mock, patch

import pytest

from reflexio.lib.reflexio_lib import Reflexio
from reflexio.models.api_schema.service_schemas import (
    InteractionData,
    PublishUserInteractionRequest,
)
from reflexio.models.config_schema import (
    Config,
    PlaybookConfig,
    ProfileExtractorConfig,
    StorageConfigSQLite,
)
from reflexio.server.api_endpoints.request_context import RequestContext
from reflexio.server.cache.reflexio_cache import clear_reflexio_cache
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.services.configurator.configurator import DefaultConfigurator
from reflexio.server.services.durable_learning.worker import DurableLearningWorker
from reflexio.server.services.generation_service import (
    GenerationService,
)
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage


@pytest.fixture(autouse=True)
def stop_background_scheduler(monkeypatch):
    monkeypatch.setattr(
        "reflexio.server.services.durable_learning.local.ensure_local_extraction",
        lambda _: None,
    )


def _make_svc(tmp_dir: str, org_id: str = "test_org") -> GenerationService:
    return GenerationService(
        llm_client=LiteLLMClient(LiteLLMConfig(model="gpt-4o-mini")),
        request_context=RequestContext(org_id=org_id, storage_base_dir=tmp_dir),
    )


def _publish_request(*, user_id: str, request_id: str) -> PublishUserInteractionRequest:
    return PublishUserInteractionRequest(
        request_id=request_id,
        user_id=user_id,
        interaction_data_list=[
            InteractionData(
                content="test interaction",
                created_at=int(datetime.datetime.now(UTC).timestamp()),
            )
        ],
        session_id="test-session",
    )


def test_durable_enqueue_persists_job_atomically(monkeypatch):
    """When REFLEXIO_DURABLE_LEARNING_QUEUE=true and defer_learning=True, a
    pending learning job is persisted in the same atomic scope as the request
    and its interactions."""
    monkeypatch.setenv("REFLEXIO_DURABLE_LEARNING_QUEUE", "true")

    with tempfile.TemporaryDirectory() as tmp_dir:
        svc = _make_svc(tmp_dir)
        req = _publish_request(user_id="u1", request_id="r1")

        with (
            patch(
                "reflexio.server.services.generation_service.ProfileGenerationService",
                side_effect=AssertionError("profile extraction should be deferred"),
            ),
            patch(
                "reflexio.server.services.playbook.service.PlaybookGenerationService",
                side_effect=AssertionError("playbook extraction should be deferred"),
            ),
        ):
            result = svc.run(req, defer_learning=True)

        assert result.request_id == "r1"
        assert svc.storage is not None
        assert svc.storage.get_request("r1") is not None

        claim = svc.storage.claim_extraction("test-worker", 300)
        assert claim is not None and claim[0] == "u1"


@pytest.mark.parametrize("initially_unready", [False, True])
@pytest.mark.parametrize("contended", [False, True], ids=["natural", "held-tagging"])
def test_public_publish_to_durable_worker_persists_profile_and_playbook(
    monkeypatch, initially_unready, contended
):
    """The public deferred-publish path survives without the retired service.

    This exercises the complete in-process boundary: public facade, atomic queue
    enqueue, real durable worker, extraction, and persisted profile/playbook rows.
    The suite-level LiteLLM double is the only mocked external boundary.
    """
    import threading

    from reflexio.server.services.tagging.service import TaggingService

    tagging_started, release_tagging = threading.Event(), threading.Event()
    original_tagging = TaggingService._run_owned

    def hold_tagging_lease(service, *args, **kwargs):
        if contended and not tagging_started.is_set():
            tagging_started.set()
            assert release_tagging.wait(30), "Test must release the real tagging lease"
        return original_tagging(service, *args, **kwargs)

    monkeypatch.setattr(TaggingService, "_run_owned", hold_tagging_lease)
    monkeypatch.setenv("REFLEXIO_DURABLE_LEARNING_QUEUE", "true")
    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "off")
    # This boundary test owns real tagging teardown, not the production debounce.
    monkeypatch.setattr(
        "reflexio.server.services.tagging.tagging_scheduler._EFFECTIVE_DELAY_SECONDS",
        0,
    )
    monkeypatch.setattr(
        "reflexio.server.services.tagging.tagging_scheduler.TAGGING_DELAY_SECONDS",
        0.01,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        org_id = "durable_public_boundary"
        db_path = f"{tmp_dir}/durable-boundary.db"
        configurator = DefaultConfigurator(org_id=org_id, base_dir=tmp_dir)
        configurator.set_config(
            Config(
                storage_config=StorageConfigSQLite(db_path=db_path),
                profile_window_size=1,
                playbook_window_size=1,
                profile_stride_size=1,
                playbook_stride_size=1,
                agent_context_prompt="A customer-support assistant.",
                profile_extractor_config=ProfileExtractorConfig(
                    extraction_definition_prompt=(
                        "Extract stable user preferences and account context."
                    ),
                ),
                user_playbook_extractor_config=PlaybookConfig(
                    extraction_definition_prompt=(
                        "Extract instructions that would improve the next response."
                    ),
                ),
            )
        )
        reflexio = Reflexio(
            org_id=org_id,
            storage_base_dir=tmp_dir,
            configurator=configurator,
        )

        payload = {
            "request_id": "durable-public-request",
            "user_id": "durable-public-user",
            "session_id": "durable-public-session",
            "agent_version": "v1",
            "source": "durable-boundary-test",
            "interaction_data_list": [
                {
                    "content": (
                        "I prefer concise answers. Next time, confirm the account "
                        "number before suggesting a billing change."
                    ),
                    "created_at": int(datetime.datetime.now(UTC).timestamp()),
                }
            ],
        }
        try:
            storage = reflexio.get_storage()
            if initially_unready:
                from reflexio.server.services.storage.error import (
                    ReadinessUnavailableError,
                )

                with monkeypatch.context() as pending:
                    pending.setattr(
                        storage,
                        "prepare_interaction_embeddings",
                        Mock(side_effect=ReadinessUnavailableError("warming up")),
                    )
                    with pytest.raises(ReadinessUnavailableError):
                        reflexio.publish_interaction(payload, defer_learning=True)
                assert storage.get_request(payload["request_id"]) is None
                assert storage.get_user_interaction(payload["user_id"]) == []
                assert storage.claim_extraction("before-readiness", 300) is None

            response = reflexio.publish_interaction(payload, defer_learning=True)

            assert response.success is True
            storage = reflexio.get_storage()
            assert storage.count_all_profiles() == 0
            assert storage.count_user_playbooks() == 0

            worker = DurableLearningWorker(
                lambda _requested_org_id: reflexio.request_context,
                instance_id="durable-boundary-worker",
            )
            original_turn = worker._reserved_turn
            turn_count = 0
            held_turns = []

            def turn_with_tagging_contention(org, lease_seconds):
                nonlocal turn_count
                turn_count += 1
                if contended and turn_count == 3:
                    assert tagging_started.wait(30), (
                        "Tagging must hold its actual user lease"
                    )
                try:
                    result = original_turn(org, lease_seconds)
                    if contended and turn_count == 3:
                        held_turns.append(result)
                    return result
                finally:
                    if turn_count == 3:
                        release_tagging.set()

            monkeypatch.setattr(worker, "_reserved_turn", turn_with_tagging_contention)

            def settled_windows():
                with storage._stream_sql(read_only=True) as db:
                    return [
                        (
                            row["kind"],
                            row["completed"],
                            row["effects_done"],
                            row["invalidated"],
                        )
                        for row in db.query(
                            "SELECT kind,completed,effects_done,invalidated FROM extraction_windows "
                            "WHERE org_id=? AND user_id=? ORDER BY kind",
                            (org_id, payload["user_id"]),
                        )
                    ]

            expected_windows = [("playbook", 1, 1, 0), ("profile", 1, 1, 0)]
            # A real tagging callback can own the same user between worker
            # opportunities. A yielded busy turn is not lost learning; finish
            # within a bounded number of batches and assert actual native debt.
            for _ in range(4):
                worker.drain_org(org_id, batch_size=4, lease_seconds=300)
                from reflexio.server.services.tagging.tagging_scheduler import (
                    TaggingScheduler,
                )

                tagging = TaggingScheduler._instance
                if tagging is not None:
                    assert tagging.drain(timeout_seconds=10)
                if settled_windows() == expected_windows:
                    break
            else:
                pytest.fail(f"Learning windows did not settle: {settled_windows()!r}")
            if contended:
                assert held_turns == [0]
            assert (
                storage.extraction_status(payload["user_id"], payload["request_id"])[
                    "status"
                ]
                == "done"
            )
            assert storage.pending_extraction_effects() == []
            assert storage.count_all_profiles() > 0
            assert storage.count_user_playbooks() > 0
        finally:
            release_tagging.set()
            # Extraction schedules real aggregation/tagging work. Settle it
            # before deleting the SQLite/config directory it still references.
            from reflexio.server.services.playbook import aggregation_scheduler
            from reflexio.server.services.tagging.tagging_scheduler import (
                TaggingScheduler,
            )

            with aggregation_scheduler._LOCAL_SCHEDULERS_LOCK:
                schedulers = [
                    scheduler
                    for (
                        owner,
                        _,
                    ), scheduler in aggregation_scheduler._LOCAL_SCHEDULERS.items()
                    if owner == org_id
                ]
            for scheduler in schedulers:
                scheduler.stop(timeout_seconds=10)
            tagging = TaggingScheduler._instance
            if tagging is not None:
                assert tagging.drain(timeout_seconds=10)
            clear_reflexio_cache()
            assert all(not scheduler.is_running() for scheduler in schedulers)


def test_enqueue_failure_rolls_back_interactions(monkeypatch):
    """Zero-loss proof: if extraction admission raises inside commit_scope, the
    entire transaction rolls back — neither the request nor its interactions
    persist."""
    monkeypatch.setenv("REFLEXIO_DURABLE_LEARNING_QUEUE", "true")

    with tempfile.TemporaryDirectory() as tmp_dir:
        svc = _make_svc(tmp_dir)
        req = _publish_request(user_id="u2", request_id="r2")

        monkeypatch.setattr(
            type(svc.storage),
            "admit_extraction",
            Mock(side_effect=RuntimeError("boom")),
        )

        with pytest.raises(RuntimeError):
            svc.run(req, defer_learning=True)

        # Both the request and its interactions must be absent (rolled back).
        assert svc.storage is not None
        assert svc.storage.get_request("r2") is None, (
            "request must not persist when extraction admission fails inside commit_scope"
        )
        assert svc.storage.get_user_interaction("u2") == [], (
            "interactions must not persist when extraction admission fails inside commit_scope"
        )


def test_no_get_embeddings_inside_scope_when_prepare_degraded(monkeypatch):
    """Fix 3: when prepare_interaction_embeddings degrades (EmbeddingUnavailableError
    sets embedding=[]), add_user_interactions_bulk with embeddings_prepared=True must
    NOT call get_embeddings inside the commit_scope (which holds the SQLite RLock)."""
    from reflexio.server.llm.providers.embedding_service_provider import (
        EmbeddingUnavailableError,
    )

    monkeypatch.setenv("REFLEXIO_DURABLE_LEARNING_QUEUE", "true")

    with tempfile.TemporaryDirectory() as tmp_dir:
        svc = _make_svc(tmp_dir)
        req = _publish_request(user_id="u3", request_id="r3")
        assert isinstance(svc.storage, SQLiteStorage)

        # Simulate embedding service being unavailable during prepare.
        monkeypatch.setattr(
            svc.storage.llm_client,
            "get_embeddings",
            Mock(side_effect=EmbeddingUnavailableError("unavailable")),
        )

        # Run the durable path — prepare degrades to [], then embeddings_prepared=True
        # prevents a second get_embeddings call inside the scope.
        result = svc.run(req, defer_learning=True)

        assert result.request_id == "r3"
        # Data landed despite degraded embeddings.
        assert svc.storage is not None
        assert svc.storage.get_request("r3") is not None
        interactions = svc.storage.get_user_interaction("u3")
        assert len(interactions) == 1
        assert interactions[0].embedding == [], (
            "degraded embedding should be empty list"
        )

        # get_embeddings was called once (prepare step) but not again inside the scope.
        # After the prepare call raises, the mock records exactly 1 call.
        assert svc.storage.llm_client.get_embeddings.call_count == 1, (
            "get_embeddings must be called at most once (prepare phase), "
            "never inside commit_scope"
        )


# --- Org-allowlist gate on durable enqueue ---------------------------------
#
# The allowlist (REFLEXIO_DURABLE_LEARNING_QUEUE_ORG_ALLOWLIST) only *narrows*
# the durable path: empty/unset = current global behavior (all orgs durable
# when the flag is on); a false flag always wins.


def test_external_participant_rolls_back_then_replays_without_effects(
    tmp_path, monkeypatch
):
    """Receipt failure rolls back requests, messages and extraction positions together."""
    import json

    from reflexio.server.services.external_admission import ExternalAdmissionReceipt

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "off")
    svc = _make_svc(str(tmp_path))
    store = svc.storage
    assert isinstance(store, SQLiteStorage)
    store.conn.execute(
        "CREATE TABLE external_receipt (request_id TEXT PRIMARY KEY, ids TEXT NOT NULL)"
    )
    store.conn.commit()
    scheduled = Mock()
    monkeypatch.setattr(svc, "_schedule_post_publish_evaluations", scheduled)

    class Participant:
        fail = True

        def claim(self, request_id, user_id):
            row = store.conn.execute(
                "SELECT ids FROM external_receipt WHERE request_id=?", (request_id,)
            ).fetchone()
            return (
                ExternalAdmissionReceipt(request_id, tuple(json.loads(row[0])))
                if row
                else None
            )

        def complete(self, request, interactions, admission):
            store.conn.execute(
                "INSERT INTO external_receipt VALUES (?,?)",
                (
                    request.request_id,
                    json.dumps([i.interaction_id for i in interactions]),
                ),
            )
            if self.fail:
                raise RuntimeError("injected receipt failure")

    participant = Participant()
    request = _publish_request(user_id="u1", request_id="external-1")
    with pytest.raises(RuntimeError, match="injected receipt failure"):
        svc.run(request, defer_learning=True, admission_participant=participant)
    assert store.get_request("external-1") is None
    assert store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 0
    assert (
        store.conn.execute("SELECT COUNT(*) FROM external_receipt").fetchone()[0] == 0
    )
    assert (
        store.conn.execute(
            "SELECT 1 FROM learning_work WHERE org_id=? AND user_id=?",
            (store.org_id, "u1"),
        ).fetchone()
        is None
    )
    assert (
        store.conn.execute(
            "SELECT 1 FROM extraction_cursors WHERE user_id=?", ("u1",)
        ).fetchone()
        is None
    )
    assert not scheduled.called
    participant.fail = False
    first = svc.run(request, defer_learning=True, admission_participant=participant)
    work = tuple(
        store.conn.execute(
            "SELECT highwater,revision FROM learning_work WHERE org_id=? AND user_id=?",
            (store.org_id, "u1"),
        ).fetchone()
    )
    original_prepare = store.prepare_interaction_embeddings
    preparation = Mock(side_effect=AssertionError("Replay must not request embeddings"))
    monkeypatch.setattr(store, "prepare_interaction_embeddings", preparation)
    replay = svc.run(request, defer_learning=True, admission_participant=participant)
    preparation.assert_not_called()
    assert replay.replayed and replay.interaction_ids == first.interaction_ids
    assert (
        tuple(
            store.conn.execute(
                "SELECT highwater,revision FROM learning_work WHERE org_id=? AND user_id=?",
                (store.org_id, "u1"),
            ).fetchone()
        )
        == work
    )
    assert scheduled.call_count == 1
    assert store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 1
    assert (
        store.conn.execute("SELECT COUNT(*) FROM external_receipt").fetchone()[0] == 1
    )
    monkeypatch.setattr(store, "prepare_interaction_embeddings", original_prepare)
    # Without the participant, the identical payload is still a replay of the
    # committed rows; it never re-admits them.
    plain = svc.run(request, defer_learning=True)
    assert plain.replayed and plain.interaction_ids == first.interaction_ids
    assert store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 1


@pytest.mark.parametrize(
    ("initial", "final", "override"),
    [
        (None, "New provider stall; retry after reauthentication", False),
        ("Old stall", None, False),
        ("Old stall", "Changed stall", False),
        ("Unchanged stall", "Unchanged stall", False),
        ("Provider stalled", "Provider stalled", True),
    ],
)
def test_external_admission_uses_final_stall_policy_and_warning(
    tmp_path, monkeypatch, initial, final, override
):
    import json

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "off")
    svc = _make_svc(str(tmp_path))
    store = svc.storage
    assert isinstance(store, SQLiteStorage)
    config = svc.configurator.get_config()
    config.profile_extractor_config = ProfileExtractorConfig(
        extraction_definition_prompt="Extract stable preferences."
    )
    svc.configurator.set_config(config)
    stall = Mock(side_effect=[initial, final])
    monkeypatch.setattr(svc, "_active_learning_stall_warning", stall)
    participant = Mock()
    participant.claim.return_value = None
    request = _publish_request(user_id="u1", request_id="external-stall")
    request.override_learning_stall = override

    result = svc.run(request, defer_learning=True, admission_participant=participant)

    policy = json.loads(
        store.conn.execute(
            "SELECT learning_admission FROM requests WHERE request_id=?",
            (request.request_id,),
        ).fetchone()[0]
    )
    assert policy["profile"]["eligible"] is (override or final is None)
    assert result.warnings == ([final] if final and not override else [])
    assert stall.call_count == (0 if override else 2)
    assert participant.complete.call_args.args[2]["profile"] == policy["profile"]


def test_external_receipt_committed_during_preparation_is_rechecked(
    tmp_path, monkeypatch
):
    """A preflight miss does not remove the final transactional replay fence."""
    from reflexio.server.services.external_admission import ExternalAdmissionReceipt

    monkeypatch.setenv("REFLEXIO_EMBEDDING_PROVIDER", "off")
    svc = _make_svc(str(tmp_path))
    store = svc.storage
    assert isinstance(store, SQLiteStorage)
    receipts = {}
    participant = Mock()
    participant.claim.side_effect = lambda request_id, _user_id: receipts.get(
        request_id
    )

    def complete(request, interactions, _admission):
        receipts[request.request_id] = ExternalAdmissionReceipt(
            request.request_id, tuple(i.interaction_id for i in interactions)
        )

    participant.complete.side_effect = complete
    request = _publish_request(user_id="u1", request_id="external-race")
    scheduled = Mock()
    monkeypatch.setattr(svc, "_schedule_post_publish_evaluations", scheduled)

    def concurrent_commit(_interactions):
        # The outer preflight already saw no request. Another publish commits
        # while its embeddings are being prepared, before its final claim.
        with monkeypatch.context() as nested:
            nested.setattr(store, "prepare_interaction_embeddings", lambda _: None)
            svc.run(request, defer_learning=True, admission_participant=participant)

    monkeypatch.setattr(store, "prepare_interaction_embeddings", concurrent_commit)
    result = svc.run(request, defer_learning=True, admission_participant=participant)
    assert result.replayed
    assert result.interaction_ids == list(receipts[request.request_id].interaction_ids)
    assert store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 1
    assert scheduled.call_count == participant.complete.call_count == 1
