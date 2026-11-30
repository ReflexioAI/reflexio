"""Tests for core API routes.

Verifies that FastAPI endpoints return correct status codes, response
schemas, and handle errors properly.  Uses the ``patched_reflexio``
fixture from conftest to isolate tests from real storage/LLM calls.
"""

import tempfile
import time
from inspect import iscoroutinefunction
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from reflexio.models.api_schema.retriever_schema import (
    GetProfilesViewResponse,
    SearchInteractionResponse,
    SearchUserProfileResponse,
    SetConfigResponse,
    UpdateUserProfileResponse,
)
from reflexio.models.api_schema.service_schemas import (
    PublishUserInteractionResponse,
    Status,
    UserProfile,
)
from reflexio.models.config_schema import (
    Config,
    LLMConfig,
    RetrievalExperimentConfig,
    RetrievalExperimentRecord,
    StorageConfigSQLite,
)
from reflexio.server.rate_limit import limiter
from reflexio.server.services.configurator.base_configurator import BaseConfigurator
from reflexio.server.services.configurator.config_storage import (
    ConfigWriteConflictError,
)
from reflexio.server.services.configurator.configurator import DefaultConfigurator


class TestHealthEndpoints:
    """Tests for health and root endpoints — no mocking needed."""

    def test_root_returns_service_info(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "service" in data
        assert "docs" in data

    def test_health_check_returns_healthy(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_health_check_is_async(self, client):
        """Keep container healthchecks off the shared sync worker threadpool."""
        route = next(route for route in client.app.routes if route.path == "/health")
        assert iscoroutinefunction(route.endpoint)


class TestPublishInteraction:
    """Tests for POST /api/publish_interaction."""

    @staticmethod
    def _publish_payload():
        # Every key inside interaction_data_list must be a real InteractionData
        # field. Keys the model lacks (e.g. user_message/agent_message/
        # interaction_type) bind to nothing, so the interaction carries no
        # content -- the silent failure this suite guards against.
        return {
            "user_id": "user-1",
            "session_id": "sess-1",
            "interaction_data_list": [
                {"role": "User", "content": "Hello"},
                {"role": "Agent", "content": "Hi there!"},
            ],
        }

    def test_sync_publish_returns_200(self, client, patched_reflexio):
        """``wait_for_response=true`` waits for coverage, then reports it.

        The publish limiter does not wrap this call: the route owns admission
        capacity itself (``acquire_ingestion``) and the ingest always runs with
        ``use_publish_limiter=False``. What ``wait_for_response`` buys the
        caller is the coverage wait, so that is what this asserts.
        """
        mock_response = PublishUserInteractionResponse(
            success=True, message="Interaction processed"
        )

        with patch(
            "reflexio.server.api_endpoints.publisher_api.add_user_interaction",
            return_value=mock_response,
        ) as add_user_interaction:
            response = client.post(
                "/api/publish_interaction",
                params={"wait_for_response": "true"},
                json=self._publish_payload(),
            )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["learning_status"] == "done"
        add_user_interaction.assert_called_once()
        assert add_user_interaction.call_args.kwargs["use_publish_limiter"] is False

    def test_sync_publish_stops_waiting_on_incomplete_window(
        self, client, patched_reflexio
    ):
        """A partial window ends the wait immediately, and says so.

        ``waiting_for_window`` means no eligible cursor can advance without new
        input, which this request does not have. Holding the connection to the
        240s deadline would change nothing and then report ``wait_timeout`` —
        a real timeout — for a perfectly healthy stream.
        """
        patched_reflexio.return_value.get_storage.return_value.extraction_status.return_value = {
            "status": "pending",
            "reason": "waiting_for_window",
        }

        with patch(
            "reflexio.server.api_endpoints.publisher_api.add_user_interaction",
            return_value=PublishUserInteractionResponse(
                success=True, message="Interaction processed"
            ),
        ):
            started = time.monotonic()
            response = client.post(
                "/api/publish_interaction",
                params={"wait_for_response": "true"},
                json=self._publish_payload(),
            )
            elapsed = time.monotonic() - started

        assert response.status_code == 200
        data = response.json()
        assert data["learning_status"] == "deferred"
        assert data["learning_reason"] == "waiting_for_window"
        assert elapsed < 30, f"route still waited {elapsed:.1f}s"

    def test_async_publish_returns_after_admission(self, client, patched_reflexio):
        """Default mode returns once the interactions are durably admitted.

        Replaces an assertion that the message said "queued". There is no queue
        hand-off any more: success *is* durable admission, and the caller polls
        ``GET /api/learning_status`` with the returned ``request_id``.
        """
        response = client.post(
            "/api/publish_interaction",
            json=self._publish_payload(),
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["request_id"]
        # The publisher reports the coverage it observed at admission time. The
        # route did not wait for more, so this must not claim "done".
        assert data["learning_status"] == "deferred"

    def test_async_publish_rejects_contentless_interactions(
        self, client, patched_reflexio
    ):
        """A contentless publish must 422 on the async path too.

        This is the regression that matters most: the async path returns 200
        "queued" before the publisher runs, and discards the publisher's result,
        so a rejection there is invisible to the caller. Validating on the
        request model is what makes this path fail loudly instead of returning
        200 and storing rows with content=''.
        """
        payload = self._publish_payload()
        payload["interaction_data_list"] = [{"role": "User"}]
        response = client.post("/api/publish_interaction", json=payload)
        assert response.status_code == 422
        assert "is empty" in response.text

    def test_async_publish_accepts_plugin_wire_shape(self, client, patched_reflexio):
        """Regression: a request-level key on an interaction must not break.

        Both first-party plugins build their wire payload with a denylist, so
        every turn carries ``user_id``. Rejecting unknown keys wedged them into
        a silent retry loop that never published again, so they stay ignored.
        """
        payload = self._publish_payload()
        payload["interaction_data_list"] = [
            {"role": "User", "content": "how do I do X?", "user_id": "proj-a"}
        ]
        response = client.post("/api/publish_interaction", json=payload)
        assert response.status_code == 200
        assert response.json()["success"] is True

    def test_publish_rejection_reaches_the_caller(self, client, patched_reflexio):
        """A rejected publish is reported to the caller, not just logged.

        A path that answered 200 "queued" *before* the publisher ran and
        discarded its return value would leave a server-side ERROR log as the
        only evidence of a rejection. The route instead awaits admission and
        returns the publisher's own response, so the caller sees the
        rejection. The reason is the publisher's own ``message``, which
        travels in the response body to the caller who submitted it rather than
        into a shared multi-tenant log stream.
        """
        with patch(
            "reflexio.server.api_endpoints.publisher_api.add_user_interaction",
            return_value=PublishUserInteractionResponse(
                success=False, message="publish rejected"
            ),
        ):
            response = client.post(
                "/api/publish_interaction", json=self._publish_payload()
            )
        assert response.status_code == 200
        assert response.json()["success"] is False

    def test_request_id_conflict_is_http_409(self, client, patched_reflexio):
        """A reused request_id for a different publish is not a generic failure."""
        with patch(
            "reflexio.server.api_endpoints.publisher_api.add_user_interaction",
            return_value=PublishUserInteractionResponse(
                success=False,
                message="request_id 'r-1' already exists for a different publish",
                request_id="r-1",
                error_reason="request_id_conflict",
            ),
        ):
            response = client.post(
                "/api/publish_interaction",
                json={**self._publish_payload(), "request_id": "r-1"},
            )
        assert response.status_code == 409
        detail = response.json()["detail"]
        assert detail["reason"] == "request_id_conflict"
        assert detail["request_id"] == "r-1"

    def test_replayed_publish_is_reported_as_success(self, client, patched_reflexio):
        with patch(
            "reflexio.server.api_endpoints.publisher_api.add_user_interaction",
            return_value=PublishUserInteractionResponse(
                success=True, request_id="r-1", replayed=True
            ),
        ):
            response = client.post(
                "/api/publish_interaction",
                json={**self._publish_payload(), "request_id": "r-1"},
            )
        assert response.status_code == 200
        assert response.json()["replayed"] is True
        assert response.json()["request_id"] == "r-1"

    def test_async_publish_does_not_gate_durable_write_on_limiter(
        self, client, patched_reflexio
    ):
        with (
            patch(
                "reflexio.server.routes._common.run_with_operation_limit",
                side_effect=AssertionError("publish limiter should not wrap storage"),
            ),
            patch(
                "reflexio.server.api_endpoints.publisher_api.add_user_interaction",
                return_value=PublishUserInteractionResponse(
                    success=True, message="Interaction processed"
                ),
            ) as add_user_interaction,
        ):
            response = client.post(
                "/api/publish_interaction",
                json=self._publish_payload(),
            )

        assert response.status_code == 200
        add_user_interaction.assert_called_once()
        assert add_user_interaction.call_args.kwargs["defer_learning"] is True

    def test_publish_missing_body_returns_422(self, client):
        response = client.post("/api/publish_interaction")
        assert response.status_code == 422

    def test_async_publish_reports_unknown_field_in_warnings(
        self, client, patched_reflexio
    ):
        """A mis-keyed field is accepted but reported, never silently dropped.

        Asserts on the parsed ``warnings`` list rather than a substring of
        ``response.text``: a 422 echoes the whole request body in ``input``, so a
        substring check passes even with the feature removed entirely. That
        false-pass was demonstrated by mutation on an earlier revision.
        """
        payload = self._publish_payload()
        payload["interaction_data_list"] = [
            {"role": "User", "content": "hi", "Content": "typo"}
        ]
        response = client.post("/api/publish_interaction", json=payload)
        assert response.status_code == 200
        warnings = response.json()["warnings"]
        assert any("Content" in warning for warning in warnings), warnings
        # Names only — never the value.
        assert not any("typo" in warning for warning in warnings), warnings

    def test_async_publish_reports_skipped_empty_rows(self, client, patched_reflexio):
        payload = self._publish_payload()
        payload["interaction_data_list"] = [
            {"role": "User", "content": "REAL"},
            {"role": "Agent", "content": ""},
        ]
        response = client.post("/api/publish_interaction", json=payload)
        assert response.status_code == 200
        assert any(
            "skipped 1 empty" in warning for warning in response.json()["warnings"]
        ), response.json()["warnings"]

    def test_sync_publish_appends_payload_warnings_to_service_warnings(
        self, client, patched_reflexio
    ):
        """The sync path must APPEND, not assign.

        ``warnings`` already carries extraction-stall warnings from the
        generation service, which the CLI renders — and the sync path is what
        the CLI uses. Assigning the payload warnings over them drops the
        service's, while dropping the append entirely loses the payload's; both
        mutations are invisible to every other test here, which posts without
        ``wait_for_response``.
        """
        mock_response = PublishUserInteractionResponse(
            success=True,
            message="Interaction processed",
            warnings=["extraction stalled: provider auth"],
        )

        def run_immediately(**kwargs):
            return kwargs["fn"]()

        payload = self._publish_payload()
        payload["interaction_data_list"] = [
            {"role": "User", "content": "hi", "Content": "typo"}
        ]
        with (
            patch(
                "reflexio.server.routes._common.run_with_operation_limit",
                side_effect=run_immediately,
            ),
            patch(
                "reflexio.server.api_endpoints.publisher_api.add_user_interaction",
                return_value=mock_response,
            ),
        ):
            response = client.post(
                "/api/publish_interaction",
                params={"wait_for_response": "true"},
                json=payload,
            )

        assert response.status_code == 200
        warnings = response.json()["warnings"]
        assert "extraction stalled: provider auth" in warnings, warnings
        assert any("Content" in warning for warning in warnings), warnings
        # Names only — never the value.
        assert not any("typo" in warning for warning in warnings), warnings

    def test_clean_publish_reports_no_warnings(self, client, patched_reflexio):
        response = client.post("/api/publish_interaction", json=self._publish_payload())
        assert response.status_code == 200
        # Indexed, not ``.get(...)``: a default would pass even if ``warnings``
        # disappeared from the response schema entirely.
        assert response.json()["warnings"] == []

    def test_route_owned_504_is_reachable_and_names_the_request(
        self, client, patched_reflexio, monkeypatch
    ):
        """The headline fix: the route's own timeout exit reaches the client.

        The route has always raised a structured 504 naming the request_id, but
        ``TimeoutMiddleware`` cut every path at 60s while this route budgets
        240s, so the middleware always answered first and the client got a bare
        ``{"detail": "Request timeout"}`` with nothing to correlate. The route's
        exit was unreachable code.

        Driven through the full app — middleware included — rather than by
        calling the handler, because the layer that answers IS the thing under
        test. Constants are scaled down so it runs in under a second while
        keeping the real ordering: default 0.2s < route 0.5s < backstop 1.0s.
        Revert ``dispatch`` to the inline pre-fix logic and this path falls back
        to the 0.2s default, the middleware pre-empts, and the assertions below
        fail on the body's identity rather than on a status code both layers
        can produce.
        """
        from reflexio.server import middleware
        from reflexio.server.routes import interactions

        monkeypatch.setattr(middleware, "REQUEST_TIMEOUT_SECONDS", 0.2)
        monkeypatch.setitem(
            middleware.ROUTE_BACKSTOP_SECONDS, "/api/publish_interaction", 1.0
        )
        monkeypatch.setattr(interactions, "PUBLISH_REQUEST_TIMEOUT_SECONDS", 0.5)

        payload = self._publish_payload()
        payload["request_id"] = "req-under-test"

        with patch(
            "reflexio.server.api_endpoints.publisher_api.add_user_interaction",
            side_effect=lambda **_: time.sleep(5),
        ):
            response = client.post("/api/publish_interaction", json=payload)

        assert response.status_code == 504, response.text
        detail = response.json()["detail"]
        assert isinstance(detail, dict), (
            "the generic middleware 504 pre-empted the route's own exit: "
            f"{response.text[:200]}"
        )
        assert detail["reason"] == "admission_timeout"
        assert detail["request_id"] == "req-under-test"

    def test_capacity_refusal_503_names_the_request_and_is_not_the_504(
        self, client, patched_reflexio, monkeypatch
    ):
        """A refused publish admitted nothing, so it is safe to retry.

        That is the opposite of the 504 above — where admission may already have
        happened and a bare retry is not safe. Both are 5xx and both carry a
        request_id, so this asserts the discriminating ``reason`` as well as the
        status; "not 200" would not tell the two apart.

        The message is also checked for a promise the SDK cannot keep. The id
        here is a CORRELATION handle: ``request_id`` is a field on the request
        model, but ``ReflexioClient._build_publish_interaction_request`` never
        forwards one, so on the primary SDK path the server minted it and the
        caller has no parameter to hand it back through. The check keys off that
        signature, so it relaxes on its own the day the SDK gains the parameter
        rather than having to be deleted.

        Deliberately matched on any mention of an id rather than on an
        instruction to reuse one: the narrower shape is what a reword slips
        past, and two honesty checks in this effort were already evaded that
        way. Known residual — a phrasing that instructs reuse without naming an
        id ("send it back with your retry") would pass.
        """
        import inspect
        import re

        from reflexio.client.client import ReflexioClient
        from reflexio.server.services.durable_learning import waiting

        async def refuse(_org_id, _deadline):
            return False

        monkeypatch.setattr(waiting, "acquire_ingestion", refuse)

        payload = self._publish_payload()
        payload["request_id"] = "req-refused"
        response = client.post("/api/publish_interaction", json=payload)

        assert response.status_code == 503, response.text
        detail = response.json()["detail"]
        assert isinstance(detail, dict), response.text
        assert detail["request_id"] == "req-refused"
        assert detail["reason"] == "capacity_deadline_exceeded"
        assert detail["reason"] != "admission_timeout"

        sdk_can_send_request_id = (
            "request_id"
            in inspect.signature(
                ReflexioClient._build_publish_interaction_request
            ).parameters
        )
        if not sdk_can_send_request_id:
            assert not re.search(
                r"\bid(?:s|entifier|entifiers)?\b", detail["message"], re.IGNORECASE
            ), (
                "the 503 message advertises a retry id, but "
                "_build_publish_interaction_request cannot send one, so SDK "
                f"callers cannot act on it: {detail['message']!r}"
            )

    def test_worker_admission_deadline_is_the_same_retryable_503(
        self, client, patched_reflexio
    ):
        """A worker that hits the deadline before committing admitted nothing.

        It must not fold into a 200 ``success=False`` body logged at ERROR. It
        is the capacity refusal above, reached one step later, so it must carry the
        same reason -- not the 504, whose meaning is "admission may have
        happened" -- and must hand its ingestion slot back.
        """
        from reflexio.server.services.durable_learning import waiting

        payload = self._publish_payload()
        payload["request_id"] = "req-worker-deadline"
        with patch(
            "reflexio.server.api_endpoints.publisher_api.add_user_interaction",
            side_effect=waiting.AdmissionDeadlineExceededError("deadline"),
        ):
            response = client.post("/api/publish_interaction", json=payload)

        assert response.status_code == 503, response.text
        detail = response.json()["detail"]
        assert detail["reason"] == "capacity_deadline_exceeded"
        assert detail["request_id"] == "req-worker-deadline"
        assert waiting._ingesting == {}

    @pytest.mark.parametrize(
        ("error", "expect_error_log"),
        [
            (lambda w: w.AdmissionDeadlineExceededError("deadline"), False),
            (lambda _w: RuntimeError("real failure"), True),
        ],
        ids=["deadline-consumed-quietly", "real-failure-logged"],
    )
    def test_detached_worker_outcome_is_consumed(self, caplog, error, expect_error_log):
        """A worker that fails after the route stopped awaiting it.

        Nobody awaits it after the 504 or a disconnect, so an unretrieved
        exception becomes asyncio's ERROR "Task exception was never retrieved"
        -- for a deadline, the very report this path exists to avoid. The
        callback must retrieve it, release the slot, and still log a real
        failure at ERROR.
        """
        import asyncio
        import gc
        import logging

        from reflexio.server.routes.interactions import _detached_publish_done
        from reflexio.server.services.durable_learning import waiting

        loop_reports: list[dict] = []

        async def scenario() -> None:
            asyncio.get_running_loop().set_exception_handler(
                lambda _loop, context: loop_reports.append(context)
            )
            waiting._ingesting["detached-org"] = 1

            async def worker() -> PublishUserInteractionResponse:
                raise error(waiting)

            task = asyncio.ensure_future(worker())
            task.add_done_callback(_detached_publish_done("detached-org"))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            del task
            gc.collect()

        caplog.set_level(logging.WARNING)
        asyncio.run(scenario())

        assert loop_reports == []
        assert "detached-org" not in waiting._ingesting
        logged_error = any(
            r.levelno >= logging.ERROR and "Detached publish worker failed" in r.message
            for r in caplog.records
        )
        assert logged_error is expect_error_log, caplog.text


class TestSearchEndpoints:
    """Tests for search endpoints."""

    def test_search_profiles_returns_200(self, client, patched_reflexio, mock_reflexio):
        mock_reflexio.request_context.configurator.get_config.return_value = Config(
            storage_config=StorageConfigSQLite()
        )
        mock_reflexio.search_user_profiles.return_value = SearchUserProfileResponse(
            success=True,
            user_profiles=[],
            msg="OK",
        )

        response = client.post(
            "/api/search_profiles",
            json={"user_id": "user-1", "query": "test user"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["user_profiles"] == []

    def test_search_interactions_returns_200(
        self, client, patched_reflexio, mock_reflexio
    ):
        mock_reflexio.search_interactions.return_value = SearchInteractionResponse(
            success=True,
            interactions=[],
            msg="OK",
        )

        response = client.post(
            "/api/search_interactions",
            json={"user_id": "user-1", "query": "hello"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["interactions"] == []

    def test_search_profiles_missing_body_returns_422(self, client):
        response = client.post("/api/search_profiles")
        assert response.status_code == 422


class TestGetAllProfilesRoute:
    """Tests for GET /api/get_all_profiles."""

    def test_exact_profile_lookup_includes_tombstones_when_requested(
        self, client, patched_reflexio, mock_reflexio
    ):
        profile = UserProfile(
            profile_id="p-superseded",
            user_id="project-1",
            content="old preference",
            last_modified_timestamp=123,
            generated_from_request_id="req-1",
            status=Status.SUPERSEDED,
        )
        mock_storage = MagicMock()
        mock_storage.get_profile_by_id.return_value = profile
        mock_reflexio.request_context.storage = mock_storage

        response = client.get(
            "/api/get_all_profiles",
            params={
                "profile_id": "p-superseded",
                "include_tombstones": "true",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["user_profiles"][0]["profile_id"] == "p-superseded"
        assert data["user_profiles"][0]["status"] == "superseded"
        mock_storage.get_profile_by_id.assert_called_once_with(
            "p-superseded", include_tombstones=True
        )

    def test_list_profiles_still_uses_existing_reflexio_method(
        self, client, patched_reflexio, mock_reflexio
    ):
        mock_reflexio.get_all_profiles.return_value = GetProfilesViewResponse(
            success=True,
            user_profiles=[],
            msg="Found 0 profile(s)",
        )

        response = client.get("/api/get_all_profiles", params={"limit": 10})

        assert response.status_code == 200
        mock_reflexio.get_all_profiles.assert_called_once()


class TestUpdateUserProfileRoute:
    """Tests for PUT /api/update_user_profile."""

    def test_dispatches_to_publisher_api(self, client):
        mock_response = UpdateUserProfileResponse(
            success=True, msg="User profile updated successfully"
        )
        with patch(
            "reflexio.server.api_endpoints.publisher_api.update_user_profile",
            return_value=mock_response,
        ) as mock_dispatch:
            response = client.put(
                "/api/update_user_profile",
                json={
                    "user_id": "user-1",
                    "profile_id": "p1",
                    "content": "updated content",
                },
            )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert mock_dispatch.call_count == 1
        kwargs = mock_dispatch.call_args.kwargs
        assert kwargs["org_id"] == "test-org"
        assert kwargs["request"].profile_id == "p1"
        assert kwargs["request"].content == "updated content"

    def test_missing_required_fields_returns_422(self, client):
        response = client.put(
            "/api/update_user_profile",
            json={"user_id": "user-1"},  # profile_id missing
        )
        assert response.status_code == 422


_OMIT = object()


def _wire_real_configurator(
    mock_reflexio: MagicMock, existing: Config, tmp_path: Path
) -> None:
    """Route config writes through the shared configurator normalization."""
    mock_reflexio.request_context.configurator = DefaultConfigurator(
        "evaluator-org", base_dir=str(tmp_path), config=existing
    )
    mock_reflexio.set_config.return_value = SetConfigResponse(
        success=True, msg="Configuration set successfully"
    )


class TestSetConfigRoute:
    """Tests for POST /api/set_config (full replacement semantics)."""

    @pytest.fixture(autouse=True)
    def _reset_rate_limit(self) -> None:
        limiter.reset()

    def test_passes_exact_config_returned_by_normalizer(
        self, client, patched_reflexio, mock_reflexio
    ):
        payload = {
            "storage_config": {
                "db_path": str(Path(tempfile.gettempdir()) / "set-config.db")
            }
        }
        normalized = Config.model_validate(payload)
        configurator = mock_reflexio.request_context.configurator
        configurator.get_config.return_value = Config(
            storage_config=StorageConfigSQLite()
        )
        configurator.normalize_config_payload.return_value = normalized
        mock_reflexio.set_config.return_value = SetConfigResponse(
            success=True, msg="Configuration set successfully"
        )

        response = client.post("/api/set_config", json=payload)

        assert response.status_code == 200, response.text
        configurator.normalize_config_payload.assert_called_once_with(
            {
                **payload,
                "retrieval_experiment_config": None,
                "retrieval_experiment_history": [],
            },
            legacy_eligibility=True,
        )
        mock_reflexio.set_config.assert_called_once_with(normalized)
        assert mock_reflexio.set_config.call_args.args[0] is normalized

    def test_older_sdk_can_echo_the_retired_optimizer_block(
        self, client, patched_reflexio, mock_reflexio
    ):
        current = Config(storage_config=StorageConfigSQLite())
        configurator = mock_reflexio.request_context.configurator
        configurator.get_config.return_value = current
        configurator.normalize_config_payload.side_effect = lambda payload, **_: payload
        mock_reflexio.set_config.return_value = SetConfigResponse(
            success=True, msg="Configuration set successfully"
        )
        payload = current.model_dump(mode="json")
        payload["playbook_optimizer_config"] = {
            "metric_call_budget": 5,
            "assistant_script_path": "/opt/assistant",
        }

        response = client.post("/api/set_config", json=payload)

        assert response.status_code == 200, response.text
        [saved] = mock_reflexio.set_config.call_args.args
        assert "playbook_optimizer_config" not in saved

    def test_unknown_field_returns_422_before_set_config(
        self, client, patched_reflexio, mock_reflexio
    ):
        configurator = mock_reflexio.request_context.configurator
        configurator.get_config.return_value = Config(
            storage_config=StorageConfigSQLite()
        )
        configurator.normalize_config_payload.side_effect = lambda payload, **_: payload

        response = client.post(
            "/api/set_config",
            json={
                "storage_config": {
                    "db_path": str(Path(tempfile.gettempdir()) / "set-config.db")
                },
                "agent_sucess_config": None,
            },
        )

        assert response.status_code == 422, response.text
        mock_reflexio.set_config.assert_not_called()

    def test_omitted_experiment_fields_are_preserved(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = Config(
            storage_config=StorageConfigSQLite(),
            retrieval_experiment_config=RetrievalExperimentConfig(
                experiment_id="exp-1", holdout_percentage=10
            ),
            retrieval_experiment_history=[
                RetrievalExperimentRecord(
                    experiment_id="exp-1",
                    holdout_percentage=10,
                    started_at=100,
                )
            ],
        )
        configurator = mock_reflexio.request_context.configurator
        configurator.get_config.return_value = existing
        configurator.normalize_config_payload.side_effect = lambda payload, **_: (
            Config.model_validate(payload)
        )
        mock_reflexio.set_config.return_value = SetConfigResponse(
            success=True, msg="Configuration set successfully"
        )

        response = client.post(
            "/api/set_config",
            json={"storage_config": {}, "profile_window_size": 25},
        )

        assert response.status_code == 200, response.text
        saved = mock_reflexio.set_config.call_args.args[0]
        assert saved.retrieval_experiment_config == existing.retrieval_experiment_config
        assert (
            saved.retrieval_experiment_history == existing.retrieval_experiment_history
        )

    @pytest.mark.parametrize(
        ("evaluator_write", "expected"),
        [
            # An SDK released before the field drops it on the round trip.
            pytest.param(_OMIT, "anthropic/evaluator", id="older-client-omits"),
            pytest.param(None, None, id="current-client-clears"),
            pytest.param("openai/judge", "openai/judge", id="current-client-changes"),
        ],
    )
    def test_full_write_keeps_evaluator_unless_the_client_names_it(
        self,
        client,
        patched_reflexio,
        mock_reflexio,
        tmp_path,
        evaluator_write,
        expected,
    ):
        existing = Config(
            storage_config=StorageConfigSQLite(),
            llm_config=LLMConfig(
                generation_model_name="openai/gpt-4o",
                evaluation_model_name="anthropic/evaluator",
            ),
        )
        _wire_real_configurator(mock_reflexio, existing, tmp_path)
        payload = existing.model_dump(mode="json")
        payload["profile_window_size"] = 25
        if evaluator_write is _OMIT:
            del payload["llm_config"]["evaluation_model_name"]
        else:
            payload["llm_config"]["evaluation_model_name"] = evaluator_write

        response = client.post("/api/set_config", json=payload)

        assert response.status_code == 200, response.text
        saved = Config.model_validate(mock_reflexio.set_config.call_args.args[0])
        assert saved.profile_window_size == 25
        assert saved.llm_config is not None
        assert saved.llm_config.generation_model_name == "openai/gpt-4o"
        assert saved.llm_config.evaluation_model_name == expected

    def test_full_write_without_llm_block_does_not_invent_one(
        self, client, patched_reflexio, mock_reflexio, tmp_path
    ):
        existing = Config(
            storage_config=StorageConfigSQLite(),
            llm_config=LLMConfig(evaluation_model_name="anthropic/evaluator"),
        )
        _wire_real_configurator(mock_reflexio, existing, tmp_path)
        payload = existing.model_dump(mode="json")
        payload["llm_config"] = None

        response = client.post("/api/set_config", json=payload)

        assert response.status_code == 200, response.text
        saved = Config.model_validate(mock_reflexio.set_config.call_args.args[0])
        assert saved.llm_config is None

    @pytest.mark.parametrize("model_fields", [{}, {"llm_config": None}])
    @pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "selector"])
    def test_full_write_uses_the_defaults_of_its_wire_format(
        self, client, patched_reflexio, mock_reflexio, tmp_path, model_fields, legacy
    ):
        from reflexio.models.config_wire import (
            CONFIG_FORMAT_HEADER,
            ELIGIBILITY_SELECTOR_FORMAT,
        )

        existing = Config(
            storage_config=StorageConfigSQLite(),
            llm_config=LLMConfig(should_run_model_name=False),
        )
        _wire_real_configurator(mock_reflexio, existing, tmp_path)
        configurator = mock_reflexio.request_context.configurator
        response = client.post(
            "/api/set_config",
            json={"storage_config": {}, **model_fields},
            headers={}
            if legacy
            else {CONFIG_FORMAT_HEADER: ELIGIBILITY_SELECTOR_FORMAT},
        )
        assert response.status_code == 200, response.text
        [request] = mock_reflexio.set_config.call_args.args
        saved = configurator.normalize_typed_config_payload(
            Config.model_validate(request)
        )
        assert saved.extraction_eligibility_disabled is not legacy
        if legacy:
            assert saved.llm_config is None
            revised = saved.model_copy(
                update={"llm_config": {"generation_model_name": "openai/generator"}}
            )
            normalized = configurator.normalize_typed_config_payload(revised)
            assert normalized.extraction_eligibility_disabled
            assert normalized.llm_config.generation_model_name == "openai/generator"

    def test_legacy_explicit_switch_and_null_model_block_clear_other_roles(
        self, client, patched_reflexio, mock_reflexio, tmp_path
    ):
        existing = Config(
            storage_config=StorageConfigSQLite(),
            llm_config=LLMConfig(
                should_run_model_name="openai/original",
                generation_model_name="openai/generator",
                evaluation_model_name="anthropic/evaluator",
            ),
        )
        _wire_real_configurator(mock_reflexio, existing, tmp_path)

        response = client.post(
            "/api/set_config",
            json={
                "storage_config": {},
                "skip_should_run_check": True,
                "llm_config": None,
            },
        )

        assert response.status_code == 200, response.text
        saved = Config.model_validate(mock_reflexio.set_config.call_args.args[0])
        assert saved.extraction_eligibility_disabled
        assert saved.llm_config is not None
        assert saved.llm_config.evaluation_model_name is None
        assert saved.llm_config.generation_model_name is None


class TestUpdateConfigRoute:
    """Tests for POST /api/update_config (PATCH-style partial update).

    The endpoint fetches the existing config, shallow-merges the partial
    payload over it, and delegates to the active configurator before shared
    Pydantic validation. Storage validation lives in ``reflexio.set_config``.
    """

    @pytest.fixture(autouse=True)
    def _reset_rate_limit(self) -> None:
        limiter.reset()

    @staticmethod
    def _existing_config() -> Config:
        # Platform-aware temp path — Ruff S108 flags hardcoded ``/tmp``.
        # The path isn't read or written; we just need a valid string
        # for the SQLite config so ``set_config`` round-trips through
        # the merged Config without failing validation.
        db_path = str(Path(tempfile.gettempdir()) / "existing.db")
        return Config(storage_config=StorageConfigSQLite(db_path=db_path))

    def _wire_mock(self, mock_reflexio: MagicMock, existing: Config) -> None:
        configurator = MagicMock()
        configurator.get_config.return_value = existing
        configurator.get_org_config.return_value = existing
        configurator.normalize_config_payload.side_effect = lambda payload, **_: payload
        configurator.prepare_config_patch.side_effect = lambda partial, **kwargs: (
            Config.model_validate(
                configurator.normalize_config_payload(
                    {**existing.model_dump(mode="python"), **partial}, **kwargs
                )
            )
        )
        mock_reflexio.request_context.configurator = configurator
        mock_reflexio.set_config.return_value = SetConfigResponse(
            success=True, msg="Configuration set successfully"
        )

    def test_partial_dict_succeeds(self, client, patched_reflexio, mock_reflexio):
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)

        with patch(
            "reflexio.server.cache.reflexio_cache.invalidate_reflexio_cache"
        ) as mock_invalidate:
            response = client.post(
                "/api/update_config",
                json={"profile_window_size": 25},
            )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["success"] is True

        # The reflexio.set_config call receives a merged Config with the
        # new field flipped AND the existing storage_config preserved.
        assert mock_reflexio.set_config.call_count == 1
        merged = mock_reflexio.set_config.call_args.args[0]
        assert isinstance(merged, Config)
        assert merged.profile_window_size == 25
        assert merged.storage_config == existing.storage_config
        configurator = mock_reflexio.request_context.configurator
        configurator.prepare_config_patch.assert_called_once_with(
            {"profile_window_size": 25}, legacy_eligibility=True
        )

        # Cache invalidated on success.
        mock_invalidate.assert_called_once_with(org_id="test-org")

    def test_patch_with_the_retired_optimizer_block_ignores_it(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)

        response = client.post(
            "/api/update_config",
            json={
                "profile_window_size": 27,
                "playbook_optimizer_config": {"metric_call_budget": 25},
            },
        )

        assert response.status_code == 200, response.text
        [saved] = mock_reflexio.set_config.call_args.args
        assert saved.profile_window_size == 27
        assert not hasattr(saved, "playbook_optimizer_config")

    def test_retired_optimizer_defaults_are_discarded_without_changing_other_settings(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = self._existing_config()
        existing.agent_context_prompt = "customer customization"
        self._wire_mock(mock_reflexio, existing)

        response = client.post(
            "/api/update_config",
            json={
                "profile_window_size": 27,
                "playbook_optimizer_config": {
                    "assistant_script_path": None,
                    "assistant_script_args": [],
                },
            },
        )

        assert response.status_code == 200, response.text
        [saved] = mock_reflexio.set_config.call_args.args
        assert saved.profile_window_size == 27
        assert saved.agent_context_prompt == "customer customization"
        assert not hasattr(saved, "playbook_optimizer_config")

    def test_retired_shadow_patch_is_rejected_without_writing(
        self, client, patched_reflexio, mock_reflexio
    ):
        """API writes reject retired names; only explicit upgrades drop them.

        The whole patch is refused, so its canonical half is not applied and
        the live customization is neither saved over nor invalidated.
        """
        existing = self._existing_config()
        existing.agent_context_prompt = "customer customization"
        before = existing.model_dump(mode="python")
        self._wire_mock(mock_reflexio, existing)
        configurator = mock_reflexio.request_context.configurator
        # Exercise the shared production merge rather than the mock's copy of it.
        configurator.prepare_config_patch.side_effect = lambda partial, **kwargs: (
            BaseConfigurator.prepare_config_patch(configurator, partial, **kwargs)
        )

        with patch(
            "reflexio.server.cache.reflexio_cache.invalidate_reflexio_cache"
        ) as mock_invalidate:
            response = client.post(
                "/api/update_config",
                json={"shadow_mode_enabled": True, "enable_document_expansion": True},
            )

        assert response.status_code == 422, response.text
        errors = response.json()["detail"]["validation_errors"]
        assert [(e["type"], e["loc"]) for e in errors] == [
            ("extra_forbidden", ["shadow_mode_enabled"])
        ]
        mock_reflexio.set_config.assert_not_called()
        mock_invalidate.assert_not_called()
        assert existing.model_dump(mode="python") == before

    def test_rejects_direct_experiment_lifecycle_mutation(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)

        response = client.post(
            "/api/update_config",
            json={
                "retrieval_experiment_config": {
                    "experiment_id": "exp-1",
                    "holdout_percentage": 10,
                }
            },
        )

        assert response.status_code == 409, response.text
        mock_reflexio.set_config.assert_not_called()

    def test_patch_uses_prepared_config_instance(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)
        configurator = mock_reflexio.request_context.configurator
        prepared = existing.model_copy(update={"profile_window_size": 31})
        object.__setattr__(prepared, "_patch_marker", "prepared")
        configurator.prepare_config_patch.return_value = prepared
        configurator.prepare_config_patch.side_effect = None

        response = client.post("/api/update_config", json={"profile_window_size": 31})

        assert response.status_code == 200, response.text
        assert mock_reflexio.set_config.call_args.args[0] is prepared

    def test_no_op_patch_skips_set_config_and_cache_invalidation(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)

        with patch(
            "reflexio.server.cache.reflexio_cache.invalidate_reflexio_cache"
        ) as mock_invalidate:
            response = client.post(
                "/api/update_config",
                json={"profile_window_size": existing.profile_window_size},
            )

        assert response.status_code == 200, response.text
        assert response.json() == {
            "success": True,
            "msg": "Configuration unchanged",
        }
        mock_reflexio.set_config.assert_not_called()
        mock_invalidate.assert_not_called()

    def test_legacy_default_patch_preserves_an_absent_model_block(
        self, client, patched_reflexio, mock_reflexio, tmp_path
    ):
        existing = self._existing_config()
        assert existing.llm_config is None
        _wire_real_configurator(mock_reflexio, existing, tmp_path)
        configurator = mock_reflexio.request_context.configurator

        response = client.post(
            "/api/update_config", json={"skip_should_run_check": False}
        )

        assert response.json() == {"success": True, "msg": "Configuration unchanged"}
        assert configurator.get_org_config().llm_config is None
        mock_reflexio.set_config.assert_not_called()

    def test_managed_patch_matching_cache_is_persisted(
        self, client, patched_reflexio, mock_reflexio
    ):
        """A durable managed snapshot may have changed after the cached read."""
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)
        configurator = mock_reflexio.request_context.configurator
        configurator.requires_durable_config_patch = True

        with patch(
            "reflexio.server.cache.reflexio_cache.invalidate_reflexio_cache"
        ) as mock_invalidate:
            response = client.post(
                "/api/update_config",
                json={"profile_window_size": existing.profile_window_size},
            )

        assert response.status_code == 200, response.text
        assert mock_reflexio.set_config.call_count == 1
        assert mock_reflexio.set_config.call_args.args[0].profile_window_size == (
            existing.profile_window_size
        )
        mock_invalidate.assert_called_once_with(org_id="test-org")

    def test_unknown_field_returns_422_before_set_config(
        self, client, patched_reflexio, mock_reflexio
    ):
        """Unknown top-level keys never reach reflexio.set_config."""
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)

        response = client.post(
            "/api/update_config",
            json={"definitely_not_a_field": 42},
        )

        assert response.status_code == 422, response.text
        mock_reflexio.set_config.assert_not_called()

    def test_overlay_field_is_validated_by_configurator_before_shared_config(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)
        configurator = mock_reflexio.request_context.configurator
        normalized = existing.model_copy(update={"profile_window_size": 25})
        object.__setattr__(normalized, "_overlay_marker", "normalized")
        configurator.normalize_config_payload.return_value = normalized
        configurator.normalize_config_payload.side_effect = None

        response = client.post(
            "/api/update_config",
            json={"offline_tuner_config": {"enabled": True}, "profile_window_size": 25},
        )

        assert response.status_code == 200, response.text
        patch_payload = configurator.prepare_config_patch.call_args.args[0]
        assert patch_payload["offline_tuner_config"] == {"enabled": True}
        assert mock_reflexio.set_config.call_args.args[0] is normalized

    def test_configurator_capability_error_propagates(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)
        configurator = mock_reflexio.request_context.configurator
        configurator.normalize_config_payload.side_effect = HTTPException(
            status_code=409,
            detail={"error": "replay_unsupported"},
        )

        response = client.post(
            "/api/update_config",
            json={"offline_tuner_config": {"enabled": True}},
        )

        assert response.status_code == 409, response.text
        assert response.json()["detail"] == {"error": "replay_unsupported"}
        mock_reflexio.set_config.assert_not_called()

    def test_config_write_conflict_returns_409(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)
        mock_reflexio.set_config.side_effect = ConfigWriteConflictError(
            "Configuration changed while writing"
        )

        response = client.post("/api/update_config", json={"profile_window_size": 25})

        assert response.status_code == 409, response.text
        assert response.json()["detail"] == {
            "error": "config_write_conflict",
            "message": "Configuration changed while writing",
        }

    def test_replaces_nested_object_wholesale(
        self, client, patched_reflexio, mock_reflexio
    ):
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)

        response = client.post(
            "/api/update_config",
            json={"storage_config": {"db_path": "/new/path.db"}},
        )

        assert response.status_code == 200, response.text
        merged = mock_reflexio.set_config.call_args.args[0]
        assert isinstance(merged, Config)
        assert isinstance(merged.storage_config, StorageConfigSQLite)
        assert merged.storage_config.db_path == "/new/path.db"

    def test_does_not_invalidate_on_failure(
        self, client, patched_reflexio, mock_reflexio
    ):
        """When reflexio.set_config returns success=False, cache stays warm."""
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)
        mock_reflexio.set_config.return_value = SetConfigResponse(
            success=False, msg="storage validation failed"
        )

        with patch(
            "reflexio.server.cache.reflexio_cache.invalidate_reflexio_cache"
        ) as mock_invalidate:
            response = client.post(
                "/api/update_config",
                json={"profile_window_size": 25},
            )

        assert response.status_code == 200
        assert response.json()["success"] is False
        mock_invalidate.assert_not_called()

    # -----------------------------------------------------------------
    # R4: singular nested config patch semantics
    # -----------------------------------------------------------------
    @staticmethod
    def _existing_config_with_playbooks() -> Config:
        """Existing config with a populated playbook extractor config."""
        from reflexio.models.config_schema import (
            PlaybookAggregatorConfig,
            UserPlaybookExtractorConfig,
        )

        db_path = str(Path(tempfile.gettempdir()) / "existing.db")
        return Config(
            storage_config=StorageConfigSQLite(db_path=db_path),
            user_playbook_extractor_config=UserPlaybookExtractorConfig.model_validate(
                {
                    "extractor_name": "default_playbook_extractor",
                    "extraction_definition_prompt": "extract feedback",
                    "aggregation_config": PlaybookAggregatorConfig(
                        min_cluster_size=2,
                        clustering_similarity=0.45,
                    ),
                }
            ),
        )

    def test_nested_config_requires_full_payload_when_patched(
        self, client, patched_reflexio, mock_reflexio
    ):
        """PATCH'ing a nested config requires the full nested object."""
        existing = self._existing_config_with_playbooks()
        self._wire_mock(mock_reflexio, existing)

        response = client.post(
            "/api/update_config",
            json={
                "user_playbook_extractor_config": {
                    "aggregation_config": {"min_cluster_size": 99}
                }
            },
        )

        assert response.status_code in {400, 422}, response.text
        mock_reflexio.set_config.assert_not_called()

    def test_singular_extractor_configs_override_existing_config(
        self, client, patched_reflexio, mock_reflexio
    ):
        """Singular extractor config fields update existing config."""
        existing = self._existing_config()
        self._wire_mock(mock_reflexio, existing)

        with patch("reflexio.server.cache.reflexio_cache.invalidate_reflexio_cache"):
            response = client.post(
                "/api/update_config",
                json={
                    "profile_extractor_config": {
                        "extractor_name": "profile",
                        "extraction_definition_prompt": "profile facts",
                    },
                    "user_playbook_extractor_config": {
                        "extractor_name": "playbook",
                        "extraction_definition_prompt": "playbook rules",
                    },
                },
            )

        assert response.status_code == 200, response.text
        merged = mock_reflexio.set_config.call_args.args[0]
        assert isinstance(merged, Config)
        assert merged.profile_extractor_config is not None
        assert "extractor_name" not in merged.profile_extractor_config.model_dump()
        assert merged.user_playbook_extractor_config is not None
        assert (
            "extractor_name" not in merged.user_playbook_extractor_config.model_dump()
        )

    def test_null_extractor_configs_disable_existing_extractors(
        self, client, patched_reflexio, mock_reflexio
    ):
        """Null singular extractor config fields disable extraction."""
        existing = self._existing_config_with_playbooks()
        self._wire_mock(mock_reflexio, existing)

        with patch("reflexio.server.cache.reflexio_cache.invalidate_reflexio_cache"):
            response = client.post(
                "/api/update_config",
                json={
                    "profile_extractor_config": None,
                    "user_playbook_extractor_config": None,
                },
            )

        assert response.status_code == 200, response.text
        merged = mock_reflexio.set_config.call_args.args[0]
        assert isinstance(merged, Config)
        assert merged.profile_extractor_config is None
        assert merged.user_playbook_extractor_config is None

    def test_nested_config_preserved_when_patching_unrelated_field(
        self, client, patched_reflexio, mock_reflexio
    ):
        """PATCH'ing a sibling field preserves the existing playbook config."""
        existing = self._existing_config_with_playbooks()
        self._wire_mock(mock_reflexio, existing)

        with patch("reflexio.server.cache.reflexio_cache.invalidate_reflexio_cache"):
            response = client.post(
                "/api/update_config",
                json={"profile_window_size": 25},
            )

        assert response.status_code == 200, response.text
        merged = mock_reflexio.set_config.call_args.args[0]
        assert isinstance(merged, Config)
        # The partial-touched field changed
        assert merged.profile_window_size == 25
        assert merged.user_playbook_extractor_config is not None
        agg = merged.user_playbook_extractor_config.aggregation_config
        assert agg is not None
        assert agg.min_cluster_size == 2
        assert agg.clustering_similarity == 0.45

    @pytest.mark.parametrize(
        ("evaluator_write", "expected"),
        [
            pytest.param(_OMIT, "anthropic/evaluator", id="older-client-omits"),
            pytest.param(None, None, id="current-client-clears"),
            pytest.param("openai/judge", "openai/judge", id="current-client-changes"),
        ],
    )
    def test_llm_patch_keeps_evaluator_unless_the_client_names_it(
        self,
        client,
        patched_reflexio,
        mock_reflexio,
        tmp_path,
        evaluator_write,
        expected,
    ):
        existing = self._existing_config()
        existing.llm_config = LLMConfig(evaluation_model_name="anthropic/evaluator")
        _wire_real_configurator(mock_reflexio, existing, tmp_path)
        llm: dict[str, object] = {"generation_model_name": "openai/gpt-4o"}
        if evaluator_write is not _OMIT:
            llm["evaluation_model_name"] = evaluator_write

        with patch("reflexio.server.cache.reflexio_cache.invalidate_reflexio_cache"):
            response = client.post("/api/update_config", json={"llm_config": llm})

        assert response.status_code == 200, response.text
        merged = mock_reflexio.set_config.call_args.args[0]
        assert merged.llm_config.generation_model_name == "openai/gpt-4o"
        assert merged.llm_config.evaluation_model_name == expected
