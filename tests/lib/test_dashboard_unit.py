"""Dashboard wrappers: stable envelopes without storage, delegation with it."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from reflexio.lib._base import STORAGE_NOT_CONFIGURED_MSG
from reflexio.models.api_schema.braintrust_schema import (
    BraintrustStatusResponse,
    ConnectBraintrustRequest,
    ConnectBraintrustResponse,
    SelectProjectsRequest,
    SelectProjectsResponse,
    SyncBraintrustResponse,
)
from reflexio.models.api_schema.retriever_schema import PlaybookApplicationStat

_SERVICE = "reflexio.server.services.braintrust.service.BraintrustConnectorService"


# --- playbook application stats ----------------------------------------------


def test_application_stats_accepts_a_dict_request(reflexio_mock):
    stat = PlaybookApplicationStat(
        real_id="7", kind="user_playbook", title="Cite sources", applied_count=3
    )
    reflexio_mock.request_context.storage.get_playbook_application_stats.return_value = [
        stat
    ]

    response = reflexio_mock.get_playbook_application_stats({"days_back": 7})

    assert response.success is True
    assert response.stats == [stat]
    reflexio_mock.request_context.storage.get_playbook_application_stats.assert_called_once_with(
        days_back=7
    )


def test_application_stats_reports_storage_failure_without_raising(reflexio_mock):
    storage = reflexio_mock.request_context.storage
    storage.get_playbook_application_stats.side_effect = RuntimeError("db locked")

    response = reflexio_mock.get_playbook_application_stats({"days_back": 30})

    assert response.success is False
    assert response.stats == []
    assert "db locked" in response.msg


def test_invalid_window_is_reported_not_raised(reflexio_mock):
    response = reflexio_mock.get_playbook_application_stats({"days_back": 0})

    assert response.success is False
    reflexio_mock.request_context.storage.get_playbook_application_stats.assert_not_called()


def test_application_stats_without_storage_is_an_empty_success(reflexio_no_storage):
    response = reflexio_no_storage.get_playbook_application_stats({"days_back": 30})

    assert response.success is True
    assert response.stats == []
    assert response.msg == STORAGE_NOT_CONFIGURED_MSG


# --- Braintrust connector ----------------------------------------------------


def test_braintrust_without_storage_refuses_and_never_builds_the_service(
    reflexio_no_storage,
):
    with patch(_SERVICE) as service:
        connect = reflexio_no_storage.braintrust_connect({"api_key": "bt-key"})
        select = reflexio_no_storage.braintrust_select_projects(
            {"api_key": "bt-key", "workspace_id": "ws-1"}
        )
        status = reflexio_no_storage.braintrust_status()
        reflexio_no_storage.braintrust_disconnect()
        sync = reflexio_no_storage.braintrust_sync()

    service.assert_not_called()
    assert (connect.success, connect.msg) == (False, STORAGE_NOT_CONFIGURED_MSG)
    assert (select.success, select.msg) == (False, STORAGE_NOT_CONFIGURED_MSG)
    assert status.connected is False
    assert (sync.success, sync.msg) == (False, STORAGE_NOT_CONFIGURED_MSG)


def test_braintrust_calls_delegate_to_an_org_scoped_service(reflexio_mock):
    service = MagicMock()
    service.connect.return_value = ConnectBraintrustResponse(success=True)
    service.select_projects.return_value = SelectProjectsResponse(success=True)
    service.status.return_value = BraintrustStatusResponse(connected=True)
    service.sync_once.return_value = SyncBraintrustResponse(
        success=True, scored_count=4
    )

    with patch(_SERVICE, return_value=service) as factory:
        assert reflexio_mock.braintrust_connect({"api_key": "bt-key"}).success
        assert reflexio_mock.braintrust_select_projects(
            {"api_key": "bt-key", "workspace_id": "ws-1", "project_ids": ["p1"]}
        ).success
        assert reflexio_mock.braintrust_status().connected is True
        reflexio_mock.braintrust_disconnect()
        assert reflexio_mock.braintrust_sync().scored_count == 4

    for call in factory.call_args_list:
        assert call.kwargs == {
            "storage": reflexio_mock.request_context.storage,
            "org_id": "test_org",
        }
    (connect_request,) = service.connect.call_args.args
    assert connect_request == ConnectBraintrustRequest(api_key="bt-key")
    (select_request,) = service.select_projects.call_args.args
    assert select_request == SelectProjectsRequest(
        api_key="bt-key", workspace_id="ws-1", project_ids=["p1"]
    )
    service.disconnect.assert_called_once_with()


def test_braintrust_rejects_an_empty_api_key_before_any_service(reflexio_mock):
    with patch(_SERVICE) as service, pytest.raises(ValueError):
        reflexio_mock.braintrust_connect({"api_key": ""})
    service.assert_not_called()


# --- evaluation overview -----------------------------------------------------


def test_evaluation_overview_without_storage_keeps_a_stable_empty_shape(
    reflexio_no_storage,
):
    response = reflexio_no_storage.get_evaluation_overview(
        {"from_ts": 1_000, "to_ts": 2_000}
    )

    assert response.hero.state == "empty"
    assert response.rule_attribution == []
    assert response.braintrust_tiles == []
    assert len(response.score_distribution.labels) == len(
        response.score_distribution.current_bins
    )


def test_evaluation_overview_runs_the_service_with_org_config(reflexio_mock):
    expected = object()
    with patch(
        "reflexio.server.services.evaluation_overview.service.EvaluationOverviewService"
    ) as service:
        service.return_value.run.return_value = expected

        assert (
            reflexio_mock.get_evaluation_overview({"from_ts": 1_000, "to_ts": 2_000})
            is expected
        )

    kwargs = service.call_args.kwargs
    assert kwargs["storage"] is reflexio_mock.request_context.storage
    assert kwargs["config"] is reflexio_mock.request_context.configurator.get_config()
    assert kwargs["prompt_manager"] is reflexio_mock.request_context.prompt_manager
