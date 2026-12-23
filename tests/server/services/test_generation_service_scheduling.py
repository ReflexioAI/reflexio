"""Tests for `_schedule_group_evaluation_if_needed` in GenerationService.

Guards against regression of the bug where the agentic extraction backend
silently bypassed the scheduler call, leaving /evaluations permanently empty.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from litellm.exceptions import APIError, RateLimitError

from reflexio.models.api_schema.domain.entities import (
    Interaction,
    InteractionData,
    Request,
)
from reflexio.models.api_schema.service_schemas import PublishUserInteractionRequest
from reflexio.models.config_schema import (
    AgentSuccessConfig,
    Config,
    StorageConfigSQLite,
)
from reflexio.server.services.base_generation_service import ExtractorExecutionError
from reflexio.server.services.generation_service import GenerationService


@pytest.fixture
def service() -> GenerationService:
    """Build a bare GenerationService with the attributes the helper reads.

    Bypasses __init__ entirely because the helper only reads three instance
    attributes: org_id, request_context, and client. The full constructor would
    require a configurator + storage + LLM client that aren't needed here.
    """
    svc = GenerationService.__new__(GenerationService)
    svc.org_id = "org_test"
    svc.request_context = MagicMock(name="request_context")
    svc.client = MagicMock(name="llm_client")
    svc.storage = MagicMock(name="storage")
    svc.configurator = MagicMock(name="configurator")
    svc.configurator.get_config.return_value = Config(
        storage_config=StorageConfigSQLite(),
        agent_success_config=AgentSuccessConfig(
            success_definition_prompt="Evaluate whether the agent succeeded.",
            sampling_rate=1.0,
        ),
    )
    return svc


def test_schedules_when_session_id_is_required(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The helper schedules because publish requests require a session_id."""
    scheduler = MagicMock()
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    request_with_session = MagicMock(session_id="sess_required")

    service._schedule_group_evaluation_if_needed(
        new_request=request_with_session,
        user_id="user_test",
        agent_version="v_test",
        source=None,
    )

    scheduler.schedule.assert_called_once()


def test_schedules_with_correct_key_when_session_id_present(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The helper schedules with key=(org_id, project_id, user_id, session_id)."""
    scheduler = MagicMock()
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    request_with_session = MagicMock(session_id="sess_42")

    service._schedule_group_evaluation_if_needed(
        new_request=request_with_session,
        user_id="user_test",
        agent_version="v_test",
        source="ide",
    )

    scheduler.schedule.assert_called_once()
    call_args = scheduler.schedule.call_args
    key = call_args[0][0] if call_args[0] else call_args.kwargs.get("key")
    callback = (
        call_args[0][1] if len(call_args[0]) > 1 else call_args.kwargs.get("callback")
    )
    assert key == ("org_test", None, "user_test", "sess_42")
    assert callable(callback)


def test_evaluation_only_without_override_inherits_sampling_rate(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 0% sample rate skips scheduling even for evaluation-only requests."""
    cast(Any, service.configurator.get_config).return_value = Config(
        storage_config=StorageConfigSQLite(),
        agent_success_config=AgentSuccessConfig(
            success_definition_prompt="Evaluate whether the agent succeeded.",
            sampling_rate=0.0,
        ),
    )
    scheduler = MagicMock()
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    request_with_session = MagicMock(session_id="sess_42", evaluation_only=True)

    service._schedule_group_evaluation_if_needed(
        new_request=request_with_session,
        user_id="user_test",
        agent_version="v_test",
        source="ide",
    )

    scheduler.schedule.assert_not_called()


def test_shadow_content_bypasses_sampling_for_shadow_only(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shadow comparison enqueues even when session-level eval sampling is 0%."""
    cast(Any, service.configurator.get_config).return_value = Config(
        storage_config=StorageConfigSQLite(),
        agent_success_config=AgentSuccessConfig(
            success_definition_prompt="Evaluate whether the agent succeeded.",
            sampling_rate=0.0,
        ),
    )
    scheduler = MagicMock()
    shadow_enqueue = MagicMock(return_value=True)
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.enqueue_shadow_comparison",
        shadow_enqueue,
    )

    service._schedule_post_publish_evaluations(
        new_request=Request(
            request_id="req", user_id="user_test", session_id="sess_42"
        ),
        interactions=[
            Interaction(
                user_id="user_test",
                request_id="req",
                role="assistant",
                content="regular",
                shadow_content="shadow",
            )
        ],
        user_id="user_test",
        agent_version="v_test",
        source="ide",
    )

    shadow_enqueue.assert_called_once()
    scheduler.schedule.assert_not_called()


def test_no_shadow_and_zero_sampling_schedules_nothing(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    cast(Any, service.configurator.get_config).return_value = Config(
        storage_config=StorageConfigSQLite(),
        agent_success_config=AgentSuccessConfig(
            success_definition_prompt="Evaluate whether the agent succeeded.",
            sampling_rate=0.0,
        ),
    )
    scheduler = MagicMock()
    shadow_enqueue = MagicMock(return_value=True)
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.enqueue_shadow_comparison",
        shadow_enqueue,
    )

    service._schedule_post_publish_evaluations(
        new_request=Request(
            request_id="req", user_id="user_test", session_id="sess_42"
        ),
        interactions=[
            Interaction(user_id="user_test", request_id="req", role="assistant")
        ],
        user_id="user_test",
        agent_version="v_test",
        source="ide",
    )

    shadow_enqueue.assert_not_called()
    scheduler.schedule.assert_not_called()


def test_shadow_content_and_full_sampling_schedule_both(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = MagicMock()
    shadow_enqueue = MagicMock(return_value=True)
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.enqueue_shadow_comparison",
        shadow_enqueue,
    )

    service._schedule_post_publish_evaluations(
        new_request=Request(
            request_id="req", user_id="user_test", session_id="sess_42"
        ),
        interactions=[
            Interaction(
                user_id="user_test",
                request_id="req",
                role="assistant",
                content="regular",
                shadow_content="shadow",
            )
        ],
        user_id="user_test",
        agent_version="v_test",
        source="ide",
    )

    shadow_enqueue.assert_called_once()
    scheduler.schedule.assert_called_once()


def test_learning_stall_path_calls_post_publish_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = MagicMock(name="storage")
    storage.get_request.return_value = None
    storage.add_request_if_absent.return_value = True
    storage.get_stall_state.return_value = SimpleNamespace(
        stalled=True,
        reason="auth_error",
    )
    request_context = SimpleNamespace(
        storage=storage,
        org_id="org_test",
        configurator=MagicMock(name="configurator"),
    )
    request_context.configurator.get_config.return_value = Config(
        storage_config=StorageConfigSQLite()
    )
    storage.extraction_status.return_value = {
        "status": "done",
        "reason": "not_applicable",
    }
    monkeypatch.setattr(
        "reflexio.server.services.durable_learning.local.ensure_local_extraction",
        lambda _: None,
    )
    service = GenerationService(
        llm_client=MagicMock(name="llm_client"),
        request_context=cast(Any, request_context),
    )
    post_publish = MagicMock()
    monkeypatch.setattr(
        GenerationService,
        "_schedule_post_publish_evaluations",
        post_publish,
    )

    result = service.run(
        PublishUserInteractionRequest(
            user_id="user_test",
            session_id="sess_42",
            interaction_data_list=[
                InteractionData(
                    role="assistant",
                    content="regular",
                    shadow_content="shadow",
                )
            ],
        ),
        use_publish_limiter=False,
    )

    assert result.request_id is not None
    storage.add_request_if_absent.assert_called_once()
    storage.add_request.assert_not_called()
    storage.add_user_interactions_bulk.assert_called_once()
    post_publish.assert_called_once()


def _set_rates(
    service: GenerationService,
    *,
    success: float,
    retrieved: float | None,
    evaluation_only: float | None = None,
) -> None:
    cast(Any, service.configurator.get_config).return_value = Config(
        storage_config=StorageConfigSQLite(),
        agent_success_config=AgentSuccessConfig(
            success_definition_prompt="Evaluate whether the agent succeeded.",
            sampling_rate=success,
            evaluation_only_sampling_rate=evaluation_only,
            retrieved_learning_sampling_rate=retrieved,
        ),
    )


def _schedule_and_capture(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    *,
    evaluation_only: bool = False,
) -> MagicMock:
    """Schedule, then run the queued callback with run_group_evaluation stubbed."""
    scheduler = MagicMock()
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    runner = MagicMock(name="run_group_evaluation")
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.run_group_evaluation", runner
    )

    service._schedule_group_evaluation_if_needed(
        new_request=MagicMock(session_id="sess_split", evaluation_only=evaluation_only),
        user_id="user_test",
        agent_version="v_test",
        source=None,
    )
    if scheduler.schedule.call_count:
        scheduler.schedule.call_args[0][1]()  # invoke the queued callback
    return runner


def test_retrieved_only_sampling_schedules_but_skips_the_success_judge(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The core coverage guarantee: dense learning verdicts without the success bill.

    A session sampled ONLY for retrieved-learning must still be scheduled, and
    the runner must be told to skip the session-success judge.
    """
    _set_rates(service, success=0.0, retrieved=1.0)

    runner = _schedule_and_capture(service, monkeypatch)

    runner.assert_called_once()
    kwargs = runner.call_args.kwargs
    assert kwargs["run_agent_success"] is False
    assert kwargs["run_retrieved_learning"] is True


def test_success_only_sampling_skips_the_retrieved_learning_judge(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_rates(service, success=1.0, retrieved=0.0)

    runner = _schedule_and_capture(service, monkeypatch)

    runner.assert_called_once()
    kwargs = runner.call_args.kwargs
    assert kwargs["run_agent_success"] is True
    assert kwargs["run_retrieved_learning"] is False


def test_evaluation_only_override_runs_only_success_judge(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_rates(service, success=0.0, retrieved=0.0, evaluation_only=1.0)

    runner = _schedule_and_capture(service, monkeypatch, evaluation_only=True)

    runner.assert_called_once()
    kwargs = runner.call_args.kwargs
    assert kwargs["run_agent_success"] is True
    assert kwargs["run_retrieved_learning"] is False


def test_evaluation_only_override_does_not_change_regular_sampling(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_rates(service, success=0.0, retrieved=0.0, evaluation_only=1.0)

    runner = _schedule_and_capture(service, monkeypatch, evaluation_only=False)

    runner.assert_not_called()


def test_neither_family_sampled_does_not_schedule_at_all(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_rates(service, success=0.0, retrieved=0.0)

    runner = _schedule_and_capture(service, monkeypatch)

    runner.assert_not_called()


@pytest.mark.parametrize(
    ("retrieved_rate", "expected_schedule_count"),
    [(1.0, 1), (0.0, 0)],
)
def test_retrieved_learning_sampling_decision_drives_scheduling(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    retrieved_rate: float,
    expected_schedule_count: int,
) -> None:
    _set_rates(service, success=0.0, retrieved=retrieved_rate)
    scheduler = MagicMock()
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )

    service._schedule_post_publish_evaluations(
        new_request=Request(
            request_id="request-sampling-decision",
            user_id="user_test",
            session_id="session-sampling-decision",
        ),
        interactions=[],
        user_id="user_test",
        agent_version="v_test",
        source=None,
    )

    assert scheduler.schedule.call_count == expected_schedule_count


def test_unset_retrieved_rate_inherits_success_rate(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Orgs that have not opted in keep exactly their previous behavior."""
    _set_rates(service, success=1.0, retrieved=None)

    runner = _schedule_and_capture(service, monkeypatch)

    kwargs = runner.call_args.kwargs
    assert kwargs["run_agent_success"] is True
    assert kwargs["run_retrieved_learning"] is True


def _drain_scheduler(scheduler: MagicMock, *, max_rounds: int = 10) -> int:
    """Run queued callbacks until the scheduler stops re-arming. Returns rounds."""
    rounds = 0
    seen = 0
    while scheduler.schedule.call_count > seen and rounds < max_rounds:
        seen = scheduler.schedule.call_count
        scheduler.schedule.call_args_list[seen - 1][0][1]()
        rounds += 1
    return rounds


def _run_with_outcome(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    retrieved_status: str,
    failure_reason: str | None = None,
) -> tuple[MagicMock, MagicMock]:
    scheduler = MagicMock()
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    runner = MagicMock(
        name="run_group_evaluation",
        return_value=SimpleNamespace(
            agent_success_status="complete",
            retrieved_learning_status=retrieved_status,
            retrieved_learning_fingerprint=None,
            retrieved_learning_failure_reason=failure_reason,
        ),
    )
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.run_group_evaluation", runner
    )
    _set_rates(service, success=1.0, retrieved=1.0)

    service._schedule_group_evaluation_if_needed(
        new_request=MagicMock(session_id="sess_retry"),
        user_id="user_test",
        agent_version="v_test",
        source=None,
    )
    _drain_scheduler(scheduler)
    return scheduler, runner


@pytest.mark.parametrize("status", ["failed", "pending"])
def test_a_run_that_committed_nothing_is_retried(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    """`failed` and `pending` persisted NO rows, so nothing else re-triggers them
    unless the session happens to get more traffic. These are the retriable ones."""
    _, runner = _run_with_outcome(service, monkeypatch, status)

    # 1 initial + 3 bounded retries.
    assert runner.call_count == 1 + 3

    retries = runner.call_args_list[1:]
    for call in retries:
        # A retry must not re-pay the session-success judge.
        assert call.kwargs["run_agent_success"] is False
        assert call.kwargs["run_retrieved_learning"] is True


@pytest.mark.parametrize("reason", ["all_judges_failed", "unknown"])
def test_a_judge_failure_is_retried(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """A failure the judges produced may clear on a later attempt."""
    _, runner = _run_with_outcome(service, monkeypatch, "failed", reason)

    assert runner.call_count == 1 + 3


@pytest.mark.parametrize(
    "reason", ["candidate_limit_exceeded", "attachment_limit_exceeded"]
)
def test_a_session_bound_failure_is_not_retried(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """A session over the evaluator's size bound fails before any judge runs,
    and identically on every attempt: its attachments only grow. Re-arming it
    produced a burst of four identical failures per publish in production
    (session 01a2577a..., 2026-12-22). The persisted ``failed`` state is the
    record; the sweep leaves it alone."""
    _, runner = _run_with_outcome(service, monkeypatch, "failed", reason)

    assert runner.call_count == 1


def test_degraded_is_never_retried(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`degraded` is an APPLIED, fingerprint-fenced commit — its rows are already
    persisted, and only the chunks whose judge failed carry NULL impact.

    Retrying it would re-execute EVERY relevance + impact chunk for the session
    and delete/re-insert rows that are already committed. A deterministically
    degrading chunk (an over-length learning, a content-filter refusal) degrades
    again on every attempt, so a bounded 3-retry sweep would burn 4x the judge
    bill on that slice and buy nothing. It is re-judged fresh on the next
    scheduled run and self-heals to "complete" once the transient failure clears.
    """
    _, runner = _run_with_outcome(service, monkeypatch, "degraded")

    assert runner.call_count == 1


@pytest.mark.parametrize("status", ["complete", "not_applicable"])
def test_terminal_retrieved_learning_is_not_retried(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    _, runner = _run_with_outcome(service, monkeypatch, status)

    assert runner.call_count == 1


def test_retrieved_learning_retry_does_not_fire_when_family_not_sampled(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session not admitted for retrieved-learning must never retry it."""
    scheduler = MagicMock()
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    runner = MagicMock(
        return_value=SimpleNamespace(
            agent_success_status="complete",
            retrieved_learning_status="skipped",
            retrieved_learning_fingerprint=None,
        ),
    )
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.run_group_evaluation", runner
    )
    _set_rates(service, success=1.0, retrieved=0.0)

    service._schedule_group_evaluation_if_needed(
        new_request=MagicMock(session_id="sess_norl"),
        user_id="user_test",
        agent_version="v_test",
        source=None,
    )
    _drain_scheduler(scheduler)

    assert runner.call_count == 1


def _extractor_failure(cause: BaseException) -> ExtractorExecutionError:
    """An ``ExtractorExecutionError`` chained to ``cause``, as the service raises it."""
    try:
        raise ExtractorExecutionError(f"Extractor failed: {cause}") from cause
    except ExtractorExecutionError as exc:
        return exc


def _zai_rate_limit() -> BaseException:
    return RateLimitError(
        message="429 rate limited", llm_provider="zai", model="glm-4.6"
    )


def _minimax_overloaded() -> BaseException:
    # MiniMax reports an overload as a generic ``APIError`` with HTTP 529.
    return APIError(
        status_code=529,
        message="overloaded_error",
        llm_provider="minimax",
        model="MiniMax-M2",
    )


def _run_with_failure(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    failures: list[BaseException],
    *,
    retrieved: float = 1.0,
) -> tuple[MagicMock, MagicMock]:
    """Schedule a session whose judge raises ``failures`` in order, then succeeds."""
    scheduler = MagicMock()
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.GroupEvaluationScheduler.get_instance",
        lambda: scheduler,
    )
    outcomes: list[Any] = [*failures]
    outcomes.append(
        SimpleNamespace(
            agent_success_status="complete",
            retrieved_learning_status="complete",
            retrieved_learning_fingerprint=None,
        )
    )
    runner = MagicMock(name="run_group_evaluation", side_effect=outcomes)
    monkeypatch.setattr(
        "reflexio.server.services.generation_service.run_group_evaluation", runner
    )
    _set_rates(service, success=1.0, retrieved=retrieved)

    service._schedule_group_evaluation_if_needed(
        new_request=MagicMock(session_id="sess_transient"),
        user_id="user_test",
        agent_version="v_test",
        source=None,
    )
    _drain_scheduler(scheduler)
    return scheduler, runner


_GEN_LOGGER = "reflexio.server.services.generation_service"


def _gen_records(caplog: pytest.LogCaptureFixture, level: int) -> list[Any]:
    return [r for r in caplog.records if r.name == _GEN_LOGGER and r.levelno == level]


@pytest.mark.parametrize("cause", [_zai_rate_limit, _minimax_overloaded])
def test_transient_judge_failure_is_rearmed_at_warning(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    cause: Any,
) -> None:
    """One transient 429 / 529 lost the evaluation and
    raised three ERROR issues. It must be re-armed, at WARNING, with no ERROR."""
    with caplog.at_level(logging.INFO):
        scheduler, runner = _run_with_failure(
            service, monkeypatch, [_extractor_failure(cause())]
        )

    assert runner.call_count == 2
    assert scheduler.schedule.call_count == 2
    # The retry re-runs the same families: nothing was judged or saved.
    retry = runner.call_args_list[1].kwargs
    assert retry["run_agent_success"] is True
    assert retry["run_retrieved_learning"] is True
    # The scheduler callback owns the report, so the service logs at WARNING.
    for call in runner.call_args_list:
        assert call.kwargs["caller_reports_extractor_failure"] is True
    assert (
        scheduler.schedule.call_args_list[1][0][0]
        == (scheduler.schedule.call_args_list[0][0][0])
    )
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    warnings = _gen_records(caplog, logging.WARNING)
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "event=agent_success_retry_scheduled" in message
    assert "session=sess_transient" in message
    assert "attempt=1/3" in message
    assert type(cause()).__name__ in message


def test_transient_retry_keeps_the_sampled_families(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session not admitted for retrieved-learning must not gain it on retry."""
    _, runner = _run_with_failure(
        service, monkeypatch, [_extractor_failure(_zai_rate_limit())], retrieved=0.0
    )

    assert runner.call_count == 2
    assert runner.call_args_list[1].kwargs["run_retrieved_learning"] is False


def test_exhausted_transient_retries_report_one_error(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    failures: list[BaseException] = [
        _extractor_failure(_minimax_overloaded()) for _ in range(10)
    ]
    with caplog.at_level(logging.INFO):
        _, runner = _run_with_failure(service, monkeypatch, failures)

    # 1 initial + 3 bounded retries, then it stops.
    assert runner.call_count == 1 + 3
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "after 4 attempt(s) (transient=True)" in errors[0].getMessage()
    assert errors[0].exc_info is not None
    assert len(_gen_records(caplog, logging.WARNING)) == 3


def test_non_transient_judge_failure_is_one_error_and_not_retried(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        scheduler, runner = _run_with_failure(
            service,
            monkeypatch,
            [_extractor_failure(ValueError("judge returned an unknown verdict"))],
        )

    assert runner.call_count == 1
    assert scheduler.schedule.call_count == 1
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "(transient=False)" in errors[0].getMessage()


def test_a_failure_that_is_not_the_judge_still_reaches_the_scheduler(
    service: GenerationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the judge's ``ExtractorExecutionError`` is classified here; a storage
    failure keeps propagating to ``GroupEvaluationScheduler._run_callback``."""
    with pytest.raises(RuntimeError, match="storage down"):
        _run_with_failure(service, monkeypatch, [RuntimeError("storage down")])


# --- provider outage: wait, uncharged --------------------------------------------------

_OUTAGE_ROUTE = "minimax/MiniMax-M3||-"


def _open_breaker() -> None:
    from reflexio.server.llm.provider_circuit import (
        OPEN_AFTER_FAILURES,
        provider_circuit,
    )

    for _ in range(OPEN_AFTER_FAILURES):
        provider_circuit.admit(_OUTAGE_ROUTE, model="minimax/MiniMax-M3").failed()


def _circuit_refusal() -> BaseException:
    from reflexio.server.llm.provider_circuit import ProviderCircuitOpenError

    refused = ProviderCircuitOpenError(
        "Provider circuit open for minimax/MiniMax-M3; request not sent"
    )
    refused.circuit_route = _OUTAGE_ROUTE
    return refused


def test_an_open_breaker_waits_without_spending_retries(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """PYTHON-FASTAPI-18Z: four refusals by an open breaker spent every retry
    and dropped the evaluation at ERROR. An outage longer than the retry bound
    must wait for the provider and then evaluate."""
    _open_breaker()
    refusals: list[BaseException] = [
        _extractor_failure(_circuit_refusal()) for _ in range(6)
    ]
    with caplog.at_level(logging.INFO):
        scheduler, runner = _run_with_failure(service, monkeypatch, refusals)

    assert runner.call_count == 6 + 1  # more than 1 + 3: no retry was charged
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    waits = [
        r
        for r in _gen_records(caplog, logging.WARNING)
        if "event=agent_success_provider_wait" in r.getMessage()
    ]
    assert len(waits) == 6
    assert all("attempt=0/3" in r.getMessage() for r in waits)
    for call in scheduler.schedule.call_args_list[1:]:
        assert call.kwargs["delay_seconds"] > 0


def test_retries_after_an_outage_keep_their_full_bound(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The bound for genuine transient failures is unchanged by an outage."""
    _open_breaker()
    failures: list[BaseException] = [
        _extractor_failure(_circuit_refusal()) for _ in range(3)
    ]
    failures += [_extractor_failure(ValueError("unknown verdict"))]
    with caplog.at_level(logging.INFO):
        _, runner = _run_with_failure(service, monkeypatch, failures)

    assert runner.call_count == 4
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "after 1 attempt(s) (transient=False)" in errors[0].getMessage()


def test_a_rate_limit_while_the_breaker_is_closed_keeps_the_bounded_retry(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The provider serves other calls: the session owns the failure, as in
    durable extraction, and the existing bound applies."""
    failures: list[BaseException] = []
    for _ in range(10):
        cause = _zai_rate_limit()
        cause.circuit_route = _OUTAGE_ROUTE  # type: ignore[attr-defined]
        failures.append(_extractor_failure(cause))
    with caplog.at_level(logging.INFO):
        _, runner = _run_with_failure(service, monkeypatch, failures)

    assert runner.call_count == 1 + 3
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "after 4 attempt(s) (transient=True)" in errors[0].getMessage()


def test_a_saturated_provider_cap_waits_without_spending_retries(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Decision 3A: our own provider cap was full, so nothing was sent.

    Before, the session was charged and logged one ERROR without a re-arm
    (``transient=False``). Now it waits uncharged, like a breaker refusal.
    """
    from reflexio.server.llm._provider_concurrency import ProviderCapSaturatedError

    failures: list[BaseException] = [
        _extractor_failure(ProviderCapSaturatedError("no permit")) for _ in range(5)
    ]
    with caplog.at_level(logging.INFO):
        scheduler, runner = _run_with_failure(service, monkeypatch, failures)

    assert runner.call_count == 5 + 1
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    waits = [
        r
        for r in _gen_records(caplog, logging.WARNING)
        if "event=agent_success_provider_wait" in r.getMessage()
    ]
    assert len(waits) == 5
    assert all("attempt=0/3" in r.getMessage() for r in waits)
    for call in scheduler.schedule.call_args_list[1:]:
        assert call.kwargs["delay_seconds"] == 0.0


def test_an_exhausted_ladder_budget_keeps_the_bounded_retry(
    service: GenerationService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The ladder's own wall-clock budget is detail on a ``Terminal`` verdict:
    it sent nothing, so it is re-armed like a transient failure."""
    from reflexio.server.llm._litellm_text_generation import (
        LadderBudgetExhaustedError,
    )

    failures: list[BaseException] = [
        _extractor_failure(LadderBudgetExhaustedError("budget")) for _ in range(10)
    ]
    with caplog.at_level(logging.INFO):
        _, runner = _run_with_failure(service, monkeypatch, failures)

    assert runner.call_count == 1 + 3
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "after 4 attempt(s) (transient=True)" in errors[0].getMessage()
