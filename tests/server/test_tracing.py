"""Tracing is optional and best-effort: it never fails or alters product code."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest

from reflexio.server import tracing


class _Span:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    def set_data(self, key: str, value: Any) -> None:
        self.data[key] = value


class _SpanContext:
    """A span context manager that can fail on enter or exit."""

    def __init__(self, *, fail_enter=False, fail_exit=False) -> None:
        self.span = _Span()
        self.fail_enter = fail_enter
        self.fail_exit = fail_exit
        self.exit_args: tuple | None = None

    def __enter__(self) -> _Span:
        if self.fail_enter:
            raise RuntimeError("enter failed")
        return self.span

    def __exit__(self, *args) -> None:
        self.exit_args = args
        if self.fail_exit:
            raise RuntimeError("exit failed")


class _Tracer:
    def __init__(self, **failures) -> None:
        self.failures = failures
        self.opened: list[tuple[str, dict[str, Any], _SpanContext]] = []

    def _open(self, name: str, data: dict[str, Any]) -> _SpanContext:
        if self.failures.get("create"):
            raise RuntimeError("create failed")
        context = _SpanContext(
            fail_enter=self.failures.get("enter", False),
            fail_exit=self.failures.get("exit", False),
        )
        self.opened.append((name, data, context))
        return context

    def span(self, name: str, **data: Any) -> _SpanContext:
        return self._open(name, data)

    def transaction(self, name: str, **data: Any) -> _SpanContext:
        return self._open(name, data)


@pytest.fixture(autouse=True)
def _no_global_tracer(monkeypatch):
    monkeypatch.setattr(tracing, "_tracer", None)


@contextmanager
def _profile(kind: str, name: str = "step", **data: Any):
    if kind == "step":
        with tracing.profile_step(name, **data) as span:
            yield span
    else:
        with tracing.profile_background_transaction(
            name, op="queue.task", **data
        ) as span:
            yield span


def test_without_a_tracer_everything_is_a_cheap_no_op():
    with tracing.profile_step("step", k=1) as span:
        span.set_data("ignored", 1)
    with tracing.profile_background_transaction("job", op="queue.task") as span:
        tracing.set_span_data(span, {"ignored": 1})

    assert tracing.capture_trace_context() == {}
    assert tracing.capture_trace_id() is None


@pytest.mark.parametrize("kind", ["step", "transaction"])
def test_successful_span_receives_data_and_closes_cleanly(kind):
    tracer = _Tracer()
    tracing.configure_tracer(tracer)

    with _profile(kind, "named", flag="on") as span:
        span.set_data("rows", 3)

    ((name, data, context),) = tracer.opened
    assert name == "named"
    assert data["flag"] == "on"
    assert context.span.data == {"rows": 3}
    assert context.exit_args == (None, None, None)


def test_background_transaction_carries_op_and_propagated_context():
    tracer = _Tracer()
    tracing.configure_tracer(tracer)

    with tracing.profile_background_transaction("job", op="queue.task"):
        pass
    with tracing.profile_background_transaction(
        "job", op="queue.task", trace_context={"traceparent": "00-ab"}
    ):
        pass

    assert [data for _, data, _ in tracer.opened] == [
        {"op": "queue.task", "trace_context": {}},
        {"op": "queue.task", "trace_context": {"traceparent": "00-ab"}},
    ]


@pytest.mark.parametrize("kind", ["step", "transaction"])
@pytest.mark.parametrize("failure", ["create", "enter"])
def test_tracer_start_failure_still_runs_product_code(kind, failure, caplog):
    tracing.configure_tracer(_Tracer(**{failure: True}))
    ran = []

    with _profile(kind) as span:
        span.set_data("ignored", 1)
        ran.append(True)

    assert ran == [True]
    assert "Tracer failed to start" in caplog.text


@pytest.mark.parametrize("kind", ["step", "transaction"])
def test_tracer_finish_failure_is_swallowed_on_success(kind, caplog):
    tracing.configure_tracer(_Tracer(exit=True))

    with _profile(kind):
        pass

    assert "Tracer failed to finish" in caplog.text


@pytest.mark.parametrize("kind", ["step", "transaction"])
@pytest.mark.parametrize("fail_exit", [False, True])
def test_product_exception_propagates_unchanged(kind, fail_exit, caplog):
    tracer = _Tracer(exit=fail_exit)
    tracing.configure_tracer(tracer)
    error = ValueError("product failure")

    with pytest.raises(ValueError) as raised, _profile(kind):
        raise error

    assert raised.value is error
    ((_, _, context),) = tracer.opened
    assert context.exit_args is not None
    assert context.exit_args[:2] == (ValueError, error)
    assert ("Tracer failed to finish" in caplog.text) is fail_exit


def test_set_span_data_continues_after_a_failing_key(caplog):
    class Picky(_Span):
        def set_data(self, key: str, value: Any) -> None:
            if key == "bad":
                raise TypeError("unsupported")
            super().set_data(key, value)

    span = Picky()

    tracing.set_span_data(span, {"bad": object(), "good": 1})

    assert span.data == {"good": 1}
    assert "Tracer failed to set span data bad" in caplog.text


def test_capture_helpers_use_the_tracer_when_it_supports_them():
    class Propagating:
        def capture_context(self):
            return [("traceparent", "00-ab")]

        def trace_id(self):
            return "trace-1"

    tracing.configure_tracer(Propagating())  # type: ignore[arg-type]

    assert tracing.capture_trace_context() == {"traceparent": "00-ab"}
    assert tracing.capture_trace_id() == "trace-1"


def test_capture_helpers_degrade_on_tracer_errors_and_bad_values(caplog):
    class Broken:
        def capture_context(self):
            raise RuntimeError("no context")

        def trace_id(self):
            raise RuntimeError("no id")

    class Odd:
        def trace_id(self):
            return 42

    tracing.configure_tracer(Broken())  # type: ignore[arg-type]
    assert tracing.capture_trace_context() == {}
    assert tracing.capture_trace_id() is None
    assert "propagation context" in caplog.text
    assert "trace identifier" in caplog.text

    tracing.configure_tracer(Odd())  # type: ignore[arg-type]
    assert tracing.capture_trace_id() is None
    assert tracing.capture_trace_context() == {}
