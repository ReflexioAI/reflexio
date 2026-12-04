"""Independent discovery and aggregation timing retain real operator control."""

import os
import subprocess
import sys
import threading

import pytest

from reflexio.durable_learning_policy import validate_discovery_timing_env


@pytest.mark.parametrize(
    "env",
    [
        {},
        {
            "REFLEXIO_DURABLE_LEARNING_POLL_SECONDS": " ",
            "REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS": "",
        },
        {
            "REFLEXIO_DURABLE_LEARNING_POLL_SECONDS": " 2 ",
            "REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS": "300.0",
        },
    ],
)
def test_discovery_defaults_and_blank_inputs_preserve_two_second_poll_and_lease(env):
    from reflexio.durable_learning_policy import resolve_discovery_timing

    timing = resolve_discovery_timing(env)
    assert (timing.poll_seconds, timing.lease_seconds) == (2.0, 300)


@pytest.mark.parametrize("poll,lease", [("0.05", "1"), ("10", "60"), ("7200", "900")])
def test_custom_policies_are_independent_and_mapping_authoritative(
    monkeypatch, poll, lease
):
    from reflexio.durable_learning_policy import resolve_discovery_timing

    monkeypatch.setenv("REFLEXIO_DURABLE_LEARNING_POLL_SECONDS", "invalid-ambient")
    env = {
        "REFLEXIO_DURABLE_LEARNING_POLL_SECONDS": poll,
        "REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS": lease,
    }
    timing = resolve_discovery_timing(env)
    assert (timing.poll_seconds, timing.lease_seconds) == (float(poll), int(lease))
    assert resolve_discovery_timing({}).poll_seconds == 2.0
    assert env["REFLEXIO_DURABLE_LEARNING_POLL_SECONDS"] == poll


@pytest.mark.parametrize(
    "key",
    [
        "REFLEXIO_DURABLE_LEARNING_POLL_SECONDS",
        "REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS",
    ],
)
@pytest.mark.parametrize(
    "value", ["0", "-1", "nan", "inf", "private-invalid-input", "1e100"]
)
def test_invalid_discovery_timing_fails_with_value_free_errors(key, value):
    with pytest.raises(ValueError, match=key) as error:
        validate_discovery_timing_env({key: value})
    assert "private-invalid-input" not in str(error.value)


@pytest.mark.parametrize("value", ["0.05", "1.5"])
def test_claim_duration_requires_an_integral_number_of_seconds(value):
    with pytest.raises(ValueError, match="LEASE_SECONDS"):
        validate_discovery_timing_env(
            {"REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS": value}
        )


def test_discovery_wait_and_epoch_boundaries_are_enforced():
    from reflexio.durable_learning_policy import (
        MAX_DISCOVERY_LEASE_SECONDS,
        resolve_discovery_timing,
    )

    timing = resolve_discovery_timing(
        {
            "REFLEXIO_DURABLE_LEARNING_POLL_SECONDS": str(threading.TIMEOUT_MAX),
            "REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS": str(MAX_DISCOVERY_LEASE_SECONDS),
        }
    )
    assert timing.lease_seconds / 3 <= threading.TIMEOUT_MAX
    with pytest.raises(ValueError, match="LEASE_SECONDS"):
        resolve_discovery_timing(
            {
                "REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS": str(
                    MAX_DISCOVERY_LEASE_SECONDS + 1
                )
            }
        )
    with pytest.raises(ValueError, match="POLL_SECONDS"):
        resolve_discovery_timing(
            {"REFLEXIO_DURABLE_LEARNING_POLL_SECONDS": str(threading.TIMEOUT_MAX * 2)}
        )


@pytest.mark.parametrize(
    "value,accepted", [("10", True), ("private-invalid-input", False)]
)
def test_server_startup_validates_policy_before_workers_start(
    tmp_path, value, accepted
):
    env = {
        **os.environ,
        "PYTHON_DOTENV_DISABLED": "1",
        "REFLEXIO_DURABLE_LEARNING_POLL_SECONDS": value,
        "REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS": "900",
        "REFLEXIO_LOG_DIR": str(tmp_path),
        "LOCAL_STORAGE_PATH": str(tmp_path),
    }
    result = subprocess.run(  # noqa: S603 - fixed interpreter and literal import; no shell.
        [
            sys.executable,
            "-c",
            "from reflexio.server import initialize_server_runtime; "
            "initialize_server_runtime()",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert (result.returncode == 0) is accepted, result.stderr
    if not accepted:
        assert "REFLEXIO_DURABLE_LEARNING_POLL_SECONDS" in result.stderr
        assert "private-invalid-input" not in result.stderr


_AGGREGATION_INTERVAL = "REFLEXIO_AGGREGATION_MIN_INTERVAL_SECONDS"


@pytest.mark.parametrize(
    ("interval", "expected"), [(None, 3600), (" ", 3600), ("17", 17)]
)
def test_supported_aggregation_interval_reaches_the_scheduler(
    monkeypatch, interval, expected
):
    from reflexio.durable_learning_policy import validate_aggregation_timing_env
    from reflexio.server.services.playbook.aggregation_scheduler import (
        aggregation_min_interval_seconds,
    )

    env = {}
    monkeypatch.delenv(_AGGREGATION_INTERVAL, raising=False)
    if interval is not None:
        monkeypatch.setenv(_AGGREGATION_INTERVAL, interval)
        env[_AGGREGATION_INTERVAL] = interval
    validate_aggregation_timing_env(env)
    assert aggregation_min_interval_seconds() == expected


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "private-value", str(1 << 62)])
def test_invalid_interval_rejected_before_scheduler_or_admission(monkeypatch, value):
    from reflexio.durable_learning_policy import validate_aggregation_timing_env
    from reflexio.server import operation_limiter
    from reflexio.server.services.playbook.aggregation_scheduler import (
        PlaybookAggregationScheduler,
        aggregation_min_interval_seconds,
    )

    monkeypatch.setenv(_AGGREGATION_INTERVAL, value)
    monkeypatch.setattr(
        operation_limiter,
        "_state_for",
        lambda *_args: pytest.fail("semaphore allocated before interval validation"),
    )
    for operation in (
        lambda: validate_aggregation_timing_env({_AGGREGATION_INTERVAL: value}),
        aggregation_min_interval_seconds,
        lambda: PlaybookAggregationScheduler(context_provider=lambda: []),
    ):
        with pytest.raises(ValueError, match=_AGGREGATION_INTERVAL) as error:
            operation()
        if value == "private-value":
            assert value not in str(error.value)
    with (
        pytest.raises(ValueError, match=_AGGREGATION_INTERVAL),
        operation_limiter.try_aggregation_capacity("org"),
    ):
        pytest.fail("work started before interval validation")


@pytest.mark.parametrize("retired_wait", [None, "private-legacy-value"])
def test_aggregation_startup_validates_current_policy_only(tmp_path, retired_wait):
    env = {
        **os.environ,
        "LOCAL_STORAGE_PATH": str(tmp_path),
        "PYTHON_DOTENV_DISABLED": "1",
    }
    if retired_wait is None:
        env[_AGGREGATION_INTERVAL] = "private-current-value"
    else:
        env[_AGGREGATION_INTERVAL] = "17"
        env["REFLEXIO_AGGREGATION_CONCURRENCY_TIMEOUT_SECONDS"] = retired_wait
    result = subprocess.run(  # noqa: S603 - literal import with the current interpreter.
        [
            sys.executable,
            "-c",
            "from reflexio.server import initialize_server_runtime; "
            "initialize_server_runtime()",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert (result.returncode == 0) is (retired_wait is not None), result.stderr
    if retired_wait is None:
        assert _AGGREGATION_INTERVAL in result.stderr
        assert "private-current-value" not in result.stderr


def test_aggregation_validation_uses_supplied_mapping(monkeypatch):
    from reflexio.durable_learning_policy import (
        MAX_AGGREGATION_INTERVAL_SECONDS,
        aggregation_min_interval_seconds,
        validate_aggregation_timing_env,
    )

    monkeypatch.setenv(_AGGREGATION_INTERVAL, "private-value")
    env = {_AGGREGATION_INTERVAL: str(MAX_AGGREGATION_INTERVAL_SECONDS)}
    validate_aggregation_timing_env(env)
    assert aggregation_min_interval_seconds(env) == MAX_AGGREGATION_INTERVAL_SECONDS
