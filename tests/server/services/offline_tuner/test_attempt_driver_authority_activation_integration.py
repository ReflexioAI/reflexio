"""The fast half activates the pipeline's qualified authority before it freezes.

Driven on real SQLite: the real builder, the real analysis store and the real
evidence-bundle store. Only the evidence snapshot read is substituted, so the
selection is eligible without seeding a whole history.
"""

# Complete provider initialization before importing the third-party library.
import reflexio.provider_bootstrap  # noqa: F401

# isort: split

from dataclasses import replace
from typing import Any, cast

import pytest

from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
from reflexio.server.services.offline_tuner import attempt_driver as driver
from reflexio.server.services.offline_tuner.evidence.open_world_store import (
    OpenWorldEvidenceBundleStore,
)
from tests.server.services.offline_tuner.test_attempt_driver_host_cli_integration import (
    _Embedding,
    _seed,
)
from tests.server.services.storage.test_open_world_port_contract import (
    port_harness as port_harness,
)


def _eligible(harness: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, int]:
    storage = harness.storage
    incumbent, snapshot = _seed(harness)
    monkeypatch.setattr(
        storage, "load_open_world_evidence_snapshot", lambda **_kwargs: snapshot
    )
    return storage, incumbent, harness.now()


def _pipeline(storage: Any, *, now: int) -> driver.OpenWorldPipeline:
    return driver.build_open_world_pipeline(
        org_id=storage.org_id,
        storage=storage,
        prompt_manager=cast(Any, None),
        embedding_model_resolver=lambda: "test-provider/test-embedding-model",
        generation_client=LiteLLMClient(
            LiteLLMConfig(model="gpt-4o-2024-08-06", max_tokens=512)
        ),
        embedding_client=_Embedding(),
        # A clock the activation must NOT use: the freeze's own ``now`` wins.
        clock=lambda: now - 999,
        _authorization=driver._IN_PROCESS_SEAM_TOKEN,
    )


def _job_count(storage: Any) -> int:
    (count,) = storage.conn.execute(
        "SELECT COUNT(*) FROM playbook_optimization_jobs"
    ).fetchone()
    return int(count)


def test_the_freeze_activates_the_pipeline_authority_first(
    port_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, incumbent, now = _eligible(port_harness, monkeypatch)
    pipeline = _pipeline(storage, now=now)
    assert storage.load_open_world_qualification_authority() is None

    authority_at_freeze: list[Any] = []
    real_freeze = OpenWorldEvidenceBundleStore.freeze

    def _observing_freeze(self: Any, *args: Any, **kwargs: Any) -> Any:
        authority_at_freeze.append(storage.load_open_world_qualification_authority())
        return real_freeze(self, *args, **kwargs)

    monkeypatch.setattr(OpenWorldEvidenceBundleStore, "freeze", _observing_freeze)

    freeze = driver.freeze_open_world_attempt(
        org_id=storage.org_id,
        storage=storage,
        user_playbook_id=incumbent.user_playbook_id,
        now=now,
        generation_model=driver.resolve_generation_model(pipeline),
        pipeline=pipeline,
    )

    (authority,) = authority_at_freeze
    assert authority is not None
    assert authority.state == "active"
    assert authority.authority_digest == pipeline.method.digest
    assert authority.updated_at == now
    assert freeze.frozen.claim is not None
    assert _job_count(storage) == 1


def test_an_activation_failure_is_typed_and_freezes_nothing(
    port_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, incumbent, now = _eligible(port_harness, monkeypatch)
    pipeline = _pipeline(storage, now=now)
    fault = RuntimeError("authority store unavailable")

    def _refuse(**_kwargs: Any) -> Any:
        raise fault

    monkeypatch.setattr(storage, "reconcile_rule_evidence_authority", _refuse)

    with pytest.raises(driver.OpenWorldAuthorityActivationError) as exc_info:
        driver.freeze_open_world_attempt(
            org_id=storage.org_id,
            storage=storage,
            user_playbook_id=incumbent.user_playbook_id,
            now=now,
            generation_model=driver.resolve_generation_model(pipeline),
            pipeline=pipeline,
        )

    assert exc_info.value.__cause__ is fault
    assert "authority store unavailable" not in str(exc_info.value)
    assert _job_count(storage) == 0
    assert storage.load_open_world_qualification_authority() is None


def test_without_a_pipeline_the_freeze_activates_nothing(
    port_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, incumbent, now = _eligible(port_harness, monkeypatch)

    freeze = driver.freeze_open_world_attempt(
        org_id=storage.org_id,
        storage=storage,
        user_playbook_id=incumbent.user_playbook_id,
        now=now,
        generation_model=None,
    )

    assert freeze.frozen.claim is not None
    assert _job_count(storage) == 1
    assert storage.load_open_world_qualification_authority() is None


def test_an_ineligible_selection_activates_nothing(
    port_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Activation advances the epoch, so it waits for an eligible selection."""
    storage = port_harness.storage
    incumbent, snapshot = _seed(port_harness)
    now = port_harness.now()
    monkeypatch.setattr(
        storage,
        "load_open_world_evidence_snapshot",
        lambda **_kwargs: replace(snapshot, events=()),
    )
    pipeline = _pipeline(storage, now=now)

    with pytest.raises(driver.OpenWorldAttemptNotEligibleError):
        driver.freeze_open_world_attempt(
            org_id=storage.org_id,
            storage=storage,
            user_playbook_id=incumbent.user_playbook_id,
            now=now,
            generation_model=None,
            pipeline=pipeline,
        )

    assert storage.load_open_world_qualification_authority() is None
    assert _job_count(storage) == 0
