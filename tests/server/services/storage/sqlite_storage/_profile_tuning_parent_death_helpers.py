"""Launching process for the profile tuner's parent-death test.

Run as ``python -c "from tests.server.services.storage.sqlite_storage.
_profile_tuning_parent_death_helpers import main; main()" <db-path> <provider-url>
<config-dir>``. The process dispatches one profile tuning input through the
shared dispatcher, the real ``LiteLLMClient`` and the SQLite store, so the model
call runs in the transport's isolated completion worker. The worker's provider
call starts a child that keeps uploading to the fake provider; the test kills
this process mid-call.
"""

import sys
import uuid


def main() -> None:
    db_path, url, config_dir = sys.argv[1], sys.argv[2], sys.argv[3]

    from reflexio.models.config_schema import APIKeyConfig, CustomEndpointConfig
    from reflexio.server.llm import _litellm_text_generation as generation
    from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig
    from reflexio.server.services.configurator.configurator import (
        DefaultConfigurator,
    )
    from reflexio.server.services.durable_learning.learning_admission import (
        LearningWork,
        learning_work_scope,
    )
    from reflexio.server.services.durable_learning.user_lease import (
        user_extraction_lease,
    )
    from reflexio.server.services.offline_tuner.config import OfflineTunerConfig
    from reflexio.server.services.offline_tuner.profile.dispatch import (
        dispatch_profile_tuning,
    )
    from reflexio.server.services.storage.sqlite_storage import SQLiteStorage
    from reflexio.test_support.learning_transition import (
        qualify_empty_learning_scope,
    )
    from tests.server.llm._parent_death_helpers import direct_child_worker
    from tests.server.services.storage.sqlite_storage.test_profile_tuning_integration import (
        USER,
        World,
    )

    # The provider call starts an uploader child, as provider code may.
    generation._litellm_completion_worker = direct_child_worker  # type: ignore[assignment]
    SQLiteStorage._get_embedding = (  # type: ignore[method-assign]
        lambda self, *_args, **_kwargs: [0.1] * self.embedding_dimensions
    )
    storage = SQLiteStorage(org_id=f"org-{uuid.uuid4().hex[:8]}", db_path=db_path)
    qualify_empty_learning_scope(storage)
    world = World(storage)
    selected = world.load()
    configurator = DefaultConfigurator(storage.org_id, base_dir=config_dir)
    configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))
    client = LiteLLMClient(
        LiteLLMConfig(
            model="openai/parent-death-probe",
            api_key_config=APIKeyConfig(
                custom_endpoint=CustomEndpointConfig.model_validate(
                    {"api_key": "sk-test-not-real", "api_base": url}
                )
            ),
        )
    )
    with (
        user_extraction_lease(storage, USER, max_wait_seconds=0),
        learning_work_scope(
            storage,
            LearningWork(storage.org_id, "", USER, "request", selected.root_request_id),
        ),
    ):
        result = dispatch_profile_tuning(
            storage,
            client,
            lambda _text: world.embedding(),
            selected,
            configurator=configurator,
        )
    print(f"DISPATCH RETURNED {result.outcome}", flush=True)
