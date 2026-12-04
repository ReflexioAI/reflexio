"""Shared fixtures and utilities for end-to-end integration tests."""

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from reflexio.lib.reflexio_lib import Reflexio
from reflexio.models.api_schema.service_schemas import (
    InteractionData,
    UserPlaybook,
)
from reflexio.models.config_schema import (
    SINGLETON_USER_PLAYBOOK_NAME,
    AgentSuccessConfig,
    Config,
    LLMConfig,
    PlaybookAggregatorConfig,
    PlaybookConfig,
    ProfileExtractorConfig,
    StorageConfigSQLite,
    ToolUseConfig,
)
from reflexio.server import usage_metrics
from reflexio.server.services.configurator.configurator import DefaultConfigurator
from reflexio.server.services.tagging.tagging_scheduler import drain_tagging
from reflexio.test_support.llm_mock import (
    assert_litellm_unpatched,
    patched_litellm,
    unpatched_litellm,
)

_TEST_DATA_DIR = Path(__file__).resolve().parent.parent / "test_data"
_SCENARIO_DIR = _TEST_DATA_DIR / "scenarios" / "e2e"
# 10, not 20, and it must stay <= the shortest scenario conversation.
#
# Window size stopped being only the LLM context width when automatic
# extraction moved onto durable sliding windows: a cursor that has never
# started now needs a FULL window before it selects anything. At 20 against the
# 16-turn `priya` conversation the first window could never close, so every
# profile/playbook assertion in these tests read zero -- for a reason that has
# nothing to do with what they cover. This is the same trap the stride note
# below describes, one gate over.
#
# 10 is the product default (`DEFAULT_WINDOW_SIZE`), so the e2e path exercises
# what a real install runs. `sample_interaction_requests` asserts the
# relationship holds, rather than trusting this comment to be read.
_CUSTOMER_SUPPORT_WINDOW_SIZE = 10
# Pin the extraction cadence for e2e fixtures instead of inheriting
# ``DEFAULT_STRIDE_SIZE``. That default is a production cost knob (raised 5 -> 8
# in "update stride size to 8 to save cost"), and every raise silently stops
# extraction from running for tests whose batches are smaller than the new
# value — the test then asserts against zero profiles/playbooks and fails for a
# reason that has nothing to do with what it covers. A stride of 1 means one
# extraction pass per publish call, which is what these tests assume.
#
# A disabled eligibility model is pinned alongside it for the same reason. It
# is the OTHER gate that can suppress extraction: a real LLM decides whether a
# batch is worth extracting, and on the small batches these tests publish it
# says no often enough to be a coin flip ("Pre-extraction check returned False
# ... skipping" -- observed on 2 of 4 dedup runs, where it read as the dedup
# model failing to resolve a contradiction it was never asked about). No e2e
# test covers the gate itself, so no coverage is lost.
_E2E_STRIDE_SIZE = 1
_CUSTOMER_SUPPORT_PROFILE_DEFINITION = """
name, occupation, location, membership tier, order context, communication preferences,
formatting preferences, timeline preferences, and other durable customer-support
personalization facts from the conversation
"""


@pytest.fixture(autouse=True)
def _install_oss_usage_event_exemption() -> Iterator[None]:
    """Match the explicit billing exemption installed by the OSS app lifespan."""
    usage_metrics.configure_usage_event_recorder(
        usage_metrics.exempt_usage_event_recorder
    )
    try:
        yield
    finally:
        usage_metrics.configure_usage_event_recorder(None)


@pytest.fixture(autouse=True)
def mock_llm(request: pytest.FixtureRequest) -> Iterator[None]:
    """Keep the standard E2E tier deterministic and credential-free.

    ``requires_credentials`` tests need the real provider, so the session-level
    patch is *stopped* for them rather than having ``MOCK_LLM_RESPONSE``
    deleted. Deleting the variable only removed the evidence: whether the patch
    was live depended on the invocation path (``pytest -m e2e`` carries none,
    so ``configure_llm_mock`` patched anyway), and a live-provider test would
    then assert against canned mock text with nothing left to reveal it.
    """
    if request.node.get_closest_marker("requires_credentials"):
        with unpatched_litellm():
            # Confirm the lift actually took before the test asserts on model
            # behavior. Anything that patched litellm at another layer, or a
            # future change that quietly makes the suspend a no-op, surfaces
            # here as a failure rather than as a test grading canned text.
            assert_litellm_unpatched()
            yield
        return
    with patched_litellm():
        yield


@pytest.fixture(autouse=True)
def _zero_group_evaluation_delay() -> Iterator[None]:
    """Remove the 600s completion-delay gate in group evaluation for e2e tests.

    `run_group_evaluation` skips a session if its latest request is newer than
    `_EFFECTIVE_DELAY_SECONDS` ago. In real usage this prevents evaluating an
    in-progress session; in tests it blocks every assertion that calls the
    runner immediately after publishing interactions. Patch to 0 so the gate
    passes.
    """
    with patch(
        "reflexio.server.services.agent_success_evaluation.runner._EFFECTIVE_DELAY_SECONDS",
        0,
    ):
        yield


@pytest.fixture(autouse=True)
def _zero_tagging_delay() -> Iterator[None]:
    """Fire deferred tagging promptly so E2E teardown can drain it deterministically."""
    with patch(
        "reflexio.server.services.tagging.tagging_scheduler._EFFECTIVE_DELAY_SECONDS",
        0,
    ):
        yield


@pytest.fixture(autouse=True)
def _drain_background_tagging_callbacks(
    _zero_tagging_delay: None, mock_llm: None
) -> Iterator[None]:
    yield
    assert drain_tagging(timeout_seconds=10.0), (
        "background tagging callbacks did not drain before test teardown"
    )


@pytest.fixture
def sqlite_storage_config(tmp_path) -> StorageConfigSQLite:
    """Create a StorageConfigSQLite instance for e2e testing.

    Each test gets its own SQLite DB in a temp dir so tests never share state
    via the default ``~/.reflexio/data/reflexio.db`` path (which also avoids
    stale-schema breakage when that shared DB predates a schema change).
    """
    return StorageConfigSQLite(db_path=str(tmp_path / "reflexio.db"))


@pytest.fixture
def test_org_id(worker_id: str) -> str:
    """Test organization ID unique per worker to avoid parallel test conflicts.

    Uses pytest-xdist's worker_id fixture to create unique org IDs when running
    tests in parallel. For single-process runs, worker_id is 'master'.
    """
    return f"e2e_test_org_{worker_id}"


@pytest.fixture
def reflexio_instance(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create a Reflexio instance with SQLite storage for testing."""
    # Set up configuration for profile extraction
    config = Config(
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a sales agent",
        llm_config=LLMConfig(should_run_model_name=False),
        profile_window_size=_CUSTOMER_SUPPORT_WINDOW_SIZE,
        playbook_window_size=_CUSTOMER_SUPPORT_WINDOW_SIZE,
        profile_stride_size=_E2E_STRIDE_SIZE,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        # Single configured profile extractor (the list-valued field is retired and
        # the Config constructor would ignore it, dropping tagging_definition_prompt).
        profile_extractor_config=ProfileExtractorConfig.model_validate(
            {
                "extractor_name": "test_profile_extractor",
                "context_prompt": """
Conversation between sales agent and user, extract any information from the interaction if contains any information listed under definition
""",
                "extraction_definition_prompt": _CUSTOMER_SUPPORT_PROFILE_DEFINITION,
                "tagging_definition_prompt": """
choice of ['basic_info', 'conversation_intent']
""",
            }
        ),
        user_playbook_extractor_config=PlaybookConfig.model_validate(
            {
                "extractor_name": "test_playbook",
                "extraction_definition_prompt": """
playbook should be something user told you to do differently in the next session. something sales rep did that makes user not satisfied.
playbook content is what agent should do differently in the next session based on the conversation history and be actionable as much as possible.
for example:
if user mentions "I don't like the way you talked to me", summarize conversation history and playbook content should be what is the way agent talk which is not preferred by user.
""",
                "aggregation_config": PlaybookAggregatorConfig(
                    min_cluster_size=3,
                ),
            }
        ),
        agent_success_config=AgentSuccessConfig.model_validate(
            {
                "evaluation_name": "test_agent_success",
                "success_definition_prompt": "sales agent is responding to user apporperately",
            }
        ),
        tool_can_use=[
            ToolUseConfig(
                tool_name="search",
                tool_description="Search for information",
            )
        ],
    )
    # Create configurator with the config directly
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture
def reflexio_instance_profile_only(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create an Reflexio instance with only profile extraction config."""
    config = Config(
        profile_stride_size=_E2E_STRIDE_SIZE,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        llm_config=LLMConfig(should_run_model_name=False),
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a sales agent",
        profile_window_size=_CUSTOMER_SUPPORT_WINDOW_SIZE,
        playbook_window_size=_CUSTOMER_SUPPORT_WINDOW_SIZE,
        user_playbook_extractor_config=None,
        profile_extractor_config=ProfileExtractorConfig.model_validate(
            {
                "extractor_name": "test_profile_extractor",
                "context_prompt": """
Conversation between sales agent and user, extract any information from the interaction if contains any information listed under definition
""",
                "extraction_definition_prompt": _CUSTOMER_SUPPORT_PROFILE_DEFINITION,
                "tagging_definition_prompt": """
choice of ['basic_info', 'conversation_intent']
""",
            }
        ),
    )
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture
def reflexio_instance_lifestyle_profile(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create a Reflexio instance with a profile extractor that captures lifestyle facts.

    Used by contradiction/deduplication tests where the user changes preferences
    (e.g., becomes vegetarian, moves cities). The extractor captures any enduring
    fact about the user's lifestyle, habits, preferences, and location so that
    contradictions between sessions can be detected and resolved by the dedup step.
    """
    config = Config(
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a personal assistant that learns about the user over time",
        profile_stride_size=_E2E_STRIDE_SIZE,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        llm_config=LLMConfig(should_run_model_name=False),
        profile_extractor_config=ProfileExtractorConfig.model_validate(
            {
                "extractor_name": "lifestyle_extractor",
                "context_prompt": """
Extract enduring facts about the user's lifestyle, habits, preferences, and personal context
from the conversation. Focus on things that describe who the user is and how they live.
""",
                "extraction_definition_prompt": """
dietary habits and preferences (e.g., "vegetarian", "loves beef"),
location and living situation (e.g., "lives in Austin"),
hobbies and interests, work style, health conditions
""",
                "tagging_definition_prompt": """
choice of ['diet', 'location', 'hobby', 'work', 'health']
""",
            }
        ),
    )
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture(scope="session")
def contradiction_scenarios() -> dict[str, dict[str, Any]]:
    """
    Load contradiction test scenarios from test_data/contradiction_scenarios.json.

    Each scenario contains a name, description, expected_final_state,
    expected_keywords, batch_1_sanity_terms, should_not_contain substrings,
    and two batches of interactions that represent contradictory user
    preferences (e.g., beef-lover -> vegetarian).

    Returns:
        dict[str, dict[str, Any]]: Mapping from scenario name to the scenario dict.
    """
    scenarios_path = _TEST_DATA_DIR / "contradiction_scenarios.json"
    data = json.loads(scenarios_path.read_text(encoding="utf-8"))
    return {scenario["name"]: scenario for scenario in data["scenarios"]}


def scenario_batch_to_interactions(
    batch: list[dict[str, str]],
) -> list[InteractionData]:
    """
    Convert a JSON scenario batch into a list of InteractionData objects.

    Args:
        batch (list[dict[str, str]]): Sequence of turn dicts with ``content``
            and ``role`` string fields, as stored in
            ``contradiction_scenarios.json``.

    Returns:
        list[InteractionData]: One InteractionData per turn, preserving order.
    """
    return [
        InteractionData(content=turn["content"], role=turn["role"]) for turn in batch
    ]


@pytest.fixture
def reflexio_instance_playbook_only(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create an Reflexio instance with only playbook config."""
    config = Config(
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a sales agent",
        profile_stride_size=_E2E_STRIDE_SIZE,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        llm_config=LLMConfig(should_run_model_name=False),
        user_playbook_extractor_config=PlaybookConfig.model_validate(
            {
                "extractor_name": "test_playbook",
                "extraction_definition_prompt": """
playbook should be something user told you to do differently in the next session. something sales rep did that makes user not satisfied.
playbook content is what agent should do differently in the next session based on the conversation history and be actionable as much as possible.
for example:
if user mentions "I don't like the way you talked to me", summarize conversation history and playbook content should be what is the way agent talk which is not preferred by user.
""",
                "aggregation_config": PlaybookAggregatorConfig(
                    min_cluster_size=3,
                ),
            }
        ),
    )
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture
def reflexio_instance_agent_success_only(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create an Reflexio instance with only agent success config."""
    config = Config(
        profile_stride_size=_E2E_STRIDE_SIZE,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        llm_config=LLMConfig(should_run_model_name=False),
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a sales agent",
        agent_success_config=AgentSuccessConfig.model_validate(
            {
                "evaluation_name": "test_agent_success",
                "success_definition_prompt": "sales agent is responding to user apporperately",
            }
        ),
        tool_can_use=[
            ToolUseConfig(
                tool_name="search",
                tool_description="Search for information",
            )
        ],
    )
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture
def sample_interaction_requests() -> list[InteractionData]:
    """Load interactions from the customer_support YAML scenario (Priya's conversation).

    Returns 16 interactions with profile signals (name, job, location, preferences)
    and playbook corrections (agent mistakes, user-specific instructions) to ensure
    both the stride gate and LLM should_run gate pass for profile and playbook extraction.
    """
    from tests.test_data.scenarios.yaml_loader import build_interactions, load_scenario

    scenario = load_scenario(_SCENARIO_DIR / "customer_support.yaml")
    participants = scenario["participants"]
    priya_conv = scenario["conversations"]["priya"]
    interactions = build_interactions(priya_conv, participants)
    # Automatic extraction will not start until one full window of eligible
    # interactions exists, so a scenario shorter than the window silently
    # extracts nothing and every downstream assertion reads zero. Fail here,
    # where the cause is named, instead of in each test as "0 profiles".
    assert len(interactions) >= _CUSTOMER_SUPPORT_WINDOW_SIZE, (
        f"scenario supplies {len(interactions)} interactions but the fixture "
        f"configures window_size={_CUSTOMER_SUPPORT_WINDOW_SIZE}; the first "
        "window can never close, so no extraction will run"
    )
    return interactions


def save_user_playbooks(reflexio_instance: Reflexio):
    """Load mock playbooks from CSV file."""
    storage = reflexio_instance.request_context.storage
    assert storage is not None
    user_playbooks = []
    csv_path = _TEST_DATA_DIR / "mock_playbooks.csv"

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        user_playbooks.extend(
            UserPlaybook(
                agent_version=row["agent_version"],
                request_id=row["request_id"],
                content=row["content"],
                trigger=row["trigger"],
                playbook_name=row["playbook_name"],
            )
            for row in reader
        )
    storage.save_user_playbooks(user_playbooks)


def _get_playbook_names(instance: Reflexio) -> list[str]:
    """Extract playbook names from the Reflexio instance's config."""
    config = instance.request_context.configurator.get_config()
    if not config:
        return []

    playbook_config = config.user_playbook_extractor_config
    if playbook_config:
        return [SINGLETON_USER_PLAYBOOK_NAME]

    return [SINGLETON_USER_PLAYBOOK_NAME]


def _cleanup_storage(instance: Reflexio):
    """Helper function to cleanup storage for an Reflexio instance."""
    tagging_drained = drain_tagging(timeout_seconds=10.0)
    try:
        storage = instance.request_context.storage
        assert storage is not None
        # Only delete user_playbooks and agent_playbooks created by this instance's config
        for name in _get_playbook_names(instance):
            storage.delete_all_user_playbooks_by_playbook_name(name)
            storage.delete_all_agent_playbooks_by_playbook_name(name)
        storage.delete_all_interactions()
        storage.delete_all_profiles()
        storage.delete_all_agent_success_evaluation_results()
        storage.delete_all_requests()
        storage.delete_all_operation_states()
    except Exception as e:
        print(f"Error during cleanup: {str(e)}")
    assert tagging_drained, (
        "background tagging callbacks did not drain before storage cleanup"
    )


@pytest.fixture
def cleanup_after_test(reflexio_instance):
    """Fixture to clean up test data before and after each test."""
    # Cleanup before test to ensure clean state
    _cleanup_storage(reflexio_instance)
    yield  # This allows the test to run
    # Cleanup after test
    _cleanup_storage(reflexio_instance)


@pytest.fixture
def cleanup_profile_only(reflexio_instance_profile_only):
    """Fixture to clean up test data for profile_only instance."""
    _cleanup_storage(reflexio_instance_profile_only)
    yield
    _cleanup_storage(reflexio_instance_profile_only)


@pytest.fixture
def cleanup_playbook_only(reflexio_instance_playbook_only):
    """Fixture to clean up test data for playbook_only instance."""
    _cleanup_storage(reflexio_instance_playbook_only)
    yield
    _cleanup_storage(reflexio_instance_playbook_only)


@pytest.fixture
def cleanup_lifestyle_profile(reflexio_instance_lifestyle_profile):
    """Fixture to clean up test data for the lifestyle_profile instance."""
    _cleanup_storage(reflexio_instance_lifestyle_profile)
    yield
    _cleanup_storage(reflexio_instance_lifestyle_profile)


@pytest.fixture
def cleanup_agent_success_only(reflexio_instance_agent_success_only):
    """Fixture to clean up test data for agent_success_only instance."""
    _cleanup_storage(reflexio_instance_agent_success_only)
    yield
    _cleanup_storage(reflexio_instance_agent_success_only)


@pytest.fixture
def reflexio_instance_playbook_source_filtering(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create an Reflexio instance with playbook configs using request_sources_enabled filtering."""
    config = Config(
        profile_stride_size=_E2E_STRIDE_SIZE,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        llm_config=LLMConfig(should_run_model_name=False),
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a sales agent",
        # Single playbook extractor, only enabled for the "api" source. The
        # multi-extractor model was retired; one extractor's
        # request_sources_enabled filter is still honored, so this exercises
        # source gating (runs for "api", skipped for everything else).
        user_playbook_extractor_config=PlaybookConfig.model_validate(
            {
                "extractor_name": "filtered_playbook",
                "extraction_definition_prompt": """
playbook should be something user told you to do differently in the next session.
""",
                "request_sources_enabled": ["api"],
            }
        ),
    )
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture
def cleanup_playbook_source_filtering(reflexio_instance_playbook_source_filtering):
    """Fixture to clean up test data for playbook source filtering instance."""
    _cleanup_storage(reflexio_instance_playbook_source_filtering)
    yield
    _cleanup_storage(reflexio_instance_playbook_source_filtering)


@pytest.fixture
def reflexio_instance_manual_profile(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create an Reflexio instance with manual profile generation config.

    This config has:
    - window_size set (required for manual generation)
    - profile_stride_size=0 keeps publishing manual-only
    """
    config = Config(
        profile_stride_size=0,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        llm_config=LLMConfig(should_run_model_name=False),
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a sales agent",
        profile_window_size=10,
        playbook_window_size=10,  # Required for manual generation
        profile_extractor_config=ProfileExtractorConfig.model_validate(
            {
                "context_prompt": """
Conversation between sales agent and user, extract any information from the interaction if contains any information listed under definition
""",
                "extraction_definition_prompt": """
name, age, intent of the conversations
""",
                "tagging_definition_prompt": """
choice of ['basic_info', 'conversation_intent']
""",
            }
        ),
    )
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture
def cleanup_manual_profile(reflexio_instance_manual_profile):
    """Fixture to clean up test data for manual profile instance."""
    _cleanup_storage(reflexio_instance_manual_profile)
    yield
    _cleanup_storage(reflexio_instance_manual_profile)


@pytest.fixture
def reflexio_instance_manual_playbook(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create an Reflexio instance with manual playbook generation config.

    This config has:
    - window_size set (required for manual generation)
    """
    config = Config(
        profile_stride_size=_E2E_STRIDE_SIZE,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        llm_config=LLMConfig(should_run_model_name=False),
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a sales agent",
        profile_window_size=10,
        playbook_window_size=10,  # Required for manual generation
        user_playbook_extractor_config=PlaybookConfig.model_validate(
            {
                "extractor_name": "manual_trigger_playbook",
                "extraction_definition_prompt": """
playbook should be something user told you to do differently in the next session. something sales rep did that makes user not satisfied.
playbook content is what agent should do differently in the next session based on the conversation history and be actionable as much as possible.
""",
            }
        ),
    )
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture
def cleanup_manual_playbook(reflexio_instance_manual_playbook):
    """Fixture to clean up test data for manual playbook instance."""
    _cleanup_storage(reflexio_instance_manual_playbook)
    yield
    _cleanup_storage(reflexio_instance_manual_playbook)


@pytest.fixture
def reflexio_instance_multiple_profile_extractors(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create an Reflexio instance with a single profile extractor.

    The multi-extractor model was retired (extraction is singleton, one profile
    extractor per org). The rerun ``extractor_names`` filter is now a no-op, so
    these tests exercise the single-extractor rerun path: extractions are stored
    under the singleton profile name regardless of the configured extractor_name.
    """
    config = Config(
        profile_stride_size=_E2E_STRIDE_SIZE,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        llm_config=LLMConfig(should_run_model_name=False),
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a sales agent",
        profile_window_size=20,
        playbook_window_size=20,
        profile_extractor_config=ProfileExtractorConfig.model_validate(
            {
                "extractor_name": "extractor_basic_info",
                "context_prompt": "Extract basic information about the user.",
                "extraction_definition_prompt": "name, company, role",
                "tagging_definition_prompt": "choice of ['basic_info']",
            }
        ),
    )
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture
def cleanup_multiple_profile_extractors(
    reflexio_instance_multiple_profile_extractors,
):
    """Fixture to clean up test data for multiple profile extractors instance."""
    _cleanup_storage(reflexio_instance_multiple_profile_extractors)
    yield
    _cleanup_storage(reflexio_instance_multiple_profile_extractors)


@pytest.fixture
def reflexio_instance_multiple_playbook_extractors(
    sqlite_storage_config: StorageConfigSQLite, test_org_id: str
) -> Reflexio:
    """Create an Reflexio instance with a single playbook extractor.

    The multi-extractor model was retired (extraction is singleton, one playbook
    extractor per org). The rerun ``playbook_name`` filter is now a no-op, so
    these tests exercise the single-extractor rerun path: generated playbooks are
    stored under the singleton playbook name regardless of the configured
    extractor_name, and the extractor runs for all sources.
    """
    config = Config(
        profile_stride_size=_E2E_STRIDE_SIZE,
        playbook_stride_size=_E2E_STRIDE_SIZE,
        llm_config=LLMConfig(should_run_model_name=False),
        storage_config=sqlite_storage_config,
        agent_context_prompt="this is a sales agent",
        profile_window_size=20,
        playbook_window_size=20,
        user_playbook_extractor_config=PlaybookConfig.model_validate(
            {
                "extractor_name": "general_playbook",
                "extraction_definition_prompt": "Extract general playbook from all sources.",
                "request_sources_enabled": None,  # All sources
            }
        ),
    )
    configurator = DefaultConfigurator(org_id=test_org_id, config=config)
    return Reflexio(org_id=test_org_id, configurator=configurator)


@pytest.fixture
def cleanup_multiple_playbook_extractors(
    reflexio_instance_multiple_playbook_extractors,
):
    """Fixture to clean up test data for multiple playbook extractors instance."""
    _cleanup_storage(reflexio_instance_multiple_playbook_extractors)
    yield
    _cleanup_storage(reflexio_instance_multiple_playbook_extractors)
