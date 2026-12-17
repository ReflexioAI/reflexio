"""Auth credential commands and the search/context shortcuts, via the real app."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.cli.test_output_rendering import _agent_playbook, _profile, _user_playbook


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / "home" / ".reflexio" / ".env"
    monkeypatch.setattr("reflexio.cli.commands.auth.get_env_path", lambda: path)
    return path


# --- auth -------------------------------------------------------------------


def test_login_without_values_saves_nothing(runner, app, env_file):
    result = runner.invoke(app, ["auth", "login"])

    assert result.exit_code == 0, result.output
    assert "Nothing saved" in result.output
    assert not env_file.exists()


def test_login_writes_url_and_key_to_the_env_file(runner, app, env_file):
    result = runner.invoke(
        app,
        [
            "auth",
            "login",
            "--server-url",
            "https://reflexio.example",
            "--api-key",
            "rk-synthetic",
        ],
    )

    assert result.exit_code == 0, result.output
    assert f"Credentials saved to {env_file}" in result.output
    text = env_file.read_text()
    assert "REFLEXIO_URL" in text and "https://reflexio.example" in text
    assert "REFLEXIO_API_KEY" in text and "rk-synthetic" in text


def test_login_json_reports_the_env_path_and_saves_only_given_values(
    runner, app, env_file
):
    result = runner.invoke(app, ["--json", "auth", "login", "--api-key", "rk-only"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["data"] == {"env_path": str(env_file)}
    text = env_file.read_text()
    assert "rk-only" in text
    assert "REFLEXIO_URL" not in text


def test_status_masks_the_api_key(runner, app, env_file, monkeypatch):
    monkeypatch.setenv("REFLEXIO_API_KEY", "rk-0123456789abcdef-secret")
    monkeypatch.setenv("REFLEXIO_URL", "https://reflexio.example")

    result = runner.invoke(app, ["auth", "status"])

    assert result.exit_code == 0, result.output
    assert "https://reflexio.example" in result.output
    assert "rk-0123456789abcdef-secret" not in result.output


@pytest.mark.parametrize("json_mode", [False, True])
def test_logout_removes_the_env_file(runner, app, env_file, json_mode):
    env_file.parent.mkdir(parents=True)
    env_file.write_text("REFLEXIO_API_KEY=rk-synthetic\n")

    result = runner.invoke(app, [*(["--json"] if json_mode else []), "auth", "logout"])

    assert result.exit_code == 0, result.output
    assert not env_file.exists()
    if json_mode:
        assert json.loads(result.output)["data"] == {"message": "Logged out"}
    else:
        assert "Logged out" in result.output


def test_logout_without_an_env_file_still_succeeds(runner, app, env_file):
    result = runner.invoke(app, ["auth", "logout"])

    assert result.exit_code == 0, result.output
    assert not env_file.exists()


# --- search (human output) --------------------------------------------------


def test_search_human_output_renders_context_and_counts(runner, app, mock_client):
    mock_client.search.return_value = SimpleNamespace(
        profiles=[_profile(content="Prefers metric units")],
        agent_playbooks=[_agent_playbook(content="Cite sources")],
        user_playbooks=[_user_playbook(content="Ask before deploying")],
    )

    result = runner.invoke(
        app, ["search", "units", "--user-id", "u1", "--tag", "a", "--tag", "b"]
    )

    assert result.exit_code == 0, result.output
    assert "Prefers metric units" in result.output
    assert "Cite sources" in result.output
    assert "Ask before deploying" in result.output
    assert "Found 1 profiles, 1 agent playbooks, 1 user playbooks (3 total)" in (
        result.output
    )
    kwargs = mock_client.search.call_args.kwargs
    assert kwargs["user_id"] == "u1"
    assert kwargs["tags"] == ["a", "b"]


def test_search_with_no_results_prints_only_the_count(runner, app, mock_client):
    mock_client.search.return_value = SimpleNamespace(
        profiles=[], agent_playbooks=[], user_playbooks=[]
    )

    result = runner.invoke(app, ["search", "nothing"])

    assert result.exit_code == 0, result.output
    assert "Found 0 profiles, 0 agent playbooks, 0 user playbooks (0 total)" in (
        result.output
    )
    assert "User Preferences" not in result.output


# --- context ----------------------------------------------------------------


def _context_responses(mock_client, *, profiles_ok=True, playbooks_ok=True):
    mock_client.search_user_profiles.return_value = SimpleNamespace(
        success=profiles_ok, user_profiles=[_profile(content="Prefers metric units")]
    )
    mock_client.search_user_playbooks.return_value = SimpleNamespace(
        success=playbooks_ok,
        user_playbooks=[_user_playbook(content="Ask before deploying")],
    )


@pytest.mark.parametrize(
    "args",
    [
        ["context", "--agent-version", "v1"],
        ["context", "--user-id", "u1"],
    ],
)
def test_context_requires_explicit_user_and_agent_version(
    runner, app, mock_client, monkeypatch, args
):
    monkeypatch.delenv("REFLEXIO_USER_ID", raising=False)
    monkeypatch.delenv("REFLEXIO_AGENT_VERSION", raising=False)

    result = runner.invoke(app, args)

    assert result.exit_code != 0
    mock_client.search_user_profiles.assert_not_called()
    mock_client.search_user_playbooks.assert_not_called()


def test_context_scopes_profiles_to_user_and_playbooks_to_agent_version(
    runner, app, mock_client
):
    _context_responses(mock_client)

    result = runner.invoke(
        app,
        ["context", "--user-id", "u1", "--agent-version", "v7", "--query", "units"],
    )

    assert result.exit_code == 0, result.output
    mock_client.search_user_profiles.assert_called_once_with(
        user_id="u1", query="units", top_k=5
    )
    mock_client.search_user_playbooks.assert_called_once_with(
        query="units", agent_version="v7", top_k=5
    )
    assert "Prefers metric units" in result.output
    assert "Ask before deploying" in result.output
    assert "Found 1 profiles, 1 playbooks" in result.output


def test_context_json_omits_results_from_failed_searches(runner, app, mock_client):
    _context_responses(mock_client, profiles_ok=False)

    result = runner.invoke(
        app, ["--json", "context", "--user-id", "u1", "--agent-version", "v7"]
    )

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)["data"]
    assert data["profiles"] == []
    assert [p["content"] for p in data["playbooks"]] == ["Ask before deploying"]
    assert mock_client.search_user_profiles.call_args.kwargs["query"] == (
        "general preferences"
    )


def test_context_with_nothing_found_prints_only_the_count(runner, app, mock_client):
    _context_responses(mock_client, profiles_ok=False, playbooks_ok=False)

    result = runner.invoke(app, ["context", "--user-id", "u1", "--agent-version", "v7"])

    assert result.exit_code == 0, result.output
    assert "Found 0 profiles, 0 playbooks" in result.output
    assert "Prefers metric units" not in result.output
