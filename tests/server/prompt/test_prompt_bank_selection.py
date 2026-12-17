"""PromptManager against real prompt-bank files: selection, identity, rendering."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from reflexio.server.prompt.prompt_manager import PromptManager, _parse_frontmatter


def _write(
    bank: Path,
    prompt_id: str,
    version: str,
    body: str,
    *,
    active: bool = True,
    variables: tuple[str, ...] = (),
) -> Path:
    directory = bank / prompt_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"v{version}.prompt.md"
    listed = ", ".join(variables)
    path.write_text(
        f"---\nactive: {str(active).lower()}\ndescription: test\n"
        f"variables: [{listed}]\n---\n{body}",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def bank(tmp_path) -> Path:
    path = tmp_path / "bank"
    path.mkdir()
    return path


# --- frontmatter -------------------------------------------------------------


def test_frontmatter_parses_scalars_lists_and_block_lists():
    meta, body = _parse_frontmatter(
        "---\n"
        "active: TRUE\n"
        "draft: false\n"
        "description: 'Quoted text'\n"
        "changelog: null\n"
        "owner:\n"
        "inline: [a, 'b', , \"c\"]\n"
        "single: - only\n"
        "no colon here\n"
        ": orphan value\n"
        "variables:\n"
        "  - first\n"
        "  - 'second'\n"
        "---\n"
        "Body {first}\n"
    )

    assert meta == {
        "active": True,
        "draft": False,
        "description": "Quoted text",
        "changelog": None,
        "owner": None,
        "inline": ["a", "b", "c"],
        "single": ["only"],
        "variables": ["first", "second"],
    }
    assert body == "Body {first}\n"


@pytest.mark.parametrize("raw", ["no frontmatter", "---\nactive: true\nbody"])
def test_missing_frontmatter_is_rejected(raw):
    with pytest.raises(ValueError, match="frontmatter"):
        _parse_frontmatter(raw)


# --- version selection ---------------------------------------------------------


def test_latest_active_version_is_chosen_by_numeric_semver(bank):
    _write(bank, "greet", "1.9.0", "nine")
    _write(bank, "greet", "1.10.0", "ten")
    _write(bank, "greet", "2.0.0", "draft", active=False)
    (bank / "greet" / "v3.0.0.prompt.md").write_text("not frontmatter")

    manager = PromptManager(bank)

    assert manager.get_active_version("greet") == "1.10.0"
    assert manager.render_prompt("greet", {}) == "ten"
    assert manager.list_versions("greet") == ["1.10.0", "1.9.0", "2.0.0", "3.0.0"]


def test_unparseable_version_names_still_resolve(bank):
    _write(bank, "odd", "beta", "beta body")

    assert PromptManager(bank).get_active_version("odd") == "beta"


def test_override_selects_an_inactive_version(bank):
    _write(bank, "greet", "1.0.0", "one")
    _write(bank, "greet", "2.0.0", "two", active=False)

    manager = PromptManager(bank, version_override={"greet": "2.0.0"})

    assert manager.get_active_version("greet") == "2.0.0"
    assert manager.render_prompt("greet", {}) == "two"


def test_prompt_without_an_active_version_is_not_found(bank, caplog):
    _write(bank, "dormant", "1.0.0", "x", active=False)
    manager = PromptManager(bank)

    with pytest.raises(ValueError, match="dormant not found"):
        manager.render_prompt("dormant", {})
    with pytest.raises(ValueError, match="no active version"):
        manager.get_prompt_template_identity("dormant")
    assert manager.get_active_version("missing") is None
    assert "No active version" in caplog.text


def test_malformed_selected_version_is_logged_and_not_rendered(bank, caplog):
    _write(bank, "broken", "1.0.0", "ok")
    (bank / "broken" / "v2.0.0.prompt.md").write_text("no frontmatter")
    manager = PromptManager(bank, version_override={"broken": "2.0.0"})

    with pytest.raises(ValueError, match="broken not found"):
        manager.render_prompt("broken", {})
    assert "Error parsing frontmatter" in caplog.text


# --- banks ---------------------------------------------------------------------


def test_extra_banks_add_prompts_and_missing_banks_are_skipped(bank, tmp_path, caplog):
    extra = tmp_path / "extra"
    _write(bank, "base", "1.0.0", "base")
    _write(extra, "plugin", "1.0.0", "plugin")
    (bank / "empty-dir").mkdir()

    manager = PromptManager(bank, extra_prompt_bank_paths=[extra, tmp_path / "missing"])

    assert sorted(manager.get_all_prompt_ids()) == ["base", "plugin"]
    assert manager.render_prompt("plugin", {}) == "plugin"
    assert "Prompt bank path does not exist" in caplog.text


def test_a_prompt_id_in_two_banks_is_rejected(bank, tmp_path):
    extra = tmp_path / "extra"
    _write(bank, "shared", "1.0.0", "a")
    _write(extra, "shared", "1.0.0", "b")

    with pytest.raises(ValueError, match="Duplicate prompt_id found.*shared"):
        PromptManager(bank, extra_prompt_bank_paths=[extra])


# --- frozen identity -----------------------------------------------------------


def test_identity_hashes_the_unrendered_template(bank):
    _write(bank, "greet", "1.0.0", "Hello {name}", variables=("name",))
    manager = PromptManager(bank)

    identity = manager.get_prompt_template_identity("greet")

    assert identity == {
        "active_version": "1.0.0",
        "prompt_id": "greet",
        "template_content_digest": sha256(b"Hello {name}").hexdigest(),
    }
    assert (
        manager.render_prompt_from_identity("greet", {"name": "Ada"}, identity)
        == "Hello Ada"
    )


def test_identity_keeps_rendering_the_frozen_version_after_activation(bank):
    _write(bank, "greet", "1.0.0", "Hello {name}", variables=("name",))
    manager = PromptManager(bank)
    identity = manager.get_prompt_template_identity("greet")
    _write(bank, "greet", "2.0.0", "Hi {name}", variables=("name",))

    assert PromptManager(bank).render_prompt("greet", {"name": "Ada"}) == "Hi Ada"
    assert (
        PromptManager(bank).render_prompt_from_identity(
            "greet", {"name": "Ada"}, identity
        )
        == "Hello Ada"
    )


@pytest.mark.parametrize(
    ("identity", "message"),
    [
        ({"prompt_id": "other"}, "does not match"),
        ({"prompt_id": "greet", "active_version": "1.0.0"}, "incomplete"),
        (
            {
                "prompt_id": "greet",
                "active_version": "9.9.9",
                "template_content_digest": "0" * 64,
            },
            "v9.9.9 not found",
        ),
        (
            {
                "prompt_id": "greet",
                "active_version": "1.0.0",
                "template_content_digest": "0" * 64,
            },
            "drifted",
        ),
    ],
)
def test_frozen_identity_refuses_mismatch_gaps_and_drift(bank, identity, message):
    _write(bank, "greet", "1.0.0", "Hello")

    with pytest.raises(ValueError, match=message):
        PromptManager(bank).render_prompt_from_identity("greet", {}, identity)


# --- rendering errors ----------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "declared", "variables", "message"),
    [
        ("Hi {name}", ("name",), {}, "Missing required variables"),
        ("Hi {undeclared}", (), {}, "Missing required variable 'undeclared'"),
        ("Hi {0}", (), {}, "Error rendering prompt"),
    ],
)
def test_render_errors_name_the_prompt(bank, body, declared, variables, message):
    _write(bank, "greet", "1.0.0", body, variables=declared)

    with pytest.raises(ValueError, match=message) as raised:
        PromptManager(bank).render_prompt("greet", variables)
    assert "greet" in str(raised.value)
