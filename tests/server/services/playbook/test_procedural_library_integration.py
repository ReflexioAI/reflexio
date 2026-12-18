"""The bounded live-library name lookup against real SQLite storage."""

from reflexio.models.api_schema.service_schemas import Status, UserPlaybook
from reflexio.server.services.playbook.procedural import codec
from reflexio.server.services.playbook.procedural.library import (
    cached_holders,
    live_name_holders,
)
from reflexio.server.services.playbook.procedural.models import Document, Page
from reflexio.server.services.storage.sqlite_storage import SQLiteStorage


def _bundle(name: str) -> str:
    return codec.encode(
        Document(name=name, pages=[Page(path="SKILL.md", content="Deploy.")])
    )


def _row(content: str, **updates) -> UserPlaybook:
    values = {
        "user_id": "u1",
        "agent_version": "v1",
        "request_id": "r1",
        "content": content,
        "trigger": "Deploying",
    }
    return UserPlaybook(**{**values, **updates})


def test_live_name_holders_reads_exact_current_names_in_scope(tmp_path) -> None:
    storage = SQLiteStorage(org_id="lib-org", db_path=str(tmp_path / "t.db"))
    storage.migrate()
    first, second = _row(_bundle("deploy-service")), _row(_bundle("deploy-service"))
    header = codec.PREFIX + '{"name":"deploy-service",'
    rows = [
        # Quote the exact header without holding the name. Saved first, so the
        # newest-first bounded read still reaches both real holders.
        _row("plain", trigger=header),
        _row(
            codec.encode(
                Document(
                    name="docs-guide",
                    pages=[Page(path="SKILL.md", content=f"Quote {header} here.")],
                )
            )
        ),
        first,
        second,
        _row(_bundle("deploy-service-v2")),
        _row(_bundle("deploy-service"), status=Status.ARCHIVED),
        _row(_bundle("deploy-service"), user_id="u2"),
        _row(_bundle("deploy-service"), agent_version="v2"),
    ]
    storage.save_user_playbooks(rows, skip_embedding=True)
    holders = sorted([first.user_playbook_id, second.user_playbook_id])
    for retrieved_count in (5, 1):
        found = live_name_holders(
            storage,
            user_id="u1",
            agent_version="v1",
            names=["deploy-service", "release-notes"],
            retrieved_count=retrieved_count,
        )
        assert sorted(found["deploy-service"]) == holders
        assert found["release-notes"] == []


def test_cached_holders_answers_each_name_once_and_replays_the_answer() -> None:
    saved: dict[str, list[int]] = {}
    fetched: list[list[str]] = []

    def fetch(names: list[str]) -> dict[str, list[int]]:
        fetched.append(names)
        return {name: [7] for name in names}

    def write(value: dict[str, list[int]]) -> None:
        saved.clear()
        saved.update(value)

    lookup = cached_holders(lambda: dict(saved), write, fetch)
    assert lookup(["a", "b"]) == {"a": [7], "b": [7]}
    assert lookup(["b"]) == {"b": [7]}
    assert fetched == [["a", "b"]] and saved == {"a": [7], "b": [7]}
