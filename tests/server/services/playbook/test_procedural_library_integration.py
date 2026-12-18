"""The bounded live-library name lookup against real SQLite storage."""

import json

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


def _edited(name: str) -> str:
    # An editor may reformat the manifest; the incumbent reader still accepts it.
    content = _bundle(name)
    header, body = content.split(" -->\n", 1)
    manifest = json.loads(header[len(codec.PREFIX) :])
    edited = json.dumps({"pages": manifest["pages"], "name": manifest["name"]})
    return codec.PREFIX + edited + " -->\n" + body


def test_live_name_holders_reads_exact_current_names_in_scope(tmp_path) -> None:
    storage = SQLiteStorage(org_id="lib-org", db_path=str(tmp_path / "t.db"))
    storage.migrate()
    first, second = _row(_bundle("deploy-service")), _row(_edited("deploy-service"))
    assert codec.read_existing(second.content) is not None
    header = codec.PREFIX + '{"name":"deploy-service",'
    rows = [
        first,
        second,
        _row(_bundle("deploy-service-v2")),
        # Newer rows that quote the name without holding it must not hide the
        # older real holders from a bounded read.
        _row("plain", trigger=header),
        _row(
            codec.encode(
                Document(
                    name="docs-guide",
                    pages=[Page(path="SKILL.md", content=f"Quote {header} here.")],
                )
            )
        ),
        # A malformed stored bundle is unreadable, not a holder or a failure.
        _row(
            codec.PREFIX
            + '{"name":"docs-guide","pages":[{"path":"SKILL.md","chars":3}]} -->\n'
            + '\nno marker "deploy-service"'
        ),
        _row(_bundle("deploy-service"), status=Status.ARCHIVED),
        _row(_bundle("deploy-service"), user_id="u2"),
        _row(_bundle("deploy-service"), agent_version="v2"),
    ]
    storage.save_user_playbooks(rows, skip_embedding=True)
    ids = {first.user_playbook_id, second.user_playbook_id}
    assert None not in ids

    def lookup(retrieved: set) -> dict[str, list[int]]:
        return live_name_holders(
            storage,
            user_id="u1",
            agent_version="v1",
            names=["deploy-service", "release-notes"],
            retrieved=retrieved,
        )

    # Every holder is retrieved: the read runs to exhaustion and finds both.
    found = lookup(ids)
    assert sorted(found["deploy-service"]) == sorted(ids)
    assert found["release-notes"] == []
    # Nothing retrieved: one-row pages pass the quoting rows to a real holder.
    assert lookup(set())["deploy-service"] == [second.user_playbook_id]
    # Only the newer holder retrieved: the older, edited-header one is found.
    assert lookup({second.user_playbook_id})["deploy-service"] == sorted(
        ids, reverse=True
    )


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
