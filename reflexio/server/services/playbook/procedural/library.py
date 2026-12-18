"""Bounded lookup of proposed procedure names across the owner's live library.

Retrieval gives the model only a top-k of the library, so a proposed name can
match a playbook the model never saw. These reads answer, per proposed name,
which live playbooks of the same user and agent version already hold it.
"""

import json
from collections.abc import Callable

from reflexio.server.services.storage.storage_base import BaseStorage

from . import codec
from .compilation import LiveHolders


def live_name_holders(
    storage: BaseStorage,
    *,
    user_id: str,
    agent_version: str,
    names: list[str],
    retrieved_count: int,
) -> dict[str, list[int]]:
    """Return the IDs of current playbooks whose bundle name equals each name.

    A bundle's content starts with its canonical header, so the prefix through
    ``{"name":"<slug>",`` occurs in every row holding that name, and the decoded
    identity rules out rows that merely quote it. At most the retrieved
    incumbents can hold a name without being a conflict, so ``retrieved_count +
    1`` rows show an unretrieved holder unless other rows quote the exact header.
    """
    holders: dict[str, list[int]] = {}
    for name in dict.fromkeys(names):
        rows = storage.get_user_playbooks(
            limit=retrieved_count + 1,
            user_id=user_id,
            agent_version=agent_version,
            status_filter=[None],
            query=codec.PREFIX
            + json.dumps({"name": name}, separators=(",", ":"))[:-1]
            + ",",
        )
        holders[name] = [
            row.user_playbook_id
            for row in rows
            if row.user_playbook_id is not None
            and (document := codec.read_existing(row.content)) is not None
            and codec.identity(document) == name
        ]
    return holders


def cached_holders(
    read: Callable[[], dict[str, list[int]]],
    write: Callable[[dict[str, list[int]]], None],
    fetch: Callable[[list[str]], dict[str, list[int]]],
) -> LiveHolders:
    """Answer each name once per execution and retain the answer.

    A saved stage is validated again when it is replayed. Retaining the first
    answer keeps that replay deterministic instead of re-reading a library
    that may have changed since.
    """

    def lookup(names: list[str]) -> dict[str, list[int]]:
        cache = read()
        missing = [name for name in dict.fromkeys(names) if name not in cache]
        if missing:
            cache = {**cache, **fetch(missing)}
            write(cache)
        return {name: cache[name] for name in names}

    return lookup
