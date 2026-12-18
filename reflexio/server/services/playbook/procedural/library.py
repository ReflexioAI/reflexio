"""Bounded lookup of proposed procedure names across the owner's live library.

Retrieval gives the model only a top-k of the library, so a proposed name can
match a playbook the model never saw. These reads answer, per proposed name,
which live playbooks of the same user and agent version already hold it.
"""

import json
from collections.abc import Callable

from reflexio.server.llm._litellm_types import ExtractionInputIntegrityError
from reflexio.server.services.storage.storage_base import BaseStorage

from . import codec
from .compilation import LiveHolders
from .models import ContractError

# Keyset cursor above every real ID, so every page has the same order.
_FIRST_CURSOR = 2**63 - 1


def live_name_holders(
    storage: BaseStorage,
    *,
    user_id: str,
    agent_version: str,
    names: list[str],
    retrieved: set[int],
) -> dict[str, list[int]]:
    """Return current playbooks holding each name, through the first unretrieved one.

    A slug needs no JSON escaping, so every manifest holding it, compact or
    edited, contains ``"<slug>"``; the decoded identity rules out rows that
    merely mention it. Pages of ``len(retrieved) + 1`` rows are read newest ID
    first until a holder outside ``retrieved`` appears or matches run out.
    """
    holders: dict[str, list[int]] = {}
    for name in dict.fromkeys(names):
        found: list[int] = []
        cursor = _FIRST_CURSOR
        while not set(found) - retrieved:
            rows = storage.get_user_playbooks(
                limit=len(retrieved) + 1,
                user_id=user_id,
                agent_version=agent_version,
                status_filter=[None],
                query=json.dumps(name),
                max_user_playbook_id=cursor,
            )
            ids = [row.user_playbook_id for row in rows]
            if not ids:
                break
            if any(i is None or i > cursor for i in ids):
                # A repeated page is a partial read, not an answer.
                raise ExtractionInputIntegrityError(
                    "Procedure name lookup page did not advance"
                )
            found += [
                row.user_playbook_id
                for row in rows
                if row.user_playbook_id is not None and _identity(row.content) == name
            ]
            cursor = min(i for i in ids if i is not None) - 1
        holders[name] = found
    return holders


def _identity(content: str) -> str | None:
    # A stored row that cannot be read is not the model's error: an unrelated
    # malformed bundle that mentions the slug must not fail a valid create.
    try:
        document = codec.read_existing(content)
    except ContractError:
        return None
    return codec.identity(document) if document is not None else None


def cached_holders(
    read: Callable[[], dict[str, list[int]]],
    write: Callable[[dict[str, list[int]]], None],
    fetch: Callable[[list[str]], dict[str, list[int]]],
) -> LiveHolders:
    """Answer each name once per execution and retain the answer.

    A saved stage is validated again when it is replayed. Retaining the first
    answer keeps that replay deterministic instead of re-reading a library
    that may have changed since.

    Prevention is therefore as of the first answer: a same-named row another
    writer saves after it can still yield a duplicate. That is not rechecked
    at publication, where the only reaction would be to fail an already
    reviewed window, while ``compile_changes`` tolerates existing duplicates.
    """

    def lookup(names: list[str]) -> dict[str, list[int]]:
        cache = read()
        missing = [name for name in dict.fromkeys(names) if name not in cache]
        if missing:
            cache = {**cache, **fetch(missing)}
            write(cache)
        return {name: cache[name] for name in names}

    return lookup
