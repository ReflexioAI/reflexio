"""Skipped-window storage invariants, on every locally testable backend."""

import pytest

from reflexio.server.services.storage.storage_base._extraction_stream import (
    PROVIDER_WAIT_PREFIX,
)
from tests.server.services.storage.test_storage_contract_extraction_stream import (
    publish,
)

pytestmark = pytest.mark.integration


def test_the_next_window_gets_no_overlap_from_a_skipped_window(storage):
    """Stride < window: the skipped window's tail is not the next one's context."""

    def next_window():
        user, token = storage.claim_extraction("overlap-test", 300)
        window = storage.prepare_extraction(user, token)
        assert window is not None
        return window, token

    publish(storage, 4, request_id="first", width=4, stride=2)
    window, token = next_window()
    storage.skip_extraction_window(window, token, "input_budget_exceeded", "E@x.py:1")
    storage.release_user_extraction("u", token)
    publish(storage, 2, request_id="second", width=4, stride=2)
    after, token = next_window()
    assert after.predecessor == window.end_seq
    assert [m["request_id"] for m in after.manifest] == ["second", "second"]
    assert all(m["seq"] > window.end_seq for m in after.manifest)
    # An ordinary completion keeps the overlap context, as before.
    with storage.commit_scope():
        storage.complete_extraction(after, token, {})
        storage.ack_extraction_effects(after.window_id)
    publish(storage, 2, request_id="third", width=4, stride=2)
    third, _ = next_window()
    assert [m["request_id"] for m in third.manifest] == [
        "second",
        "second",
        "third",
        "third",
    ]


def test_skip_keeps_the_backlog_age_of_a_sibling_waiting_on_a_provider(storage):
    publish(storage, 2, request_id="r", width=2, stride=1, playbook=True)
    user, token = storage.claim_extraction("sibling-test", 300)
    window = storage.prepare_extraction(user, token)
    assert window is not None
    storage.conn.execute(
        "UPDATE extraction_cursors SET attempts=0,last_error=? WHERE kind!=?",
        (f"{PROVIDER_WAIT_PREFIX}E@x.py:1", window.kind),
    )
    storage.conn.execute("UPDATE learning_work SET pending_since=5")
    storage.conn.commit()
    storage.skip_extraction_window(window, token, "input_budget_exceeded", "E@x.py:1")
    row = storage.conn.execute("SELECT pending_since FROM learning_work").fetchone()
    assert row["pending_since"] == 5
