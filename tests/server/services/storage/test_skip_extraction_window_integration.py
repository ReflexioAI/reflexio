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


def test_skipped_inputs_stay_out_of_overlap_after_a_short_window(storage):
    def next_window():
        user, token = storage.claim_extraction("overlap-test", 300)
        window = storage.prepare_extraction(user, token)
        assert window is not None
        return window, token

    publish(storage, 4, request_id="first", width=4, stride=2)
    skipped, token = next_window()
    storage.skip_extraction_window(skipped, token, "input_budget_exceeded", "E@x.py:1")
    storage.release_user_extraction("u", token)
    publish(storage, 1, request_id="short", width=4, stride=2, force=True)
    short, token = next_window()
    assert [m["request_id"] for m in short.manifest] == ["short"]
    with storage.commit_scope():
        storage.complete_extraction(short, token, {})
        storage.ack_extraction_effects(short.window_id)
    publish(storage, 2, request_id="later", width=4, stride=2)
    later, _ = next_window()
    assert all(m["seq"] > skipped.end_seq for m in later.manifest)
    assert [m["request_id"] for m in later.manifest] == ["short", "later", "later"]


def test_a_nested_skip_reason_in_pending_effects_is_not_a_skip(storage):
    publish(storage, 2, request_id="plan", width=2, stride=1)
    user, token = storage.claim_extraction("nested-test", 300)
    window = storage.prepare_extraction(user, token)
    assert window is not None
    with storage.commit_scope():
        storage.complete_extraction(
            window,
            token,
            {"plan": [{"custom_features": {"skip_reason": "user text"}}]},
        )
    assert storage.extraction_status("u", "plan") == {
        "status": "done",
        "reason": "covered",
    }


def test_an_unowned_legacy_window_is_not_skipped(storage):
    """Its org_id is immutable and history accepts only ACK/retire shapes."""
    publish(storage, 2, request_id="legacy", width=2, stride=1)
    user, token = storage.claim_extraction("legacy-test", 300)
    window = storage.prepare_extraction(user, token)
    assert window is not None
    storage.conn.execute("DROP TRIGGER publication_window_scope_guard")
    storage.conn.execute(
        "UPDATE extraction_windows SET org_id=NULL WHERE window_id=?",
        (window.window_id,),
    )
    storage.conn.commit()
    before = storage.conn.execute(
        "SELECT completed_seq,window_id,attempts FROM extraction_cursors"
    ).fetchall()
    assert not storage.skip_extraction_window(
        window, token, "input_budget_exceeded", "E@x.py:1"
    )
    row = storage.conn.execute(
        "SELECT completed,effects FROM extraction_windows WHERE window_id=?",
        (window.window_id,),
    ).fetchone()
    assert row["completed"] == 0 and row["effects"] is None
    after = storage.conn.execute(
        "SELECT completed_seq,window_id,attempts FROM extraction_cursors"
    ).fetchall()
    assert [tuple(r) for r in after] == [tuple(r) for r in before]


def test_erasing_the_skipped_part_of_a_request_clears_the_skip(storage):
    publish(storage, 4, request_id="split", width=2, stride=2)
    user, token = storage.claim_extraction("split-test", 300)
    first = storage.prepare_extraction(user, token)
    assert first is not None
    storage.skip_extraction_window(first, token, "input_budget_exceeded", "E@x.py:1")
    storage.release_user_extraction(user, token)
    user, token = storage.claim_extraction("split-test", 300)
    second = storage.prepare_extraction(user, token)
    assert second is not None and second.predecessor == first.end_seq
    with storage.commit_scope():
        storage.complete_extraction(second, token, {})
        storage.ack_extraction_effects(second.window_id)
    assert storage.extraction_status("u", "split") == {
        "status": "skipped",
        "reason": "input_budget_exceeded",
    }
    storage.conn.execute(
        "DELETE FROM interactions WHERE user_id='u' AND ingestion_seq<=?",
        (first.end_seq,),
    )
    storage.conn.commit()
    assert storage.extraction_status("u", "split") == {
        "status": "done",
        "reason": "covered",
    }
