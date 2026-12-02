"""A profile chunk child writes its profiles in bounded batches under its own cap.

Production shape (org 133, 2026-11-27): one session supported more profiles than
fit in one 8,192-token reply. Every reply was cut off, the unchanged request was
resent, and each resend spent one of the child's eight steps until the window
was held as ``input_budget_exceeded``. These tests drive the real publish ->
durable worker -> SQLite path with a model stub that is cut off at its output
cap whenever it is asked for more profiles than fit.
"""

import json
import re
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

from reflexio.server.llm.litellm_client import LiteLLMClient
from reflexio.server.services.extraction import profile_write_batches
from reflexio.server.services.extraction.overflow_coordinator import (
    MAX_TRUNCATED_REQUEST_DISPATCHES,
)
from reflexio.server.services.extraction.profile_write_batches import (
    PROFILE_WRITE_BATCH_SIZE,
    PROFILE_WRITE_MAX_TOKENS,
)
from tests.server.services.test_durable_window_pipeline import payload
from tests.server.services.test_durable_window_pipeline import pipeline as pipeline
from tests.server.services.test_overflow_output_truncation_integration import (
    _extraction_request,
    _select_minimax_m3,
    _thinking_disabled,
)
from tests.server.services.test_overflow_policy_revalidation import _make_due

# The payload's ten User turns each support one distinct profile.
_POOL = [
    {
        "content": f"The user wants answers at detail level {i}.",
        "explicit_storage_deadline": None,
        "source_span": f"I prefer concise answers with details {i}",
        "notes": "Stated directly by the user. " * 40,
    }
    for i in range(10)
]
# Replies of more profiles than this are cut off at the request's output cap.
_FITS = 4
_SIZE = re.compile(r"Return at most (\d+) profiles")


def _response(content: str, finish_reason: str, completion_tokens: int):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=None, refusal=None),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=completion_tokens,
            total_tokens=100 + completion_tokens,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        model="minimax/MiniMax-M3",
        _hidden_params={"custom_llm_provider": "minimax"},
    )


def _requested_size(params) -> int | None:
    sizes = [
        int(match)
        for message in params["messages"]
        for match in _SIZE.findall(str(message.get("content", "")))
    ]
    return sizes[-1] if sizes else None


def _model(params, _hard_timeout):
    """Answer like a model whose reply is cut off when it holds too many profiles."""
    if not _extraction_request(params):
        ids = sorted(
            set(re.findall(r"NEW-\d+", json.dumps(params["messages"], default=str)))
        )
        body = {"duplicate_groups": [], "unique_ids": ids, "deletions": []}
        return _response(json.dumps(body), "stop", 20)
    size = _requested_size(params)
    last = str(params["messages"][-1].get("content", ""))
    remaining = [profile for profile in _POOL if profile["content"] not in last]
    if size is None:
        # Unbatched request: the whole answer at once.
        size = len(remaining)
    batch = remaining[:size]
    if len(batch) > _FITS:
        cap = params.get("max_tokens") or 8192
        return _response('{"profiles": [{"content": "The user', "length", cap)
    return _response(json.dumps({"profiles": batch}), "stop", 600 * len(batch))


def _run(pipeline, monkeypatch, respond, *, turns=8):
    # MiniMax carries the 8,192-token provider default this step replaces.
    _select_minimax_m3(pipeline, monkeypatch)
    engine, worker, client = pipeline
    storage = engine.get_storage()
    monkeypatch.setenv("MOCK_LLM_RESPONSE", "false")
    monkeypatch.setenv(
        "REFLEXIO_LLM_CONTEXT_LIMITS_JSON",
        '{"minimax/MiniMax-M3":1000000,"gpt-4o":65536}',
    )
    monkeypatch.setattr(
        "reflexio.server.llm.input_budget.litellm.token_counter", lambda **_: 100
    )
    dispatch = Mock(side_effect=respond)
    monkeypatch.setattr(LiteLLMClient, "_completion_with_hard_timeout", dispatch)
    assert client.post(
        "/api/publish_interaction", json=payload("batched", force=True)
    ).json()["success"]
    worker.drain_org(storage.org_id, 1, 300)
    for _ in range(turns):
        _make_due(storage)
        worker.drain_org(storage.org_id, 1, 300)
    with storage._stream_sql(read_only=True) as db:
        window_id = db.query(
            "SELECT window_id FROM extraction_cursors WHERE user_id='u' AND kind='profile'"
        )[0]["window_id"]
    return storage, window_id, dispatch


def _extraction_params(dispatch) -> list[dict]:
    return [
        call.args[0]
        for call in dispatch.call_args_list
        if _extraction_request(call.args[0])
    ]


def _identity(params) -> str:
    return json.dumps(
        [params.get("model"), params.get("messages"), params.get("max_tokens")],
        sort_keys=True,
        default=str,
    )


def _is_repair(params) -> bool:
    """The client's structured-output repair turn, a separate request."""
    return str(params["messages"][-1].get("content", "")).startswith(
        "Your previous response failed validation"
    )


def _published(storage) -> list[str]:
    return sorted(profile.content for profile in storage.get_user_profile("u"))


def test_batched_write_completes_and_publishes_each_profile_once(pipeline, monkeypatch):
    storage, _window_id, dispatch = _run(pipeline, monkeypatch, _model)
    sent = _extraction_params(dispatch)
    assert storage.extraction_status("u", "batched")["status"] == "done"
    assert _published(storage) == sorted(profile["content"] for profile in _POOL)
    # The write step carries its own cap; the dedup call keeps the provider
    # default.
    assert {params.get("max_tokens") for params in sent} == {PROFILE_WRITE_MAX_TOKENS}
    others = [
        call.args[0]
        for call in dispatch.call_args_list
        if not _extraction_request(call.args[0])
    ]
    assert others
    assert {params.get("max_tokens") for params in others} == {8192}
    # A cut-off reply was followed by a smaller request, never by itself.
    first = [_requested_size(params) for params in sent]
    assert first[0] == PROFILE_WRITE_BATCH_SIZE
    assert _FITS in first
    assert all(count == 1 for count in Counter(map(_identity, sent)).values())
    with storage._stream_sql(read_only=True) as db:
        run_ids = [
            row["id"]
            for row in db.query("SELECT id FROM _agent_runs WHERE id LIKE 'window:%'")
        ]
    assert len(run_ids) == 1
    run = storage.get_agent_run(run_ids[0])
    checkpoint = run.generation_request_snapshot["overflow"]["checkpoint"]
    assert "active_child" not in checkpoint
    assert checkpoint["stage"] == "extracted"
    receipts = [
        receipt["output"]
        for receipt in checkpoint["completed_steps"].values()
        if isinstance(receipt.get("output"), dict)
        and isinstance(receipt["output"].get("output"), dict)
        and "profiles" in receipt["output"]["output"]
    ]
    assert [len(receipt["output"]["profiles"]) for receipt in receipts] == [len(_POOL)]
    # Each profile carries the model of the batch that wrote it.
    assert len(receipts[0]["candidate_models"]) == len(_POOL)
    assert len(checkpoint["candidate_models"]) == len(_POOL)


def test_unbatched_reply_reproduces_the_production_failure(monkeypatch):
    """The stub cuts off a ten-profile reply, as the 8,192-token default did."""
    params = {
        "messages": [{"role": "user", "content": "Extract user preferences"}],
        "response_format": "StructuredProfilesOutput",
        "max_tokens": 8192,
    }
    reply = _model(params, 0)
    assert reply.choices[0].finish_reason == "length"
    assert reply.usage.completion_tokens == 8192


def test_crash_after_a_batch_resumes_without_resending_it(pipeline, monkeypatch):
    original = profile_write_batches.ProfileWriteBatches.request_suffix
    crashed: list[int] = []

    def crash_after_first_batch(self):
        if self.batches == 1 and not crashed:
            crashed.append(len(self.profiles))
            raise RuntimeError("injected worker crash between batches")
        return original(self)

    monkeypatch.setattr(
        profile_write_batches.ProfileWriteBatches,
        "request_suffix",
        crash_after_first_batch,
    )
    storage, _window_id, dispatch = _run(pipeline, monkeypatch, _model)
    assert crashed == [_FITS]
    assert storage.extraction_status("u", "batched")["status"] == "done"
    assert _published(storage) == sorted(profile["content"] for profile in _POOL)
    sent = _extraction_params(dispatch)
    # The accepted first batch was saved before the crash: its request (no
    # "already returned" list) was answered once and never sent again.
    accepted_first = [
        params
        for params in sent
        if _requested_size(params) == _FITS
        and "Earlier replies" not in str(params["messages"][-1]["content"])
    ]
    assert len(accepted_first) == 1
    assert all(count == 1 for count in Counter(map(_identity, sent)).values())


def test_duplicate_only_reply_does_not_end_the_write(pipeline, monkeypatch):
    """#1264 item 1: a page that only repeats accepted profiles is not "done".

    Before the fix the repeat (``added == 0``) completed the child and the
    window published the first page only.
    """
    repeated: list[int] = []

    def repeats_once(params, hard_timeout):
        last = str(params["messages"][-1].get("content", "")) if params else ""
        if (
            _extraction_request(params)
            and "Earlier replies" in last
            and "added no profile that is not already listed" not in last
            and not repeated
        ):
            repeated.append(1)
            return _response(json.dumps({"profiles": _POOL[:2]}), "stop", 1200)
        return _model(params, hard_timeout)

    storage, _window_id, dispatch = _run(pipeline, monkeypatch, repeats_once, turns=0)
    assert repeated == [1]
    assert storage.extraction_status("u", "batched")["status"] == "done"
    # No profile was lost: every supported profile is published, once.
    assert _published(storage) == sorted(profile["content"] for profile in _POOL)
    corrections = [
        params
        for params in _extraction_params(dispatch)
        if "added no profile that is not already listed"
        in str(params["messages"][-1]["content"])
    ]
    assert len(corrections) == 1


def test_transient_single_profile_cut_off_is_retried_in_the_turn(
    pipeline, monkeypatch, caplog
):
    """#1264 item 2: one cut-off single profile no longer fails the window turn.

    The first single-profile step is cut off in full (its request and the
    client's repair turn), as a reasoning model does at random. Before the fix
    that raised at once and failed the turn.
    """
    cut: list[int] = []

    def cut_off_once_at_one(params, hard_timeout):
        if _extraction_request(params):
            size = _requested_size(params)
            if size is not None and (size > 1 or len(cut) < 2):
                if size == 1:
                    cut.append(1)
                cap = params.get("max_tokens") or 8192
                return _response('{"profiles": [{"content": "The user', "length", cap)
        return _model(params, hard_timeout)

    storage, _window_id, dispatch = _run(
        pipeline, monkeypatch, cut_off_once_at_one, turns=0
    )
    assert cut == [1, 1]
    assert storage.extraction_status("u", "batched")["status"] == "done"
    assert _published(storage) == sorted(profile["content"] for profile in _POOL)
    assert "ProfileWriteTruncatedError" not in caplog.text
    assert "event=extraction_window_skipped" not in caplog.text


def test_reply_that_never_fits_is_bounded_by_the_truncation_guard(
    pipeline, monkeypatch, caplog
):
    def always_cut_off(params, hard_timeout):
        if not _extraction_request(params):
            return _model(params, hard_timeout)
        cap = params.get("max_tokens") or 8192
        return _response('{"profiles": [{"content": "The user', "length", cap)

    storage, window_id, dispatch = _run(pipeline, monkeypatch, always_cut_off, turns=0)
    sizes = [_requested_size(params) for params in _extraction_params(dispatch)]
    # One worker turn: every cut-off reply halves the batch, then the single
    # profile request is resent within the turn.
    halvings = []
    for size in sizes:
        if not halvings or halvings[-1] != size:
            halvings.append(size)
    assert halvings == [8, 4, 2, 1]
    # Bounded as every truncated request is: never past
    # MAX_TRUNCATED_REQUEST_DISPATCHES per thinking mode (the coordinator
    # refuses the next one), nor past the child's step budget, which on this
    # MiniMax route runs out first. Either bound is the capacity skip.
    # (test_truncated_request_is_skipped_after_bounded_dispatches reaches the
    # coordinator's refusal on a route without a thinking mode.)
    single = Counter(
        json.dumps([_identity(params), _thinking_disabled(params)])
        for params in _extraction_params(dispatch)
        if _requested_size(params) == 1 and not _is_repair(params)
    )
    assert max(single.values()) <= MAX_TRUNCATED_REQUEST_DISPATCHES
    assert sum(single.values()) > 1
    assert "event=extraction_window_skipped" in caplog.text
    assert storage.extraction_status("u", "batched") == {
        "status": "skipped",
        "reason": "input_budget_exceeded",
    }
    assert storage.count_all_profiles() == 0
    assert "ProfileWriteTruncatedError" not in caplog.text


def test_salvaged_cut_off_page_does_not_end_the_write(pipeline, monkeypatch):
    """A cut-off reply whose complete profiles the client salvaged is not "done".

    The salvaged page is shorter than asked, which read as the model's last
    page and published only what fit before the cut.
    """
    salvaged: list[int] = []

    def cut_mid_list(params, hard_timeout):
        size = _requested_size(params)
        if _extraction_request(params) and size is not None and size > 2:
            last = str(params["messages"][-1].get("content", ""))
            remaining = [p for p in _POOL if p["content"] not in last]
            if len(remaining) > 2:
                salvaged.append(1)
                complete = json.dumps({"profiles": remaining[:2]})[:-2]
                body = complete + ', {"content": "The user'
                cap = params.get("max_tokens") or 8192
                return _response(body, "length", cap)
        return _model(params, hard_timeout)

    storage, _window_id, _dispatch = _run(pipeline, monkeypatch, cut_mid_list, turns=0)
    assert salvaged
    assert storage.extraction_status("u", "batched")["status"] == "done"
    assert _published(storage) == sorted(profile["content"] for profile in _POOL)
