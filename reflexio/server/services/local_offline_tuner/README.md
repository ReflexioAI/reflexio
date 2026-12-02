# /reflexio/server/services/local_offline_tuner
Description: Local (single-org, single-project) runner and daily scheduler for the offline tuners: the shared on/off switch, the no-overlap guard, the spending gates every tuner model call goes through, the run-once hook, the scheduler that calls it, and retention of local tuner job history.

## Main Entry Points


| Path | Responsibility |
|------|----------------|
| `runner.py` | `begin_local_playbook_attempt` / `finish_local_playbook_attempt` (the two halves `POST /api/offline_tuner/run` calls), `run_local_offline_tuner_once` (the daily scheduler's hook), `offline_tuner_enabled` (the saved switch) and `local_offline_tuner_status` (`GET /api/offline_tuner/status`) |
| `scheduler.py` | `LocalOfflineTunerScheduler` (one tick every `LOCAL_TUNER_TICK_SECONDS`: switch, at most one attempt across `LOCAL_TUNER_STEPS` in `turn_order`, then history retention) and `start_local_offline_tuner_scheduler`, which the local app's lifespan calls |
| `gates.py` | `LocalTunerGates`: the spending rules. `dispatch` sends one tuner model call under the dataset's call lock and inside every gate; `admission_refusal` answers the same gates before an attempt is frozen |
| `profile_step.py` | `run_local_profile_tuner_once` (the profile tuner's scheduled turn and run-now's background half), `check_local_profile_turn` (run-now's in-request refusals) and `profile_backlog` (its turn order) |

The routes (`PUT /config`, `POST /run` for `playbook` or `profile`, `GET /status`) live in
`server/routes/offline_tuner.py`, and the profile correction review routes
(`GET /profiles` pages pending corrections by `after` cursor;
`POST /profiles/{proposal_id}/confirm` and `/reject` take `{"user_id": ...}`,
are idempotent, answer 404 `proposal_not_found` and 409 with a code when
nothing changed) in `server/routes/offline_tuner_profiles.py`. Both are
mounted only by an app built without enterprise capabilities. That app also carries an app-scoped `ExposureReceiptIssuer`
that receipts every caller's search (local callers are all `internal`), bound
to the single local project, so a publish carrying the receipt records the
exposure the tuner's queue and evidence read.

## Central Invariant

**On one local dataset at most one tuner model call is in flight, and no tuner
model call is dispatched outside the caps, idle, pause and quota gates.** A
model call is a generation (completion) call. Embedding requests (the
admission probe, the successor's embedding at publication) are not gated: a
local install usually serves them locally, and a remote embedding provider
keeps its own admission. Every
physical call a local tuner makes goes through `LocalTunerGates.dispatch`, which
holds the dataset's call lock for the whole call and re-checks each gate under
it right before the provider is reached: the slow Codex allowance read first,
then the caller's own live checks (switch, dataset authority), the ledger and
idle gates, the stop flag, and the call's own allowance (a call whose
`hard_timeout` ran out waiting is refused, not sent late). `tests/server/services/local_offline_tuner/test_gates_integration.py`
holds it on real SQLite for each host CLI and an API-key route.

| Rule | Value | Where it is enforced |
|------|-------|----------------------|
| One call in flight; tuners alternate | one call lock per dataset (in-process lock + `<db>.offline_tuner.call.lock`), released with the call's provider permit (`on_current_provider_slot_retired`), so a worker or native CLI that outlives a timeout keeps it until it exits; the scheduler offers the tuner that started the last attempt its turn last, and otherwise the bigger backlog first | `gates.LocalTunerGates.dispatch`, `scheduler.turn_order` |
| Daily cap per tuner | 10 calls/UTC day on a `local-cli/<host>` route (a host CLI on its subscription login: Claude Code, Codex, OpenCode); 50 on any other route (an API key). Read from the call's own route; nothing else is named | `gates.daily_call_cap`, charged in `dispatch` before the call is sent |
| Idle user (scheduled runs) | no call while the dataset has a request created in the last 30 minutes (`requests.created_at`, the record every published claude-smart turn writes). Run-now skips this gate | `gates._user_active` |
| Rate-limit pause | a call failing with provider rate-limit evidence (`rate_limit_evidence`, or a host CLI's usage-limit message in `USAGE_LIMIT_PHRASES`), or returning a rate-limit envelope in its body, pauses every tuner for 5 hours from that call | `gates.LocalTunerGates._pause_on_rate_limit` |
| Codex allowance | on `local-cli/codex`, at least 25% left per `codex app-server`'s `account/rateLimits/read` (the tightest window across the default snapshot and every `rateLimitsByLimitId` bucket, since the read does not say which bucket a model draws on; the read is capped by the call's remaining allowance). Read only for the operator-configured native target, after the native selection checks, from the executable a completion would launch. Unreadable means refuse (fail closed) | `llm/_codex_allowance.py`, checked in `dispatch` and at admission |

The ledger (today's charged calls per tuner and the pause) is
`<db>.offline_tuner.calls.json`, written atomically under its own file lock;
an unreadable ledger counts as a spent day. A dataset without a file keeps it
in memory.

## Purpose


1. **Gate** - refuse before any model call when the tuner is switched off, an attempt is already running, the dataset's learning authority is not open, embeddings are unavailable or the pipeline cannot be composed.
2. **Choose** - take the head of today's queue (`offline_tuner.sweep_progress`), one playbook per tick, as the hosted sweep does.
3. **Run** - freeze, complete and publish through `offline_tuner.attempt_driver`, recording one progress row per tick.
4. **Schedule** - while the switch is on, tick every 15 minutes; each tick takes at most one turn, so each playbook gets its daily turn and the bounded same-day retries, and a spent day starts nothing until 00:00 UTC. The spending gates bound it further.
5. **Retain** - delete terminal open-world job history once nothing reads it.

## Architecture Pattern


```
                          LocalOfflineTunerScheduler.tick (every 15 min)
                            saved switch off -> skip the steps
                            LOCAL_TUNER_STEPS, in order, until one starts
                            an attempt; then retain_local_tuner_history
                                            |
POST /api/offline_tuner/run          playbook step
        |                                   |
begin_local_playbook_attempt  <----  run_local_offline_tuner_once
  switch (saved) -> [admission lock: in-flight lease read -> build pipeline
  -> cheap gates -> queue head -> Codex allowance -> embedding preflight
  -> freeze -> "attempt_frozen"]
        |  (background task)                |
finish_local_playbook_attempt  <------------+
  complete; each dispatch: switch, authority, then LocalTunerGates.dispatch
  (call lock + every gate + charge) -> outcome row
```

## Requirements / Problems to Avoid


- **One switch, a sidecar file** - `DefaultConfigurator.get_offline_tuner_config()` reads `configs/offline_tuner_<org>.json`, kept out of the org config so clearing data or rewriting the config does not switch tuning off. Missing or invalid reads as off.
- **Re-read before each dispatch** - `finish_local_playbook_attempt` runs the attempt inside a `completion_io_scope` hook that re-reads the saved switch and refuses the next physical model completion once it is off. The hook never alters a request. An attempt refused this way (or by the scheduler's stop) before its first model call asked nothing, so it records the retry-eligible `rate_limited` outcome and the playbook is offered again after the cooldown, like after a rate limit. It does not cover publication: an attempt whose last analyst call was already accepted still embeds and publishes its successor.
- **Gates before the freeze, and again per call** - admission checks the cheap gates (pause, cap, idle) before the queue read and the Codex allowance only once there is a playbook to run, all before the embedding probe, so a closed gate spends no turn. `dispatch` re-checks every gate per call: an attempt cut off mid-way by a cap or by the user coming back ends as a terminal failure for that playbook today. A 10-call day covers about one playbook attempt (the open-world attempt makes several analyst calls).
- **Stop is honoured during admission** - the scheduler's stop signal is checked before the queue read, before the embedding probe and right before the freeze, so a stopping scheduler freezes nothing and spends no turn.
- **Never overlap** - admission reads whether any attempt holds a live lease (`load_in_flight_open_world_attempt`) and freezes under an admission lock (an in-process lock per org plus a file lock beside the SQLite file, `<db>.offline_tuner.lock`, for other processes on the same dataset). After the freeze the attempt's own lease refuses every other admission, so no in-memory lock outlives the request. The attempt guarantee holds only while that lease is live: the lease is renewed before provider calls but does not bound a call's duration, so a live attempt can outlive it during a long in-flight call (not only after a crash), and admission may then start another attempt. That attempt's calls still wait on the call lock, so two calls are never in flight, and the publication fence rejects the expired attempt's writes, so an overlap never stores two results.
- **Admission stays inside the HTTP timeout** - the run route gives admission half the route's backstop; past it nothing is frozen (`admission_timed_out`), because a response the timeout middleware abandons never starts its background half.
- **No environment reads, no named provider** - the generation model comes from the org config through `resolve_model_name(ModelRole.GENERATION)`, so API-key providers and `local-cli/<host>` routes on a subscription login both run.
- **No text-only fallback** - publication embeds the successor, so a run without a working embedding provider is refused (`needs_embeddings`), never degraded.
- **Daily means the queue, not a timer** - the scheduler ticks every `LOCAL_TUNER_TICK_SECONDS` (900, a constant; no environment variable). The per-UTC-day queue gives each playbook one turn a day, plus the rate-limit and evidence re-attempts capped by `MAX_SAME_DAY_SWEEP_ATTEMPTS`; once it is spent a tick freezes nothing. The first tick waits one interval after startup, so starting the server never pays for a model call.
- **One attempt per tick, through the runner** - `LOCAL_TUNER_STEPS` lists the tuners (`playbook`, then `profile`); a tick offers each step its turn, in `turn_order`, until one starts an attempt. Steps admit through the runner's admission lock and lease, never around them, so the scheduler, run-now and another process on the same dataset cannot overlap.
- **The profile step** - one turn takes the next eligible packet from the store's per-UTC-day scan (`ProfileTuningStore`: targets after today's cursor whose `load_profile_tuning_input` is not None) and sends its one decision call through `offline_tuner.profile.dispatch`. It holds the runner's admission lock for the whole turn (a profile call is one bounded call, so no lease is needed) and refuses while a playbook attempt holds its lease. The cheap gates are read before the scan, the Codex allowance once per turn at the first packet, and the call goes through `runner._dispatch_only_while_enabled` charged as `profile`, so every gate holds at the call. The store's own dispatch check (packet still reserved, profile and evidence unchanged, subject not erasing) runs at the transport's compute admission, before that hook, so the hook re-runs it with the gates' last checks: a profile deleted during the allowance read or the call-lock wait is never sent. A gate that refuses at the call, or a switch-off or stop between the reservation and the call, sends nothing and releases the reservation; a provider rate limit pauses every tuner and releases it too, including one answered as a normal reply whose whole body is a rate-limit envelope (raised from the hook as a 429 before the reply counts as an answer). A decision the store does not keep (`finish_profile_tuning` returns False: the profile or evidence changed during the call, so it settled `invalidated`) is reported as `invalidated` and the cursor moves past it. Either way the cursor stays before the packet, so it is decided once the gate opens. A packet decided on an earlier day (unchanged evidence, so the same `packet_id`) is skipped with no model call, at the cost of one embedding probe. The backlog is counted like the playbook queue: eligible packets still due today, bounded by `DEFAULT_QUEUE_LIMIT`. The call runs as the profile owner's learning work (`user_extraction_lease` with no wait, then `learning_work_scope` on the packet's admitted root request), which the store's dispatch scope requires; a busy owner refuses the turn (`attempt_already_running`) and the packet waits.
- **The publisher seam** - a decided profile answer (`preserve` or a correction) is published through `offline_tuner.profile.publish.publish_profile_decision`, which settles it with the store's `finish_profile_tuning` (a correction becomes `pending`, awaiting review on the profile correction routes). Failures settle in the store directly.
- **The switch gates the tuner steps** - read before any step; off, or unreadable, means no queue read and no model call. Retention makes no model call, so it runs every tick either way. Turning the switch on takes effect at the next tick, without a restart.
- **Failures are reported, not swallowed** - the attempt unit and the retention unit each report through `report_background_failure` on their own scope (`local-tuner-attempt:<org>`, `local-tuner-retention:<org>`) and end the streak with `report_background_success`; a failing attempt does not skip retention, and nothing escapes to kill the thread.
- **History retention seeks by job** - the publication claims, staging and results tables carry `job_id` indexes (schema step 44), so the job-graph cascade seeks each deleted job's rows instead of scanning those tables under the writer lock.
- **Retention keeps what is still read** - `SQLiteStorage._retention_gc_retired_optimization_jobs` (reached through `run_optimization_retention_sweep`, at most 1000 job graphs per tick) deletes terminal open-world jobs last updated more than `LOCAL_TUNER_HISTORY_RETENTION_SECONDS` (30 days) ago, with every row keyed to them, and sweep records of earlier UTC days. It keeps a job that is unfinished, leased or publishing; holds an unconsumed publication claim; has a lifecycle published inside the evidence policy's historical window (the INV-2 attribution bound); or published a successor that is still a non-tombstone playbook (its provenance). Other optimizers' jobs are left to the capacity pass.
