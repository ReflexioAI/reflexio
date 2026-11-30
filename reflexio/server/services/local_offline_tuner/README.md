# /reflexio/server/services/local_offline_tuner
Description: Local (single-org, single-project) runner and daily scheduler for the offline tuners: the shared on/off switch, the no-overlap guard, the run-once hook, the scheduler that calls it, and retention of local tuner job history.

## Main Entry Points


| Path | Responsibility |
|------|----------------|
| `runner.py` | `begin_local_playbook_attempt` / `finish_local_playbook_attempt` (the two halves `POST /api/offline_tuner/run` calls), `run_local_offline_tuner_once` (the daily scheduler's hook), `offline_tuner_enabled` (the saved switch) and `local_offline_tuner_status` (`GET /api/offline_tuner/status`) |
| `scheduler.py` | `LocalOfflineTunerScheduler` (one tick every `LOCAL_TUNER_TICK_SECONDS`: switch, at most one attempt across the ordered `LOCAL_TUNER_STEPS`, then history retention) and `start_local_offline_tuner_scheduler`, which the local app's lifespan calls |

The routes (`PUT /config`, `POST /run`, `GET /status`) live in
`server/routes/offline_tuner.py` and are mounted only by an app built without
enterprise capabilities. That app also carries an app-scoped `ExposureReceiptIssuer`
that receipts every caller's search (local callers are all `internal`), bound
to the single local project, so a publish carrying the receipt records the
exposure the tuner's queue and evidence read.

## Purpose


1. **Gate** - refuse before any model call when the tuner is switched off, an attempt is already running, the dataset's learning authority is not open, embeddings are unavailable or the pipeline cannot be composed.
2. **Choose** - take the head of today's queue (`offline_tuner.sweep_progress`), one playbook per tick, as the hosted sweep does.
3. **Run** - freeze, complete and publish through `offline_tuner.attempt_driver`, recording one progress row per tick.
4. **Schedule** - while the switch is on, tick every 15 minutes; each tick takes at most one turn, so each playbook gets its daily turn and the bounded same-day retries, and a spent day starts nothing until 00:00 UTC.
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
  -> queue head -> embedding preflight -> freeze -> "attempt_frozen"]
        |  (background task)                |
finish_local_playbook_attempt  <------------+
  complete under a per-dispatch switch check -> outcome row
```

## Requirements / Problems to Avoid


- **One switch, a sidecar file** - `DefaultConfigurator.get_offline_tuner_config()` reads `configs/offline_tuner_<org>.json`, kept out of the org config so clearing data or rewriting the config does not switch tuning off. Missing or invalid reads as off.
- **Re-read before each dispatch** - `finish_local_playbook_attempt` runs the attempt inside a `completion_io_scope` hook that re-reads the saved switch and refuses the next physical model completion once it is off. The hook never alters a request. It does not cover publication: an attempt whose last analyst call was already accepted still embeds and publishes its successor.
- **Never overlap** - admission reads whether any attempt holds a live lease (`load_in_flight_open_world_attempt`) and freezes under an admission lock (an in-process lock per org plus a file lock beside the SQLite file, `<db>.offline_tuner.lock`, for other processes on the same dataset). After the freeze the attempt's own lease refuses every other admission, so no in-memory lock outlives the request. The guarantee holds only while that lease is live: the lease is renewed before provider calls but does not bound a call's duration, so a live attempt can outlive it during a long in-flight call (not only after a crash), and admission may then start another attempt. The publication fence rejects the expired attempt's writes, so an overlap costs model calls but never stores two results.
- **Admission stays inside the HTTP timeout** - the run route gives admission half the route's backstop; past it nothing is frozen (`admission_timed_out`), because a response the timeout middleware abandons never starts its background half.
- **No environment reads, no named provider** - the generation model comes from the org config through `resolve_model_name(ModelRole.GENERATION)`, so API-key providers and `local-cli/<host>` routes on a subscription login both run.
- **No text-only fallback** - publication embeds the successor, so a run without a working embedding provider is refused (`needs_embeddings`), never degraded.
- **Daily means the queue, not a timer** - the scheduler ticks every `LOCAL_TUNER_TICK_SECONDS` (900, a constant; no environment variable). The per-UTC-day queue gives each playbook one turn a day, plus the rate-limit and evidence re-attempts capped by `MAX_SAME_DAY_SWEEP_ATTEMPTS`; once it is spent a tick freezes nothing. The first tick waits one interval after startup, so starting the server never pays for a model call.
- **One attempt per tick, through the runner** - `LOCAL_TUNER_STEPS` is an ordered list (the profile tuner joins it); a tick offers each step its turn until one starts an attempt. Steps admit through the runner's admission lock and lease, never around them, so the scheduler, run-now and another process on the same dataset cannot overlap.
- **The switch gates the tuner steps** - read before any step; off, or unreadable, means no queue read and no model call. Retention makes no model call, so it runs every tick either way. Turning the switch on takes effect at the next tick, without a restart.
- **Failures are reported, not swallowed** - the attempt unit and the retention unit each report through `report_background_failure` on their own scope (`local-tuner-attempt:<org>`, `local-tuner-retention:<org>`) and end the streak with `report_background_success`; a failing attempt does not skip retention, and nothing escapes to kill the thread.
- **Retention keeps what is still read** - `SQLiteStorage._retention_gc_retired_optimization_jobs` (reached through `run_optimization_retention_sweep`, at most 1000 job graphs per tick) deletes terminal open-world jobs last updated more than `LOCAL_TUNER_HISTORY_RETENTION_SECONDS` (30 days) ago, with every row keyed to them, and sweep records of earlier UTC days. It keeps a job that is unfinished, leased or publishing; holds an unconsumed publication claim; has a lifecycle published inside the evidence policy's historical window (the INV-2 attribution bound); or published a successor that is still a non-tombstone playbook (its provenance). Other optimizers' jobs are left to the capacity pass.
