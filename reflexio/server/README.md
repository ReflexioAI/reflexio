# /reflexio/server
Description: FastAPI backend server that processes user interactions to generate profiles, extract playbooks, and evaluate agent success

`slow_request_diagnostics.py` observes `/api/search_profiles` and `/api/account`
through the existing timeout middleware. After 20 seconds it emits
`event=slow_request_stacks` with the route, correlation ID and thread frame
locations. It omits local values, source lines, request bodies and credentials.
Snapshots are limited to 128 threads, 12 frames per thread and 64 KiB of ASCII
text, with at most one snapshot per process per minute. Completed requests
cancel their diagnostic task; diagnostic failures do not replace responses.
The observer does not interrupt work or change timeout or billing behavior.
Emission is best-effort while the event loop remains responsive. The snapshot
covers process threads; it does not map each thread to the correlation ID or
capture suspended async coroutines. A missing snapshot does not rule out a stall.

## Table of Contents

`background_work.py` exposes a neutral worker-context marker for deployments
that reserve shared database capacity for foreground requests. Worker thread
entry points mark themselves; the marker does not create connections, propagate
tenant identity, or alter embedded Python cleanup behavior. A deployment's
database infrastructure decides how to apply the admission class.

It also owns the failure-reporting policy for background work.
`report_failure_at_interval(..., interval_seconds=...)` uses the same policy
when a retry interval is known and short enough to accumulate a streak; a slow
interval or `None` (no promised retry interval) reports ERROR directly. This
policy is shared with deployment extensions rather than duplicated there.
`report_background_failure(logger, event, exc, *, scope, detail=None)` logs a
bug at ERROR with its traceback, and a transient infrastructure failure (as
judged by the classifier a deployment registers with
`configure_transient_failure_classifier`; with none registered, every failure
is an ERROR) at WARNING. A transient failure extends the streak for its
`scope`; the streak escalates to ERROR once it holds 3 consecutive failures
spanning at least 300s, and `report_background_success(scope)` ends it (so does
an hour with no failure, so a unit that went idle cannot carry a stale streak
into a later blip). Every
failure scope therefore needs a success report with the same scope, made only
where that same unit actually ran and succeeded, and two failure sites in one
module must not share a scope prefix; `tests/server/test_background_failure_pairing.py`
enforces the scope shapes (not the placement). Only work that is retried
within minutes belongs on this policy (daily and hourly jobs log ERROR directly): one-shot callbacks (tagging, group evaluation, the
playbook optimizer, the aggregation claim notification) stay at ERROR. Accepted
limit: the streak is process-local, so if an outage also restarts tasks faster
than every 300s, background failures stay at WARNING; request-path errors and
health alarms still page in that case.


Runtime startup is explicit: `initialize_server_runtime()` in `__init__.py`
loads operator policy and configures logging once. API, inference, launcher,
library and direct SQLite-construction entrypoints call it before runtime work.
Importing control/schema or pure logging modules stays passive; the existing
server constants lazily use the same startup owner. SQLite metadata code imports
capacity/integrity exception types from `_litellm_types.py`, keeping provider
setup in actual model-client construction.

- [Main Entry Points](#main-entry-points)
- [Cache](#cache)
- [API Endpoints](#api-endpoints)
- [Extension Registry](#extension-registry)
- [LLM Client](#llm-client)
- [Prompts](#prompts)
- [Site Variables](#site-variables)
- [Services](#services)
  - [Orchestrator](#orchestrator)
  - [Base Infrastructure](#base-infrastructure)
  - [Profile Generation](#profile-generation)
  - [Playbook Extraction](#playbook-extraction)
  - [Agent Success Evaluation](#agent-success-evaluation)
  - [Durable Learning Queue](#durable-learning-queue)
  - [Async Extraction](#async-extraction)
  - [Shadow Comparison and Evaluation Overview](#shadow-comparison-and-evaluation-overview)
  - [Braintrust](#braintrust)
  - [Lineage](#lineage)
  - [Query Reformulator](#query-reformulator)
  - [Unified Search Service](#unified-search-service)
  - [Storage](#storage)
  - [Configurator](#configurator)
- [Architecture Pattern](#architecture-pattern)
  - [Request Flow](#request-flow)
  - [Service Pattern](#service-pattern)
  - [Requirements / Problems to Avoid](#requirements--problems-to-avoid)
- [See Also](#see-also)

## Main Entry Points


- **HTTP quotas**: `rate_limit.py` owns off-loop admission and the 429 protocol; `rate_limit_policy.py` resolves canonical settings. SlowAPI retains counters and registration; see [upgrade guidance](../../developer.md#http-quota-ownership).
- **API composer**: `api.py` - `create_app()` factory, middleware/capability wiring, OpenAPI auth decoration, and `core_router` aggregation
- **Search request runtime**: `search_runtime.py` - explicit search-work budget bounded by the original HTTP deadline, accepted-write finalization on that remaining HTTP budget, unsampled phase timing (including completed monotonic landmarks), bounded worker ownership and connection cancellation; embedded calls have no request scope
  - `search.deps_to_body` reuses the final-dependency stamp through the endpoint profiling boundary. It includes dispatch and setup (such as experiment lookup), not pure pool wait. It is absent for missing stamps, holdout early returns and timeouts before that boundary; completed-landmark recording does not track still-queued endpoints.
  Its `run_in_threadpool` helper delegates to Starlette's default shared limiter
  and measures search-scoped dispatch wait, execution and return wait. Dispatch
  wait includes scheduling, not just permit queueing; unwrapped dependencies
  remain outside this measurement. It does not change admission or cancellation.
- **Domain routes**: `routes/` - FastAPI route modules; add new public API surfaces here and include their routers in `api.py`
- **Endpoint Helpers**: `api_endpoints/` - Shared handlers/helpers plus `RequestContext` used by route modules
- **Extension Registry**: `extensions.py` - Capability and service registry for optional OSS/enterprise integrations
- **Core Service**: `services/generation_service.py` - Main orchestrator
- **Durable Learning**: `services/durable_learning/` - durable sliding-window admission, scheduling and extraction

## Purpose


Compose the shared HTTP API, resolve request dependencies, and coordinate durable learning, session evaluation, retrieval, and optional deployment capabilities.

## Cache


**Directory**: `cache/`

| File | Purpose |
|------|---------|
| `reflexio_cache.py` | Revision-validated instances with retained 1-hour turnover and configurable capacity (default512); [freshness contract](cache/README.md) |

**Key Functions**:

- `get_reflexio(org_id)` - Get or create cached instance
- `prefetch_config_version(org_id)` - Check a warm instance concurrently with independent search-request reads using the shared search executor and deadline. The request memo retains the fresh version; `get_reflexio` still owns invalidation and reconstruction. Cold and non-search requests do not prefetch. If retrieval workers are occupied, the request skips prefetch and validates the revision during the regular cache lookup.
- `invalidate_reflexio_cache(org_id)` - Invalidate after config changes
- `clear_reflexio_cache()` - Clear entire cache (testing/admin)

Search requests waiting for another caller to construct an instance retain their
existing deadline and stop waiting on disconnect. The
`reflexio.cache.construction_wait` timing phase distinguishes that wait from
construction performed by the request itself. Non-search callers and cache
invalidation retain their existing construction fencing.

Failed hit probes trigger a fresh load; unsupported revisions remain uncached.
A failed refresh propagates rather than serving old policy. The independent
turnover bound is not a substitute for proving configuration freshness.

**Pattern**: **ALWAYS use `get_reflexio()`** instead of `Reflexio()` directly in API endpoints

## API Endpoints


**Directory**: `api_endpoints/`

**Route modules** live in `routes/` and are grouped by domain. `api.py` remains the composition root: it creates `core_router`, includes each domain router, and mounts the aggregate router into the FastAPI app. **Detailed handler documentation**: See [`api_endpoints/README.md`](api_endpoints/README.md) for the `RequestContext` contract and helper map.

| Route file | Purpose |
|------|---------|
| `routes/system.py` | Root/health/version and operation status/cancel surfaces. |
| `routes/interactions.py` | Publish, request/session/interaction retrieval, direct interaction writes, and clear-data operations. |
| `routes/profiles.py` | Profile retrieval, statistics, rerun/manual generation, upgrade/downgrade, update/delete lifecycle routes. |
| `routes/playbooks.py` | User/agent playbook retrieval, aggregation, lifecycle, status/update/delete, and application stats routes. |
| `routes/search.py` | Unified search and entity-specific search/rerank routes. |
| `routes/experiments.py` | Single-active retrieval experiment lifecycle and user-clustered session outcome reporting. |
| `routes/provenance.py` | Learning provenance and approval routes. |
| `routes/evaluation.py` | Evaluation overview, regenerate jobs, grade-on-demand, shadow comparisons, pending tool calls, and stall-state routes. |
| `routes/braintrust.py` | Braintrust connection/project/status/sync routes. |
| `routes/config.py` | Config read/write and account identity routes. |
| `routes/offline_tuner.py` | Local-only offline tuner switch, run-now and status. Mounted only when `create_app` gets no enterprise capabilities; the same local app carries an app-scoped receipt issuer (`app.state.local_exposure_receipt_issuer`, used only when no issuer or exposure recorder is registered) so search responses carry `exposure_receipt` for every caller, and, when the app is bound to one local org at launch (no request-scoped org resolver), its lifespan starts the local tuner scheduler (`services/local_offline_tuner/scheduler.py`; the routes stay mounted without it): one tick every 15 minutes that, while the switch is on, takes at most one attempt from today's per-UTC-day queue, and on every tick applies open-world history retention (no model call), stopped on shutdown. |
| `routes/offline_tuner_profiles.py` | Local-only review of pending profile tuner corrections: list (keyset page), confirm (canonical successor), reject. Mounted with `routes/offline_tuner.py`; semantics in `services/offline_tuner/profile/publish.py`. |

| File | Purpose |
|------|---------|
| `request_context.py` | RequestContext (bundles org_id, storage, configurator, prompt_manager) |
| `publisher_api.py` | Publishing interactions plus direct create/update/delete helpers for profiles, playbooks, requests, sessions, and clear-data operations |
| `account_api.py` | Account/config identity helpers used by `/api/whoami` and related account surfaces |
| `health_api.py` | `/health/live` (liveness), `/healthz` (deprecated alias) and `/healthz/eval` health checks |
| `pending_tool_call_api.py` | Pending tool-call and human-clarification routes for resumable extraction |
| `stall_state_api.py` | Stall-state read/update routes |
| `precondition_checks.py` | Request validation |

**Key Endpoints**:

- **Health/version**: `GET /`, `GET /health/live`, `GET /health/ready`, `GET /health` and `GET /healthz` (deprecated aliases), `GET /healthz/eval`, `GET /meta/version`
- **Identity/config**: `GET /api/whoami`, `GET /api/my_config`, `GET /api/get_config`, `POST /api/set_config`, `POST /api/update_config`
  Storage credential export requires an authenticated organization resolver. Local SQLite users can inspect routing with `reflexio status whoami` and configuration with `reflexio config show`. Remove obsolete `REFLEXIO_ALLOW_MY_CONFIG` assignments.
- **Provenance**: `POST /api/get_learning_provenance`
- **Publish/direct writes**: `POST /api/publish_interaction`, `POST /api/add_user_profile`, `POST /api/add_user_playbook`, `POST /api/add_agent_playbook`
- **Retrieval**: `POST /api/get_requests`, `POST /api/get_interactions`, `GET /api/get_all_interactions`, `GET /api/learning_status`, `POST /api/get_profiles`, `GET /api/get_all_profiles`, `POST /api/get_user_playbooks`, `POST /api/get_agent_playbooks`, `POST /api/get_agent_success_evaluation_results`, `POST /api/get_retrieved_learning_evaluation_results`
- **Search/stats**: `POST /api/search`, `POST /api/search_profiles`, `POST /api/rerank_user_profiles`, `POST /api/search_interactions`, `POST /api/search_user_playbooks`, `POST /api/search_agent_playbooks`, `GET /api/storage_stats`, `GET /api/get_profile_statistics`, `POST /api/get_dashboard_stats`, `POST /api/get_playbook_application_stats`
- **Offline tuner (local app only)**: `PUT /api/offline_tuner/config` (body `{"enabled": bool}`; the one switch for every tuner), `POST /api/offline_tuner/run` (body `{"tuner": "playbook"}` or `{"tuner": "profile"}`; 202 accepted, 200 `queue_empty`, 409 refusal codes `offline_tuner_disabled`, `attempt_already_running`, `needs_embeddings`, `tuner_not_composed`, `evidence_not_eligible`, `admission_timed_out`, `learning_held`, and the spending gates' `daily_cap_reached`, `rate_limit_paused`, `codex_allowance_low`, `codex_allowance_unknown`), `GET /api/offline_tuner/status`, and profile correction review: `GET /api/offline_tuner/profiles` (`after` cursor, `limit` 1-100), `POST /api/offline_tuner/profiles/{proposal_id}/confirm` and `/reject` (body `{"user_id": str}`; idempotent; 404 `proposal_not_found`; 409 `offline_tuner_disabled`, `learning_held` and `profile_work_busy` (confirm only), `subject_erasing`, `proposal_closed`, `proposal_changed`, `tuner_not_composed`). While the switch is on, the same tuners also run daily on the local scheduler (when the app is bound to one local org at launch); run-now and the scheduler share one admission lock and attempt lease, so they do not start a second attempt while one holds a live lease, and every tuner model call goes through the spending gates in `services/local_offline_tuner/gates.py` (one call in flight, per-tuner daily caps, an idle wait for scheduled runs, a rate-limit pause, a Codex allowance floor)
- **Retrieval experiments**: `GET/POST /api/retrieval_experiments`, `POST /api/retrieval_experiments/stop`, `GET /api/retrieval_experiments/{experiment_id}/results`
- **Profile lifecycle**: `POST /api/rerun_profile_generation`, `POST /api/manual_profile_generation`, `POST /api/upgrade_all_profiles`, `POST /api/downgrade_all_profiles`, `GET /api/profile_change_log`, `PUT /api/update_user_profile`, `DELETE /api/delete_profile`, `DELETE /api/delete_profiles_by_ids`, `DELETE /api/delete_all_profiles`
- **Playbook lifecycle**: `POST /api/review_user_playbooks`, `POST /api/rerun_playbook_generation`, `POST /api/manual_playbook_generation`, `POST /api/run_playbook_aggregation`, `GET /api/playbook_aggregation_change_logs`, `POST /api/upgrade_all_user_playbooks`, `POST /api/downgrade_all_user_playbooks`, `PUT /api/update_agent_playbook_status`, `PUT /api/update_agent_playbook`, `PUT /api/update_user_playbook`, `DELETE /api/delete_agent_playbook`, `DELETE /api/delete_user_playbook`, `DELETE /api/delete_agent_playbooks_by_ids`, `DELETE /api/delete_user_playbooks_by_ids`, `DELETE /api/delete_all_playbooks`, `DELETE /api/delete_all_user_playbooks`, `DELETE /api/delete_all_agent_playbooks`
- **Evaluation**: `POST /api/get_evaluation_overview`, `POST /api/evaluations/regenerate`, `GET /api/evaluations/regenerate/{job_id}`, `DELETE /api/evaluations/regenerate/{job_id}`, `POST /api/evaluations/grade_on_demand`, `GET /api/evaluations/shadow_comparisons/recent`
- **Braintrust**: `POST /api/braintrust/connect`, `POST /api/braintrust/select_projects`, `GET /api/braintrust/status`, `DELETE /api/braintrust/connection`, `POST /api/braintrust/sync`
- **Operations/admin**: `GET /api/get_operation_status`, `GET /api/generation_operations/{service_name}`, `GET /api/generation_operations/{service_name}/{operation_id}`, `POST /api/cancel_operation`, `POST /api/cancel_operation/{operation_id}`, `POST /api/admin/cache/invalidate`, `POST /api/session_outcome`, `POST /api/get_session_outcomes`, `DELETE /api/delete_interaction`, `DELETE /api/delete_request`, `DELETE /api/delete_session`, `DELETE /api/delete_requests_by_ids`, `DELETE /api/delete_all_interactions`, `POST /api/clear_user_data`
- **Human clarification/stall state**: `GET /api/pending_tool_calls`, `GET /api/pending_tool_calls/{pending_tool_call_id}`, `POST /api/pending_tool_calls/{pending_tool_call_id}/resolve`, `PATCH /api/pending_tool_calls/{pending_tool_call_id}/answer`, `POST /api/pending_tool_calls/{pending_tool_call_id}/not_applicable`, `POST /api/pending_tool_calls/{pending_tool_call_id}/cancel`, `GET /api/stall_state`, `POST /api/stall_state/notified`

Apply-mode `POST /api/review_user_playbooks` reserves aggregation capacity before
acknowledging that a review started. Saturated requests receive 503 and start no
review; clients can retry after capacity becomes available. Construction stays
off the event loop behind a cancellation-aware result handoff, so an abandoned
constructor or result reclaims its reservation without relying on cyclic GC.
The admitted response owns the reservation until its background thread starts,
then that physical worker owns it through completion. Failed delivery releases an unstarted
reservation; cancelling a response cannot release a still-running review's slot.
This acknowledgement does not make review work durable across process restarts.
Report-only review and synchronous manual aggregation retain their separate
supported admission wait.

**Authentication Pattern**: The standalone open-source `api:app` captures the configured organization when it is created and uses that identity for requests and background work, with `LocalAccessMiddleware` limiting no-key data access to loopback peers, hostnames, and browser origins. Setting `REFLEXIO_API_KEY` requires matching Bearer authentication for all data clients. Its launcher binds loopback by default. Embedded hosts composing `create_app()` own their access policy; enterprise deployments supply authenticated org resolution, additional account routers, admin checks, observability hooks, and usage metrics.

**User-playbook exposure boundary**: Authenticated enterprise deployments install `ExposureLedgerRecorder` through their capability registry. In those deployments, `POST /api/search` and `POST /api/search_user_playbooks` synchronously record the final served user-playbook set through `services/search_exposure.py` before metering or releasing success. Shared `create_app()` intentionally installs no default recorder; local/no-auth OSS and custom shared app constructions persist exposures only when their deployment registers `SEARCH_EXPOSURE_RECORDER`. Because that absence is legal, `record_search_exposures()` reports it rather than raising: it returns `SearchExposureOutcome.RECORDED`, `SearchExposureOutcome.RECORDED_UNCORRELATED`, `SearchExposureOutcome.RECORDER_FAILED`, or `SearchExposureOutcome.NO_RECORDER`, so callers that depend on the batch reaching the ledger (corpus reconstruction, replay tooling) can assert on the outcome instead of assuming a silent no-op was a durable write. Only the first two mean the batch is durable.

When a deployment installs `SEARCH_EXPOSURE_RECEIPT_ISSUER`, both routes return its served-version receipts without also calling the legacy recorder. If the issuer is absent, the existing scoped recorder and accepted-response boundary remain active; deployments without either service remain supported.

Unified HTTP search retains its retrieval storage handle in request-owned state keyed by organization and project. Accepted-response finalization copies this state, so an enterprise recorder can reuse the exact store without a cache reload or cold construction. `search_runtime.bounded_operation(seconds)` gives optional recording an isolated I/O deadline: parent disconnects interrupt its borrowers, while operation expiry leaves the accepted answer and later callbacks available. Borrower cleanup remains owned until completion. All six HTTP search routes share the ingress budget, cancellation-aware admission and response-acceptance boundary. Direct user-playbook search captures its exact retrieval store before accepted recording; embedded recorders remain synchronous. Per-org admission stays owned through actual worker and tracked-descendant cleanup.

A recorder that raises does **not** fail the search. The failure is logged with a traceback, reported as the unthrottled `search_exposure.recorder_failed` anomaly, and returned as `RECORDER_FAILED`; the already-built result set is served and the search is still metered, because the customer received the value the meter counts. This reverses an earlier fail-closed posture that turned a ledger outage into a bare `500` and discarded answers the route had finished building -- an append-only audit row with no live reader (until the offline tuner launches) must not outrank the customer's answer, and the adjacent `enqueue_search_metering` already queues billing off the hot path "without performing database work in the request". Containment is not the end state: it converts a `500` into a silently missing row that cannot be backfilled, and the durable fix is an outbox like metering's. The search routes deliberately ignore the outcome -- they cannot distinguish a supported recorder-less deployment from an enterprise misconfiguration. The direct route skips recording when its final result set is empty.

A batch carrying neither `request_id` nor `session_id` is **recorded and flagged**, not refused, and reports `SearchExposureOutcome.RECORDED_UNCORRELATED`. Those two columns are the only correlation the ledger stores -- `interaction_id` is not a column, it only seasons the deterministic event id -- so the classification is exactly the schema's own `missing_correlation` reason, which fires when both are blank. The stored row labels itself: the `integrity_state` generated column reads `incomplete` with `missing_correlation` in `integrity_reasons`.

Such a row still cannot bind a served playbook to a session -- `request_id` is the only key the evidence loader resolves a session and user from, and there is no reverse lookup from a session -- and it is not inert: every reconstructability gate counts it in the denominator and never in the numerator, and exposure is append-only, so it permanently lowers the org's ratio with no product path to undo it. That cost is accepted deliberately. #488 refused the write to protect the ratio; measured against production on 2026-09-27 no org in the fleet carried a single `request_id`, so the refusal protected a ratio that did not exist and instead took exposure intake to zero fleet-wide for 16 days. A proportional dent beats losing the whole audit trail of which playbooks were served under which fingerprints. Those rows must NOT be filtered out of the coverage denominator -- `coverage_for_reasons` keeps every entry on purpose, so a pipeline that has stopped joining sessions reads as poor coverage instead of disappearing.

Because the rows now land, their absence is no longer the symptom: the bounded `search_exposure.uncorrelated` anomaly (reported once a recorder has accepted the batch) is the only operator-visible signal that a caller is not correlating.

**Pattern**: Core route handlers call `Reflexio` through `get_reflexio(org_id)`; endpoint helper files should not instantiate `Reflexio` directly.

## Extension Registry


**File**: `extensions.py`

`CapabilityRegistry` lets deployments register optional routers, startup/shutdown hooks, and cross-cutting services without hardcoding enterprise-only imports into the OSS app. `create_app()` builds the active registry, stores it on `app.state.capability_registry`, installs capability routers/startup/shutdown hooks, and exposes typed service lookup through `ServiceKey`.

**Pattern**: Optional integrations should register capabilities/services at app construction time and consume them through the registry; avoid importing enterprise implementations directly in OSS modules.

### Error reporting hook


`error_reporting.py` defines the vendor-neutral `ErrorReporter` protocol and the
`configure_error_reporter`, `error_tags`, `set_error_tags`, and `capture_anomaly`
facades. They are no-ops unless a deployment registers an implementation through
`HookRegistry.set_error_reporter`. Reporter failures are logged and swallowed so
diagnostics never change product control flow; exceptions raised by code inside an
`error_tags` block are re-raised unchanged.

## LLM Client


**Directory**: `llm/`
**Entry Point**: `litellm_client.py` - `LiteLLMClient` facade composed from focused mixins

Key files:

- `litellm_client.py`: Stable import surface, client config/credential resolution, and `LiteLLMClient` facade
- `_served_model_identity.py`: Shared exact/snapshot and native CLI alias admission. Host model remapping stays in the LLM layer; the open-world tuner consumes its decisions without reading deployment environment policy.
- `_litellm_text_generation.py`, `_litellm_embedding.py`, `_litellm_structured_output.py`: Completion/tool-call, embedding, and structured-output mixins
- `_model_compat.py`: Qualified provider capabilities, request parameter rules, and signed Claude tool-history preservation
- `_azure_transport.py`: Explicit Azure v1 resource-base compilation shared by completion and embedding dispatch
- `_minimax_quota.py`: Optional environment-owned MiniMax backup credential, restricted to explicit plan exhaustion; the existing credential-scoped `provider_circuit.py` owns backoff and primary recovery.
- `failure.py`: `classify_llm_failure(exc)` returns the one verdict for a failed LLM call (`OutageWait`, `Transient`, `RepairExhausted`, `Truncated`, `Terminal`), from one walk of the exception chain that follows Python's traceback rule (`__cause__`, else `__context__` unless `raise ... from None`; at most 16 links). A saturated local provider cap (`ProviderCapSaturatedError`) is always `OutageWait`: nothing was sent, so no attempt is spent. The client (breaker evidence, `llm.requests` outcome), `describe_tool_loop_error` and every durable outage wait read it. `output_was_truncated(exc)` reports whether the last reply was cut off by its output limit, including inside an exhausted repair ladder the verdict ranks as `RepairExhausted`. `exception_chain(exc)` is that one walk; a caller needing more detail than the verdict (a rate-limit shape, a user message) branches on the verdict and reads links from it, never `__cause__`/`__context__` itself. `tests/server/llm/test_exception_chain_ownership_guard.py` derives and enforces that, with its reasoned exceptions.
- `tools.py`: Shared tool loops and `normalize_tool_call_for_history`, the canonical wire-field conversion for dict/provider tool calls. Use it when recording assistant tool history, including after worker transport; a provider model can unpickle successfully while its deferred Pydantic serializer still fails.
- `_litellm_json_extraction.py`, `_litellm_subprocess.py`, `_provider_concurrency.py`, `_litellm_types.py`: JSON parsing, hard-timeout subprocess snapshots/workers, per-provider concurrency admission with bounded waiting and typed saturation, and shared public types/errors
- `call_deadline.py`: Shared `model_deadline(...)` scope, `model_call_deadline` timestamp, and cooperative remaining-time checks for text generation and embeddings. Provider admission and cloud/service embeddings honor the tighter compute/search budget at dispatch, chunk, reconnect and result boundaries. Expired results are rejected; calls without a compute deadline retain their configured budgets. This does not interrupt synchronous DNS, I/O or parsing, establish a new precompute budget, or change worker retirement, transport pools or document expansion.
  Completion attempts count worker construction/startup and all result waits against the same deadline. Received responses go through existing usage accounting before expired output is rejected, including when synchronous receiving or parsing finishes late. The public return also checks the enclosing deadline after validation. Running workers retain provider admission through actual retirement; these checks do not forcibly interrupt startup or deserialization and create no embedding worker.
- `providers/`: Optional local/provider adapters (`claude-code/` for Claude/Codex/OpenCode hosts, OpenClaw, local embedding, Nomic embedding, and GPU-only multilingual E5); registration is opt-in via environment/config
- `providers/_opencode_cli.py`: Native OpenCode wire format, caller-budgeted capability discovery and launch, and sanitized failure metadata. Successful help declarations are read from stdout or stderr. Advertised `--standalone` selects a private server and retains the full model reference; recognized attach/variant help keeps the in-process path and passes model/variant separately. Discovery and generation share one deadline and immediate-process/scratch owner. A non-content title avoids automatic title-generation work. Explicit OpenCode selections never fall back to another executable. Native credentials/configuration and deny rules remain host-owned; the private server uses OpenCode's stdin lease, without a general descendant-containment claim. Existing named plugin bridges remain compatible pending producer migration.

- `llm_utils.py`: Helper functions for Pydantic model conversion; retains the compatibility export for `env_utils.positive_int_env`
- `embedding_policy.py`: Schema-independent model prefixes and retrieval/clustering thresholds; `services.embedding_text` re-exports its public names
- `embedding_service.py`: Inference HTTP app. Package-root, LLM and rerank public exports load on demand, so importing this daemon does not pull in application clients, schemas or extraction code. Public `from reflexio import ...` and LLM/rerank imports retain their existing objects.
  Embedding requests carry `priority` (`bulk` by default, `interactive` for searches)
  and `timeout_ms`; rerank requests carry their remaining deadline. An optional
  scheduler hook receives bounded embedding/rerank chunks and cancels queued
  work on disconnect. The ordinary unscheduled daemon remains supported. Its
  single queue owner dispatches the active model immediately and coalesces
  compatible requests already waiting, bounded by the selected encoder's actual
  `REFLEXIO_EMBED_BATCH_SIZE`. Large requests yield between native-sized turns;
  each caller receives its original row order, never partial success. Native
  defaults remain Nomic4, E5 16 and MiniLM32; MiniLM now honors an explicit batch
  setting too. Model encoder instances expose their capacity; opaque custom
  callbacks retain one atomic invocation per original request, without cross-request
  coalescing. Request timeouts discard queued continuations
  while a running native call keeps physical ownership until it returns. Startup
  warmup has no HTTP request budget; its launcher owns startup expiry.
  Remove `REFLEXIO_EMBED_MICRO_BATCH_MAX_TEXTS` without copying its value; it is
  rejected as obsolete. Preserve the existing native batch setting. The competing processor-count and batch-fill-delay
  mechanisms were removed; `REFLEXIO_EMBED_MAX_CONCURRENCY` and
  `REFLEXIO_EMBED_MICRO_BATCH_DELAY_MS` no longer control execution. Direct model
  callers retain the runner's serialization lock. A failed worker launch releases
  every queued borrower with an error and permits the next submission to retry.
  `REFLEXIO_EMBEDDING_BULK_TIMEOUT_MS` extends only bulk HTTP requests;
  search requests always retain their active search deadline.

The native CLI provider in `llm/providers/native_cli_provider.py` authorizes
one exact `REFLEXIO_NATIVE_CLI_MODEL` target through `llm/_native_model_ref.py`.
The reference owns host and optional physical-model selection; host-only means
the CLI's configured default. Registration and binary availability grant no
account access. Parent preparation, worker and provider entry enforce the same
operator target; wrapped rejection cannot unlock HTTP fallback. Requested
references never establish served-model provenance. OpenClaw and explicitly
configured optimizer scripts retain independent authority. See the
[native selection and explicit upgrade guide](../../docs/native-cli-model-selection.md).

**Features**:

- Uses LiteLLM for multi-provider support (OpenAI, Claude, Azure, OpenRouter, Gemini, custom endpoints, etc.)
- **Custom endpoint support**: `CustomEndpointConfig` (api_key, api_base) supplies completion credentials (never embedding credentials); the existing client/request and organization role settings own model selection
- **Gemini support**: Model names with `gemini/` prefix route through Google Gemini; API key from `api_key_config.gemini`
- **OpenRouter support**: Model names with `openrouter/` prefix (e.g., `openrouter/openai/gpt-6-luna`) route through OpenRouter; API key from `api_key_config.openrouter`
- **Z.ai support**: `zai/*` completions default to the coding endpoint at `https://api.z.ai/api/coding/paas/v4` unless a custom endpoint or per-call `api_base` overrides it. Z.ai structured output uses a guarded schema instruction plus JSON-object mode; tool turns leave `response_format` unset and validate the terminal result locally.
- API keys read from environment variables (OPENAI_API_KEY, ANTHROPIC_API_KEY) or `ApiKeyConfig`
- Interface: `generate_response()`, `generate_chat_response()`, `get_embedding()`
- `get_completion_request_contract()` resolves the actual primary route, role,
  selected generation fields and output cap without dispatch. The ten primary
  fields preserve `None` for absent values; `generation_policy_digest` binds built
  every remaining actual built generation parameter (including tools, schema
  controls and native extensions) by canonical hash, without returning sensitive
  custom data. Messages, credentials/headers, observations and dispatch timeout/
  retry controls are excluded; callers bind those separately when relevant.
  Non-JSON policy values and nonfinite numbers are rejected, never stringified.
  Legacy hashes can explicitly select the ten fields. API keys
  and messages are excluded; endpoint URLs may contain credentials, so the
  descriptor is internal and must not be logged or exposed.
- MiniMax-M3 direct OpenAI calls normalize generic `thinking=True` / Anthropic
  `type=enabled` to MiniMax's `type=adaptive`, including `extra_body` overrides.
  Explicit `adaptive` and `disabled` remain intact; other models are unchanged.
  The installed LiteLLM adapter is exercised offline with captured HTTP bodies.
  See [MiniMax thinking control](https://platform.minimax.io/docs/api-reference/text-openai-api).
- Provider timing uses the existing optional health sink:
  `reflexio.health.llm.provider.duration` (seconds), with bounded `phase` and
  `outcome` labels. `admission` measures permit wait; `execution` measures the
  admitted caller through its scope exit (including dispatch/response handling,
  not pure provider compute); `retirement` measures capacity retained after that
  exit until the final underlying worker releases it. Retirement is near zero
  for synchronous completion. The three phases are sequential per attempt;
  outer LLM request/worker durations include them and must not be added to them.
  Retries/fallbacks each enter the same owner. No models, arguments, tenant IDs
  or credentials become labels; no tracing or capacity policy is enabled.
- `get_completion_model_ladder()` returns an immutable ordered tuple from the
  native generation resolver, applying role precedence, custom endpoint pinning
  and fallback deduplication. Pass the same effective overrides as generation;
  `fallback_models=None` uses configured fallbacks, while `[]` disables them,
  matching public chat generation. Its length counts transport rungs, not
  repair/retry attempts. Both
  descriptors resolve configuration only and never call providers.
- **Structured Outputs**: Supports Pydantic models via `response_format` parameter
- **Structured-output repair**: `generate_chat_response(..., response_format=..., structured_output_validator=...)` opts a call into bounded corrective repair. The validator receives the parsed Pydantic object and returns semantic errors; an empty list means valid. Opted-in calls repair malformed, blank, and semantically invalid outputs with one same-model corrective follow-up. If that still fails and `REFLEXIO_LLM_FALLBACK_MODELS` has an eligible network fallback, one final corrective turn is sent to the first eligible fallback model. Exhaustion raises `StructuredOutputRepairError` with the latest raw response and validation errors for programmatic handling; `parsed_output` is the most recent attempt that parsed at all, which may be an earlier attempt when the final response fails parsing — do not treat it as metadata of the latest raw response. Exception text does not include raw output.
- **Two-level retry model**: transport failures/timeouts walk a reflexio-owned per-rung fallback ladder within a generation turn (`num_retries=0`, primary then configured fallbacks) — the client rebuilds request params for each rung itself rather than delegating to LiteLLM's native `fallbacks` kwarg. Structured-output repair is across turns and is opt-in via `structured_output_validator`. Callers without a validator keep their single same-model parse retry, and that retry is **corrective whenever the parse failure carried validation errors**: the rung's original messages plus a bounded turn naming the failing field paths and pydantic error tags (`decision: missing`, `manifest_role: extra_forbidden`, ...). It never echoes the model's own output — unlike the validator path's repair turn — and it re-keys `extra_headers["Idempotency-Key"]` via `structured_output_repair_idempotency_key` so a provider honouring the header cannot replay the rejected answer. The validator path's repair turn is re-keyed the same way, being a strictly larger change to the request. A parse failure that names nothing — the deliberate "appears truncated" diagnostic — still re-issues identically, key included: its params are rebuilt from the caller's kwargs rather than reusing the dict attempt 1 handed the transport, so a provider that wrote its own `Authorization`/`Content-Type` into that dict cannot have them re-sent as caller intent. A `provider_request_guard` can recognise the corrective shape with `is_structured_output_correction_turn`.
- **Semantic failure diagnostics**: caller-authored validator messages may contain
  arbitrary model or customer text. Exhaustion logs include the failure kind,
  `semantic_error_count` and `semantic_error_categories`, never those messages.
  A category is the fixed rule identifier a validator attaches by returning a
  `CategorizedValidationMessage` (`_litellm_types.py`); a plain string logs as
  `uncategorized`. Full semantic errors remain on the typed exception and in
  corrective repair requests; typed parse diagnostics retain their existing
  content-free rendering.
- **Fallback model dual role**: `REFLEXIO_LLM_FALLBACK_MODELS` now controls both transport availability and the optional final structured-output repair escalation. Entries are comma-separated LiteLLM model names; `local/*` entries and self-references are ignored for chat fallback. Operators should order the first eligible network model as the preferred repair escalation target. A smaller fallback is acceptable because escalated output must still pass schema parsing and the caller's semantic validator. Fallback models may mix providers/transports freely — reflexio rebuilds request params (structured-output strategy, `api_base`, per-rung timeout) for each rung, so a native-JSON-schema primary can fall back to a prompt-backed provider without restriction.
- **Provider circuit**: `provider_circuit.py` keeps one breaker per route (model, endpoint and a one-way credential digest) per process, so one account's or endpoint's outage never blocks another's. Five provider-availability failures in a row (connection error, rate limit, overload, saturated provider cap, or a timeout of a call allowed at least 60 s; a short caller budget expiring is not outage evidence) open it; while open, calls fail fast with `ProviderCircuitOpenError` and nothing is sent. After the open period (60 s, doubling per failed probe up to 30 min) one probe call is admitted; any success closes it. Durable workers ask `classify_llm_failure(exc)` in `failure.py` (the charging invariant, listed with every allowance it governs in the `provider_circuit.py` docstring): a provider failure carries its route (`circuit_route`), and only that route's breaker decides: open (verdict `OutageWait(delay_seconds)`), the failed window, resumed run or finalization waits for the next probe without spending a retry attempt; closed, the provider serves other calls there, so the failure is the item's own and is charged. A saturated local cap or a breaker refusal sent nothing, so it waits uncharged (`OutageWait(0.0)` while the breaker is closed). The tool loop keeps the provider failure on its result (`ToolLoopResult.error`, runtime-only) and extractors chain it, so a failure inside an agent's own turn is recognised too; such a turn spends no overflow-child step, and a resumed run stays `RESUMING` rather than terminal `FAILED`. An overflow or package window reserves each dispatch in its durable attempt journal (128 physical attempts, per-stage package caps, the reconciliation allowance) before sending it; a reserved dispatch that fails while its route's breaker is open returns that attempt (`released_attempt_id`), so outage probes never exhaust the journal. Every other dispatch stays charged, answered or not. Refused calls are not dispatched and record nothing. Such failures are not counted in `llm.failures` (`llm.requests` records `outcome=provider_unavailable`). An outage lasting 30 minutes is reported once per process as the `llm.provider_unavailable` anomaly, and its end as `llm.provider_recovered`.
- **Generation timeout authority**: completion params use an explicit per-call timeout, otherwise the client configuration timeout, for every model. Provider-specific code cannot raise a caller's budget. The existing enclosing deadline and fallback walk still clamp remaining time; the separately configured hard-timeout teardown grace remains supported.
- **Provider concurrency admission**: `_provider_concurrency.py` holds a semaphore permit for each resolved provider until the underlying call and any retiring isolated worker finish. `_litellm_subprocess.py` reaps abandoned workers while retaining that permit, without fixed cleanup waits on caller latency; see [worker ownership](../../docs/completion-worker-ownership.md). `REFLEXIO_LLM_PROVIDER_CAPACITY=16,openai=4,zai=2` sets the default and named-provider capacities together. Runtime startup validates the loaded policy before serving. Migrate the retired default and provider override assignments to this one setting before upgrading. The default is 8 when no policy is supplied. Restart the process to change active capacity. Preserve the old task settings with older rollback images, which require their original bindings. Saturation raises `ProviderCapSaturatedError` within the remaining admission budget without dispatching; generation may advance to an independently admitted fallback. The former `REFLEXIO_LLM_FAIL_CLOSED_PROVIDERS` assignment is rejected, including blanks: remove it and configure the existing capacities. Unresolvable provider identities retain their existing uncapped behavior; this does not claim a process-wide cap over unknown providers.
- Return types: `str` for text, or `BaseModel` for Pydantic models

**Usage**:
```python
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig

# Create client
config = LiteLLMConfig(model="gpt-4o-mini")
client = LiteLLMClient(config)

# Text response
response = client.generate_response("Hello")  # Returns str

# Structured output with Pydantic model
from pydantic import BaseModel


class Answer(BaseModel):
    result: int


response = client.generate_response(
    "What is 2+2?", response_format=Answer
)  # Returns Answer instance
```

**Rules**:

- **ALWAYS use `LiteLLMClient`**, never import `OpenAIClient` or `ClaudeClient` directly
- **ALWAYS use Pydantic models** for structured outputs (dict-based schemas are not supported)

## Prompts


**Directory**: `prompt/`

**Detailed Documentation**: See [`prompt/prompt_bank/README.md`](prompt/prompt_bank/README.md) for the versioned template system.

Key components:

- `prompt_manager.py`: PromptManager for loading and rendering
- `prompt_bank/`: Templates by prompt ID with versioned `.prompt.md` files and YAML frontmatter

**Pattern**: Access via `request_context.prompt_manager.render_prompt(prompt_id, variables)`

## Site Variables


**Directory**: `site_var/`

**Detailed Documentation**: See [`site_var/README.md`](site_var/README.md) for model/retrieval defaults and the retired rollout-policy adoption path.

| File | Purpose |
|------|---------|
| `site_var_manager.py` | SiteVarManager with a per-instance cache - loads JSON/TXT configs |

Pending tools require a positive `pending_tool_call_config.pending_ttl_seconds`; zero disables new calls. Shared admission in
`services/extraction/pending_tool_admission.py` protects fresh and resumed tool
construction. Legacy non-neutral rollout files require explicit org-policy
adoption; no constant enabled flag replaces their resolver.

Access retrieval defaults with `SiteVarManager().get_site_var(key)`. Model selection uses organization configuration and provider defaults.

## Services


**Directory**: `services/`

**Detailed Documentation**: See [`services/README.md`](services/README.md) for the per-directory file index across generation, evaluation, async extraction, search, and persistence.

**Service Boundary**: The service layer owns LLM orchestration, extraction, evaluation, optimization, search preparation, storage access, and long-running operation state. API endpoints should validate/authenticate requests, build `RequestContext`, and delegate into `Reflexio` or focused service helpers rather than embedding business logic.

**Encapsulated Components**:

- **Publish pipeline**: `generation_service.py` coordinates interaction persistence, profile generation, playbook generation, and deferred evaluation scheduling.
- **External source admission**: `services/external_admission.py` defines the optional library-only transaction participant. Its claim and receipt writes join the canonical storage commit scope; exceptions roll back all writes. Exact replay returns original IDs before embedding preparation and without repeating evaluation scheduling; a miss is fenced again at final admission. Final admission rechecks current stall policy, honors explicit stall overrides, and returns the warning matching that policy. The default publish API is unchanged.
- **Profile memory**: `profile/` extracts, deduplicates, and applies user profile updates.
- **Playbook memory**: `playbook/` extracts and consolidates user playbooks, durably schedules bounded same-version aggregation, and reconstructs aggregation change logs from lineage.
- **Evaluation**: `agent_success_evaluation/service.py`, `agent_success_evaluation/runner.py`, `agent_success_evaluation/scheduler.py`, `agent_success_evaluation/components/evaluator.py`, `shadow_comparison/`, and `evaluation_overview/` handle session grading, per-turn shadow verdicts, regeneration jobs, and dashboard-facing rollups.
- **Durable learning queue**: `durable_learning/scheduler.py` and `durable_learning/worker.py` drain configured windows from admitted streams and report cursor coverage through `GET /api/learning_status`.
- **Async clarification**: `extraction/` manages resumable agent runs, pending tool calls, and prior-answer search. Matching requests attach until the question expires. Saved base and per-tool `dedup_cache_seconds` values are obsolete. Resolved answers retain their own reuse lifetime.
- **Search preparation**: `pre_retrieval/` and `unified_search_service.py` handle query reformulation, document expansion, embeddings, and cross-entity search orchestration.
- **Retrieval experiments**: `retrieval_experiment.py` owns deterministic organization/experiment/user assignment, publish-attribution validation, and session-outcome metrics with user-clustered confidence intervals. Search routes bypass retrieval for holdout but return assignment metadata; publish persists only the experiment ID and assigned arm.
- **Integrations**: `braintrust/` handles Braintrust export/sync.
- **Lineage**: `lineage/` resolves active records across superseded chains and schedules tombstone garbage collection for profile/playbook storage.
- **Governance**: `governance/` defines subject-reference contracts and retention/barrier policy helpers used by storage and lineage paths.
- **Persistence/config**: `storage/`, `configurator/`, and `operation_state_utils.py` provide storage abstractions, config loading, locks, bookmarks, progress, and cancellation.
- **Usage metering**: `metering_events.py` converts learning/search signals into optional `usage_events` without importing enterprise types; `services/search_metering_worker.py` keeps search-side writes off the customer response path with a bounded, fail-open process-local queue.

### Orchestrator


**File**: `generation_service.py` - GenerationService

Automatic publish flow:
1. Prepare embeddings, then atomically admit interactions and wake `(org_id, user_id)` work through `durable_learning/admission.py`.
2. Background workers extract configured windows and commit outputs, cursor coverage and effect receipts under a renewable user lease.
3. Schedule deferred agent success evaluation when `session_id` is present.

`generation_service.py` also owns manual generation. Manual and resumed extraction
share the automatic worker's user lease. Provider retry/fallback remains in the
existing extractor stack; HTTP waiting does not own an extraction slot.

Called by API endpoints via `Reflexio`

Agent attribution belongs to the request, not the host process. The shared
`reflexio.defaults.resolve_agent_version` keeps an explicit caller label or the
historical `agent-v0` sentinel when publishing omits one. CLI filtering and
regeneration still require explicit targets. `REFLEXIO_AGENT_VERSION` is retired
and rejected, including blank assignments; use the existing `agent_version`
request/SDK-call field or CLI `--agent-version` and remove the assignment.
Committed requests retain their original identity on replay even after a
software default changes; explicit conflicting retry labels remain conflicts.

**Profile Timeout Troubleshooting**:

- Inspect `services/profile/components/extractor.py` and `llm/litellm_client.py` for generation and provider timeout handling.
- Look for structured events in logs:
  - `event=profile_extract_llm_start` / `event=profile_extract_llm_end`
  - `event=llm_request_start` / `event=llm_request_end`
  - `event=profile_extract_failed`
- If all extractors fail for a user during rerun/manual operations, the user is now marked in `failed_user_ids` instead of silently completing with zero generated items.

### Base Infrastructure


- `base_generation_service.py`: Stable `BaseGenerationService` import surface plus service-specific orchestration hooks (parallel extractor execution via ThreadPoolExecutor, `EXTRACTOR_TIMEOUT_SECONDS = 300` per-extractor safety timeout)
- `base_generation/`: Mixins for batch progress, config filtering, extraction lifecycle, should-run prechecks, status transitions, and usage billing that keep `base_generation_service.py` navigable without changing caller imports
- `extractor_config_utils.py`: Shared utility for filtering extractor configs by request source
- `extractor_interaction_utils.py`: Per-extractor utilities for stride_size checking and source filtering
- `operation_state_utils.py`: Centralized `OperationStateManager` for all `_operation_state` table interactions (progress tracking, concurrency locks, extractor/aggregator bookmarks, simple locks)
- `deduplication_utils.py`: Shared utilities for LLM-based deduplication (used by ProfileConsolidator and PlaybookConsolidator)
- `service_utils.py`: Utilities (`construct_messages_from_interactions()`, `format_interactions_to_history_string()` (prepends tool usage info when `tools_used` is present), `log_model_response()` for colored LLM response logging)

**Operation State Management** (via `OperationStateManager` in `operation_state_utils.py`):

`POST /api/cancel_operation/{operation_id}` requires a UUID and a named generation
service (`CancelOperationAttemptRequest`). It targets only that admitted attempt
in the authenticated scope, using the existing owner fence. A distinct route
makes older servers reject exact cancellation instead of ignoring a body field.
Use `GET /api/generation_operations/{service_name}` for a read-only observation.
Unlike the legacy status endpoint it performs no age-based recovery. Progress
metadata can say FAILED while a worker still runs; `finished_operation_id`
records the owner that finalized execution (or acknowledged its fatal failure).
Exact cancellation remains possible until that owner acknowledgement exists.
An accepted cancellation is cooperative; wait for the matching completion ID.
Poll the exact operation-ID route after cancellation. Admission atomically
creates a durable execution record; only that admitted worker can finalize it.
A displaced worker can acknowledge its own completion without changing its
successor's progress. Releasing the execution record's write ownership makes
completion immutable and supplies `finished_operation_id` in read responses.
Records retain counters and IDs, not user/filter payloads or identifier lists.
They remain in project operation-state storage without a new expiry setting;
absent evidence never means completed execution. Pre-upgrade progress without
an execution record fails closed on the read-only current-operation route.

- Centralized manager for all `_operation_state` table interactions with 6 use cases:
  1. **Progress tracking**: Rerun + manual batch operations (key: `{service}::{org_id}::progress`)
  2. **Concurrency lock**: Atomic lock with request queuing (key: `{service}::{org_id}[::scope_id]::lock`)
  3. **Extractor bookmark**: Track last-processed interactions per extractor (key: `{service}::{org_id}[::scope_id]::{name}`)
  4. **Aggregator bookmark**: Legacy aggregator bookmarks; active incremental aggregation uses `storage_base/playbook/_aggregation.py`
  4b. **Cluster fingerprints**: Track cluster membership fingerprints for change detection (key: `{service}::{org_id}::{name}[::version]::clusters`)
  5. **Simple lock**: Non-queuing lock for cleanup operations
  6. **Cancellation**: Cooperative cancellation for batch operations (`request_cancellation()`, `is_cancellation_requested()`, `mark_cancelled()`). Uses separate DB row (key: `{service}::{org_id}::cancellation`) to avoid lost-update race conditions with progress updates.
- Stale lock timeout: 5 minutes (assumes crashed if lock held longer)
- Automatic, manual, and resumed extraction share `durable_learning/user_lease.py` ownership. Operation-state locks/bookmarks remain for their scoped legacy and batch workflows; they are not the automatic stream scheduler.

### Profile Generation


**Directory**: `services/profile/`

Key files:

- `service.py`: Service orchestrator and profile persistence/finalization
- `components/extractor.py`: Extractor that generates profile updates
- `components/consolidator.py`: Consolidates newly extracted profiles against existing DB profiles using LLM
- `lifecycle.py`: Source-backed storage permission, inherited origin/ancestry and fixed 30-day attention math; no guessed lifetime authoring.
- `lifecycle_deadlines.py`: Exact-payload erasure and due-deadline publication through storage-owned reads/locks/deletion. The service preserves serialized authority and observes execution time inside the writer transaction.
- `services/profile/committed_output.py`: committed-only legacy profile output reader; preserves saved fields while new authoring stays TTL-free.
- `attention.py`: Bounded owner-scoped access snapshots and final-response acceptance callbacks. Actual-access evidence is separate from profile facts; metadata is excluded from embedding text.

New ordinary profiles use the infinity compatibility marker. Legacy profiles keep
their existing visibility bounds and receive neutral attention when origin is
unknown; mixed merges do not invent a new origin or deletion permission. Both
SQLite and enterprise storage implement the same lifecycle/access contracts under
their existing resource and transaction owners. Individual payload erasure can
leave content-free access history needed by surviving descendants; whole-subject
erasure clears it. No candidate/baseline router or alternate engine is retained.

**Flow**: Interactions → ProfileExtractor (extraction-only) → ProfileConsolidator (deduplicates new vs existing DB profiles) → ProfileGenerationService → Storage

**Generation Modes** (detailed comparison):

| Aspect | Regular | Rerun | Manual Regular |
|--------|---------|-------|----------------|
| **Trigger** | Auto (on publish) | Manual (API) | Manual (API) |
| **Stride Check** | Yes (skips if below threshold) | No (always runs) | No (always runs) |
| **Interactions** | Window-sized (last k) | Window-sized (last k) | Window-sized (last k) |
| **Time Range Filter** | No | Yes (optional start/end) | No |
| **Pre-processing** | None | None | None |
| **Existing Profile Context** | All profiles loaded | Only PENDING profiles loaded | All profiles loaded |
| **Output Status** | CURRENT | PENDING | CURRENT |
| **Scope** | Single user | Batch (all matching users, with progress) | Batch (all/single user, with progress) |
| **Use Case** | Normal operation | Test prompt changes | Force regeneration |

**Note**: All modes use `window_size` (per-extractor override or global). The key difference is that Regular checks stride_size before running, while Rerun/Manual always run. When no window is configured, rerun/manual falls back to `k=1000`.

**Constructor Flags** (`ProfileGenerationService`):

- Manual generation and reruns use `auto_run=False`, independently of automatic cadence. Zero workspace `profile_stride_size` holds new automatic profile work.
- `output_pending_status`: Set output profiles to PENDING status (default: False)

**Profile Versioning Workflow**:

Users can regenerate and manage profile versions using a four-state system:

1. **CURRENT** (status=None): Active profiles shown to users
2. **PENDING** (status="pending"): Newly generated profiles awaiting review
3. **ARCHIVED** (status="archived"): Previous version of profiles
4. **ARCHIVE_IN_PROGRESS** (status="archive_in_progress"): Temporary status during downgrade operation

**Rerun Workflow**:
```
1. Rerun Generation → Creates PENDING profiles (existing CURRENT unchanged)
2. Review PENDING → Compare new vs current profiles
3. Upgrade → CURRENT→ARCHIVED, PENDING→CURRENT, delete old ARCHIVED
4. OR Downgrade → CURRENT→ARCHIVED (restore previous version), ARCHIVED→CURRENT (swap)
```

**Upgrade Process** (3 atomic steps):
1. Archive all CURRENT profiles → ARCHIVED
2. Promote all PENDING profiles → CURRENT
3. Delete all old ARCHIVED profiles

**Downgrade Process** (3 atomic steps):
1. Mark all CURRENT profiles → ARCHIVE_IN_PROGRESS (temporary)
2. Restore all ARCHIVED profiles → CURRENT
3. Complete archiving: ARCHIVE_IN_PROGRESS → ARCHIVED

**Use Cases**:

- Test prompt changes without affecting production profiles
- Review AI-generated updates before deployment
- Rollback to previous profile version if needed

### Playbook Extraction


**Directory**: `services/playbook/`

**Detailed Documentation**: See [`services/playbook/README.md`](services/playbook/README.md) for detailed component documentation.

Key files:

- `service.py`: Service orchestrator
- `components/extractor.py`: Extractor that extracts user playbooks
- `aggregation_trigger.py` / `aggregation_scheduler.py`: Durably signal, claim, lease, and retry bounded per-version aggregation work
- `components/aggregator.py`: Matches same-version centroids, clusters unmatched residuals, and generates agent playbooks
- `components/consolidator.py`: Reconciles newly extracted playbooks against existing DB playbooks using LLM
- `review_service.py`: Re-reviews current user playbooks selected by created-at bounds and commits each completed decision newest-first

**Flow**:

- Interactions → PlaybookExtractor (extraction-only) → PlaybookConsolidator (consolidates new vs existing DB playbooks) → UserPlaybook (with optional `blocking_issue`) → Storage
- UserPlaybook write → durable hourly-coalesced signal → PlaybookAggregationScheduler → fixed-page invalidation drain → same-version centroid match → one current-agent-plus-bounded-delta refresh per changed cluster → bounded residual clustering → AgentPlaybook → Storage
- SDK background aggregation → `POST /api/playbook_aggregation_operations` → queued administrative full rerun on durable storage
- `POST /api/run_playbook_aggregation` → durable administrative full rerun with the existing blocking result on supported storage and configs. Legacy direct execution and report-only review require immediately available capacity.

`reflexio.durable_learning_policy` shares the aggregation timing resolvers.
`REFLEXIO_AGGREGATION_MIN_INTERVAL_SECONDS` selects the drained-cycle delay
(default 3600 positive integer seconds), within signed-64-bit epoch headroom.
The worker owns when queued work can execute. The blocking HTTP endpoint waits
for the receipt within the normal request lifetime. Remove
`REFLEXIO_AGGREGATION_CONCURRENCY_TIMEOUT_SECONDS` from launch files and
deployment environments. A stale assignment has no effect on startup or admission.

**Tool Analysis**: PlaybookExtractor reads `tool_can_use` from root `Config` and passes it to prompts for tool usage analysis and blocking issue detection.

**Rerun Behavior**: Groups interactions by `user_id` for per-user playbook extraction (fetches all users, then processes each user's interactions together)

**Durable Playbook Aggregation** (`aggregation_scheduler.py`, `components/aggregator.py`):

Automatic aggregation never rescans the full corpus. Each fenced unit admits
undisposed CURRENT rows, batches compatible rows by same-version agent-playbook
centroid, regenerates each changed agent playbook once from its current text plus
at most 100 newest delta members, attaches the complete delta, and clusters only
unmatched residuals. The replacement embedding
becomes the next centroid. A drained version uses the configured one-hour
minimum; new writes preserve that due time and coalesce, while unfinished backlog
continues promptly. `REFLEXIO_MAX_CLUSTERING_PLAYBOOKS`
is the scheduled unit budget and the administrative rerun safety cap, not a
maximum supported corpus size. See the [playbook service map](services/playbook/README.md)
for storage contracts and failure dispositions.

**Change Log Tracking**: The legacy `playbook_aggregation_change_logs` table is retired (Track B, 2026-06-24) — the aggregator no longer writes it. The change-log view served by `GET /api/playbook_aggregation_change_logs` is reconstructed on demand from `lineage_event` rows via `reconstruct_playbook_aggregation_change_log` (`lib/_agent_playbook.py`): each run's `op=aggregate` events form the "added" side and its `status_change→superseded` events form the "removed" side, grouped by `request_id`. Per-row `updated` pairing is not reconstructed (`updated_agent_playbooks=[]`, a tolerated parity delta).

**Generation Modes** (detailed comparison):

| Aspect | Regular | Rerun | Manual Regular |
|--------|---------|-------|----------------|
| **Trigger** | Auto (on publish) | Manual (API) | Manual (API) |
| **Stride Check** | Yes (skips if below threshold) | No (always runs) | No (always runs) |
| **Interactions** | Window-sized (last k) | Window-sized (last k) | Window-sized (last k) |
| **Time Range Filter** | No | Yes (optional start/end) | No |
| **Pre-processing** | None | Deletes existing PENDING user playbooks | None |
| **Output Status** | CURRENT | PENDING | CURRENT |
| **Scope** | Single user | Batch (all matching users, with progress) | Batch (all/single user, with progress) |
| **Use Case** | Normal operation | Test prompt changes | Force regeneration |

**Note**: All modes use `window_size` (per-extractor override or global). The key difference is that Regular checks stride_size before running, while Rerun/Manual always run. When no window is configured, rerun/manual falls back to `k=1000`.

**Constructor Flags** (`PlaybookGenerationService`):

- Manual generation and reruns use `auto_run=False`, independently of automatic cadence. Zero workspace `profile_stride_size` holds new automatic profile work.
- `output_pending_status`: Set output user playbooks to PENDING status (default: False)

**User Playbook Versioning Workflow**:

Similar to profiles, user playbooks support versioning:

1. **CURRENT** (status=None): Active user playbooks
2. **PENDING** (status="pending"): Newly generated user playbooks awaiting review
3. **ARCHIVED** (status="archived"): Previous version of user playbooks

**Rerun Workflow**:
```
1. Rerun Playbook Generation → Creates PENDING user playbooks
2. Review PENDING → Compare new vs current
3. Upgrade → CURRENT→ARCHIVED, PENDING→CURRENT, delete old ARCHIVED
4. OR Downgrade → Swap ARCHIVED↔CURRENT
```

### Agent Success Evaluation


**Directory**: `services/agent_success_evaluation/`

Key files:

- `service.py`: `AgentSuccessEvaluationService`, the request-path service orchestrator (tracks run outcome flags: `last_run_result_count`, `has_run_failures()`)
- `components/evaluator.py`: `AgentSuccessEvaluator`, evaluates success at session level (all interactions as one group)
- `agent_success_evaluation_constants.py`: Output schema (`AgentSuccessEvaluationOutput`)
- `agent_success_evaluation_utils.py`: Message construction utilities
- `scheduler.py`: `GroupEvaluationScheduler` singleton - min-heap priority queue with daemon thread, defers evaluation until 10 min after last request in session
- `runner.py`: `run_group_evaluation()` - fetches all requests/interactions for a session, builds `RequestInteractionDataModel` list, runs `service.py`, then the retrieved-learning phase; returns `GroupEvaluationOutcome` (per-family statuses)
- `components/retrieved_learning_evaluator.py`: `RetrievedLearningEvaluator` - per-learning relevance/impact judges over `Interaction.retrieved_learnings`; results replace the session's `retrieved_learning_evaluation` snapshot atomically (generation + session-fingerprint fenced, see `services/storage/storage_base/retrieved_learning_state.py`)
- `services/storage/storage_base/evaluation_state_keys.py`: single source of truth for the three evaluation `_operation_state` key formats (agent-success marker, grade-on-demand cache, retrieved-learning state) shared by producers and governance erasure

**Flow**: Interactions → `agent_success_evaluation/scheduler.py` → `agent_success_evaluation/runner.py` → `agent_success_evaluation/service.py` → `agent_success_evaluation/components/evaluator.py` → `AgentSuccessEvaluationResult` → Storage → deferred `tagging/` pass when `AgentSuccessConfig.tagging_definition_prompt` is configured

**Session-Level Evaluation**: Evaluator treats one user's `request_interaction_data_models` in a session as a single conversation. Sampling rate checked once per session (not per-request). Results are keyed by `(user_id, session_id, evaluation_name)` so reused session IDs across users do not clobber each other.

**Tool Context**: Reads `tool_can_use` from root `Config` level (shared with playbook extraction).

**Shadow Comparison**: Session-level shadow comparison was retracted in F1 because multi-turn shadow content suffers from trajectory contamination (turn 2+ user messages react to the regular response, not the shadow). The `regular_vs_shadow` field on `AgentSuccessEvaluationResult` is preserved as a nullable historical column but is always `None` on newly produced rows. Per-turn shadow comparison is scheduled from the publish path whenever an assistant interaction carries `shadow_content`; it lives in a dedicated `services/shadow_comparison/` judge that writes verdicts to a separate table, independent of session-level evaluation sampling.

### Durable Learning Queue

**Directory**: `services/durable_learning/`

Key files:

- `admission.py`: Atomic publish admission and eligibility snapshots.
- `scheduler.py` / `worker.py`: Always-on discovery, bounded worker turns and renewable user leases.
- `window_disposition.py`: `classify_window_failure(exc)` returns the one verdict for a failed window (`YieldTurn`, `DeferSetup`, `Suspend`, `Recompute`, `HoldInput`, `ProviderWait`, `Retry`), in that precedence; `worker.py` executes it. Provider outages come from `classify_llm_failure`, and the chain is read through `exception_chain`.
- `user_lease.py`: The execution owner's shared context and live fencing. Native adapters use `current_user_work_token(storage)` to bind transaction-local ownership for the exact storage instance; absent or unrelated contexts return `None`, while a cancelled matching owner raises. The token does not replace the live database fence and must never be logged or retained beyond the transaction. Legacy playbook runs with a missing user binding acquire the proven user ID atomically with their execution claim only after all original interaction and request ownership is verified under source locks.
- `discovery.py`: Fixed `WorkDiscovery` turn/expiry facts. Iteration retains the execution-org provider contract; the shared scheduler consumes expiry separately. Partial reads retain both known sets and their original cause without declaring idle.
- `expiry.py`: Bounded housekeeping on the shared scheduler thread, outside user/model admission. Original-project APP expiry revalidates one metadata descriptor and advances a finite private sweep even on opt-out/refusal; failure in one org does not stop another.
- `storage/storage_base/_pending_tool_expiry.py`: Canonical metadata-only question selection and narrow, atomic APP question/dependency expiry. It never sweeps unrelated runs or changes executing run phases, attempts, ownership or output.
- `resume_selection.py`: Admitted user/class opportunities with route-bound fleet inspection and persisted per-user cursors. Successful APP adoption and private progress commit together under the actual user lease; owned resume execution reuses the same process permit. The unshipped consolidation still requires telemetry, strict generation and upgrade cutover qualification.
- `storage/storage_base/_resume_selection.py`: Canonical bounded resume predicates and fixed deferred-work SQL projection reused by per-org and enterprise batched source discovery. Metadata facts never grant execution authority. Selected recovery shares writer-backed owner observations and one exact-revision, fenced APP transition across SQLite and native storage; logical claim age is not authority.
- `storage/storage_base/transition_inventory.py`: Bounded content-free pages across execution, cursor, dependency, preparation, receipt and work metadata. Unknown attribution stays explicit; inventory alone neither authorizes a drain nor proves transition readiness.
- `window_executor.py` / `window_codec.py`: Model execution, saved outcomes and frozen window policies.
- `llm/compute_admission.py`: Independent admission callback at external text/vector dispatch; ordinary preparation binds its actual execution without changing protected provider modes.
- `learning_admission.py` / `selected_learning.py`: Typed learning roots and exact existing-work selection, composed with the normal user lease, worker and physical-compute admission. The storage-owned transition uses the existing `_operation_state` namespace, not a new schema, executor or capacity budget.
- `services/write_plan_codec.py`: Shared business-plan JSON for window outcomes and output-bound publication preparation; execution authority remains outside the payload.
- `user_lease.py`: Shared ownership for automatic, manual and resumed extraction. Its heartbeat runs in a copied caller context while retaining the exact storage object. Native SQL adapters may implement `require_learning_operation_renewal_origin()`; renewal calls it on the same transaction after the live user-work row lock and before updating the lease. The adapter owns origin validation and lock lifetime; adapters without this hook retain ordinary renewal behavior.
- `reflexio/learning_operation_protocol.py`: Passive SDK capability marker for heartbeat context propagation and the optional native renewal-origin fence. This is source compatibility metadata, not authority to change a dataset or bypass native admission.
- `waiting.py` / `local.py`: Bounded HTTP coverage waits, standalone-library recovery and post-admission scheduler wake-ups. Pending-tool resolve/answer/N/A callbacks wake the existing server or matching local-directory owner after commit; they no longer create request background resume workers. Missing/stopped owners leave persisted work for restart discovery.
- `_context_registry.py`: One ordered weak catalog for local context identity and directory liveness. Discovery uses the newest surviving handle per org/directory; collecting a newer handle reveals its live predecessor without retaining clients or growing on repeated registration.
- `server/scheduling.py`: Shared interruptible polling, with wake signals retained during a tick and bounded stop joins.
- `services/storage/storage_base/_extraction_stream.py`: Shared admission/cursor/window state machine; SQLite and enterprise PostgreSQL supply backend adapters.

**Pattern**: Success follows durable admission. Workers consume the first W eligible
interactions, then S new inputs per window, independently of request boundaries.
Model calls run outside writer transactions; outputs, cursor advancement and effect
receipts commit together under a lease fence. Incomplete tails wait for input or a
force barrier. Billing/finalization retry durably; derived dispatch remains best
effort. `GET /api/learning_status` reads required cursor coverage.

Provider-availability failures during an open provider circuit never reach the
12-attempt window ceiling: the window waits for the provider without spending an
attempt (`last_error` prefix `provider_wait:`), and the backlog clock keeps
running. Repeated configuration failures, including an incomplete checkpoint policy
mismatch, share the 12-attempt window ceiling. They park as `retry_exhausted`
with the original configuration reason in the stored error suffix. The existing
fenced recovery receipt gives a corrected configuration one more attempt without
resetting frozen evidence, output, provider quota or billing receipts; unchanged
failures park again. Immediate incompatible-output holds keep their existing
stricter recovery path. A capacity hold (`input_budget_exceeded`) is not held:
`skip_extraction_window` closes the window unlearned and unbilled under the same
lease fence, logs `event=extraction_window_skipped`, counts
`worker.windows_skipped`, and the request's learning status reports `skipped`.
The next window takes no overlap context from a skipped window. A legacy window
with no recorded owner (`org_id` NULL) is still held for the operator retire,
because closed-window history accepts such a window only in the ACK and retire
shapes. Other users and sibling extractors retain their
normal turns.

Learning transition checks serialize user-work → transition → downstream run/window
locks in short existing transactions. Every bound learning dispatch rechecks its
admitted revision before the existing preparation/debit callback; publication,
rerun preprocessing and empty/gate-false window completion recheck in their actual
business transaction. Returned outputs, usage and preparation/overflow evidence
can still be retained after sealing. Search and interaction intake remain
independent. Compatible tag-only work keeps its existing handoff/ACK contract:
tagging emits only `TagsOutput` and updates existing tags, never content, TTL or
an erased profile row. This is not an all-model quiescence claim.

The operational API is `preview_learning_work(context, run_id=... | window_id=...)`
and `run_selected_learning_work(context, selection, operation_id=...,
expected_nonce=..., expected_revision=...)`. `LearningWorkSelection` has strict
`from_dict`, `to_dict`, `fingerprint`, `eligible` and `blockers`; the result has
`to_dict` with content-free `completed`/`held` and a reason code. Preview never
claims work. Run revalidates the exact source/config/payload revision and granted
nonce/revision under the actual user owner; `ResumeSelection` cannot rotate to
another root or new queued work. Existing source-backed saved-output finalization
is supported. Generation is additionally supported for an existing profile-package
v2 window whose persisted preparation, templates, schemas, native request contracts,
source/plan/descriptor and original cursor reconstruct exactly through its existing
`ProfilePackageWindowExecutor`. The exact selected turn uses that existing executor
through the normal worker, preserves paid attempts and reuses saved receipts/output;
it never prepares a new window or selects unrelated effects. It does not enable
package execution for ordinary fleet work. V1/ordinary missing future-stage instruction
witnesses remain **held**; an extraction-only policy hash does not prove the gate
or consolidator's original contract. No generation is relabelled finalization.
Knowing a digest is not execution authority.

A compatible predecessor publisher must backport the same transition owner and
runtime fences while retaining its original authoring prompts/output schema.
Host tooling cannot add those guarantees to an unpatched frozen image, invent
missing original instructions, or treat a zero-work observation as a durable seal.
Native inventory, compatible publisher retirement and actual release qualification
remain separate requirements; local synthetic SQLite checks do not establish them.

### Async Extraction


**Directory**: `services/extraction/`

Key files:

- `extraction/resumable_agent.py`: Resumable extraction agent runtime
- `extraction/answer_inputs.py`: Run-scoped digests for freshly supplied human answers; separate from dependency consumption and execution authority
- `extraction/resume_worker.py`: Executes admitted deferred runs and selected recovery; the shared durable owner handles discovery, scheduling and renewal.
- `extraction/pending_tool_call_dispatch.py` and `extraction/prior_answer_search.py`: Tool surface and prior-answer context for async extraction agents
- `extraction/agent_run_records.py`: Persistence helpers for extraction-agent run state

**Pattern**: Synchronous profile/playbook/evaluation services still follow `BaseGenerationService`; async extraction is a shared runtime package that uses resumable agent-run records and worker scheduling so long-running or tool-mediated extraction can continue outside the request path.

### Shadow Comparison and Evaluation Overview


**Directories**: `services/shadow_comparison/`, `services/evaluation_overview/`

Key files:

- `shadow_comparison/judge.py`: Per-turn regular-vs-shadow judge
- `shadow_comparison/dispatcher.py` and `shadow_comparison/worker.py`: Publish-time dispatch and bounded background execution for shadow verdict writes
- `shadow_comparison/outcome.py`: Verdict outcome model helpers
- `evaluation_overview/service.py`: Aggregates evaluation-page metrics
- `evaluation_overview/components/hero_state.py`, `evaluation_overview/components/distribution.py`, `evaluation_overview/components/rule_attribution.py`, `evaluation_overview/components/shadow_aggregation.py`: Focused aggregation helpers
- `evaluation_overview/eval_sampler.py`: Evaluation sampling helpers that remain root-level

**Pattern**: Session-level agent success evaluation remains in `agent_success_evaluation/`; dashboard-facing rollups and per-turn shadow verdict analysis live in these companion directories.

### Braintrust

**Directory**: `services/braintrust/`

Key files:

- `braintrust/service.py`, `braintrust/client.py`: Braintrust export/sync support

**Pattern**: Braintrust is an evaluation integration around the core playbook pipeline. Keep production extraction changes in `services/playbook/`.

### Lineage


**Directory**: `services/lineage/`

| File | Purpose |
|------|---------|
| `resolve.py` | Helpers for resolving current records across supersede chains and status transitions. |
| `gc_scheduler.py` | Tombstone garbage-collection scheduler for lineage-aware storage cleanup. |

**Pattern**: profile/playbook update paths preserve lineage metadata in storage; service code asks lineage helpers to find current records rather than walking superseded chains ad hoc.

### Query Reformulator


**File**: `services/pre_retrieval/_query_reformulator.py` - `QueryReformulator`

Reformulates user search queries into clean, normalized natural language for improved search recall. Resolves conversation context, expands abbreviations, fixes grammar. Enabled per-request via `enable_reformulation` parameter.

- Uses `llm_config.pre_retrieval_model_name`, the configured gateway generation model, or a provider-specific default
- Supports conversation-aware reformulation via `conversation_history` (list of `ConversationTurn`)
- Plain-text LLM output with robust extraction/validation
- Falls back to original query on any failure
- Prompt: `prompt_bank/query_reformulation/`

### Unified Search Service

Recency ranking uses `REFLEXIO_SEARCH_RECENCY_POOL_SIZE` for admission and
candidate capacity: zero disables its scored retrieval, overfetch and ranking;
positive values enable it (default 20). Both penalty scales remain configurable.
Remove the retired `REFLEXIO_SEARCH_RECENCY_ENABLED` assignment; see the
[configuration upgrade guide](../../docs/configuration-upgrade.md).


**File**: `services/unified_search_service.py` - `run_unified_search()`

Searches across all entity types (profiles, agent_playbooks, user_playbooks) in parallel via a two-phase approach:

- **Phase A**: Query rewriting + embedding generation (parallel via ThreadPoolExecutor)
- **Phase B**: Entity searches across all types (parallel via ThreadPoolExecutor, 3 workers)

Pre-computed embeddings passed to storage methods via `query_embedding` parameter to avoid redundant embedding calls. Phase A gets the query vector from `services/retrieval/query_embedding.py` (`embed_query()`), which owns the query-vector cache and the budgeted embedder call.

### Storage

SQLite storage preparation gives each embedding and expansion task its own copy
of the caller's context. Existing model deadlines and correlation scope survive
the thread handoff; task-local mutations remain isolated. Preparation adds no new
deadline or cancellation policy and retains its existing waits and cleanup.

**Directory**: `services/storage/`

| File | Purpose |
|------|---------|
| `storage_base/` | BaseStorage interface split by domain. Legacy facades (`_profiles.py`, `_playbook.py`, `_agent_run.py`, etc.) preserve imports while subpackages (`profiles/`, `playbook/`, `agent_run/`, `governance/`) hold focused abstract store contracts. |
| `sqlite_storage/` | SQLite-backed implementation split across matching facades and subpackages (`profiles/`, `playbook/`, `agent_run/`, `governance/`, `base/`), including governance-aware retention/barrier handling, lineage/tombstone support, and durable incremental playbook-aggregation state. |
| `governance_validation.py` | Shared validation helpers for subject references and governance contracts before storage writes. |
| `retention.py`, `retention_mixin.py` | Data retention and cleanup helpers |
| `constants.py`, `error.py` | Storage constants and shared errors |

`sqlite_storage/_learning_policy_authority.py` also owns the explicit
`reflexio data upgrade-local` operation. It uses an existing-only metadata
connection and the inspectable `_historical_schema_70daf32c.json` contract,
never the normal constructor or business migrations. Unknown schema, scope,
independent work and financial debt remain held. See developer.md's learning
policy authority section for its stopped-host prerequisite and bounded cohort.
The exact unclaimed explicit-path predecessor additionally requires `--org-id`
to select its namespace; it never infers ownership or overrides a retained claim.
The existing identity owner writes that claim in the same transaction as policy
publication, after all scope and closure checks.

SQLite bootstrap executes the base schema in one explicit transaction, avoiding
a durable commit per CREATE statement. A base-schema failure rolls back that
transaction so startup can retry; legacy upgrade ordering and later migration
helpers retain their own boundaries. WAL and synchronization settings are unchanged.

Publication cutover in `sqlite_storage/_publication_receipts.py` preserves inert
ordinary terminal history and recognizes the normal server's original v1 window
owner. Admission does not finish parents, acknowledge finances, reset journal
quota or bypass source/policy validation. Pending window delivery remains with
`durable_learning/window_executor.py`; already acknowledged erased windows retain
their original history without new financial events. Unknown ownership, ambiguous
receipts and erased pending summaries without the original run binding still
refuse. Explicit-only v2 package execution retains its separate owner and normal
worker refusal. Synthetic predecessor fixtures and provenance live under
`tests/fixtures/legacy_publication_v1/`; current-owner regressions are in
`tests/server/services/storage/test_legacy_publication_upgrade_integration.py`.

**Pattern**: **NEVER import storage implementations directly** - Always use `request_context.storage`

**Key Methods**:

- CRUD: profiles, interactions, playbooks, results, requests, playbook aggregation change logs
- `get_sessions(offset, top_k, session_id)` → `dict[str, list[RequestInteractionDataModel]]` (groups by session_id; paginates per-session — `top_k`/`offset` count sessions, and each returned session includes all of its requests)
- `get_rerun_user_ids(user_id, start_time, end_time, source, agent_version)` → `list[str]` - Get distinct user IDs matching filters for rerun workflows (pushes filtering to storage layer)
- `get_agent_playbooks(status_filter=..., playbook_status_filter=...)` - Filter by playbook status and approval status
- `save_agent_playbooks()` → returns `list[AgentPlaybook]` with `agent_playbook_id` populated (callers can ignore return)
- Selective playbook operations (used by cluster change detection):
  - `archive_agent_playbooks_by_ids(agent_playbook_ids)` - Archive specific agent playbooks by ID (skips APPROVED)
  - `restore_archived_agent_playbooks_by_ids(agent_playbook_ids)` - Restore archived agent playbooks by ID
  - `delete_agent_playbooks_by_ids(agent_playbook_ids)` - Delete agent playbooks by ID
  - `delete_user_playbooks_by_ids(user_playbook_ids)` - Delete user playbooks by ID
- Vector search via LiteLLMClient embeddings
- Operation state: `get_operation_state()`, `upsert_operation_state()`, `get_operation_state_with_new_request_interaction()`, `try_acquire_in_progress_lock()`
- All operation state interactions are managed through `OperationStateManager` (in `operation_state_utils.py`)
- Profile status: `Status` enum (CURRENT=None, PENDING, ARCHIVED)

### Configurator


**Directory**: `services/configurator/`

Key files:

- `configurator.py`: DefaultConfigurator - loads the current JSON config and creates storage
- `local_file_config_storage.py`: Read-only existing-file loads, exclusive first initialization and explicit atomic replacement
Existing local configuration files retain their bytes, permissions, inode and modification time during reads.
Obsolete configuration names are rejected during normal constructors, reads and
writes, including when a canonical name is also present. Historical translation
exists only in explicit upgrade operations. Invalid JSON, unsupported backends
and invalid policy fail without substituting
defaults. Use `reflexio config upgrade-file old.json --output canonical.json` for
an explicit canonical copy while retaining the original. Full `save_config`
remains an explicit typed replacement. First initialization publishes a complete
file exclusively; a concurrent creator wins instead of being overwritten.

**Config Storage Priority** (in `DefaultConfigurator`):
1. **Local** - If `base_dir` is explicitly provided (testing)
2. **Local File** - Default fallback

**Path Handling**: LocalFileConfigStorage automatically converts relative paths to absolute using `os.path.abspath()`

Access: `request_context.configurator`

## Architecture Pattern


### Request Flow


```text
routes/ -> RequestContext + get_reflexio() -> ../lib/reflexio_lib.py
  -> generation_service.py -> durable_learning/admission.py
     -> scheduler/worker -> frozen extraction window
        -> profile/ or playbook/ -> fenced outputs + cursor + effect receipt
     -> agent_success_evaluation/scheduler.py -> runner.py -> evaluation storage
  -> unified_search_service.py -> pre_retrieval/ + storage/ + retrieval/
```

Provider calls occur outside storage transactions. Durable workers, manual
operations, and resumed extraction share the same user lease; HTTP response
waiting only observes committed cursor coverage.

### Service Pattern


Generation services follow `BaseGenerationService`; focused search and read-side services have their own entry points:
1. Load extractor configs from YAML
2. Load generation service config from request (runtime parameters)
3. Filter extractors by request source, then admit automatic work through per-kind cadence (zero profile cadence selects manual-only)
4. Create extractors with both configs
5. Run extractors in parallel (ThreadPoolExecutor)
6. Process and save results to storage

**Extractor Pattern**: Multiple extractors run in parallel, each handling its own data collection. Each extractor:

- Receives **ExtractorConfig** (from YAML): Static configuration like prompts and settings
- Receives **GenerationServiceConfig** (from request): Runtime parameters like user_id, source
- **Collects its own interactions** using `extractor_interaction_utils.py`:
  - Gets per-extractor window_size/stride_size parameters (override or global fallback)
  - Applies source filtering based on `request_sources_enabled`
  - Checks stride_size threshold before running
  - Updates per-extractor bookmark state after processing (via `OperationStateManager`)

**Per-Extractor Window Overrides**: Each extractor config can override global window settings:

- `window_size_override`: Override global `window_size` for this extractor
- `stride_size_override`: Override global `stride_size` for this extractor
- Each extractor applies its own override or falls back to global values

## Requirements / Problems to Avoid


**Reflexio Instances**:

- **NEVER instantiate `Reflexio()` directly** in API endpoints
- **ALWAYS use**: `get_reflexio(org_id)` from `cache/reflexio_cache.py`
- Cache invalidated automatically on config changes

**Storage**:

- **NEVER import storage implementations directly**
- **ALWAYS use**: `request_context.storage` (type: BaseStorage)

**LLM**:

- **NEVER import OpenAIClient/ClaudeClient directly**
- **ALWAYS use**: `LiteLLMClient` (uses LiteLLM for multi-provider support)

**Prompts**:

- **NEVER hardcode prompts**
- **ALWAYS use**: `request_context.prompt_manager.render_prompt(prompt_id, variables)`
- Prompts versioned in `prompt/prompt_bank/`

## See Also


- [Code Map (root README)](../README.md) -- high-level overview of all Reflexio components
- [API Endpoints README](api_endpoints/README.md) -- RequestContext contract and handler/helper map
- [Services README](services/README.md) -- per-directory index of the business-logic layer
- [Prompt Bank README](prompt/prompt_bank/README.md) -- versioned prompt template system
- [Playbook Service README](services/playbook/README.md) -- playbook extraction, aggregation, and deduplication pipeline
- [Site Variables README](site_var/README.md) -- global model and retrieval defaults

## Cached host readiness

Standalone `GET /health` keeps its existing healthy response. Application hosts
can set `app.state.readiness_provider` to a callable returning `ReadinessResponse`
from `models/api_schema/readiness.py`; the route reads that cached snapshot and
returns 503 for unhealthy hosts. The provider performs no dependency I/O during
a health request.

| Path | Meaning | Status |
| --- | --- | --- |
| `GET /health/live` | Liveness: the process is up and its event loop is serving. Async, no I/O, always 200 while alive. | current |
| `GET /health/ready` | Readiness: the cached snapshot above; 200 ready, 503 not ready, `Cache-Control: no-store`. | current |
| `GET /health` | Same handler as `/health/ready`. | deprecated alias |
| `GET /healthz` | Liveness with per-process metrics (pid, uptime, request count, RSS). | deprecated alias |

Anything that kills or replaces a process on a failed check (a container
health check, or a load balancer whose failures make the orchestrator replace
tasks) must probe `/health/live`; probing readiness there turns a dependency
blip into replaced processes. Routing and uptime decisions use `/health/ready`.

Hosts can raise `ReadinessUnavailableError` for temporarily unqualified vector
operations. Resumable extraction keeps these runs queued without spending the
retry budget; resume refunds remain protected by the claim and user lease fence.
Profile and playbook consolidation also preserve this typed refusal instead of
using incomplete historical candidates. The durable window owner uses its existing
five-second, lease-token-bound setup deferral without increasing cursor attempts,
discarding saved output, or marking the window complete. A replacement token
cannot be rescheduled or released by the old owner. The existing background
failure policy reports these deferrals and escalates persistent outages; only a
completed turn clears its failure streak. Other window failures retain the normal
retry ceiling, and pending effects retain their separate delivery retry path.
The public publishing facade preserves this typed refusal before admission. The
shared `create_app` factory maps it to HTTP 503 with
`detail="embedding_readiness_unavailable"`, `Cache-Control: no-store`, and
`Retry-After: 30`, including standalone hosts. Its
`publish_readiness_unavailable` warning identifies an unadmitted request without
logging provider exception values. The warning remains release-blocking until
the affected tenant operation demonstrably recovers. Its organization and
project attribution come from the current server context, using the neutral
work-scope provider for the project rather than caller-supplied content. An
identical committed request can still replay while the vector dependency is
unavailable; no new interactions or extraction work are admitted.

### Session-outcome error handling

The library's `mark_session_outcome` propagates `TypeError` and `AttributeError`
so programming defects are not reported as unavailable storage. Storage failures
still return `success=False` with `reason=storage_error`. This applies equally
when internal trajectory cutover arguments are supplied; a moved prefix remains
a structured `conflicting_finalization` response. Other storage-guarded library
methods retain their existing error-handling behavior.

SQLite evaluation-ID lookup accepts an unnamed (`None`) evaluator for older or
directly inserted records, using NULL-safe equality while preserving user,
session, and agent-version filtering. Normal evaluations use the configured
singleton evaluator identity. This compatibility guarantee is SQLite-specific;
other storage adapters must explicitly support nullable identities before
callers rely on it there.

The canonical `DATA_DB_URL` resolves through `reflexio/config_env.py`, shared with
CLI bootstrap. The same lightweight module owns native PostgreSQL pool defaults
for CLI persistence and enterprise bootstrap/workers: 10 writer connections,
30-second acquire wait, and optional reader overrides inheriting the writer.
Blank means unset; invalid capacities and non-finite/non-positive waits fail.
`REFLEXIO_STORAGE_POOL_SIZE` is independent of the native Postgres default.
Removed database environment names are rejected even when blank or accompanied
by `DATA_DB_URL`; preserve the database target when following the
[configuration upgrade guide](../../docs/configuration-upgrade.md). The retired `shadow_mode_enabled` configuration input
is ignored by stored reads and dropped by explicit upgrades; constructors and
API writes (`/api/set_config`, `/api/update_config`) reject it with 422 and
write nothing. It is never serialized.

Extractor configuration names (`extractor_name`, legacy `playbook_name` /
`feedback_name`, and `evaluation_name`) are also retired no-ops: older payloads
remain readable, but schemas and canonical saves omit them. Runtime identities
remain `profile`, `playbook`, and `agent_success`; historical result names are
unchanged. `models/config_schema.py::strip_retired_config_fields` shares this
cleanup with enterprise saves and raw stored-payload upgrades.

Nomic inference startup belongs to `llm/embedding_service.py`'s lifespan, which
calls `NomicEmbedder` directly for warmup and requests. Its former opt-in
registration/prewarm helpers and `REFLEXIO_EMBEDDING_DAEMON` marker are retired;
API workers continue to route local-model requests through HTTP.

`reflexio/config_migration.py::ConfigurationMigrationError` is the shared
fail-closed error base for explicit stored-policy migrations. Housekeeping,
optimizer scheduling and pending-tool timing retain specific subclasses.
Local-file loading, CLI bootstrap and enterprise adapters propagate this base
rather than resetting unrelated settings to defaults.

Fresh and deferred execution share the durable owner's admission, renewable
user lease and wake path. Logical run timestamps are immutable CAS witnesses,
not liveness estimates. The separate `ExtractionResumeScheduler`, its weak wake
registry, idle backoff, and the worker's age-based `run_once`/`drain` dispatchers
are removed. Metadata discovery cannot authorize execution or reset budgets.

Historical logical-claim timers are validated and retired through
`pending_tool_policy.py::strip_legacy_pending_tool_timing` at the versioned
upgrade boundary. The two `REFLEXIO_RESUME_*` environment inputs produce name-only
obsolete-setting diagnostics and do not select or block execution. Customized
historical timing is never copied into the renewable user lease.

Pending information request admission uses the durable create-or-attach store
operation directly. The warning-only `max_pending_followups_per_scope` base and
per-tool fields and their separate backlog count query are retired.
`pending_tool_policy.py::strip_retired_pending_followup_warning` cleans only
those known paths; profile preparation/consumption share the strict snapshot
checker in `profile_package_preparation.py::pending_tool_policy_snapshot`. It
retains original admitted snapshots/digests without resetting paid attempts.
Waiting, answer reuse/relevance, retry limits and secrets remain independent.

Agent-success evaluation consumes the full source-filtered session (or an explicit
cutover prefix). Its former window/stride overrides and four historical aliases
are accepted only as ignored input and removed by
`models/config_schema.py::strip_retired_config_fields` before raw upgrades.
Do not expose extraction window controls for this evaluator. Profile/playbook
window and stride overrides remain active and independent.

Governance secret policy derives from `DEPLOYMENT_MODE`: platform/self-host
require an explicit secret, while unmanaged OSS local/no-auth mode retains its
existing fallback. Operational environment labels never rotate local HMAC
identity. `REFLEXIO_ENV` is retired: blank/former `development` is ignored; custom
values require explicit policy adoption while preserving the existing secret.
`get_governance_ref_secret(env=...)` validates enterprise startup's resolved
mapping too; only the actual process enables the existing test escape hatch.
Secret rotation requires separate qualified migration of persisted references
and erasure barriers, not a configuration-selector cleanup.


Native sentence encoders share `llm/sentence_encoder.py` for lazy loading,
serialization and process device policy. Adapters retain model/vector semantics;
`REFLEXIO_EMBEDDING_DEVICE` chooses placement explicitly and
`REFLEXIO_EMBED_BATCH_SIZE` remains the independent mini-batch budget.

The import-light `reflexio.inference_launch.inference_workload` role resolver
(`shared`/`query`) drives container child ownership and is available for dedicated
worker admission. Enterprise adoption must migrate its producers, worker readers
and monitoring together, using the selected image's historical/current contract.
Monitoring and supervisors should consume the resolved launch plan rather than
parse a second API-query toggle or infer ownership from a localhost URL. See
`developer.md` for the image/configuration upgrade contract.


### Request sampling

Generation forwards an explicit request seed when supplied and otherwise omits
it. Request and client temperature are resolved independently before the normal
model restrictions apply. `REFLEXIO_LLM_SEED` is retired. Remove the old process
or file assignment before upgrading. To retain its previous behavior on a
sampling-capable model, pass the intended seed and `temperature=0` explicitly.
The old default seed was 42 even when the environment setting was absent.
Prepared optimizer publications retain their original proof and request history
and recover without rebuilding a model request. Searches interrupted by process
replacement retain the existing best-effort callback lifecycle.


### Interaction rendering and evidence

Ordinary interaction rendering returns prompt text and the source segments
visible in that text together. The playbook context uses this view once per
turn, so a changing per-turn budget cannot disagree with its evidence map.
Expert comparison provenance includes only the preceding user question and
the complete agent/expert fields actually shown. Ordinary extraction views
exclude the unshown expert field. Audited reconciliation renders every turn
with its expert correction shown and bound as evidence, because it audits
expert-derived candidates. Prepared overflow presentations keep their own exact
source spans and bypass ordinary rendering as before.


For an eligible Jev unified search, the shared joint selector consumes the native
USER anchors directly; it does not compose the legacy USER ranking hook first.
Jev-off and unsupported request/model/floor shapes retain that hook. Eligibility
continues to use the shared search policy and immutable native retrieval scope.
