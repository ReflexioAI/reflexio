# Developer Guide

## Project Structure

```
reflexio/
├── reflexio/              # Main Python package
│   ├── client/            # ReflexioClient implementation
│   ├── cli/               # Command-line interface
│   ├── data/              # Data storage / fixtures
│   ├── integrations/      # LLM and external integrations
│   ├── lib/               # Core library functions
│   ├── models/            # Data models and API schemas
│   │   └── api_schema/    # API request/response schemas
│   ├── server/            # FastAPI backend
│   │   ├── api_endpoints/ # Route handlers
│   │   ├── services/      # Business logic and storage
│   │   ├── llm/           # LLM provider integration
│   │   │   ├── _native_cli.py # Native launch protocol and retained controller
│   │   │   └── _native_cli_process.py # Fresh stdlib-only native process owner
│   │   ├── prompt/        # Prompt templates
│   │   └── site_var/      # Site configuration
│   └── test_support/      # Testing utilities
├── docs/                  # Next.js 16 docs frontend (ShadCN UI)
├── tests/                 # Test suite (pytest)
├── scripts/               # Utility scripts (e.g. reset_db.py)
├── client_dist/           # Lightweight client distribution package
└── notebooks/             # Jupyter notebooks (examples, quickstart)
```

Agent configuration lives in one place: `.agents/skills/` and `.agents/rules/`.
`.claude/skills` and `.claude/rules` are symlinks into it, so there is one stored
copy rather than two that drift. Codex reads the skills from `.agents/skills`
directly; it takes durable guidance from the root `AGENTS.md`, not from
`.agents/rules`, so those rules apply to Claude Code.

Those two are **Git symlinks**. A checkout with `core.symlinks=false` — the
default on Windows without Developer Mode or an elevated shell — materializes
them as plain text files — `.claude/skills` holding the literal text
`../.agents/skills` and `.claude/rules` holding `../.agents/rules` — and no
skill or rule below them is reachable. Clone with `git clone -c core.symlinks=true`, or run
`git config core.symlinks true` followed by `git checkout -- .claude` in an
existing checkout.


## Runtime initialization

Importing server control/schema modules does not load operator environment files,
validate serving-only settings, configure logging or construct provider clients.
`reflexio.server.initialize_server_runtime()` owns that process startup once.
The API, standalone inference server, server launcher, Reflexio library facade
and direct SQLite storage constructor call it before their runtime work.
Existing server constants initialize through the same owner when first accessed.
Pure logging helpers remain callable without starting a runtime.

Concurrent callers share one successful initialization. Reentrant startup from a
logging callback refuses rather than deadlocking; failed startup can retry without
publishing partial cached values or duplicating managed logging handlers.
SQLite metadata imports use shared failure types without importing provider
capacity dispatch. This separation does not grant retained datasets authority or
make normal storage construction a maintenance upgrade operation.

## Native child invocation context

Native learners keep their explicit CLI/model selection and the process-owned
`CLAUDE_SMART_INTERNAL=1` recursion marker. Starting a Codex or OpenCode learner
does not assign a coding integration to the enclosing hook: the actual hook
entrypoint owns that identity. Native launchers preserve unrelated inherited
environment values and do not invent or overwrite `CLAUDE_SMART_HOST`.

## Automatic profile admission

`profile_stride_size=0` selects manual-only profile extraction. Positive cadence
keeps its exact configured value. The separate extractor `manual_trigger` field
is retired and rejected by current configuration. Manual generation and reruns
use `auto_run=False`, retain their configured history width, and skip automatic
cadence; force does not enable new automatic work while cadence is zero.

Local generation17 preparation uses the existing lock, publication admission and
private originals. Stop old writers before conversion. Historical manual-only
policy maps to zero after window conversion; invalid dormant cadence refuses.
Choose a positive cadence explicitly when re-enabling. Frozen snapshots retain
their authenticated original representation, rather than accepting old fields
in current runtime configuration. Incompatible image-only rollback is unsafe;
use the existing unchanged-original recovery fences or forward repair.

## HTTP quota ownership

`reflexio.server.rate_limit` owns configuration and admission; SlowAPI/limits
still own registration, rule composition, counter algorithms and outage recovery.
The limiter uses canonical process settings, not a second working-directory
`.env`. An internal empty package asset disables vendor dotenv discovery.

Async route and middleware checks use Starlette's context-propagating worker
helper before calling the application. Sync routes retain worker execution.
A cancelled request can consume quota when its physical counter call already
started; it must not start the application afterward. The task owning the
existing AnyIO worker token stays tracked until physical completion, including
raw task cancellation. Work cancelled before execution is dropped. Dynamic
rule groups bind each request on a separate copy so concurrent checks cannot
select another caller's rule. No quota metadata lookup
runs after a response has been constructed. Rejections keep the existing JSON
body and add `Retry-After` in seconds from the rejecting rule's whole window.
This advisory hint does not reserve capacity or guarantee the retry will pass
other stacked/shared rules. Successful responses omit optional quota metadata.

`RATELIMIT_STORAGE_URL` selects the quota counter. The default is
`memory://`, a supported shared backend URI selects distributed counters,
and `off` disables quota admission and external counters. Before upgrading,
replace an explicit `RATELIMIT_ENABLED=false` or `0` with
`RATELIMIT_STORAGE_URL=off`. For true, 1 or blank, keep the configured backend
or leave it unset for the memory default. Remove the old assignment in all
cases. If you keep a backend URI for later re-enablement, preserve its
existing secret binding.

The six old `RATELIMIT_HEADERS_ENABLED` / `RATELIMIT_HEADER_*` settings are
retired and rejected whenever assigned, including blank values. Remove those
assignments and migrate custom
clients/proxies to the standard rejection contract. This changes clients that
used successful-response quota metadata; no automatic client retry is added.
`RATELIMIT_IN_MEMORY_FALLBACK_ENABLED` is also retired: select fallback through
`RATELIMIT_IN_MEMORY_FALLBACK` alone:

| Value | Outage behavior |
| --- | --- |
| Unset/blank | No process-local fallback |
| `inherit` | Use original route/default rules locally |
| Rate expression(s) | Use those local fallback rules |

Keep `RATELIMIT_SWALLOW_ERRORS` independent: it selects fail-open behavior when
counter evaluation cannot complete. Boolean values now mean their stated value;
`false` no longer accidentally enables false-default policies. Backend, strategy,
namespace and existing conditional application/default choices remain supported.
`RATELIMIT_STORAGE_OPTIONS` was already unusable as a nonempty environment
string; it continues to refuse startup with an explicit name-only diagnostic.
It is not an additional supported-choice retirement. See `.env.example` for exact defaults and accepted spellings. No quotas or stored
data are rewritten, and the former image still requires its former settings.

Custom apps using either SlowAPI middleware variant must replace that registration
with `app.add_middleware(reflexio.server.rate_limit.RateLimitMiddleware)` and
retain the SDK singleton in `app.state.limiter`. The SDK integration preserves
upstream default/application composition and exemptions without blocking the
event loop. Direct vendor middleware is outside that guarantee. Standard SDK
apps do not install it implicitly; their dormant application settings stay dormant.

## Services

Two services, started together via `./run_services.sh`:

| Service | Framework | Default Port | Env Var |
|---------|-----------|-------------|---------|
| Backend | FastAPI (uvicorn) | 8061 | `BACKEND_PORT` |
| Docs | Next.js 16 | 8062 | `DOCS_PORT` |

`API_BACKEND_URL` is derived automatically as `http://localhost:${BACKEND_PORT}`.

**Storage backend** — pass `--storage sqlite` (default) or `--storage supabase` to select the data storage backend:
```bash
uv run reflexio services start --storage sqlite    # local SQLite (default)
uv run reflexio services start --storage supabase  # Supabase PostgreSQL
```

Repeated remote backend selection preserves the canonical
`storage_config.schema` when `DATA_DB_URL` exactly matches the saved primary
DSN, including when switching between the PostgreSQL adapters. Select a custom
namespace through that typed field using the deployment's validated config
writer. `REFLEXIO_POSTGRES_SCHEMA` no longer writes it: a nonblank matching
legacy assignment only warns; a conflict refuses before publication. Selecting
a different primary does not inherit the former database's schema. Existing
custom namespaces remain supported, and no environment file is rewritten.
Native PostgreSQL also retains its saved
`storage_config.read_db_url` when the primary and effective namespace are unchanged
and no nonblank replica override is supplied. An explicit namespace retarget does
not inherit the former namespace's replica. Existing files use the normal locked
publication/upgrade path; no manual rewrite or new setting is required.

Stop services with `./stop_services.sh`.

Local inference starts before the backend. Its readiness wait allows up to five
minutes for the first embedding/reranker model download and warmup; the ordinary
service readiness wait remains one minute. A failed inference startup stops the
started processes and reports whether the child exited (with its exit code) or
the model download/warmup timed out. Check the preceding `[embedding]` logs for
the failing stage. This deadline accommodation is platform-independent; a
Windows-only model initialization failure still needs its own diagnosis.

### Learning policy authority

Learning admission uses one durable dataset policy authority. A project witness
inherits the root's nonce/generation and retains only scoped grants and derived
closure metadata; it never chooses a policy floor or independently reopens.
Runtime source policy must match the root. Sealing and arming preserve intake,
search, and required execution/accounting evidence writes through their existing
owners. No control lock spans model work.

New SQLite files initialize through the maintained path/constructor owner:
exclusive creation of a private same-directory SQLite file retains a random
SEALED creation witness, checkpoints/closes it, then atomically publishes the
actual target without overwrite before ordinary migrations. Local closure is
verified before activation. A
matching retained witness may resume an interrupted first installation. Opening
an existing file with no authority does not establish a floor, even if tables
are empty: learning remains held for an explicit qualified upgrade/recovery.
Existing durable authority always wins over the opening SDK's source policy.
The private `:memory:` connection uses SQLite's guaranteed new-database identity.
Explicit file paths retain their existing meaning and are never redirected.

For the qualified retained SDK70daf32c SQLite schema, first stop affected services
and coding-host sessions and keep the selected file quiescent. Then run
`reflexio --json data upgrade-local /absolute/path/to/existing.sqlite`. This
explicit offline command proves the retained identity, exact supported schema,
neutral scope and durable execution/financial closure on its existing writer;
it publishes only the current future-policy authority atomically. It never
constructs normal storage, loads operator `.env`, migrates business data, clears
work or changes configuration. Authentic queued, unstarted intake is preserved.
The supported plugin's explicit-path predecessor schema can lack an identity
claim. Only for that exact cohort, pass `--org-id YOUR_NAMESPACE` to select the
future local namespace explicitly. This establishes a claim; it does not recover
or prove historical ownership. Existing claims cannot be changed, and a supplied
namespace must match them. Identity and future-policy authority commit together
after qualification; incomplete work or debt cannot be bypassed by this option.
An absent claim with any retained authority still refuses. Keep old hosts stopped
after cutover. Lost acknowledgement can be retried against the same unchanged file;
file replacement during commit reports uncertainty rather than success.
Both shared metadata page readers reject NULL key components over the full
scoped source before applying keyset boundaries. A NULL historical text primary
key must never be mistaken for an empty page or disappear from closure.

The first supported cohort additionally requires the enumerated independent
tuner/aggregation/control tables to be empty and learning not to be stalled.
Unknown schemas, claims, work or debt remain held for their existing recovery
owner; there is no force option. The inspectable
`sqlite_storage/_historical_schema_70daf32c.json` contract is bound to actual
predecessor-produced fixtures. Virtual parents and their auxiliaries are proved
by exact catalog ownership, not by a name prefix or SQLite's shadow label.
Successful JSON includes the new provenance descriptor. A retry returns the
retained authority/origin/digest and explicitly reports the original descriptor
unavailable; fresh observations never masquerade as original provenance.
This action establishes policy for future work, not unchanged historical policy.
An incompatible local configuration publication or storage retarget checks both
existing SQLite targets for OPEN authority matching the current SDK policy.
Missing or held authority refuses before the configuration is backed up or
replaced, preserving the predecessor's settings for recovery. Run the explicit
maintenance command before retrying preparation; pending work must first finish
with its existing owner. Configuration preparation never grants authority.
Native databases, automatic plugin activation, mixed-version operation and
Windows adoption are separate qualifications.

SQLite authority semantics require compatible writers using the maintained
owner. Mixed-version safety against an unpatched process is not qualified;
SQLite does not install a missing-UDF trigger or claim native protocol parity.
Native deployments separately require their installed global claim floor and
privileged provisioning/release authority owner. Ordinary native APP admission
reads the root under a shared transaction advisory fence and cannot mutate it.

### Embedding policy and upgrades

The selected embedding model owns execution. An explicit cloud model uses its
provider; a local model uses the separate inference service. The service URL
owns process attachment: an explicit URL, including loopback, attaches to an
existing service; an absent URL leaves the launcher responsible for its child.
Dependency availability advertises capability without loading a model. It never
authorizes generation or authenticated CLI access. `REFLEXIO_NATIVE_CLI_MODEL`
and the OpenClaw CLI opt-in retain separate credential-access decisions.

`CLAUDE_SMART_USE_LOCAL_EMBEDDING` is retired. Normal loading rejects active
assignments, including empty ones and those alongside a canonical setting.
Files explicitly disabled through python-dotenv retain their existing opt-out.
Remove it from the selected environment file and parent-process exports after
preserving effective policy through existing controls:

- Preserve explicit `llm_config.embedding_model_name`, service URL, provider mode
  and timeout values. Do not replace them with a local default.
- The old false value did not disable embeddings or prevent the launcher's local
  child. Removing that assignment preserves model-based routing; setting
  `REFLEXIO_EMBEDDING_PROVIDER=off` is a separate, deliberate disabling choice.
- The SDK CLI loaded file settings before converting a truthy old flag to
  canonical `local_service` when no provider was configured. Preserve that preference with
  `REFLEXIO_EMBEDDING_PROVIDER=local_service`, then remove the old assignment.
- A library caller using the old flag directly could retain a 30-second default
  even with a remote endpoint. Canonical remote routing defaults to two seconds;
  preserve that caller's effective budget explicitly with
  `REFLEXIO_EMBEDDING_SERVICE_TIMEOUT_MS` (30000 for that former default).
  Keep any explicit custom budget. CLI startup already normalized provider
  mode, so its remote default was two seconds; do not apply the library migration
  blindly to plugin files.
- The old plugin shell handled exact `1` and empty/default values earlier: it
  could set a local provider before canonical file settings were loaded. An
  explicit file `off` could therefore be shadowed. Resolve such conflicts before
  conversion; preserving the written file value alone does not establish that
  effective behavior is unchanged.

No conversion happens during ordinary startup. Migrate only known settings;
never infer a cloud model from available keys or grant CLI access from a binary
on PATH. Client plugin installers/dashboard producers must be upgraded together
with their bundled SDK before claiming the old input is fully retired.

### Inference operation deadlines

Embedding and reranking share the existing search/compute deadline owner. Each
request uses the earlier of its configured stage allowance and the remaining
operation time, and checks that time again before accepting results. Expired
compute work propagates its deadline error; ordinary reranker unavailability
retains retrieval's fail-open behavior. Calls without an enclosing operation
retain their configured stage allowance. These are cooperative dispatch/result
checks; they do not forcibly stop synchronous HTTP transport. The separate
embedding, bulk and reranking stage settings remain supported.

### Python client HTTP transport

The asynchronous client ignores proxy and certificate environment variables,
preserving its pre-HTTPX routing policy. Requests use the explicit API endpoint,
reject redirects, and retain authentication and whole-request deadlines. The
blocking transport retains its existing Requests environment policy; this async
compatibility repair does not change it.

### Standalone OSS access

The standalone backend binds `127.0.0.1` by default. With no
`REFLEXIO_API_KEY`, data endpoints accept only loopback clients using a loopback
hostname; browser origins must also be loopback. Remote callers and untrusted
browser origins receive 401. Health, version, and API documentation remain public. In Swagger, use Authorize
to supply the key. In the bundled docs, enter it in the top-bar API key field;
it stays in memory and clears on endpoint changes or page reloads.

For network access, configure a strong `REFLEXIO_API_KEY` before startup and use
`reflexio services start --backend-host 0.0.0.0`. Every data request, including
local requests, then needs `Authorization: Bearer <key>`; the Python client reads
the same environment variable. Use TLS at the network boundary. Binding all
interfaces without a key does not grant remote data access. The equivalent
standalone entrypoint is `python -m reflexio.server --host 0.0.0.0 --port 8061`.

This policy belongs to `reflexio.server.api:app`. Enterprise and other hosts
composing `create_app` supply their own authentication and are responsible for
their listener configuration. Their authentication dependency is unchanged.
The standalone launcher disables proxy-header rewriting, and no-key access
rejects forwarding headers. Reverse-proxy deployments must configure the key.

## Dev mode vs. daemon mode

The `reflexio services start` command has two distinct modes:

### Dev mode (default for interactive use)

- `reflexio services start` (no flag) → uvicorn `--reload` ON, single process.
- The backend reloads on every source-file change. Convenient for fast iteration.
- Single-process means concurrency is asyncio (one CPU core). Sufficient for local testing.

### Daemon mode (set-and-forget deployments)

- `reflexio services start --no-reload` → uvicorn multi-worker manager, no reload.
- Workers exit after ~`--max-requests` served requests; the manager respawns them.
- Memory accumulation from any source resets periodically. No external supervisor needed beyond uvicorn itself.

| Flag | Default | Purpose |
|---|---|---|
| `--backend-host ADDRESS` | `127.0.0.1` | Backend bind address; network access requires `REFLEXIO_API_KEY` |
| `--no-reload` | (off; opt in for daemon mode) | Switches to daemon mode |
| `--workers N` | 2 | Worker count. Higher = more parallelism; must be ≥1 |
| `--max-requests N` | 10000 | Worker recycles after this many requests; 0 disables |
| `--max-requests-jitter J` | 1000 | Per-worker random 0..J added to threshold (avoid synchronized recycles) |
| `--graceful-shutdown-sec S` | 30 | Drain window for in-flight requests on shutdown |

The backend launcher logs one multi-worker daemon diagnostic from the actual
`--workers` argument. Worker processes no longer parse a second environment
setting to repeat that diagnostic. Remove `REFLEXIO_SERVER_WORKERS` from old
environments; it never selected Uvicorn capacity. Direct Uvicorn starts retain
`--workers N` and Uvicorn's process logs.

The `--reload + --workers > 1` combination is rejected at CLI parse time (autoreload is incompatible with multi-worker mode).

When the storage backend is SQLite and `--workers > 1`, a warning is logged at startup — SQLite supports concurrent reads but serializes writes (even in WAL mode), so high-QPS writes hit `SQLITE_BUSY`. Switch to Postgres/Supabase for higher write throughput.

The embedded Claude Smart launcher can start the application through
`reflexio.cli.run_services.start_embedded_backend`. The existing SDK supervisor
starts required local inference and then runs one application process against
the bound SQLite instance. The application has no scheduled worker recycling.
The supervisor restarts it after an unexpected exit or sustained event-loop
stall after bind. The direct application process reports progress over a
private nonblocking loopback socket for its own launch. An independent,
bounded output queue keeps the embedded supervisor and its child output
readers moving if the log sink stops accepting lines. Excess queued logs
can be dropped during backpressure. The supervised listener starts clean
completion workers so a worker cannot hold its listening socket across
replacement. Initial SQLite recovery has a separate startup path, and
responsive draining or explicit supervisor stop follows normal shutdown
handling.

Fresh SQLite databases declare the current columns directly in their creation
DDL, avoiding additive column upgrades during initialization. Existing migration
helpers still install indexes/triggers and upgrade older or partial database
files. The fresh-schema regression checks real SQLite authorization events;
legacy-schema tests continue exercising the upgrade paths.

SQLite schema upgrades run once per database behind `PRAGMA user_version`. The
ordered, append-only step list is `MIGRATION_STEPS` in
`reflexio/server/services/storage/sqlite_storage/migrations/__init__.py`; the
step bodies are in `migrations/_steps.py`. A database at version 0 (every database
created before the ledger) runs the whole sequence once and is stamped; a later
open reads the version and returns. To change the schema, append a step; never
reorder or edit the meaning of a numbered step, because stamped databases skip
it. A step that derives its target from code (such as the optimizer job `CHECK`
literals) no longer re-runs when that code changes, so widening that input needs a
new step. A test that fabricates a legacy schema and reopens it must reset
`PRAGMA user_version = 0`. `test_schema_ledger.py` upgrades databases built from
historical DDL through the ledger.

The whole ledger run (every step and its stamp) is serialised across processes by an
exclusive lock on `<db_path>.migrate.lock` (not taken for `:memory:`). A process
that waited re-reads the stored version before planning, so it never runs a step
plan computed before another process finished; otherwise a late process could run
an older step, such as the `requests` rebuild whose fixed column set predates a
later step's column, after the database was already stamped current.

The vector sidecar (`*_vec` tables) has two repair paths.

Every vector write runs inside a `commit_scope` (`_vec_upsert` and `_vec_delete` refuse to run outside one, so a new call site that forgets fails loudly instead of losing crash safety); the primary row and its queued vector write commit together. Native processes record every queued sidecar write (table and rowid) in
`vec_pending` inside the same transaction as the primary rows, and clear that row
right after the sidecar write succeeds. The write after a commit rebuilds the sidecar row from the current primary row rather than from the in-memory embedding, once per row, so a flush that finishes late can never overwrite or un-mark a newer commit's embedding. A crash between the commit and the flush,
or a flush that fails part-way, leaves exactly the unfinished rowids pending. Each
native open reads `vec_pending` (one SELECT when empty) and, per row, deletes the
sidecar row, re-inserts it from the stored embedding if the primary row still
exists and the embedding is indexable, and clears the pending row, in one write
transaction. Cost: one extra insert and one delete per queued sidecar write.

On a fallback connection the sidecar tracker is an authorizer chained in front of any authorizer the caller installs with `set_authorizer`, so callers keep their own policy. The backfill pages over existing primary rowids (keyset, one write transaction per page of `_VEC_BACKFILL_PAGE` rows), so sparse or huge rowids cost nothing extra.

Processes that cannot load sqlite-vec write embeddings without touching
`vec_pending`; they take the schema stamp back to just before the vec step at open
and inside any commit that wrote an embedding table (their connection re-arms its
authorizer after each commit or rollback because the statement cache outlives it).
The next native open then reruns the vec step, which adds missing sidecar rows and
drops orphans. Known limits: a fallback process that commits an embedding between
two batches of a native opener's reconciliation (after that table was scanned,
before the step is stamped) is missed until the next fallback write lowers the
stamp again, and an embedding changed in fallback mode keeps its old vector.
Running native and fallback processes against one file is not a supported steady
state.

Every deferred op of a commit scope is attempted even if an earlier one
failed; the scope then raises one `PostCommitStorageError`. Only vector ops are
replayed after a failure (from `vec_pending`); a failed FTS op is not.


### Why this matters

Long-uptime processes accumulate memory regardless of source (request handlers, ORM caches, third-party libraries, fragmented allocators). Without recycling, RSS grows monotonically over days/weeks. With request-count recycling at workers≥2, one worker exits cleanly after ~max_requests served, the manager respawns it under a fresh PID, and the peer worker absorbs traffic during the ~1-2s respawn window — zero downtime.

## API Usage

The shared Slowapi limiter defaults to client-IP buckets. Enterprise calls
`configure_rate_limiter` to use validated token buckets; the override applies to
routes decorated before or after configuration. Default decorators keep a stable
dispatcher instead of capturing a stale key function. Passing
`get_rate_limit_key` restores IP buckets. Explicit per-route key functions retain
their own behavior, and configuring a key does not change any numerical limits.

```bash
curl http://localhost:$BACKEND_PORT/...
```

Or with the Python client:
```python
from reflexio import ReflexioClient

client = ReflexioClient(url_endpoint=f"http://localhost:{BACKEND_PORT}")
```

## Environment loading and setup

Server imports read existing environment files and bundled defaults without
creating env files or generating secrets. Mode-aware hosts use
`load_existing_reflexio_env_for_mode`; bundled mode presets are read in memory
when no mode file exists. Process overrides, optional home secrets and current
working-directory presets retain their established precedence and blank-value
handling. An in-memory preset has no on-disk source path.

CLI first-run setup still uses `load_reflexio_env` or
`load_reflexio_env_for_mode` to create user files and backfill requested keys.
Keep provisioning at that explicit setup boundary; importing a database or
validation helper must not initialize an operator's environment. Logging retains
its own existing profile and file behavior.

### Retired usage-credit rollout selector

`POOLED_CREDITS_ENABLED` is no longer a supported input. The shared removal
registry rejects it in process settings and raw dotenv files, including blanks,
before exports or blank pruning. Remove its assignment; do not copy its boolean
into `BILLING_ENFORCEMENT_MODE`. Preserve the intended `observe`/`active` policy.
The matching server uses priced plan/cohort funding directly; this diagnostic
does not change a ledger, rewrite settings or authorise money movement. Adopt
this shared registry together with that server change when upgrading a server.

## Package Management

- **Python**: Use `uv` (`uv sync`, `uv add`, `uv run <cmd>`, or activate `.venv`)
- **Docs frontend**: Use `npm` (run from `docs/` directory)

Nomic uses the maintained native Transformers implementation with remote model
code disabled. The full package declares the tested minimum `transformers>=5.6.2`
without an upper cap. Release qualification must run real installed-wheel encode
checks via `scripts/verify_nomic_artifact.py`; see the README's Nomic dependency
compatibility section. Keep its checkpoint, 512-dimensional normalization and
serialized encoding contract intact when upgrading dependencies.

### Dependency compatibility

Prefer updating our caller to the maintained dependency API and declaring a
tested minimum version. Do not add an upper bound, exact pin, downgrade or
resolver override merely to hide a failure with a newer package. Reproduce the
failure in a clean installed artifact, inspect current upstream support, and
exercise the operation that failed. Importing a package or loading model weights
alone does not verify inference.

A necessary compatibility restriction must have a reproduced failure or upstream
issue, the narrowest affected range, an owning component, qualification evidence,
and a documented widening/removal condition. Review it at the next owning release
or upstream fix, and immediately for relevant security updates. Do not blindly
remove bounds that protect security, API contracts or model/runtime compatibility.

Keep release lockfiles and frozen builds reproducible. Dedicated deployment pins
belong to a qualified environment and require a tested upgrade path; they should
not automatically become restrictions on the public package. Check manifests,
extras, overrides, Docker install steps and runtime version guards across every
repository, including submodules. A source lockfile does not constrain what a
fresh PyPI installation resolves. Keep server/model dependencies out of the
lightweight client distribution.

For example, SDK 0.2.32's fresh-install Nomic warm-up failed on Transformers
5.19.0 when the loader selected legacy remote model code. Native Nomic loading
with `trust_remote_code=False` passed diagnostic inference using the same weights
on 5.19.0, with matching normalized 512-dimensional vectors for the tested inputs.
The proposed `transformers<5.17` restriction was never applied. Qualify that
forward-compatible loader rather than treating the legacy failure as proof that
newer Transformers must be prohibited. Full release qualification remains
separate from these diagnostic probes.

## Environment Variables

Copy `.env.example` to `.env` and fill in values. Key variables:

- **LLM API keys**: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, etc.
- **Storage**: `LOCAL_STORAGE_PATH` (defaults to `~/.reflexio/data`) — houses the SQLite DB file. (Not used by `supabase`/`postgres`, which use external connections.)
- **Storage backend**: `REFLEXIO_STORAGE` — `sqlite` (default), `supabase`, or `postgres`. Selects the data storage backend independently from auth configuration.
- **Offline tuner queue**. SQLite uses the session evaluator's configured inactivity delay when deciding whether activity was still pending at an earlier sweep attempt. Earlier activity becomes new evidence after the session's latest request has been idle for that delay.
- **Testing**: `MOCK_LLM_RESPONSE`; explicitly set `GROUP_EVALUATION_DELAY_SECONDS=30` before server startup for fast group evaluation. `IS_TEST_ENV` is local/offline tooling only and changes neither scheduler timing nor SDK routing. Point local clients at the printed backend port through `REFLEXIO_URL`; active/unknown legacy test mode without an explicit endpoint is refused before transport creation. Tagging and Braintrust tests use their scheduler injection seams. Logging profile: `REFLEXIO_LOG_PROFILE=production|verbose` (remove retired `DEBUG_LOG_TO_CONSOLE` assignments)

Never change env variable values in `.env` directly for port overrides — use shell exports instead.

### Extraction rollout upgrade

New eligible text windows use the durable source-preserving coordinator in all
deployment modes. Opaque host-CLI providers and provider cohorts without an
extraction-agent role retain their existing ordinary adapter; the server does
not invent token-capacity, output-cap or usage guarantees for those routes.
Saved protocol parents never switch adapters when provider configuration changes. Old `REFLEXIO_EXTRACTION_OVERFLOW_ENABLED` assignments no
longer affect execution and have no replacement. Removing them is optional
cleanup; ordinary upgrades remain image replacement and restart.
Existing protocol journals and legacy continuations retain their original
recovery contracts; image and mock execution are unchanged.

Committed pre-upgrade profile outputs use a dedicated reader for their required
legacy `time_to_live` enum. New model responses remain strictly TTL-free. Replay
preserves the original receipt fields and scope evidence; the saved completion
clock (or recorded preparation clock for older rows) fixes the legacy visibility
bound across retries. Legacy profiles have unknown lifecycle origin and neutral
attention: their guessed TTL never grants deletion authority. Missing clocks,
malformed enums, or legacy payloads carrying new storage authority remain held
for recovery rather than being re-extracted or silently rewritten.

Custom model endpoints must declare their actual context capacity in
`REFLEXIO_LLM_CONTEXT_LIMITS_JSON` and set the tenant
`llm_config.generation_max_output_tokens` to a positive integer. Unset preserves
native-provider defaults; context capacity never implies an output/cost budget.
Local configuration files upgrade through the existing owner to generation 9,
which previous readers refuse. Older unmarked/v8 documents with a non-null
previously ignored budget require explicit publication with the current SDK;
ordinary reads and automatic preparation refuse to activate it.
Stop older writers before upgrade; restore original settings before rollback.
Unknown or insufficient capacity blocks dispatch and preserves the input for
recovery; disabling admission is no longer an escape from that check. Standard
provider models retain their advertised-capacity lookup. An automatically
reserved native output maximum is bounded by the complete prompt's remaining
context headroom; explicit tenant/call caps are unchanged. The built-in Z.ai
route shares endpoint resolution with admission and does not need an opaque
custom-gateway declaration. Similar URLs and conflicting route aliases remain
untrusted. This upgrade does not
activate the separate shared-input compressor/package executor.

## Shared compression token counting

Oversized shared-input compression plans reuse exact cl100k token counts for
unchanged chunks during fragment, section, request and parent sizing. Each plan
owns at most 32,768 SHA-256 digest/count entries, with no raw text retained in the
count cache and no cache shared across plans or tenants. The cache lives only as
long as its plan; concurrent access is synchronized. Small passthrough inputs do
not allocate it. Custom consumer renderers and provider admission remain unchanged.

The private helper cuts only at verified cl100k pretokenization boundaries; counts
of arbitrary text fragments are not additive. If the installed tokenizer pattern
changes, sizing uses the ordinary full-text counter. This optimization changes no
prompts, section ceilings, evidence coordinates, model-response cache keys or
request guards, and needs no configuration switch. It reduces local computation,
not model tokens or the required evidence. Native unit/adapter and saved-response
qualification must establish parity before release; benchmark results are local,
not a promise of online speedup.

Reduction admission also accounts for the complete variable request envelope:
evidence reference lists and source/origin aliases grow with the evidence
population. Intermediate products reserve that overhead before they can feed a
parent request. The complete request guard still runs before dispatch. Changed
compression contracts invalidate old plan/cache identities; never reset a durable
attempt budget to force an old journal through a new plan.

For open-world tuning, classified transient provider errors (such as a hard
timeout or HTTP 529) return existing scheduler-retry eligibility. The failed job
stays terminal with its prepared/completed invocation records retained; the host
scheduler owns cooldown and attempt ceilings. Permanent request, evidence and
structured-output failures do not become retryable. No inline retry, charge refund
or lease bypass is introduced.

## Supported LLM Providers

| Provider | Env Variable | Model Prefix | Example Usage |
| --- | --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | (default) | `gpt-4o` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic/` | `anthropic/<model>` |
| Google Gemini | `GEMINI_API_KEY` | `gemini/` | `gemini/<model>` |
| OpenRouter | `OPENROUTER_API_KEY` | `openrouter/` | `openrouter/<provider>/<model>` |
| MiniMax | `MINIMAX_API_KEY` | `minimax/` | `minimax/<model>` |
| Azure OpenAI | via config | `azure/` | `azure/<deployment>` |
| Custom endpoint | via config | — | — |

Azure's `v1`, `latest` and `preview` API modes use LiteLLM's standard OpenAI
client transport. `_azure_transport.py` compiles explicit resource endpoints
and full `/openai/v1/` endpoints to the same resource base before dispatch and
request-contract binding, preserving custom path prefixes and deployment IDs.
Query/fragment-bearing v1 endpoints refuse without logging their values;
explicit non-Azure transport overrides and dated Azure API versions retain
their existing behavior. The API-version configuration remains supported.

Configure models through the organization's `llm_config`. Before upgrading
or changing model policy, let in-flight ordinary profile work finish on its
original runtime. Record each organization's effective models and back up its
model policy, including on installations using shipped defaults. Keep a copy
of any customized bundled `llm_model_setting.json`.

If you customized bundled defaults, prepare an updated policy from the effective
choices. Keep organization settings that already took precedence. Stop every
old config writer before the first publication of an evaluation model through
the upgraded writer, including on installations using shipped defaults. Save
generation and evaluation together when migrating distinct models. With the
upgraded release, verify every affected role before resuming work.

A local file written before format 16 can contain an evaluator that its writer
ignored. If startup refuses that file, stop the old writers and run
`reflexio config upgrade-file INPUT --output OUTPUT` to make a separate copy.
Check the evaluator in that copy against the effective policy you recorded.
Install the reviewed copy only after deciding whether to keep the evaluator.

| Former key | Organization field |
| --- | --- |
| `default_generation_model_name` | `llm_config.generation_model_name` |
| `default_evaluate_model_name` | `llm_config.evaluation_model_name` |
| `pre_retrieval_model_name` | `llm_config.pre_retrieval_model_name` |
| `should_run_model_name` | `llm_config.should_run_model_name` |

When copying a custom generation default, also set
`llm_config.evaluation_model_name` to the previously effective evaluation model
if it was different. This includes a provider-selected evaluation default.
Otherwise evaluation inherits the configured generation model as before.
A configuration write whose `llm_config` object omits `evaluation_model_name`,
such as a round trip through an SDK that predates the field, keeps the saved
evaluator. Send `"evaluation_model_name": null` to restore inheritance.
The shipped blank defaults require no migration. Source-package retries keep
their saved model ladder.

For rollback, first let in-flight ordinary profile work finish on the current
runtime, even if no settings need to change. Back up the current model policy,
then reconcile it with the pre-upgrade copy. Restore the relevant bundled values
for the exact rollback release. Undo migration-only overrides and remove
`evaluation_model_name` from the live policy if the rollback release cannot
carry it. Keep a distinct evaluator in the backup for re-upgrade and preserve
unrelated newer edits. Verify every affected role with the exact rollback
release while writes and workload dispatch are disabled. If the rollback
release cannot resolve a required model, keep work paused and repair forward.
Use the provider prefix shown above (e.g., `anthropic/` for Anthropic models). Set the corresponding API key in your `.env` file.

Retryable physical-request warnings record only the error type, reason and
numeric upstream status, never provider exception text or a traceback. They do
not attest logical completion: a failed primary can still succeed on backup.
Unrecovered exceptions continue to the existing caller, which owns durable
waiting, retry exhaustion and terminal failure reporting; this does not add a
global error for a provider outage.

Truncated structured responses may retain complete, valid list items, but the
combined result must still satisfy the full schema, including list bounds and
model validators. Aggregate validation failures enter the existing bounded
structured-output repair path with field/error-code diagnostics. They do not
become provider errors or silently discard excess items. Salvage is logged only
after the whole result validates; exhausted repair remains a typed failure.

Optionally set `MINIMAX_BACKUP_API_KEY` to another subscription's key. On explicit
MiniMax plan exhaustion (2056), text generation retries the same request/model
once with that key. The primary quota circuit opens immediately, skips blocked
calls between probes, and returns to primary after a successful probe. Backup
has its own circuit; if both fail, existing fallback/durable-wait behavior applies.
Deadlines, input/lease guards, structured-output validation and token accounting
still apply to every dispatched request. An empty or duplicate backup disables
the feature. Only the matching environment `MINIMAX_API_KEY` on the default
MiniMax endpoint may use it; different customer keys and custom endpoints cannot.
Generic rate limits, timeouts, authentication errors and invalid responses do
not activate credential fallback. Both accounts' quotas remain shared with their
other users. Logs identify the backup slot without logging credentials.

### Current model compatibility

LiteLLM `>=1.109.1,<2` is required; 1.109.1 is the release the suite is
qualified against. Releases 1.106.0 through 1.108.3 import the
proxy-only `mcp` package for every completion that passes `tools`, so tool calls
fail on a base install
([upstream issue](https://github.com/BerriAI/litellm/issues/46045)); 1.108.4 is
the first stable release carrying the fix. Explicit model overrides support OpenAI `gpt-6-astra`, `gpt-6.1-sol`,
`gpt-6-luna`, and Anthropic `claude-fable-5-1`, `claude-fable-5-2`,
`claude-opus-5-5`, `claude-sonnet-5-5`, plus the existing Haiku 4.5 model.
Direct `openai/` and `anthropic/` prefixes are supported; provider defaults
remain unchanged.

The latest-model adapter tests use the bundled LiteLLM catalog and local HTTP
fixtures: `uv run pytest tests/server/llm/test_latest_provider_models.py -o addopts=`.
They verify provider payloads, Responses routing, native schemas, and reasoning
continuity through tool loops and subprocess snapshots without paid calls.

The hard-timeout worker transports nonstreaming LiteLLM `ModelResponse` fields
as plain data and reconstructs the response with the SDK constructor in the
parent. Pickle compatibility alone is insufficient: deferred nested Pydantic
serializers initialized only in the child can fail in the parent. Private
`_hidden_params` travel separately to preserve cost and provenance metadata.
The fresh-interpreter fork regression is
`tests/server/llm/test_completion_response_transport.py`; in-process mocks do
not exercise this boundary. Other provider return types retain their existing
transport handling.

`ToolCallingChatResponse` carries optional `reasoning_content`, `thinking_blocks`,
`reasoning_items`, and `provider_specific_fields`. Tool history must replay these
unchanged along with tool calls and any accompanying text. For the qualified
GPT-6 and new Claude models, sampling fields are omitted after all overrides
except Luna temperature/top_p with explicit `reasoning_effort="none"`;
new Claude models reject forced tool selection. Missing catalog capabilities
are supplied only for the explicitly qualified IDs, without fabricated pricing
or persistent overrides of subsequently downloaded metadata.

MiniMax `minimax/MiniMax-M3.1-Flash-Preview` and Z.ai `zai/glm-5.3`,
`zai/glm-5.3-flash`, and `zai/glm-5.3-flashx` are also supported. Their tests
cover prompt-schema output, explicit reasoning-effort forwarding, rejection of
disabled thinking, and real subprocess tool exchanges against a local HTTP
server. These providers retain sampling settings and existing defaults.
FlashX routes to the general API and requires a corresponding key; the other
GLM models retain the existing coding-plan endpoint.

Z.ai models, including the `zai/glm-5.2` default, are supported through these
offline adapter tests but are not live-qualified: Reflexio holds no Z.ai
subscription, so no test calls the Z.ai API. Users who supply their own
`ZAI_API_KEY` remain supported. A live test whose model comes from
`resolve_model_name` skips when that resolution would select Z.ai
(`NOT_LIVE_QUALIFIED_PROVIDERS` in `reflexio/test_support/llm_credentials.py`).

Live MiniMax subscription smoke tests are opt-in, capped at 4096 output tokens
per call and two tool-loop steps, with no fallback ladder. Load
`MINIMAX_API_KEY` into the process before running:

```bash
RUN_LOW_PRIORITY=1 uv run pytest tests/e2e_tests/test_latest_secondary_providers_real_llm.py -q -o addopts= -rs
```

This file checks MiniMax M3 and M3.1 Preview text, JSON, and tool calls with
`assert_litellm_unpatched()` and actual process isolation. The tests
intentionally consume provider quota; normal offline suites skip them.

## Modifying API Schemas

Edit files in `reflexio/models/api_schema/`:
- `service_schemas.py` — main API request/response schemas
- `internal_schema.py` — internal data models
- `retriever_schema.py` — retriever-related schemas
- `validators.py` — validation logic

## Code Quality Tools

**Python:**
- **Ruff** — linting + formatting (config in `pyproject.toml`)
- **Pyright** — type checking (config in `pyrightconfig.json`, basic mode, Python 3.14)

```bash
uv run ruff check .             # Lint
uv run ruff format .            # Format
uv run pyright                  # Type check
```

**TypeScript/JavaScript (docs frontend):**
- **Biome** — linting and formatting (config in `docs/biome.json`)
- **tsc** — type checking

```bash
cd docs
npm run lint                    # Lint + format check (Biome)
npx tsc --noEmit                # Type check
```

## Testing

The pending-tool-call HTTP suites build static FastAPI routes once per module.
Each case still owns its SQLite database, request context, organization binding
and client. Fixture patches restore dependency overrides and request state even
on failure; closing the client preserves the suites' existing no-lifespan behavior.
Tests that exercise app construction or startup configuration need their own app.

The background-failure pairing guard reuses one complete AST traversal per scan.
Alias, call, stray-reference and decoded-string checks retain the full source;
enclosing-function ownership is built only when a scoped reporting call needs it.
The independent token inventory remains a separate coverage check.

- Framework: **pytest** with `pytest-xdist` (parallel via `-n auto`)
- Timeout: 120 seconds per test
- Coverage minimum: 65% (branch coverage enabled)
- Markers: `unit`, `integration`, `e2e`, `requires_credentials`

Run tests:
```bash
uv run pytest                          # all tests
uv run pytest tests/server/            # specific directory
uv run pytest -m unit                  # by marker
uv run pytest -k "test_name"           # by name
```

Collection-only pytest runs arm the session LiteLLM mock through wrapt's
post-import hook, avoiding the dependency import when no collected code needs it.
Actual test execution retains eager setup. An importing module still receives the
mocked completion function; cleanup disarms pending activation and restores an
active patch. `unpatched_litellm` retains its explicit live-test guard and restoration.
The credential floor uses the canonical provider-key mapping before detecting local
CLI providers, while retaining removed-environment validation and the no-key fallback.

### Writing Tests

- Place tests in `tests/` mirroring the source structure (e.g., `tests/server/` for `reflexio/server/`)
- Name test files `test_<module>.py`
- Use markers: `@pytest.mark.unit` (no network), `@pytest.mark.integration` (needs services), `@pytest.mark.e2e` (full stack), `@pytest.mark.requires_credentials` (needs API keys)
- Keep tests independent — no shared mutable state between tests

`test_sentence_encoder.py` replaces only the model constructor through a
function-scoped test-owned module, retaining real Torch device/thread behavior.
Real model loading remains covered separately by the opt-in
`test_nomic_embedding_realmodel_concurrency.py` qualification.

### Self-bootstrapping test harnesses

The test bootstrap redirects `REFLEXIO_LOG_DIR` and `LOCAL_STORAGE_PATH` to a
temporary directory before test collection uses storage. In-process E2E
fixtures also configure `StorageConfigSQLite` against a `tmp_path` fixture
(`tests/e2e_tests/conftest.py`). Together these guards keep tests from binding
production ports or writing to `~/.reflexio`.

If you add a future harness that boots services from a clean checkout, it must:

1. Sandbox storage: point `LOCAL_STORAGE_PATH` (or the SQLite `db_path`) at a temp dir, never the default `~/.reflexio/data/`.
2. Use non-default ports: pick a `1XXXX` form that mirrors the production `8061`/`8062` while staying clear of common dev ranges (e.g. `BACKEND_PORT=19061`, `DOCS_PORT=19062`, or higher), and refuse production ports (`8061`, `8062`) unless the user explicitly opts in.
3. Never use the real `$HOME` as the integration home; create a temp `INTEG_HOME` and export `HOME=$INTEG_HOME` before launching services so every subprocess inherits the isolated home.

Without these guards the harness binds `8061`/`8062` (already taken by a developer's running `reflexio services`) or writes to `~/.reflexio/data/`, clobbering the developer's installed state.

## Commit & PR Conventions

**Commit messages** — use conventional prefixes:
- `feat:` new feature
- `fix:` bug fix
- `refactor:` code change that neither fixes a bug nor adds a feature
- `docs:` documentation only
- `test:` adding or updating tests
- `chore:` maintenance (deps, CI, scripts)

**Pull requests:**
1. Create a feature branch from `main` (`feat/short-description` or `fix/short-description`)
2. Keep PRs focused — one concern per PR
3. Ensure lint, type checks, and tests pass before submitting
4. Write a clear PR description explaining **what** and **why**

## Client Distribution

The `client_dist/` directory contains a separate lightweight package (`reflexio-client`) for distribution. It symlinks back to `reflexio/` and builds only the client, models, and integrations submodules.

## Git Worktree Development

When working in a git worktree, services must run on different ports to avoid conflicts.

### Setup Checklist

1. `git worktree add ../reflexio-feature feature-branch`
2. `cd ../reflexio-feature`
3. Copy `.env` from main worktree
4. `uv sync && (cd docs && npm install)`
5. `export BACKEND_PORT=8091 DOCS_PORT=3001`
6. `./run_services.sh`

### Notes

- Do NOT modify `.env` for port variables — export in shell instead

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Port already in use | `./stop_services.sh` or `lsof -i :8061` to find the process |
| Services won't start | Check `.env` has at least one LLM API key set |
| `uv sync` fails | Ensure Python >= 3.14, try `uv self update` |
| Docs frontend won't start | Run `npm --prefix docs install` first |
| Import errors after pull | Run `uv sync` to update dependencies |

### CLI aggregation operations

`agent-playbooks aggregate` uses the existing durable submit/status APIs rather
than competing for immediate admission to the legacy aggregation endpoint. Only
one request is submitted per selected agent version. `--wait` follows its exact
operation/request/agent identity and reports success only from a committed
successful receipt with a result. Failure, mismatched identity, missing result
or polling deadline is a nonzero CLI outcome. Admission without `--wait` is
reported separately from completion. See [CLI usage](reflexio/cli/README.md#agent-playbooks)
for operation status, timeout and JSON output behavior.

### Query-vector cache ownership

Unified search reuses a query vector only within one storage instance's lifetime,
for the exact raw input, model, dimensions and query purpose. The cache, its key
and eviction, and the deadline-bounded call to the storage embedder live behind
`embed_query` in `reflexio/server/services/retrieval/query_embedding.py`; callers
choose how the call is admitted to their worker pool and handle its failures. A private identity
token avoids conflating separate provider/client configurations with the same
model name, without retaining their storage connections in the global LRU.
A digest represents the exact input without retaining the raw query in cache keys.
Text is not case-folded or whitespace-collapsed before cache lookup.

The existing cache expiration and global capacity settings remain independent
operational policy. Instance ownership is not an immutable model-version proof;
changing a provider behind a live instance can still require expiry or restart.
Do not remove expiration until the actual execution identity can invalidate it.

### Storage requirements for publishing

SQLite dataset ownership checks read an established owner without taking a writer
lock, so another connection's write transaction does not block that lookup in
WAL mode. First claims still use an atomic write transaction across processes;
foreign owners and legacy erasure barriers retain their existing rejection rules.
The read path requires the unchanged application-created ownership schema;
custom definitions, indexes or triggers retain the original claim validation.

SQLite initialization reads the current evaluation-index and aggregation schema
before replaying those migrations. Exact current aggregation definitions and the
current evaluation index skip their write work. Missing or changed definitions
retain the original upgrade and rollback paths, including atomic erasure-trigger
replacement. Other migrations still run; this is not a database initialization
cache. Equivalent legacy aggregation definitions may retain the slower path.
Current optimizer indexes are also retained when no legacy jobs need repair;
their comparison accepts whitespace differences emitted by the constraint rebuild.
Current session-outcome and playbook-diagnosis migrations inspect before taking
a writer lock, then recheck under the lock if an upgrade or subject repair is
needed. These checks preserve legacy classification, duplicate retirement,
governance subject backfills and serialized column upgrades. The stall-state
singleton is seeded only when absent, without resetting an existing stall.

SQLite deferred index failures raise `PostCommitStorageError` after the primary
commit; publish preserves the admitted request and reports deferred follow-up.
Extraction-runner and evaluation scheduling failures are contained independently
so one cannot prevent the other follow-up from running. If the extraction runner
cannot start, synchronous callers return deferred work without entering the
coverage waiter.
SQLite standalone write failures roll back their owned implicit transactions;
failures inside `commit_scope` leave rollback to the outer owner. Interrupted
scopes also roll back. Self-committing FTS/vector index operations roll back a
failed replacement so they cannot leave a writer lock behind. Aggregation prepares
agent-playbook embeddings and document expansion before its fenced write scope,
then uses prepared persistence for atomic row, lineage and cluster changes.

Custom storage backends must implement `add_request_if_absent(request) -> bool`
as an atomic insert that participates in `commit_scope`: return false for an
existing request ID without modifying it. The base implementation raises
`NotImplementedError`; a check followed by an upsert cannot safely substitute
for this operation. `add_request` retains its existing upsert contract for other
callers. Duplicate publishes may prepare embeddings before rejection; external
admission receipt replays still skip that preparation.

`ExtractionStreamStore.extraction_report(user_id, request_id)` returns the status
and output counts together using one SQL scope and admission lookup. Backends
with custom coverage implementations should override this operation too.
Standalone `extraction_status` and `extraction_counts` remain available. Publish
omits reporting fields on a post-commit reporting failure while preserving
`success=True` for the durable write. HTTP and client schemas are unchanged.

### Publish and retention ownership

Publish diagnostics capture one policy at HTTP entry and share it with the
handler and shielded worker. `REFLEXIO_PUBLISH_TIMING_MIN_MS=off` disables timing
(the default); a nonnegative integer enables it at that millisecond threshold,
with `0` reporting all requests. `REFLEXIO_PUBLISH_TIMING_INTERVAL_SECONDS`
remains the independent per-org throttle window (default 60 seconds; `0` disables
throttling). The two record types have separate throttle populations, allowing
at most two lines per org per interval. An in-flight request retains its captured
policy; environment edits affect the next request.

Absent or blank `REFLEXIO_PUBLISH_TIMING_MIN_MS` disables diagnostics. Removed
legacy enable/threshold assignments fail with a migration message, even when
canonical policy is supplied. Invalid canonical thresholds raise without echoing
the value; invalid throttle intervals retain their 60 second fallback. Preserve
managed presets' effective policy when upgrading. See the
[configuration upgrade guide](docs/configuration-upgrade.md).
`publish_timing.total_ms` retains its admission-to-worker-completion
boundary. `publish_http_timing.http_total_ms` measures ASGI entry through sending
the final response body, including authentication/dependencies and response work.
Both share a generated `timing_id`; no request bodies or credentials are logged.
The HTTP record reports `before_handler_ms`, `handler_ms`, `after_handler_ms`,
HTTP status and `response_complete`/`handler_completed`. Missing handler fields
mean the handler did not start or had not finished when HTTP ended; a later
shielded worker can still emit its own record with the same ID. Status 0 means
no response status was observed. Post-response background work is excluded.
Explicit extraction waiting counts in HTTP duration and is marked
`wait_for_response=1`; it remains outside the handler timer. HTTP measurements
exclude network time before ASGI entry and after ASGI send, so are not client RTT.

New top-level handler phases are `publish_config` (the three pre-admission
configuration reads), `worker_dispatch`, and `evaluation_schedule`. The latter
contains the `evaluation_config` child timer, which must not be added again when
calculating unattributed time. Configuration freshness is unchanged. Enterprise HTTP `auth_binding` and
`billing_gate` timers are subsets of `before_handler_ms`: billing dependency
construction and other middleware/framework work remain in the remainder.
`body_received_ms` (with `body_bytes`) is the part of `before_handler_ms` until
the app holds the complete request body, mostly client upload;
`body_to_handler_ms` is the rest: JSON parsing, validation and dependencies.
The publish body (and every body whose model has a top-level list of models)
is declared with `off_loop_body(Model)`, so its model validation runs in a
worker thread rather than on the event loop that also serves `/health/live`;
the OpenAPI schema and 422 bodies are unchanged. Loop stalls are visible as the
`event_loop.lag` gauge (worst lag per minute, milliseconds) and a WARNING
`event=event_loop_lag` line for any stall of 1 s or more. Garbage-collector
pauses, which hold the GIL and so stall every thread at once, are reported
beside it: a `gc.pause.max` gauge (longest collection in the same window,
milliseconds) and a WARNING `event=gc_pause` line (generation, duration,
collected and uncollectable counts) for any collection of 100 ms or more. The
app lifespan calls `gc.freeze()` once per process, after imports and app
construction and before any scheduler thread, capability startup or forked LLM
worker, so startup objects leave later full collections and forked children do
not dirty their pages by collecting them. Collection thresholds are unchanged.

A publish whose `request_id` is already committed is answered before embedding
preparation: `replay_check` is the existence read every non-receipt publish
makes, and `replay` covers the answer, with `replay_read` (the stored request
and interactions) and `replay_compare` (the exact-retry check) inside it.

Each app composer installs the pure-ASGI timing middleware outermost. Enterprise's
outer instance owns collection, including limited-key rejection, while the
inherited OSS instance passes through the already-open scope.

HTTP publishing runs inside `scheduler_managed_retention()` in the server
adapter. The library's inline retention helper skips that context without
advancing its per-org throttle. Direct embedded calls still sweep at most once
every 300 seconds, including calls with `defer_learning=True`. Context ownership
is reset on exit and does not suppress independent embedded calls in other threads.
`retention_ms` records time in that helper (normally zero for HTTP).

Server row caps are enforced by `LineageGCScheduler` under each project's scope
and application credential. Positive caps start the scheduler independently of
other GC feature flags. It attempts a tick at startup when elected leader, then
waits the code-owned daily housekeeping cadence after a successful tick (86400
seconds, 24 hours). Failed ticks receive bounded retries at up to 300-second intervals.
The sweep still protects unfinished extraction inputs, overlap context and
retention holds; caps may be exceeded between sweeps. Publishing acknowledges
the durable admission transaction and does not wait for this housekeeping.

`RetentionMixin` enters the backend's `_retention_scope` around each complete
public operation, including nested calls and failure unwinding. Its default is
a no-op: SQLite and existing backends gain no extra transaction or connection.
A backend with project credentials can use this one boundary to pin cleanup's
credential and refuse an incompatible active transaction before any SQL,
instead of relying on ambient defaults separately in every retention hook.

Projects with a retrieval-evidence collector reclaim orphaned retrieval logs
under this same lease. A ready collector owns the lifetime of retrieval logs,
including during a transient scan failure. Older adapters and databases waiting
on the cursor index inherit `REFLEXIO_OPERATIONAL_ROW_LIMIT`. Unfinished scans
resume for affected projects between full sweeps. After the maintenance retry
budget is spent without scan progress, the project waits for the next full sweep.
Remove explicit values of
`REFLEXIO_ROW_LIMIT_PLAYBOOK_RETRIEVAL_LOGS` from launch environments. The
blank shipped in older environment files is treated as unset.

Cleanup's simple lock is acquired atomically and released only with its holder's
token. If storage raises during release, the manager retains that token for an
explicit retry. A definitive release result forgets the token, including when a
stale takeover means the original holder no longer owns the lock. Retrying after
a lost commit response therefore cannot clear a successor's lock. The retention
sweep itself still attempts release once; this does not add automatic retries.

### Sparse aggregation discovery

`PlaybookAggregationScheduler` accepts an optional `scope_inventory_provider`.
A provider that yields only contexts with due work must also supply the complete
live set of `(org_id, project_id)` tuples for pruning retry and repair state.
An unavailable inventory returns `None` or raises; an empty inventory means
there are no live scopes. Failed or interrupted scans never prune. Existing
full-sweep providers need no changes. Claims and execution are unchanged.

Organization failure streaks belong to the scheduler. Explicit aggregation
reports claim completion back to it, including contention, before executing work;
operation and finalization failures keep their separate scopes. A failed claim
does not reset the organization streak. Durable-operation finalization uses
`playbook-aggregation-operation-finalize:`; incremental finalization uses
`playbook-aggregation-finalize:` so one path cannot clear the other's failures.

## Operational health measurements

`reflexio.server.operational_metrics` is an optional, vendor-neutral health sink.
Deployments register it with `HookRegistry.set_operational_metrics`; without a
sink, emission is a no-op. Sink errors never change application behavior.
This is separate from billable usage events and trace sampling.

The durable worker records claimed non-idle attempt outcomes and duration,
explicit retries, and successful durable commits after the transaction exits.
Window attempts and side-effect delivery attempts are separate. LLM measurements
cover the whole fallback ladder: recovered fallback is success; exhausted calls
are failure; guard cancellation is separate. Call sites emit no user, tenant,
prompt, model endpoint, or request identifiers.

Learning status reports committed cursor coverage, so `done` can precede durable
effect delivery. If erasure removes a committed window during delivery, the
worker records an effects attempt with outcome `cancelled` and does not retry
the deleted window. Cancellation requires an authoritative scoped absence check;
a surviving window with an expired or superseded lease still warns and retries,
and a failed absence check remains an operational failure.

Sparse aggregation consumers can use `on_work_claimed(context)` to requeue a scope
for the next normal tick. The callback runs only after a successful authoritative
claim, within the existing failure/finalization handling; an empty claim does not
requeue. This preserves draining cadence when many items share one scope.

Sparse providers can retain failed scopes with `on_scope_deferred(context, delay)`;
the scheduler emits it on pre-claim failures and when skipping existing backoff.
The provider should retain the scope until that remaining delay expires.


### Preference corrections and explicit forgetting

The profile author and deduplicator distinguish a changed fact from an instruction
about stored memory. "I'm not into this band anymore" updates a preference;
"forget my preference for this band" authorizes scoped forgetting. An assistant's
unanswered offer to update/delete, a polite thanks, negated forgetting, and
uncertainty do not authorize deletion. Preserve useful history and unrelated facts.

The author emits `explicit_forget_quote=null` for corrections. The consolidator
checks the meaning of original User evidence before selecting deletion; generated
"Requested removal of" content and a quote appearing in User text do not themselves
establish intent. Runtime quote validation binds provenance and owner/version/native
erasure handling; it is not a semantic intent classifier. Prompt examples and
mechanics tests do not prove model reliability: that requires recorded contrasting
model/native cases. Earlier frozen prompt identities remain loadable for recovery.

### Profile search selection

Multilingual E5 unified search uses Profile Fusion V2 for user-scoped hybrid
requests with the default five-result limit (including null, which resolves to
five), no explicit threshold, and no relevance-floor or temporal-reordering
intervention. A full native five performs one profile-only FTS retrieval, using
unique non-stop query words of length at least three joined by OR, in source
order up to 2,000 characters. From a secondary pool larger than five, the first
two identities outside the native top three precede that protected native prefix.
Sparse nonempty results instead append unseen identities from one relaxed hybrid
retrieval. Empty results retain their existing behavior except for eligible
Jev mixed requests selecting exactly PROFILE and USER: when primary retrieval
succeeded and a native USER anchor remains, one bounded relaxed profile lookup
may recover profiles for the joint judge to assess. No profile is force-added to
the final result. PROFILE-only, other arm combinations, empty USER results and
unqualified policies do not gain an empty-result lookup. This explicitly expands
recall for that mixed policy and can add one same-scope native query. No extra
query embedding or selection model is created.

`retrieval.profile_selection` owns this policy; unified search keeps retrieval,
recency, time/scope filters, session exclusions and accepted-response recording.
Secondary retrieval uses the original storage/executor and request deadline.
Failure or expiry refuses the search before served-state recording. Existing
agent and user playbook selection remain independent. The selected method is
one production path, without an experiment flag or a second engine.

### Joint playbook selection

A deployment may install `JOINT_PLAYBOOK_SELECTOR` for unified `/api/search`.
Native retrieval keeps its existing scope and filters, then supplies up to twenty
candidates per playbook type after native temporal ordering. The provider receives
the same resolved standalone query used by native retrieval. The selected provider
orders or removes those original objects while preserving their native
identifiers. Unified search finalization caps the
selected agents at five, suppresses their source user playbooks, then caps the
remaining users at five. Finalization respects a smaller caller `top_k`. Profile retrieval and Profile Fusion retain their
existing limits and policy. When a mixed request needs scored recency retrieval
and different profile/playbook pool sizes, two bounded scored storage calls
preserve each arm's original SQL candidate population. This adds a storage round
trip that staging latency qualification measures. Other search endpoints keep
their existing behavior.

The joint provider replaces the per-type selectors on this path. A provider
failure raises `ReadinessUnavailableError`, which the API reports as unavailable.
An accepted selection may legitimately return empty lists. Joint selection also
refuses unavailable source linkage before accepting the result. Session dedup records
only the final response after acceptance. A deployment without the joint provider
uses the existing native/per-type selection path.

### Search request deadlines

The HTTP search work budget is `REFLEXIO_SEARCH_TIMEOUT_SECONDS` for unified
search, profiles, user/agent playbooks, interactions, profile reranking and
GET `/api/storage_stats`:
finite nonnegative seconds, default `5`. Zero inherits the original HTTP
backstop (normally 60 seconds, or the existing synchronous/wait budget).
Positive values are also bounded by that backstop. Blank means the documented
default; negative, nonnumeric and nonfinite values refuse startup.

Body buffering, authentication, dispatch, concurrency admission and retrieval share one absolute
server-arrival deadline. Queued finalization must enter before that deadline.
Once the response is accepted, durable writes share the remaining original HTTP
budget; no fresh five-second window or per-phase clock is created. Accepted
success cannot become a late 504. This intentionally replaces the former
renewed five-second commit window: an accepted response may wait longer for
durable writes, but never receives a new clock beyond the original HTTP budget.
Admission and connection ownership remain
held until actual workers and cleanup finish. These are cooperative deadlines,
not forced Python-thread termination. Embedded calls retain no request scope.

Unified search's query reformulation and query embedding share one provider
sub-budget that ends `SEARCH_FALLBACK_RESERVE_SECONDS` (1 second, in
`unified_search_service.py`) before the search deadline. Both fail open, and
a failing or hanging provider still leaves that reserve for the fallback: the
original query, and FTS when the embedding failed. The search then answers
(degraded to FTS when the embedding failed) instead of returning a 504. With
less than the reserve left when Phase A starts, it makes no provider call and
goes straight to the fallback. Because HTTP clients bound connect and read
separately, the query-embedding call runs on the search worker pool and the
request stops waiting for it at the sub-budget; a provider still running then
stays owned by the request, which keeps its admission until it exits. Such
embeddings keep their workers, so query embeddings together may hold all but
one Phase B fan-out of workers (three, one per entity arm); an embedding that
finds that share full is refused and the search degrades to FTS. A pool of
`REFLEXIO_SEARCH_FANOUT_WORKERS` at or below three therefore serves
deadline-bound unified search with FTS only.
Reformulation's completion is already killed at the deadline in its child
process.

`REFLEXIO_SEARCH_DEADLINE_ENABLED` is retired and rejected, including blank
assignments and assignments alongside the new setting. Preserve former `true`
with `REFLEXIO_SEARCH_TIMEOUT_SECONDS=5`, or former `false` with `0`, then remove
the old assignment. Change task environment and image together when upgrading;
an older image does not read the new setting. The inherited mode now propagates
the transport's deadline into workers too. Timing and connection recovery remain
active in every mode. Expiry reports `search_deadline` when the configured work
budget wins and `backstop_timeout` when the HTTP budget wins, without partial
results. Tracing sampling never controls request timing or outcome metrics.

The separate `REFLEXIO_SEARCH_CONCURRENCY_TIMEOUT_SECONDS` queue clock is retired
and rejected, including blank assignments. Remove it and select the total search
budget; there is no exact conversion from independent queue and execution limits.
Do not automatically copy the former queue value. All seven HTTP read routes now use the
same total budget (default five seconds); use zero to inherit their original
transport backstop. Queued cancellation wakes admission without a polling timer.
Admission expiry now returns 504 rather than the former early queue-only 429;
process-capacity exhaustion remains 503. Per-org concurrency sizes are unchanged.
Successful direct-route metering and exposure writes now follow the same response
acceptance boundary as unified search. Internal limiter callers can still supply
an explicit per-call wait; they receive no implicit HTTP search clock. Without
an ingress deadline they must explicitly pass `timeout_seconds` or `wait_forever`;
a missing owner fails before waiting. Custom HTTP hosts must install
`SearchRuntimeMiddleware` at ingress. Ordinary
embedded SDK search methods still acquire neither HTTP scope nor admission.

Retiring the independent queue policy removes one supported environment input.
No fixed queue timeout replaces it.

A backend that guarantees bounded connection admission, statement execution,
and cleanup can opt in through `_can_run_bounded_combined_search`. The combined
read then runs on the bounded request worker outside a caller-owned transaction.
Unscoped calls and other backends use the existing search executor.

### Mutation testing

The enterprise weekly workflow runs the locked mutmut version on self-hosted
background compute. The configuration uses mutmut 3.8+ list-based `source_paths` and
`pytest_add_cli_args_test_selection`
and `pytest_add_cli_args`; pytest runs serially inside each of the two mutation
children and excludes integration, e2e and paid-provider cases.
Use the console entry point with the locked version: older mutmut 3.5 crashes
when baseline tests start multiprocessing spawn workers.

Run locally with `nice -n 10 uv run mutmut run --max-children 2`, then
`uv run mutmut results --all true` and `uv run mutmut export-cicd-stats`.
Results are in `mutants/mutmut-cicd-stats.json`. The old `--paths-to-mutate`
option and `html` command are unsupported. The former feedback utility target
was removed because that source module no longer exists. `also_copy` supplies
the remaining package so selected mutated modules can import their dependencies,
plus the skill bundles, method documentation, committed `.env.example`
template and `.github/workflows/` (the upstream canary's contract test reads
its workflow) used during test collection and CLI contract checks.
`test_actual_mutation_workspace_collects_the_whole_selection` fails when a
selected test module cannot import inside that relocated copy. Actual `.env`
files and developer credentials are not copied into mutation workspaces.

Mutation workers exit via `os._exit`. The mutation-only pytest hooks therefore
remove each session's factory-owned temporary directory after fixture teardown,
and record fixture-drain calls against the originating test. Uncaught ENOSPC or
SQLITE_FULL (including wrapped causes and nested exception groups) exits with
infrastructure status 35, so scratch exhaustion cannot count as a killed mutant.
Ordinary pytest temporary file retention is unchanged. Real-engine lifecycle
controls live in
`tests/scripts/test_mutation_scratch.py`.

Those lifecycle controls and the generated-project ordering controls in
`tests/scripts/test_mutation_configuration.py` run tiny synchronous projects
with the real engine and copied production hooks. Their child processes disable
pytest plugin autoload and explicitly load `pytest_timeout`, avoiding unrelated
plugin startup in each independent scenario. Actual repository-workspace
collection, repository test suites and the weekly mutation workflow keep their
normal plugin configuration; all lifecycle, storage-failure, fixture-teardown
and ordering scenarios remain independent.


The test bootstrap adds the directory immediately above `tests/` to the import
path. During mutation testing this is `mutants/`, not the original checkout;
importing original sources hides generated mutants from coverage. The bootstrap
regression exercises both layouts in isolated processes with distinct packages.

Mutation pytest bootstraps select an empty, owned temporary environment file before loading configuration or importing the server, preventing collection from creating a persistent user `.env`. Ordinary pytest retains its provider credential loading.

### Candidate reviewer prompt

The active `playbook_candidate_review` prompt is v1.3.0. Earlier experimental
versions and their paired reason-code evaluation harness were retired; they remain
in git history. A new reviewer experiment ships its own comparison harness and
stays `active: false` until its qualification gate passes.

### Local docs network binding

The docs server started by `reflexio services start` binds to `127.0.0.1`, just
like the standalone backend. For remote browsing, forward the docs and backend
ports through SSH; an API key is still required when configured. This does not
change the bind address of production containers or custom embedded backend apps.

## Generation completion and CLI errors

`publish` exits nonzero when the server reports a failure (`success=False`),
in both human and `--json` modes. JSON failures use the standard `ok:false`
error envelope. File/JSONL batches stop at the first rejection: earlier accepted
payloads stay accepted and later payloads are not sent. Inspect those earlier
results before retrying; rerunning the entire input can duplicate accepted data.
Post-commit follow-up failures return accepted work with a warning rather than
a false admission failure. An accepted publish with deferred extraction remains successful; acceptance and
learning completion are separate states.

`user-profiles regenerate --wait` and `user-playbooks regenerate --wait` report
success after generation completes and any nonempty output is promoted. A
successful zero-output attempt skips automatic promotion and reports zero
promoted records; it does not change existing rows through promotion. Explicit
upgrade commands retain their existing no-pending behavior. An omitted generated
count stays unknown (`None`) in the SDK and does not trigger the zero-output skip. Failed or canceled
batches exit nonzero in text and `--json` modes, leave valid pending output stored,
and skip automatic promotion. A promotion failure also exits nonzero. Inspect
operation status and pending records before retrying; regeneration can delete
prior pending records, so a blind whole-batch retry is not a safe recovery.

Batch progress is `failed` if any selected user fails. Cancellation remains
`cancelled`; both terminal outcomes retain processed/failed-user statistics and
generated counts. A successful batch may legitimately produce zero records.
A synchronous SDK polling error reports `success=False`: acceptance does not
prove completion. Generated counts represent records, rather than processed users.

Synchronous regeneration requires a server that assigns an attempt ID at admission.
Deploy the matching server before rolling out SDK 0.2.32 clients using `--wait`.
Older servers return a service label instead; the SDK reports non-success rather
than treating an unrelated completion as its own. Admission is atomic; a busy
service rejects another rerun without starting it. Selection/no-work/preparation
failures are recorded against the admitted attempt. Cancellation requested during
selection survives batch initialization; stale workers cannot replace newer progress.
Exact attempt IDs tolerate client/server clock skew and remain in final SDK responses.
Asynchronous submission remains fire-and-forget.

### Prepared playbook evidence references

Prepared playbook extraction uses exact visible source-span references such as
`i7:content:0:32`; a turn label such as `T1` can refer to several fragments and
cannot substitute for a span reference. Shared ordinary and expert message
construction includes the existing prepared-source citation instruction whenever
an overflow presentation is active, including direct and resumed construction.
The overflow call factory reuses these messages rather than appending a second
instruction. Unprepared extraction keeps its turn-reference contract. Strict
source visibility validation, bounded corrective repair, and evidence-carrier
limits are unchanged.

### Supabase storage schema compatibility

`StorageConfigSupabase` accepts legacy `read_url`/`read_key` fields only to discard
them during normalization; they are absent from canonical output and the schema.
Enterprise Supabase reads use native SQL, so these HTTP reader fields did not
select a replica. `StorageConfigPostgres.read_db_url` and reader pool settings
remain supported for actual native replica routing.

### Stored configuration validation

Persisted reads use `validate_stored_config`: removed unknown fields are ignored
and missing fields use schema defaults, but invalid recognized values raise
`StoredConfigurationError` from `reflexio.config_migration`. Existing
`ConfigurationMigrationError` subclasses remain within this family. Local-file
loading and CLI storage discovery propagate these errors rather than creating or
writing a default policy. Correct the saved configuration before retrying.
Errors and adapter logs name only top-level schema settings; supplied values and
dynamic dictionary keys are omitted. API writes still use ordinary Pydantic
validation. Missing-file, unreadable JSON/decryption and explicit legacy-disk
handling are separate existing contracts, not changed by this validation rule.

### Durable extraction timing

An overflow coordinator shares its original absolute turn deadline with every
provider call in `provider_scope`, including main-thread consolidation after
cached agent output. The existing five-second finish margin is reserved once in
that shared deadline; provider guards do not subtract it again. Nested caller
deadlines can only tighten the bound. Per-call tenant timeouts, turn budgets,
slot waits, fallback walks and durable attempt quotas keep their existing limits.
An expired scope sends no new provider request; ordinary calls outside the
coordinator retain their existing timeout policy.


`reflexio/durable_learning_policy.py` resolves background discovery timing once
before worker construction. `REFLEXIO_DURABLE_LEARNING_POLL_SECONDS` controls
pickup latency and discovery read load (default 2 seconds);
`REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS` controls renewable background claim
lifetime and worker-loss recovery (default 300 seconds). These are independent
supported deployment inputs again: the previous retirement fixed their values
without removing their operational purpose. Valid custom values now take effect;
review complete resolved deployment settings when upgrading from the retirement.

Blank values select defaults. Poll seconds must be finite and positive within
`threading.TIMEOUT_MAX`; lease seconds must be positive integral seconds within
signed-64-bit epoch and heartbeat wait headroom. Integral decimal spellings remain
accepted. Invalid values fail startup without disclosing supplied values.
`resolve_discovery_timing(mapping)` and `validate_discovery_timing_env(mapping)`
use the supplied mapping exclusively, even when empty. Scheduler and enterprise
failure reporting capture the same policy at construction; restart to change it.

Worker capacity remains independently configurable through
`REFLEXIO_PUBLISH_LEARNING_WORKERS`. Claim fencing and heartbeat renewal are
unchanged. Explicit/manual user leases and pending-run claims retain separate
lifetimes and are not controlled by these background discovery settings.


Housekeeping cadence and lineage timing migration checks live in
`reflexio/housekeeping_policy.py`. The former `lineage_gc.poll_interval_seconds`
accepts only its legacy default (86400) and is absent from canonical configuration;
custom lineage cadence still requires explicit migration. In contrast,
`governance_retention.audit_events_delete_batch_limit` is supported again: a
positive integer up to PostgreSQL int32, default 500. Enterprise audit cleanup
applies the configured limit separately to audit events and erasure tombstones
in the existing transaction. The earlier retirement did not eliminate this
throughput/transaction-size choice. Stored custom values are preserved; invalid
values fail loading without resetting other saved policy. Audit expiration uses
one `audit_events_max_age_days`: zero retains indefinitely, positive days select
the exact permitted age. Grace windows and holds remain independent. OSS accepts this enterprise
policy without executing audit-event cleanup.

Local file generation3 converts the historical audit enable/days pair before
serving. False or absent enablement becomes zero even when a custom positive age
was saved. True retains the historical age (365 only when it was absent). Dormant
ages are validated, and exact original bytes retain disabled custom ages for
deliberate recovery. Current reads reject both retired names. A previously ignored
`audit_events_max_age_days` in an older generation requires explicit offline
conversion; conflicting old/new fields require selecting one policy. Current
publication stamps generation3. Startup never replays the broad alias converter.

### Session outcome cutovers

SQLite cutover membership matches both user and session. Transactional stores
may mark `SessionJudgmentInputs.requests_ordered` to preserve database ordering
before public timestamps are converted to whole seconds. The internal
`OutcomePrefixPrecondition.verdict_settled_at` accepts fractional epoch seconds;
public outcome timestamps keep their existing integer representation.

Canonical trajectory encoding reuses successful encodings of short built-in
strings within one serialization: at most 256 entries of at most 128 code points.
Each materialized or streaming encoding call owns a fresh cache. Large strings
and string subclasses retain the existing uncached path; canonical bytes,
digests, UTF-16 key ordering, validation and depth limits remain unchanged.


### Inference endpoint and process ownership

`reflexio.inference_launch` is the import-light shared resolver for provider URLs,
CLI ordinary-child ownership, and enterprise Docker startup/health gating. An
explicit `REFLEXIO_EMBEDDING_SERVICE_URL`, including localhost, attaches to a
caller-owned process. With no URL, the launcher owns the separate inference
child; API workers never load the local model. The enterprise API-local query
child retains its independent reserved route.

The legacy daemon hostname and disable-local switch are retired. Custom legacy
hostname-only routes or disabled ordinary startup without an endpoint raise a
value-free `ConfigurationMigrationError`; specify the full URL to migrate.
Hostname-based local-service routes used a 30-second request default, while an
explicit URL selects the existing 2-second internal-service default. Set
`REFLEXIO_EMBEDDING_SERVICE_TIMEOUT_MS` explicitly when preserving that older
budget. Shadowed legacy settings do not override a canonical URL.


### Pending information request admission

`max_pending_followups_per_scope`, including its `tool_overrides.*` form, is
retired. It selected a warning after a separate backlog query; it never limited
admission. Old values are ignored and omitted from canonical configuration,
without replacing them with a fixed threshold. `ask_human` now goes directly to
the durable create-or-attach operation, so failure of an observational count
cannot prevent request creation. TTLs, per-tool answer relevance/cache/validity,
retry budgets and signing-secret rotation retain their existing authority.

The `pending_followup_soft_cap_exceeded` warning is deliberately removed. Migrate
any log rules using that event explicitly. Existing created/attached events and
`extraction_agent_async_info_requested` usage outcomes remain; those describe
requests, not an aggregate unresolved-dependency backlog gauge.

Admitted profile packages retain their original pending-policy snapshot and
contract digest when reconstructed or consumed after upgrade. Only the retired
warning fields may differ from live configuration; unknown fields, signing-secret
digests and real execution policy remain strict. Never rewrite a stored snapshot
or reset paid-attempt journals to make an old package resume.

### Shared maintenance scheduling

`REFLEXIO_MAINTENANCE_INTERVAL_SECONDS` sets the process-level cadence for
lineage, row-cap and registered retention maintenance (positive integer seconds,
default 86400; blank uses the default, invalid/zero/negative values fail).
`MaintenanceSchedule` captures that interval, the leader gate and healthy-wait
provider before bootstrap configuration reads. The composer installs one complete
schedule with `set_maintenance_schedule`; later installs do not change an
existing worker. Standalone OSS waits the captured interval after healthy work;
enterprise may align first and subsequent healthy waits to its UTC anchor.

Three bounded fast retries use min(300,cadence), then back off to the healthy
schedule. The separate no-organizations bootstrap retry stays five seconds.
Always-global sweeps still run before bootstrap discovery, and registered sweeps
and row caps still admit the worker when bootstrap policy cannot be read. This
does not make an unreadable organization's own storage/config usable.

Per-org retention holds, ages, batches and scope remain independent. Retired
`lineage_gc.poll_interval_seconds` custom values still require explicit migration
to a fleet policy; a bootstrap org is not a schedule authority for every org.

## Stored configuration upgrades

`reflexio/config_migration.py::canonicalize_config_document` explicitly rewrites
historical names, shapes and retired controls before validating a canonical
saved document. It preserves unknown metadata and does not materialize schema
defaults. Conversion is idempotent and does not mutate its input. Storage
identity and credentials retain their separate strict validation path.

Normal API validation and `validate_stored_config` validate current names; they
do not invoke the explicit converter. In particular, current reads and writes
reject the retired `shadow_comparison_judge_prompt_version` label. Conversion
validates its historical nonempty-string shape and removes it. It never selected
the rendered template: `ShadowComparisonRubric` now derives verdict provenance
and current dashboard cohorts from the actual PromptManager template version
and content digest. Historical verdict labels remain unchanged and are not
relabelled as verified template identities. Explicit PromptManager overrides
remain actual prompt-selection policy.

### Local file upgrades

`reflexio/config_file.py::LocalConfigFile` owns the local file format, strict
reads, publication and pre-launch preparation. The logical schema owner may
supply a pure validator; the SDK validator remains the default. Enterprise
implicit-storage validation must not insert a storage field into the raw file
merely to satisfy the SDK schema. The unmarked generation0 is the
previous canonical schema. Generation1 records `_reflexio_config_file` alongside
the raw configuration. This metadata is stripped before logical Config/API
validation and is not a tuning field. A saved current-generation file rejects
retired names; request-time reads never translate or rewrite them.

`reflexio services start` and `python -m reflexio.server` with the default OSS
app prepare the selected local org before strict storage discovery. Stop old
writers before upgrading. Preparation preflights the requested backend port;
this checks the requested bind address even without PID inspection tools, but
neither reserves it nor proves that writers on other addresses or ports stopped.
On POSIX the kernel probe permits normal TIME_WAIT reuse on that address;
Windows retains exclusive address ownership instead of forcible reuse. The shared native file
lock serializes cooperating current writers, not arbitrary editors or old SDKs.
A changed source/link observed during preparation aborts publication.

Automatic generation0 preparation converts the retired agent pair; generations0/1
also consolidate retrieval flooring into `retrieval_floor.candidate_pool_size`.
Zero disables flooring; a positive budget enables it when a reranker is available.
The three calibrated/explicit per-arm score thresholds remain independent.
An old disabled policy becomes zero even if it stored a positive dormant pool;
its exact original preserves that dormant value for deliberate later changes.
Old enabled policies retain their configured positive pool (formerly default30).
Generation1 already owns canonical agent policy and never replays its old names.
It validates the complete result, preserves unrelated raw fields and database
identity, and stores the exact original bytes under
`configs/.config-migrations/<config filename>/<sha256>.json` with owner-only file
permissions. On POSIX, backup directory entries are synced before the file replacement.
The version and converted document land in one atomic replacement. A repeat
start validates and leaves the current file unchanged. Symlinked configurations
keep their backing file; dangling links fail rather than initialize defaults.
Explicit `--storage sqlite` preserves an existing SQLite database path, including
an untagged SQLite config, and edits no unrelated raw settings.

A generation0 file containing `agent_playbooks_enabled` is ambiguous: the old
schema ignored that key, so treating it as consent could enable vetoed work.
A generation0/1 file containing `retrieval_floor.candidate_pool_size` is likewise
ambiguous because those schemas ignored it, even alongside old switches.
Automatic startup refuses ambiguous policy. Deliberately review that policy and use
`reflexio config upgrade-file old.json --output canonical.json`; its output
records the current file generation and can be installed while writers are
stopped. The original is retained unchanged. The pure
`canonicalize_config_document` converter remains a logical-document interface
without file metadata; only the file command adds the format generation.
Unsupported older aliases, unknown/future generations and invalid values stay
fail-closed; automatic preparation does not invoke the broad historical converter.

Custom ASGI/embedded hosts, including direct
`uvicorn reflexio.server.api:app`, own their upgrade lifecycle. After stopping
writers, explicitly call `reflexio.cli.config_upgrade.prepare_local_config`
before creating serving request contexts. Preparation does not run inside ASGI
lifespan: uvicorn may execute lifespan before discovering a failed bind.
Enterprise remote configuration uses its existing versioned auth-row migration
owner, not this local-file mechanism. A plugin bundle must prepare before its
SQLite identity pin and make that pin through the same raw file owner; source
merges alone do not update already installed bundles.

For standalone saved files, run
`reflexio config upgrade-file old.json --output canonical.json`. The complete
input is retained unchanged; the current-generation output is replaced atomically
with restrictive temporary-file permissions. The command never calls the backend or edits `.env`.
Hosts loading stored organization/project settings must own a versioned startup
upgrade and close incompatible writers before admitting the new strict reader.
A copied document or schema change alone does not perform that deployment.

### Embedding HTTP request capacity

`reflexio.embedding_requests.embedding_request_max_texts()` owns the existing
`REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST` policy for SDK and gateway
callers. Unset/blank defaults to 32; positive overrides are preserved; invalid
values fall back to the same default with a name-only warning. This HTTP input
count is independent of encoder batching, server microbatch capacity, and the
query-isolation path's single-text requests.

### Positive LLM deadlines

LLM dispatch, fallback, repair and provider admission use the actual remaining
operation deadline. There is no private minimum-turn duration: a positive short
budget can complete a fast call; an expired one never dispatches. Provider and
whole-walk bounds, configured grace, cancellation and late-result accounting
remain enforced. Grace is reserved when it fits; otherwise the remaining time
bounds both provider I/O and the subprocess instead of imposing a one-second
provider timeout beyond the caller's cutoff.

The completion child receives the effective absolute deadline and checks it after
provider initialization, immediately before dispatch. Startup cannot authorize a
provider call after expiry. A shorter configured provider I/O timeout remains
a bound even when the remaining caller time is shorter than cleanup grace.

### OpenAI-compatible gateways, including OrcaRouter (#492)

Use the existing `APIKeyConfig.custom_endpoint` setting for a compatible chat
gateway. It supplies transport credentials; select the model on the client or
through the existing role settings. Prefix the
**gateway model id** with `openai/` so LiteLLM uses its OpenAI-compatible adapter:

```python
import os

from reflexio.models.config_schema import APIKeyConfig, CustomEndpointConfig
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMConfig

keys = APIKeyConfig(
    custom_endpoint=CustomEndpointConfig(
        api_key=os.environ["ORCAROUTER_API_KEY"],
        api_base="https://api.orcarouter.ai/v1",
    )
)
client = LiteLLMClient(
    LiteLLMConfig(model="openai/orcarouter/auto", api_key_config=keys)
)
response = client.generate_chat_response([{"role": "user", "content": "Hello"}])
```

For Reflexio's backend, store this `keys` object in the existing
`Config.api_key_config` field and select `llm_config.generation_model_name`
(for example `openai/orcarouter/auto`) using the deployment's configurator.
Optional should-run and pre-retrieval model choices override that default;
embeddings keep their independent provider. The snippet
above constructs an individual LLM client; it does not change a running
backend's configuration. `ORCAROUTER_API_KEY` here is a caller-provided variable,
not an automatically detected Reflexio provider variable.

[OrcaRouter's documentation](https://www.orcarouter.ai/switch/openrouter) specifies
the `/v1` base URL, API-key authentication, and nested gateway model ids. The
wire model for `openai/orcarouter/auto` is `orcarouter/auto`; for a specific vendor
model, use e.g. `openai/anthropic/claude-sonnet-4`, whose wire model remains
`anthropic/claude-sonnet-4`.

The credential-free local HTTP contract test
`tests/e2e_tests/test_custom_gateway_contract.py` verifies the real LiteLLM
adapter sends the nested id, Bearer key, and `/v1/chat/completions` request and
reads the response. It also verifies that the completion override does not
redirect embeddings. Run it with `uv run pytest
 tests/e2e_tests/test_custom_gateway_contract.py -o addopts= -v`.

This establishes the existing integration path, not live OrcaRouter service
compatibility. Structured outputs, tool calls, caching, gateway failover and
budgets still need a vendor-account test before claiming support. The custom
endpoint pins one model for **all completion roles**; it does not offer separate
per-role gateway models. Embeddings keep their own provider. A dedicated provider
would be justified by a confirmed requirement beyond this existing path, such
as independent per-role gateway selection, rather than by endpoint branding.

### Windows startup and publish diagnostics (#482, #295)

The `Windows local diagnostics` workflow runs on `windows-2022`. It downloads
MiniLM into an empty temporary cache, verifies a real 384-dimension embedding,
and checks that the CLI supervisor launches its backend child only afterward.
The backend child is a launch marker; this does not exercise full backend
configuration, the reranker, or paid extraction.

It also runs a separate temporary-SQLite probe: 20 concurrent publishes through
`/api/publish_interaction` alongside 20 profile reads. Every publish must return
`success=true` and persist its request. Inference and background extraction are
excluded to isolate storage/admission. The child emits Python/package/platform
versions and dumps thread stacks after 20 seconds; its parent kills it at 30
seconds so a stuck worker cannot hang the test indefinitely.

Run the same probes from a Windows checkout (PowerShell):

```powershell
uv sync --group dev
$env:PYTHON_DOTENV_DISABLED = "1"
$env:RUN_COLD_MODEL_PROBE = "1"
uv run pytest tests/e2e_tests/test_local_model_cold_start_diagnostic.py tests/e2e_tests/test_local_publish_concurrency_diagnostic.py tests/cli/test_utils.py -o addopts= --timeout=360 -v -s
```

`RUN_COLD_MODEL_PROBE` is test-only and opts into the ~79MB model download.
The cache and database are disposable; existing `.env`, databases, and model
caches are unchanged. A passing Windows Server runner narrows these reports;
it does not reproduce the original Windows 11/Bash environment. To close an
original hang report, still capture the installed version, exact command or
request, and thread stacks from the failing environment, including inference
and extraction if they were active.


### Native embedding placement upgrade

`REFLEXIO_EMBEDDING_DEVICE` selects the native sentence encoder's device in the
inference process (default CPU, including blank values). Explicit MPS/CUDA device
strings remain supported by Nomic subject to the installed native runtime. The
reranker device is independent. Replace `NOMIC_EMBED_DEVICE` with this setting,
preserving the actual device, and upgrade image/environment together. Old names
are rejected even when blank or alongside the new name. No env file is rewritten.
The common encoder owns lazy loading and serialized encoding; Nomic's model,
input truncation, vector normalization and configurable mini-batch budget retain
their prior behavior.

### Reranker device selection

`REFLEXIO_RERANK_DEVICE` selects the reranker device and defaults to `cpu`.
Set it to `off` to skip reranker prewarm, scoring, and client discovery.
A query-only workload still refuses rerank requests independently. Before
starting the new SDK, remove `REFLEXIO_RERANK_ENABLED`. For a previously
disabled deployment, set the device to `off`. For an enabled deployment,
keep the configured device or leave it unset for the CPU default.

### One explicit inference workload role

`reflexio.inference_launch.inference_workload` validates the existing `shared`
or `query` process role without loading server/model dependencies. Blank and
unset mean `shared`. Container launch chooses its query child only for explicit
`query` plus the reserved loopback query endpoint; an endpoint alone does not
claim ownership of a caller's process. Dedicated workers keep their own direct
entrypoint and explicit workload role.

Remove `REFLEXIO_API_QUERY_EMBEDDING_ENABLED`, including false/blank assignments.
For the same API-local query topology, select `REFLEXIO_INFERENCE_WORKLOAD=query`
and retain the reserved query URL. Standard or externally attached inference
retains `shared`. Upgrade image and configuration together: historical API images
need their historical launcher contract and do not use the workload role to
select this child. This SDK foundation alone claims no configuration reduction.


### Extraction eligibility

Set `llm_config.should_run_model_name` to a model name to select the extraction
eligibility model, `null` to inherit the default, or JSON `false` to skip the
check. Manual and forced extraction keep their existing behavior. Windows
queued before a policy change retain the eligibility decision made at admission.

Clearing the LLM settings block clears the other model overrides and retains a
saved bypass. Set the eligibility selector itself to `null` to resume the
default check.

Use `Reflexio-Config-Format: eligibility-selector` with the settings HTTP
endpoints for the selector representation. Existing clients continue to read
and write the legacy switch through the same endpoints. The legacy spelling
is accepted by the HTTP compatibility path and rejected by the canonical
policy schema. SDK full saves and updates that explicitly edit the selector
use the connected server's format. Before each full save the SDK checks the
server format again, including after an upgrade or rollback at the same URL.
If the earlier read saw a legacy replica and the probe sees a current
replica, the SDK fetches a fresh legacy view so either replica can receive
the save when both views agree on eligibility and the legacy write does not
copy a model that the selector view hides. If the views disagree or the dormant model cannot be verified,
the client stops before writing. Reload settings after the upgrade and retry
the save. Selector-format saves retain omitted eligibility using the server's
saved state at write time. In the legacy format, clearing other
model overrides during a bypass keeps the
dormant route from the format read, as does a bypass PATCH. A headerless
legacy full replacement with no LLM settings uses the enabled default when
no switch is supplied. Apply eligibility edits on that server without concurrent model
changes if the latest dormant model must be retained.

Local file generation18 replaces the old `skip_should_run_check` field. Launch
through normal preparation or use `reflexio config upgrade-file` to convert a
saved file while keeping the source. Preparation retains a historical custom
model for older queued work outside the editable settings. An explicit full
replacement of an older file also retains its original bytes. Storage-only
edits require startup preparation first. Use the preserved original file when
returning to an earlier SDK.

### Custom gateway model authority

Custom endpoint configuration contains only `api_key` and `api_base`. Select
text models with the existing `llm_config.generation_model_name`,
`should_run_model_name`, and `pre_retrieval_model_name` fields. An omitted text
role inherits the generation model on a custom gateway. Embedding model and
credentials remain independent. Direct `LiteLLMClient` users choose the model
in `LiteLLMConfig.model` or the request's `model` argument. A custom gateway
retains its single-model attempt policy; provider fallback lists are not
assumed to be supported by that gateway.

Local file generation4 moves the former endpoint `model` into all three text
role fields, preserving the model that actually ran, even when dormant role
fields contained different values. Normal launcher preparation upgrades older
files before serving, stores their exact originals, and is idempotent. It does
not translate old aliases or change embeddings. Generation4 files reject the
retired endpoint field. Older SDKs reject generation4 metadata; do not run old
writers against upgraded files. Embedded hosts must stop old writers and call
`prepare_local_config` before serving, as described above. Explicit offline
conversion remains `reflexio config upgrade-file old.json --output canonical.json`.
Enterprise images own their separate versioned auth-row migration; updating
only the SDK does not authorize a remote configuration upgrade.


### Retired offline-tuner reward-label cap

Offline-tuner reward labels were a former enterprise storage target. Current
SDK backends do not provision those tables. The generic retention sweep no
longer probes them. Remove `REFLEXIO_ROW_LIMIT_OFFLINE_TUNER_REWARD_LABEL`
from process and dotenv settings, including blank assignments. The upgrade
does not change the limits of active targets or delete historical records.

### Optimizer capacity retention

Optimizer history uses one aggregate physical-row budget across job, candidate,
evaluation and event rows. Cleanup removes complete eligible job graphs, retaining
pending/running work, live leases, publishing stages and unconsumed publication
claims. The unset budget preserves the four former physical-table defaults in
aggregate; zero disables capacity cleanup. Retired per-table assignments are
rejected without copying values: explicitly select the aggregate capacity when
migrating a custom or disabled policy. Age-based cleanup remains independent.

Each backend checks eligibility, accounts physical rows and deletes within one
writer transaction. SQLite uses `commit_scope` (`BEGIN IMMEDIATE`); open-world
graphs require the enterprise lifecycle owner and are not reclaimed locally.
A batch may reclaim one graph larger than its requested physical-row count to
make progress without leaving dangling winner/evaluation history. Selection uses
the existing bounded delete chunk. Unqualified adapters retain histories; a
jobs-only size estimate cannot bypass the aggregate budget.


### SQLite stall-state connection ownership

Stall-state reads, upserts, notification acknowledgement and clearing on a
composed SQLite storage instance use its existing reentrant connection lock.
They share the writer connection with interaction inserts and their Python
Unicode-index trigger function; they must not bypass that lock during concurrent
publish/read requests. Standalone connection helpers leave synchronization to
their caller. This changes no notification policy, SQL or timeout.

### Source provenance lifetime

Agent-to-user playbook source links determine source-filtered search. They are
not independently evictable operational history: keep each link while both
parent playbooks survive. Existing parent retention, deletion/privacy cleanup,
and explicit source replacement own removal. Parent capacity limits retain their
existing units, values and zero-disable behavior; no fixed link cap replaces the
removed collector. This is not an aggregate row/byte budget for the graph.

`REFLEXIO_ROW_LIMIT_AGENT_PLAYBOOK_SOURCE_USER_PLAYBOOKS` is retired. Remove its
assignment, including blank or zero assignments, before upgrading; startup and
direct retention-policy resolution reject it without reading its value. Do not
copy that value into a parent limit. This external-environment cleanup is an
explicit upgrade exception: independently deleting live provenance cannot be
converted into an equivalent safe policy. No stored configuration or schema
migration is needed. Link storage can now grow with valid relationships until
parent cleanup; independent link truncation is no longer a supported capacity
backstop. Managed customer-data holds/alert policy must not be bypassed by
classifying this provenance as disposable metadata.

### Pending-question lifetime

A pending human question can acquire another dependent run only while both its
coalescing window and request lifetime remain open. Reaching the expiry instant
prevents new attachment immediately, without waiting for the periodic sweep to
change the stored status. This does not remove old questions or dependencies,
change resolved-answer freshness, or combine the configurable lifetimes.

### Renewable extraction ownership

`REFLEXIO_DURABLE_LEARNING_LEASE_SECONDS` owns the renewable per-user lease for
automatic, manual and pending-tool resumed extraction. All renew at lease/3;
the default duration remains 300 seconds. Manual/resume execution previously
used fixed 300/60 timings and now honors the configured duration (default
renewal becomes 100 seconds). A manual lease does not require a discovery poll
policy. The separate nonrenewable run-claim TTL and its recovery contract remain
independent. Failed execution/heartbeat launches release acquired capacity and
user ownership before retry; they cannot leave a slot permanently unavailable.

### Native SQL statement-budget upgrade

The shared removed-name guard rejects `REFLEXIO_POSTGRES_STATEMENT_TIMEOUT_MS`,
including blank assignments. The matching native storage release derives SQL
limits from its remaining checked-out connection lease. Remove the old assignment
and deliberately select the existing whole-borrow `REFLEXIO_DB_LEASE_TIMEOUT_SECONDS`
budget, including transaction cleanup. Milliseconds and per-statement semantics
cannot be copied losslessly into seconds and whole-borrow semantics. Adopt the
matching storage release with this SDK; this registry does not implement a
connection lease or introduce a runtime alias.


### Native provider CLI ownership

The `local-cli/` provider binds one operator-owned native target through
`REFLEXIO_NATIVE_CLI_MODEL`, such as `local-cli/opencode/provider/model#high`.
Requests must match that full reference before any native work. See the
[selection and explicit-upgrade contract](docs/native-cli-model-selection.md).
Set the existing
`CLAUDE_SMART_CLI_PATH` to its native executable, or let PATH resolve `opencode`.
Relative executable paths are anchored before entering the private workdir.
A bare-name override is looked up on PATH only, never the working directory
(on Windows too); the one absolute path that results is launched, bound into
the analyst's native launch identity, and decides whether the override
supersedes the retired `CLAUDE_SMART_CODEX_PATH`. That identity binds
credential-file variables by absolute path (OpenCode: the provider variables
its provider docs name), secrets by nonempty presence only, and ignores the
parent Codex session ids (`CODEX_THREAD_ID`, ...) and the retired, ignored
`CLAUDE_SMART_CODEX_PATH`. An empty PATH entry never searches the working
directory. Native Claude Code, Codex and OpenCode generation calls run from a
private, empty per-call directory, so the daemon's project settings
(`.claude/settings.json`, `.codex/config.toml`) never apply and the working
directory is not part of the identity. Relative account directories
(`CLAUDE_CONFIG_DIR`, `CODEX_HOME`, XDG dirs), credential-file variables and a
relative executable path are anchored to the daemon's directory (`~`
expanded) before launch; the child receives the same absolute paths the
identity binds.
Windows native execution requires the actual `.exe`; batch shims continue to
use the existing plugin bridge. No shell is introduced.

All CLI protocols honor a supplied completion timeout: native Claude, Codex,
OpenCode and the remaining OpenCode compatibility bridge. Native OpenCode also
charges private-workdir setup to that allowance. A supplied budget must be a
finite positive number and is checked in SDK preparation before retries/fallback.
Direct native OpenCode calls must supply it; existing standalone Claude/Codex
and bridge calls that omit it retain their legacy provider default. Explicit
constructor or `CLAUDE_SMART_CLI_TIMEOUT` caps remain supported and tighten that
budget (constructor wins for direct calls); no provider duration default shortens
a supplied budget. SDK worker admission validates the portable environment cap;
constructor-only bindings are not carried into spawned workers.
The explicit native reference carries the physical model selection. A
host-only reference delegates to that CLI's own default; an explicit suffix
`/default` remains a literal model ID. The requested reference never proves
which model physically served the response.

Native OpenCode accepts successful capability-help declarations from stdout or
stderr. Its recognized attach/variant contract encodes `provider/model#high`
as separate `--model=provider/model --variant=high` arguments; the private-server
contract retains the full reference. Empty explicit variant components are terminal
selection errors and do not advance an HTTP fallback ladder.
Values are bound inline so model/variant text cannot become routing options.
Neither discovery nor this encoding grants a fresh deadline or another route.

Codex spends its selected deadline on setup, native execution and reading its
final output. Setup cannot grant a fresh allowance, and a result read after
expiry is a timeout.

Native Codex (`local-cli/codex[/model]`) forwards an explicit model remainder
as `codex exec --model`; host-only selection leaves model choice to Codex.
Legacy `claude-code/*` suffixes were opaque role labels and cannot be converted
into physical models by guessing. Adopt the new native reference explicitly.
The requested model does not establish observed model/provider provenance.

Released plugin bundles
remain on their existing pinned SDK until a matching producer migration is
qualified; this SDK change does not update or migrate installed plugin files.
Codex uses the canonical `CLAUDE_SMART_CLI_PATH` or PATH; `CLAUDE_SMART_CODEX_PATH`
no longer selects an executable, and plugin installation roots no longer
select a bridge. Active obsolete selection refuses when the native route is
reached, before dispatch, retries or paid fallback. Move the intended executable
to the canonical path before removing the old assignment, or deliberately
remove it to adopt Codex from PATH. A valid canonical override or an explicit
direct SDK adapter constructor path that previously dominated an unused old
key remains valid. Client-worker admission uses the portable environment
binding; a manually registered constructor-only binding is not carried into
spawned workers. Use the canonical environment path for that client route. Explicit HTTP transports and other CLI hosts ignore that unused key.

Historical `codex-claude-compat`, `.cmd` and `.js` paths refuse with migration
guidance, including missing files, instead of silently changing wire protocol.
Enabled obsolete native intent stays selected even without an installed binary;
provider availability does not claim it is usable. The remaining OpenCode
bridges retain Claude wire protocol across coding hosts and honor supplied
caller budgets. Budget-omitting direct calls retain their legacy timeout.
Their later retirement must preserve model/variant precedence, explicit paths,
permissions and caller budgets.

The native workdir retains the existing supported V1 agent configuration,
including denied tools and recursion guards; OpenCode documents V1 config
compatibility in its [V2 migration guide](https://opencode.ai/docs/migrate-v1/).
Delegated workdirs remain parent-owned until native retirement. Native OpenCode failure text,
including partial output alongside error events, stays out of exceptions, logs
and stored stall messages; auth/billing reasons and parsed reset times survive.
Neither this path nor its tests claim arbitrary-descendant containment or
cancellation of work inside OpenCode's shared background server.

OpenClaw uses the selected completion `timeout` as one allowance for CLI
execution and busy retry waits. Retries receive only the remaining time; they
cannot restart the allowance. The SDK's outer per-rung deadline may tighten it
further, and native process ownership/cleanup stays unchanged. A direct
`OpenClawLLM.completion(...)` call must supply a finite positive numeric timeout;
ordinary `litellm.completion(...)` and `LiteLLMClient` supply their selected
request budget. No OpenClaw-specific default duration is installed.

`OPENCLAW_CLI_TIMEOUT` is retired. A nonblank old assignment refuses a selected
OpenClaw route before dispatch or fallback. Deliberately select the intended
existing `LiteLLMConfig.timeout` or completion `timeout`, then remove the old
assignment. The old setting bounded each subprocess separately; the new budget
includes all busy retries, so copying the number is not a guarantee of identical
retry timing. Empty/whitespace assignments are unset. HTTP overrides and native
fallbacks that are never reached do not read it. This does not retire
`CLAUDE_SMART_CLI_TIMEOUT`, which also controls a separate plugin bridge.

Local Claude, Codex and OpenClaw commands use the shared private controller in
`reflexio/server/llm/_native_cli.py` and fresh stdlib-only launch owner in
`_native_cli_process.py`. SDK hooks and interpretation remain in their existing
worker; its start method and inherited programmatic state are unchanged. Native
pipes exist only in the fresh owner, preventing another forked SDK worker from
retaining their writers. The owner is executed directly with `-I -S`, without
re-importing the embedding application. Existing text encoding is captured in
the SDK worker rather than re-selected by the isolated helper.

Provider permits and Codex output files remain owned until actual native cleanup
is acknowledged by a matching terminal receipt and launch-owner exit. Missing or
foreign receipts and unknown exit fail closed with the actual owner retained.
Startup and communication spend the original worker deadline, tightened by the
existing CLI allowance. Grace stays supported; this repair removes no inputs.
See [completion worker ownership](docs/completion-worker-ownership.md) for early
cancellation, uninterruptible startup and descendant/pipe limitations.

Verify real local native-child behavior without paid providers:
`uv run pytest tests/server/llm/test_native_cli_ownership.py -o addopts=`.
The same file is selected by Windows local diagnostics; POSIX-only race cases are
marked explicitly, while spawn, data transport, error, worker-death and temporary
file ownership run on supported platforms.


### Native pool policy ownership (local file generation10)

The canonical `storage_config.pool_size` and `read_pool_size` fields own native
capacity. An unset reader size inherits the writer. Explicit backend selection
may change deployment binding (DSN/schema/reader DSN), while a current native
file retains its saved capacities.

File generation14 retires `pool_acquire_timeout` and
`read_pool_acquire_timeout`. Physical file guards also apply when an application supplies its own logical
schema validator, including publication, edits and preparation callbacks. Valid historical phase clocks are validated and
removed by the existing locked preparation/copy-conversion owner, with exact
original bytes retained. Current reads and publications reject those fields.
There is no replacement queue default: enterprise storage uses the remaining
whole-borrow expiry for admission, SQL and cleanup. Explicit per-operation bounds
can shorten it. The independent early queue-abort choice is intentionally gone;
do not copy its value into the whole-borrow setting.

Generation10 is an authority fence: version9 readers/writers refuse the upgraded
file. Stop incompatible writers before preparation. The existing file owner
selects and publishes the policy in the same locked, source-checked operation
as preparation, preserving exact original bytes. A previous-generation explicit
`--storage postgres` selects historical pool capacities once,
including their old capacity defaults, because that is what its old writer would have
selected. Ordinary implicit preparation preserves the saved policy instead.
A missing `DATA_DB_URL` does not authorize a native replacement or env import.
Explicit storage writes also check the backend port when only docs are requested.
That check retains its documented scope: it is not proof that writers on other
ports/addresses have stopped.

On a current file, old capacity exports only assert matching sizes; valid old
clock assignments are validated and retired. Exports never fill missing current
policy or select capacity. Capacity conflicts and invalid history refuse
before publication. Remove `REFLEXIO_POSTGRES_POOL_SIZE`,
`REFLEXIO_POSTGRES_POOL_ACQUIRE_TIMEOUT`, `REFLEXIO_POSTGRES_READ_POOL_SIZE`, and
`REFLEXIO_POSTGRES_READ_POOL_ACQUIRE_TIMEOUT` after verifying the canonical
policy. Fresh native files use the model defaults unless a canonical document
was explicitly prepared; nondefault old exports cannot configure a fresh file.
Use the existing `config local` path and `config upgrade-file` operation to
prepare that document. Originals are not a lossless image-rollback mechanism
after later edits; use a corrected current-generation reader for forward repair.
This local-file transition does not perform enterprise auth-row migration.

### Maintenance fan-out ownership

`REFLEXIO_SCHEDULER_ORG_WORKERS` bounds one maintenance scheduler's actual
concurrent organization sweeps across ticks. The scheduler captures its width
when it first admits work; restart it to apply a changed width. SQLite remains
serialized. A timed-out sweep retains its worker until it really finishes, and
later ticks join that organization's in-flight work rather than starting a
duplicate or replacing the occupied pool. Queued sweeps that did not start are
abandoned at the end of their tick; subsequent ticks rediscover them normally.
Admission also bounds pending executor entries: abandoned work retains capacity
until the executor actually dequeues it, so stalled workers cannot cause an
ever-growing queue of cancelled futures.

Under sustained stalls, fewer new organizations can run until occupied workers
retire. Timeout/repeat signals remain visible. Stopping the scheduler cancels
queued work without joining running work; Python cannot kill a stuck thread,
so the orchestrator's existing kill grace still bounds process shutdown. This
changes resource ownership, not the configured width or maintenance eligibility.
Restarting the same scheduler instance waits for its old work to retire before
creating a new owner; call `start()` again after it drains. A normal container
restart still uses the existing process shutdown/kill lifecycle.
Admission uses a freed worker even while another organization remains stalled.
It checks shutdown after capacity wakes; work admitted before shutdown still
finishes, while new organizations are refused.

### Lineage reclamation policy

`lineage_gc.tombstone_grace_window_days` owns Class A consent and retention.
Zero holds both expired-profile tombstoning and tombstone deletion indefinitely;
positive days retain exactly that retirement grace (default90). Plain-row expiry,
row caps, governance holds and maintenance scheduling stay independent. The
retired `lineage_gc.enabled` is rejected by current readers and writers.

Before serving, the existing locked local-file preparation upgrades generations
0–11 to12, preserving exact original bytes. Historical false maps to zero; true
or absent preserves valid positive grace. Invalid dormant grace refuses startup
without rewriting the file. An unmarked zero was invalid historically and cannot
become an automatic hold. Current generation12 never replays conversion. Old
SDK/library writers must stop before upgrading; generation11 readers refuse12.
Do not roll back only the image after new writes. Restore an unchanged original
through the existing owner, or forward-repair; never overwrite later edits.
Disabled custom grace remains in the original receipt for deliberate recovery.

### Pending-tool creation lifetime

`pending_tool_call_config.pending_ttl_seconds` is the single new-call policy:
zero (default) disables creation; positive seconds select its exact lifetime.
Positive per-tool overrides refine an admitted call and cannot reopen a zero
base. Deduplication, answer reuse/relevance, HMAC and retry budgets stay
independent. Zero also preserves the former pause of the periodic pending-call expiry sweep.
Disabling creation does not cancel accepted work, change persisted
`expires_at`, block callbacks or discard answers. Existing frozen-policy checks
still refuse actual execution-policy changes.

Current readers reject the retired `enabled` field. Locked local preparation
upgrades generations0–12 to13, preserving original bytes. Historical false or
missing consent becomes zero; true preserves its positive lifetime (historical
default86400 only when omitted). Invalid dormant lifetime refuses without a
write. Current generation13 never replays that conversion. Generation12 readers
refuse13; stop older writers before upgrading and use original-preserving fenced
recovery or forward repair after new writes.

Direct library reads and storage-only edits refuse an older file containing a
pending policy until preparation completes. A full replacement carrying an old
file envelope also refuses; an explicit current logical replacement retains its
normal publication semantics. No reader or unrelated edit can stamp historical
positive duration as current consent.

New internal frozen snapshots carry `creation_policy_version:1`. Complete old
snapshots compare through validated historical conversion while returning the
untouched original witness. Missing/unknown/mixed encoding, HMAC changes, unknown
fields and real policy drift remain refusals. This metadata is not org policy.
Enterprise must adopt the matched canonical-v16 migration and release gates;
do not perform a pin-only enterprise adoption of this SDK.

### One Hugging Face offline-policy input

Use `HF_HUB_OFFLINE` for Hugging Face model/tokenizer download policy.
`TRANSFORMERS_OFFLINE` is retired: remove its process and selected-file
assignments, including blanks. Preserve the effective policy first. In the
previous runtime, a nonempty `HF_HUB_OFFLINE` took precedence (including `0`);
do not replace it with an ignored alias. If only the alias was set, account for
image defaults and secret bindings before choosing the canonical value.
No value is copied automatically and the default policy is unchanged. Native
embedding/reranking and input token counting reject obsolete assignments even
after model initialization. Existing deployed images need their own upgrade;
installing this SDK does not rewrite their environment.

### Aggregation admission owns the durable claim

The scheduler reserves the existing per-organization aggregation capacity before
reading/claiming runnable work, starting its heartbeat, or spending an explicit
operation attempt. Capacity pressure leaves work queued; sparse discovery uses
its existing deferred-scope callback and polling cadence. The slot remains held
through the existing heartbeat stop and claim finalization sequence, including failures. An
execution timeout is a run failure, rather than evidence of limiter contention.
The direct explicit-operation executor also reserves before inspecting its queue,
so a receipt completed concurrently before admission is not executed from a stale snapshot.

HTTP aggregation on durable storage submits through the same receipt
interface as the SDK and CLI. The blocking compatibility route waits within
its existing HTTP request lifetime and formats the terminal result for older
callers. An admitted operation can finish after the caller disconnects.
Legacy direct execution and report-only reviews acquire the same immediate
physical permit as scheduled work and return HTTP 503 if it is busy.
`REFLEXIO_AGGREGATION_CONCURRENCY_LIMIT` still controls physical concurrency.
Remove `REFLEXIO_AGGREGATION_CONCURRENCY_TIMEOUT_SECONDS` from deployments.
Stale assignments have no runtime effect. The independent drained-cycle
interval remains configurable.

In local mode, a scheduler follows the latest request context for its SQLite
target. A live database-path change starts a worker for the new target and the
old worker can finish its outstanding receipts before server shutdown.

The existing heartbeat stop still uses a five-second bounded join. A blocked
renewal thread may therefore outlive that stop call; this change holds capacity
through the existing cleanup sequence, not proven heartbeat-thread termination.
A separate retirement design must bind renewal I/O and actual thread completion
without replacing the join timeout with another constant or introducing a lock
inversion. Heartbeat-start failure also retains its prior lease-expiry recovery.
These inherited lifecycle limits are tracked in the admission decision ledger;
neither is counted as repaired by this step.

### Discovery notification upgrade

`REFLEXIO_LEARNING_ALARM_SUPPRESS_SECONDS` is retired. Remove explicit assignments,
including blanks, before upgrading; do not copy the duration to another setting.
Discovery now notifies once per observed failure episode, retries an unacknowledged
notification, and publishes current blocking health on observation opportunities.
Unknown reads do not prove recovery. `REFLEXIO_LEARNING_QUEUE_AGE_ALARM_SECONDS`
continues to select the independent backlog-age threshold. The shared raw dotenv
loader rejects obsolete assignments before exporting any file values.

### LLM attempt deadlines

A request timeout bounds accepted work for one physical attempt, including child
startup. Enclosing model/search/walk deadlines may shorten it; provider IO uses
the remaining allowance after startup. Cleanup retains provider capacity until
physical worker retirement without extending result acceptance. Remove obsolete
`REFLEXIO_LLM_HARD_TIMEOUT_GRACE_SECONDS` assignments, including blanks, and set
the intended request timeout directly. There is no implicit padding or automatic
numeric migration. Available late responses are accounted before rejection;
unreceived provider usage cannot be inferred. Frozen optimizer plans from older
execution implementations remain historical and fail drift checks rather than
being rewritten. Unit-test inline transport is selected explicitly by test support;
production dispatch always isolates physical calls.

### Provider import initialization

Database and environment helpers can import the server package without loading
provider clients. Module-level LiteLLM consumers first import the shared
`reflexio.provider_bootstrap` module. Its single import lock completes the OpenAI
resource preload before another thread enters LiteLLM. Keep that explicit import
ahead of the dependency, including in consumers outside the LLM package.
The eager test mock enters the same bootstrap; collection-only mocking retains
its post-import activation. Fresh-process tests cover ordering, concurrent first
imports and completion restoration.

Provider discovery skips importing a CLI execution adapter when its existing
opt-in is disabled. This retains enabled-provider availability checks and
priority. Distributed pytest controllers use the collection-only deferred mock
hook; executing workers and serial runs still initialize mocks eagerly. Keep
fixture imports used only in annotations under `TYPE_CHECKING`, so controller
configuration does not load execution code through those definitions.

### Retrieved-learning judge input admission

The relevance and impact judges render the complete available bounded snapshot
and attached learning bodies, without independent 8,000-token transcript or
256-token body cuts. The snapshot's storage truncation flag still prevents
claiming complete evidence when the loaded source projection was incomplete.
Per-session candidate and per-call work bounds remain unchanged.

The shared completion client owns native model input admission. It reserves the
effective output budget before normalizing parameters, then counts the complete
physical request (templates, schemas, tools and corrective messages) before every
attempt, including fallback models. Existing explicit output caps are preserved;
native defaults use advertised model headroom. Custom gateways need their actual
`REFLEXIO_LLM_CONTEXT_LIMITS_JSON` declaration and positive tenant
`llm_config.generation_max_output_tokens`. Unknown or excessive native input
fails before provider dispatch instead of discarding evidence. Failed/degraded
judges retain the runner's existing fenced publication behavior. More source
text can increase input usage or expose a capacity failure previously hidden by
clipping; this is not a model-quality or deployment qualification claim.

Opaque host CLI providers retain their own capacity handling; they do not honor
native output caps and no native-capacity guarantee is claimed for them. Their
renderer likewise receives the complete available projection.

Evaluation recipe version 3 invalidates version-2 terminal reuse on normal
triggers; it does not rewrite old rows or force a fleet sweep. Generation and
snapshot fencing remain authoritative, and a failed refresh preserves prior
results. The ordinary extraction/evaluation consumers now share complete-request
admission as described below.

Refresh startup advances its generation without changing the recipe version of
previously published results. An interrupted version-3 refresh therefore cannot
make version-2 rows satisfy current freshness checks; atomic replacement publishes
the new terminal certificate. Native provider defaults remain availability policy,
not an explicit tenant output cap for a custom endpoint.

### Complete ordinary interaction evidence

Ordinary profile/playbook prompts and agent-success evaluation preserve all
available interaction content and exact source evidence, including middle text
and literal truncation-marker strings. The independent per-turn512-token and
agent-success64,000-token cuts are removed. Direct extraction (initial and
pending-tool resume), ordinary pre-extraction gates and agent-success requests
use the existing native complete-request capacity owner. Durable overflow keeps
its own prepared-source, attempt, compression and publication controls; completed
journals are not rewritten or replayed to apply this change.

`REFLEXIO_MAX_INTERACTION_CONTENT_TOKENS` is retired. Remove its assignment from
the selected environment file and process exports, including empty or nonpositive
assignments. Startup and direct rendering reject it without copying its value
into another policy. Preserve existing model choices, output caps and actual
custom-gateway context declarations. No local or customer environment is rewritten.
The former per-turn limit never covered templates, tool data or schema overhead;
capacity now applies to the complete native request. Unknown or excessive native
input fails before dispatch; direct pre-extraction gate failures retain their
existing proceed-to-extractor policy, and the extractor admits its own request.
More complete evidence may increase usage or cause capacity refusal. Host CLI
capacity remains delegated to its host. Explicit offline retrospective-judge
slicing still uses the standalone slicing utility, independently of ordinary
evidence rendering. Historical storage projections retain their existing limits.

### MiniMax endpoint authority

The exact direct routes `minimax/MiniMax-M3.1-Flash` and its `-Preview`
counterpart retain caller reasoning effort through LiteLLM's provider mapper.
Both accept `low`, `medium`, `high`, `xhigh` and `max`; omission preserves the
provider default. Disabled thinking, `none` effort and `reasoning_split=false`
refuse before dispatch. Caller `extra_body` retains its existing precedence.
These capabilities do not register prices or change third-party routes.
Existing full provider-prefixed or bare catalog entries retain their prices and
context limits; the fallback does not shadow a bare entry with partial metadata.
See
the [MiniMax Chat Completions contract](https://platform.minimax.io/docs/api-reference/text-openai-api),
verified 2026-11-27. In particular, the procedural maintain stage's explicit
`low` effort must reach the payload; silently dropping it could select the
provider's `max` default. This is a request-policy guarantee, not a measured
latency or usage claim.

The shared completion builder resolves existing MiniMax endpoint overrides before
output/input admission and provider-circuit selection. Request overrides take
precedence over configured endpoints, then `litellm.api_base`, then nonblank
`MINIMAX_API_BASE`. The resolved override travels with each physical attempt, so
spawn/fork workers cannot select a different ambient route after admission.
Absent overrides retain LiteLLM's native default and existing MiniMax backup-key
eligibility. Overridden routes retain their backup-key exclusion and require
endpoint-specific context declarations and explicit output caps when using
scoped native input admission. No endpoint choice or configuration knob retires.

### Effective extraction window authority

`reflexio.models.extraction_window` selects the current configuration's direct
`profile_window_size` / `profile_stride_size` or `playbook_window_size` /
`playbook_stride_size`. Each independent pair defaults to 10/8. Project overlays
replace individual top-level leaves; extractor objects carry no geometry overrides.
Only eligible automatic durable admission applies the stride-at-most-width check.
Config reads, publication and manual/source-filtered work retain positive pairs
without enrolling those operations in automatic cadence.

The current interface replaces six shared/override selectors with four direct
fields. Old selectors reject even null; `extraction_window_migration` owns their
explicit historical projection. File generation 15 retains originals, refuses
ignored future-field collisions and requires storage admission before preparation
publishes. Configuration conversion does not grant retained-dataset authority.
Frozen windows and snapshots retain captured policy, identities and original
hashes rather than being rewritten as fresh configuration.

Detached C6 invalidated ACK history can retain a finalized parent and saved
output after input deletion races the effects ACK. Native transition observation
accepts that predecessor shape only with an idle, unclaimed exact-bound parent,
valid billing descriptor, and matching immutable legacy publication IDs, alongside
all ordinary lease, cursor, dependency, preparation, and receipt fences. It is
inert erased history for stored numeric coverage; it grants no queue/admission
coverage or new publication credit and does not change profiles or billing.
