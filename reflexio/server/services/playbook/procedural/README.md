# Procedural playbook extraction

The selected method reads source-linked observations, compiles complete inert
skill documents and independently reviews every complete resulting unit. Code
accepts only complete passing related-change groups. A genuine empty reader
batch avoids compilation and review. `workflow.py` and the contracts have no
storage or publication authority.

`native.py` runs the method inside the existing window coordinator. It journals
completed stages, freezes actual preferred profiles and resolved model ladders,
keeps physical reservations charged across worker restarts, and returns an
ordinary native `PlaybookWritePlan`. A retirement-only plan is meaningful despite
having no new rows. The native publisher owns locks, atomic writes, lineage,
billing and post-commit aggregation. It validates the exact retained reviewed
plan and original source/historical witnesses before writing. No model
reconciliation or post-review DocumentExpander runs after this selected method.
Typed terminal model-contract failures are retained with a draw count. An
invalid declaration is asked again on later worker turns until the stage has
returned `MAX_STEP_DRAWS` (3) invalid declarations, while the operation's
six-call allowance is not spent. Only a saved invalid declaration counts; an
ask interrupted, suspended or refused by the provider does not, and the
allowance bounds what asking again can cost. Past either limit the record replays without a model call. Redraws
share that allowance with later stages; one that spends their calls ends in
the existing capacity hold, as a first draw needing repairs can. An explicit
incomplete batch is the model's answer and replays at once. A completed stage
is restored before any failure record is read. A record saved before draws
were counted stands for one draw, except the legacy `UNCLASSIFIED_DELIVERY`
reason (possibly an output cut-off), which is dropped and asked again rather
than replayed. A replayed
retained failure parks the window at once (retry-exhausted hold, ordinary
re-arm) instead of spending its remaining attempts on replays.
A reply cut off by its output limit is not a method outcome and is never
retained. Where the stage's route documents a thinking-off request
(MiniMax-M3, `REASONING_EXHAUSTED_RETRY_MODELS`), the step is first recorded
as reasoning-exhausted and resent once with `thinking: disabled`; later turns
start from that form. A cut-off with no such form left raises
`ProceduralOutputTruncatedError`, an output truncation that holds the window
for an operator. Frozen profiles and request contracts are unchanged.
Provider outages, turn suspension and actual embedding exceptions keep their
native retry behavior. The current journal retains physical usage/provenance and
completed parsed stage outputs, not a claimed archive of every raw provider body.

`inline.py` uses the existing initial/resumed output publication owner for manual
and inline generation. It retains the same reviewed plan and uses ordinary
source/history validation and immutable publication receipts for replay.
The reviewed business output is retained before fallible embedding preparation.
The existing publication-preparation owner computes and caches the vectors;
prepared output may differ from reviewed output only in embedding fields, not
instructions, generated terms, lineage, targets, timestamps or options. An
embedding failure therefore resumes publication without repeating the three
successful semantic stages. Opaque-provider windows use their actual
`window:<id>` owner and `initial_window` origin; a retirement-only result remains
a write plan even when no new entries exist.

| File | Owner |
| --- | --- |
| `input_scope.py` | Text versus expert/visual source capabilities |
| `models.py`, `catalog.py` | Typed declarations and exact original-source witnesses |
| `codec.py` | Canonical inert inline files and trusted incumbent read views |
| `compilation.py`, `review.py` | Complete results, resource inheritance and atomic group reduction |
| `workflow.py`, `prompts/` | The selected three-stage method and unchanged prompt assets |
| `transport.py` | Bounded return-only calls through the native LLM client |
| `native.py`, `inline.py` | Versioned retained work and native publication adapters |
| `continuation.py` | Inline stage reuse through the storage-owned execution checkpoint |
| `transfer-provenance.json` | Selected source hashes and declared port adaptations |

## Complete request presentation and recovery

The native MiniMax reader keeps its original JSON request. The MiniMax Flash
compiler uses the existing typed one-tool batch carrier, with one shared witness
enum; original declaration models and exact offered-witness membership still
validate every returned item. Other native compiler profiles retain their existing
carrier. Compiler and reviewer inputs use safe YAML block strings to avoid JSON
escaping overhead. Returned function arguments remain JSON. Code verifies the
entire serialized input roundtrip, including Unicode and newline bytes.

Reviewer wire views may represent a resulting `source_span` as an ordered
`verbatim_concatenation`: local `incumbent_source_span` references identify only
supplied replacement incumbents, and `literal` parts preserve exact separators
and newly appended evidence. Code expands the complete view and compares it with
the original logical review before dispatch. Unproven prefixes remain raw.
Instructions, triggers, resources, evidence IDs and publication metadata are not
removed or rewritten. The retained journal and native write plan keep their
original full strings and hashes; the presentation happens after cached-step
lookup, so a completed reader can be reused on fenced recovery.

Admission counts the actual full request on every repair and fallback. Its schema
estimate is at least the complete serialized tool/choice envelope: moving witness
enums into `$defs` does not make them free. Existing token margins, output caps,
context limits and physical attempt ceilings remain unchanged. Source preparation
fitting alone does not guarantee a later compiler or reviewer fits. A genuinely
oversized request still holds before quota reservation and dispatch. Use the
existing input-recovery preview/apply owner to rearm a repaired hold; preserve
completed work and all consumed attempts. Never clear a checkpoint or retire a
new window merely to work around capacity.
Code-owned presentation mismatches use the existing input-integrity retry owner;
they are not cached as terminal model-contract failures.

## Source and retrieval adaptation

The native consumer receives the complete admitted single textual source chunk,
not a silently clipped history string. Current multi-chunk source-quoted recovery,
expert extraction and old retained contracts keep their existing independent
owners. A selected procedural operation never switches to the old semantic
method after a failure. A compiler request that cannot fit fails explicitly.

Production retrieves a bounded set of current same-user/version incumbents with
the existing consolidation retrieval helper. Its query is the last 4,000
characters of the current visible source, using the existing prior-knowledge
query bound. This retrieval adaptation differs from a lab case supplying a
complete small library. The exact retrieved rows are retained once, and all their
historical fingerprints are validated through the existing native lock owner.
There is no unbounded production library read or new search algorithm.

The product source adapter retains field provenance for non-content pieces.
Native prepared spans carry their actual field name (`shadow_content`,
`user_action_description`, `user_action`, or `tools_used[i]`). Inline source
views label their existing `native_tool_display` and
`native_user_action_display`; they do not reveal hidden shadow responses.
Labels remain outside exact witness text and do not assign semantic verdicts.
Content-only catalogs remain byte-identical. This presentation adaptation
prevents metadata from appearing to be an additional direct utterance, while
ordinary textual metadata and retrieval attribution continue through the same
selected method. Visual and expert inputs retain their independent capabilities.

An inline turn without visible evidence is absent from the procedural catalog,
while the original ownership/source witness still binds every window interaction.
This includes tool-only turns the native inline renderer does not expose. If the
entire visible projection is empty, code records `no_visible_native_evidence`
and an ordinary retained NOOP with no model provenance or provider turns. Hidden
shadow content does not become a replacement source. Native automatic windows
with no prepared textual spans follow the same zero-call outcome under their
actual window ownership and publication fence.

## Rolling release and rollback contracts

Fresh procedural window parents atomically declare **source-preparation version
5**, the selected method identity, `ProceduralOutput` schema and exact
organization/project/user/window/request/version scope before the first provider
call. The new reader accepts version 5 only with that bound procedural contract;
its lossless source geometry otherwise follows preparation version 3.

The serving SDK reader at `db97b093` and readers at `88accf44` and `f850e9a2`
reject preparation version 5 before
model execution or cached window publication. This deliberately prevents an old
image from reinterpreting partially completed procedural work as its old gate
and extraction pipeline. Older retained source preparations keep their original
contracts and are not relabeled as procedural work. Marker-free historical
window parents likewise retain their exact saved classic output schema. The
extractor replays that native retained output rather than interpreting it as a
fresh procedural request or redrawing its source through V8.

Prepared inline procedural outputs use **publication-preparation version 2**.
The new reader requires the actual procedural output schema and exact retained
reviewed plan. Previous readers reject version 2 before decoding or applying a
cached plan; ordinary legacy preparation version 1 remains readable. Unprepared
procedural outputs also cannot validate as the old normal playbook output shape.

This is a JSON execution-contract change, not a database DDL migration. An old
image can hold unfinished new work; it cannot finish that work. Rollback must
preserve these records and forward-drain them with a compatible image. Do not
downgrade markers, clear journals, refund attempts or rerun an old engine to make
an incompatible image finish them. Qualification must exercise these refusal and
forward-recovery paths before release.

Tests in `test_procedural_previous_readers.py` execute digest-checked public
reader functions from the serving production revision and the two previous revisions, with provider and write paths
blocked, to verify the compatibility floor. Native/inline integration tests use
real SQLite ownership/publication and scripted provider wire replies; these are
engineering compatibility checks, not a new quality comparison.


Ordinary native editors/tuners can change instruction text without updating the
inline manifest's character counts. `read_existing` is an incumbent-read adapter:
strict canonical decode first, then a read view only when each declared complete
section marker occurs exactly once, in order, and partitions all body bytes under
a valid manifest/resource graph. It never rewrites stored content, source-state
hashes, search indexes or resource bytes. Canonical new outputs still use strict
`decode`/`encode`. Ambiguous, missing, reordered or unsafe framing refuses rather
than guessing or treating malformed prefixed content as a plain rule. Native
rule-evidence exact-clause edits are covered without changing the tuner's write or
projection contracts.


Transport compatibility stays inside `transport.py`. The native client still owns
provider/model selection, credentials, fallbacks, capacity, deadlines and physical
attempt guards. A resolved stage ladder containing a single-tool native CLI or
OpenClaw provider uses one inert `return_procedural_batch` envelope, carrying all
typed declarations and an explicit terminal completion marker. This envelope is
fixed before admission and is shared by configured mixed network/CLI ladders.
Network-only MiniMax delivery keeps the selected flat function-call protocol.
Qualified Claude models use automatic tool selection where their native policy
forbids forcing a tool; plain or truncated responses remain failures. Corrective
history preserves the actual provider tool envelope and shared signed/encrypted
continuation metadata. None of these returned declarations executes a tool.

### Inline stage continuation

Inline procedural execution retains a separate revisioned checkpoint in the
actual agent run's JSON snapshot. It is not a committed output or a publication
preparation. The owned writer binds original sources/history and selected stage
profiles before inference, reserves each physical dispatch before transport,
preserves successful stages and terminal contract failures, and never refunds
the six-dispatch operation limit. Opaque window providers declare the same
version-5 source-preparation floor with an explicit inline adapter; this records
source geometry and reader compatibility, not a provider context-capacity claim.

Automatic opaque-provider windows resume these stages through their real window
worker. Manual requests have distinct UUID operation identities and currently no
background partial-stage resume endpoint: provider interruption ends that manual
operation as failed while retaining its checkpoint. A later explicit manual
request is a new operation, not recovery of that failed operation. Completed
manual output and embedding/publication recovery continue through the existing
retained-output finalizer without reissuing semantic stages.

Project admission uses the actual established work scope until storage stamps the
run row. Continuation uses the persisted row's project identity. A different
current scope cannot relabel stored preparation. Default-project SQLite tests do
not establish the nonempty-project enterprise cohort: that requires the native
project-aware storage qualification cells.


Exhausted malformed outer-batch JSON becomes a terminal, content-free contract
failure after the existing single structural repair. Both journals retain that
outcome. Every stage binds resolved request-policy and fallback-rung descriptors
by SHA-256 alongside source/schema/profile witnesses, in its checkpoint contract
and stage key. Raw descriptors can contain credential-bearing route URLs and
never enter these records. A changed effective policy holds cached work before
dispatch; unchanged policies reuse it. Malformed terminal delivery cannot gain
another repair cycle on retry.

### Parked terminal failures

Malformed/incomplete terminal output remains a failed operation. The existing
window scheduler retries with backoff, then parks that cursor after 12 charged
window attempts; a replayed retained failure parks it at once. An exhausted
six-dispatch allowance (`ProceduralAllowanceExhaustedError`) or a stage cut off
by its output limit (`ProceduralOutputTruncatedError`) is a capacity hold
instead: the worker skips that window automatically, keeping the spent calls
journaled. Cached terminal failure receipts never authorize another model draw.
Later conversations on the same
user/project/playbook cursor wait behind that parked window; sibling cursors
retain their ordinary scheduling.

For a native-journal window (`checkpoint.procedural_playbook_v1`, adapter not
`inline`), rearming after a retained invalid declaration gives it another draw
while the stage has draws left (`MAX_STEP_DRAWS`) and the allowance is not
spent; records saved before draws were counted stand for one draw. Rearm such a
window rather than retiring it. A native window parked on an explicit
incomplete batch, a stage at its draw bound, or a spent allowance replays again
on rearm, and an inline (opaque-provider, `ContinuingClient`) window replays
every retained failure at once: retire those as below.

Use `plan_input_budget_recovery(storage, window_id, action="retire")` in the
existing input-recovery owner, review its organization/project/window and held
state, then call `apply_input_budget_recovery(storage, receipt)` with that exact
receipt under the existing operator authority. A stale receipt must be refused.
Retirement advances the cursor without learning or billing the failed window;
it does not manufacture successful output or refund its consumed calls. A later
window is a distinct operation with its own admission. Rearming preserves the
failure record and spent quota, so it resolves only the redrawable case above.
Terminal method failures have no automatic skip or partial-manual continuation;
only capacity holds are skipped automatically.
