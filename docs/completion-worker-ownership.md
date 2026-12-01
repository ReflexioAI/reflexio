# Isolated completion worker ownership

The generation caller owns one admitted provider call and one isolated worker.
Receiving a result or abandoning a queue read does not prove the worker exited.
Releasing the provider semaphore at that point could admit another request while
the earlier worker remains alive. A failed process start also used to leave its
queue outside the cleanup boundary.

All paths now retire the worker in `finally`. A worker that already exited is
joined and closed immediately. An unstarted worker closes without joining. A
still-live worker is killed and reaped outside the caller's latency, while a
retained reference keeps its existing provider permit unavailable. Queue/process
handles close after the join; then the reaper releases its reference. The caller
releases only its own reference. Nested provider scopes keep separate ownership,
including an unknown provider inside a capped provider scope.

There is no new pool, timing setting, retry or fixed cleanup wait. The former
one-second join/terminate waits disappear. Provider capacities, bounded admission,
the fallback/repair walk, queue-drain-before-reap and response/error/usage snapshots
are unchanged. Failure to reap a worker retains admission and logs the cleanup
failure rather than allowing capacity to be reused without proof of exit.

`REFLEXIO_LLM_HARD_TIMEOUT_GRACE_SECONDS` remains supported and unchanged. It is
a real margin between provider/socket timeout and the process deadline, not the
removed cleanup wait. Replacing it with a constant or zero would lose policy.
A future single-deadline design must also qualify custom providers' descendant
process cleanup before retiring that input. This repair proves isolated-worker
ownership; it does not claim that killing a worker cancels work already accepted
by a remote provider, or that it terminates arbitrary descendant processes.

No configuration input is removed by this repair. Tests use synthetic providers
and processes; no paid provider or deployed qualification is implied.

## Launching process loss

Invariant: no completion worker or its children outlive the launching process.
The hard timeout runs in the launcher, so a launcher that crashes or is killed
cannot enforce it. Every isolated worker therefore starts through
`run_bound_to_parent` (`_native_cli_process.py`, standard library only). It
imports a module-level target only after binding, so provider SDK import work
cannot run before the watch exists. It watches its
multiprocessing parent sentinel and, on POSIX, whether it was reparented away
from the launcher PID, which also catches a launcher that died before the watch
started while a forked sibling held the pipe. On POSIX the worker is a session
leader and kills its group; on Windows it runs in its own Job Object that kills its members when the worker exits. When the launcher retires a worker (result, timeout or kill), it also kills the worker's session group on POSIX. `PR_SET_PDEATHSIG` is not used
because Linux sends it when the forking thread exits.

The native launch owner reads a stdin pipe that the launcher holds until it
collects the owner. EOF, or reparenting on POSIX, means the launcher died: the
owner refuses further launches and kills the CLI tree. Both checks run once
synchronously before any work starts. CLIs start in their own session on POSIX
and are killed by process group, also on the timeout path. When a call
completes, the owner also stops anything the CLI left running in its group or
job before it publishes the retirement receipt, and withholds the receipt (retaining admission) if a Windows job cannot be confirmed empty. On
Windows the owner runs in a Job Object, so every process it starts belongs to
the job even after the CLI root exits; the owner terminates the other members
and then records retirement as usual. If the job cannot be created, the owner refuses to launch rather than report cleanup it cannot verify. A descendant that starts its own session
or breaks away from the job escapes this containment.

## Embedded listener loss

The replaceable embedded listener starts completion workers with a clean spawn
context so they cannot retain its listening socket. Each worker observes that
exact listener's multiprocessing sentinel until it exits, including while its
queue feeder finishes writing a result. If the listener dies, the worker exits
without waiting on a reader that no longer exists. Other callers use their
ordinary process context and retirement path.

The launcher assigns each listener generation a private temporary scratch
root. Its ownership record is created with the directory. A live listener can
recreate a removed root and retry interrupted scratch setup within the attempt
deadline. A listener serializes scratch creation and restores a missing record
only when the directory matches its retained identity.
Both leases are created before the attempt directory is published.
A completion and its native broker each hold their own guard while using the
attempt directory. After the exact listener exits, the launcher removes an
attempt when both guards are available and the broker has confirmed native
process and stream retirement. A broker that rejects before launching can
release admission with a dedicated exit status. The broker lease records
whether every possible launch has retired. Cleanup preserves scratch if
either lease is missing or the broker's retirement state cannot be verified.
A delayed broker cannot recreate a retired lease. One background cleanup pass at a time keeps scratch I/O
off the listener watchdog. A reaper checks the generation record and anchors
cleanup to its verified working directory. The launcher puts a time limit on
the helper and moves on if a stalled filesystem prevents the helper from exiting.
Held generations back off independently while the launcher runs. Supervised attempt files have no automatic
Python exit cleanup. Shutdown reserves part of its existing deadline for cleanup
after a forced stop and retries any held leases that may still clear.
The launcher waits for a killed child only within the same shutdown deadline.
Scratch stays fenced while the launcher cannot confirm that the child exited.
Attempts whose leases remain held or whose retirement is unconfirmed can stay
on disk.

The clean child imports the bundled model catalog without doing a remote
metadata fetch. The listener passes its complete catalog snapshot in the existing
completion payload, including routing rules and the loaded limits that
LiteLLM preserves separately from runtime model registrations. The child
restores the listener’s accepted catalog through the installed implementation
without revalidating its normalized rows as a new fetch. Provider memberships
include removals from the bundled catalog. A refresh observed during capture
causes a retry within the same completion deadline. LiteLLM still publishes
its loaded catalog and routing state in separate steps. A worker can observe
an intermediate state if that publication pauses, as the previous inherited
worker could. The process-start handshake carries ownership handles. The listener sends bulk input over
the existing private socket after it can retire the child, under the same
attempt deadline. The child reuses the configured tracing
policy and qualified capability fallback before dispatch. Private calls
continue to suppress provider observability. This adds no caller setting.

## Immediate native CLI ownership

Claude, Codex and OpenClaw launch commands through `run_native_cli` in
`reflexio/server/llm/_native_cli.py`. Inside an isolated SDK worker, it asks the
API process to start a fresh native-launch owner. Only primitive launch data
crosses that seam; SDK hooks, provider registration, request construction and
interpretation stay in their existing worker with its existing start method.
Outside a completion worker, provider calls retain ordinary captured-text
`subprocess.run` behavior.

The fresh owner executes `_native_cli_process.py` directly with the underlying
Python interpreter and `-I -S`. It imports only the standard library and never
re-executes the embedding application's main module. Native stdin/stdout/stderr
pipes exist only there, so another forked SDK worker cannot inherit their writers
and stall EOF. SDK-worker encoding, environment and working directory are captured
explicitly, including an explicitly empty environment.

The API process reserves references to its existing provider permit and private
attempt directory before starting the controller thread. The controller retains
the owner's actual process handle; the owner retains the immediate CLI's actual
`Popen` handle through communication, timeout kill, wait and stream closure.
Retirement requires both owner exit and its matching terminal cleanup receipt.
An unexpected owner exit, missing/foreign receipt or unconfirmed native exit
retains admission and scratch storage instead of inferring cleanup from exit alone.
The process-local live-owner registry prevents garbage collection from discarding
unresolved files after the caller and controller thread finish. Qualified cleanup
or process restart is required for an unresolved owner; no timed release is added.

Original absolute worker expiry and the selected CLI allowance remain
authoritative, including helper startup. OpenClaw derives that allowance from
the selected completion timeout and spends it across all busy retries and waits;
it has no separate environment timeout or provider default. Claude/Codex retain
their existing independent CLI allowance. Codex's last-message file shares the
attempt directory and survives SDK-worker death until native cleanup completes.
Closing refuses new launches and best-effort marks the attempt cancelled; a
filesystem failure cannot skip SDK-worker retirement. A newly obtained
native handle after cancellation is killed and reaped. A command already in
communication can continue to its original deadline while its owner retains
capacity; caller retirement does not wait for that cleanup. Uninterruptible OS
startup can return late. The API process still starts the helper with ordinary
`Popen`: on fork-based hosts another SDK worker can inherit its short-lived exec
error pipe and delay the controller's startup observation. The helper independently
owns the native deadline and cleanup; admission remains held until its exit and
receipt are observed. This repair eliminates native stdio inheritance, not every
fork/startup interaction. No startup floor, pool, timing setting or fallback to
unsafe ownership is added.

Requests/replies use atomically published private files and exact request IDs.
Only small request notifications use the existing completion queue; socketpair
notifications wake reply readers without shared multiprocessing locks or a
second large payload pipe. A notification never substitutes for response identity. Socket response expiry
remains a typed hard timeout across the worker boundary, including when the
worker reports expiry before the parent observes its own deadline.

This owns the **immediate CLI**, not arbitrary grandchildren, detached hooks or
remote provider work. A descendant retaining a pipe can prevent stream cleanup;
admission then remains held. Broader containment and real platform qualification
remain tracked in [#878](https://github.com/ReflexioAI/reflexio/issues/878).
Grace remains supported; no configuration reduction is claimed by this repair.
Frozen evaluator identities include native dispatch/retirement and the exact
on-disk helper script bytes, rather than relying only on cached imports;
previous execution receipts are not silently reinterpreted.

## Tool-call history after transport

A provider object can survive pickling while its deferred Pydantic serializer
remains uninitialized in the receiving process. Do not call its `model_dump()`
to build assistant tool history. Use `normalize_tool_call_for_history` from
`reflexio.server.llm.tools`, which reads the existing ID, type, function name and
arguments into a plain wire dictionary. The ordinary tool loop and audited
playbook reconciliation share this conversion. Tool validation, audit limits,
provider admission and worker ownership remain with their existing owners.

Audited reconciliation states its existing read-only tool allowance in each
stage's instructions: at most three calls across all tools per response, for
two tool rounds, followed by the final schema-valid JSON answer. A direct final
answer is allowed; these are ceilings, not required searches. Malformed calls
consume the same allowance. The request and enforcement use the same constants,
and resumed conversations retain their consumed rounds and physical-call budget.
Independent auditing and provider admission remain unchanged. Instruction clarity
can reduce avoidable retries; it does not guarantee model compliance or a latency SLO.

## Local qualification recording and replay

`reflexio.server.llm.completion_io.completion_io_scope(callback)` installs an
explicit context-local hook at the admitted physical completion boundary. With
no scope, generation delegates directly to the existing completion implementation.
The callback receives `(params, hard_timeout, dispatch)`: return a previously
saved raw response, or call `dispatch()` to use the original timeout, isolation
and worker/permit ownership. Request guards and provider admission still precede
the hook; normal parsing, response validation and usage accounting follow it.

This is a local harness seam, with no environment switch or persistence. The
harness owns exact request matching, physical-call allowance, failure history,
and private storage. Provider parameters can contain credentials and private
source text: never log them or write them to a repository. A callback must not
change parameters or dispatch through an alternate client. Recorded/replayed
usage flows through normal logical accounting; reports must distinguish reused
responses from newly dispatched provider work. Scope exit, including exceptions,
restores the previous callback. New empty contexts have no hook.
