# Standing agents

The [offline restart example](../examples/standing_agent/README.md) uses one root session per issue and one task per message.

## Register and enqueue

Register a provider and `triage` on a `CayuApp` with durable session, task and task step stores.
Keep stores, scope and execution identities stable. Set `retry_seconds` to a positive, finite
minimum delay before retrying a deferred event.

```python
from cayu.standing import StandingScope, register_standing_agent, standing_session_id
from cayu.tasks import run_task_worker

scope = StandingScope("support-tasks", "support-sessions", "issue-inbox", "example/widgets")

def register(app, retry_seconds, deployment=None):
    return register_standing_agent(
        app, "triage", scope=scope, defer_seconds=retry_seconds, deployment=deployment
    )

async def receive(app, agent, delivery_id, text):
    return await agent.enqueue(app, thread_key="issues/7", event_id=delivery_id, text=text)

async def serve(app, agent, worker_id, stop):
    await run_task_worker(
        app, app.task_store, agent.handler, worker_id=worker_id, query=agent.query, stop=stop
    )
```

Call `agent = register(app, retry_seconds)` once per app. Run `serve` with a unique worker ID and
an `asyncio.Event` for shutdown. Scope identifies the task store, session store, caller and access
boundary, in that order. Authenticate the sender and authorize the route before calling `receive`.

Keep one task type per thread across all workers and restarts. Handlers with different task
types share the session ID for a thread, but each sees only its own event history.

Within a scope and agent, the thread key selects a session and concurrency key. An event ID
identifies a task **across all threads**. After a lost acknowledgement, repeat the exact ID,
thread key and text. Give new messages fresh IDs even if the text repeats. Check completion with
`await app.task_store.load_task(agent.task_id(delivery_id))` after enqueueing.

## When a thread pauses

Pass `agent.query` to the worker. The built-in stores claim ready tasks by `available_at`
(falling back to `created_at`), then creation time and task ID. A deferred task goes
behind other threads' ready work. A plain `TaskQuery` for the same type uses creation order.

Within a thread, the selected delivery goes first, then visible unstarted events in
creation time and task ID order. A follower claimed before its predecessor finishes
defers again. Retain tasks, steps and history. Reconcile failed or cancelled predecessors
before expecting later events to run.

New messages wait behind questions. When showing a question to an authorized user, save
its input ID and session instance. Recheck both under the same access before answering.

```python
from cayu.approvals.user_input import UserInputResponse
from cayu.sessions import PendingActionKind

async def answer(app, agent, instance_id, input_id, text, actor):
    sid = agent.session_id("issues/7")
    pending = await app.session_store.query_pending_actions_for_sessions([sid])
    if pending.issues or pending.has_more or len(pending.actions) != 1:
        raise RuntimeError("Inspect the pending actions before answering")
    action = pending.actions[0]
    current = (action.kind, action.session.id, action.session.instance_id, action.input_id)
    if current != (PendingActionKind.USER_INPUT, sid, instance_id, input_id):
        raise RuntimeError("The question changed")
    response = UserInputResponse(session_id=sid, input_id=input_id, answer=text, resolved_by=actor)
    async for event in app.resolve_user_input(response):
        yield event
```

Consume the answer stream with `async for`. Supply a trusted `ResolutionActor`. For approval, use
`app.resolve_tool_approval` with a `ToolApprovalRequest` containing the session, approval, tool round
and call IDs and the user's decision. Let the worker recheck the original task.

## Recover a worker

Reclaim returns expired unstarted claims to pending and fences started work after worker loss.
With a single worker for the query, set `reconcile_abandoned_after_s` to cancel abandoned work
after a grace period. Add `restart_abandoned=True` to requeue within `max_restarts` or the worker's
`max_abandoned_restarts`. Use a fresh worker ID and aligned clocks. With competing workers,
[verify the old worker stopped](task-scheduling.md#restarting-work-after-worker-loss) before settlement.

`run_task_worker` sets no handler timeout by default. With `execution_timeout_s`, the
default run deadline is the handler's start time plus the timeout minus its grace period.
When Cayu admits a fresh turn on a completed root session, it replaces an inherited
worker default with the current handler's default, even if the old one expired. Replay
doesn't renew it. Explicit session deadlines and task event limits still apply.

| Outcome | What to do |
| --- | --- |
| `deferred` | Check earlier tasks and pending actions. The worker can retry later. |
| `admitted` | The interaction was accepted. The task stays pending while paused or awaiting proof of how it ended. |
| `failed` | Cayu verified that the turn failed. Saving the workspace can fail even after the interaction finishes. Retries stop. Check `task.error` for `interaction_failed` and the interaction ID. |
| `completed` | Check `event_id`, `session_instance_id`, `interaction_id` and `completion_event_id` in `task.result`. |
| `unknown` or `superseded` | The task fails. Inspect the original task, session history and external receipts before deciding what to do. |

The next message waits until Cayu verifies the original turn's completion and release, including
receipts for answers, approvals and wakes. A later turn cannot prove an earlier one finished.

Even after an answer, an `admitted` task stays pending while workspace cleanup is unfinished or
Cayu cannot yet verify the outcome. The worker rechecks the turn without running it again.
If Cayu can no longer verify admission itself, the task can fail as `unknown`.

Check the session's pending actions for `MANUAL_RECOVERY`. Before reconciling the task, inspect
the session history, the files saved to the source workspace and receipts for external writes.
Keep external writes idempotent. The optional `on_outcome` callback can repeat or fail.

## Choose how to wait

- [`sleep_until`](task-scheduling.md#let-an-agent-sleep-and-continue-later) pauses this turn. Service wakes separately from `agent.query`.
- Use `reminder_tool` for a new message. Its delivery time is fixed. To change it, cancel
  the pending schedule and create a replacement. Route `REMINDER_TASK_TYPE` to `reminder.handle_task`.
  At enqueue commit, recheck access, the thread mapping, the session instance and whether
  the session can still continue. Return the event ID only after durable acceptance or exact replay.
- Use an [external wait](external-event-waits.md) at a turn boundary for authenticated events such as job completion.

On enqueue `ConnectionError` or `TimeoutError`, the reminder handler reauthorizes and retries once immediately.
A second error fails the task on a standard worker. Persist the event before contacting an unreliable inbox.
Check receipts by scoped event ID. If missing, reauthorize and replay that ID without scheduling another reminder.
A custom worker can `await requeue_restartable_task(store, task, worker_id)` from `cayu.tasks` after
all handler work has stopped and joined, while the claim is live. This cannot revive a failed task.

## Review direct tool changes

The deploying host can install an approved build once per app, agent and exact scope.
Call `register_standing_deployment` after registering the agent and before its first standing
handler, including handlers with custom task type names. Repeat this setup in every worker
from the thread's first turn. Duplicate, late or conflicting approvals are rejected.

Omitting `deployment` or passing `None` inherits that build. Without a default, native admission
applies. Cayu never treats a worker's installed tools as approval. You can also pass an approved
deployment directly to one handler. Use the same approval object across explicit registrations
and any installed default. With distinct task types you can register strict and explicit
handlers in either order. A handler's explicit approval never becomes a sibling's default.
Pass `deployment="strict"` to refuse direct tool or implementation changes before election,
even with a default. Strict turns do not create or advance enrollment.

Before approving a build, inspect the actual first request with the same scope, thread key,
user message and agent defaults. The session ID can affect the budget and the agent can
select an environment. Inspection does not create a session.

```python
from cayu import Message, RunRequest
from cayu.standing import StandingDeployment, register_standing_deployment

async def inspect_build(app, thread_key, text):
    request = RunRequest(
        agent_name="triage",
        session_id=standing_session_id(scope, "triage", thread_key),
        messages=[Message.text("user", text)],
    )
    reviewed = await app.inspect_effective_run_configuration(request)
    return reviewed.execution_profile.fingerprint, tuple(app.get_agent("triage").tools)

def enroll(app, retry_seconds, build, actor, registry, lease):
    approved = StandingDeployment(
        revision=build.revision, actor=actor, reason=build.reason,
        profile_fingerprint=build.fingerprint, catalogue=build.catalogue,
        additions=build.additions, registry=registry, lease=lease,
    )
    register_standing_deployment(app, "triage", scope=scope, deployment=approved)
    return register(app, retry_seconds)
```

Pin the reviewed fingerprint and ordered catalogue in the build. The host supplies the
approval and a sourced actor independently of incoming tasks. Keep `additions` cumulative
across revisions. Include only names still in the catalogue, in registration order.
If one revision added `write` and the next adds `list`, use `("write", "list")`
so threads can skip versions. To restore a removed tool, include its name in `additions`
again. Cayu filters out names already in each thread's catalogue and names previously
excluded from that thread's capability ceiling. Removing and restoring an excluded tool
leaves it excluded. A previously permitted tool can return with approval.

Workers share a private durable registry with async `load` and atomic `compare_and_set`.
The async context manager `lease(deployment, event_key)` must authorize both and yield a
synchronous predicate that checks whether approval is current. Hold the revision and
enrollment stable through commit. Revocation must wait for in-flight commits.

Finish pending work and publish staged completions under the original build before switching
writers. Drain workers that do not track exclusions or share the registry. An older worker
can lose exclusion history or advance enrollment across a gap. If a completed turn has a
staged enrollment, a worker without a configured registry defers completion so a configured
worker can publish the original result without rerunning it.

Enrollment must cover every turn from creation. A native or strict turn can leave a gap.
Compatible turns can still run after a gap, but they cannot restore eligibility for tool
changes. For older records without exclusion history, only a verified creation record
still at the first turn proves the original exclusions. If history is incomplete, keep
using a compatible build or start a new thread for the changed tools.

Changes require the enrolled root's exact last completion, no pending actions or queued input,
and stable direct tool identities. Additions require the all-registered-tools exposure policy.
Hosted, discovered, targeted, proposal, environment and MCP tools are unsupported here.
At the next eligible event Cayu records each adoption with the approving actor and reason.
An application policy can still refuse the change. Registration leaves ordinary resumes
and runtime-only upgrades under their existing rules.

## Monitor an authorized read

The [offline build example](../examples/standing_agent/monitor_status.py) registers
`monitor(command)` alongside a standing agent. Run each line in a separate process
with the same new private state directory.

```sh
PYTHONPATH=src python examples/standing_agent/monitor_status.py ./build-state building
PYTHONPATH=src python examples/standing_agent/monitor_status.py ./build-state building
PYTHONPATH=src python examples/standing_agent/monitor_status.py ./build-state ready
```

The first call captures the baseline before reporting success. The second finds
the same output without calling the provider. The third queues the first changed
output and runs a follow-up turn in the original session. The example accepts
one command name and reads a supplied status. It never invokes a shell.

To use `cayu.tools.monitor.monitor_tool`, supply all limits and callbacks.
Register the returned `tool` on the agent. Run a separate worker with
`tool.handle_task` and `query=tool.query` alongside the standing worker.
This query claims the earliest ready monitor first, so slow delivery retries
rejoin behind overdue checks. A plain type filter claims in creation order
and can starve newer monitors.

* Use a stable namespace for the store pair and read policy. Use one policy per
  separately claimed queue. Every monitor uses the same `MONITOR_TASK_TYPE`, so
  a namespace alone cannot partition claims. One authorized resolver can serve
  many threads. Keep sessions, operations, tasks, steps and event receipts
  together across restarts.
* Resolve the authorized session to a `ReminderDestination`. On every read,
  authorize the command for that session, limit capture at the source, enforce
  isolation and stop and join any work on cancellation. Return publishable UTF-8
  stdout or `None` on an unsuccessful read. Raise on denial. Commands are
  durable inputs. Keep secrets out of commands, output and errors.
* Failed, timed out or oversized reads cannot establish a baseline. Later they
  consume a check without changing it. Empty stdout counts as success. The host
  supplies `max_bytes` and `timeout_seconds` per read. Output must also fit a
  task step. Each of the `max_checks` subsequent attempts is reserved before
  reading. The first is due after `interval_seconds`. Ordinary deferral waits
  the full interval from release. An interrupted read consumes its slot and
  the next check waits until at least one interval after that reservation.
  Overdue monitors take one sample at a time. A sample lost before storage
  cannot be replayed.
* Custom stores must support task scheduling, report their availability clock
  in `next_task_schedule_wakeup(...).as_of` even for a claimed-status query,
  and honor the readiness ordering of `tool.query` when claiming tasks.
* The message includes the registration task ID so the agent can identify the
  monitor. Treat its output as untrusted data. In `enqueue`, protect the
  authorization, destination and session instance check through durable acceptance.
  Forward the exact event ID and text to the standing agent and return that ID.
  Deduplicate by event ID even when the previous acknowledgement was lost.
  Sampling ends when a change is saved. Delivery stays pending across connection
  errors and timeouts, even after the last check. This includes a lost save
  acknowledgement, a temporary store outage or an explicit connection loss
  or timeout from the resolver. Each delayed attempt rechecks authorization
  and sends the same saved event until accepted or cancelled. Denial, execution
  deadline expiry and invalid receipts do not trigger delivery retries. Keep the
  monitor task, its steps, session proof and
  standing event receipt throughout this window. A busy thread receives the
  event through ordinary standing ordering.
* To stop the monitor, cancel the returned `task_id` through authorized task
  cancellation. Cancellation before dispatch prevents enqueue. An enqueue already
  in flight may still deliver. Cancellation cannot recall an accepted event.

For a continuing issue conversation, register a new monitor after handling each
update if more notifications are needed. Keep a durable comment cursor in the
integration if updates between registrations must also be observed.

## Run a finite background job

Use `background(command="test")` to queue one approved job and continue the
conversation. The receipt gives the job ID. A later message reports the exit
code, cancellation, timeout or failure. By default the tool accepts only a
command name and delivers no stdout, stderr or live updates. Use `monitor`
to sample existing state and `exec_command` for foreground work.

Register the returned tool on the agent. The
[offline job example](../examples/standing_agent/background_job.py) supplies the
host callbacks.

```python
from cayu.tools.background import background_tool

jobs = background_tool(
    app, namespace=namespace, resolve=resolve, authorize=authorize,
    execute=execute, reconcile=reconcile, enqueue=enqueue,
)
```

Run a separate task worker with `jobs.handle_task` and `query=jobs.query`.
Use a stable namespace specific to the session, task and step stores, caller
access boundary, registration and immutable command policy. The namespace
partitions worker claims. Retain the original task, all steps, session proof,
supervisor records and standing receipts across restarts and delivery retries.
Reserve step names starting with `background.` for the tool.

* `resolve(session)` checks current access and returns a `ReminderDestination`
  at registration, dispatch and delivery. `authorize(session, command)` must
  return `True` at registration and dispatch. Map allowed names to fixed
  requests. Keep secrets out of commands, errors and task data.
* `execute(task, worker_id)` runs under a single durable launch reservation.
  Use the job ID (`task.id`) to serialize start, stop and recovery. Persist
  the exact supervisor attempt and request identity before starting. Recheck
  permissions, runner policy, ownership and cancellation at dispatch. Enforce
  finite time and output limits and stop and join the whole process tree on
  cancellation or worker interruption. Observe `current_task_cancellation()`.
  A successful ownership check can already be stale. Check the durable stop
  request even if the signal is clear. If stop wins, durably prevent any later
  start for that job ID. Preserve an earlier settled exit.
* Return `BackgroundResult("exited", exit_code=code)`, or use `"cancelled"`,
  `"timed_out"` or `"failed"` without a code, only after confirmed cleanup.
  Raise if uncertain. After worker loss, independently recover the supervisor
  and settle abandoned claims as described in [worker recovery](#recover-a-worker).
  For a terminal task with a reservation but no result or proof of non-dispatch,
  `reconcile(task)` looks up that exact attempt. Return a confirmed result or
  `None` if still uncertain. Never launch from reconciliation.
* `enqueue(event)` must protect access, destination and session incarnation
  through durable acceptance. Send the exact `event.event_id` and `event.text`
  to the standing agent, deduplicate retries and return the ID on acceptance
  or exact replay. Acceptance leaves the follow-up turn to the standing worker.

Use authorized `access.tasks.load(job_id)` and `access.tasks.cancel(job_id)`.
A claim alone gives no proof of launch. A request to stop gives no proof of
cleanup. A repeated cancellation while the owner drains work can raise
`TaskTerminalizationConflict`. Reload the job and wait for settlement.
Cancellation needs no supervisor lookup if there was no reservation or the
reservation winner durably recorded that its final check prevented dispatch.
An interruption during that check also records proof when the write succeeds.
If the proof is missing, cancellation alone cannot settle a reserved job.

Drive delivery independently, including after restarts. Call
`page = await jobs.deliver_page(limit=batch_size, offset=offset)` in creation
order. Start at zero, follow `page.next_offset` until `None`, and repeat passes
from zero to revisit earlier jobs. Bound callback duration so one unavailable
destination cannot stall the pass. Inspect `page.results` by job ID. `pending`
waits for task settlement, `unknown` needs evidence, `denied` requires restored
access or routing, and `error` needs investigation or retry. `accepted` records
durable inbox acceptance. To retry one job use `await jobs.deliver(job_id)`,
which raises on denial or error. A lost acknowledgement retries the saved
message with the same ID. A callback's own timeout marks just that job as
`error` in a page. Caller cancellation stops the pass. A delivery already in
progress can finish during handler grace. The page checks the caller's deadline
and enclosing handler limits before each job. If a limit has expired, retry
the same offset with a fresh budget. Accepted jobs skip enqueue.

### Opt in to live stdout

On Linux with process-tree containment, try the offline example from the
repository root. Use a fresh private directory for each mode. Set
`STREAM_SECONDS` to a timeout that allows two standing turns before exit.

```sh
JOB_DIR=$(mktemp -d)
LIVE_DIR=$(mktemp -d)
python examples/standing_agent/background_job.py "$JOB_DIR"
python examples/standing_agent/background_job.py "$LIVE_DIR" --stream-timeout "$STREAM_SECONDS"
```

The check deliberately exits with code 7. For replay, reuse the directory
and arguments for that mode. Run one process at a time per directory.

The registration above is completion-only. To offer
`background(command="test", stream=True)`, pass a `BackgroundStream` as
`stream=` to `background_tool`. Omission or `False` on the configured tool
still uses `execute`. An unconfigured tool rejects the extra argument.
Keep the original registration available to drain jobs under its old policy.

```python
from cayu.tools.background import BackgroundStream

stream = BackgroundStream(
    standing=lambda: agent,
    authorize=authorize_stdout,
    execute=execute_with_stdout,
    publish=publish,
    max_bytes=stdout_budget,
    max_updates=turn_budget,
)
```

Start the thread through the same standing agent registration that will
receive its updates. Before launch, `resolve` or `authorize_stdout` must
reject directly created root sessions and any resource-bound root that
the standing enqueue callback cannot serve.

Resolve the registered standing agent lazily. Its caller scope must equal
the destination scope. Use a versioned namespace for this policy. Permit
only commands whose output may enter durable records and model context.
`await authorize_stdout(session, command)` must return `True` at submission,
dispatch and delivery. Register sensitive values with the app before capture.
Redaction covers known values. Treat every line as untrusted data.

`execute_with_stdout(task, worker_id, sink)` has the same supervision, stop,
reap and reconciliation duties as `execute`. Drain both pipes independently
through EOF. On the owning event loop, call `sink.feed(chunk)` synchronously
with ordered stdout bytes only. Keep stderr private. Call
`sink.finish_complete()` only for proven EOF with every byte offered.
Call `sink.abort()` for truncation or uncertainty. An unsignalled return
also aborts. Keep draining even after the capture budget is exhausted.

Set positive limits from the approved command's output allowance and the
conversation's turn budget. `max_bytes` bounds the raw prefix and the
redacted UTF-8 content separately. A separate writer redacts across chunks
and saves up to `max_updates` LF-delimited records of redacted text. A
registered value spanning a newline can collapse two lines into one.
A final unterminated line requires proven EOF. Allow one additional gap turn
for loss, invalid UTF-8, oversized records, interruption or uncertain
settlement. After worker loss, reconciliation must fence further execution
and confirm cleanup before closing an unsealed prefix. Keep every step and
standing task through retry.

Drive delivery while jobs run. Inside `publish(update)`, guard current access,
the original route and session instance through commit. Both publication
callbacks run with the original job labels. Preserve that context through
enqueue, including during retries. Delivery rejects conflicting ambient
labels. Return the task from
`await agent.enqueue(app, thread_key=update.destination.thread_id,
event_id=update.event_id, text=update.text)`. Retries use the same ID and text.
The tool verifies the returned and retained task and the original standing
turn before sending another record. Other turns may interleave. Run the
standing worker independently. Retain each event, task, step and immutable
interaction receipt through retries. This lets a delayed sweep check the
standing worker's verdict even after newer turns have displaced the
admission from the session checkpoint.

If a record or gap turn verifiably fails, the tool withholds the remaining
stdout. Once the job settles, its original final inbox message identifies
the failed update, reports the gap and includes the actual job outcome.
Retries reuse that message and ID. Inspect the failed standing task's
`error`, session history and pending actions. Reconcile the failed turn
before expecting further processing on that thread. The standing worker
holds subsequent turns, including the final message, during reconciliation.

`pending` can mean publication succeeded and the turn is still outstanding.
After publication has been acknowledged and the standing task has completed,
a fresh delivery call checks its evidence before returning `pending` for
a still-running job. Missing or conflicting evidence, cancellation of an
update task, and unknown or superseded turns return `unknown` and block
successors. Denial or storage errors can raise. `accepted` confirms durable
acceptance of the final inbox message. The model may still be waiting to
process it.
