# Triggering runs: which start verb do I use?

Cayu has several ways to start (or continue) an agent run. They are not
interchangeable — each fits a different trigger. Pick by answering *what kicks
this off?*

Applications can call these entry points directly or enqueue Cayu tasks; an
external workflow engine is optional.

When trusted in-process application code has already authenticated a root
caller, it can retain that identity across the complete delegated session tree:

```python
RunRequest(
    agent_name="assistant",
    messages=[Message.text("user", prompt)],
    invocation_origin=InvocationOriginClaim(
        subject=authenticated_user_id,
        tenant=authenticated_tenant_id,
    ),
)
```

This is a host assertion, not authentication performed by Cayu. The protected
HTTP `/api/run` boundary instead stamps its verified `AuthContext` itself, and
open or unattributed SDK calls remain explicitly unattributed. Child sessions
inherit both the root origin and Cayu-minted `root_invocation_id`
automatically; applications must not copy either into child requests. That
invocation ID remains unique even if a deleted root's session ID is reused.

Task-only roots use the same bounded origin contract. Trusted application code
may add `invocation_origin=InvocationOriginClaim(...)` to `TaskCreate`, which is
recorded as `host_asserted`, and classify a webhook or scheduled root without
putting that authority in task metadata:

```python
request = task_create_with_execution_source(
    TaskCreate(
        type="nightly-report",
        invocation_origin=InvocationOriginClaim(subject="scheduler:nightly"),
        available_at=next_run,
    ),
    source=TaskExecutionSource.SCHEDULED,
)
task = await app.create_task(request)
```

An unattributed `TaskCreate` remains valid. Parent tasks, durable dispatch, and
task-backed sessions inherit the immutable root origin automatically.

| Your trigger | Use | Notes |
| --- | --- | --- |
| A customer message in a new or existing conversation, with one result to await | `send_turn(app, TurnRequest(...))` | Returns `RunOutcome`. An absent ID creates a session; a supplied ID selects creation or resume once. Live executions conflict; abandoned owners use native recovery. Admission exceptions propagate; approvals and ambiguous effects keep their dedicated APIs. |
| A synchronous request you can await in-process | `app.run(RunRequest(...))` | The base case. Returns an async event stream. No durability beyond the session stores. |
| Durable follow-up work on an **existing** session (retry, continue, deferred step) | `app.dispatch(DispatchRequest(...))` + a worker running `TaskStoreDispatcher.run_worker(app, ...)` | The dispatcher **resumes** existing sessions from durable dispatch requests. |
| Durable **new** work pulled from a queue (e.g. "review this PR") | `run_task_worker(app, task_store, handler, ...)` | Claims arbitrary `Task`s and starts a **fresh** session per task. This is the PR-reviewer shape. |
| The model itself wants to delegate a sub-task | `SubagentTool` | Model-facing. Creates a child session with `parent_session_id`; foreground, in-process background, or task-backed durable. |
| React to Cayu's **own** durable events (budget alerts, session completion) | `EventWatcher` | Trusted app code that pulls the durable event log. **Not** an external-webhook receiver. |
| Continue one specific session by id | `ResumeRequest` / `ForkSessionRequest` / `InterruptSessionRequest` | Resume appends messages; fork branches without mutating the source; interrupt stops a pending/running session. |
| Start independent durable work from one exact session checkpoint | `snapshot_fork_source(...)` + `fork_session(ForkSessionRequest(...))` + `dispatch(DispatchRequest(...))` | Bind the snapshot, exact first invocation, and one matching `initial_dispatch_id` to each child, then let ordinary workers run them. Application code consumes results independently and owns any join or evaluation policy. |

For a product response, select the fields its customer needs rather than
serializing every event or tool result:

```python
outcome = await send_turn(app, TurnRequest(
    agent_name="support", session_id=conversation_id,
    messages=[Message.text("user", customer_message)],
))
response = {
    "conversation_id": outcome.session_id,
    "status": outcome.status.value,
    "answer": outcome.final_text,
}
```

`outcome.summary()` supplies bounded presentation data when a richer view is
useful. Applications still decide which results and errors a customer may see.
See [terminal-turn convenience](runtime-contracts.md#terminal-turn-convenience)
for interruption, concurrency and opt-in payload rules.

For a coordinator model that must notice independently completing children,
register `ChildSessionContextContributor` on that parent agent and expose
`ChildSessionResultTool`. Cayu recomputes a bounded lifecycle projection before
each model request, marks a terminal occurrence consumed only when that request
crosses the final provider-start transition after optional provider-backed token
counting, and retrieves output separately through the parent-authorized
reference. It does not wait for siblings or recreate a group abstraction.
Application code should still use session queries or event watchers for
control-plane orchestration; the projection is model context, not a durable
workflow join or a user-steering channel.

## The two worker loops

Both claim durable work with leases, but they cover different shapes:

- **`TaskStoreDispatcher.run_worker`** — resumes *existing* sessions from
  `DispatchRequest`-shaped tasks. Use it for durable retries / continuations of
  runs that already started. See `examples/dispatch_worker.py`.
  A session that is busy holds up only its own dispatches: they run in order once
  it is free, and the worker runs those of other sessions meanwhile.
- **`run_task_worker(app, task_store, handler, *, worker_id, query=..., ...)`** —
  claims *arbitrary* `Task`s and starts a *new* session for each. The handler
  turns a claimed task into an `app.run(RunRequest(task_id=task.id,
  task_worker_id=worker_id, task_lease_expires_at=task.lease_expires_at, ...))`.
  Use it when an external event (a webhook, a
  cron tick) enqueues a job. This is what the
  [PR-reviewer recipe](recipes/pr-reviewer.md) uses.

A project can expose either loop as a thin named entrypoint and let
`cayu worker <name>` own project discovery, one-time application construction,
signals, and bounded cooperative shutdown. The CLI does not choose between the
two loops or add recovery policy; see
[project workers](project-workers.md).

Minimal `run_task_worker` usage:

```python
async def handle(app, task, worker_id):
    outcome = None
    async for _event in app.run(RunRequest(
        agent_name=task.assigned_agent_name or "assistant",
        session_id=f"job-{task.id}",
        task_id=task.id,
        task_worker_id=worker_id,
        task_lease_expires_at=task.lease_expires_at,
        messages=[Message.text("user", task.input["prompt"])],
    )):
        if _event.type == EventType.SESSION_INTERRUPTED:
            outcome = TaskHandlerOutcome.SESSION_INTERRUPTED
    return outcome

# Four independently heartbeated tasks in one process. More processes can
# share the store; its atomic claims keep them from taking the same task.
await run_task_worker(app, task_store, handle, worker_id="worker-1",
                      query=TaskQuery(type="review_pr"), concurrency=4,
                      execution_timeout_s=600)
```

One loop can claim tasks of several types: `TaskQuery(types=("pass", "recheck"))`
matches a task of any of them, and the worker takes them in the store's usual claim
order (oldest available first), whatever the order of the types. Two kinds of work
that must not overlap then share one loop without sharing a type. `type` and `types`
can't both be set; the dispatcher and `VerifiedTaskWorker` take one type.

To read the newest finished task, use `task_store.latest_task(TaskQuery(type="digest",
status=TaskStatus.COMPLETED))`, which orders by `completed_at` in the store. For the
newest per input field, `task_store.latest_tasks(TaskQuery(type="pass",
status=TaskStatus.COMPLETED), by="input.repository")` returns one task per distinct
repository, newest first, in one query on SQLite and PostgreSQL. `cayu task latest`
reads the same. Skipped and paused series occurrences end `cancelled` (with
`error["code"]` set to `"series_skipped"` or `"series_paused"`), so
`status=TaskStatus.COMPLETED` returns only runs whose handler completed.

To find the tasks that belong to one person or one job, create them with labels
(`TaskCreate(type="review", labels={"person": "ana", "job": "close"})`; a task created
inside a session also carries the session's labels) and list them with
`TaskQuery(labels={"job": "close"})`, which keeps tasks carrying every label given.
`list_tasks`, `latest_tasks` and `query_task_index` take it on every store; claims
refuse it. `cayu task list --label job=close` and `GET /api/tasks?label=job=close` read
the same; a server says it supports them with the contract's `task_label_filters`
surface, and the CLI checks that surface before it lists.

`execution_timeout_s` is the longest one handler call may take, grace period
included, counted from handler start, whether or not its runs are attached to
the task. It defaults to `None` (no limit). The last `execution_grace_s`
seconds of it are the grace period: 30 seconds by default, or half the limit
when that is shorter. An explicit grace that is not smaller than the limit is
refused with `ValueError`. With `execution_timeout_s=600`, from 570 seconds a
new top-level run in the call is refused with `ExecutionDeadlineExceeded` and
`cayu.deadlines.current_handler_time_limit().expired` is true, so a retry loop
can stop. Runs the handler builds without their own `execution_deadline` get
that 570-second mark as their default, so a hung tool or model stream ends the
run with `session.interrupted` (`limit_reached`) and an attached task fails
with `ExecutionDeadlineExceeded`. At 600 seconds the handler is cancelled and a
run still in flight ends `session.interrupted`. When the handler has stopped,
a task it did not settle fails with `ExecutionDeadlineExceeded` (`scope`
`task_handler`); the failure lists the IDs of the sessions the call started
and whether it had to be cancelled. A task with a `TaskRetryPolicy` records a
retryable failed attempt instead, a pending cancellation still settles as
cancelled, and a restartable task is not requeued. The `cayu.tasks.worker`
logger warns when the soft limit passes and again when it fails the task, with
the task ID, both settings and the session IDs. A handler that keeps
running after it is cancelled keeps its lease, which the worker logs too. Its
`current_task_cancellation()` signal is set when the limit cancels it, with the
`reason` `time_limit`, so work that it shields and joins can stop; no model call
starts from then on. Its task fails the same way when it returns, however long that
takes, also when the worker is stopped meanwhile. Someone can still cancel the task
until then. If
the worker is lost first, the task is settled like any other lost worker's. The
limit also bounds the drain when the worker itself is
cancelled. Without `run_task_worker`, wrap a handler in `async with
HandlerTimeLimit(600, grace_s=30):` from `cayu.deadlines`; it raises
`ExecutionDeadlineExceeded` when it cancels the block.

A handler can wrap its own work in a shorter `HandlerTimeLimit`, for example one per
`task.type` or per input field, under the worker's limit for the whole call. When that
limit ends the handler, the task fails with the same record as for the worker's
(`scope` `task_handler`, the limit, whether it had to be cancelled and the sessions
started in the block), or a task with a `TaskRetryPolicy` records a retryable failed
attempt.

A session keeps the deadline it started with, and records where it came from
(`Session.execution_deadline.origin`): `explicit` when the request set
`execution_deadline`, `run_default` when it took the handler's default, and
`enclosing` when it started inside an `execution_deadline_scope`. A run started
in the handler that pauses for an approval or a question returns to the handler,
and the handler can finish while the person decides. For a top-level session
whose deadline is `run_default`, the wait doesn't count: settling the approval
or answering the question gives the session back the time it had left when it
paused. Child sessions, and deadlines set explicitly or by an enclosing scope,
keep running while a person decides. The inbox and `GET /api/pending-actions`
show each pending item's deadline, its origin and whether the wait counts.

Give a run its own deadline when the handler's limit is the wrong bound for it,
and give a settle or a resume a new one when the stored deadline has passed:

```python
from cayu.approvals import ToolApprovalRequest
from cayu.deadlines import ExecutionDeadline, current_handler_time_limit

# A filing run started in a scan handler: it may wait a week for a person.
RunRequest(..., execution_deadline=ExecutionDeadline.after(7 * 24 * 3600))

# Make a person's wait count against the handler's limit after all.
RunRequest(..., execution_deadline=current_handler_time_limit().run_deadline())

# Continue a session whose own deadline passed. The new deadline is admitted
# like a new run's and replaces the stored one.
app.resolve_tool_approval(ToolApprovalRequest(..., execution_deadline=ExecutionDeadline.after(3600)))
app.resume(ResumeRequest(..., execution_deadline=ExecutionDeadline.after(3600)))
```

A `HandlerTimeLimit` you enter yourself sets no default for the runs inside it: they keep
the worker's default, or have none without `run_task_worker`. A run still in flight when the
limit ends is cancelled with the block, and the block raises `ExecutionDeadlineExceeded`. A
deadline that passes earlier, the worker's default included, instead ends the run
`session.interrupted` without an exception, so check `outcome.ok` before you treat the work
as done. Give the run `execution_deadline=limit.run_deadline()` to end it when the limit's
grace period starts. Like any explicit deadline, that replaces the worker's default, even an
earlier one.

`UserInputResponse` takes `execution_deadline` the same way. A settle or resume
after a deadline passed, without a new one, fails with `ExecutionDeadlineExceeded`
(409 over HTTP), and its message names the deadline's expiry, origin and source.

The limit ends one handler call. An application that retries an event by
creating a new task for it (a sweeper, a reconciler, a redelivered webhook)
should pass the same `TaskCreate(retry_key=...)`, such as the event's ID, for
every task of that event. Tasks with one key share a `TaskRetryBudget`: by
default 3 tasks, with no time limit (`DEFAULT_TASK_RETRY_BUDGET`). The store counts each
new task with the key in the transaction that inserts it; restarts of one
task and duplicate task IDs do not count. The next task past the budget is not
created: `create_task` raises `TaskRetryBudgetExhausted`, whose `state` is
the key's durable `TaskRetryKeyState`, and the key stays `given_up` whatever
budget a later request carries. `TaskStore.load_task_retry_key(key)` and
`cayu inspect --retry-key KEY` show it. Pass
`retry_budget=TaskRetryBudget(max_attempts=..., max_elapsed_seconds=...)` to
choose the budget, or `TaskRetryBudget.unlimited()` to count without a cap; the
first admission fixes it. A budget with `max_elapsed_seconds` also ends running
work: the worker cancels a handler when the event's time runs out, counted from
its first admission, queue time included, even if `execution_timeout_s` is longer.
`run_task_worker` logs a warning the first time it claims a task of a type whose
budget is shorter than its `execution_timeout_s`. Keys are store-wide, so scoped
(tenant-bound) callers cannot set or read them, and keyed tasks cannot join
graphs or groups. A `TaskRetryPolicy` still works per task alongside a key.

To queue a task once per key, such as one digest per morning however often a
schedule fires, use `create_task_once(task_store, TaskCreate(..., retry_key=KEY))`
from `cayu.tasks`. It returns a `TaskOnce`: `task` is the task holding the key and
`created` says whether this call made it. While that task is queued or running, and
after it completed, the call creates nothing and returns it, also when callers race;
there is nothing to catch. Its budget is one task by default, so a key whose task
failed stays failed and the call returns the failed task. To be able to queue again
after a failure, pass `attempts=N` on the first call: when the key's task failed, was
cancelled or was skipped, the next call queues another, up to N tasks for the key.
Otherwise queue again under a new key, for example the slot with a suffix. The first use of
the key fixes its budget, and later calls keep it. The task IDs come from the key
and the attempt number, so two callers queueing the same attempt make one task; the
request can't set its own `task_id`. To keep IDs of your own, such as ones a queue you
are moving from already uses, pass `task_id_for`, a function of the key and the
attempt number (1 for the first task) that returns the same ID for the same pair and
a different one for each attempt, for example
`task_id_for=lambda key, attempt: f"{key}:{attempt}"`. Callers queueing the same
attempt still collide on its ID, so the key still holds one task at a time. An ID
another task already uses is refused with `ValueError`.

```python
from cayu.tasks import TaskCreate, create_task_once

queued = await create_task_once(
    task_store,
    TaskCreate(type="digest", input={"slot": slot}, retry_key=f"digest-{slot}"),
    attempts=2,  # one more try if the first fails
)
if queued.created:
    ...
```

### Queue a task unless one is active

`create_task_once` is for one event: once its task completed, the key returns that task
for good. For work that is asked for again and again, such as a "check now" button or a
schedule tick, use `create_task_unless_active`. It returns the key's queued or running
task, or queues one when there is none:

```python
from cayu.tasks import TaskCreate, create_task_unless_active

check = await create_task_unless_active(
    task_store, TaskCreate(type="cost-check"), key="cost-check-now"
)
return {"task_id": check.task.id, "started": check.created}
```

| You want | Use |
| --- | --- |
| One task per event, day or delivery, never a second one after it completed | `create_task_once` with a `retry_key` that names the event |
| At most one unfinished task, and a new one after it ended | `create_task_unless_active` with a `key` that names the work |
| Every request queued, but run one at a time | `create_task` with a `concurrency_key` |

The store decides in the transaction that inserts the task, so callers that race, also
from several processes, get one task. When a task is already active, the call is one read.
`task_store.load_active_task(key)` is that read alone, for a page that shows whether a
check is running.

| The key's task | The key |
| --- | --- |
| `pending`, also when it waits for its `available_at` or a restart put it back | held |
| `claimed` or `running`, whatever its lease says, also when it was asked to cancel and hasn't stopped | held |
| `claimed` or `running` with a lost worker | held until the task is restarted or settled |
| `paused`, `blocked`, `needs_attention` | held until it is resumed and ends, or is cancelled |
| `waiting_dependencies`, `waiting_group` | held |
| `failed`, and its `retry_policy` queued the next attempt | held by that attempt |
| `completed`, `failed`, `cancelled`, `dependency_skipped` | free |
| deleted, which only a finished task can be | free |

- A finished task never becomes active again. Running it again means a new task: one queued
  with this call takes the key, and one queued without the key, such as a replay, runs
  beside the key's task.
- A lost worker's task holds its key because its handler may still be running. A worker with
  recovery turned on, or your own call to `reconcile_abandoned_tasks`, restarts or settles it
  ([when a worker dies](#when-a-worker-dies-mid-task)). While no worker runs at all, nothing
  does, and the key stays held.
- `check.task.status` says what the work waits for: `pending` for a worker or its time,
  `paused`, `blocked` or `needs_attention` for a person, with the reason in `status_reason`.
  Show it beside a "check now" button.
- `created` is about this call. A caller that lost the answer and asks again gets its own task
  with `created=False`, or a second task when the first one has already ended.
- The active task comes back as it is, also when it has another type or input than the
  request, whose input is not used. Compare `check.task.input` when that matters, or put
  what makes the work different in the key, such as `f"scan-{repository}"`.
- The key shares nothing with `retry_key`. The same string in both names two keys, and
  neither call sees the other's task. The request can't set `retry_key`, `event_id`,
  `schedule_policy`, `session_id` or `work_contract`. An `event_id` inside `input` is
  only input here.
- Leave `task_id` unset, or give a new one each time. A `task_id` that was used raises
  `ValueError` once the key is free.
- The key is store-wide, like a retry key, and at most 256 UTF-8 bytes. The store keeps
  one small row per key, so name the work, not each request for it.
- A schedule that calls your code, such as a cron job or a Cloud schedule, can use this call on
  each tick. A [recurring series](task-scheduling.md#recurring-series) doesn't take the key:
  its next occurrence is always queued ahead, so it would hold the key all the time. A call
  with a key therefore doesn't see a scheduled run either. Give the series' task and the
  "now" task one `concurrency_key` to keep them from running together.

To build a key or a digest from JSON, such as a hash of a task's input, encode it
with `canonical_durable_json_bytes(value, "input")` from `cayu.storage` rather
than `json.dumps`. A PostgreSQL store may give a number back in another
spelling or type (`1e18` comes back as an `int`), so a hash of `json.dumps`
output can change after a round trip. The canonical encoding sorts keys and
writes each number by value, so the bytes match before and after.

`concurrency` defaults to one. `max_tasks`, when set, is a total for the whole
call, not a per-slot quota; recovered continuations and contracted-task parking
also count. One handler failing does not cancel its peers. Each active handler
retains its own lease, and one slot runs the shared recovery/reclaim scans.
Setting `stop` stops new claims and lets all active handlers finish. Cancelling
the worker applies the same cancellation-fence and quiescent-settlement rules to
every slot as to one worker; ordinary handlers may continue draining. An
infrastructure exception stops and drains all slots before propagating.
Losing the task store is the exception: once it has answered a claim in this
run, a lost connection or timeout on the worker's own claim-path calls to it
(claim preparation, the claim, expired-claim reclamation, the recovery scan's
task reads) is logged once, retried every `poll_interval_s`, and logged again
when a claim returns, so a database restart or failover doesn't end the worker.
Another store's failure, a task store that never answered, failures in handler
work, and an until-idle run still stop and propagate.

`concurrency` adds sessions to one process, not CPU cores: a process runs the
runtime's own work for all of its sessions on one core, so past a few
concurrent sessions each of them slows down. To run more at once, run more
worker processes (`cayu worker NAME --processes N`, or
`cayu.runtime.supervise_process_workers` from your own code) over a
PostgreSQL store; see [one process is one CPU
core](project-workers.md#one-process-is-one-cpu-core). The worker logs a
warning when its process stays saturated.

To serialize jobs for the same resource across workers, set a durable key when
creating the task:

```python
await task_store.create_task(TaskCreate(
    type="review_pr",
    concurrency_key="acme/app#42",
    input={"repository": "acme/app", "pull_request": 42},
))
```

Concurrency keys share a namespace across the task store. Choose them in trusted
host code; scoped task creation (including `/resources/tasks`) rejects keys
because a caller-chosen tenant prefix cannot authorize access to a shared key.
A keyed task always needs an exact worker or interrupted-continuation claim;
releasing its worker does not authorize direct `app.resume(...)`.


Only one task with that key can hold a live worker lease in the same task store.
Claims skip busy keys, leaving those jobs pending while unrelated keys and
unkeyed jobs run. Completion, failure, settled cancellation, explicit release,
and lease expiry free the key. A cancellation request keeps the key while its
owner drains. A claimed keyed task cannot be paused, blocked, or held for attention
until its handler stops and releases ownership. Interrupted continuations and
verified-work admissions use the same exclusion. A verified continuation that
finds its key busy stays waiting while the worker services unrelated jobs; it
retries after the key is released. Retries and restartable jobs retain their key.
Keyed tasks must start as queue jobs and attach through an exact worker claim.

Keys are case-sensitive public identifiers: 1–256 ASCII characters, starting
with a letter or digit and using only letters, digits, `._:/@#=+-` afterward.
Use namespaced keys when applications share a store. The key appears in task
inspection and dashboard details. This is lease-based mutual exclusion, with no
per-key ordering or rate guarantee. A worker that loses its lease must stop its
work; the key does not fence writes to an external business system.


The loop owns claim → heartbeat → handle → reclaim-expired-leases, and keeps
going if one task's handler raises or returns without terminalizing its task (it
marks that task failed). Pass a `stop: asyncio.Event` for graceful shutdown and
`max_tasks=N` to bound it. `stop` ends claiming; handlers that are already
running finish.

The handler passes the claim snapshot it received. The worker loop privately
serializes later heartbeat generations with session attachment and terminal
mutation, so the handler must not reload or guess a replacement lease while
`run_task_worker(...)` is supervising it. If the handler itself completes or
fails the task, use `complete_managed_task(task_store, task, worker_id, result)`
or `fail_managed_task(task_store, task, worker_id, error)` with the original
claimed `task`; those boundaries present that claim's generation to the store,
so a renewal never fences them and a same-ID successor claim, which carries a
later generation, is never mistaken for the original owner.

The explicit `SESSION_INTERRUPTED` outcome is the exception to terminal handler
completion. The helper verifies that the task is attached and its durable
session state is actually `interrupted`, then uses an exact durable receipt to
clear only the worker identity and lease. Transient and ambiguous publication
failures are retried and reconciled by receipt readback. If those bounded
attempts are exhausted, the task remains `running`, attached, and eligible for
expired-owner handoff recovery instead of being rewritten as failed. It stays
ineligible for fresh-task claim/reclaim while an approval, user-input response,
operator resume, or recovery process continues the session. Returning `None`
preserves the original terminal-or-fail behavior; do not return the handoff
outcome merely to abandon unfinished work.

### When a worker dies mid-task

Reclaiming expired leases returns a task to `pending` only when its handler never
started. A started task can have done part of its work, so Cayu never gives it to
another worker: reclamation fences it as a cancellation request instead. Cancelling
the `run_task_worker(...)` coroutine records the same fence and then waits for the
running handler to finish; it does not interrupt the handler. The worker settles
the fence once the handler returns.

If the process exits before that, the task stays fenced until something
reconciles it. A deploy that replaces the worker while a non-restartable task
runs past the shutdown grace does exactly this. An ordinary (non-retry) task
stays `claimed` with `status_reason == "cancellation_requested"`, and with
`status_payload["error"]["code"] == "task_worker_lease_expired_after_dispatch"`
when reclamation fenced it. No worker claims or reclaims it again. Retry-series
tasks use `retry_cancellation_requested` and require
`TaskStore.reconcile_task_retry_cancellation` with retry-specific evidence; the
helpers below do not settle them.

To retry such an attempt instead of cancelling its series, call
`retry_lost_task_attempt(task_store, task, validator_id=..., validator_version=...,
evidence_id=...)` from `cayu.tasks` once you can vouch that its worker is gone. It
settles the lost attempt as a retryable failure, so the series' own rules decide
whether the next attempt is queued (`settlement.successor`): the lost attempt uses
up an attempt, its time counts toward `max_elapsed_seconds`, and its usage counts
toward the caps. A lost worker never reported what it spent, so pass
`token_count=` and `estimated_cost=` when you know them (for example from the
attempt's session usage). Whatever you leave out counts as everything the series
had left: a series with `max_total_tokens` or `max_estimated_cost` then ends as
`tokens_exhausted` or `cost_exhausted` instead of spending past its cap, and a
series without caps retries. The failed attempt's `error` keeps the fence's code
and adds `usage_known`, true only when both figures were given. An attempt someone
asked to cancel (also after its worker was lost), or whose effect
completed, is never retried, and a graph member can't be retried this way. If
the attempt's event already succeeded through another task with the same event
key, the lost attempt is cancelled instead.

A fenced task looks like a live claim unless you check its lease, so Cayu gives
you ways to tell them apart. Each counts a started task as fenced as soon as its
worker's lease expires, before reclamation has recorded the fence (until then
the task is still `claimed` with no `status_reason`):

- `is_fenced_after_worker_loss(task, now=None)` is true for a task held only by
  a cancellation fence whose worker's lease has expired, or for an ordinary
  claim whose handler started and whose worker's lease has expired. An expired
  claim whose handler never started isn't fenced: reclamation returns it to
  `pending`.
- `TaskQuery(fenced_after_worker_loss=True)` lists only those tasks, and `False`
  leaves them out. An "is a run already queued or running?" check should use
  `TaskQuery(status=TaskStatus.CLAIMED, fenced_after_worker_loss=False)`, or the
  fenced task blocks new work until it is settled.
- Every `run_task_worker` that reclaims expired leases fences such a task and
  logs a warning once for each fenced task in its `query`'s scope, naming the
  task and how to settle it. It does this every `reclaim_every_s` (60 by
  default), also while its handler runs a long task.
- `cayu inspect --fenced-tasks` lists them, and the Cayu Cloud activity contract
  counts them in `task_health`.

Once the application knows the original worker can no longer act and its handler
left nothing half-done, settle the task:

```python
from cayu.tasks import reconcile_abandoned_task_cancellation

await reconcile_abandoned_task_cancellation(
    task_store,
    task.id,
    validator_id="my-service.restart-recovery",
    validator_version="1",
    evidence_id=f"process-exit:{previous_pid}",
)
```

The task becomes `cancelled` with that evidence recorded; create a new task if the
work should run again. `cayu task show TASK_ID` presents the evidence of a task
settled after its worker was lost, whichever way it was settled
([Inspect tasks](project-workers.md#inspect-tasks)). The store refuses while the
original lease is live, but lease expiry does not prove that the handler stopped: a
cancellation-fenced handler may still be draining after expiry. The application must independently establish
quiescence before calling this helper. This helper does not support session-attached
tasks: their session fences the old worker's run instead. Once a session-attached
task's lease expires, a task worker that recovers interrupted handoffs (the default,
`recover_interrupted_handoffs=True`) interrupts its session if it still runs, and
once the session is interrupted it settles a pending cancellation as `cancelled`
(or hands an uncancelled task off for continuation). It never runs the model or a
tool again for it. A session that needs a person to interrupt it (a model call in
flight) or that waits on a subagent isn't settled automatically yet: settle the
session first, then reconcile the task with `TaskStore.reconcile_task_cancellation`.

#### Tasks no worker recovers

A task worker recovers only the session-attached tasks its `query` matches. A
worker without a `query` recovers every one in the store. So workers of several
jobs can share a store: none of them touches or logs another job's tasks. If you
set `recover_interrupted_handoffs=False` on some workers, leave it on for one
worker of each `query`.

A task can be left with no worker to recover it, for example when you stop the
workers of a task type while one of its tasks still runs. It then stays `running`
under the lost worker until you act. No worker logs it. To find such tasks, list
them without a query:

```python
stranded = await app.task_store.list_expired_interrupted_task_handoff_candidates()
```

The time between scans (`interrupted_handoff_recovery_every_s`, 30 seconds by
default) is a delay, not a deadline: a busy worker may take longer. A task that
stays listed has no worker for it, or its session can't be recovered yet: then the
worker that tried logged why, or the session needs a person or waits on a subagent.

`cayu recovery plan --session SESSION_ID`, with the task's `session_id`, shows its
session and the actions it allows, with task ownership `expired`. Name the session:
`--status` selects sessions by their own status, so it misses one that was already
`interrupted` and takes in other jobs' sessions. `cayu recovery execute` repairs
every session in the plan that allows it unless `--decisions` says otherwise, and
needs no worker. A task whose cancellation is pending is in `cayu task fenced`
instead, and needs a worker.

Whoever stops a job's workers picks up its tasks. Run a worker whose `query` matches
the type until its tasks have ended. It also claims the type's pending tasks,
so give it that type's handler. A worker that serves only `sleep_until` wakes doesn't
recover the tasks its wakes continue: those belong to the workers of the task's
own type.

In a deployment with one worker, a task held by another worker id whose lease
expired minutes ago has no live owner, and that is enough evidence. Declare it
and the worker settles such tasks itself:

```python
await run_task_worker(
    app,
    app.task_store,
    handle_task,
    worker_id=f"jobs-{socket.gethostname()}-{os.getpid()}",
    query=TaskQuery(type="domain_job"),
    reconcile_abandoned_after_s=120,
    stop=stop,
)
```

At its reclaim cadence, whether or not its handler is busy, it settles every
fenced task in its `query`'s scope that another worker id holds, once the task
has been fenced for at least 120 seconds since its lease expired, through
`reconcile_abandoned_task_cancellation` with validator
`cayu.task-worker.single-worker`, and logs a warning for each. It leaves tasks
under its own worker id, session-attached tasks and retry series alone. `cayu
worker --reconcile-abandoned-after-seconds 120` sets the same option for a
project worker. Don't set it when several workers or processes claim the same
tasks: a worker whose heartbeat is slow can still be running a task whose lease
expired. The store decides that a lease expired by its own clock, and the
120 seconds count from the stored lease expiry on that same clock, so a worker
whose clock runs ahead of the store's can't shorten the wait, and a worker
started again (for example each `--until-idle` run) keeps counting where the
last one was. A store clock that steps forward does shorten it, as it shortens
the lease itself. A custom store that doesn't report its lease clock
(`supports_lease_clock`) counts from when this worker process first saw
the task fenced. `reconcile_abandoned_tasks(task_store,
live_worker_ids=..., validator_id=..., validator_version=...)` settles every
fenced task held by a worker not in `live_worker_ids` at once, for an
application that knows which workers are live some other way, for example from
its platform's record of stopped containers.

When tasks need different proof, pass `evidence_for`. It gets a copy of each task
that would be settled and returns the evidence for it, or `None` to leave it for a
later call:

```python
from cayu.tasks import AbandonedTaskEvidence, TaskCancellationReconciliationOutcome


async def evidence_for(task):
    build = await builds.status(task.input["build_id"])
    if build.state == "running":
        return None  # Nothing is proven yet.
    return AbandonedTaskEvidence(
        evidence_id=f"build:{build.id}:{build.state}",
        validator_id="my-service.build-status",
        validator_version="1",
        outcome=(
            TaskCancellationReconciliationOutcome.EFFECT_COMPLETED
            if build.state == "succeeded"
            else TaskCancellationReconciliationOutcome.EFFECT_FAILED
        ),
    )


await reconcile_abandoned_tasks(
    app.task_store,
    live_worker_ids=live_worker_ids,
    validator_id="my-service.worker-registry",
    validator_version="1",
    evidence_for=evidence_for,
)
```

An `evidence_id` can't begin with `planned-stop:` or `restart-limit-reached:`, which
Cayu adds itself. The function may be sync or async and is asked at most once per task and call. If it
raises, the error is logged, that task is left and the others go on. It may take its
time: a task that another process settled, restarted or claimed again meanwhile is
skipped. Without a `validator_id` or `validator_version` the evidence is recorded under
the call's own. `outcome` is `quiescent` by default. With `settlement="restart"` only a
`quiescent` task runs again. One whose effect completed or failed is cancelled, with
that outcome recorded.

#### Restarting a restartable task after worker loss

Cancelling throws away whatever the handler finished. A task created with
`TaskCreate(restartable=True)` can run again instead, once the caller vouches
that the old worker is gone, with the same evidence the cancellation takes:

```python
await run_task_worker(
    app,
    app.task_store,
    handle_task,
    worker_id=f"jobs-{socket.gethostname()}-{os.getpid()}",
    query=TaskQuery(type="domain_job"),
    reconcile_abandoned_after_s=120,
    restart_abandoned=True,
    stop=stop,
)
```

`cayu worker --reconcile-abandoned-after-seconds 120 --restart-abandoned` does
the same for a project worker, and `reconcile_abandoned_tasks(...,
settlement="restart")` for an application that knows which workers are live.
`restart_abandoned_task(task_store, task_id, validator_id=...,
validator_version=..., evidence_id=...)` restarts one task, the way
`reconcile_abandoned_task_cancellation` cancels one.

The task goes back to `pending` and keeps its id and input. `restart_count` goes
up by one, `restart_history` gains a `TaskRestartRecord` (when, the previous
worker and lease, the validator and the evidence), and `status_payload["restart"]`
carries the same details, so the next handler can tell it is a restart and decide
what to reuse. Use new session ids on the new attempt, for example ones that
include `restart_count`.
`started_at` is the latest run's start; `first_started_at` keeps when the work first
started, so show `task.first_started_at or task.started_at` for the whole of it.

Restarts after worker loss are capped: two by default, set with
`max_abandoned_restarts=` on the worker, `max_restarts=` on
`reconcile_abandoned_tasks` and `restart_abandoned_task`, or for one task with
`TaskCreate(max_restarts=...)`, which wins. After the last allowed restart, the
next loss cancels the task as before, with evidence id
`restart-limit-reached:<cap>:lease-expired-at:...`, so a handler that crashes
its worker every time doesn't loop forever. Requeues after a quiescent shutdown
(below) don't count toward the cap. A cancellation also holds if the worker was lost and the task has yet to restart.
Use `cancel_scheduled_task` with the current schedule revision for a managed schedule
and `cancel_task` otherwise. Recovery settles the task as cancelled. Tasks that aren't restartable, and session-attached
and retry-series tasks, are settled as they are without the option;
`abandoned_task_settlement(task)` says why.

## What does *not* trigger a run

`EventWatcher` watches Cayu's own event log — it does not receive external
webhooks. To be triggered by an outside system (a GitHub `pull_request` event, a
Stripe hook), your app terminates the HTTP request and enqueues a `Task`, then a
`run_task_worker` loop picks it up. `cayu.webhooks.verify_webhook_signature` and
`webhook_task_id` cover the verify-and-enqueue-idempotently step. The
[PR-reviewer recipe](recipes/pr-reviewer.md) shows that end to end.

`verify_webhook_signature` returns `False` for malformed untrusted header values,
including non-ASCII or invalid hexadecimal signatures. It raises
`WebhookSignatureError` only for invalid verifier configuration or caller inputs,
such as an unsupported algorithm, invalid secret, or non-bytes request body.

### Restartable queue jobs

Set `TaskCreate(restartable=True, ...)` only for an ordinary root queue job that
can safely repeat from its beginning. External writes need application-level
idempotency keys or another way to tolerate repetition. The handler must join
all subprocesses and other work during cancellation; returning while detached
work can still act is not a safe restart boundary.

```python
await app.create_task(TaskCreate(type="index_repository", restartable=True,
                               input={"repository": "example"}))
```

When its worker coroutine is cancelled during shutdown, `run_task_worker`
cancels the handler, keeps renewing its lease while the handler cleans up, and
waits for it to finish before atomically returning the task to `pending`. The
next worker claims the same task ID and input with an incremented
`task.restart_count`. Its previous session remains available for inspection and is durably fenced against resuming;
the next handler must create a fresh session, using the default `RunRequest`
session ID or an ID that includes `restart_count`. Restartable tasks attach only
through an exact worker claim, so an old session cannot start them without one.
A handler that has already completed or failed its task, or put it on hold, isn't
cancelled: the worker waits for the rest of its cleanup. To know, it reads the task once when it
is told to stop. If the store doesn't answer within a heartbeat (a second at
most), it cancels the handler.
`cayu worker` does this for you on SIGTERM and SIGINT, for restartable tasks only: other
handlers keep the whole grace. In a service of your own, connect SIGTERM to cancellation
of the worker coroutine. Setting the worker's `stop` event alone continues to drain
active handlers normally, as a worker that Cayu Cloud keeps past a deploy does.

An operator cancellation always wins over shutdown requeueing. Lost ownership
also prevents a restart. Non-restartable tasks keep their existing cancellation
behavior, and so does a restartable task that the worker is running as the
continuation of an interrupted session: shutdown cancels it rather than
requeueing it. Managed scheduled tasks accept the flag and keep their admitted
occurrence when requeued. Retry series, graph/group members, work contracts, and
pre-attached or child tasks do not accept it. A crash or SIGKILL cannot
prove handler quiescence and does not automatically restart a started job; once
you can vouch that the worker is gone, [restart it after worker
loss](#restarting-a-restartable-task-after-worker-loss).

Custom workers can use `requeue_restartable_task(task_store, task, worker_id)`
after stopping and fully joining the handler themselves. Keep the lease renewed
until that point and pass its current snapshot. This standalone helper neither
cancels work nor treats an expired lease as proof of quiescence.

### Queue a task with the application's own rows

`create_task` commits on the task store's own connection, so it can't join the
application's transaction. When the application writes a row and queues a task
for it, a crash between the two commits loses the task, or leaves a task for a
row that rolled back. Queue the task through an outbox table instead, in the same
transaction as the row, and let a drain create it:

```python
from sqlalchemy import text
from cayu.tasks.outbox import PostgresTaskOutbox, run_task_outbox, task_outbox_row

# The application's migration creates the table:
#   task_outbox_ddl("app.task_outbox", dialect="postgresql")
with session.begin():
    session.add(Invoice(id="inv-1"))
    session.execute(
        text("INSERT INTO app.task_outbox (id, request_json) VALUES (:id, :request_json)"),
        task_outbox_row(TaskCreate(type="review", input={"invoice": "inv-1"})),
    )

# In the worker process, beside the task worker:
await run_task_outbox(app.task_store, PostgresTaskOutbox(dsn, table="app.task_outbox"))
```

`task_outbox_row` gives the request a task id when it has none, and the row's id is
that task id, so the task exists exactly when the application's commit does.
`drain_task_outbox(task_store, outbox)` creates the queued tasks in the order they
were written (a parent queued before its child in one transaction comes first) and
removes each row once its task exists; a drain that stops in between leaves the
row, and the next one finds the task and only removes the row. A row whose request
the store refuses (a missing parent, a spent retry key, JSON that doesn't parse) is
logged, listed in the drain's `refused` and removed, so it can't hold up later rows.
A request carrying runtime invocation provenance can't be queued this way. `run_task_outbox`
drains every `interval_s` seconds (1 by default) until its `stop` event is set.
`SQLiteTaskOutbox(path, table=...)` reads the same table in a SQLite file, and
`TaskOutbox` is the contract for another backend. The table is the application's
(columns `id`, `request_json`, `created_at`, and on PostgreSQL a `position`
sequence that orders the drain); Cayu reads and deletes its rows and never migrates
it.

### Saved step results

A restarted handler starts again from the top. To skip steps that already
finished, save each step's result as it finishes, keyed by the task id and a
step name you choose:

```python
from cayu.tasks import complete_managed_task, task_steps


async def handle_task(app, task, worker_id):
    steps = task_steps(app.task_step_store, task)
    checkout = await steps.run("checkout", lambda: clone(task.input["repository"]))
    proposed = []
    for finding in await steps.run("rank", lambda: rank(checkout)):
        proposed.append(await steps.run(f"propose:{finding['id']}", lambda f=finding: propose(f)))
    await complete_managed_task(app.task_store, task, worker_id, {"proposed": proposed})
```

`steps.run(name, fn)` returns the saved result when the step has one and
otherwise calls `fn` (sync or async), saves what it returns and returns that.
The first saved result for a step wins, so two runs racing on one step agree.
An exception saves nothing, and `steps.forget(name)` deletes one step so the next run
repeats it. `steps.clear()` removes every saved result and claim under that id; do not
call it while a page or another task still reads those steps, or before the task has
completed. `app.delete_task(task_id)` removes a task's steps with it, while steps saved
under an id that isn't a task's id stay until `steps.clear()`.

A result is any JSON value, kept whole with its step and read back whole. Cayu sets no
limit on its size; the database does. SQLite holds 1,000,000,000 bytes in one value unless
its build or the application lowers that, and PostgreSQL just under 1 GiB. A larger result
raises `TaskStepResultTooLarge`, which names the step, the size and whose limit it is, and
saves nothing. Save such a result as a file or an artifact and return its reference. That
also suits a large result that later steps rarely need, because each run reads the whole
result again. Don't change the value before `run` or `save` returns: it is encoded in a
thread. The `data` of a claim is metadata, not a result, and stays within 256 KiB, because
every list of a task's steps shows its claims whole.

An application on the stores of `open_application_stores` has
`app.task_step_store` with no wiring: it is in the task store's database and, on
PostgreSQL, on the shared pool. An application that builds its stores another way
passes `CayuApp(task_step_store=...)`; without one `app.task_step_store` is `None`.

`SQLiteTaskStepStore` and `PostgresTaskStepStore` keep results in their own
table (storage revision 136) and work beside any task store; point them at the
task store's database. `InMemoryTaskStepStore` is for tests. `TaskStepStore` is
the contract for another backend; override its `list_step_sizes` too where the backend
can measure a result without reading it, since the default reads each result a list
shows. Nothing in the worker requires a step store,
and the store does not check task ownership. A saved result does not make a
step's external effect happen only once: the worker can be lost after the
effect and before the save, so a step that writes to another system still needs
an idempotency key there, or a claim.

`cayu task steps TASK_ID` lists a task's saved steps: when each was saved, how large
its result is, and each claim with its token, its data and whether a result followed.
`--step NAME` shows one step's result, and `--field PATH` one value in it. It reads the
same sources as `cayu task show`. `GET /api/task-steps?task_id=ID` returns the list in
pages, without results, and `GET /api/task-steps/result?task_id=ID&step=NAME` one step with
its result; both answer 404 when the app keeps no step store. A list with a step whose name
holds one of the app's secrets is refused with 409. The dashboard's task page has
them under Steps, where a result over 256 KB is offered as a download instead of shown.

### Report progress

A task that works through many units can say how far it got. Keep a progress
store beside the task store and report from the handler:

```python
from cayu.storage.task_progress_sqlite import SQLiteTaskProgressStore

progress = SQLiteTaskProgressStore("app.db")  # the task store's database


async def handle_task(app, task, worker_id):
    cases = task.input["cases"]
    await progress.set_progress(task.id, total=len(cases))
    for case in cases:
        outcome = await review(case)  # such as "approved" or "failed"
        await progress.add_progress(task.id, done=1, counts={outcome: 1})
```

`load_progress(task_id)` returns a `TaskProgress` with `done`, `total` (`None`
until set), `counts` by outcome and `updated_at`, or `None` when nothing was
reported. `add_progress` adds to the stored values in one transaction, so several
handlers can report on one task; `set_progress` replaces the fields it is given.
A `note` beside the counts says what the task is on, in one line:
`set_progress(task.id, note="grading trial 3")` replaces it, and `note=""` clears it.
`delete_progress` removes it. `SQLiteTaskProgressStore` and
`PostgresTaskProgressStore` keep progress in their own table (storage revision 160,
and 173 for the note),
`InMemoryTaskProgressStore` is for tests, and `TaskProgressStore` is the contract
for another backend. Nothing in the worker requires a progress store, and the
store doesn't check who runs the task.

Give the store to the app to read progress everywhere else:
`CayuApp(task_store=..., task_progress_store=progress)`. An app on
`open_application_stores(..., task_progress=True)` has one already, in the same database
and on the same connection pool. Code running inside a
task's handler, a tool its agent calls included, can then report without the
task: `await report_task_progress(app, done=1, counts={"approved": 1})` (from
`cayu.tasks.progress`; `total=` and `note=` are set first) reports for the task whose
handler is running, and raises outside one. `GET /api/tasks/{task_id}/progress`
returns the progress (404 when the task reported none or the app keeps no store),
`cayu task show` prints it (`progress` in `--json`, read from the database's
progress table for `--sqlite` and `--postgres`), and in the Cayu Cloud activity
contract each run names its `task_id` while every page carries `task_progress`, the
current progress of the tasks running now, so a report shows on the next page even
when no run changed (the `task_progress` feature).

### Claiming a step before its effect

When the other system takes no idempotency key (sending a mail, for example),
claim the step before the effect and reconcile the claim if a run is lost
between the effect and the save:

```python
from cayu.tasks import TASK_STEP_NOT_DONE


async def send(claim):
    return {"id": await mail.send(message, client_ref=claim.token)}


async def find_sent(claim):
    sent = await mail.find_by_client_ref(claim.token)
    return TASK_STEP_NOT_DONE if sent is None else {"id": sent.id}


receipt = await steps.act_once("send:invoice-42", send, reconcile=find_sent)
```

`steps.act_once(name, act, reconcile=probe, data=...)` returns the saved result
when the step finished. Otherwise it saves a claim (a unique `token` and the
optional JSON `data`), calls `act(claim)` and saves its result. When a later
run finds the claim without a result, it never calls `act` again on its own: it
calls `probe(claim)`. A JSON value from the probe means the effect happened and
becomes the step's result; `TASK_STEP_NOT_DONE` means it provably did not, so
the claim is released and the step acts again. Without a probe, or when the
probe raises, the claim stays and `act_once` raises `TaskStepUnresolved`
carrying the claim. An exception from `act` also keeps the claim, because the
effect may have happened.

The parts work on their own too: `steps.begin(name, data)` claims and returns a
`TaskStepClaim` whose `acquired` is true only for the call that made it,
`steps.claim(name)` reads it, `steps.reconcile(name, probe)` settles it and
`steps.release(name)` deletes it once you know the effect never happened.
`steps.forget(name)` deletes the result and the claim. A claim is saved as a
step named `cayu:claim:<name>` in the same store, so every `TaskStepStore`
supports it; `steps.saved()` leaves claims out, step names with that prefix
are reserved, and a claimed step's name is at most 501 bytes. The store does not lease claims: the task's own lease keeps one
worker on a task at a time, so return `TASK_STEP_NOT_DONE` only when no earlier
run of the task can still be acting.
