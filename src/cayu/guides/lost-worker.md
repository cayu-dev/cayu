# Writing a task handler that survives a lost worker

A task handler that runs for an hour can lose its worker halfway through: a
deploy replaces the process, the machine runs out of memory, or the process
crashes. Cayu never hands a started task to a second worker, because the first
one may still be acting. Once the lease expires the task is fenced until the
application settles it. This page shows how to let a lost task run again and
how to make the rerun cheap: it should reuse every step that already finished
and repeat only the work that never did.

There are four parts. Each is optional and works on its own:

1. Mark the task restartable, and let the worker requeue it after the old worker
   is confirmed gone.
2. Give each agent session a deterministic id and run it with `run_once`, so a
   finished session returns its stored outcome without a model call.
3. Save the result of each step that isn't a session with `task_steps`.
4. Make external effects safe to repeat, because the worker can be lost after an
   effect and before Cayu records it.

## Restart the task after the worker is lost

Set `restartable=True` on an ordinary root queue job whose handler can start
again from the top:

```python
from cayu.tasks import TaskCreate

await app.create_task(
    TaskCreate(
        type="report_run",
        restartable=True,
        max_restarts=2,
        input={"repository": "example"},
    )
)
```

It may also be scheduled: with `available_at` and a `schedule_policy`, a restart
puts it back in the occurrence it was admitted to, so its misfire and expiry rules
aren't applied again and it runs once more even if its expiry has passed. To retry
a task without a managed schedule after it fails, queue it with
`create_task_once(task_store, TaskCreate(..., retry_key=KEY, restartable=True),
attempts=N)` instead of a `retry_policy`: a restart reruns the same attempt, and a
failure lets the next call queue the next attempt. `create_task_once` doesn't take
a managed schedule (it needs an explicit `task_id`), so retry a failed scheduled
task by creating a new one with its own ID. A retry series (`retry_policy`), a graph, a parent, a work contract or a
session still can't be restartable.

A repeated `create_task_once` call for the same `retry_key` creates nothing while
that key's task is queued, running or completed, and returns the existing task
with `created=False`, also when callers race:

```python
from cayu.tasks import TaskCreate, create_task_once


async def handle_webhook(task_store, event_id, payload):
    queued = await create_task_once(
        task_store,
        TaskCreate(
            type="batch",
            restartable=True,
            retry_key=f"webhook:{event_id}",
            input=payload,
        ),
    )
    if queued.task is None:
        return {"task_id": None, "status": "deleted", "created": False}
    return {
        "task_id": queued.task.id,
        "status": queued.task.status.value,
        "created": queued.created,
        "result": queued.task.result,
    }
```

When the key's task failed, was cancelled or was skipped, a repeat queues another
task while the key has attempts left; once none are left, including with the
default `attempts=1`, it returns that task with `created=False`.

`create_task_once` does not compare inputs. When `queued.created` is false and
`queued.task` is not `None`, compare the payload with `queued.task.input` to
detect a mismatch with the existing task. If retries can create new tasks, store
the original payload or its digest atomically by key and reject mismatches
before calling `create_task_once`.

To delete a finished task's data, call `await app.delete_task(task_id)` (or
`cayu task delete TASK_ID`), then `delete_session` for each session its handler
started. The input, result, saved steps and progress go; the retry key stays used and
admits no further attempt, so a late repeat of the event queues nothing and
`create_task_once` returns `task=None, created=False`. A task that hasn't finished
raises `TaskNotDeletable`: cancel it and let it settle first.

A restartable task is already requeued when its worker is asked to stop: on SIGTERM,
`cayu worker` cancels the handler at once and returns the task to the queue when the
handler's cleanup is done. So let `asyncio.CancelledError` through, and join
subprocesses in a `finally`.

A live worker that loses its lease (because the process was paused past the lease or
renewals couldn't reach the task store) does the same once it has stopped the handler:
it returns a restartable task to `pending` itself (counted toward `max_restarts`, with
validator `cayu.task-worker`, and with no single-worker declaration or
`restart_abandoned=True` needed), while a non-restartable task, one someone asked to
cancel, or one at its cap settles `cancelled`. A lost lease ends `run_task_worker` with
`TaskClaimLost` (also when `concurrency > 1` and every failing slot lost its claim), so
whatever runs the worker has to start it again.

A crash, an OOM kill or a cleanup that runs past the
shutdown grace leaves the task fenced instead. To requeue it, tell the
worker that it is the only worker, so a task held by another worker id whose
lease expired has no live owner:

```python
await run_task_worker(
    app,
    app.task_store,
    handle_task,
    # A fresh id per process: a restarted container can reuse its hostname and pid.
    worker_id=f"jobs-{socket.gethostname()}-{uuid.uuid4().hex[:12]}",
    reconcile_abandoned_after_s=120,
    restart_abandoned=True,
    stop=stop,
)
```

`cayu worker --reconcile-abandoned-after-seconds 120 --restart-abandoned` does
the same for a project worker. Restart is refused without the single-worker
declaration. Don't use this when several workers claim the
same tasks: a slow worker can still be running a task whose lease expired.
When the entrypoint sets these options in code, run it with
`cayu worker NAME --processes 1` or set `NAME = 1` under
`[tool.cayu.worker_processes]`. The task worker refuses single-worker recovery
before accessing the task store if its supervisor reports several processes
or invalid process metadata. Outside Cayu supervision, you remain responsible
for ensuring that no other deployment claims the same tasks.
With several workers, settle fenced tasks yourself once you know which workers
are live, for example from your platform's record of stopped containers:

```python
from cayu.tasks import reconcile_abandoned_tasks

await reconcile_abandoned_tasks(
    task_store,
    live_worker_ids=live_worker_ids,
    validator_id="my-service.worker-registry",
    validator_version="1",
    settlement="restart",
)
```

`reconcile_abandoned_tasks` restarts each restartable fenced task held by a
worker outside `live_worker_ids` and cancels the others as before.
When tasks need different proof, pass `evidence_for=`: a function, sync or async,
that gets each task and returns an `AbandonedTaskEvidence(evidence_id=..., outcome=...)`,
or `None` to leave that task for a later call.
`restart_abandoned_task(task_store, task_id, validator_id=...,
validator_version=..., evidence_id=...)` restarts one task when you have
evidence for that task alone.

On Cayu Cloud the platform's record is already there: Cloud records each worker
instance and how it stopped, and the Agent reads it at `CAYU_WORKER_EXITS_URL`.
`cayu.tasks.cloud_worker_exits` uses it. Give each worker an id that names its
Cloud run with `cloud_worker_id`, and `run_task_worker` does the rest there: on
its fenced-task cadence (`reclaim_every_s`) it reads the record and settles the
fenced tasks of runs Cloud recorded as stopped, restarting restartable ones.
`run_task_worker(settle_cloud_worker_exits=False)` or `cayu worker
--no-cloud-exit-settlement` turns that off. The parts also work on their own,
for example in a worker of your own:

```python
from cayu.tasks.cloud_worker_exits import (
    WorkerExitsUnsupported,
    cloud_worker_id,
    read_cloud_worker_exits,
    reconcile_tasks_of_exited_workers,
)

worker_id = await cloud_worker_id("jobs")  # "jobs" outside Cayu Cloud

try:
    record = await read_cloud_worker_exits()
except WorkerExitsUnsupported:
    record = None  # not on Cayu Cloud, or a Cloud that doesn't record exits
if record is not None:
    await reconcile_tasks_of_exited_workers(app.task_store, record, settlement="restart")
```

`cloud_worker_id` appends a digest of the run: the ECS task ARN read from the
task metadata endpoint, or on Kubernetes a random marker in
`/dev/termination-log`, which the kubelet hands to Cloud only after the
container exited. The first process of a container run writes the marker and the
others reuse it, so every process of that run is matched. Outside Cayu Cloud
(no `CAYU_WORKER_EXITS_URL`) it reads and writes nothing. The Kubernetes marker needs a Cayu Cloud that records worker
run markers; on one that doesn't, no Kubernetes task matches and nothing is
settled. Only tasks whose `worker_id` names a run the record shows `stopped`
are settled, with validator `cayu.cloud.worker-exit` and evidence naming the
stop. A `gone` entry counts when Cloud found the run's whole pod deleted after the
stop it asked for (`ended_by` is `pod_deleted`), which is how a worker that outlasts
its grace in a pause or a deploy usually ends. For that, `cloud_worker_id` also sends
Cloud the run's marker and pod name once, as the worker starts. Any other `gone` entry
counts only with `accept_gone=True`, because an instance that left the platform's view
proves nothing about how it ended. Tasks held by
an id without a run digest are left alone. This works with any number of
workers, since each task is matched to its own worker's run.

### Which path settles a task

Four things can settle a fenced task, and each needs something different:

| Path | What it needs | When |
| --- | --- | --- |
| Cayu Cloud's exit record | A worker id from `cloud_worker_id`, and a record that its run stopped. Any number of workers | On a task worker's cadence, or now with `cayu task fenced --settle` |
| The declared single worker | `reconcile_abandoned_after_s`, with `restart_abandoned=True` to restart | At that worker's first look once the lease has been expired that long |
| Session recovery | A task attached to a session, and a task worker whose `query` matches it and that recovers interrupted sessions (the default) | When the session can be interrupted. The task is cancelled with it; a session that needs a person or waits on a subagent is settled first |
| A person | Knowing that the old worker is gone | `cayu inspect --fenced-tasks` gives the step for each task |

`cayu task fenced` (`--application NAME` for an Agent on Cayu Cloud) says for each task which
path will settle it (`settles_by`), from when for the single worker (`settles_at`), and
whether it will be restarted or cancelled (`settles_as`). A task that says `single_worker`
isn't stuck, so there is no need to cancel it and queue its work again. A worker records its
declaration in the task store when it starts, so the answer is right while no worker runs;
the record settles nothing itself.

A queued dispatch (`TaskStoreDispatcher.run_worker`) can be fenced by a worker that is
still there. When a dispatch fails and the store doesn't say whether its run had started,
running it again could do its work twice, so the worker leaves it claimed. The same happens
when the worker is cancelled just before it stores how the run ended. The worker then logs
a warning with the task's id and the reason, and the paths above settle it once its lease
is over.

Even when Cloud recorded the worker's exit, a local command may have changed an
external system. If its outcome is unknown and blocks recovery, the report says
`person`. Without a cancellation request, reclamation can proceed if a pending
attempt gets a receipt that permits retry. A terminal unknown receipt is immutable.

To cancel, verify the old worker and command can no longer act and check external
effects. If no request exists, call `request_claimed_task_cancellation` with the
observed `worker_id`, `claim_generation` and an explicit reason such as
`error={"code": "operator"}`. Stop if the claim changes. For the same claim, call
`reconcile_abandoned_task_cancellation` with `validator_id`, `validator_version`
and `evidence_id` identifying the check and its evidence.

A restarted task goes back to `pending` with the same id and input,
`restart_count` one higher, a `TaskRestartRecord` (reason `WORKER_LOST`)
appended to `task.restart_history`, and `status_payload["restart"]` naming the
previous worker, the evidence and the previous session id. Restarts after a loss
are capped so a handler that kills its worker every time (an OOM, say) doesn't
loop forever. The cap is `TaskCreate(max_restarts=...)` when the task sets it,
otherwise the caller's `max_restarts` (or
`run_task_worker(max_abandoned_restarts=...)`, `cayu worker
--max-abandoned-restarts`), and 2 by default. After the last allowed restart the
next loss cancels the task with evidence `restart-limit-reached:...`, and its
restart history stays on the cancelled task (`restart_abandoned_task` raises
`TaskRestartLimitReached` instead). A clean shutdown requeue still raises
`restart_count` but doesn't count toward the cap. Neither does a restart whose worker
was asked to stop (a deploy, a pause) and was gone before it could hand the task back:
the worker or Cayu Cloud recorded the stop, and the restart's evidence begins with
`planned-stop:`. A task with `max_restarts=0` isn't restarted after a lost claim at all. Tasks that aren't restartable,
session-attached tasks and retry series keep the cancellation settlement, and a
task someone asked to cancel is never restarted.
You can still cancel a restartable task after its worker was lost and before it restarts.
Use `cancel_scheduled_task` with the current revision for a managed schedule and
`cancel_task` otherwise. The task stays held with `status_reason="cancellation_requested"`
until recovery settles it as cancelled.
`cayu.tasks.abandoned.abandoned_task_settlement(task)` says why a task can't be
restarted.

The handler can tell a restart from a first run by `task.restart_count`. It
doesn't have to: with the next two parts, a rerun from the top skips the work
that finished.

A restart clears `task.started_at`, and the next attempt sets its own. To show when
the whole run began, read `task.first_started_at or task.started_at`.

## Queue a task with your own rows

`app.create_task` and `create_task_once` commit on the task store's own
connection, so they cannot join your database transaction. When handling an
event means writing rows of your own (an event id, a job row or items) and
queueing a task for them, a crash between the two commits either loses the task
or leaves a task for rows that rolled back.

Queue the task through an outbox table in your database instead. Create the
table with `task_outbox_ddl`, write `task_outbox_row(TaskCreate(...))` in the
same transaction as your rows, and run `run_task_outbox` beside the worker to
drain queued rows into `app.task_store`:

```python
import asyncio
import contextlib
import sqlite3
from pathlib import Path

from cayu.tasks import TaskCreate, run_task_worker
from cayu.tasks.outbox import (
    SQLiteTaskOutbox,
    run_task_outbox,
    task_outbox_ddl,
    task_outbox_row,
)


def init_db(path: Path) -> None:
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS invoices (id TEXT PRIMARY KEY)")
        conn.execute(task_outbox_ddl("task_outbox", dialect="sqlite"))


def record_invoice(conn: sqlite3.Connection, invoice_id: str) -> str:
    row = task_outbox_row(
        TaskCreate(type="review", restartable=True, input={"invoice": invoice_id})
    )
    conn.execute("INSERT INTO invoices (id) VALUES (?)", (invoice_id,))
    conn.execute(
        "INSERT INTO task_outbox (id, request_json) VALUES (:id, :request_json)",
        row,
    )
    return row["id"]


def admit_invoice(path: Path, invoice_id: str) -> str:
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        return record_invoice(conn, invoice_id)


async def run_worker_with_outbox(
    app,
    path: Path,
    handle_task,
    *,
    worker_id: str,
    stop: asyncio.Event | None = None,
) -> None:
    async with asyncio.TaskGroup() as group:
        group.create_task(run_task_outbox(app.task_store, SQLiteTaskOutbox(path), stop=stop))
        group.create_task(
            run_task_worker(app, app.task_store, handle_task, worker_id=worker_id, stop=stop)
        )
```

`task_outbox_row` assigns a `task_id` when the request has none and uses it as
the outbox row's `id`. Your transaction commits the request and your rows
together. `run_task_outbox` drains committed requests in write order. If it
stops after creating a task but before removing the row, the next drain skips
creation as long as the task still exists. If the store refuses a request
(for example, because its parent is missing), the drain logs the refusal and
removes the row without creating a task. Call
`await drain_task_outbox(app.task_store, outbox)` to run one pass on demand.

For PostgreSQL, create the table with
`task_outbox_ddl("app.task_outbox", dialect="postgresql")` and pass
`PostgresTaskOutbox(dsn, table="app.task_outbox")` to `run_task_outbox`.
For an unqualified `"task_outbox"` table, use `PostgresTaskOutbox(dsn)`.
Implement `TaskOutbox` for another database. See
`cayu guide docs/triggering-runs#queue-a-task-with-the-applications-own-rows`.

## Hand the task over on a deploy

On Cayu Cloud a worker run with `--until-idle` finishes on the release it started from,
so a fix you deploy waits for its long task to end. To have a deploy stop the run and the
new release's worker carry on, declare it in `cayu-cloud.toml`:

```toml
[worker]
command = "cayu worker jobs --until-idle"
until_idle = true
stop_grace_seconds = 60 # optional: how long a handler's cleanup may take
```

Once the new release serves, Cloud sends the run SIGTERM and starts the new release's
worker right after it is gone. Only declare it when every task the worker holds can take
that: created `restartable=True`, each step saved as it finishes, and every outside
effect safe to repeat or claimed with `act_once` (below). The new release must also read
what the old one saved, so give a step a new name when its result changes shape.
`cayu check --deploy` warns about declared task types that aren't restartable, and the
deploy doesn't wait for the tasks it hands over.

## Reuse finished sessions with `run_once`

Name each session after the piece of work it does, so a rerun computes the same
id, and run it with `run_once`:

```python
from cayu import Message, RunRequest
from cayu.context import StructuredOutputSpec
from cayu.sessions import run_once

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["confirmed", "rejected"]},
        "quote": {"type": "string", "minLength": 1},
    },
    "required": ["verdict", "quote"],
    "additionalProperties": False,
}


def quote_in_source(output, context):
    if output["quote"] not in context.argument["source"]:
        return "Quote must appear verbatim in the source."
    return None


def register_judge_check(app):
    app.register_structured_output_check("quote_in_source", quote_in_source, with_context=True)


async def judge_finding(app, task, finding_id, source):
    request = RunRequest(
        agent_name="judge",
        session_id=f"{task.id}-{finding_id}-judge",
        messages=[Message.text("user", f"Judge finding {finding_id} against:\n{source}")],
        structured_output=StructuredOutputSpec(
            name="verdict",
            json_schema=VERDICT_SCHEMA,
            check="quote_in_source",
            check_argument={"source": source},
        ),
    )
    outcome = await run_once(app, request, attempts=3)  # A finished one: no model call.
    if not outcome.ok:
        # The last attempt failed, or this one waits for a person: see outcome.interruption.
        raise RuntimeError(f"{outcome.session_id} ended {outcome.status}: {outcome.error}")
    return outcome
```

The registered check enforces rules a JSON Schema can't express, such as a quote
that must occur verbatim in the source passed through `check_argument`. Checks
require the default `tool` strategy and must be registered in every process that
runs, resumes or recovers the session; see
`cayu guide structured-output#add-a-check-a-schema-cant-express`.

When no session has that id, `run_once` runs it. When a finished session has it,
`run_once` returns that session's `RunOutcome` from the store (status, final
text, structured output, usage and error) and calls no model. It raises
`RunOnceMismatch` if the stored session used another agent or structured-output
spec, and `RunOnceSessionNotFinished` if the session is still pending or
running.

`attempts` is how many sessions the work may use in all, over every call; the
default is one, whose failed or interrupted outcome is returned for good. With
more, you get the first attempt that completed, or the last one that didn't.
The first attempt has the id you gave, the next ones `ID~attempt-2`,
`ID~attempt-3` and so on (`run_once_attempt_id(ID, 2)`), and
`outcome.session_id` says which one answered. What happens to an earlier attempt:

- It ended by itself and received nothing but this request: its run failed, or was
  interrupted by a limit, a cancelled task or a worker's shutdown. It is closed for good,
  and the next one starts. You can read or fork it, not resume it.
- A budget or missing model price refused it before any model call
  (`outcome.limit_reached == "estimated_cost"` with no `model.started` event): if this
  call ran that attempt, it is returned and no further attempt starts in this call, so a
  refusal uses at most one attempt per call. A later call finds it, closes it and starts
  the next one. A budget reached after a model call still starts the next attempt in the
  same call.
- Its worker is gone: Cayu has proof when the worker's lease on the session has
  lapsed or its process has died. `run_once` settles that session, so the old
  worker can't write to it any more. If the lost worker had already stored its
  final answer (plain text, validated structured output, or a completing tool
  result) and no loop policies, queued messages, stop request, or workspace
  copy-back stand in the way, settling finishes that attempt as completed and
  returns its answer without another model call; otherwise `run_once` starts the
  next attempt. If it had completed just before, its answer is returned instead.
- It is still running, nothing proves that its worker is gone, or another process is
  settling it at that moment (`cayu worker` does so when it starts):
  `RunOnceSessionNotFinished`, and no other attempt starts. Ask again later: a
  lease lapses a minute after the worker's last heartbeat by default
  (`SessionExecutionConfig`).
- It waits for an approval, an answer, a child session or a wake, or a person must
  say what came of an external call or a background model request it was making: it is
  returned, not replaced. Continue it under `outcome.session_id` (`cayu guide long-running`).
- Someone resumed it, sent it a message, decided something for it, stopped, closed or
  abandoned it: it is returned, and no other starts, also when its worker died before it
  could stop. Resume a stopped one, or use a new id, to do the work after all.
- A task or a subagent of it hasn't finished, or a subagent didn't complete: it is returned.
- It was rolled over (`cayu guide long-running`): it is returned, and the work goes on in the
  successor. A session that another attempt followed can't be rolled over.
- An environment factory made a sandbox for it and nothing records that the sandbox was
  removed: it is returned, not tried again, because the sandbox could be left behind. A
  run whose files can't be copied back keeps its Docker container, for example. Cayu has no such
  record for a sandbox that several sessions share, a brokered one, or one from a factory
  without recoverable allocation, so those attempts are always returned, also when that
  factory failed: it may have made one first. A factory that implements `allocation_scope`
  and `create_recoverable`, as the Docker coding factory does, gets the record, and then
  the work is tried again once the sandbox is gone. Resume an attempt to go on
  in that sandbox. To start over, use a new id, and close an interrupted one with
  `close_session` first.
- Its files are not copied back yet: it is returned. Resume it, or close it and use a new id.
- It ended in any other way: it is returned.

A dispatch that still waits in the queue when its session is replaced fails with
`SessionClosedConflict`, which names the session where the work goes on. An application
event (`custom.…`) on the session counts as something it received, so such an attempt is
returned.

A new id is a new piece of work with attempts of its own. Before using one, check what the
old session did outside.

Delete the attempts of a piece of work together. The last one that left a trace answers,
whatever happened to those before it and also when you lowered `attempts` since. When it
was deleted with `app.delete_session(...)`, `run_once` raises `RunOnceSessionDeleted`.
Retention leaves no trace: with all gone the work is new, and when only the newest is gone
it runs again.

Each attempt is a session of its own for limits too. `limits` start again with every
attempt, and so does a budget keyed by the session's own causal id. To cap the work as a
whole, set `causal_budget_id` on the request and budget that id. Give the budget a
`reservation`: a model request that was cut off is then charged at its reserved amount,
while a budget without one counts only requests that reported their usage.

A new attempt starts from the beginning, so its tools can repeat an effect of the
last one ([below](#make-external-effects-safe-to-repeat)). Messages are not
compared: give each distinct piece of work its own id. Don't reuse the task's
`restart_count` in these ids, or a restart would rerun every session.

For an agent that uses the model provider's hosted web search, the transcript of
`outcome.session_id` keeps the search calls, sources and citations too, so a
rerun reads them back without searching again; see
`cayu guide providers#search-the-web-with-the-providers-own-tool`.

### Read the answer again later

`run_once` returns a finished session's outcome, but it needs the original
request and starts a session when none exists, which a report or count must not
do. Keep `outcome.session_id` when the judge finishes (with `attempts` it may
not be the id you gave), then read the validated output back from the session
store:

```python
from collections import Counter

from cayu.sessions import RunOutcome


async def stored_verdict(app, session_id):
    outcome = RunOutcome.from_events(await app.session_store.load_events(session_id))
    if not outcome.ok or outcome.structured_output is None:
        return None  # Not completed, or its latest turn gave no validated output.
    return outcome.structured_output.output


async def count_verdicts(app, session_ids):
    counts = Counter()
    for session_id in session_ids:
        verdict = await stored_verdict(app, session_id)
        if verdict is not None:
            counts[verdict["verdict"]] += 1
    return dict(counts)
```

This calls no model and starts nothing. A session that is running, paused,
failed or stopped gives `None` through `outcome.ok` (an output can be validated
before a session completes, so check `outcome.ok` rather than reading
`structured_output` alone). A session that was resumed gives the output of its
latest turn, or `None` when that turn validated none. `load_events` raises
`KeyError` for a deleted session, and one whose events were pruned gives `None`,
so the answer lasts as long as the session and its events.

## Save other steps with `task_steps`

Not every step is a session: a git checkout, a file written to a volume, a
proposal filed with another service. Save their results in a step store keyed
by the task id and a step name:

```python
from cayu.tasks import task_steps


async def handle_task(app, task, worker_id):
    steps = task_steps(app.task_step_store, task)
    checkout = await steps.run("checkout", lambda: clone(task.input["repository"]))
    findings = await steps.run("rank", lambda: rank(checkout))
    ...
```

`steps.run(name, fn)` returns the saved result when the step has one, and
otherwise calls `fn` (sync or async), saves what it returns and returns it. The
first saved result for a step wins. A result is any JSON value the database can hold
in one piece (about 1 GB on SQLite and PostgreSQL), read back whole; a larger one raises
`TaskStepResultTooLarge` and saves nothing. Return a reference such as an artifact id
for one that large, or for a big one that later steps rarely need.
A generated project has `app.task_step_store` with no wiring:
`open_application_stores(...)` builds it in the task store's database (on
PostgreSQL's shared pool, so it adds no connections), and a `CayuApp` built on
those stores uses it. An app that builds its stores another way passes
`CayuApp(task_step_store=...)` with a `SQLiteTaskStepStore` or
`PostgresTaskStepStore` on that database;
`InMemoryTaskStepStore` is for tests. `cayu task steps TASK_ID` lists what a task
saved, and `--step NAME` shows one result. `steps.forget(name)` makes the next run
repeat one step. `steps.clear()` removes every saved result and claim under that id.
Do not call it while a page or another task still reads those steps (or while the
task is still running, so a loss during cleanup doesn't throw away progress a
restart would reuse): clearing steps shared across tasks also lets a later task
act again. `app.delete_task(task_id)` removes a task's steps with it; steps saved
under an id that isn't a task's id stay until `steps.clear()`.

Save a step's result as soon as the step finishes, not at the end of the
handler. A handler that keeps results in memory until it returns loses all of
them with its worker.

## Make external effects safe to repeat

A saved step or a finished session proves that the step finished. It can't
prove that a step which was running when the worker died did nothing: the
worker can be lost after the effect and before the save. So any step that
changes another system has to tolerate running twice:

- Pass a stable idempotency key to the other system, built from the task id and
  the step name (`f"{task.id}:propose:{finding_id}"`), not from the attempt.
- Or check first: look up the commit, pull request or ticket you would create
  and reuse it if it exists.
- Inside agent sessions, declare tool effects and use
  `ToolContext.idempotency_key`; Cayu's effect settlement decides whether an
  interrupted tool call in that session may run again. The key includes the
  session id, so it doesn't deduplicate a new attempt under a new session id.
  A tool that changes another system also needs a key scoped to the task and
  operation, or a lookup that finds the earlier result, before another attempt
  repeats it. See `cayu guide tool-effects` and `cayu guide durable-operations`.

## Claim an effect with `act_once`

`steps.run` saves a result after the step returns, so a worker lost between the
effect and the save runs the effect again. When the other system takes no
idempotency key, claim the step before acting with `steps.act_once`:

```python
from cayu.tasks import TASK_STEP_NOT_DONE


async def send_invoice(steps, mail, invoice_id, message):
    async def send(claim):
        return {"id": await mail.send(message, client_ref=claim.token)}

    async def find_sent(claim):
        sent = await mail.find_by_client_ref(claim.token)
        return TASK_STEP_NOT_DONE if sent is None else {"id": sent.id}

    return await steps.act_once(f"send:{invoice_id}", send, reconcile=find_sent)
```

`steps.act_once(name, act, reconcile=probe, data=...)` returns the saved result
when the step finished. Otherwise it saves a claim with a unique `token` (and
the optional JSON `data`), calls `act(claim)` and saves what it returns. A rerun
that finds the claim without a result never calls `act` on its own: it calls
`probe(claim)`. A JSON value means the effect happened and becomes the step's
result; `TASK_STEP_NOT_DONE` means it provably did not, so the claim is released
and the step acts again. Without a probe, or when the probe raises, `act_once`
raises `TaskStepUnresolved` carrying the claim, for a person to settle. Hand
`claim.token` to the other system wherever it keeps a client reference, so the
probe can find the effect. Return `TASK_STEP_NOT_DONE` only when no earlier run
of the task can still be acting; the task's lease keeps one worker on it.

Choose by the step: `run_once` for an agent session, `app.run_tool_call_once` for
one of the agent's tools (below), `steps.run` for work that is safe to repeat or
carries its own idempotency key, and `steps.act_once` for an effect that is
neither. The claim and the result are kept in the step store,
which is the record of whether the effect happened. Do not keep a "sending" or
"sent" row of your own beside it. See
`cayu guide docs/triggering-runs#claiming-a-step-before-its-effect`.

## Send something once from a worker

When the effect is one of your agent's tools, such as an email a person approved or a
reply your code wrote, don't call the tool's `run` yourself. Nothing records that call,
so you end up keeping a "sent" column that a crash leaves wrong. Name the call and let
Cayu run it, without a model turn:

```python
from collections.abc import Awaitable, Callable
from typing import Any

from cayu import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.approvals import ToolCallProposalStatus
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.tools import ToolPolicy, ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult


class SendQuestion(Tool):
    spec = ToolSpec(
        name="send_question",
        description="Send a question by email.",
        input_schema={
            "type": "object",
            "properties": {"to": {"type": "string"}, "body": {"type": "string"}},
            "required": ["to", "body"],
            "additionalProperties": False,
        },
        effect=ToolEffect.IDEMPOTENT,
        max_terminal_payload_bytes=64 * 1024,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="send-question", behavior_version="1", implementation_version="1"
        ),
    )

    def __init__(self, mail: Any) -> None:
        super().__init__()
        self.mail = mail

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        message_id = await self.mail.send(
            to=args["to"],
            body=args["body"],
            idempotency_key=ctx.idempotency_key,
        )
        return ToolResult(
            content=f"Sent message {message_id}.",
            structured={"message_id": message_id},
        )


class ApprovedRecipientPolicy(ToolPolicy):
    def __init__(self, approved_address: Callable[[str], Awaitable[str | None]]) -> None:
        self.approved_address = approved_address

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="approved-recipient", behavior_version="1", implementation_version="1"
        )

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name != "send_question":
            return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL)
        if request.session.id.startswith("question-"):
            item_id = request.session.id.removeprefix("question-")
            approved = await self.approved_address(item_id) if item_id else None
            if isinstance(approved, str) and approved and request.arguments.get("to") == approved:
                return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            reason="Recipient is not pre-approved for this item.",
        )


async def send_question(app, item):
    sent = await app.run_tool_call_once(
        "reviewer",
        "send_question",
        {"to": item["to"], "body": item["body"]},
        session_id=f"question-{item['id']}",  # Names the effect, not the attempt.
    )
    if sent.status is ToolCallProposalStatus.COMPLETED:
        return sent.result.structured["message_id"]
    return None  # sent.status and sent.reason say why it wasn't sent, or who it waits for.
```

Register `SendQuestion(mail)` and `ApprovedRecipientPolicy(approved_address)` on the
`reviewer` agent. The tool's `run` must make the outside request itself and return the
provider's receipt in `structured`: a queued draft is not a receipt, because the call then
completes as soon as the row is written and leaves the application tracking delivery on
its own. Both the tool and the policy declare `execution_profile_identity`, since another
process finishes the call after a crash.

`ApprovedRecipientPolicy` reads the item from `request.session.id` (the
`question-<item id>` that calling code chose) and never from the call's arguments, which
a model may have written. Any session with another kind of id, such as a model's own, has
no approved address and always asks a person. When the whole call, arguments included, is
known in advance and runs under a task, use `PreauthorizedToolCallPolicy` instead
(`cayu guide docs/tool-authorization-grants#preauthorizing-one-exact-call`).

Call it again after any restart. When the call finished, you get its stored result and
nothing runs. When its worker died partway, this one finishes it: a `NONE` or
`IDEMPOTENT` tool runs once more with the same `ctx.idempotency_key`, so pass that key to
the other system. The status tells the rest:

- `pending_approval`: the agent's tool policy wants a person. The call waits in the Inbox
  and runs when it is approved; ask again later for its result.
- `unsettled`: the worker died in the tool, so it may have acted. An `EXTERNAL` tool is
  never sent again. If it has a reconciler, `app.reconcile_tool_effect(...)` looks the
  effect up and settles the call (`cayu guide tool-effects#register-a-reconciler`); then
  ask again. By default, a call that a person approved isn't sent again either, whatever
  its effect: look the effect up and record it with `app.recover_tool_approval(...)`.
  When the tool policy opted in with `replay_after_worker_loss=True` (for example on
  `AlwaysRequireApprovalToolPolicy`) for an `IDEMPOTENT` tool, a takeover replays the
  approved call once with the approved arguments and its original `ctx.idempotency_key`
  if the approval still holds and current policy doesn't deny it; a crash during that
  replay, an expired approval, a changed execution profile or an `EXTERNAL` tool still
  reads `unsettled`.
- `failed`, `blocked` or `denied`: final for this id. A failure can come after the effect,
  so check before you try under a new id, which also has a new idempotency key.

`SessionExecutionInProgress` means that another process has the call now. Let the task's
next run ask again. An id stands for one call: asking with other arguments raises
`RunOnceMismatch`. Your tables need only the id, or whatever it is built from.

The session is the only record, so keep it as long as you may ask again. After
`app.delete_session(...)` the same id raises `RunOnceSessionDeleted`, here and in
`run_once`. After session retention with `mode="delete"` nothing is left to say that the
call was made, and it is made again.

## From a webhook to a posted result

When an incoming webhook carries a job with several items, admit the event once
and queue one restartable task for the whole job instead of queueing each item
from the HTTP handler. Write the event's id (a primary key), the job row, its
item rows and one outbox row in the same transaction, with `restartable=True`
and a deterministic `task_id` from `cayu.webhooks.webhook_task_id(provider, event_id)`.
A repeated delivery hits the event primary key and changes nothing.
`create_task_once` isn't used here: it creates the task on the store's own
connection, so it cannot join your transaction, and it refuses a request that
names its `task_id`.

```python
import asyncio
import contextlib
import hashlib
import sqlite3
from pathlib import Path
from typing import Any

from cayu import Message, RunRequest
from cayu.sessions import run_once
from cayu.tasks import (
    TaskCreate,
    TaskQuery,
    complete_managed_task,
    current_task_cancellation,
    run_task_worker,
    task_steps,
)
from cayu.tasks.outbox import (
    SQLiteTaskOutbox,
    run_task_outbox,
    task_outbox_ddl,
    task_outbox_row,
)
from cayu.webhooks import webhook_task_id


def init_job_db(path: Path) -> None:
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS webhook_events ("
            "provider TEXT NOT NULL, event_id TEXT NOT NULL, task_id TEXT NOT NULL, "
            "PRIMARY KEY (provider, event_id))"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, task_id TEXT NOT NULL UNIQUE)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS job_items ("
            "job_id TEXT NOT NULL, item_id TEXT NOT NULL, position INTEGER NOT NULL, "
            "payload TEXT NOT NULL, PRIMARY KEY (job_id, item_id))"
        )
        conn.execute(task_outbox_ddl("task_outbox", dialect="sqlite"))


def admit_webhook_job(
    path: Path,
    provider: str,
    event_id: str,
    job_id: str,
    items: list[tuple[str, str]],
) -> tuple[str, bool]:
    task_id = webhook_task_id(provider, event_id)
    outbox = task_outbox_row(
        TaskCreate(
            task_id=task_id,
            type="webhook-job",
            restartable=True,
            input={"job_id": job_id},
        )
    )
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO webhook_events (provider, event_id, task_id) VALUES (?, ?, ?) "
            "ON CONFLICT (provider, event_id) DO NOTHING",
            (provider, event_id, task_id),
        )
        if cursor.rowcount == 0:
            return task_id, False
        conn.execute("INSERT INTO jobs (id, task_id) VALUES (?, ?)", (job_id, task_id))
        conn.executemany(
            "INSERT INTO job_items (job_id, item_id, position, payload) VALUES (?, ?, ?, ?)",
            [(job_id, item_id, pos, payload) for pos, (item_id, payload) in enumerate(items)],
        )
        conn.execute(
            "INSERT INTO task_outbox (id, request_json) VALUES (:id, :request_json)",
            outbox,
        )
    return task_id, True


def _load_job_items(path: Path, job_id: str) -> list[tuple[str, str]]:
    with contextlib.closing(sqlite3.connect(path)) as conn:
        return conn.execute(
            "SELECT item_id, payload FROM job_items WHERE job_id = ? ORDER BY position",
            (job_id,),
        ).fetchall()


def _item_key(task_id: str, item_id: str) -> str:
    raw = f"{len(task_id)}:{task_id}:{item_id}".encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def make_job_handler(path: Path, post_result):
    async def handle_job(app, task, worker_id) -> None:
        steps = task_steps(app.task_step_store, task)
        cancel = current_task_cancellation()
        posted: dict[str, Any] = {}
        items = await asyncio.to_thread(_load_job_items, path, task.input["job_id"])
        for item_id, payload in items:
            if cancel is not None and cancel.requested:
                return
            key = _item_key(task.id, item_id)
            outcome = await run_once(
                app,
                RunRequest(
                    agent_name="reviewer",
                    session_id=f"review-{key}",
                    messages=[Message.text("user", payload)],
                ),
                attempts=3,
            )
            if cancel is not None and cancel.requested:
                return
            if not outcome.ok:
                raise RuntimeError(f"Item {item_id} ended {outcome.status}: {outcome.error}")
            posted[item_id] = await steps.run(
                f"post:{key}",
                lambda item_id=item_id, text=outcome.final_text, key=key: post_result(
                    item_id, text, idempotency_key=f"post-{key}"
                ),
            )
        if cancel is not None and cancel.requested:
            return
        await complete_managed_task(app.task_store, task, worker_id, {"posted": posted})
        await steps.clear()

    return handle_job


async def run_job_worker(
    app,
    path: Path,
    post_result,
    *,
    worker_id: str,
    reconcile_abandoned_after_s: float = 120,
    execution_grace_s: float = 30,
    stop: asyncio.Event | None = None,
    **worker_options: Any,
) -> None:
    outbox_stop = asyncio.Event()
    async with asyncio.TaskGroup() as group:
        group.create_task(run_task_outbox(app.task_store, SQLiteTaskOutbox(path), stop=outbox_stop))
        try:
            await run_task_worker(
                app,
                app.task_store,
                make_job_handler(path, post_result),
                worker_id=worker_id,
                query=TaskQuery(type="webhook-job"),
                reconcile_abandoned_after_s=reconcile_abandoned_after_s,
                restart_abandoned=True,
                execution_grace_s=execution_grace_s,
                stop=stop,
                **worker_options,
            )
        finally:
            outbox_stop.set()
```

For each item, the handler derives a collision-free key from `task.id` and the
item id, runs the agent with `run_once` under that session id, and posts the
result inside `steps.run(...)` with an idempotency key built from the same
pair. If the worker is lost after the receiver accepted a post and before the
step was saved, the restarted worker reuses the finished session from
`run_once` without calling the model again and sends the same idempotency key
so the receiver deduplicates the write.

Before each item, the handler reads `current_task_cancellation().requested` and
returns when it is true, so no new item starts. A post already under way is
awaited; the worker gives it `execution_grace_s` before it cancels the handler,
then settles the task as cancelled.
To cancel a whole job while replies and deliveries are still arriving, see
`cayu guide long-running#cancel-a-whole-job`.

Cayu owns the task, the saved steps and the agent sessions; the application
keeps only the event ids, the jobs and their items. When an item needs to wait
for a person's reply instead of posting at once, see
`cayu guide long-running#waiting-for-an-outside-reply`.

## Putting it together

```python
async def handle_task(app, task, worker_id):
    steps = task_steps(app.task_step_store, task)
    checkout = await steps.run("checkout", lambda: clone(task.input["repository"]))
    findings = await steps.run("rank", lambda: rank(checkout))
    proposed = []
    for finding in findings:
        outcome = await judge_finding(
            app, task, finding["id"], finding["source"]
        )  # completed, via run_once
        if outcome.structured_output.output["verdict"] == "confirmed":
            key = f"{task.id}:propose:{finding['id']}"
            proposed.append(
                await steps.run(
                    f"propose:{finding['id']}",
                    lambda: propose(finding, idempotency_key=key),
                )
            )
    await complete_managed_task(app.task_store, task, worker_id, {"proposed": proposed})
```

The task is created with `restartable=True` and the worker runs with
`restart_abandoned=True`. If the worker dies after three verifications, the
next worker claims the same task, the checkout and ranking come back from the
step store, the three finished verifications come back from the session store,
and only the rest calls the model.

Test it the way it will fail: `cayu guide restart-tests` shows how to stop an
application and rebuild it on the same stores.
