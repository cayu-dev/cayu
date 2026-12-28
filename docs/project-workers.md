# Project worker processes

`cayu worker` boots the application factory declared in the nearest Cayu
project. The command follows the
[application construction contract](../src/cayu/guides/application-anatomy.md):
one synchronous, zero-argument factory call creates one process-scoped
`CayuApp`. Durable stores coordinate separate processes.

## Run a named worker

Projects can configure several worker entrypoints without changing the default
application factory:

```toml
[tool.cayu]
factory = "app:build_app"

[tool.cayu.workers]
dispatch = "workers:run_dispatch"
fresh = "workers:run_fresh_tasks"
```

Run exactly one:

```bash
cayu worker dispatch
cayu worker fresh --shutdown-grace-seconds 45
```

A worker whose stores are PostgreSQL needs the `postgres` extra, and serving the
same application with `cayu serve` (its webhooks, the dashboard, Cayu Cloud's
schedule route) needs the `server` extra too: `pip install "cayu[postgres,server]"`,
or `uv sync --extra postgres --extra server` in a Cayu checkout. The in-memory and
SQLite stores need neither. `cayu serve` also starts only with `--dev` (an
unauthenticated server on a loopback address, for local development) or an auth
target (`--auth MODULE:ATTRIBUTE`, or `[tool.cayu.serve].auth`).

Every target has one contract: an `async def` callable with two required
positional parameters, `(app, stop)`. `app` is the freshly constructed
`CayuApp`; `stop` is an `asyncio.Event` set by SIGINT or SIGTERM. Invalid
signatures and synchronous targets fail before application construction or a
long-running loop begins. An entrypoint may also set the event when it decides
to finish its own coordination; normal completion without a process signal
still exits `0`.

Entrypoints choose the worker shape and remain thin. A
`TaskStoreDispatcher.run_worker` entrypoint resumes existing sessions through
the configured dispatcher:

```python
import os
import socket

from cayu import CayuApp
from cayu.tasks import TaskStoreDispatcher


def worker_id(role: str) -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{role}"


async def run_dispatch(app: CayuApp, stop) -> None:
    if not isinstance(app.dispatcher, TaskStoreDispatcher):
        raise RuntimeError(
            "dispatch worker requires app.dispatcher to be a TaskStoreDispatcher"
        )
    await app.dispatcher.run_worker(
        app,
        worker_id=worker_id("dispatch"),
        stop=stop,
    )
```

A fresh-task worker calls the complementary public loop. Its handler owns the
domain-specific `RunRequest` and terminal task behavior:

```python
from cayu import CayuApp
from cayu.tasks import Task, TaskQuery, complete_managed_task, run_task_worker


async def handle_task(app: CayuApp, task: Task, claimed_by: str) -> None:
    # Consume app.run(RunRequest(task_id=task.id,
    #                            task_worker_id=claimed_by,
    #                            task_lease_expires_at=task.lease_expires_at,
    #                            ...)) here.
    # If this handler owns terminalization instead of app.run(), use the
    # managed boundary so heartbeat renewal cannot race a stale lease snapshot:
    # await complete_managed_task(app.task_store, task, claimed_by, {"ok": True})
    ...


async def run_fresh_tasks(app: CayuApp, stop) -> None:
    if app.task_store is None:
        raise RuntimeError("fresh worker requires app.task_store")
    await run_task_worker(
        app,
        app.task_store,
        handle_task,
        worker_id=worker_id("fresh"),
        query=TaskQuery(type="domain_job"),
        # How many tasks run at once in this process; the default is one.
        concurrency=4,
        # Bounds each handler call; a hung or endlessly retrying job fails.
        execution_timeout_s=3600,
        stop=stop,
    )
```

`app.task_store` and `app.knowledge_store` are read-only properties holding the
stores the factory built the app with, so a worker target needs only the app.

A handler that returns without settling its task fails it with "Task handler
returned without completing or failing the task." A run bound to the task, as
in the comment above, settles it when its session ends. A handler that runs several sessions,
or does its work without one, settles the task itself:

```python
from cayu import run_to_completion
from cayu.tasks import complete_managed_task, fail_managed_task


async def handle_hunt(app: CayuApp, task: Task, claimed_by: str) -> None:
    outcomes = [await run_to_completion(app, request) for request in hunt_requests(task)]
    if all(outcome.ok for outcome in outcomes):
        sessions = [outcome.session_id for outcome in outcomes]
        await complete_managed_task(app.task_store, task, claimed_by, {"sessions": sessions})
    else:
        await fail_managed_task(app.task_store, task, claimed_by, {"error": "a hunt failed"})
```

The CLI does not infer a handler, query, task store, abandoned-session
boundary, or recovery policy. Configure those in the factory or named
entrypoint. In particular, `cayu worker` performs no implicit incomplete-session
recovery, apart from reconciling sessions whose worker is provably gone
([below](#sessions-a-lost-worker-left-running)).

## A deploy during a long task

A restartable task (`TaskCreate(restartable=True)`) goes back to the queue. As soon
as `cayu worker` gets SIGTERM or SIGINT it cancels the task's handler, waits for its
cleanup within the grace, and returns the task to `pending`; the next worker runs it
again, from [the steps it saved](../src/cayu/guides/lost-worker.md). This uses none of
its restarts after worker loss. If the handler's cleanup outlasts the grace, the claim is
lost, but the worker has recorded that it was asked to stop, so the restart that follows
uses none of them either.

Stopping a worker while a non-restartable task is running leaves that task
fenced. `cayu worker` waits `--shutdown-grace-seconds` (30 by default, the
same as ECS and Kubernetes) for the handler to return. When the grace runs out
first, or the process is killed, the task stays `claimed` with
`status_reason` `cancellation_requested` and no worker runs it again until it
is reconciled, because Cayu can't prove the old handler stopped. The next
worker that looks for expired claims, which it does every 60 seconds even while
its handler is busy, records that fence if the old worker couldn't and logs a
warning naming the task. `cayu inspect --fenced-tasks` lists every such task
from the moment its lease expires. On Cayu Cloud,
`[worker] stop_grace_seconds` gives the worker up to 120 seconds and raises
`--shutdown-grace-seconds` to match
([how the worker stops](cayu-cloud.md#how-the-worker-stops)), and
`cayu cloud service status` reports fenced tasks, and `cayu cloud deploy` lists the
tasks the current workers are running before it uploads
([how](cayu-cloud.md#how-the-worker-stops)).

On Cayu Cloud a worker can avoid the stop altogether. When its Release declares
`[worker] drain_seconds` and the Agent has its provisioned database, a deploy
keeps the old worker running beside the new one for up to that long. `cayu
worker` asks Cloud every 30 seconds whether its Release is draining (through
`CAYU_WORKER_DRAIN_URL`, with `CAYU_ATTENTION_HANDOFF_TOKEN` and
`CAYU_RELEASE_ID`). Once it is, the worker sets the same `stop` event a SIGTERM
sets, without the shutdown grace: `run_task_worker` claims nothing new, the
tasks it holds finish, and the process exits with status 0. The new worker
takes every new task meanwhile, and Cloud stops whatever is still running at
the deadline. Outside Cayu Cloud, or with a control plane that doesn't answer
the question, nothing is asked. A worker run by another command can ask the same
endpoint itself.

On Cayu Cloud a worker whose id comes from
`cayu.tasks.cloud_worker_exits.cloud_worker_id` can be settled from Cloud's own
record of which worker runs stopped (`CAYU_WORKER_EXITS_URL`), with any number
of workers: `run_task_worker` does it on its fenced-task cadence unless
`settle_cloud_worker_exits=False` or `cayu worker --no-cloud-exit-settlement`
turns it off ([when a worker dies mid-task](../src/cayu/guides/lost-worker.md)).
To look and settle by hand:

```bash
cayu task fenced --application my-agent            # fenced tasks, and whether each worker run stopped
cayu task fenced --application my-agent --settle   # settle the ones Cloud recorded as stopped
```

The Agent reads the record itself (`GET /api/fenced-tasks` and `POST
/api/fenced-tasks/settle`), so settling needs `--application` or
`--server-url`; against a local store `cayu task fenced` only lists. Restartable
tasks are requeued and the rest cancelled, and only tasks held under a
`cloud_worker_id` match. `cayu cloud service status` names the command when the
Agent reports fenced tasks, and a deploy refused for `held_tasks` offers it, since
a task its stopped worker holds never finishes.

A worker that `[tool.cayu.evals].worker` names also runs the project's declared
eval targets' runs, and drains them the same way: it finishes the run it holds
and takes no new one ([Evals](evals.md)).

When this is the only worker process for its tasks, say so and it settles them
itself:

```bash
cayu worker dispatch --reconcile-abandoned-after-seconds 120
```

A task fenced under another worker id is then settled as cancelled once it has
been fenced for 120 seconds, counted from its stored lease expiry by the store's
clock (so a worker started again, such as with `--until-idle`, keeps counting;
with a custom store that doesn't report that clock, `supports_lease_clock`, from
when this process first saw it fenced),
with the declaration recorded as the validator; create a new task if the work should run again. The flag sets
`CAYU_WORKER_RECONCILE_ABANDONED_AFTER_S`, which `run_task_worker` reads when the
entrypoint doesn't pass `reconcile_abandoned_after_s` itself. It is off by
default. With it the worker runs in one process, whatever the CPU count, and it
is refused with more than one (`--processes`, `CAYU_WORKER_PROCESSES` or
`[tool.cayu.worker_processes]` above 1), because with several workers an expired
lease can belong to one that is slow rather than gone. Give each process its
own worker ID (as in the example above), so a restarted worker doesn't share
the dead one's ID. Otherwise settle fenced tasks yourself once you know the old
process exited; see [when a worker dies mid-task](triggering-runs.md#when-a-worker-dies-mid-task).

An entrypoint that passes `reconcile_abandoned_after_s` in Python must also
configure one process: run `cayu worker NAME --processes 1`, or set `NAME = 1`
under `[tool.cayu.worker_processes]`. This applies both to cancellation and to
`restart_abandoned=True`. `run_task_worker` and `run_task_worker_until_idle`
refuse this recovery mode before accessing the task store when their supervisor
reports multiple processes or incomplete/invalid process metadata. The error
explains how to select one process; it does not silently change the process
count. `cayu check --deploy` reports the same mistake in a `cayu-cloud.toml`
`[worker]` command before a deploy (`WORKER_SINGLE_PROCESS_REQUIRED`). Outside
Cayu supervision the option remains your declaration that no other process or
deployment claims the same tasks.

A cancelled task that runs an agent session usually needs neither. Its session
fences the old worker's run, so once the dead worker's lease expires, the next
worker that recovers interrupted handoffs (long-running or `--until-idle`; every
`run_task_worker` does for the tasks its `query` matches unless it passes
`recover_interrupted_handoffs=False`; see
[Tasks no worker recovers](triggering-runs.md#tasks-no-worker-recovers))
settles it as `cancelled` as soon as its session can be interrupted, whether the
task was mid-turn, asleep in `sleep_until` or parked on an external wait. It never
runs the model or a tool again for it. An ordinary model call left in flight is
settled with an unknown provider outcome under the expired task's exact session
incarnation and run epoch; its reserved budget is charged in full. This is also
how a non-cancelled expired task gets an interrupted handoff. Provider operations
that can be inspected or resumed and unknown external tool effects retain their
explicit recovery boundaries; recovery does not retry those effects. A cancelled
task whose session waits on a subagent has its own lost run interrupted, but the
task stays fenced until the whole chain is settled. `cayu inspect --fenced-tasks`
lists it; settle any unresolved descendant first, then reconcile the task with
`TaskStore.reconcile_task_cancellation`.

To run a task created with `TaskCreate(restartable=True)` again instead of
cancelling it, add `--restart-abandoned`:

```bash
cayu worker dispatch --reconcile-abandoned-after-seconds 120 --restart-abandoned
```

The task goes back to `pending` with `restart_count` one higher and a record in
`restart_history`, and the next handler sees `task.status_payload["restart"]`.
After two restarts after worker loss (`--max-abandoned-restarts N`, or the task's
own `max_restarts`), the next loss cancels it as before, so a handler that
crashes its worker every time doesn't loop. Tasks that aren't restartable are
still cancelled. The flags set `CAYU_WORKER_RESTART_ABANDONED` and
`CAYU_WORKER_MAX_ABANDONED_RESTARTS`, which `run_task_worker` reads when the
entrypoint doesn't pass `restart_abandoned` and `max_abandoned_restarts` itself.

A task cancelled at its cap may leave the application's own work half done, such
as a record it locked while the task ran. To hear about it, pass
`on_restart_limit_reached` to `run_task_worker` or `reconcile_abandoned_tasks`. It
is called (and awaited, when it returns an awaitable) with the cancelled task, so
its id, type, input and `invocation.access_labels`, once the cancellation is
stored. An error it raises is logged and the task stays cancelled. A process
that stops between the two never calls it for that task, so also check on
startup: `cancelled_at_restart_limit(task)` from `cayu.tasks` says whether a
cancelled task ended this way, for example over
`TaskQuery(status="cancelled", type="reset")`. `cayu task show` reports the same
as `evidence_kind` `restart_limit_reached` in its `Worker loss` section.

```python
from cayu.tasks import Task, cancelled_at_restart_limit, run_task_worker


async def unlock_workspace(task: Task) -> None:
    await workspaces.unlock(task.input["workspace_id"], reason="reset gave up")


await run_task_worker(
    app,
    task_store,
    handler,
    worker_id="worker-1",
    reconcile_abandoned_after_s=120,
    restart_abandoned=True,
    on_restart_limit_reached=unlock_workspace,
)
```

### Sessions a lost worker left running

A worker that is stopped or killed while a handler runs sessions leaves those
sessions `running`, with nothing to continue them. `cayu worker` ends them as
`cayu serve` does (`CayuApp.reconcile_orphaned_sessions`): when it starts and every
minute after a pass, a lost execution whose environment is unregistered can fail
with reason `orphaned_session_reconciled` immediately. Its attached tasks must be
terminal, and the runtime preserves unknown external effects and the recorded
environment binding. This also repairs runs left by the worker's shutdown timeout
or SIGKILL on the next startup; it does not mark work stopped before process exit.
Every attested lost execution skips the hour, including a registered environment,
a session with no attached task, and a handler whose task was requeued. Native
invocation admission protects successor runs; inherited task IDs do not authorize
mutating that task's current attempt. Recovery does not make every session safe for
a deploy: a settled model call can expose a resumable boundary, while a tool call
with an unknown external outcome retains a manual-recovery item and can still hold
Cloud's publication. Live owners and unattested fresh runs are left alone.
Unfinished attached tasks stay with the task worker's expired-handoff recovery.
Accepted approvals, answers and exact foreground-child obligations keep their
recorded work when the environment is unavailable: recovery interrupts the lost
invocation, retains its profile and binding, and skips terminal extension hooks.
It dispatches no provider, tool or environment factory. Verifier-governed work with
an unknown model dispatch retains its existing explicit recovery requirement and
its task/run fence; generic recovery does not bypass the verifier.
A large population can make a pass take
longer than a minute; queries are paged in groups of at most 1000 sessions. The worker does this too because a deployed web process may sleep while the
worker runs, as a Cayu Cloud Agent's does. Only the first of several processes
reconciles (`CAYU_WORKER_INDEX` `0`), and a run until idle finishes the pass it
started before it exits. The same pass finishes approvals that were decided before a
process was lost and whose call hadn't started, each once, and a run until idle waits
for those too. Change the times with
`--orphaned-session-reconcile-interval-seconds SECONDS` (`off` turns it off) and
`--orphaned-session-inactive-after-seconds SECONDS`. A worker started another way
runs `run_orphaned_session_reconciliation(app, stop)` from
`cayu.runtime.orphaned_sessions` beside its entrypoint.

## Inspect tasks

`cayu task` reads tasks without starting the application. It opens the project's store
the way `cayu session` does (`--sqlite PATH`, `--postgres DSN`, `CAYU_DATABASE_URL`, then
the project's configured or canonical store), read-only, or reads a Cayu Cloud Agent with
`--application NAME` ([how](cayu-cloud.md#reading-an-agents-state-from-the-cli)):

```bash
cayu task list --status running
cayu task list --application my-agent --type scan --limit 20
cayu task list --type pass,recheck
cayu task list --type pass --input repository=acme/api --run round-12
cayu task show TASK_ID --json
cayu task latest --type digest --json
cayu task latest --type pass --by input.repository --json
cayu task wait TASK_ID --application my-agent --wait-seconds 3600
```

`--type` takes several types, repeated or separated by commas. A Cayu server older
than `types` on `GET /api/tasks` would list every type, so the CLI refuses its answer
and says to list one type at a time.

`--input KEY=VALUE` and `--metadata KEY=VALUE` keep only tasks whose input or metadata has
that top-level value, as `cayu task show` prints it (numbers match by value, booleans as
`true` or `false`), and `--run RUN` is `--metadata run=RUN`. They are the filters
`client.js`'s `watchTasks` follows; a server older than them is refused instead of listing
other tasks.

`latest` shows the newest task that completed (`--status failed`, `cancelled`,
`dependency_skipped` or `any` for others), newest first by completion time, with its
input and result. `--by input.KEY` shows the newest task for each distinct value of
that input field, such as each repository a pass ran for, with the value as `key`;
tasks whose field is missing or isn't text are left out. `--limit` is the number of
tasks, or of keys with `--by` (default 1, or 50 with `--by`). The store or server
answers in one read (`TaskStore.latest_tasks`, `GET /api/tasks/latest`).

`list` prints the newest-updated tasks first with their status, the reason for it, the
assigned agent, the retry attempt and the worker holding the claim; add `--offset` for
the next page. Like `GET /api/tasks`, its rows leave out each task's input, result and error,
but carry the error's code as `error_code` and a one-line `error_summary`: the error's type
and the first line of its message (never its details or later lines). A failed task with no
status reason shows that summary in the reason column.
`show` adds the input, result or error, a `cancellation` summary (whether cancelling was
asked for or done, the reason, and for a task cancelled after its worker was lost, the
reconciliation outcome such as `quiescent`, and `fenced_by`: `worker_loss` when the worker or
expired-claim reclamation fenced it, `request` when someone asked to cancel it), and every
attempt of the task's retry series found through its predecessor and successor links. The
list's reason column shows `fenced_by` as `worker lost` or `requested`, both while the task
waits to stop and once it's settled, when the fence's code is in the row's `error_code`. A
Cayu server older than `error_code` doesn't send it, so there a settled row's `fenced_by` is
`null` and `show` is where to read it. Table output is the default;
`--json` (and `--jsonl` for `list`) prints the same data with a `schema_version`.

`cayu task scrub-error TASK_ID` (or `--all`) applies the current redaction again to a task's
stored error and its receipt copies, for records written before a redaction fix; `--dry-run`
writes nothing. It is the one `cayu task` command here that writes to a local store. See
[scrubbing stored failure text](control-plane.md#scrubbing-stored-failure-text).

A task Cayu settled after its worker was lost also gets a `Worker loss` section
(`cancellation.worker_loss` in JSON, `null` otherwise). It says in a sentence which worker
was lost, when its lease expired, and when Cayu cancelled the task, then lists the details:

```text
Worker loss
Worker worker-1 stopped renewing its lease, which expired at 2026-11-02T06:47:33.495892Z. Its session s-job-1 was interrupted (run epoch 3), so the lost run couldn't go on. Cayu cancelled the task at 2026-11-02T07:47:32.495892Z (settled by after-crash).
field                value
worker_id            worker-1
lease_expired_at     2026-11-02T06:47:33.495892Z
settled_at           2026-11-02T07:47:32.495892Z
settled_by           after-crash
settled_by_source    system
evidence_kind        session_interrupted
evidence_id          session-interrupted:7705138b-f301-4a02-a25d-f59166a22e9e:3
validator_id         cayu.task-worker.expired-attached-owner
validator_version    1
session_instance_id  7705138b-f301-4a02-a25d-f59166a22e9e
session_run_epoch    3
```

`settled_by` is who settled it: the worker that did, the check that vouched for it, or the
person or service that reconciled it. `evidence_kind` says what made settling it safe:

| `evidence_kind` | What happened |
| --- | --- |
| `lease_expired` | The worker was found gone once its lease expired, by a worker declared the only one (`--reconcile-abandoned-after-seconds`) or by `reconcile_abandoned_tasks`. |
| `restart_limit_reached` | The same, for a restartable task that had used its restarts after a lost worker (`restart_limit`). |
| `session_interrupted` | The task's agent session was interrupted, which fences the lost worker's run (`session_instance_id`, `session_run_epoch`). |
| `task_ended` | A session wake whose task had already ended (`session_instance_id`, `session_run_epoch`). |
| `handler_stopped` | The worker's lease expired before it settled the cancellation, and it saw its handler stop. |
| `other` | Evidence the application recorded when it settled the task itself; see `evidence_id`. |

`show` reads the same section from a local store, `--server-url` and `--application`.

`show` also adds up the sessions run under the task: its own session (`session_id`) and
every session marked with the task, such as those its handler started with
`run_to_completion` and their subagents ([how sessions are linked](session-inspection.md#sessions-run-under-a-task)).
It reads at most 100 of them, oldest first. `timing` in JSON sums their
[time breakdowns](session-inspection.md#where-a-sessions-time-went): `sessions`,
`elapsed_ms`, `first_model_call_ms` (the time before each session's first model call),
`model_ms`, `tool_ms`, `gap_ms` and the other parts, `model_calls`, `tool_calls`,
`per_model_call`, `per_tool` and `truncated`, plus `session_ids` (the sessions read),
`sessions_truncated` (more were left out), `sessions_listed` (false from a Cloud Agent
whose Cayu predates the link, which then reads only the task's own session) and
`untimed_session_ids` (sessions whose Agent reports no breakdown). Sessions can run at the
same time, so the sums can exceed the task's own wall time. The table shows the same
parts as a session's, added up, then the time before each session's first model call and
the gaps after it:

```text
Time over 12 sessions (1h48m elapsed, added up)
part      time    share  notes
setup     24m40s  23%    environment setup: allocate, copy in, setup commands
model     39m02s  36%    164 calls, 14.2s average, longest 1m40s
tool      22m48s  21%    410 calls
teardown  6m30s   6%     environment teardown: copy back, release
waiting   0ms     0%     waiting for a person
other     9m40s   9%     runtime work inside turns
idle      5m20s   5%     outside turns
Before each session's first model call: 31m10s. After it, 15m00s went to neither model nor tool calls (runtime work between steps, setup, teardown, waits and idle time).

Tool calls by tool
tool         calls  total   average  longest
read_file    180    9m30s   3.1s     35.0s
...
List them with `cayu session list --task TASK_ID`.
```

A task whose sessions ran while their worker's event loop was late also gets an `Event loop`
section (`event_loop_lag` in JSON; `null` for a task without any session read, or from a
Cloud Agent whose Cayu predates it). It is the summary described in
[Watch for saturation](#watch-for-saturation), over those sessions, with `sessions` and
`sessions_lagged`.

`wait` reads the task every `--poll-seconds` (default 5) until it ends, then prints it as
`show` does, with `wait.task_id` (the task you named) and `wait.outcome` added to the JSON.
It notes each status it sees on stderr. An attempt that failed with a retry scheduled is
not the end: the wait goes on with the next attempt of its retry series, so the task shown
can be a later attempt than the one named. A paused, blocked or `needs_attention` task
hasn't ended either, so the wait goes on while it waits for a person. Reads that fail
because a Cloud Agent is waking, unreachable or answering 5xx are tried again until the
wait runs out; an attempt of the retry series that can't be read that way when the task is
printed is left out, with `retry_series.attempts_complete` false. `--wait-seconds`
(default 21600, six hours) bounds the wait; `--timeout-seconds` stays the limit for each
request, as for the other commands. The limit is checked between reads, so a read under
way when it passes (such as one waking a sleeping Agent) finishes first. The exit code
says how the task ended:

| Exit | `wait.outcome` | Meaning |
| ---: | --- | --- |
| `0` | `completed` | The task completed; `task.result` has its result. |
| `1` | | The task or its store couldn't be read, for example `Task not found`. |
| `3` | `failed`, `dependency_skipped` | The task failed, or was skipped because a prerequisite didn't complete. |
| `4` | `cancelled` | The task was cancelled; `cancellation` says why. |
| `124` | `timed_out` | The task is still unfinished after `--wait-seconds`; it goes on, and the output shows it as last read. |

## Run due tasks and exit

A host that starts the worker only when work is due (cron, a function, a
platform that wakes the application on a timer) runs it with `--until-idle`:

```bash
cayu worker fresh --until-idle
```

The entrypoint learns about the flag from `worker_until_idle_requested()` and
returns the result of `run_task_worker_until_idle`, which takes the same
arguments as `run_task_worker`:

```python
from cayu.tasks import run_task_worker, run_task_worker_until_idle, worker_until_idle_requested


async def run_fresh_tasks(app: CayuApp, stop):
    run = run_task_worker_until_idle if worker_until_idle_requested() else run_task_worker
    return await run(
        app,
        app.task_store,
        handle_task,
        worker_id=worker_id("fresh"),
        query=TaskQuery(type="domain_job"),
        stop=stop,
    )
```

This worker runs only `domain_job` tasks. A worker that should also continue
`sleep_until` wakes or app-hosted external-event waits must not filter out their
task types; pass `query=None` for one worker that runs everything.

The store must report scheduled task times (`supports_task_scheduling`; every
built-in store does); otherwise the call fails before claiming anything.

The worker reclaims every expired claim, finishes a whole pass of expired
interrupted-handoff recovery and, with a `recovered_interrupted_task_handler`,
one continuation scan, scanning again if recovery hands off more sessions. It
then handles tasks as usual and returns once a claim finds nothing and no
handler is running; a handler may create a task that is due at once, so with
`concurrency` above one, slots wait for each other. `max_tasks` still caps the
run. The command closes the app, then prints one JSON line and exits `0`; read
the last line of stdout:

```json
{"handled":2,"idle":true,"next_available_at":"2027-01-15T12:00:00Z","next_expiry_at":null,"maintenance_required":false,"continuations_pending":false,"attention_required":false}
```

Start the worker again at `next_available_at` or `next_expiry_at`, whichever is
earlier:

- `next_available_at`: a scheduled task becomes claimable.
- `next_expiry_at`: a scheduled task stops being admissible, and the worker
  records it as expired; or, with `--reconcile-abandoned-after-seconds`, a
  fenced task becomes due to be settled. It covers nothing else: claims that
  other workers hold, live or dead, are not reported.

After a run that crashed or was killed (a non-zero exit, or no result line),
wait until its task claims expire, `lease_seconds` after it ended (300 by
default), before starting the worker again, as Cayu Cloud does. A run started
earlier finds those tasks still claimed and can't take them over.

Start it again at once when `idle` is false (`max_tasks` or a stop ended the
run, so work may still be due), `maintenance_required` is true (also when
recovering a session failed on a task for the first time, or looking for
fenced tasks failed), or `continuations_pending` is true. When a run reports
the same signals as the run before it (handled nothing, the same flags, the same times), back off
before starting it again, for example by doubling the delay from a minute up
to an hour: a flag no run can clear would otherwise restart the worker
forever. Both times are `null` when nothing is scheduled. They come from the
store just before the claim that found nothing, so a task that becomes due
while the worker exits is never missed. They cover only that worker's `query`: with several worker
names, start each at its own time, or one host timer at the earliest.

`attention_required` means a person must act: a task can't progress until
someone does, and the worker logged a warning naming it:

- a task fenced after worker loss that this worker won't settle (see
  [when a worker dies mid-task](triggering-runs.md#when-a-worker-dies-mid-task));
  each run reads every fenced task in its scope, so later ones are never
  left behind tasks that can't be settled yet;
- more than 100,000 fenced tasks, more than one run reads: an unusual number,
  which someone should look into;
- a session whose recovery needs an operator decision, such as
  `ModelCompletionManualRecoveryRequired` after a worker died during a model
  call (`cayu recovery plan`, then `cayu recovery execute`);
- a session whose recovery failed, and failed again when the run retried it at
  once.

Starting the worker again doesn't help, so don't schedule a run for it; start
the worker once that is done.

The continuation scan runs once per start, in one slot, so a handed-off session
that waits on a person doesn't keep the worker running or get continued after
every task. A handled task may hand off its session after that scan, so a run
that handled a task with a `recovered_interrupted_task_handler` reports
`continuations_pending`. Nothing else in the result covers work that becomes
due later without a scheduled time; the host must start the worker for it
itself:

- tasks created after the run, for example by the web process;
- a session handed off later, for example when a person answers in the web
  process or after `cayu recovery execute`, which a worker with a
  `recovered_interrupted_task_handler` continues;
- claims of a run that was killed or failed, and of any other worker that
  stopped: wait `lease_seconds` (300 by default) after a run that crashed, as
  above;
- tasks blocked by a concurrency key or a dependency held by work in another
  process;
- event retry deadlines of pending and paused tasks, enforced only while a
  worker runs.

The persisted event side-effect sweep runs in `cayu serve`, not in a worker.

External-event waits that the app hosts with `app.host_external_waits(...)` need no
host timer of their own. Their deadlines are delayed tasks, which `next_available_at`
reports, and an event delivered in the web process creates a task that is due at once.
Each run's first maintenance pass also recreates the task of any parked wait that
needs one, so a run started after a delivery continues the waiting session even if
that task was lost; the continuation runs in the task and counts in `handled`. As
for `sleep_until` wakes, a worker whose `query` leaves out the task types
`cayu.external-wait-deadline.v1` and `cayu.external-wait-service.v1` doesn't run
them, and doesn't sweep.
See [external-event waits](external-event-waits.md#run-them-from-cayu-serve-and-cayu-worker).

An entrypoint that returns anything else fails with exit `1` and a message
naming the flag. A run with `--until-idle` uses one process, whatever the CPU
count, `CAYU_WORKER_PROCESSES` or `[tool.cayu.worker_processes]` say, and
`--processes` above 1 is refused with it; use `concurrency` instead. The `cayu worker timers` in `cayu guide long-running` supports
it: a runtime hook creates each pause's timers, so its result says when to start it
again. It runs several timers at once, because a timer that continues a session runs
the agent's whole turn.

## One process is one CPU core

A Python process runs all of its asyncio work on one CPU core. Model calls and
commands wait on the network or another process, but the runtime's own work
between them (preparing the next request, recording tool results and
evidence, store writes, environment setup) runs on that one core, shared by
every session the process is running. Adding `concurrency` to
`run_task_worker` or starting more sessions in the same process adds work to
that core, not cores.

One service that ran every review session inside its web process (it embedded
`run_task_worker` there) measured this across 4,349 sessions on a 4-vCPU host.
Medians in seconds, by how many sessions were running at the time:

| Segment | 1 running | 2–3 | 4–7 | 8+ |
|---|---|---|---|---|
| session start → first model call | 4.07 | 4.64 | 7.62 | 29.59 |
| `model.completed` → `tool.call.started` | 0.51 | 0.49 | 0.85 | 2.53 |
| tool done → `tool.exposure.recorded` | 0.40 | 0.38 | 0.61 | 2.18 |
| `tool.exposure.recorded` → `request.footprint.recorded` | 0.26 | 0.25 | 0.36 | 1.57 |
| `request.footprint.recorded` → `model.started` | 0.06 | 0.07 | 0.13 | 0.82 |
| `read_file` call | 0.09 | 0.10 | 0.23 | 1.46 |
| `search_text` call (the command itself takes about 0.17) | 0.30 | 0.33 | 0.83 | 4.92 |
| `list_files` call | 2.53 | 2.02 | 4.56 | 17.61 |

The runtime's own time between model calls went from about 1.2 s per step
with one session to about 7 s with eight or more, and tool calls took 5 to 16
times longer. None of the slow segments include model or command time. When
20 sessions started within one minute, 18 of them waited 100–120 s before
their first model call, with each environment lifecycle phase taking 10–20 s
instead of 0.1–0.6 s.

So the ceiling is a few sessions per process: slowdown starts at about four
concurrent sessions and is severe at eight. Past that, run the task worker in
more processes, which the store already coordinates:

- `cayu worker NAME` in a Cayu project, which starts one process per CPU by
  default (below).
- [`supervise_process_workers`](#start-worker-processes-from-your-own-code)
  from an application's own code, for example a web service that embeds the
  worker today.
- Separate containers or hosts, each running one or more worker processes.

An eval worker (`[tool.cayu.evals] worker`) started with `--processes N` also
spreads the trials of each eval run across its processes; see [spread a run's
trials across worker
processes](evals.md#spread-a-runs-trials-across-worker-processes).

Every process must use the same durable stores. SQLite allows one writer at a
time, so sustained writes from several processes want PostgreSQL. A web
process that only creates tasks and serves reads can stay a single process;
it's the processes that run sessions that need to scale out.

Artifacts need the same care. `LocalArtifactStore` orders publication, pins,
deletion and session closure with locks in the temporary directory, which
exclude only processes on one machine: the processes of one `cayu worker NAME`
are fine, but containers or hosts that share its root over a network volume
don't see each other's locks. Give processes on separate machines a store whose
exclusion spans them, such as `S3ArtifactStore`.

## Watch for saturation

`run_task_worker`, `TaskStoreDispatcher.run_worker` and every eval run measure
event-loop lag while they run: one timer callback every half second records
how late it ran. In a healthy process that's a few milliseconds. One sample
measures one pass of the event loop, and a session step waits for the loop
many times, so a loop that stays a quarter of a second late can add seconds
to every step.

When four samples in a row are a quarter of a second late or more while the
worker or eval is running sessions, it logs a warning from the
`cayu.observability.event_loop_lag` logger, at most once a minute per process.
The warning gives the lag and how many sessions were running, and says to run
sessions in more processes. One slow callback, or lag while no session runs,
doesn't warn. `run_task_worker` counts the sessions its app is running, the
dispatcher the tasks it is handling, and an eval its running trials.

`run_task_worker` and `TaskStoreDispatcher.run_worker` (with a `CayuApp`) also record the
lag on each session that was running in the process while the loop was late, so it shows
where someone looks at a slow session. Each time the worker warns, every running session
that saw a late sample since its last report gets one `runtime.event_loop.lagged` event:

| Field | Meaning |
| --- | --- |
| `lag_ms` | The lag of the sample that set off the warning. |
| `max_lag_ms` | The worst sample the session saw since its last report. |
| `lagging_samples`, `lagging_ms` | How many late samples it saw, and that many sample intervals: about how long the loop was late while it ran. |
| `window_ms` | The time the report covers, from the session's first late sample since its last report. |
| `sample_interval_ms`, `threshold_ms` | The sampler's settings. |
| `sessions_running` | How many sessions the process was running. |
| `pid` | The worker process, to tell processes apart when a worker runs several. |

`cayu session show` sums them as `event_loop_lag` (`reports`, `lagging_ms`, `max_lag_ms`,
`first_at`, `last_at`, `processes`, `truncated`; all zero or `null` for a session with
none), and `cayu task show` reports the same over the sessions run under the task. The
tables add a sentence such as "The worker's event loop was late for 6m00s while this
session ran, up to 1.20 s". `cayu session events SESSION_ID --type runtime.event_loop.lagged` lists the
reports. Every worker of one app shares one recorder, so running several worker loops on
an app counts each late interval once. A session that ends between two warnings keeps the reports it already got; the
late samples after its last one aren't recorded. Writing them can fail (it's logged) without
affecting the session. For a Cloud Agent whose Cayu predates these events, `event_loop_lag`
is `null`.

A `DurableWorkerMetrics` passed to the worker receives every sample in its
snapshot, next to the active handler count, for an application's own metrics
or alerts:

```python
from cayu.runtime import DurableWorkerMetrics

metrics = DurableWorkerMetrics(configured_handler_capacity=4)
# run_task_worker(..., concurrency=4, metrics=metrics)

snapshot = metrics.snapshot()
snapshot.current_event_loop_lag_s  # the latest sample
snapshot.event_loop_lag_max_s  # the worst since the metrics were created
snapshot.event_loop_lag_total_s / max(snapshot.event_loop_lag_samples, 1)  # mean
snapshot.active_handlers  # sessions this worker is running now
```

Lag that rises with `active_handlers` is the one-process ceiling. A process
that runs sessions without a task worker can watch the same thing with
`EventLoopLagMonitor` on its own:

```python
from cayu.observability import EventLoopLagMonitor

monitor = EventLoopLagMonitor(
    on_sample=lag_histogram.observe,
    active_sessions=lambda: len(running_sessions),  # optional
)
monitor.start()  # inside the running event loop, for example at app startup
...
monitor.snapshot().maximum_lag_s
monitor.stop()
```

`interval_s` (0.5 by default), `warning_threshold_s` (0.25; `None` turns the
warning off), `sustained_samples` (4), `warning_interval_s` (60),
`active_sessions`, `on_sample` and `on_warning` are keyword options. `active_sessions` is a
callable that returns how many sessions the process is running; with it, lag
counts towards a warning only while that number is above zero, and the
warning names it. `on_warning` receives the lag in seconds each time the monitor warns,
after `on_sample` has received that sample. The defaults are the module's `DEFAULT_*`
constants.

## Use multiple CPU cores

`cayu worker NAME` starts one worker process per CPU it may use: the CPUs it can
be scheduled on, lowered to a container's CPU limit (a cgroup CPU quota, rounded
down to whole CPUs). On Cayu Cloud, don't count on the worker's `cpu_millis` to
set it: depending on the install, the size isn't always a CPU limit on the
worker's container, and a worker with `cpu_millis = 1000` has started two
processes. Set the count as below when it matters. With one CPU it runs in its
own process, as before. It prints how many it starts:

```console
$ cayu worker dispatch
Worker 'dispatch' is starting 4 processes (one per CPU); --processes 1 runs it in one.
```

Choose the count with, in this order:

- `--processes N` (1–256) or `--processes auto` on the command line;
- the `CAYU_WORKER_PROCESSES` environment variable, `N` or `auto`, for example in
  an Agent's settings on Cayu Cloud, whose `[worker]` command stays
  `cayu worker NAME`;
- a per-worker entry in `pyproject.toml`:

```toml
[tool.cayu.worker_processes]
dispatch = "auto"
poller = 1
```

```bash
cayu worker dispatch --processes 16 --shutdown-grace-seconds 45
cayu worker poller --processes 1
```

`auto` is the default, one per CPU. A worker that runs `--until-idle` or
declares itself the only worker (`--reconcile-abandoned-after-seconds`) uses one
process. Off POSIX hosts `auto` is one process, and more are refused.
`cayu.runtime.available_cpu_count()` returns the count `auto` uses, for an
application that starts its own processes.

On POSIX hosts, several processes are independent Python interpreters, each with
its own application factory call and event loop. This allows Python runtime
work to use multiple cores. The supervising process does not construct an
application. Each worker is started as `cayu worker NAME --processes 1` and
receives zero-based `CAYU_WORKER_INDEX` and total `CAYU_WORKER_COUNT`
environment variables for process-specific configuration.

Configure all workers to use the same durable stores and unique worker IDs
(as in the example above). Existing task claims and lease fences coordinate
ownership, so a task, an eval run or a watcher's event is taken by one process.
In-memory stores are separate in each process, and SQLite allows one writer at
a time, so a worker with several processes wants PostgreSQL. Starting more
processes does not automatically partition an arbitrary worker entrypoint:
an entrypoint that unconditionally launches the same request, or polls an
outside service without a claim, will do so in every process. Use the
existing dispatcher or fresh-task loop for claimed work, and declare an
entrypoint that must run in one process as `NAME = 1` under
`[tool.cayu.worker_processes]`.
Concurrency limits configured inside an entrypoint apply per process, as do
the runtime's own: the `SyncBinding` staging capacity (16 transfers and 4 GiB
by default), the helper processes that copy workspaces
(`CAYU_WORKSPACE_TRANSFER_PROCESSES`), worker metrics and the event-loop lag
monitor. Each process also builds its own application, so memory use grows with
the count; choose fewer processes when a worker's memory is tight.

A failed child stops its siblings. Signals request cooperative shutdown;
children that exceed the grace period are killed and reaped. Child processes
also watch for supervisor loss, including during project startup. Workers are
never automatically restarted: durable recovery remains an explicit store and
entrypoint policy. The supervisor controls process lifecycle, not external
container cleanup or sandbox isolation. Windows process mode is unsupported.

## Start worker processes from your own code

`cayu worker --processes` is built from a process supervisor that an
application can use without a Cayu project or the CLI. It starts each command
in its own process group, stops the others when one fails, and on a stop or
signal sends SIGTERM to every group, waits the grace, then SIGKILLs what is
left and reaps everything before it returns. It never restarts a child.

```python
# run_workers.py
import asyncio
import sys
from pathlib import Path

from cayu.runtime import (
    ProcessWorkerCommand,
    available_cpu_count,
    process_worker_environment,
    supervise_process_workers,
)


async def main() -> int:
    count = available_cpu_count()
    outcome = await supervise_process_workers(
        [
            ProcessWorkerCommand(
                argv=(sys.executable, "-m", "reviews.worker"),
                cwd=Path.cwd(),
                environment=process_worker_environment(index, count),
            )
            for index in range(count)
        ],
        # A little longer than each worker's own shutdown.
        shutdown_grace_seconds=46,
    )
    return outcome.exit_code


raise SystemExit(asyncio.run(main()))
```

`process_worker_environment(index, count)` copies this process's environment
and adds `CAYU_WORKER_INDEX`, `CAYU_WORKER_COUNT` and `CAYU_SUPERVISOR_PID`.
Each child is an ordinary program that builds its own app and stops on SIGTERM
or when the supervisor goes away:

```python
# reviews/worker.py
import asyncio
import os
import signal
import socket

from cayu.runtime import supervisor_watchdog, watch_supervisor


async def main() -> None:
    # Imported here, after the watchdog below has started, so a supervisor that
    # dies while this process is still importing application code stops it too.
    from cayu.tasks import TaskQuery, run_task_worker

    from reviews.app import build_app, handle_review

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop.set)
    watcher = asyncio.create_task(watch_supervisor(lambda _signum: stop.set()))
    app = build_app()
    try:
        await run_task_worker(
            app,
            app.task_store,
            handle_review,
            worker_id=f"{socket.gethostname()}-{os.getpid()}-reviews",
            query=TaskQuery(type="review"),
            stop=stop,
        )
    finally:
        watcher.cancel()
        await app.aclose()


# Stops the child if the supervisor dies, including during the imports and
# build_app() in main().
with supervisor_watchdog(45):
    asyncio.run(main())
```

By default the supervisor installs SIGINT and SIGTERM handlers, so it must run
on the main thread, and puts the previous handlers back when it returns. A
host that handles signals itself, such as a web server starting its workers
at startup, passes `handle_signals=False` and its own `stop` event:

```python
stop = asyncio.Event()
supervisor = asyncio.create_task(
    supervise_process_workers(commands, shutdown_grace_seconds=46, stop=stop, handle_signals=False)
)
# ... at shutdown:
stop.set()
outcome = await supervisor
```

`outcome.exit_code` is `0` when every child exited `0` or was stopped through
`stop`, the first failing child's code otherwise, `128 + signal` after SIGINT
or SIGTERM, and `124` when a child had to be killed. Cancelling the call also
stops and reaps the children. POSIX only.

## How `cayu worker` stops and exits

SIGINT and SIGTERM set the cooperative event and allow the configured grace
period. When the target returns, the CLI closes the app with `app.aclose()`,
using what remains of that grace after a signal, and prints a warning if the
shutdown did not settle. Normal completion exits `0`, SIGINT after cooperative
shutdown exits `130`, SIGTERM exits `143`, validation or startup failure exits
`1`, and a shutdown timeout exits `124` after cancelling the local worker task. Exit `124`
is a hard process boundary so even a cancellation-resistant target cannot
extend the configured grace period. Project import, factory, and entrypoint
`SystemExit` failures are converted into labeled CLI errors rather than escaping
without context. Existing SIGINT and SIGTERM handlers are restored exactly when
the worker returns.
