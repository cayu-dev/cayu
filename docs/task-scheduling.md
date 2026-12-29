# Durable one-shot task scheduling

A scheduled task exists durably before it becomes runnable. Workers may stop,
restart, or miss a notification without losing that task. The task store checks
eligibility atomically with claiming; a process timer is only a polling hint.

## Create a follow-up

Supply an explicit task identity, an aware timestamp, and a schedule policy:

```python
from datetime import UTC, datetime
from cayu.tasks import TaskCreate, TaskSchedulePolicy

request = TaskCreate(
    task_id="customer-42-followup-1",
    type="customer-followup",
    available_at=datetime(2027, 1, 15, 12, tzinfo=UTC),
    schedule_policy=TaskSchedulePolicy(),
    input={"customer_id": "42"},
)
task = await app.create_task(request)
```

Retry the same creation request after acknowledgement loss. Reusing its task ID
with different creation content conflicts; retrying identical content converges
on the existing occurrence. Preserve the originally chosen timestamp rather than
recalculating a relative delay on every retry. Creation replay does not reset a
later edit or terminal outcome.

Without `schedule_policy`, existing `available_at` behavior is unchanged. Managed
schedules require queue admission; they cannot be directly started while still
unadmitted. Ordinary immediate tasks and trusted direct-start semantics for
unmanaged tasks remain separate.

## Restarting work after worker loss

A managed scheduled task can set `restartable=True`:

```python
request = TaskCreate(
    task_id="customer-42-followup-1",
    type="customer-followup",
    available_at=datetime(2027, 1, 15, 12, tzinfo=UTC),
    schedule_policy=TaskSchedulePolicy(),
    restartable=True,
    max_restarts=2,
    input={"customer_id": "42"},
)
task = await app.create_task(request)
```

Stopping a worker **before admission** does not lose the pending scheduled task;
another worker can claim it when it is due. If the worker dies **during
execution**, the [single-worker abandoned-task recovery](project-workers.md#a-deploy-during-a-long-task)
path with `restart_abandoned=True` puts the task back to `pending` in the
occurrence it was admitted to: `available_at`, the policy and `schedule.admitted_at`
stay the same, the misfire and expiry rules aren't applied again, and the journal
records the restart as `task.schedule_resumed` followed by a second
`task.schedule_started`. A task that isn't restartable is cancelled instead of
rerun. A restart reruns the handler; use durable step evidence and downstream
idempotency or reconciliation to avoid repeating an external effect whose
acknowledgement was lost.

A restartable task can't have a `retry_policy`. For a task without a managed
schedule, retry it with `create_task_once(..., attempts=N)` and a `retry_key` (see
[queue a task once per key](triggering-runs.md)): a restart reruns the same
attempt, and a failure lets the next call queue another. `create_task_once`
doesn't take a managed schedule, because a managed schedule needs an explicit
`task_id` and the helper chooses the IDs itself. To retry a managed scheduled task
that failed, create the retry yourself with a new task ID and its own schedule.

To queue a task on each tick of a schedule of your own unless the last one is still queued
or running, use [`create_task_unless_active`](triggering-runs.md#queue-a-task-unless-one-is-active).

An expired lease alone is not proof that an old worker or its external mutation
has stopped. Follow [worker-loss recovery](triggering-runs.md#when-a-worker-dies-mid-task)
before allowing replacement work.

## Edit or cancel with a revision

```python
from cayu.tasks import TaskRescheduleRequest, TaskScheduleCancelRequest

receipt = await app.reschedule_task(TaskRescheduleRequest(
    task_id=task.id,
    operation_id="move-followup-1",
    expected_revision=task.schedule.revision,
    available_at=datetime(2027, 1, 16, 12, tzinfo=UTC),
    policy=TaskSchedulePolicy(),
))
cancelled = await app.cancel_scheduled_task(TaskScheduleCancelRequest(
    task_id=task.id,
    operation_id="cancel-followup-1",
    expected_revision=receipt.schedule.revision,
))
```

From the command line, `cayu task series skip SERIES_ID` sends this cancellation for
an occurrence of a stored series ([recurring series](#series-kept-by-the-task-store)).

The revision rejects stale controllers. An operation ID binds the complete edit
or cancellation request. Exact retries return the original receipt, even after
another accepted transition; they never overwrite newer state. Changed content
under the same operation ID conflicts. Reload the task to observe its current
state rather than interpreting an old receipt as the latest snapshot.

Rescheduling replaces the full policy and is allowed only before first admission,
while pending or held and without a live execution owner. It cannot move an
already-admitted occurrence. Cancellation after execution starts follows existing
owned cancellation settlement: a cancellation request is not evidence that a
remote call or handler has stopped. Do not retry external work based on that
request alone.

## Expiry and late observation

All timestamps normalize to UTC. Eligibility opens at `available_at`, including
equality. PostgreSQL production decisions use the database transaction clock;
Memory and SQLite use their store clock. Synchronize hosts that share a SQLite
database. A worker's local timer cannot override the store's decision.

`expires_at`, when supplied, must be later than `available_at`. It is an exclusive
latest admission time: observation exactly at expiry is expired. It is not a
running-task deadline and is unrelated to `lease_expires_at`.

The default `fire_once` policy permits one late admission. `skip` refuses admission
when lateness is strictly greater than `misfire_grace_seconds` (default 60).
Equality remains eligible. Expiry takes precedence over either late policy.
Expired/skipped tasks reach an explicit non-execution terminal outcome with
scheduling history. A worker must observe the queue for these transitions to be
materialized; wall-clock passage alone does not write a terminal record.

First admission ends schedule-expiry evaluation for that occurrence. Reclaiming
its lease continues the same occurrence rather than applying expiry again.
Retry-series budgets and elapsed deadlines are independent authority; moving an
unstarted first attempt does not renew its cumulative allowance or deadline.
For pending tasks, an exhausted retry-series elapsed deadline takes precedence
when schedule expiry or skip would also refuse admission: the task fails with
`elapsed_exhausted` and scheduling failure evidence. Held tasks retain their
existing hold semantics; schedule maintenance may still expire or skip them.

## Workers and inspection

Use the existing `run_task_worker` entry point. The shared worker loop combines
store next-due observations with bounded polling and admission notifications.
Missing a notification can delay discovery, but cannot lose or prematurely admit
work. Work remains FIFO by creation order among eligible candidates, not by
scheduled timestamp.

To learn when scheduled work next needs a worker without claiming it, call
`TaskStore.next_task_schedule_wakeup(query=None)`. It returns a
`TaskScheduleWakeup` (`from cayu.tasks import TaskScheduleWakeup`):

| Field | Meaning |
| --- | --- |
| `as_of` | The store clock when it observed (PostgreSQL's transaction clock; the Memory and SQLite store clock). |
| `next_available_at` | When the earliest matching pending task whose time has not come becomes claimable, or `None`. |
| `next_expiry_at` | When the earliest matching unadmitted scheduled task's `expires_at` passes, or `None`. |
| `maintenance_required` | Whether a matching unadmitted scheduled task already expired or is past its `skip` grace, so a worker's sweep must settle it now. |

`query` applies the worker's claim filters, such as a task type; `None` observes
every unattached task. Times are UTC. Measure them from `as_of` rather than from
the caller's clock. `run_task_worker` reads this observation between polls, and
Cayu Cloud's [schedule route](runtime-contracts.md#schedule) serves it for every
task to a host that wakes a sleeping application. The result is a hint and
grants no claim authority: a task it names may be claimed, rescheduled or
cancelled by the time the caller acts, and the store still decides eligibility
atomically when a worker claims. Stores that do not support scheduling raise
`NotImplementedError`.

A host that doesn't keep a worker running calls `run_task_worker_until_idle`
(or `cayu worker NAME --until-idle`) instead. It handles what is claimable,
returns once nothing is, and reports for its query when to start it again:
`next_available_at`, and in `next_expiry_at` the earliest schedule expiry or
fenced-task settle time. It also says when a person must act
(`attention_required`); see
[run due tasks and exit](project-workers.md#run-due-tasks-and-exit).

`app.list_task_schedule_events(task_id, after_sequence=0, limit=100)` returns
task-owned evidence, including before a session is attached. Pages are ordered by
sequence; pass the last sequence to read the next page. The limit is 1–1,000.
History includes scheduled/rescheduled, eligible/misfired, expired/skipped,
claimed, cancellation, execution, hold/resume, and terminal transitions as they
occur. A successful journal write is part of the native task mutation, not an
independent session-event write.

A scheduled graph member that becomes `dependency_skipped` records
`task.schedule_dependency_skipped`, including transitive dependency skips. This
is distinct from the late-policy `task.schedule_skipped` and is not a misfire or
an admission. Native stores commit the task outcome, graph evidence, and schedule
history atomically. Exact graph replay and persistent-store reopening preserve
that history without adding duplicate terminal events.

Protected HTTP routes expose the same controls:

- `POST /api/tasks/schedule/reschedule` — the typed reschedule request above.
- `POST /api/tasks/schedule/cancel` — the typed cancellation request above.
- `GET /api/tasks/{task_id}/schedule/events` — sequence-paginated history.

Task list/detail responses include nullable `schedule`. Public scheduling
responses omit private intent hashes. Mutation requests are limited to 8 KiB;
invalid bodies receive fixed diagnostics rather than echoed input. Authentication
uses the server's configured access policy; scheduling grants no additional tenant,
budget, tool, approval, or provider authority.

Custom stores must explicitly support `supports_task_scheduling` and implement
atomic creation replay, revision-fenced mutations, receipts, scheduling history,
next-due observation, and scheduling-aware lifecycle transitions. Merely persisting
`available_at` does not establish this capability. Application-facing mutations
also require the existing positive cancellation-quiescence store contract.

Storage revision 90 is a breaking writer boundary. Stop all workers and other
database writers before migrating, then restart them with binaries supporting
revision 90. Older writers do not preserve schedule revisions or admission
policy; do not mix them with scheduling-aware writers. Migration adds nullable
schedule state to existing tasks without turning those tasks into managed
schedules.

## Process reconstruction and recurrence

[`durable_followup.py`](../examples/durable_followup.py) separates the producer,
worker, and inspection commands. It records a local follow-up decision without
contacting a customer. Stop the worker before the due time and start it again
against the same database; the task remains pending until the store admits it.

For a next occurrence, the application can create a new one-shot with a
deterministic occurrence ID and explicit timestamp itself, or use a recurring
series, below. Neither keeps a session asleep or guarantees exactly-once external
side effects; `sleep_until`, below, builds the session wake on the one-shot.

### Recurring series

A `TaskSeries` from `cayu.tasks` queues one managed scheduled task per occurrence
of a `TaskRecurrence`: a five-field `cron` expression read in an IANA `timezone`,
or `every_seconds`, from `start_at`. It suits recurring work your users set up at
run time, such as a review every Monday or a report on the 1st of each month;
schedules fixed at deploy time can stay host schedules such as Cloud `[[schedules]]`.

```python
from datetime import UTC, datetime

from cayu.tasks import (
    TaskCreate,
    TaskRecurrence,
    TaskSeries,
    publish_next_occurrence,
    run_task_worker,
    series_task_handler,
)

series = TaskSeries(
    series_id="review-owner-42",
    recurrence=TaskRecurrence(
        cron="0 9 * * MON", timezone="America/Los_Angeles", start_at=datetime.now(UTC)
    ),
    task=TaskCreate(type="review", input={"owner": "42"}, labels={"owner": "42"}),
)
await publish_next_occurrence(task_store, series)

async def series_for(task):
    # The series as the application keeps it now, or None when paused or deleted.
    return await load_series(task.metadata["cayu_series"]["series_id"])

await run_task_worker(
    app,
    task_store,
    series_task_handler(task_store, review_handler, series_for=series_for),
    worker_id="worker-1",
)
```

The application keeps the series definition, for example beside the owner's
settings, and Cayu keeps its occurrences:

- Each occurrence's task id is `<series_id>@<UTC time>`, such as
  `review-owner-42@20270104T170000Z`, and its `metadata["cayu_series"]` names the
  series and the occurrence time (`task_occurrence(task)` reads both). Publishing the
  same occurrence again, also from racing callers or after a crash, returns the task
  already queued.
- `series_task_handler` publishes the next occurrence before it runs the current
  one, so the series goes on whether the handler completes, fails or its worker is
  lost. When a run ends and `series_for` returns another definition, the new one's
  next occurrence after the run is published too. The one the run published under the
  old definition is cancelled only if it isn't due yet and the new timetable doesn't
  run its time; one already due runs, and so does one at a time both timetables have. To repair a series after anything that may have stopped it, call
  `publish_next_occurrence(task_store, series, after=now)` for each active series
  when the application starts; it converges on the occurrence already queued.
- `misfire_policy` says what happens to occurrences missed while nothing published
  or ran them. `SKIP` (the default) goes on with the next future occurrence, and an
  occurrence that a worker first picks up more than `misfire_grace_seconds` (60)
  late is cancelled with `error["code"] == "series_skipped"` (`SERIES_SKIPPED_CODE`)
  and no result without running the handler. `FIRE_ONCE` runs
  one occurrence for the whole gap: the one already queued, however late a worker picks it
  up, stands for every occurrence due by then, and the next one is still ahead. For a
  series the task store keeps, the latest occurrence that comes due while a run goes on
  runs once after it. For one the application keeps, the next occurrence is already queued
  before the handler runs; picked up late, it stands in turn for every one due by then.
- A late `FIRE_ONCE` occurrence keeps its original task id and time in
  `task_occurrence(task)`. Call `await occurrence_stands_for(task_store, series, task)`
  to get the latest scheduled time it stands for (under `SKIP`, it returns the
  occurrence's own time; for a non-series task, `None`). It reads the stored first
  admission rather than the clock, so restarts and retries get the same time for the
  same series definition; if the timetable changed in between, it follows the definition
  given. For a series kept by the task store, load the definition from `task_store`:

  ```python
  from cayu.tasks import occurrence_stands_for, task_occurrence

  async def review_job_id(task_store, task):
      occurrence = task_occurrence(task)
      if occurrence is None:
          return f"manual-{task.id}"
      series_id, _ = occurrence
      stored = await task_store.load_task_series(series_id)
      if stored is None:
          raise LookupError(f"Series {series_id!r} was deleted.")
      scheduled_at = await occurrence_stands_for(task_store, stored.series, task)
      return f"{series_id}-{scheduled_at:%Y%m%dT%H%M%SZ}"
  ```
- To pause, have `series_for` return `None`: the queued occurrence is cancelled with
  `error["code"] == "series_paused"` (`SERIES_PAUSED_CODE`) and no result without
  running the handler, and nothing more is
  published. To cancel it at once instead, use `cancel_scheduled_task` on it. To
  resume, call `publish_next_occurrence(task_store, series, after=now)`; it steps
  over a future occurrence that was cancelled and queues the one after it.
- An occurrence that a misfire rule jumps to records the occurrences it jumped over,
  which were never queued, in `metadata["cayu_series"]["missed"]` as `count`,
  `first_at` and `last_at`. Nothing counts as missed before a series' first
  occurrence or while it was paused.
- Without a retry policy, a failed occurrence ends and the next one still runs. Give
  the series a `retry_policy=TaskRetryPolicy(...)` (not the template) and every
  occurrence becomes its own [retry series](runtime-contracts.md): the handler
  returns a `TaskRetryAttemptReport`, and a retryable failure queues the next
  attempt of the same occurrence while the series goes on with the next occurrence.
  Every attempt publishes the next occurrence, planning from when the store first
  admitted the occurrence, so all of them queue the same one, and an attempt that
  follows one lost before it published still publishes. An occurrence is skipped on
  every attempt when it was first admitted late and runs on every attempt when it
  was admitted on time. A paused or skipped one settles as a cancelled attempt with
  the same error. The policy can't set `max_elapsed_seconds`, because an
  occurrence is queued before it is due.
- `skipped_times` on `TaskRecurrence` controls a local time that a spring clock
  change skips: `"drop"` (the default) omits it that day, and `"shift"` moves it
  forward by the size of the gap (so 02:30 runs at 03:30 on a one-hour jump,
  deduplicated when the moved time is also matched by the rule, and omitted if it
  would land on the next local date). `skipped_times="shift"` is refused with
  `every_seconds`, and `cayu task series show ID` prints it when set. A local time
  that an autumn clock change repeats occurs once, at its first passing.
  `next_occurrence` and `last_occurrence` compute times without a store.
- Every occurrence's metadata has `cayu_series_id` set to its series id (replacing
  any value the template gives it), so `cayu task list --metadata cayu_series_id=ID`
  lists one series' occurrences, also from a Cloud Agent (`--application`);
  `cayu task show <id>` reads one. It is metadata rather than a label because a
  task's labels are the labels it runs as, which decide what it may read and who
  may see it.

#### Series kept by the task store

The built-in stores (memory, SQLite and PostgreSQL, `supports_task_series`) can also
keep the series themselves, with its paused state, so the application doesn't:

```python
state = await task_store.save_task_series(series)  # queues the first occurrence
await task_store.set_task_series_paused(series.series_id, True)
await task_store.set_task_series_paused(series.series_id, False)
await task_store.load_task_series(series.series_id)  # a TaskSeriesState, or None
await task_store.delete_task_series(series.series_id)

await run_task_worker(
    app, task_store, series_task_handler(task_store, review_handler), worker_id="worker-1"
)
```

- `save_task_series` stores the definition and, in the same transaction, queues the
  first occurrence from `start_at` (by the misfire rule). Saving an existing series
  replaces its definition and keeps its paused state and the occurrence already
  queued. `TaskSeriesState.next_task_id` names the occurrence queued last and
  `revision` goes up with every change.
- When that occurrence ends (completed, failed or cancelled, also after a lost
  worker), the transaction that ends it also queues the next occurrence. Nothing
  needs to run between the two, so a crash can't leave the series without its next
  occurrence. An older occurrence that ends later doesn't queue anything.
- Without `series_for`, `series_task_handler` reads the stored series: an occurrence
  of a paused or deleted series is cancelled with `error["code"] == "series_paused"`,
  and the wrapper
  publishes nothing itself.
- With `series_for` on a series the store keeps (for example one that reads the stored
  series and adds a pause setting of its own), the wrapper publishes nothing either: the
  store queues the next occurrence when one ends, from the definition saved by then. So
  `save_task_series(series, requeue=True)` or `reconcile_task_series` during a run leaves
  no occurrence at the old time.
- `TaskSeriesState.missed_occurrences` adds up the occurrences the series jumped
  over, and `last_missed_at` is the latest of them; `cayu task series show ID`
  prints both, with the retry policy's `max_attempts`.
- A paused series queues nothing when an occurrence ends. Resuming queues the next
  occurrence after now if nothing is queued, stepping over future occurrences that
  were cancelled. Deleting a series leaves its tasks.
- To skip one occurrence, such as tomorrow's after a person ran this week's pass by
  hand, run `cayu task series skip ID` (`--task TASK_ID` for an occurrence other than
  the one queued now) on a local store, a running server (`--server-url`) or a Cloud
  Agent (`--application`). `cayu task cancel` refuses a managed schedule; `skip`
  reads the occurrence's schedule revision from the task and sends the
  revision-fenced cancellation (`POST /api/tasks/schedule/cancel`, above). The
  cancellation ends the occurrence, so the series queues its next one in the same
  transaction, unless it is paused, and the skipped time is never queued again: saving
  the series with `requeue=True` steps over it, unlike an occurrence the series
  withdrew itself. An occurrence a worker is running is asked to stop, and the series
  goes on once it has stopped. Only the occurrence queued now exists as a task, so
  one further ahead can't be skipped until it is queued.
  When an answer is lost, the error names the occurrence: rerun with `--task TASK_ID`,
  which reads it as already cancelled, since a plain rerun would skip the next one.
  An occurrence fenced after its worker was lost is refused, since settling it may
  still run it again.
- `list_task_series(limit=..., offset=...)` lists stored series by id. From the
  command line, `cayu task series list`, `show ID`, `pause ID`, `resume ID` and
  `delete ID` do the same on a local store (`--sqlite`, `--postgres` or the
  project's), a running server (`--server-url`) or a Cloud Agent (`--application`),
  with `--json` for scripts. The server serves them at `GET /api/task-series`,
  `GET /api/task-series/{series_id}` and `POST /api/task-series/{series_id}/pause`,
  `/resume` and `/delete`; changing a series needs full access, and a caller whose
  task reads are scoped to labels is refused, since a series spans every task it
  queues. An Agent whose Cayu predates these routes answers with an error that points
  to `cayu task list --metadata cayu_series_id=ID`.
- The web app `cayu new` writes for an Agent's operators shows the stored series on
  its Task runs page, from `GET /app/task-series` in the project's generated routes:
  each series' timetable, whether it is paused, its next occurrence with its task, and
  its last run followed through its retries with how it ended. A role that may change
  things pauses and resumes a series there.
- Storage revision 161 adds the `cayu_task_series` table. It is breaking: an older
  worker could end an occurrence without queueing the next one, so stop older
  workers and run `cayu storage migrate --acknowledge-breaking 161` before starting
  this version.

#### Series that follow the application's configuration

When the schedule comes from configuration rather than from users, call
`reconcile_task_series` each time a process starts, for example before
`run_task_worker` in the worker's entrypoint:

```python
from cayu.tasks import reconcile_task_series

done = await reconcile_task_series(
    task_store,
    [nightly_report_series, weekly_audit_series],  # everything turned on now
    prefix="my-app.",
)
```

It makes the stored series whose ids start with `prefix` exactly the ones given:

- A missing series is created.
- A changed one is saved and its queued occurrence moves: the one queued under the old
  definition is cancelled and the first occurrence of the new one after now is queued,
  in one transaction. `save_task_series(series, requeue=True)` does this for one series;
  a plain `save_task_series` leaves the queued occurrence, so a new time would take
  effect one run late.
- A stored one that isn't given any more is retired: deleted, with its queued occurrence
  cancelled (`delete_task_series(series_id, withdraw_queued=True)` for one series). To
  turn a series off from configuration, leave it out.
- One that changed nothing writes nothing. A series someone paused stays paused, and
  resumes on the new timetable.

By default, an occurrence that is already due, claimed or running finishes as it is,
and the series follows the new definition when it ends: with `SKIP` a worker that
first picks it up later than `misfire_grace_seconds` cancels it without running it,
and with `FIRE_ONCE` it runs. One a person put on hold stays held. One a
person rescheduled stays where they put it, unless its task changed, its time left the
timetable or an earlier time joined it. A person's
cancellation of one occurrence is kept too: that time isn't queued again.

Pass `withdraw_due=True` to `reconcile_task_series` (or to
`save_task_series(series, requeue=True, withdraw_due=True)`, which raises `ValueError`
without `requeue=True`) to also cancel a due occurrence that no worker has ever claimed
when its time is no longer on the new timetable or its series is retired. A due
occurrence whose time the new timetable still has stays even when only the task
template changed, so a changed input never loses a run, and one that was claimed,
given back by a worker or put on hold stays as it is. Withdrawal runs in the same
store transaction, so reconciliation won't withdraw an occurrence a worker claimed
first. If the series is retired before `series_task_handler` checks it, the wrapper
still cancels the occurrence without running the handler.
`done.withdrawn` lists every occurrence task id the call cancelled, due or not.

A cancelled occurrence keeps its task, with `error["code"]`
`task_series_occurrence_withdrawn`, so its id is taken. When the same time is queued
again, the new task's id gets a number: `my-app.report@20270104T170000Z-2`. Read the
series and time with `task_occurrence(task)` rather than from the id.

The whole call is one transaction, so a process lost halfway changes nothing. Several
processes may reconcile at once: calls for one prefix take turns and settle on one queued
occurrence per series. Two releases with different configuration, as in a rollout, don't
merge: the last one to call decides. Give an `every_seconds` series a fixed `start_at`. It anchors the
interval, so one taken from the current time moves the timetable at every start. For a
`cron` series any past `start_at` gives the same times, and one still ahead holds the
series back until then, the occurrence already queued included.

## Let an agent sleep and continue later

Three kinds of waiting look alike but differ in what survives a crash:

| Wait | How | What stays alive | After a crash |
| --- | --- | --- | --- |
| Live blocking wait | `exec_command` running `sleep 600`, at most 600 seconds | the worker, runner, command and environment | lost |
| Durable one-shot self-wake | the `sleep_until` tool | nothing | the same session continues on time |
| Recurring schedule | a `TaskSeries`, the application creating each next one-shot task, or a host schedule such as Cloud `[[schedules]]` | nothing | the next occurrence, already queued before the current one ran |

`SleepUntilTool` is opt-in; its wakes run in the application's task worker
(`cayu worker`, which with PostgreSQL stores needs `cayu[postgres]`, plus
`cayu[server]` to also run `cayu serve`; see
[named workers](project-workers.md#run-a-named-worker)). Register it on the agents
that may schedule their own continuation; registration refuses it unless the application has a task store that
supports scheduling and declares bound and parked interrupted-task handoffs
(`supports_bound_interrupted_task_handoffs` and
`supports_parked_interrupted_task_handoffs` on the store's own class). The built-in
memory, SQLite and PostgreSQL stores do:

```python
from datetime import timedelta
from cayu.tools import SleepUntilTool

app.register_agent(agent, tools=[SleepUntilTool(max_sleep=timedelta(days=7))])
```

`KnowledgeReviewWaitTool` (`await_knowledge_review`) sleeps the same way, with the same
requirements, while a person is asked about knowledge the model was shown
([knowledge checks](memory-foundation.md)). It may also wake early: a wake tool can
define `async may_wake_early(arguments, *, app) -> bool`, and `reconcile_session_wakes`
asks it with the sleeping call's stored arguments, which are the model's, so the tool
verifies them before reading anything. When it says yes, the wake gets an early attempt
(`cayu-session-wake-<wake id>.129` onwards, available at once, not listed by
`session_wake_attempts`) that asks again and delivers it like the deadline's attempt,
which stays and later finds the call answered. An early attempt for a tool without the
hook, or one it refuses, fails as not due and leaves the call asleep. Parents a crash
left waiting on an early-woken subagent continue at its deadline. A release without
early wakes fails such a task as malformed and wakes the session at its deadline.

The model passes exactly one of `duration_seconds` or `until`, an ISO 8601
timestamp with an offset. The application clock turns it into one UTC deadline
once. A deadline further away than `max_sleep` (30 days by default), a missing
offset, or a non-finite or non-positive duration is refused as an error result. A
deadline that has already passed, including exactly now, returns at once.

For a future deadline the runtime parks the call before the tool runs, as its own
`pending_wake` pause opened under the `wake-open:{wake_id}` receipt. It then creates
task `cayu-session-wake-<wake id>` of type `cayu.session-wake.v1`, due at the
deadline, and interrupts the session with `interruption_type="wake_scheduled"`.
Creating that task is idempotent: a retry or a racing reconciliation converges on
the same task. No worker slot, lease, process or provider stream is held while
the session sleeps.

`run_task_worker` runs wake tasks itself, beside the application's handler, so no
handler needs to know about them; a worker whose `query` leaves out their type does
not claim them. When it starts, and then on its expired-lease reclaim cadence, it
runs `reconcile_session_wakes(app)`, which gives every open wake a live attempt; a
damaged session is logged and skipped. When the store makes the task due, the
runtime closes the wake once under `wake-close:{wake_id}`, resolves the original
`sleep_until` call with a fixed timer result (`status`, `wake_id`, `requested`,
`deadline`, `deadline_resolved_at`) and continues the same session to its next
pause or end. The continuation's `session.resumed` event carries
`interruption_type="wake_scheduled"`, so supervision and Cloud never count it as a
person's answer. No user message is added, and the call and its result stay in
provider order. Other tools from the same round run then, after the deadline,
against the limits and budget projection made when the round paused.

"Continues once" holds across failures: the continuation is claimed and
published exactly once, and duplicate, late or competing deliveries settle as
`already_delivered` without calling the model again. A delivery that fails (for
example a missing provider, a changed execution profile, or application and
store clocks more than five minutes apart) fails only that attempt task, whose
error stays on the task, and schedules the next attempt after 30 seconds,
doubling to at most an hour. Attempts continue for `SESSION_WAKE_RETRY_WINDOW`
(24 hours), counted from the deadline or, if no worker ran the first attempt on
time, from when one did; an attempt whose worker lost its lease or was fenced is
replaced too. After the window, each reconciliation pass logs one warning naming
the spent wakes, and you continue the session directly. A crash during the woken
continuation itself, after the call received its result, leaves the session
`running` and its attempt fenced, which Cloud task health shows. After
`app.recover_abandoned_sessions()` the session is `interrupted` with no pending
action, and an ordinary `resume` continues it. The sleeping call keeps its one
timer result, and the wake never continues the session a second time.

If the process dies while another tool from the woken round runs, that tool has
started with no result and cannot be run again safely. Until it is settled, the
recovered session still waits on its wake; when the attempt died with its worker,
`reconcile_session_wakes` replaces it on the worker's reclaim cadence. The next
attempt settles as `manual_recovery_required` without running the tool again, no
further attempt is created, and the session's pending action is a
`manual_recovery` naming that tool's `tool_call_id`. A task that owns the session
is then handed off unparked, for whoever settles the tool. Settle
it with `app.recover_user_input(UserInputRecoveryRequest(...))`, giving the
sleeping call's accepted timer answer (`answer` and the wake's `resolved_by`, as the
delivery sent them) and the tool's verified outcome. A subagent from the woken
round that pauses for a person is an ordinary delegated action: the wake has
already delivered, and the round continues when the subagent ends. A wake's id is the
`wake_id` of its pending action, from
`app.session_store.query_pending_actions(PendingActionQuery(kind=PendingActionKind.WAKE))`
(both in `cayu.sessions`), and the `wake_id` in its `session.interrupted` event's
`wake` payload. These helpers are public in `cayu.tasks`:

```python
from cayu.tasks import deliver_session_wake, session_wake_attempts

for attempt in await session_wake_attempts(app, wake_id):
    print(attempt.input["attempt"], attempt.status, attempt.error)
await deliver_session_wake(app, session_id=session_id, wake_id=wake_id)
```

A wake never resumes before its deadline.

Once an interruption of a sleeping session is admitted, it cancels the wake's
pending attempts, whether or not the caller reads its events, and closes the
sleep in the same atomic step that stops the session, even while the sleep is
still opening. Deleting the session cancels the attempts too. A wake attempt that
runs anyway finds the pause closed, settles as `closed`, and leaves the session
alone. A delivery whose continuation stops before the call gets its result (for
example, its environment cannot reconnect) fails that attempt, and the next
attempt retries it.
`resume`, `fork` and `resolve_user_input` refuse a sleeping session.

A sleep is not a request for anyone's input. Inside the runtime its pending action
has kind `wake`, no `attention_id`, and `wake_at`; the inbox, human-attention
notifications, user-input queries and the server's `/api/pending-actions` never
list it, and the session's status stays `interrupted`. Cayu Cloud activity reports
it as `waiting_for.kind = "wake"` with `wake_at` and no content. Sleep time is left
out of run-scoped `RunLimits` and budgets, and of a run-default execution deadline,
as a human wait is. Session-scoped limits (`RunLimits(scope="session")`) stay
wall-clock, so a long sleep spends them. The session keeps its original execution
profile; reconstructed applications need stable provider and tool identities, as
for any resumed pause.

`sleep_until` declares `ToolEffect.NONE`: the runtime schedules the wake before the
tool runs, and `run` itself only reports a refusal or an already-passed deadline,
so replaying it after a crash is safe. A tool policy that should gate sleeping
names `sleep_until` rather than relying on its effect.

This version writes checkpoint schema 12 for every session it touches, sleeping
or not. An older runtime refuses those sessions as
`checkpoint_schema_version_too_new` instead of misreading them, so rolling back
across this version is not supported (see
[checkpoint versions](runtime-contracts.md)).

`sleep_until` sleeps top-level sessions, sessions a task worker runs under a task,
and subagents (see [sleeping in a subagent](#sleeping-in-a-subagent)). These cases
don't sleep, and the call returns an error result saying it did not pause, so the
model can continue without waiting:

- a round that paused for approval first, including approval of `sleep_until`
  itself: the approved round runs, and `sleep_until` reports that it did not pause
  (not supported yet);
- a task-backed run that no task worker owns, such as
  `app.run(RunRequest(task_id=...))` without `task_worker_id`, and an admitted work
  attempt: nothing would hand such a task off parked, so its wake could never
  continue it. Run the task from a worker instead. The same holds for a foreground
  subagent whose chain of waiting calls such a run owns;
- a foreground subagent of a task-owned parent whose waiting call runs inside an
  approval or answer still being carried out: that continuation keeps the authority
  it was resolved with, so the wake could not continue it under the task's claim;
- a foreground subagent more than eight calls below its top session, deeper than
  the runtime follows a chain to check who owns it. Chains that deep that wait on a
  person behave as they always have.

The environment follows its ordinary lifecycle while the session sleeps; in-memory
process state is not kept.

### Sleeping inside a task

A session that a worker runs under a task (`RunRequest(task_id=task.id,
task_worker_id=..., task_lease_expires_at=...)`, see
[project workers](project-workers.md)) can sleep too. Its handler returns
`TaskHandlerOutcome.SESSION_INTERRUPTED` when the run ends interrupted, as for
any pause. The worker then hands the task off **parked** on the wake (a session
waiting on an external event parks its task the same way; see
[Waiting inside a task](external-event-waits.md#waiting-inside-a-task)):

- The task stays `running` with no worker and no lease, and nothing renews or
  expires while it sleeps. Its handoff receipt names the wait
  (`TaskInterruptedHandoffReceipt.request.parked`, a `TaskParkedWait` with kind
  `session_wake` and the wake id), and the `task.interrupted_handoff` event
  carries `parked_wait_kind` and `parked_wait_id`.
- No continuation scan claims a parked task, so a worker with a
  `recovered_interrupted_task_handler` doesn't keep claiming it, back it off, or
  fail it as unproductive. Only its wake claims it, through a bound claim that
  presents the same wake; a claim presenting any other wait, or none, is refused.
- When the wake is due, its attempt claims the task, gives the sleeping call its
  timer result and continues the session under the task. The task completes or
  fails with the session, or parks again if the session sleeps again. If the
  worker that ran the session hasn't handed the task off yet, the attempt waits
  up to five seconds for it and is otherwise retried like a failed one.
- A worker lost before its handoff is recovered as usual once its lease
  expires, and the recovered handoff is parked too.
- `run_task_worker` runs `reconcile_parked_handoffs(app)` (public in
  `cayu.tasks`) at start and on its expired-lease reclaim cadence, beside
  `reconcile_session_wakes`. It lists parked handoffs
  (`TaskStore.list_parked_interrupted_task_handoffs`) and releases each one whose
  session no longer waits on that wait: the sleep was interrupted, even while its
  worker was still handing the task off, or the woken round was left for manual
  recovery. The release claims the handoff with its own wait and hands the task
  off again for what the session waits on now, so no parked task is left without
  a trigger.
- `run_task_worker_until_idle` treats a parked task as not ready: it doesn't
  set `continuations_pending` for it, and `next_available_at` reports the wake
  through its ordinary delayed wake task.

How the parked task meets task policy:

| | While parked, and when the wake continues it |
| --- | --- |
| Lease | None while parked. The wake's continuation holds its own lease, renewed like any claim. |
| `TaskRetryPolicy` | Applies to the owning task only. A failed wake attempt is retried as a wake, never as an attempt of the owning task. |
| `max_tasks` | The wake task counts as one task. The continuation it runs is part of the owning task and is not counted again. |
| Schedule policy | Expiry and `skip` apply only to pending tasks, so a running parked task never expires. The wake task uses the default `fire_once` policy and runs late rather than not at all. |
| Cancellation | `cancel_task` cancels a parked task at once, since no worker holds it. When its wake is due, the wake finds the task ended and stops the sleep instead of continuing the session without it. A task whose worker died before parking it, or whose wake's continuation died, is cancelled by the next worker once that lease expires. |
| Interrupting the session | Cancels the wake's attempts. On its reclaim cadence, a worker's `reconcile_parked_handoffs` finds the task parked on the closed sleep and hands it off unparked, so a `recovered_interrupted_task_handler` gets it like any interrupted task. |
| Deleting the session | Refused while the task still runs, as for any session whose task is active, so the parked task is never left without its session. Cancel the task first, which settles a parked task at once, then delete the session; deletion cancels the wake's attempts. |

### Sleeping in a subagent

A subagent sleeps exactly like a top-level session: the same `pending_wake` pause,
receipts and wake task, named by the subagent's own session.

- **Foreground subagent.** The parent's `subagent` call waits on it, as it waits on
  a subagent that asks a person. The parent stops with
  `interruption_type="waiting_on_child_action"`, its `session.interrupted` event and
  `delegated_action` reference name the subagent and its wake (`action_kind="wake"`,
  `action_id` the wake id), and no result reaches the parent's transcript. When the
  wake is due, it continues the subagent's call; once the subagent ends, the
  parent's original call receives its result and continues, once. This holds for
  nested subagents too, from the leaf upward. A subagent that sleeps again or asks a
  person after waking refreshes the parent's reference through
  `session.delegated_action.updated`. A parent waiting on a sleeping subagent, at
  any depth, waits on no person: the server's pending-action API leaves it out (its
  `total_count` is `null` while any delegated action is pending), and Cloud reports
  the parent `running` with a `waiting_for` item of kind `delegated_action` naming
  the subagent, whose own row has the `wake` item with `wake_at`. Stopping the
  parent closes its call; the subagent
  still wakes and ends, and the parent is not revived. Stopping the sleeping
  subagent cancels its wake, and the parent's call receives the subagent's
  interrupted result.
- **Background and durable subagents.** The parent doesn't wait. `subagent_result`
  reports a sleeping subagent as not finished, with `status="sleeping"`,
  `retrieval_status="not_ready"`, `is_error=false` and `wake_at`; waiting on it
  waits as on a running subagent, and so does one still at work after its wake. A
  sleeping subagent whose wake ran out of retries
  is reported `status="needs_recovery"` with `is_error=true`; continue it with
  `deliver_session_wake`. A foreground subagent in that state is not surfaced yet:
  as for a top-level sleep whose retries are spent, its parent still reports a
  wake, so only the `reconcile_session_wakes` log names it. A durable subagent's queue task still ends when it
  pauses, and the wake continues it outside the queue.
- **A parent a task owns.** When a worker runs the parent under a task and its
  foreground subagent sleeps, the worker parks the parent's task on the subagent's
  wake: the handoff's `TaskParkedWait` names that wake and the subagent
  (`session_id`). The wake's attempt claims the parent's task through the same
  bound claim, continues the subagent and then each parent up the chain under that
  claim, and the task completes, fails or parks again with its session; a subagent
  that sleeps again parks it on the new wake. Only an
  attempt holding that claim continues the chain: while the task's session waits on
  the subagent's wake, parked or claimed, any other delivery of a subagent's ending
  (another process's side-effect sweep, for example) acknowledges it and leaves the
  parent to the attempt, so nothing stays claimable for a sweep to retry. If an
  attempt dies after a subagent ended and before the calls above it continued, the
  task stays parked on that wake, also across an ended middle subagent of a nested
  chain; once the dead claim expired and no attempt is live,
  `reconcile_parked_handoffs` gives the wake a new attempt, which continues them. It
  logs a wake whose retry window is spent; continue that one with
  `deliver_session_wake`. The task is handed off unparked instead once its own call
  was stopped (interrupting the parent), the subagent's sleep was stopped, or its
  woken round, or a subagent it ran, waits on a person. Cancelling the task stops the chain when the wake
  is due: every waiting call in the chain and the subagent's sleep are stopped, and
  none runs another model turn. If the subagent had already woken and its attempt
  died, `reconcile_session_wakes` stops the chain's open calls once the task has
  ended. Deleting the sleeping subagent is refused while
  the task runs. A worker that dies inside the woken subagent's own model call or
  tool leaves the subagent to the recovery any subagent needs after its process
  died.

#### Upgrading to storage revision 137

Revision 137 adds the index that keeps parked handoffs out of the continuation
scan, and it is a breaking writer boundary: a worker from an older version would
claim parked tasks. Before you start this version:

1. Stop every worker and server running an older version.
2. Back up the database. `cayu storage migrate` keeps a SQLite backup by default.
   On PostgreSQL, take an application-consistent backup first and pass exactly one
   of `--backup-sha256 SHA256`, `--backup-managed` (an RDS snapshot, or an
   RDS or other provider's point-in-time target) or the explicit operator waiver
   `--waive-backup`; see [backup authority](session-store-targets.md#backup-authority).
3. Run `cayu storage migrate`. On an existing database, acknowledge each breaking
   revision it applies with `--acknowledge-breaking`, including
   `--acknowledge-breaking 137`; the command names any it still needs.
4. Start the new workers.
