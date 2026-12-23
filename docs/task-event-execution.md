# Event identity and execution budgets

Task events share an immutable attempt budget and execution deadline across
resubmissions and native retry successors. Built-in stores enforce admission
atomically; workers enforce execution and retain ownership through cleanup.

## Contract

An event is a logical operation, while a task is one admitted attempt. A retry
key identifies the event. Its first admission fixes the event's start time and
budget. Resubmitting, restarting a worker, and creating a retry-series successor
must preserve that identity and may not reset its deadline.

Equal payloads do not establish identity. `TaskCreate.event_id` explicitly names
an event within its task type and authenticated actor (trust, subject, tenant). The conventional string `input.event_id` supplies
the same identity when a caller has already included it. An explicit `retry_key`
overrides this derivation. Independent operations use different event IDs even
when their payloads match. An ordinary root with no event identity gets its own
identity; the runtime cannot identify an undisclosed relationship between jobs.

An event without a declared budget or retry policy gets
`DEFAULT_TASK_RETRY_BUDGET`: three attempts and no elapsed limit. The attempt cap
stops a sweeper that keeps re-creating a task for the same event; how long one
handler may run stays with the worker's `execution_timeout_s`. A declared
`max_elapsed_seconds` bounds the whole event, queue time included. There is no
universal runtime limit. A workload may explicitly use
`TaskRetryBudget.unlimited()`. Managed schedules, session-owned continuation and
verified-work contracts retain their own ownership contracts; they must not be
silently reclassified as unrelated root events.

## Enforcement and visibility

The event deadline bounds the admitted operation, not just later admissions.
Workers consult store-authoritative time during dispatch and renewal, request
cancellation at the deadline, drain owned execution, and retain cancellation
ownership until cleanup is proved. Human waits do not reset the event deadline.
A stopped worker cannot certify cleanup; recovery retains that distinction.

When a task resumes an existing session or settles its human wait, the runtime
stores the event deadline on that session before continuing. A later process
enforces the retained bound while that event has unfinished work, including
when an explicit replacement deadline is requested. After a session turn ends without a pending approval or user-input request,
a different event may continue it under its own budget, or an explicit deadline
may start a new turn outside a task. This restores the session deadline that
preceded the settled event; it never resets the same event or extends an
unrelated session deadline. Stale continuation requests do not change the stored deadline.

Deadline exhaustion is persisted independently of a later create request.
Idle-worker reconciliation covers pending or paused work; active owners observe
the same terminal event state. Attempt exhaustion is recorded after the final
admitted attempt finishes unsuccessfully, rather than on a hypothetical next
submission. No running attempt is falsely marked stopped because the admission
counter has reached its limit.

A worker whose `execution_timeout_s` is longer than a claimed task's event budget
logs a warning once per task type, because that handler can never use its full
limit; the budget still applies. When the elapsed budget ends a task, its
cancellation or failure payload keeps the `event_elapsed_exhausted` code and adds
a message with the budget's length and how to declare a longer one. Cayu 0.16.0
gave undeclared events a 1,800-second elapsed limit; events admitted then keep it,
and the warning and the payload's message say so.

The event record exposes the fixed policy, deadline, counts and terminal reason.
Task inspection exposes its event association. In-memory, SQLite and PostgreSQL
implement the same atomic admission and terminal-state contract. A storage
revision fences older workers that would ignore event execution deadlines.

## Dispatching restartable roots

After the store acknowledges execution start and access checks pass, the worker
checks the opened claim and event together before invoking the handler. This
applies to unattached, unscheduled restartable roots, including their first
dispatch and later dispatches after a delay. An active event can use its last
admitted attempt. A cancellation request, a lost lease or a closed event
prevents dispatch. A change after the store decision can race with invocation.
Workers continue to monitor cancellation and event expiry during renewal.

Custom task stores claiming `supports_task_event_execution` for these roots
must implement `check_claimed_task_event(opened)`. Return the current task and
event as detached snapshots from one atomic operation. Match the task, worker,
claim generation, start marker and invocation. After acquiring the locks,
check the current lease against store ownership time and persist any expiry
using event time. A renewal of the same generation may change the lease.
Raise `TaskClaimLost` on supersession or an expired lease that would otherwise
permit dispatch. Return a confirmed cancellation or closed event for cleanup.

Adapters must forward the whole operation to the store that owns both records.
Separate reads can race. The default raises `NotImplementedError` and the worker
handles it as a failure, acknowledging the opened execution without calling
the handler.

## Proof

`tests/core/test_task_event_execution.py` covers identity, concurrent admission,
shared successor capacity, restart, active hangs, cancellation cleanup, paused
work, scheduled expiry, unlimited execution, and durable terminal reasons across
the three built-in stores. `tests/core/test_continuation_deadlines.py` verifies
that approval and user-input renewal cannot extend an event deadline.

Revision 133 fences older workers. Tasks admitted before this revision retain
their existing contracts; migration does not assign retroactive event deadlines.
Historical admission counts are retained separately as `legacy_attempts`, because
those tasks lack terminal event accounting. New attempts inherit the existing
policy; their final failure can close admission without claiming that historical
work has stopped. Omitted budgets inherit the first admission policy; an explicit
different budget is rejected.
Event records survive task retention, preserving deduplication and terminal
exhaustion evidence.
