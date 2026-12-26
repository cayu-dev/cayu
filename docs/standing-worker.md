# Serve several standing inboxes

Use `run_standing_worker` when one application serves several
[standing agents](standing-agents.md). It runs a continuous task worker per
inbox. Each uses its registration's task type and readiness order, so a slow
turn in one inbox leaves the other inboxes free to work.

In a [named worker](project-workers.md), register the inboxes on the app
that the worker receives. This example assumes the app factory has already
registered the three agent definitions and their tools. Give each store and
caller boundary a stable scope and use it on both sides of enqueue.

```python
from cayu.standing import StandingScope, register_standing_agent
from cayu.standing_worker import run_standing_worker


async def serve(app, stop):
    scope = StandingScope("desk-tasks", "desk-sessions", "operator", "desk")
    # Match the native worker’s one-second idle poll interval.
    retry_seconds = 1.0
    agents = [
        register_standing_agent(app, name, scope=scope, defer_seconds=retry_seconds)
        for name in ("editor", "writer", "reader")
    ]
    await run_standing_worker(app, agents, stop=stop, session_wakes=True)
```

Increase `retry_seconds` for longer worker cycles as described in the registration
guide. If the factory already registers the inboxes, pass those objects directly.
Use a distinct task type per inbox and retain its task, step and session stores.
For example, enqueue a first message with
`await agents[0].enqueue(app, thread_key="draft", event_id="open", text="Review")`.
Keep event IDs stable across delivery retries and unique across threads.

## Timers and ownership

Enable `session_wakes` when this worker should also claim the application's
entire [sleep_until queue](task-scheduling.md#let-an-agent-sleep-and-continue-later).
Wake tasks identify a session in their input and have no agent claim filter.
Use dedicated application stores. Omit the option if another worker owns
that queue. Other inboxes, reminders and ordinary tasks keep their own workers.
Native store maintenance still runs.

Use the continuous worker command without `--until-idle`. Each start assigns
fresh worker IDs and includes the hosted run identity when available. The
default leaves settlement to the native worker policy, including confirmed
Cloud worker exits. For a single local owner, pass
`reconcile_abandoned_after_s=0` only when the previous process is known to
have stopped and no other worker can claim these queues. Run with
`--processes 1` in that mode. Lease expiry alone cannot prove the old process
stopped. Restartable inbox tasks follow the registration's restart cap or
the native worker cap. A replay can still need investigation when proof is
missing. See [worker recovery](standing-agents.md#recover-a-worker).

Set `stop` to drain in-flight handlers. The return value counts handled tasks,
including deferrals and wake attempts. Check the standing task's completion
proof for the outcome of a message. Cancelling the entrypoint cancels and
joins its workers. A worker failure stops its siblings and propagates through
the task group.
