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

Omit `deployment` for native admission. Pass `deployment="strict"` to `register` to refuse direct
tool or implementation changes before election. For reviewed changes, enroll from the first turn.

Before approving a build, inspect the actual first request with the same scope, thread key,
user message and agent defaults. The session ID can affect the budget and the agent can
select an environment. Inspection does not create a session.

```python
from cayu import Message, RunRequest
from cayu.standing import StandingDeployment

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
    return register(app, retry_seconds, deployment=approved)
```

Pin the reviewed fingerprint and ordered catalogue in the build. The host supplies the
approval and a sourced actor independently of incoming tasks. Keep `additions` cumulative
across revisions. Include only names still in the catalogue, in registration order.
If one revision added `write` and the next adds `list`, use `("write", "list")`
so threads can skip versions. Cayu filters out names already in each thread's catalogue.

Workers share a private durable registry with async `load` and atomic `compare_and_set`.
The async context manager `lease(deployment, event_key)` must authorize both and yield a
synchronous predicate that checks whether approval is current. Hold the revision and
enrollment stable through commit. Revocation must wait for in-flight commits.

Changes require the enrolled root's exact last completion, no pending actions or queued input,
and stable direct tool identities. Additions require the all-registered-tools exposure policy.
Hosted, discovered, targeted, proposal, environment and MCP tools are unsupported here.
