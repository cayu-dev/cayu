# Restart tests

A Cayu agent that pauses for an approval or a user's answer usually resumes in a
different process: a server worker, a CLI command, or the next deploy. Test that
directly. `cayu.testing.RestartHarness` runs your application factory, stops it,
and builds a fresh application on the same durable stores, so a test reads like
the real sequence of processes.

## The pattern

1. Build the app from its factory and run until the session pauses.
2. Restart: close that app and build a new one from the factory on the same stores.
3. Approve, deny, or answer the pending action from the new app.
4. Check that the protected tool ran exactly once.

```python
import asyncio

from cayu import AgentSpec, CayuApp, Message, RunRequest, Tool, ToolEffect, ToolResult, ToolSpec
from cayu.providers import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.testing import RestartHarness
from cayu.tools import ToolPolicy, ToolPolicyDecision, ToolPolicyResult

REFUNDS = []  # Stands in for the payment service, which outlives every process.


class IssueRefund(Tool):
    spec = ToolSpec(
        name="issue_refund",
        description="Refund an order.",
        input_schema={
            "type": "object",
            "properties": {"order_id": {"type": "string", "maxLength": 256}},
            "required": ["order_id"],
        },
        effect=ToolEffect.IDEMPOTENT,
        max_terminal_payload_bytes=64 * 1024,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="issue_refund", behavior_version="1", implementation_version="1"
        ),
    )

    async def run(self, ctx, args):
        if len(args["order_id"]) > 256:
            return ToolResult(content="Input exceeds the 256-character limit.", is_error=True)
        REFUNDS.append(args["order_id"])
        return ToolResult(content=f"Refunded {args['order_id']}.")


class RefundsNeedApproval(ToolPolicy):
    @property
    def execution_profile_identity(self):
        return ExecutionProfileBehaviorIdentity(
            name="refunds-need-approval", behavior_version="1", implementation_version="1"
        )

    async def authorize(self, request):
        if request.tool_name == "issue_refund":
            return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL)
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


def build_app(*, provider, session_store, task_store) -> CayuApp:
    app = CayuApp(session_store=session_store, task_store=task_store)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="refunds", model="scripted-model"),
        tools=[IssueRefund()],
        tool_policy=RefundsNeedApproval(),
    )
    return app


def call(name, arguments):
    return [
        ModelStreamEvent.tool_call(name=name, arguments=arguments),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def final(text):
    return [ModelStreamEvent.text_delta(text), ModelStreamEvent.completed()]


def test_refund_survives_restart_before_approval(tmp_path):
    async def scenario():
        async with RestartHarness(
            build_app,
            store_dir=tmp_path,
            model_script=[call("issue_refund", {"order_id": "A-1"}), final("Refunded.")],
        ) as harness:
            paused = await harness.run(
                RunRequest(
                    agent_name="refunds",
                    session_id="refund-A-1",
                    messages=[Message.text("user", "Please refund order A-1.")],
                )
            )
            [approval] = paused.pending_approvals
            assert REFUNDS == []

            await harness.restart()
            done = await harness.approve(approval, actor="ops@example.test")

            assert done.completed
            assert done.final_text == "Refunded."
            await harness.assert_tool_ran_once("refund-A-1", "issue_refund")
            assert REFUNDS == ["A-1"]

    asyncio.run(scenario())
```

The factory is called with `provider=`, `session_store=` and `task_store=`. The
`build_app` that `cayu new` generates accepts those keywords, so a generated
project passes it as is. For any other factory, pass a small function that
forwards those three values.

`model_script` is the whole conversation, as `ScriptedModelProvider` batches.
Each generation gets a fresh provider that starts at the first turn the earlier
ones did not use. `harness.model_requests` holds every request across
generations and `harness.remaining_model_turns` counts what is left.
The class itself, for a test without the harness, is
`from cayu.testing import ScriptedModelProvider`; `cayu.evals` has it too.

## What each call does

| Call | Effect |
| --- | --- |
| `await harness.run(request)` | Runs a `RunRequest` (or `ResumeRequest`) until the session completes, fails or pauses. |
| `await harness.restart()` | Closes the app (`aclose()`), then the stores the harness opened, and builds the next generation. |
| `await harness.kill_during_model_call(request, turn=1)` | Runs `request` in a spawned child process, kills it with `SIGKILL` during that model call (after the call is recorded, before it answers), and builds the next generation. |
| `await harness.kill_at_event(request, event_type, occurrence=1)` | Runs `request` in a spawned child process, kills it with `SIGKILL` through an event sink right after that event is stored, and builds the next generation. |
| `await harness.approve(action, actor=...)` / `deny(...)` | Resolves a pending tool approval through `resolve_tool_approval` and runs on. |
| `await harness.answer_user_input(action, answer)` | Answers a pending `ask_user` question through `resolve_user_input` and runs on. |
| `await harness.resume(session_id, messages=[...])` | Continues the conversation with new messages. |
| `await harness.pending_actions(session_id)` | Lists durable pending actions, as the server's pending-action route does. |
| `await harness.assert_tool_ran_once(session_id, tool_name)` | Fails unless the durable history shows exactly one start of that tool and its completion. |

`action` is a pending action from a step's `pending_approvals` or
`pending_user_inputs`, or a session ID when that session has exactly one action
of that kind. Every call returns a `RestartStep` with the session's durable
`status`, `pending_actions`, the step's `events` and its `final_text`.

`assert_tool_ran_once` checks what Cayu dispatched. A real service also needs
its own idempotency key and record; assert on that too.

## Controlling time

Pass `clock=` (a callable returning a timezone-aware `datetime`) to move time
forward for scheduled work, leases and expiry checks across restarts. The
harness forwards `clock=` to `open_application_stores` for every generation, so
the task store advances with the rest of the stores while companion stores such
as `app.task_step_store` stay attached. The factory's signature does not
change: pass the same function to `CayuApp(clock=...)` inside the factory when
the application itself should read that clock.

```python
import asyncio
from datetime import UTC, datetime

from cayu import CayuApp
from cayu.tasks import TaskCreate, TaskQuery, TaskRecurrence, TaskSeries
from cayu.testing import RestartHarness


def test_scheduled_occurrence_is_claimed_after_clock_advances(tmp_path):
    now = [datetime(2026, 1, 5, 8, 55, tzinfo=UTC)]

    def clock() -> datetime:
        return now[0]

    def build_scheduled_app(*, provider, session_store, task_store) -> CayuApp:
        app = CayuApp(session_store=session_store, task_store=task_store, clock=clock)
        app.register_provider(provider, default=True)
        return app

    series = TaskSeries(
        series_id="daily-digest",
        recurrence=TaskRecurrence(cron="0 9 * * *", timezone="UTC", start_at=clock()),
        task=TaskCreate(type="daily-digest"),
    )

    async def scenario():
        async with RestartHarness(
            build_scheduled_app,
            store_dir=tmp_path,
            clock=clock,
        ) as harness:
            app = await harness.start()
            await app.task_store.save_task_series(series)
            assert await app.task_store.claim_task(
                "worker-1", TaskQuery(type="daily-digest")
            ) is None

            now[0] = datetime(2026, 1, 5, 9, 0, 1, tzinfo=UTC)
            app = await harness.restart()

            assert app.task_step_store is not None
            claimed = await app.task_store.claim_task(
                "worker-1", TaskQuery(type="daily-digest")
            )
            assert claimed is not None
            assert claimed.id == "daily-digest@20260105T090000Z"

    asyncio.run(scenario())
```

## Killing a run mid-flight

Clean restarts test pauses between steps. To test crash recovery while work is
in flight, use `kill_during_model_call` or `kill_at_event`. Both close the
current generation, run the `RunRequest` or `ResumeRequest` in a real child
process started with `spawn`, end it with `SIGKILL` at that exact point, and
build the next generation in your test process so you can reconcile and resume.

- `kill_during_model_call(request, turn=1)` kills inside `ScriptedModelProvider`
  after Cayu records the model call and before the provider yields its first
  event. `load_active_model_completion_stage` returns the open call afterwards,
  and the provider keeps the same declared identity in both processes without a
  subclass.
- `kill_at_event(request, event_type, occurrence=1)` kills through an event sink
  after the matching event is stored.
- Completed turns before the kill advance the script; a turn cut off mid-call
  never answered, so it stays unused. `harness.model_requests` leaves the
  child's requests out.
- If the run finishes, pauses, raises, or exits without reaching the kill point,
  the call fails loudly with what happened instead (including the child's
  traceback).
- Because the child starts with `spawn`, `factory`, `request`, and any `clock=`
  passed to the harness must be importable: a module-level function or a
  `functools.partial` of one, not a closure. Anything a tool changes in Python
  memory stays in the killed child, so a test that counts effects records them
  in a file or a database.

Kill a run during its model call, verify the open call is recorded, reconcile
orphaned sessions, and resume:

```python
import asyncio

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.providers import ModelStreamEvent
from cayu.testing import RestartHarness


def build_assistant_app(*, provider, session_store, task_store) -> CayuApp:
    app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="scripted-model"))
    return app


def test_kill_during_model_call_recovers_and_resumes(tmp_path):
    script = [[ModelStreamEvent.text_delta("Recovered."), ModelStreamEvent.completed()]]
    request = RunRequest(
        agent_name="assistant",
        session_id="crash-model-1",
        messages=[Message.text("user", "Draft the summary.")],
    )

    async def scenario():
        async with RestartHarness(
            build_assistant_app,
            store_dir=tmp_path,
            model_script=script,
        ) as harness:
            await harness.kill_during_model_call(request, turn=1)
            stage = await harness.app.session_store.load_active_model_completion_stage(
                "crash-model-1"
            )
            assert stage is not None

            await harness.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            step = await harness.resume(
                "crash-model-1",
                messages=[Message.text("user", "Please continue.")],
            )
            assert step.completed
            assert step.final_text == "Recovered."

    asyncio.run(scenario())
```

Kill a run right after a named event is stored (recording external effects in a
file so they cross processes, and binding the path with `functools.partial`):

```python
import asyncio
import functools
from pathlib import Path

from cayu import AgentSpec, CayuApp, Message, RunRequest, Tool, ToolEffect, ToolResult, ToolSpec
from cayu.events import EventType
from cayu.providers import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.testing import RestartHarness


class RecordReceipt(Tool):
    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self.spec = ToolSpec(
            name="record_receipt",
            description="Write one receipt identifier to the log file.",
            input_schema={
                "type": "object",
                "properties": {"receipt_id": {"type": "string", "maxLength": 128}},
                "required": ["receipt_id"],
                "additionalProperties": False,
            },
            effect=ToolEffect.IDEMPOTENT,
            max_terminal_payload_bytes=4096,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="record_receipt", behavior_version="1", implementation_version="1"
            ),
        )
        super().__init__()

    async def run(self, ctx, args):
        if len(args["receipt_id"]) > 128:
            return ToolResult(content="Receipt ID exceeds the 128-character limit.", is_error=True)
        entry = f"{ctx.idempotency_key}:{args['receipt_id']}"
        existing = (
            self._log_path.read_text(encoding="utf-8").splitlines()
            if self._log_path.exists()
            else []
        )
        if entry not in existing:
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{entry}\n")
        return ToolResult(content=f"Recorded {args['receipt_id']}.")


def build_receipt_app(*, provider, session_store, task_store, log_path: Path) -> CayuApp:
    app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="receipts", model="scripted-model"),
        tools=[RecordReceipt(log_path)],
    )
    return app


def test_kill_at_tool_call_started_persists_event_and_recovers(tmp_path):
    log_path = tmp_path / "receipts.log"
    factory = functools.partial(build_receipt_app, log_path=log_path)
    script = [
        [
            ModelStreamEvent.tool_call(
                id="receipt-1",
                name="record_receipt",
                arguments={"receipt_id": "R-1"},
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ],
        [ModelStreamEvent.text_delta("Resumed after tool crash."), ModelStreamEvent.completed()],
    ]
    request = RunRequest(
        agent_name="receipts",
        session_id="crash-event-1",
        messages=[Message.text("user", "Record receipt R-1.")],
    )

    async def scenario():
        async with RestartHarness(factory, store_dir=tmp_path, model_script=script) as harness:
            await harness.kill_at_event(request, EventType.TOOL_CALL_STARTED)
            history = await harness.events("crash-event-1")
            assert any(event.type == EventType.TOOL_CALL_STARTED for event in history)
            assert not log_path.exists()

            await harness.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            step = await harness.resume(
                "crash-event-1",
                messages=[Message.text("user", "Continue after crash.")],
            )
            assert step.completed
            assert step.final_text == "Resumed after tool crash."

    asyncio.run(scenario())
```

For what Cayu's recovery does after a lost process, see
`cayu guide durable-operations`.

## Stores

Pass `store_dir=` for a SQLite database in that directory, or `database_url=` for
an absolute `sqlite:///` file or a PostgreSQL URL. PostgreSQL needs its schema
migrated first (`cayu storage migrate`), as in a deployment. The harness opens
the stores with `open_application_stores`, the same function generated projects
use.

In-memory stores are refused with a `ValueError`, including a factory that
ignores the stores it is given and builds its own `InMemorySessionStore`. They
lose every session on restart, so a passing test would prove nothing.

When you pass `clock=`, `open_application_stores` gives it to every store that
takes one (as `clock`, and as `ownership_clock` where a SQLite store takes one).
On PostgreSQL, task leases and task ownership claims stay on the database's
clock because `PostgresTaskStore` has no `ownership_clock`, while product
execution and recall delivery leases use the injected clock; use SQLite
(`store_dir=`) when a test needs to move task leases forward.

## Identity checks still apply

The harness does not relax execution-profile admission. If the factory builds a
tool with a different declared identity after a restart, resolving the approval
raises `ExecutionProfileMismatchError`, as it would in a redeployed process. A
tool or policy without `execution_profile_identity` gets a process-local
identity, which also fails after a restart. Declare stable identities from the
first run; see `cayu guide durable-service-tools`.

`ScriptedModelProvider` built from positional event batches (as `RestartHarness`
does) keeps a stable structural identity across restarts.
`ScriptedModelProvider(response_factory=...)` wraps a Python callback, so it
gets a process-local identity unless you pass `execution_profile_identity`. When
a test builds separate `CayuApp` instances on the same durable store with a
`response_factory`, pass the same `execution_profile_identity` in each one:

```python
import asyncio

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.events import EventType
from cayu.providers import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.storage import SQLiteSessionStore
from cayu.testing import ScriptedModelProvider

PROVIDER_IDENTITY = ExecutionProfileBehaviorIdentity(
    name="scripted-echo", behavior_version="1", implementation_version="1"
)


def scripted_echo_provider() -> ScriptedModelProvider:
    def respond(request):
        last = request.messages[-1].content[0].text
        return [ModelStreamEvent.text_delta(f"Echo: {last}"), ModelStreamEvent.completed()]

    return ScriptedModelProvider(
        response_factory=respond,
        execution_profile_identity=PROVIDER_IDENTITY,
    )


def build_echo_app(session_store: SQLiteSessionStore) -> CayuApp:
    app = CayuApp(session_store=session_store, enable_logging=False)
    app.register_provider(scripted_echo_provider(), default=True)
    app.register_agent(AgentSpec(name="echo", model="scripted-model"))
    return app


def test_response_factory_session_resumes_across_apps(tmp_path):
    db_path = tmp_path / "echo.db"

    async def scenario():
        first_store = SQLiteSessionStore(str(db_path))
        first = build_echo_app(first_store)
        try:
            first_events = [
                event
                async for event in first.run(
                    RunRequest(
                        agent_name="echo",
                        session_id="echo-1",
                        messages=[Message.text("user", "first")],
                    )
                )
            ]
            assert any(event.type is EventType.SESSION_COMPLETED for event in first_events)
        finally:
            await first.aclose()
            await first_store.close()

        second_store = SQLiteSessionStore(str(db_path))
        second = build_echo_app(second_store)
        try:
            second_events = [
                event
                async for event in second.resume(
                    ResumeRequest(
                        session_id="echo-1",
                        messages=[Message.text("user", "second")],
                    )
                )
            ]
            assert any(event.type is EventType.SESSION_COMPLETED for event in second_events)
            text = "".join(
                event.payload["delta"]
                for event in second_events
                if event.type is EventType.MODEL_TEXT_DELTA
            )
            assert text == "Echo: second"
        finally:
            await second.aclose()
            await second_store.close()

    asyncio.run(scenario())
```
