"""Once a task was asked to stop, no model call starts inside its handler."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from decimal import Decimal
from functools import partial

import pytest

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.budgets import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    ModelPrice,
    PriceBook,
)
from cayu.context import (
    CheckpointCompactionContextPolicy,
    ContextCompactor,
    ModelCompactor,
    RequestFootprintConfig,
)
from cayu.evals.evidence import _validated_pricing
from cayu.evals.run_cost import eval_trial_cost
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import ModelProviderError, ModelRequest, ModelStreamEvent
from cayu.providers.retry_policy import RetryPolicy
from cayu.sessions import EventQuery, ModelFailoverPolicy, ModelTarget
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.outcomes import run_to_completion
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import CompactSessionRequest, ResumeRequest, RunRequest
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCancellationRequested,
    TaskCancellationSignal,
    TaskCreate,
    TaskQuery,
    TaskRetryPolicy,
    TaskStatus,
    TaskStopRequest,
    current_task_cancellation,
    run_task_worker,
)
from cayu.tasks.bulk_cancellation import cancel_tasks
from cayu.tasks.handler_cancellation import refuse_model_call_after_task_cancellation
from cayu.tasks.store import TaskStore
from cayu.tools import SubagentTool
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.tools.inference import AuxiliaryInferencePolicy, InferenceLimits

GIVE_UP_S = 60.0
USAGE = {"input_tokens": 5, "output_tokens": 5}
BOUNDS = InferenceLimits(max_input_tokens=10, max_output_tokens=10, timeout_seconds=30)


class CallingProvider(ScriptedModelProvider):
    """Always calls ``tool``, so only a refusal ends the run. Fails a test's 20th call."""

    def __init__(self, tool="work", *, name="scripted", before=None):
        super().__init__([], name=name)
        self.tool, self.before = tool, before
        self.calls: list[str] = []

    async def stream(self, request):
        self.calls.append(request.model)
        assert len(self.calls) < 20, "The run went on calling its model."
        if self.before is not None:
            await self.before(request)
        tool = self.tool
        if tool is None:
            yield ModelStreamEvent.text_delta("summary")
            yield ModelStreamEvent.completed({"usage": USAGE})
            return
        yield (
            ModelStreamEvent.tool_call(name=tool[0], arguments=tool[1])
            if isinstance(tool, tuple)
            else ModelStreamEvent.tool_call(name=tool, arguments={})
        )
        yield ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE})


class Work(Tool):
    spec = ToolSpec(
        name="work",
        description="Work that takes a while.",
        effect=ToolEffect.NONE,
        input_schema={"type": "object", "properties": {}},
    )

    def __init__(self, during=None):
        super().__init__()
        self.during, self.finished = during, 0

    async def run(self, ctx, args):
        if self.during is not None:
            await self.during(ctx)
        self.finished += 1
        return ToolResult(content="done")


def _store_answering(answer) -> InMemoryTaskStore:
    """A store whose stop-request read is ``answer(store, task_id)``."""

    store = InMemoryTaskStore()
    store.load_task_stop_request = partial(answer, store)
    return store


class Job:
    """One task whose handler runs an agent, and what became of it."""

    def __init__(self, store: TaskStore, **app_options):
        self.store = store
        self.app = CayuApp(task_store=store, enable_logging=False, **app_options)
        self.outcomes: list = []
        self.signal_was_set: list[bool] = []
        self.providers: list = []

    async def cancel(self, *_):
        """Ask the task to stop, before its worker's next heartbeat can know."""

        self.signal_was_set.append(current_task_cancellation().requested)
        await cancel_tasks(self.store, TaskQuery(type="job"), error={"code": "stopped"})
        self.signal_was_set.append(current_task_cancellation().requested)

    async def run(self, handler=None, *, create=None, worker=None, **request):
        async def run_agent(app, task, worker_id):
            self.outcomes.append(
                await run_to_completion(
                    app,
                    RunRequest(
                        **{
                            "agent_name": "agent",
                            "session_id": "run",
                            "messages": [Message.text("user", "go")],
                            **request,
                        }
                    ),
                )
            )

        await self.store.create_task(create or TaskCreate(task_id="job", type="job"))
        async with asyncio.timeout(GIVE_UP_S):
            await run_task_worker(
                self.app,
                self.store,
                handler or run_agent,
                worker_id="w",
                max_tasks=1,
                poll_interval_s=0.02,
                execution_grace_s=GIVE_UP_S,
                **{"lease_seconds": 60, **(worker or {})},
            )
        return await self.store.load_task("job")

    async def events(self, *types, session_id="run"):
        found = await self.app.session_store.load_events(session_id)
        return [event for event in found if not types or event.type in types]

    async def assert_interrupted(self, session_id="run", failed_calls=0):
        """The run ended before the call, with its own reason, and nothing stays open."""

        session = await self.app.session_store.load(session_id)
        assert session.status is SessionStatus.INTERRUPTED
        (ended,) = await self.events(
            EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED, session_id=session_id
        )
        assert ended.type is EventType.SESSION_INTERRUPTED
        assert ended.payload["reason"] == "task_cancellation_requested"
        assert "abandoned" not in ended.payload
        # A start without a completion would make usage reports wait for a call never made.
        started, completed = [
            {
                event.payload["model_attempt_id"]
                for event in await self.events(kind, session_id=session_id)
            }
            for kind in (EventType.MODEL_STARTED, EventType.MODEL_COMPLETED)
        ]
        assert completed <= started and len(started - completed) == failed_calls
        assert await self.app.session_store.load_active_model_completion_stage(session_id) is None
        # The request was found in the store, not delivered by a heartbeat first.
        assert self.signal_was_set == [False, False]


async def _assert_usage_is_complete(job, calls):
    """What an eval of this run says it cost: every call it counts has its usage."""

    snapshot = _validated_pricing(_pricing())
    cost = eval_trial_cost(
        snapshot, session_id="run", events=await job.events(), evidence_complete=True
    )
    assert (cost.availability, cost.unavailable_reason) == ("observed", None)
    assert cost.model_steps == cost.priced_model_steps == calls


def _agent(job, provider, *tools, name="agent", context_policy=None):
    if provider not in job.providers:
        job.providers.append(provider)
        job.app.register_provider(provider)
    job.app.register_agent(
        AgentSpec(name=name, model="small", provider_name=provider.name),
        tools=list(tools),
        context_policy=context_policy,
    )


@pytest.fixture(params=["memory", "sqlite"])
def stores(request, tmp_path):
    if request.param == "memory":
        return InMemoryTaskStore(), InMemorySessionStore()
    return SQLiteTaskStore(tmp_path / "t.sqlite"), SQLiteSessionStore(tmp_path / "s.sqlite")


def test_a_cancel_between_two_calls_refuses_the_next_one(stores):
    async def scenario():
        job = Job(stores[0], session_store=stores[1])
        provider, tool = CallingProvider(), Work(job.cancel)
        _agent(job, provider, tool)
        task = await job.run()
        assert task.status is TaskStatus.CANCELLED and task.error == {"code": "stopped"}
        assert len(provider.calls) == 1
        # The tool in flight finished and was recorded.
        assert tool.finished == 1
        assert len(await job.events(EventType.TOOL_CALL_COMPLETED)) == 1
        await job.assert_interrupted()
        await _assert_usage_is_complete(job, 1)
        # The handler got its outcome, and wasn't cut off.
        assert [outcome.status for outcome in job.outcomes] == [SessionStatus.INTERRUPTED]

        # Outside the cancelled task the session goes on.
        provider.tool = None
        resumed = [
            event.type
            async for event in job.app.resume(
                ResumeRequest(session_id="run", messages=[Message.text("user", "again")])
            )
        ]
        assert resumed[-1] is EventType.SESSION_COMPLETED
        assert len(provider.calls) == 2

    asyncio.run(scenario())


def test_a_handler_that_must_not_be_interrupted_follows_the_same_rule():
    async def scenario():
        job = Job(InMemoryTaskStore())
        provider = CallingProvider()
        _agent(job, provider, Work(job.cancel))

        async def handler(app, task, worker_id):
            for session_id in ("run", "second"):
                job.outcomes.append(
                    await run_to_completion(
                        app,
                        RunRequest(
                            agent_name="agent",
                            session_id=session_id,
                            messages=[Message.text("user", "go")],
                        ),
                    )
                )
            # It ignores both outcomes and says it is done.
            return {"finished": True}

        done = await job.run(handler, worker={"interrupt_on_cancel": False})
        assert done.status is TaskStatus.CANCELLED
        assert len(provider.calls) == 1
        await job.assert_interrupted()
        # The refusal also set the signal, so the next run didn't start.
        assert job.outcomes[1].status is SessionStatus.FAILED
        assert "TaskCancellationRequested" in job.outcomes[1].error

    asyncio.run(scenario())


def test_a_cancel_while_an_answer_streams_lets_it_finish_and_be_paid():
    async def scenario():
        job = Job(InMemoryTaskStore())
        provider, tool = CallingProvider(before=job.cancel), Work()
        _agent(job, provider, tool)
        assert (await job.run()).status is TaskStatus.CANCELLED
        assert len(provider.calls) == tool.finished == 1
        (paid,) = await job.events(EventType.MODEL_COMPLETED)
        assert paid.payload["usage"] == USAGE
        await job.assert_interrupted()

    asyncio.run(scenario())


def test_a_cancel_after_the_read_finds_a_call_that_already_started():
    async def answer_then_cancel(store, task_id):
        answer = await TaskStore.load_task_stop_request(store, task_id)
        if answer is None:
            await store.cancel_task(task_id, {"code": "stopped"})
        return answer

    async def scenario():
        job = Job(_store_answering(answer_then_cancel))
        provider = CallingProvider()
        _agent(job, provider, Work())
        assert (await job.run()).status is TaskStatus.CANCELLED
        assert len(provider.calls) == 1
        job.signal_was_set = [False, False]
        await job.assert_interrupted()

    asyncio.run(scenario())


def test_a_read_that_began_before_the_cancel_does_not_answer_for_a_later_call():
    """Two runs share a task. The second asks after the cancel, while the first's read hangs."""

    async def scenario():
        cancelled = False
        first_asked, let_first_answer = asyncio.Event(), asyncio.Event()

        async def ask():
            answer = TaskStopRequest.CANCELLED if cancelled else None
            if not first_asked.is_set():
                first_asked.set()
                await let_first_answer.wait()
            return answer

        with TaskCancellationSignal(ask=ask).bind():
            first = asyncio.create_task(refuse_model_call_after_task_cancellation())
            await first_asked.wait()
            cancelled = True
            with pytest.raises(TaskCancellationRequested):
                await refuse_model_call_after_task_cancellation()
            let_first_answer.set()
            # The signal the second one set stops the first as well.
            with pytest.raises(TaskCancellationRequested):
                await first

    asyncio.run(scenario())


def test_a_failed_read_makes_no_call_and_surfaces():
    async def unreadable(store, task_id):
        raise ConnectionError("task store unreachable")

    async def scenario():
        job = Job(_store_answering(unreadable))
        provider = CallingProvider()
        _agent(job, provider, Work())
        await job.run()
        assert provider.calls == []
        (outcome,) = job.outcomes
        assert outcome.status is SessionStatus.FAILED
        assert "task store unreachable" in outcome.error

    asyncio.run(scenario())


def _unavailable(provider):
    raise ModelProviderError("unavailable", provider=provider, status_code=503, retryable=True)


@pytest.mark.parametrize("failover", [False, True])
def test_a_retry_and_a_failover_ask_again(failover):
    async def scenario():
        job = Job(InMemoryTaskStore())

        async def cancel_and_fail(request):
            await job.cancel()
            _unavailable("scripted")

        provider = CallingProvider(before=cancel_and_fail)
        backup = CallingProvider(name="backup")
        _agent(job, provider, Work())
        job.app.register_provider(backup)
        options = (
            {
                "retry_policy": RetryPolicy(max_attempts=1),
                "failover": ModelFailoverPolicy(
                    fallbacks=(ModelTarget(provider_name="backup", model="large"),)
                ),
            }
            if failover
            else {"retry_policy": RetryPolicy(max_attempts=3, initial_delay_s=0.0)}
        )
        assert (await job.run(**options)).status is TaskStatus.CANCELLED
        assert len(provider.calls) == 1 and backup.calls == []
        await job.assert_interrupted(failed_calls=1)

    asyncio.run(scenario())


def _pricing(provider="scripted"):
    return PriceBook(
        prices=tuple(
            ModelPrice.fixed(
                provider_name=provider, model=model, input_per_million=1, output_per_million=1
            )
            for model in ("small", "summarizer")
        )
    )


def _reserving_policy():
    return BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("1"),
                pricing=_pricing(),
                reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
            ),
        )
    )


async def _assert_only_real_calls_were_charged(job, calls, released=1):
    """Every reservation is settled, and only the calls that were made cost anything."""

    reserved = await job.events(EventType.BUDGET_RESERVED)
    settled = await job.events(EventType.BUDGET_RECONCILED)
    given_back = await job.events(EventType.BUDGET_RESERVATION_RELEASED)
    assert len(settled) == calls and len(reserved) == calls + len(given_back)
    assert released is None or len(given_back) == released


def test_a_reservation_for_a_refused_call_is_released_unspent():
    async def scenario():
        job = Job(InMemoryTaskStore(), budget_policy=_reserving_policy())
        provider = CallingProvider()
        _agent(job, provider, Work(job.cancel))
        assert (await job.run()).status is TaskStatus.CANCELLED
        assert len(provider.calls) == 1
        await _assert_only_real_calls_were_charged(job, 1)
        assert len(await job.events(EventType.MODEL_COMPLETED)) == 1
        await job.assert_interrupted()

    asyncio.run(scenario())


def test_a_subagent_in_the_same_process_stops_with_its_parent():
    async def scenario():
        job = Job(InMemoryTaskStore())
        parent = CallingProvider(("sub", {"agent": "child", "task": "t"}))
        child = CallingProvider(name="child-provider")
        _agent(job, child, Work(job.cancel), name="child")
        _agent(job, parent, SubagentTool(job.app, agents={"child": "child"}, name="sub"))
        assert (await job.run()).status is TaskStatus.CANCELLED
        assert len(parent.calls) == len(child.calls) == 1
        sessions = await job.app.session_store.query_events(
            EventQuery(event_type=EventType.SESSION_INTERRUPTED)
        )
        ended = {record.event.session_id for record in sessions}
        assert len(ended) == 2 and "run" in ended
        for session_id in ended:
            await job.assert_interrupted(session_id)

    asyncio.run(scenario())


async def _turns(app, *messages):
    """One run in session ``run`` and a resume for each further message."""

    outcomes = []
    for number, text in enumerate(messages):
        request = (RunRequest if number == 0 else ResumeRequest)(
            session_id="run",
            messages=[Message.text("user", text)],
            **({"agent_name": "agent"} if number == 0 else {}),
        )
        outcomes.append(await run_to_completion(app, request))
    return outcomes


def _compacting(provider, after=2, wrap=lambda built_in: built_in):
    return CheckpointCompactionContextPolicy(
        max_user_turns=1,
        compact_after_messages=after,
        compactor=wrap(ModelCompactor(provider=provider, model="summarizer")),
    )


class Delegating(ContextCompactor):
    """An application's own compactor around the built-in one."""

    def __init__(self, inner):
        self.inner = inner

    def provider_budget_identity(self, session):
        return self.inner.provider_budget_identity(session)

    async def compact(self, request):
        return await self.inner.compact(request)


@pytest.mark.parametrize(
    ("reserving", "wrap"),
    # Under a budget the runtime runs no compactor of the application's own.
    [(False, lambda built_in: built_in), (True, lambda built_in: built_in), (False, Delegating)],
    ids=["built-in", "reserving", "own"],
)
def test_automatic_compaction_is_refused_too(reserving, wrap):
    async def scenario():
        asked = []

        async def cancelled_when_asked_again(store, task_id):
            # The first call answers; the second one would compact.
            asked.append(task_id)
            if len(asked) == 2:
                await job.cancel()
            return await InMemoryTaskStore.load_task_stop_request(store, task_id)

        job = Job(
            _store_answering(cancelled_when_asked_again),
            budget_policy=_reserving_policy() if reserving else None,
            # A compactor of the application's own can't be measured, only refused.
            request_footprint=RequestFootprintConfig(enabled=wrap is not Delegating),
        )
        provider = CallingProvider(None)
        _agent(job, provider, context_policy=_compacting(provider, wrap=wrap))

        async def handler(app, task, worker_id):
            job.outcomes.extend(await _turns(app, "go", "more"))

        assert (await job.run(handler)).status is TaskStatus.CANCELLED
        assert [o.status for o in job.outcomes] == [
            SessionStatus.COMPLETED,
            SessionStatus.INTERRUPTED,
        ]
        assert provider.calls == ["small"]
        assert await job.events(EventType.CONTEXT_COMPACTION_STARTED)
        await job.assert_interrupted()
        await _assert_usage_is_complete(job, 1)
        if reserving:
            await _assert_only_real_calls_were_charged(job, 1, released=None)

    asyncio.run(scenario())


@pytest.mark.parametrize("wrap", [lambda built_in: built_in, Delegating], ids=["built-in", "own"])
def test_an_explicit_compaction_in_a_handler_is_refused(wrap):
    async def scenario():
        # A compactor of the application's own can't be measured, only refused.
        job = Job(
            InMemoryTaskStore(),
            request_footprint=RequestFootprintConfig(enabled=wrap is not Delegating),
        )
        provider = CallingProvider(None)
        # Too few messages for a compaction of its own.
        _agent(job, provider, context_policy=_compacting(provider, after=100, wrap=wrap))

        async def handler(app, task, worker_id):
            await _turns(app, "go", "more")
            session = await app.session_store.load("run")
            transcript = await app.session_store.load_transcript("run")
            provider.calls.clear()
            await job.cancel()
            request = CompactSessionRequest(
                session_id="run",
                idempotency_key="compact",
                expected_run_epoch=session.run_epoch,
                expected_transcript_cursor=len(transcript),
            )
            async for _ in app.compact_session(request):
                pass

        assert (await job.run(handler)).status is TaskStatus.CANCELLED
        assert provider.calls == []
        (failed,) = await job.events(EventType.CONTEXT_COMPACTION_FAILED)
        assert failed.payload["compaction_failed"] is True
        # Only the two turns' own calls.
        await _assert_usage_is_complete(job, 2)
        assert len(await job.events(EventType.MODEL_STARTED)) == 2

    asyncio.run(scenario())


def test_a_model_call_inside_a_tool_is_refused_and_releases_its_reservation():
    async def scenario():
        job = Job(InMemoryTaskStore(), budget_policy=_reserving_policy())
        seen = []

        class Summarize(Work):
            spec = ToolSpec(
                name="work",
                description="Asks the model itself.",
                effect=ToolEffect.NONE,
                input_schema={"type": "object"},
                auxiliary_inference=AuxiliaryInferencePolicy(limits=BOUNDS, purposes=("judge",)),
            )

            async def run(self, ctx, args):
                await job.cancel()
                try:
                    await ctx.inference.invoke(
                        ModelRequest(model="small", messages=[Message.text("user", "judge")]),
                        purpose="judge",
                        limits=BOUNDS,
                    )
                except BaseException as exc:
                    seen.append(type(exc))
                    raise

        provider = CallingProvider()
        _agent(job, provider, Summarize())
        assert (await job.run()).status is TaskStatus.CANCELLED
        assert len(provider.calls) == 1
        assert seen == [TaskCancellationRequested]
        await job.assert_interrupted()
        await _assert_only_real_calls_were_charged(job, 1, released=2)

    asyncio.run(scenario())


def test_a_fence_left_by_worker_loss_is_not_called_a_cancellation():
    async def lost(store, task_id):
        return TaskStopRequest.WORKER_LOST

    async def scenario():
        job = Job(_store_answering(lost))
        provider = CallingProvider()
        _agent(job, provider, Work())
        await job.run()
        assert provider.calls == []
        (ended,) = await job.events(EventType.SESSION_INTERRUPTED)
        assert ended.payload.get("reason") != "task_cancellation_requested"

    asyncio.run(scenario())


def test_outside_a_handler_nothing_is_asked():
    async def unread(store, task_id):
        raise AssertionError("There is no task to ask about.")

    async def scenario():
        app = CayuApp(task_store=_store_answering(unread), enable_logging=False)
        app.register_provider(CallingProvider(None), default=True)
        app.register_agent(AgentSpec(name="agent", model="small"))
        outcome = await run_to_completion(
            app, RunRequest(agent_name="agent", messages=[Message.text("user", "go")])
        )
        assert outcome.status is SessionStatus.COMPLETED

    asyncio.run(scenario())


def test_an_outer_task_stops_the_calls_of_an_inner_one():
    async def scenario():
        async def cancelled():
            return TaskStopRequest.CANCELLED

        async def not_asked():
            return None

        outer = TaskCancellationSignal(ask=cancelled)
        inner = TaskCancellationSignal(ask=not_asked)
        with outer.bind(), inner.bind(), pytest.raises(TaskCancellationRequested):
            await refuse_model_call_after_task_cancellation()
        assert outer.requested and not inner.requested

    asyncio.run(scenario())


_CANCEL_FROM_ANOTHER_PROCESS = """
import asyncio, sys
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import TaskQuery
from cayu.tasks.bulk_cancellation import cancel_tasks
async def main():
    store = SQLiteTaskStore(sys.argv[1])
    await cancel_tasks(store, TaskQuery(type="job"), error={"code": "stopped"})
    await store.close()
asyncio.run(main())
"""


def test_a_cancel_in_another_process_refuses_the_next_call(tmp_path):
    async def scenario():
        path = tmp_path / "tasks.sqlite"
        job = Job(SQLiteTaskStore(path))

        async def cancel_elsewhere(ctx):
            done = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-c", _CANCEL_FROM_ANOTHER_PROCESS, str(path)],
                capture_output=True,
                text=True,
            )
            assert done.returncode == 0, done.stderr

        provider, tool = CallingProvider(), Work(cancel_elsewhere)
        _agent(job, provider, tool)
        assert (await job.run()).status is TaskStatus.CANCELLED
        assert len(provider.calls) == tool.finished == 1
        # The heartbeat may have seen it by now; either way no call starts.
        job.signal_was_set = [False, False]
        await job.assert_interrupted()

    asyncio.run(scenario())


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def task_store(request, tmp_path):
    if request.param == "memory":
        return InMemoryTaskStore
    if request.param == "sqlite":
        return lambda: SQLiteTaskStore(tmp_path / "tasks.sqlite")
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.tasks_postgres import PostgresTaskStore

    dsn = request.getfixturevalue("postgres_dsn")
    return lambda: PostgresTaskStore(dsn, min_size=1, max_size=2, schema_mode=SchemaMode.CREATE)


def test_every_store_answers_as_its_loaded_task_does(task_store):
    async def scenario():
        store = task_store()
        try:

            async def running(task_id, **options):
                await store.create_task(TaskCreate(task_id=task_id, type=task_id, **options))
                return await store.claim_task("w", TaskQuery(type=task_id))

            await store.create_task(TaskCreate(task_id="pending", type="pending"))
            await store.create_task(TaskCreate(task_id="ended", type="ended"))
            await store.cancel_task("ended", {"code": "stopped"})
            await running("claimed")
            await running("asked", input={"text": "x" * 100_000})
            await store.cancel_task("asked", {"code": "stopped"})
            await running("asked-in-a-series", retry_policy=TaskRetryPolicy(max_attempts=3))
            await store.cancel_task("asked-in-a-series", {"code": "stopped"})
            lost = await running("lost")
            await store.request_claimed_task_cancellation(
                "lost",
                "w",
                lost.lease_expires_at,
                {"code": "task_worker_lease_authority_lost"},
                claim_generation=lost.claim_generation,
            )
            # A held task's reason is the caller's own text, not a request to stop.
            await store.create_task(TaskCreate(task_id="held", type="held"))
            await store.block_task("held", reason="cancellation_requested")

            expected = {
                "pending": None,
                "ended": TaskStopRequest.CANCELLED,
                "claimed": None,
                "asked": TaskStopRequest.CANCELLED,
                "asked-in-a-series": TaskStopRequest.CANCELLED,
                "lost": TaskStopRequest.WORKER_LOST,
                "held": None,
                "missing": None,
            }
            for task_id, answer in expected.items():
                assert await store.load_task_stop_request(task_id) is answer, task_id
                # What a store without a read of its own answers.
                assert await TaskStore.load_task_stop_request(store, task_id) is answer, task_id
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                await close()

    asyncio.run(scenario())
