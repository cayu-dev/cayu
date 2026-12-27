"""The one cancellation a worker sends its handler arrives, whatever the run does with it."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
from itertools import combinations, permutations, product
from types import SimpleNamespace

import pytest

from cayu._owner_cancellation import _deliveries, cancel_owned_task, keeps_owner_cancellation
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded, HandlerTimeLimit
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._session_finalization import SessionFinalization
from cayu.sessions import RunRequest, SessionStatus
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.outcomes import run_to_completion
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskStatus,
    TaskStopRequest,
    run_task_worker,
)
from cayu.tools import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.workflows import WorkflowBase, WorkflowSpec, step

FIRST_S, SECOND_S, GIVE_UP_S = 4.0, 5.0, 300.0
ENDINGS = ["answer", "tool round", "step limit", "provider error", "stop of its task"]
ORDERS = ["cancel, deadline", "deadline, cancel"]


def _held_clock(monkeypatch):
    """Hold the loop's and the deadlines' clock; the result moves it to a second."""

    loop = asyncio.get_running_loop()
    start, wall, moved = loop.time(), datetime.now(UTC), [0.0]
    monkeypatch.setattr(loop, "time", lambda: start + moved[0])
    monkeypatch.setattr("cayu.deadlines.time", SimpleNamespace(monotonic=loop.time))
    monkeypatch.setattr(
        "cayu.deadlines.datetime",
        SimpleNamespace(now=lambda tz: wall + timedelta(seconds=moved[0])),
    )

    def move_to(second):
        moved[0] = second
        loop.call_soon(lambda: None)

    return move_to


async def _turns(count):
    for _ in range(count):
        await asyncio.sleep(0)


class StoppingStore(InMemoryTaskStore):
    """Says at each model call that the task was asked to stop, before any heartbeat."""

    verified_work_mutations_are_cancellation_quiescent = True

    async def load_task_stop_request(self, task_id):
        return TaskStopRequest.CANCELLED


class Provider(ScriptedModelProvider):
    def __init__(self, ending):
        super().__init__([])
        self.ending, self.calls = ending, 0

    async def stream(self, request):
        self.calls += 1
        await asyncio.sleep(0)
        if self.ending == "silence":
            await asyncio.Event().wait()
        if self.ending == "provider error":
            raise RuntimeError("The provider broke.")
        if self.ending == "step limit" or (self.ending == "tool round" and self.calls == 1):
            yield ModelStreamEvent.tool_call(name="look", arguments={})
        else:
            yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class Look(Tool):
    spec = ToolSpec(name="look", description="Look.", effect=ToolEffect.NONE)

    async def run(self, ctx, args):
        await asyncio.sleep(0)
        return ToolResult(content="nothing")


class Job:
    """A worker whose time limit cancels a handler that tries again after a failed run."""

    def __init__(self, ending, *, limit_s, run_s):
        self.store = StoppingStore() if ending == "stop of its task" else InMemoryTaskStore()
        self.app = CayuApp(
            task_store=self.store, session_store=InMemorySessionStore(), enable_logging=False
        )
        self.app.register_provider(Provider(ending), default=True)
        self.app.register_agent(AgentSpec(name="agent", model="scripted"), tools=[Look()])
        self.ending, self.limit_s, self.run_s = ending, limit_s, run_s
        self.entered = asyncio.Event()
        self.started, self.ended = 0, 0
        self.interrupts = 0

    async def run(self, session_id="run"):
        self.started += 1
        outcome = await run_to_completion(
            self.app,
            RunRequest(
                agent_name="agent",
                session_id=session_id,
                messages=[Message.text("user", "go")],
                execution_deadline=ExecutionDeadline.after(self.run_s),
                **({"max_steps": 1} if self.ending == "step limit" else {}),
            ),
        )
        self.ended += 1
        return outcome

    async def handler(self, app, task, worker_id):
        self.entered.set()
        try:
            while True:
                await self.run(f"run-{self.started}")
                # It never heard of the cancellation: end the test instead of hanging it.
                assert self.started < 20
        except asyncio.CancelledError:
            self.interrupts += 1
            raise

    async def start(self, handler=None, *, restartable=False):
        self.task = await self.store.create_task(TaskCreate(type="job", restartable=restartable))
        self.worker = asyncio.create_task(
            run_task_worker(
                self.app,
                self.store,
                handler or self.handler,
                worker_id="w",
                max_tasks=1,
                execution_timeout_s=self.limit_s,
                execution_grace_s=None if self.limit_s is None else 0,
            )
        )
        await self.entered.wait()

    async def status(self, session_id):
        session = await self.app.session_store.load(session_id)
        return session and session.status

    async def finish(self, move_to, now=SECOND_S):
        """Let the clock run on, as a run's cleanup has timers of its own."""

        while not self.worker.done():
            now += 0.01
            move_to(now)
            await _turns(1)
        return await self.store.load_task(self.task.id)


def _run(scenario):
    async def bounded():
        # The loop's own clock may be held, so the limit counts on another.
        waiting = asyncio.create_task(scenario())
        give_up = datetime.now(UTC) + timedelta(seconds=GIVE_UP_S)
        while not waiting.done():
            assert datetime.now(UTC) < give_up
            await asyncio.sleep(0)
        return waiting.result()

    return asyncio.run(bounded())


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("ending", ENDINGS)
def test_a_handler_that_tries_again_stops_wherever_its_run_was(monkeypatch, ending, order):
    """The worker's cancellation and the run's deadline arrive all through the run."""

    async def stopped_at(turn):
        with monkeypatch.context() as patch:
            move_to = _held_clock(patch)
            first = order.startswith("cancel")
            job = Job(
                ending,
                limit_s=FIRST_S if first else SECOND_S,
                run_s=SECOND_S if first else FIRST_S,
            )
            await job.start()
            await _turns(turn)
            tried_again = job.ended > 0
            completed = await job.status("run-0") is SessionStatus.COMPLETED
            move_to(FIRST_S)
            await _turns(2)
            move_to(SECOND_S)
            task = await job.finish(move_to)
            job.worker.result()
            assert job.interrupts == 1, turn
            assert task.status is TaskStatus.FAILED, turn
            assert task.error["error"] == "ExecutionDeadlineExceeded", (turn, task.error)
            assert task.error["scope"] == "task_handler", turn
            # A run that was over keeps its result.
            assert not completed or await job.status("run-0") is SessionStatus.COMPLETED, turn
            return not tried_again

    async def scenario():
        # Every third event-loop turn, and other turns in the other order: what loses a
        # cancellation spans many turns, and each one here is a whole run.
        turn = ORDERS.index(order) + 1
        # A stopped run waits on a timer in the end, so there the walk has to stop itself.
        while turn < 90 and await stopped_at(turn):
            turn += 3
        assert turn > 20

    _run(scenario)


@pytest.mark.parametrize("turn", [0, 5, 10, 15])
@pytest.mark.parametrize("stopped_by", ["operator", "worker"])
def test_a_stopped_task_does_not_stay_claimed(monkeypatch, stopped_by, turn):
    """The handler drains, and the time limit's cancellation meets a run past its deadline."""

    async def scenario():
        move_to = _held_clock(monkeypatch)
        job = Job("silence", limit_s=SECOND_S, run_s=FIRST_S)
        await job.start()
        await _turns(turn)
        if stopped_by == "operator":
            await job.store.cancel_task(job.task.id, {"code": "operator"})
        else:
            job.worker.cancel()
        await _turns(20)
        move_to(FIRST_S)
        await _turns(turn)
        move_to(SECOND_S)
        task = await job.finish(move_to)
        assert job.interrupts == 1
        assert task.status is TaskStatus.CANCELLED
        code = "operator" if stopped_by == "operator" else "task_worker_owner_cancelled"
        assert task.error == {"code": code}

    _run(scenario)


CLEANUP = "cayu-session-interruption-cleanup"


class Settling(Job):
    """A job whose run was stopped and is committing its interruption, which waits here.

    A cancellation that arrives now and the run's deadline after it is the order in
    which a run can lose the cancellation.
    """

    def __init__(self, monkeypatch, **limits):
        super().__init__("stop of its task", **limits)
        self.settling, self.release = asyncio.Event(), asyncio.Event()
        settle = SessionFinalization.handle_session_interrupted

        async def held(finalization, **options):
            if asyncio.current_task().get_name() == CLEANUP:
                self.settling.set()
                await self.release.wait()
            async for event in settle(finalization, **options):
                yield event

        monkeypatch.setattr(SessionFinalization, "handle_session_interrupted", held)

    async def lose(self, move_to):
        """Let the limit cancel the handler, then the run's deadline pass, and the run end."""

        await self.settling.wait()
        move_to(FIRST_S)
        await _turns(5)
        move_to(SECOND_S)
        await _turns(5)
        self.release.set()


@pytest.mark.parametrize("restartable", [False, True])
def test_a_worker_that_shuts_down_stops_its_handler_too(monkeypatch, restartable):
    """Its time limit ends a plain task's handler; a restartable one is cancelled at once."""

    async def scenario():
        move_to = _held_clock(monkeypatch)
        job = Settling(monkeypatch, limit_s=None if restartable else FIRST_S, run_s=SECOND_S)
        await job.start(restartable=restartable)
        await job.settling.wait()
        job.worker.cancel()
        await _turns(50)
        await job.lose(move_to)
        task = await job.finish(move_to)
        assert job.worker.cancelled()
        assert (job.interrupts, job.started) == (1, 1)
        assert task.status is (TaskStatus.PENDING if restartable else TaskStatus.CANCELLED)

    _run(scenario)


@pytest.mark.parametrize("lost", [True, False])
def test_a_handler_that_catches_the_cancellation_can_finish_its_work(monkeypatch, lost):
    """It hears of it once, at the run it arrived in, and not again at a later one."""

    async def scenario():
        move_to = _held_clock(monkeypatch)
        job = Settling(monkeypatch, limit_s=FIRST_S, run_s=SECOND_S)
        report = []

        async def handler(app, task, worker_id):
            job.entered.set()
            try:
                await job.run("first")
            except asyncio.CancelledError:
                job.interrupts += 1
            for name in ("second", "third"):
                # Refused after the limit, but not cancelled.
                report.append((await job.run(name)).status)
                await _turns(5)
            report.append("written")

        await job.start(handler)
        if lost:
            await job.lose(move_to)
        else:
            await job.settling.wait()
            move_to(FIRST_S)
            await _turns(5)
            job.release.set()
        task = await job.finish(move_to, SECOND_S if lost else FIRST_S)
        assert job.interrupts == 1
        assert report == [SessionStatus.FAILED, SessionStatus.FAILED, "written"]
        assert task.status is TaskStatus.FAILED
        assert task.error["error"] == "ExecutionDeadlineExceeded"

    _run(scenario)


def test_a_run_in_a_task_group_leaves_the_cancellation_with_the_handler(monkeypatch):
    async def scenario():
        move_to = _held_clock(monkeypatch)
        job = Settling(monkeypatch, limit_s=FIRST_S, run_s=SECOND_S)

        async def handler(app, task, worker_id):
            job.entered.set()
            try:
                async with asyncio.TaskGroup() as group:
                    group.create_task(job.run())
            except asyncio.CancelledError:
                job.interrupts += 1
                raise

        await job.start(handler)
        await job.lose(move_to)
        task = await job.finish(move_to)
        assert job.interrupts == 1
        assert task.status is TaskStatus.FAILED
        assert task.error["error"] == "ExecutionDeadlineExceeded"

    _run(scenario)


@pytest.mark.parametrize("closed_early", [False, True])
@pytest.mark.parametrize("outer_loses_it_too", [False, True])
def test_a_run_inside_a_run_gives_the_cancellation_back_once(outer_loses_it_too, closed_early):
    seen = []

    def lose():
        asyncio.current_task().uncancel()

    @keeps_owner_cancellation
    async def inner():
        try:
            yield "inner"
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            lose()
            yield "its last event"

    @keeps_owner_cancellation
    async def outer():
        stream = inner()
        try:
            async for item in stream:
                yield item
                if closed_early and item == "its last event":
                    break
            await stream.aclose()
        except asyncio.CancelledError:
            seen.append("outer")
            if not outer_loses_it_too:
                raise
            lose()

    async def handler():
        try:
            async for _ in outer():
                pass
        except asyncio.CancelledError:
            seen.append("handler")
            raise

    async def scenario():
        task = asyncio.create_task(handler())
        await _turns(3)
        assert cancel_owned_task(task)
        await asyncio.wait({task})
        assert task.cancelled() and task.cancelling() == 1
        assert seen == ["outer", "handler"]

    _run(scenario)


def test_a_cancellation_that_a_handlers_own_code_takes_is_not_given_back():
    @keeps_owner_cancellation
    async def run():
        yield "event"
        await asyncio.sleep(0)

    async def handler():
        interrupts = 0
        async for _ in run():
            try:
                await _turns(5)
            except asyncio.CancelledError:
                interrupts += 1
                asyncio.current_task().uncancel()
        await _turns(5)
        return interrupts

    async def scenario():
        task = asyncio.create_task(handler())
        await _turns(3)
        assert cancel_owned_task(task)
        assert await task == 1

    _run(scenario)


@pytest.mark.parametrize("closed_by", ["another task", "the handler"])
def test_a_handler_that_stops_reading_hears_of_it_once(monkeypatch, closed_by):
    """It breaks at the run's last event, closes the stream, and then cleans up.

    Its task's stop interrupts the run, which publishes that before it raises the
    cancellation that arrived meanwhile.
    """

    async def heard_when_cancelled_at(turn):
        with monkeypatch.context() as patch:
            move_to = _held_clock(patch)
            job = Job("stop of its task", limit_s=FIRST_S, run_s=SECOND_S)
            heard = []

            async def pause():
                try:
                    await _turns(3)
                except asyncio.CancelledError:
                    heard.append("cancelled")

            async def handler(app, task, worker_id):
                stream = app.run(
                    RunRequest(
                        agent_name="agent",
                        messages=[Message.text("user", "go")],
                        execution_deadline=ExecutionDeadline.after(SECOND_S),
                    )
                )
                job.entered.set()
                try:
                    async for event in stream:
                        if event.type is EventType.SESSION_INTERRUPTED:
                            break
                except asyncio.CancelledError:
                    heard.append("cancelled")
                try:
                    closing = stream.aclose()
                    await (asyncio.shield(closing) if closed_by == "another task" else closing)
                except asyncio.CancelledError:
                    heard.append("cancelled")
                for _ in range(40):
                    await pause()

            await job.start(handler)
            await _turns(turn)
            move_to(FIRST_S)
            await job.finish(move_to, FIRST_S)
            return heard

    async def scenario():
        for turn in range(0, 60, 3):
            assert await heard_when_cancelled_at(turn) == ["cancelled"], turn

    _run(scenario)


@pytest.mark.parametrize("handled", [True, False])
@pytest.mark.parametrize("inner_s, outer_s", [(1.0, 3.0), (3.0, 1.0), (2.0, 2.0)])
def test_a_limit_inside_a_workflow_settles_its_own_cancellation(
    monkeypatch, inner_s, outer_s, handled
):
    """A handler hears of the worker's limit, and never of one its workflow already ended."""

    async def scenario():
        move_to = _held_clock(monkeypatch)
        job = Job("silence", limit_s=outer_s, run_s=SECOND_S)
        heard, after = [], []

        class Bounded(WorkflowBase):
            spec = WorkflowSpec(name="bounded")

            async def run(self, session_id):
                ctx = self.context(session_id)
                yield await ctx.start()
                try:
                    async with HandlerTimeLimit(inner_s, grace_s=0):
                        await asyncio.Event().wait()
                except ExecutionDeadlineExceeded:
                    if not handled:
                        raise
                yield await ctx.completed()

        async def handler(app, task, worker_id):
            job.entered.set()
            try:
                async for _ in Bounded(app).execute("run"):
                    pass
                await _turns(20)
                after.append("went on")
            except BaseException as error:
                heard.append(type(error).__name__)
                raise

        await job.start(handler)
        await _turns(60)
        for second in sorted({inner_s, outer_s}):
            move_to(second)
            await _turns(30)
        await job.finish(move_to)
        if outer_s <= inner_s:
            assert (heard, after) == (["CancelledError"], [])
        elif handled:
            assert (heard, after) == ([], ["went on"])
        else:
            assert (heard, after) == (["ExecutionDeadlineExceeded"], [])

    _run(scenario)


def test_a_nested_run_gives_an_inner_limits_cancellation_back_to_that_limit():
    """The limit hears of it, takes it back, and the handler never does."""

    @keeps_owner_cancellation
    async def loses_it():
        yield "event"
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.Event().wait()
        asyncio.current_task().uncancel()

    @keeps_owner_cancellation
    async def bounded():
        with pytest.raises(ExecutionDeadlineExceeded):
            async with HandlerTimeLimit(0.01, grace_s=0):
                async for _ in loses_it():
                    pass
                await asyncio.Event().wait()
        yield "went on"

    async def scenario():
        assert [item async for item in bounded()] == ["went on"]
        await _turns(5)
        assert asyncio.current_task().cancelling() == 0

    asyncio.run(scenario())


def test_a_cancelled_workflow_step_leaves_its_callers_cleanup_alone(monkeypatch):
    async def scenario():
        move_to = _held_clock(monkeypatch)
        job = Job("silence", limit_s=FIRST_S, run_s=SECOND_S)
        cleaned = []

        class OneStep(WorkflowBase):
            spec = WorkflowSpec(name="one-step")

            async def run(self, session_id):
                ctx = self.context(session_id)
                yield await ctx.start()
                try:
                    await step(ctx, agent="agent", step_id="only", prompt="go")
                finally:
                    await _turns(5)
                    cleaned.append(True)

        async def handler(app, task, worker_id):
            job.entered.set()
            try:
                async for _ in OneStep(app).execute("run"):
                    pass
            except asyncio.CancelledError:
                job.interrupts += 1
                raise

        await job.start(handler)
        await _turns(150)
        move_to(FIRST_S)
        await job.finish(move_to, FIRST_S)
        assert (cleaned, job.interrupts) == ([True], 1)

    _run(scenario)


OWNERS = ["worker", "handler limit", "workflow limit"]
OWNER_SETS = [some for count in (1, 2, 3) for some in combinations(OWNERS, count)]


def _raised_by_a_block_that(owners, *, handled):
    """What reaches the handler's caller, by who still asks once each limit took its own back."""

    if "worker" in owners:
        return asyncio.CancelledError
    if "handler limit" in owners:
        return ExecutionDeadlineExceeded
    return None if handled else ExecutionDeadlineExceeded


@pytest.mark.parametrize("closed_by", ["the same task", "another task"])
@pytest.mark.parametrize("owners", OWNER_SETS, ids=" and ".join)
def test_every_owner_gets_its_own_cancellation_back(monkeypatch, owners, closed_by):
    """A handler's limit, a workflow's limit in it, and in that a run which loses them all.

    They ask in every order, and all in one turn. The run is three watched streams deep.
    """

    async def check(order, at_once, handled, uncounts):
        case = (order, at_once, handled, uncounts)
        release, heard = asyncio.Event(), []

        async def committing():
            try:
                yield "begun"
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                while not release.is_set():
                    with contextlib.suppress(asyncio.CancelledError):
                        await release.wait()
                while uncounts and asyncio.current_task().cancelling():
                    asyncio.current_task().uncancel()
                yield "last"

        def around(inner):
            @keeps_owner_cancellation
            async def stream():
                async with contextlib.aclosing(inner()) as items:
                    async for item in items:
                        yield item

            return stream

        run = around(around(around(committing)))

        async def cleanup(where):
            try:
                await _turns(5)
            except asyncio.CancelledError:
                heard.append(f"{where}, again")

        @keeps_owner_cancellation
        async def workflow():
            try:
                async with HandlerTimeLimit(seconds("workflow limit"), grace_s=0):
                    try:
                        items = run()
                        async for item in items:
                            if item == "last":
                                break
                        closing = items.aclose()
                        await (asyncio.shield(closing) if closed_by == "another task" else closing)
                        heard.append("nothing")
                    except asyncio.CancelledError:
                        heard.append("cancelled")
                        await cleanup("in the workflow")
                        raise
            except ExecutionDeadlineExceeded:
                if not handled:
                    raise
            await cleanup("after its limit")
            yield "went on"

        async def handler():
            async with HandlerTimeLimit(seconds("handler limit"), grace_s=0):
                try:
                    async for _ in workflow():
                        pass
                finally:
                    await cleanup("in the handler")

        def seconds(owner):
            if owner not in order:
                return 100.0
            return 1.0 if at_once else 1.0 + order.index(owner)

        with monkeypatch.context() as patch:
            move_to = _held_clock(patch)
            task = asyncio.create_task(handler())
            await _turns(5)
            for owner in order:
                move_to(seconds(owner))
                if owner == "worker":
                    assert cancel_owned_task(task)
                if not at_once:
                    await _turns(3)
            await _turns(3)
            release.set()
            await asyncio.wait({task})

        expected = _raised_by_a_block_that(owners, handled=handled)
        assert heard == ["cancelled"], case
        if expected is asyncio.CancelledError:
            assert task.cancelled(), case
        elif expected is None:
            assert task.result() is None, case
        else:
            assert isinstance(task.exception(), expected), case
        still_asking = 1 if "worker" in owners else 0
        assert task.cancelling() == still_asking, case
        assert sum(delivery.open for delivery in _deliveries(task)) == still_asking, case

    async def scenario():
        for order in permutations(owners):
            for at_once, handled, uncounts in product([False, True], repeat=3):
                await check(order, at_once, handled, uncounts)

    _run(scenario)
