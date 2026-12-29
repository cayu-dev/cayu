"""However an external run is stopped, its caller learns only of its own cancellation.

Each stop is put at every event-loop turn of a run, also while its cleanup fails.
"""

from __future__ import annotations

import asyncio
import inspect
import traceback
from collections.abc import Callable, Coroutine
from contextlib import suppress
from contextvars import ContextVar
from types import ModuleType
from typing import Any

import pytest

from cayu import CayuApp, RunRequest, SessionStatus
from cayu._owner_cancellation import cancel_owned_task, keeps_owner_cancellation
from cayu._resource_access_errors import ResourceAccessDenied
from cayu._task_wait import cancellation_in_progress
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    current_execution_deadline,
    execution_deadline_scope,
)
from cayu.events import EventType
from cayu.external_agents import (
    ExternalAgentError,
    ExternalAgentEvent,
    recording,
    recover_external_agent_run,
    run_external_agent,
)
from cayu.external_agents._cleanup import close_external_guest
from cayu.sessions import InterruptSessionRequest
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatusConflict
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCancellationSignal,
    TaskCreate,
    TaskQuery,
    TaskStatus,
    current_task_cancellation,
    run_task_worker,
)

_ENDS: dict[EventType | str, SessionStatus] = {
    EventType.SESSION_COMPLETED: SessionStatus.COMPLETED,
    EventType.SESSION_FAILED: SessionStatus.FAILED,
    EventType.SESSION_INTERRUPTED: SessionStatus.INTERRUPTED,
}
_TASKS = {
    SessionStatus.COMPLETED: TaskStatus.COMPLETED,
    SessionStatus.FAILED: TaskStatus.FAILED,
    SessionStatus.INTERRUPTED: TaskStatus.CANCELLED,
}


class _Asyncio(ModuleType):
    """The observer looks at every turn, and not ten times a second."""

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def sleep(self, _delay: float) -> None:
        await asyncio.sleep(0)


def _yields(store: Any) -> Any:
    """Put an event-loop turn before and after each call of the store."""

    def wrap(method: Any) -> Any:
        async def call(*arguments: Any, **options: Any) -> Any:
            await asyncio.sleep(0)
            result = await method(*arguments, **options)
            await asyncio.sleep(0)
            return result

        return call

    for name, method in inspect.getmembers(store, inspect.iscoroutinefunction):
        if not name.startswith("_"):
            setattr(store, name, wrap(method))
    return store


class _Run:
    """One run inside a caller that goes on after a failed run, and the ways to stop it."""

    name, provider_name, model = "vendor", "test", "test"

    def __init__(
        self,
        *,
        close_fails: bool,
        task_store: Any = None,
        fail_stream: bool = False,
        always_fail_close: bool = False,
    ) -> None:
        self.close_fails = close_fails
        self.fail_stream = fail_stream
        self.always_fail_close = always_fail_close
        self.closes = 0
        self.closed = False
        self.cleanup_cancels = 0
        self.learned: str | None = None
        self.session_id: str | None = None
        self.begun = asyncio.Event()
        self.revoked = self.run_ended = False
        self.signal = TaskCancellationSignal()
        self.limit = asyncio.timeout(None)
        self.stopping: list[asyncio.Task[None]] = []
        self.app = CayuApp(
            session_store=_yields(InMemorySessionStore()),
            task_store=task_store or _yields(InMemoryTaskStore()),
            enable_logging=False,
        )

    async def stream(self, context: Any) -> Any:
        async def step() -> None:
            # An ordinary await of the adapter: a cancellation ends it early.
            try:
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                self.cleanup_cancels += 1
                raise

        async def close() -> None:
            self.closes += 1
            await asyncio.sleep(0)
            if self.always_fail_close or (self.close_fails and self.closes == 1):
                raise OSError("The CLI is still there.")
            self.closed = True

        self.session_id = context.session_id
        self.begun.set()
        try:
            yield ExternalAgentEvent("usage", {"input_tokens": 3}, "usage")
            await asyncio.sleep(0)
            if self.fail_stream:
                raise RuntimeError("The CLI crashed.")
            yield ExternalAgentEvent("result", {"output": "answer"}, "result")
        finally:
            try:
                await step()  # Disconnect.
            finally:
                try:
                    await step()  # Stop the guest.
                finally:
                    await close_external_guest(close)

    async def call(self, **owner: Any) -> str:
        """What the caller learned, once nothing is left over for its next step."""

        request = RunRequest(
            agent_name="vendor",
            messages=[],
            execution_deadline=ExecutionDeadline.after(600),
            **owner,
        )
        task = asyncio.current_task()
        assert task is not None
        try:
            with self.signal.bind():
                async with self.limit:
                    try:
                        await run_external_agent(self.app, request, self, prompt="go")
                    finally:
                        self.run_ended = True
            learned = "result"
        except ExternalAgentError:
            learned = "failed"
        except TimeoutError:
            learned = "limit"
        await asyncio.sleep(0)
        assert task.cancelling() == 0
        return learned

    def stop(self, how: str, caller: asyncio.Task[Any]) -> None:
        async def interrupt() -> None:
            assert self.session_id is not None
            with suppress(SessionStatusConflict):  # The run ended meanwhile.
                async for _ in self.app.interrupt_session(
                    InterruptSessionRequest(session_id=self.session_id)
                ):
                    pass

        if how == "caller":
            caller.cancel()
        elif how == "owner":
            cancel_owned_task(caller)
        elif how == "limit":
            if not self.run_ended:
                self.limit.reschedule(asyncio.get_running_loop().time())
        elif how == "stopped":
            self.signal.request()
        elif how == "revoked":
            self.revoked = True
        elif how == "closing":
            for task in asyncio.all_tasks() - {asyncio.current_task()}:
                task.cancel()
        else:
            self.stopping.append(asyncio.create_task(interrupt()))

    async def ended(self, *, closing: bool = False) -> SessionStatus:
        """The session, its one last event and its task agree, and the CLI was closed."""

        await asyncio.gather(*self.stopping)
        assert self.session_id is not None
        session = await self.app.session_store.load(self.session_id)
        assert session is not None
        events = await self.app.session_store.load_events(self.session_id)
        assert [_ENDS[event.type] for event in events if event.type in _ENDS] == [session.status]
        assert self.app.task_store is not None
        [task] = await self.app.task_store.list_tasks(TaskQuery(session_id=self.session_id))
        assert task.status is _TASKS[session.status]
        if session.status is SessionStatus.COMPLETED:
            transcript = await self.app.session_store.load_transcript(self.session_id)
            assert sum(message.role == "assistant" for message in transcript) == 1
        assert self.closed
        if closing:
            assert self.closes >= 1 + self.close_fails
        else:
            assert self.closes == 1 + self.close_fails
        return session.status


@pytest.fixture(autouse=True)
def _observes_every_turn(monkeypatch):
    monkeypatch.setattr(recording, "asyncio", _Asyncio("asyncio"))


def _access(monkeypatch, runs):
    allowed = recording.ExternalAgentRecorder.require_access

    async def require(recorder):
        if any(run.revoked for run in runs if run.app is recorder.app):
            raise ResourceAccessDenied()
        await allowed(recorder)

    monkeypatch.setattr(recording.ExternalAgentRecorder, "require_access", require)


async def _walk(
    stops: tuple[str, ...],
    close_fails: bool,
    runs: list[_Run],
    call: Callable[[_Run], Coroutine[Any, Any, str]] = lambda run: run.call(),
) -> list[_Run]:
    """Stop a run at its first turn, the next one at its second, until a run has ended first."""

    walked: list[_Run] = []
    while True:
        run = _Run(close_fails=close_fails)
        runs[:] = [run]
        caller = asyncio.create_task(call(run))
        await run.begun.wait()
        for _ in walked:
            await asyncio.sleep(0)
        if caller.done():
            return walked
        for how in stops:
            run.stop(how, caller)
        await asyncio.wait({caller})
        run.learned = "cancelled" if caller.cancelled() else caller.result()
        walked.append(run)


_ONE = ("caller", "operator", "stopped", "limit", "revoked")
_TWO = (
    ("operator", "limit"),
    ("caller", "stopped"),
    ("caller", "operator"),
    ("stopped", "operator"),
)


@pytest.mark.parametrize(
    ("stops", "close_fails"),
    [
        *(((how,), fails) for how in _ONE for fails in (False, True)),
        *((both, True) for both in _TWO),
    ],
    ids=lambda value: "+".join(value) if type(value) is tuple else f"close_fails={value}",
)
def test_a_stop_at_any_turn(monkeypatch, stops, close_fails) -> None:
    runs: list[_Run] = []
    _access(monkeypatch, runs)

    async def scenario() -> None:
        walked = await _walk(stops, close_fails, runs)
        ends = [await run.ended() for run in walked]
        # A run that stops isn't cancelled again, so its adapter's cleanup is cut short once at
        # most, and only by a stop that comes while one of its four turns runs.
        cancels = [run.cleanup_cancels for run in walked]
        assert max(cancels) <= 1
        if stops[0] in ("caller", "operator", "limit") and len(stops) == 1:
            assert sum(cancels) <= 4

        learned = {run.learned for run in walked}
        assert "caller" not in stops or learned == {"cancelled"}
        assert "caller" in stops or "cancelled" not in learned
        # The limit is the caller's own. It learns of it until the run has handed over its end.
        assert "limit" not in stops or walked[0].learned == "limit"

        # A stop counts up to one moment, and after it the run ends as it would have.
        stopped = SessionStatus.FAILED if stops == ("revoked",) else SessionStatus.INTERRUPTED
        alone = SessionStatus.FAILED if close_fails else SessionStatus.COMPLETED
        until = ends.count(stopped)
        assert until > 0 and (until < len(ends) or stopped is alone)
        assert ends == [stopped] * until + [alone] * (len(ends) - until)

    asyncio.run(scenario())


@pytest.mark.parametrize("close_fails", [False, True], ids=["closes", "closes-later"])
def test_a_loop_that_closes_cancels_the_caller_at_any_turn(close_fails, caplog) -> None:
    async def scenario() -> None:
        walked = await _walk(("closing",), close_fails, [])
        assert walked and {run.learned for run in walked} == {"cancelled"}
        unconfirmed = 0
        for run in walked:
            if not run.closed:
                # If the closing loop cancels close() before its first failing try runs,
                # the single bounded final retry hits that OSError and leaves the unconfirmed
                # run open for explicit recovery rather than hanging shutdown.
                assert close_fails and run.closes == 1
                assert run.session_id is not None
                session = await run.app.session_store.load(run.session_id)
                assert session is not None and session.status is SessionStatus.RUNNING
                assert run.app.task_store is not None
                [task] = await run.app.task_store.list_tasks(TaskQuery(session_id=run.session_id))
                assert task.status is TaskStatus.RUNNING
                events = await run.app.session_store.load_events(run.session_id)
                assert not [event for event in events if event.type in _ENDS]
                unconfirmed += 1
                continue
            await run.ended(closing=True)
        assert unconfirmed <= (1 if close_fails else 0)

    with caplog.at_level("WARNING", logger=recording.__name__):
        asyncio.run(scenario())
    assert not any("A kept run couldn't be settled" in rec.message for rec in caplog.records)


@pytest.mark.parametrize(
    ("mode", "prior_stop"),
    [
        ("from_start", None),
        ("fail_stream", None),
        ("normal", "caller"),
        ("normal", "operator"),
    ],
    ids=["from-start", "fail-stream", "after-caller-cancel", "after-operator-interrupt"],
)
def test_a_loop_that_closes_settles_every_setup_and_failure_turn(mode, prior_stop, caplog) -> None:
    async def scenario() -> None:
        walked: list[_Run] = []
        while True:
            run = _Run(close_fails=False, fail_stream=(mode == "fail_stream"))
            caller = asyncio.create_task(run.call())
            if mode != "from_start":
                await run.begun.wait()
            if prior_stop is not None:
                run.stop(prior_stop, caller)
            for _ in walked:
                await asyncio.sleep(0)
            if caller.done():
                break
            run.stop("closing", caller)
            await asyncio.wait({caller})
            run.learned = "cancelled" if caller.cancelled() else caller.result()
            walked.append(run)
        assert walked and {run.learned for run in walked} == {"cancelled"}
        for run in walked:
            await asyncio.gather(*run.stopping, return_exceptions=True)
            sessions = (await run.app.session_store.list_sessions()).sessions
            assert run.app.task_store is not None
            tasks = await run.app.task_store.list_tasks(TaskQuery())
            if not sessions:
                assert all(task.status is TaskStatus.CANCELLED for task in tasks)
                continue
            [session] = sessions
            events = await run.app.session_store.load_events(session.id)
            assert [_ENDS[event.type] for event in events if event.type in _ENDS] == [
                session.status
            ]
            assert len(tasks) == 1 and tasks[0].status is _TASKS[session.status]
            if session.status is SessionStatus.COMPLETED:
                transcript = await run.app.session_store.load_transcript(session.id)
                assert sum(message.role == "assistant" for message in transcript) == 1
            if run.begun.is_set():
                assert run.closed

    with caplog.at_level("WARNING", logger=recording.__name__):
        asyncio.run(scenario())
    assert not any("A kept run couldn't be settled" in rec.message for rec in caplog.records)


def test_a_closing_loop_exits_bounded_when_close_keeps_failing() -> None:
    async def scenario() -> None:
        run = _Run(close_fails=True, always_fail_close=True)
        caller = asyncio.create_task(run.call())
        await run.begun.wait()
        while run.closes < 2:
            await asyncio.sleep(0)
        run.stop("closing", caller)
        await asyncio.wait_for(asyncio.wait({caller}), timeout=5.0)
        assert caller.cancelled()
        assert run.closes >= 3 and not run.closed
        assert run.session_id is not None
        session = await run.app.session_store.load(run.session_id)
        assert session is not None and session.status is SessionStatus.RUNNING
        assert run.app.task_store is not None
        [task] = await run.app.task_store.list_tasks(TaskQuery(session_id=run.session_id))
        assert task.status is TaskStatus.RUNNING
        events = await run.app.session_store.load_events(run.session_id)
        assert not [event for event in events if event.type in _ENDS]

    asyncio.run(scenario())


@pytest.mark.parametrize("stops", [("owner",), ("owner", "operator")], ids="+".join)
def test_an_owners_cancellation_is_raised_once_through_an_enclosing_run(stops) -> None:
    """A worker's time limit, also while the run stores its last event."""

    @keeps_owner_cancellation
    async def enclosing(run: _Run) -> Any:
        yield await run.call()

    async def handler(run: _Run) -> str:
        task = asyncio.current_task()
        assert task is not None
        try:
            return "".join([said async for said in enclosing(run)])
        except asyncio.CancelledError:
            assert task.cancelling() == 1
            await asyncio.sleep(0)  # A second one would be raised here.
            await asyncio.sleep(0)
            return "raised once"

    async def scenario() -> None:
        walked = await _walk(stops, True, [], handler)
        assert walked and {run.learned for run in walked} == {"raised once"}
        for run in walked:
            await run.ended()

    asyncio.run(scenario())


def test_an_operators_interrupt_leaves_the_worker_running() -> None:
    async def at(turn: int) -> TaskStatus | None:
        # A worker refuses a store whose methods aren't its own, so this one has its plain turns.
        run = _Run(close_fails=False, task_store=InMemoryTaskStore())

        async def handler(_app: Any, task: Any, worker_id: str) -> None:
            await run.call(
                task_id=task.id,
                task_worker_id=worker_id,
                task_lease_expires_at=task.lease_expires_at,
            )

        store = run.app.task_store
        assert store is not None
        job = await store.create_task(TaskCreate(type="job"))
        worker = asyncio.create_task(
            run_task_worker(run.app, store, handler, worker_id="worker", max_tasks=1)
        )
        begun = asyncio.create_task(run.begun.wait())
        await asyncio.wait({worker, begun}, return_when=asyncio.FIRST_COMPLETED)
        assert begun.done(), worker.result()
        for _ in range(turn):
            await asyncio.sleep(0)
        ended = run.run_ended
        if not ended:
            run.stop("operator", worker)
        await asyncio.wait({worker})
        assert not worker.cancelled()
        worker.result()
        await asyncio.gather(*run.stopping)
        if ended:
            return None
        loaded = await store.load_task(job.id)
        assert loaded is not None
        return loaded.status

    async def scenario() -> None:
        seen = []
        while (status := await at(len(seen))) is not None:
            seen.append(status)
        assert seen[0] is TaskStatus.CANCELLED
        assert set(seen) == {TaskStatus.CANCELLED, TaskStatus.COMPLETED}

    asyncio.run(scenario())


_SEEN: ContextVar[str] = ContextVar("seen", default="nothing")


async def _go(app: CayuApp, stream: Any, seconds: float = 600) -> Any:
    class Adapter:
        name, provider_name, model = "vendor", "test", "test"

    adapter: Any = Adapter()
    adapter.stream = stream
    deadline = ExecutionDeadline.after(seconds)
    request = RunRequest(agent_name="vendor", messages=[], execution_deadline=deadline)
    return await run_external_agent(app, request, adapter, prompt="go")


def _app() -> CayuApp:
    return CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)


async def _status(app: CayuApp) -> SessionStatus:
    assert app.task_store is not None
    [task] = await app.task_store.list_tasks(TaskQuery())
    assert task.session_id is not None
    session = await app.session_store.load(task.session_id)
    assert session is not None
    return session.status


def test_a_run_sees_its_callers_context_and_leaves_it_as_it_was() -> None:
    async def scenario() -> None:
        signal = TaskCancellationSignal()
        outer = ExecutionDeadline.after(60)

        async def stream(context: Any) -> Any:
            assert _SEEN.get() == "the caller's"
            assert current_task_cancellation() is signal
            assert current_execution_deadline().expires_at == outer.expires_at
            _SEEN.set("the adapter's")
            signal.request()  # The run now stops itself.
            yield ExternalAgentEvent("result", {"output": "answer"}, "result")
            assert _SEEN.get() == "the adapter's"

        _SEEN.set("the caller's")
        async with execution_deadline_scope(outer):
            with signal.bind():
                with pytest.raises(ExternalAgentError, match="asked to stop"):
                    await _go(_app(), stream)
                assert current_task_cancellation() is signal
            assert _SEEN.get() == "the caller's"
            # Later waits of the caller aren't taken for the cleanup of a cancelled task.
            assert not cancellation_in_progress()

    asyncio.run(scenario())


def test_a_task_group_around_the_caller_ends_with_its_own_failure() -> None:
    async def scenario() -> None:
        app, begun = _app(), asyncio.Event()

        async def stream(context: Any) -> Any:
            begun.set()
            await asyncio.Event().wait()
            yield

        async def sibling() -> None:
            await begun.wait()
            raise LookupError("the sibling's")

        with pytest.raises(ExceptionGroup) as failed:
            async with asyncio.TaskGroup() as group:
                group.create_task(_go(app, stream))
                group.create_task(sibling())
        assert [str(error) for error in failed.value.exceptions] == ["the sibling's"]
        assert await _status(app) is SessionStatus.INTERRUPTED

    asyncio.run(scenario())


def test_the_runs_own_deadline_keeps_its_exception_chain() -> None:
    async def scenario() -> None:
        app = _app()

        async def stream(context: Any) -> Any:
            await asyncio.Event().wait()
            yield

        with pytest.raises(ExecutionDeadlineExceeded) as failed:
            await _go(app, stream, seconds=0.5)
        assert isinstance(failed.value.__cause__, ExecutionDeadlineExceeded)
        assert isinstance(failed.value.__cause__.__cause__, asyncio.CancelledError)
        assert await _status(app) is SessionStatus.FAILED

    asyncio.run(scenario())


def test_a_second_cancellation_gets_a_caller_out_of_a_cleanup_that_hangs() -> None:
    async def scenario() -> None:
        app, begun, cleaning = _app(), asyncio.Event(), asyncio.Event()

        async def stream(context: Any) -> Any:
            begun.set()
            try:
                await asyncio.Event().wait()
                yield
            finally:
                cleaning.set()
                await asyncio.Event().wait()

        caller = asyncio.create_task(_go(app, stream))
        await begun.wait()
        caller.cancel()
        await cleaning.wait()
        for _ in range(50):
            await asyncio.sleep(0)
        assert not caller.done()
        caller.cancel()
        await asyncio.wait({caller})
        assert caller.cancelled()
        assert await _status(app) is SessionStatus.INTERRUPTED

    asyncio.run(scenario())


async def _waits_and_cleans_up(cancels: list[str]) -> Any:
    """An adapter whose cleanup is an ordinary ``finally`` of two awaits."""

    try:
        await asyncio.Event().wait()
        yield
    finally:
        for step in ("disconnect", "stop"):
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                cancels.append(step)


def test_one_deadline_of_caller_and_run_cancels_the_run_once() -> None:
    async def scenario() -> None:
        app, cancels = _app(), []
        with pytest.raises(ExecutionDeadlineExceeded):
            async with execution_deadline_scope(ExecutionDeadline.after(0.5)):
                await _go(app, lambda _context: _waits_and_cleans_up(cancels))
        assert cancels == []
        assert await _status(app) is SessionStatus.FAILED
        task = asyncio.current_task()
        assert task is not None and task.cancelling() == 0

    asyncio.run(scenario())


def test_a_runs_own_earlier_deadline_still_ends_it_inside_a_later_one() -> None:
    async def scenario() -> None:
        app, cancels = _app(), []
        async with execution_deadline_scope(ExecutionDeadline.after(600)):
            with pytest.raises(ExecutionDeadlineExceeded):
                await _go(app, lambda _context: _waits_and_cleans_up(cancels), seconds=0.5)
        assert cancels == []
        assert await _status(app) is SessionStatus.FAILED

    asyncio.run(scenario())


_GUEST = "token=abc123"


@pytest.mark.parametrize("error", [RuntimeError, OSError, TimeoutError, LookupError])
@pytest.mark.parametrize("where", ["stream", "cleanup", "handled"])
@pytest.mark.parametrize("stop", [None, "deadline", "callers-deadline", "operator", "caller"])
def test_no_text_of_the_guest_is_in_what_the_caller_gets(error, where, stop) -> None:
    async def scenario() -> None:
        app, session_id, begun = _app(), "", asyncio.Event()

        async def stream(context: Any) -> Any:
            nonlocal session_id
            session_id = context.session_id
            try:
                begun.set()
                if where == "handled":
                    try:
                        raise error(_GUEST)
                    except error:
                        await (asyncio.sleep(0) if stop is None else asyncio.Event().wait())
                        raise
                if stop is not None:
                    await asyncio.Event().wait()
                if where == "stream":
                    raise error(_GUEST)
                yield ExternalAgentEvent("result", {"output": "answer"}, "result")
            except asyncio.CancelledError:
                if where == "stream":
                    raise error(_GUEST) from None
                raise
            finally:
                if where == "cleanup":
                    raise error(_GUEST)

        async def call() -> None:
            if stop == "callers-deadline":
                async with execution_deadline_scope(ExecutionDeadline.after(0.3)):
                    await _go(app, stream)
            else:
                await _go(app, stream, seconds=0.3 if stop == "deadline" else 600)

        caller = asyncio.create_task(call())
        started = asyncio.create_task(begun.wait())
        # On a slow machine the deadline can pass before the run starts.
        await asyncio.wait({caller, started}, return_when=asyncio.FIRST_COMPLETED)
        started.cancel()
        if stop == "caller":
            caller.cancel()
        elif stop == "operator":
            async for _ in app.interrupt_session(InterruptSessionRequest(session_id=session_id)):
                pass
        await asyncio.wait({caller})
        with pytest.raises(BaseException) as failed:
            caller.result()
        assert _GUEST not in "".join(traceback.format_exception(failed.value))
        expected = {
            "caller": asyncio.CancelledError,
            "deadline": (ExternalAgentError, ExecutionDeadlineExceeded),
            "callers-deadline": ExecutionDeadlineExceeded,
        }.get(stop, ExternalAgentError)
        assert isinstance(failed.value, expected)

    asyncio.run(scenario())


def test_recovery_gets_past_an_operators_interrupt_whose_cleanup_hangs() -> None:
    async def scenario() -> None:
        app, session_id, begun, cleaning = _app(), "", asyncio.Event(), asyncio.Event()

        async def stream(context: Any) -> Any:
            nonlocal session_id
            session_id = context.session_id
            begun.set()
            try:
                await asyncio.Event().wait()
                yield
            finally:
                cleaning.set()
                await asyncio.Event().wait()  # Waits for a CLI that is gone.

        async def quiesce(_session: Any) -> None:
            pass

        async def interrupt() -> None:
            async for _ in app.interrupt_session(InterruptSessionRequest(session_id=session_id)):
                pass

        caller = asyncio.create_task(_go(app, stream))
        await begun.wait()
        interrupting = asyncio.create_task(interrupt())
        await cleaning.wait()
        await asyncio.wait_for(
            recover_external_agent_run(app, session_id, quiesce=quiesce, evidence_id="gone"), 30
        )
        await asyncio.wait({caller, interrupting})
        # The first stop is still the reason.
        assert "interrupted by its operator" in str(caller.exception())
        assert await _status(app) is SessionStatus.INTERRUPTED

    asyncio.run(scenario())


@pytest.mark.parametrize("during", ["stream", "cleanup"])
def test_recovering_a_run_that_still_lives_does_not_cancel_its_caller(during) -> None:
    async def scenario() -> None:
        app, session_id, there = _app(), "", asyncio.Event()

        async def close() -> None:
            there.set()
            raise OSError("The CLI is still there.")

        async def stream(context: Any) -> Any:
            nonlocal session_id
            session_id = context.session_id
            if during == "stream":
                there.set()
                await asyncio.Event().wait()
            else:
                await close_external_guest(close)
            yield

        async def quiesce(_session: Any) -> None:
            pass

        caller = asyncio.create_task(_go(app, stream))
        await there.wait()
        await recover_external_agent_run(app, session_id, quiesce=quiesce, evidence_id="stopped")
        await asyncio.wait({caller})
        assert not caller.cancelled() and isinstance(caller.exception(), ExternalAgentError)
        events = await app.session_store.load_events(session_id)
        assert [_ENDS[event.type] for event in events if event.type in _ENDS] == [
            SessionStatus.INTERRUPTED
        ]
        usage = [event for event in events if event.type == EventType.MODEL_COMPLETED]
        assert len(usage) == 1

    asyncio.run(scenario())
