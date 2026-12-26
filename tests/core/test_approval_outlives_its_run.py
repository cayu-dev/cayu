"""An approval that was asked for is answerable or retired, however its run ended.

The approval, its round and the request event are one store write. The pause that
announces it is a later one, and a run can end anywhere between the two. Each test
ends one run there, and then does what a person does next: answers the approval if it
still waits, or sends a new message.
"""

from __future__ import annotations

import asyncio
import contextvars
import multiprocessing
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_approval_pause_stop import _approve
from tests.core.test_held_input_after_a_stop import _leave_a_round_open, _stop, _stored
from tests.core.test_sleep_until import _collect
from tests.core.test_stop_closes_tool_round import _SESSION_ID, _app, _OneAtATime, _read, _resume

from cayu import CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.deadlines import _TIMERS, ExecutionDeadline, execution_deadline_scope
from cayu.runtime import _approval_publication as approval_publication
from cayu.runtime import _session_control
from cayu.runtime._session_finalization import SessionFinalization
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.storage import SQLiteSessionStore
from cayu.tasks.dispatch import DispatchRequest, TaskStoreDispatcher
from cayu.tasks.memory import InMemoryTaskStore

_ENTRANCES = ("run", "resume", "dispatch")


def _open(entrance: str, store) -> tuple[CayuApp, TaskStoreDispatcher, _OneAtATime]:
    """An application whose run opens the approval itself, or recovers a round that needs one."""

    tool, tasks = _OneAtATime(), InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    options = {"task_store": tasks, "dispatcher": dispatcher}
    return _app(store, tool, asks=entrance == "run", **options), dispatcher, tool


async def _start(entrance: str, app: CayuApp, dispatcher, *, deadline: bool = False) -> Any:
    """Begin a run that will ask for an approval; return what drives it to its end."""

    limit = ExecutionDeadline.after(600) if deadline else ExecutionDeadline()
    options: dict[str, Any] = {
        "messages": [Message.text("user", "use the tool twice")],
        **({"execution_deadline": limit} if deadline and entrance != "dispatch" else {}),
    }
    if entrance == "run":
        return app.run(RunRequest(agent_name="worker", session_id=_SESSION_ID, **options))
    await asyncio.create_task(_leave_a_round_open(app))
    options["messages"] = [Message.text("user", "sent while the round was open")]
    if entrance == "resume":
        return app.resume(ResumeRequest(session_id=_SESSION_ID, **options))
    await app.dispatch(DispatchRequest(session_id=_SESSION_ID, dispatch_id="queued", **options))

    async def work() -> None:
        async with execution_deadline_scope(limit):
            await dispatcher.process_next(app, worker_id="one")

    return work()


def _patch_once(patch, store, where: str, step: Callable[[], Any]) -> list[None]:
    """Run ``step`` the first time a run gets to ``where`` on its way to the pause."""

    owner, name = {
        "stored": (approval_publication, "publish_approval_with_exact_replay"),
        "preparing": (type(store), "read_usage_accounting"),
        "writing": (SessionFinalization, "publish_interaction_transition"),
    }[where]
    call, reached = getattr(owner, name), []

    async def once(*args, **options):
        result = await call(*args, **options) if where == "stored" else None
        checkpoint = await store.load_checkpoint(_SESSION_ID) or {}
        if not reached and "pending_tool_approval" in checkpoint:
            reached.append(None)
            await step()
        return result if where == "stored" else await call(*args, **options)

    patch.setattr(owner, name, once)
    return reached


async def _finish(driving: Any) -> None:
    if hasattr(driving, "__aiter__"):
        await _read(driving)
    else:
        await driving


async def _continue(store, app: CayuApp, tool: _OneAtATime, entrance: str) -> tuple[str, bool]:
    """Do what a person would do next; say how the session was left, and if it was answered."""

    left = await _stored(store)
    records = await store.query_events(EventQuery(session_id=_SESSION_ID, limit=500))
    ended = [
        record.event.payload.get("interruption_type") or record.event.type.value
        for record in records
        if record.event.type in {EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED}
    ][-1]
    if left["status"] is SessionStatus.FAILED:
        # As after any failure or lost worker, recovery puts what still waits back.
        recovering = IncompleteSessionRecoveryRequest(session_id=_SESSION_ID)
        await asyncio.create_task(app.recover_incomplete_session(recovering))
        left = await _stored(store)
    waits = left["pending_actions"] == ["tool_approval"]
    if waits:
        [asked] = [
            record.event
            for record in records
            if record.event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
        ]
        answered = await _collect(app.resolve_tool_approval(_approve(_SESSION_ID, asked)))
        assert answered[-1].type is EventType.SESSION_COMPLETED, answered[-1].payload
        # An approval of a recovered round acknowledges it; its calls never run.
        assert len(tool.calls) == (2 if entrance == "run" else 0)
    else:
        assert left["pending_actions"] == []
        assert not {"pending_tool_round", "pending_tool_approval"} & {*left["checkpoint"]}
        assert tool.calls == []
    following = await _collect(_resume(app, "go on"))
    assert following[-1].type is EventType.SESSION_COMPLETED, following[-1].payload
    left = await _stored(store)
    assert left["status"] is SessionStatus.COMPLETED and left["pending_actions"] == []
    if entrance != "run":
        assert "sent while the round was open" in "".join(left["transcript"])
    return ended, waits


# How the run ended, and whether its approval still waits for an answer.
_ENDINGS = {
    "stop": ("operator_requested", False),
    "cancelled": ("tool_approval_required", True),
    "deadline": ("limit_reached", True),
    "failure": ("tool_approval_required", True),
}


@pytest.mark.parametrize("entrance", _ENTRANCES)
@pytest.mark.parametrize("where", ["stored", "preparing", "writing"])
@pytest.mark.parametrize("ending", _ENDINGS)
def test_an_approval_is_answerable_or_gone_after_its_run_ended(
    ending, where, entrance, monkeypatch
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app, dispatcher, _tool = _open(entrance, store)
        other, _dispatcher, tool = _open(entrance, store)
        caller = contextvars.copy_context()
        driven: list[asyncio.Task] = []
        stops: list[asyncio.Task] = []

        async def end() -> None:
            if ending == "failure":
                raise RuntimeError("The store was briefly unavailable.")
            if ending == "stop":
                stops.append(asyncio.create_task(_collect(_stop(other)), context=caller.copy()))
                while (await store.load(_SESSION_ID)).status is not SessionStatus.INTERRUPTING:
                    await asyncio.sleep(0)
                return
            if ending == "cancelled":
                driven[0].cancel()
                if entrance == "dispatch":
                    # A cancelled queue worker lets the run that it started finish.
                    return
            else:
                assert _TIMERS.get()
                for timer, limit in _TIMERS.get():
                    # The deadline passes here, however slow the machine is.
                    limit._expired_observed = True
                    timer.reschedule(asyncio.get_running_loop().time())
            await asyncio.Event().wait()

        monkeypatch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 10_000)
        try:
            driving = await _start(entrance, app, dispatcher, deadline=ending == "deadline")
            with monkeypatch.context() as patch:
                reached = _patch_once(patch, store, where, end)
                driven.append(asyncio.create_task(_finish(driving), context=caller.copy()))
                await asyncio.gather(*driven, return_exceptions=True)
                await asyncio.gather(*stops)
            assert reached
            left = await asyncio.create_task(
                _continue(store, other, tool, entrance), context=caller.copy()
            )
            if (ending, where) == ("failure", "stored"):
                # The run had not begun to pause yet, so it fails, and is recovered.
                assert left == ("session.failed", True)
            else:
                assert left == _ENDINGS[ending]
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("entrance", ["run", "resume"])
@pytest.mark.parametrize(
    "closed_at", [EventType.TOOL_CALL_APPROVAL_REQUESTED, EventType.INTERACTION_PAUSED]
)
def test_an_approval_is_answerable_after_its_stream_was_closed(entrance, closed_at) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app, dispatcher, tool = _open(entrance, store)
        try:
            stream = await _start(entrance, app, dispatcher)
            assert await asyncio.create_task(_read(stream, closed_at))
            await asyncio.create_task(stream.aclose())
            left = await asyncio.create_task(_continue(store, app, tool, entrance))
            assert left == ("tool_approval_required", True)
        finally:
            await app.aclose()

    asyncio.run(scenario())


def _die(entrance: str, where: str, path: Path) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        app, dispatcher, _tool = _open(entrance, store)
        driving = await _start(entrance, app, dispatcher)

        async def end() -> None:
            os._exit(17)

        _patch_once(pytest.MonkeyPatch(), store, where, end)
        await _finish(driving)

    asyncio.run(scenario())


@pytest.mark.parametrize("entrance", _ENTRANCES)
@pytest.mark.parametrize("where", ["stored", "preparing", "writing"])
def test_an_approval_is_answerable_after_its_worker_was_lost(entrance, where, tmp_path) -> None:
    path = tmp_path / "sessions.db"
    worker = multiprocessing.get_context("spawn").Process(target=_die, args=(entrance, where, path))
    worker.start()
    worker.join()
    assert worker.exitcode == 17

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        app, _dispatcher, tool = _open(entrance, store)
        try:
            assert (await store.load(_SESSION_ID)).status is SessionStatus.RUNNING
            await asyncio.create_task(
                app.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=_SESSION_ID, inactive_for_seconds=0)
                )
            )
            left = await asyncio.create_task(_continue(store, app, tool, entrance))
            assert left == ("tool_approval_required", True)
        finally:
            await app.aclose()

    asyncio.run(scenario())
