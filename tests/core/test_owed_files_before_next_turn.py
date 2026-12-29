"""No turn begins on a session whose lost worker still owes its files."""

import asyncio
import logging
import traceback
import uuid

import pytest
from tests.core.late_copy_back_support import MARKER, Worker
from tests.core.test_ended_run_lets_go import (
    PAUSED,
    Calls,
    Write,
    add_agent,
    decide,
    from_another_process,
    pause,
    stored,
)
from tests.core.test_late_copy_back import _files, backends
from tests.core.test_late_copy_back import workers as workers

import cayu.environments.bindings as bindings
from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.approvals.tools import ToolApprovalRecoveryOutcome
from cayu.providers import ModelStreamEvent
from cayu.runtime import _stored_approval_finisher
from cayu.sessions import ForkRefusalReason, ForkRefused, InMemorySessionStore, SessionOwesFiles
from cayu.sessions._decided_approvals import DecidedApproval
from cayu.sessions.records import SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import ForkSessionRequest, ResumeRequest
from cayu.tasks import InMemoryTaskStore, TaskStoreDispatcher, session_wakes
from cayu.tasks.dispatch import DispatchRequest
from cayu.tools import SleepUntilTool
from cayu.tools.base import ToolEffect
from cayu.tools.rounds import ToolRoundRecoveryRequest
from cayu.workspaces import LocalWorkspace


class Source:
    """The source folder of every worker. While it is ``away``, nobody can write there."""

    def __init__(self, monkeypatch):
        self.away = False
        write = LocalWorkspace.write_bytes

        async def write_bytes(workspace, *args, **kwargs):
            if workspace.id == "source" and self.away:
                raise OSError("The source can't be written.")
            return await write(workspace, *args, **kwargs)

        monkeypatch.setattr(LocalWorkspace, "write_bytes", write_bytes)


@pytest.fixture
def source(monkeypatch):
    return Source(monkeypatch)


@pytest.fixture(autouse=True)
def tasks(monkeypatch):
    monkeypatch.setattr(Worker, "tasks", InMemoryTaskStore())


def _sleeper(app):
    def respond(request):
        if any(message.role == "tool" for message in request.messages):
            return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        return [
            ModelStreamEvent.tool_call(
                id="call-1", name="sleep_until", arguments={"duration_seconds": 1}
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app.register_provider(Calls(response_factory=respond, name="sleeps"))
    app.register_agent(
        AgentSpec(name="sleeper", model="fake-model", provider_name="sleeps"),
        tools=[SleepUntilTool()],
    )


class _Note(Write):
    spec = Write.spec.model_copy(update={"effect": ToolEffect.NONE})


def _worker(workers, asks="approve"):
    worker = workers()
    add_agent(worker.app, "answer" if asks == "answer" else "approve")
    _sleeper(worker.app)
    worker.app.register_agent(
        AgentSpec(name="noter", model="fake-model", provider_name="calls"), tools=[_Note()]
    )
    return worker


async def _turn(worker, agent, **task):
    request = RunRequest(
        agent_name=agent,
        session_id=worker.session_id,
        messages=[Message.text("user", "go")],
        **task,
    )
    async for event in worker.app.run(request):
        if event.type is EventType.MODEL_STARTED:
            await worker.write("draft.txt", "of the paused turn")


async def _lose(first, source, monkeypatch, turn):
    """Run ``turn`` on ``first``, which can't copy its files back and is lost after that."""

    source.away = True
    await asyncio.gather(turn, return_exceptions=True)
    source.away = False
    await first.lose_lease()
    from_another_process(monkeypatch)
    monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
    async with asyncio.timeout(30):
        while (
            await first.store._inspect_session_execution_owner(first.session_id)
        ).state == "executing":
            await asyncio.sleep(0.1)
    assert MARKER in await first.store.load_checkpoint(first.session_id)
    assert "draft.txt" not in _files(first)


async def _goes_on(worker, asks):
    if asks != "wake":
        return (await decide(worker, asks))[-1]
    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    wake_id = checkpoint["pending_wake"]["continuation"]["input_id"]
    return await session_wakes.deliver_session_wake(
        worker.app, session_id=worker.session_id, wake_id=wake_id
    )


async def _recover(worker):
    return await worker.app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id=worker.session_id, inactive_for_seconds=0)
    )


def _open_work(checkpoint):
    keys = ("pending_tool_approval", "pending_user_input", "pending_wake", "pending_tool_round")
    return {key: checkpoint[key] for key in keys if checkpoint.get(key)}


PAUSES = ["approve", "deny", "answer", "wake"]


@backends
@pytest.mark.parametrize("asks", PAUSES)
def test_whoever_goes_on_from_a_pause_saves_the_files_first(workers, source, monkeypatch, asks):
    async def scenario():
        first, second = _worker(workers, asks), _worker(workers, asks)
        turn = _turn(first, "sleeper") if asks == "wake" else pause(first)
        await _lose(first, source, monkeypatch, turn)

        # The source is still away: nothing is lost, and the pause stays as it was.
        source.away = True
        before = await stored(second)
        for _ in range(2):
            with pytest.raises(SessionOwesFiles, match="recover_incomplete_session") as refused:
                await _goes_on(second, asks)
            assert "discard_session_sandbox" in str(refused.value)
        now = await stored(second)
        assert now[0] is before[0] is SessionStatus.INTERRUPTED
        assert _open_work(now[2]) == _open_work(before[2])
        assert (second.target / "draft.txt").read_text() == "of the paused turn"

        source.away = False
        await _goes_on(second, asks)
        written = {"answer.txt": "after of the paused turn"} if asks == "approve" else {}
        assert _files(second) == {**PAUSED, **written}
        assert (await second.store.load(second.session_id)).status is SessionStatus.COMPLETED
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("asks", PAUSES)
def test_the_same_decision_counts_after_the_files_were_given_up(workers, source, monkeypatch, asks):
    async def scenario():
        first, second = _worker(workers, asks), _worker(workers, asks)
        turn = _turn(first, "sleeper") if asks == "wake" else pause(first)
        await _lose(first, source, monkeypatch, turn)
        source.away = True
        with pytest.raises(SessionOwesFiles):
            await _goes_on(second, asks)
        await second.app.discard_session_sandbox(second.session_id, reason="gone")
        source.away = False
        if asks == "approve":
            # The tool reads the file that was given up.
            (second.source / "draft.txt").write_text("of the paused turn")
        await _goes_on(second, asks)
        assert (await second.store.load(second.session_id)).status is SessionStatus.COMPLETED
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


def _loses(first, lost):
    """The store doesn't take the tool's ``lost`` event, so the turn ends with an open round."""

    append = first.store.append_events

    async def append_events(session_id, events):
        if any(event.type is lost for event in events):
            raise OSError("The tool's event was not stored.")
        await append(session_id, events)

    first.store.append_events = append_events


async def _open_round(workers, source, monkeypatch, lost):
    first, second = _worker(workers), _worker(workers)
    _loses(first, lost)
    await _lose(first, source, monkeypatch, _turn(first, "noter"))
    status, _, checkpoint, _ = await stored(second)
    assert status is SessionStatus.FAILED
    assert checkpoint["pending_tool_round"]
    return first, second


async def _record_the_call(worker):
    opened = (await worker.store.load_checkpoint(worker.session_id))["pending_tool_round"]
    recovery = ToolRoundRecoveryRequest(
        session_id=worker.session_id,
        round_id=opened["tool_round_id"],
        tool_call_id=opened["tool_calls"][0]["tool_call_id"],
        outcome=ToolApprovalRecoveryOutcome.COMPLETED,
        message="recorded outside",
    )
    return [event.type async for event in worker.app.recover_tool_round(recovery)][-1]


ROUND_SAVED = {**PAUSED, "answer.txt": "after of the paused turn"}


@backends
def test_a_call_recorded_by_hand_saves_the_files_first(workers, source, monkeypatch):
    async def scenario():
        first, second = await _open_round(
            workers, source, monkeypatch, EventType.TOOL_CALL_COMPLETED
        )
        source.away = True
        before = _open_work((await stored(second))[2])
        with pytest.raises(SessionOwesFiles):
            await _record_the_call(second)
        assert _open_work((await stored(second))[2]) == before
        source.away = False
        assert await _record_the_call(second) is EventType.SESSION_COMPLETED
        assert _files(second) == ROUND_SAVED
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("way", ["recovery", "discard"])
@pytest.mark.parametrize("lost", [EventType.TOOL_CALL_STARTED, EventType.TOOL_CALL_COMPLETED])
def test_an_open_round_leaves_a_way_out(workers, source, monkeypatch, way, lost):
    async def scenario():
        first, second = await _open_round(workers, source, monkeypatch, lost)
        before = _open_work((await stored(second))[2])
        if way == "recovery":
            result = await second.app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=second.session_id, inactive_for_seconds=0
                )
            )
            repaired = IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION
            assert repaired in result.actions, result
            assert _files(second)["draft.txt"] == "of the paused turn"
        else:
            await second.app.discard_session_sandbox(second.session_id, reason="gone")
        status, _, checkpoint, _ = await stored(second)
        assert status is SessionStatus.FAILED
        assert MARKER not in checkpoint
        # The call is still a person's to settle.
        assert _open_work(checkpoint) == before
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("copies", [True, False], ids=["with-checkpoint", "without"])
def test_a_fork_waits_for_the_files_of_its_source(workers, source, monkeypatch, copies):
    async def scenario():
        first, second = _worker(workers), _worker(workers)
        await _lose(first, source, monkeypatch, first.run())
        before = await stored(second)
        child = f"{second.session_id}-child"
        fork = ForkSessionRequest(
            source_session_id=second.session_id, session_id=child, copy_checkpoint=copies
        )
        with pytest.raises(ForkRefused, match="recover_incomplete_session") as refused:
            async for _ in second.app.fork_session(fork):
                pass
        assert refused.value.reason is ForkRefusalReason.SOURCE_NEEDS_RECOVERY
        assert "transcript_cursor" in str(refused.value)
        assert await second.store.load(child) is None
        assert await stored(second) == before
        # Going on beside it, from the end of its transcript, was never in the way.
        beside = ForkSessionRequest(
            source_session_id=second.session_id,
            session_id=f"{child}-beside",
            copy_checkpoint=False,
            transcript_cursor=len(await second.store.load_transcript(second.session_id)),
        )
        async for _ in second.app.fork_session(beside):
            pass
        assert MARKER not in (await second.store.load_checkpoint(beside.session_id) or {})
        assert await stored(second) == before
        await second.app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=second.session_id, inactive_for_seconds=0)
        )
        async for _ in second.app.fork_session(fork):
            pass
        assert await second.store.load(child) is not None
        assert _files(second) == {"kept.txt": "kept", "answer.txt": "saved answer"}
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


def _said(error):
    """``error`` with everything it was raised from or together with."""

    return "".join(traceback.format_exception(error))


@backends
@pytest.mark.parametrize("asks", ["approve", "answer"])
def test_a_turn_that_cannot_save_its_own_files_says_why(workers, source, monkeypatch, asks):
    async def scenario():
        first, second = _worker(workers, asks), _worker(workers, asks)
        await pause(first)
        await first.close()
        source.away = True
        # The turn goes on, and ends like one after a new message: failed, with its files owed.
        assert await _goes_on(second, asks) is EventType.SESSION_FAILED
        status, _, checkpoint, _ = await stored(second)
        assert status is SessionStatus.FAILED
        assert MARKER in checkpoint
        source.away = False
        # Its worker lives and copies them itself, so nobody else has to.
        assert await second.app.drain_environment_cleanups(timeout_s=30)
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        assert _files(second)["draft.txt"] == "of the paused turn"
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
def test_a_paused_session_is_closed_once_its_files_are_saved(workers, source, monkeypatch):
    async def scenario():
        first, second = _worker(workers), _worker(workers)
        await _lose(first, source, monkeypatch, pause(first))
        with pytest.raises(SessionStatusConflict, match="recover_incomplete_session"):
            await second.app.close_session(second.session_id, reason="nobody continues it")
        assert (second.target / "draft.txt").read_text() == "of the paused turn"
        await _recover(second)
        assert _files(second) == PAUSED
        await second.app.close_session(second.session_id, reason="nobody continues it")
        assert (await second.store.load(second.session_id)).status is SessionStatus.FAILED
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


def _dispatch(session_id):
    return DispatchRequest(
        session_id=session_id,
        dispatch_id=f"dispatch-{uuid.uuid4().hex}",
        messages=[Message.text("user", "go on")],
    )


@backends
@pytest.mark.parametrize("way", ["resume", "inline", "queue"])
def test_a_new_message_still_saves_the_files_itself(workers, source, monkeypatch, way):
    async def scenario():
        first, second = _worker(workers), _worker(workers)
        await _lose(first, source, monkeypatch, first.run())
        if way == "resume":
            request = ResumeRequest(
                session_id=second.session_id, messages=[Message.text("user", "go on")]
            )
            async for _ in second.app.resume(request):
                pass
        elif way == "inline":
            async for _ in second.app.dispatch_inline(_dispatch(second.session_id)):
                pass
        else:
            queue = TaskStoreDispatcher(Worker.tasks)
            await queue.submit(second.app, _dispatch(second.session_id))
            assert await queue.process_next(second.app, worker_id="second") is not None
        assert _files(second) == {"kept.txt": "kept", "answer.txt": "saved answer"}
        assert (await second.store.load(second.session_id)).status is SessionStatus.COMPLETED
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize(
    ("settled", "recovers_after"), [("by-itself", 0), ("by-itself", 1), ("by-hand", 3600)]
)
def test_a_dispatch_that_waits_for_files_holds_up_no_other(
    workers, source, monkeypatch, settled, recovers_after
):
    async def scenario():
        first, second = _worker(workers), _worker(workers)
        await _lose(first, source, monkeypatch, first.run())
        other = f"{second.session_id}-other"
        request = RunRequest(
            agent_name="assistant",
            session_id=other,
            environment_name="plain",
            messages=[Message.text("user", "go")],
        )
        async for _ in second.app.run(request):
            pass
        queue = TaskStoreDispatcher(
            Worker.tasks, recover_stalled_sessions_after_seconds=recovers_after
        )
        waiting = _dispatch(second.session_id)
        await queue.submit(second.app, waiting)
        await queue.submit(second.app, _dispatch(other))
        source.away = True
        handled = [await queue.process_next(second.app, worker_id="second") for _ in range(2)]
        assert [handle.session_id for handle in handled] == [second.session_id, other]
        assert handled[0].metadata["requeued"]
        assert (second.target / "answer.txt").read_text() == "saved answer"

        if settled == "by-hand":
            # Another failed attempt is a new run of the session, and changes nothing.
            with pytest.raises(Exception, match="copy") as failed:
                await _recover(second)
            assert "retained environment" not in _said(failed.value)
            assert await queue.process_next(second.app, worker_id="second") is None
        source.away = False
        if settled == "by-hand":
            await _recover(second)
        async with asyncio.timeout(60):
            while (await second.store.load(second.session_id)).status is not (
                SessionStatus.COMPLETED
            ) or "answer.txt" not in _files(second):
                await queue.process_next(second.app, worker_id="second")
        assert _files(second) == {"kept.txt": "kept", "answer.txt": "saved answer"}
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


def test_a_stored_decision_asks_once_for_files_that_cannot_be_saved(monkeypatch, caplog):
    """Each failed attempt is a new run of the session, which must not start the next one."""

    async def scenario():
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_agent(AgentSpec(name="writer", model="fake-model"))
        finisher = _stored_approval_finisher.StoredApprovalFinisher(app)
        owed, tried = [True], []

        async def finish(session_id, _approval_id):
            tried.append(session_id)
            if owed[0]:
                raise SessionOwesFiles(session_id, SessionStatus.INTERRUPTED)
            yield

        async def marker(_store, _session_id):
            if unreadable[0]:
                raise ConnectionError("temporary")
            return {"outcome": "interrupted"} if owed[0] else None

        unreadable = [False]
        monkeypatch.setattr(app, "_finish_stored_approval", finish)
        monkeypatch.setattr(_stored_approval_finisher, "owed_marker", marker)

        async def meet(run_epoch):
            finisher.offer([DecidedApproval("paused", run_epoch, "writer", "approval", None)])
            await finisher.settle()

        with caplog.at_level(logging.WARNING, _stored_approval_finisher.__name__):
            for run_epoch in (1, 1, 2, 3):
                await meet(run_epoch)
            assert tried == ["paused"]
            assert len(caplog.records) == 1
            assert "discard_session_sandbox" in caplog.text
            # A pass can meet the run that saves them while it still does, and the store can
            # fail to answer. Neither may be the last word on that run.
            await meet(4)
            unreadable[0] = True
            await meet(4)
            # As long as it fails, each offer asks once and none starts another.
            failures = len(caplog.records)
            for _ in range(3):
                await meet(4)
            assert len(caplog.records) == failures + 3
            assert tried == ["paused"]
            assert "ConnectionError" in caplog.text
            unreadable[0] = owed[0] = False
            await meet(4)
            await meet(4)
            assert tried == ["paused", "paused"]
            # A server that starts afterwards reads it from the store and doesn't need the signal.
            decided = DecidedApproval("paused", 4, "writer", "approval", None)

            async def listed(_store):
                return [decided]

            monkeypatch.setattr(InMemorySessionStore, "list_decided_approvals", listed)
            finisher = _stored_approval_finisher.StoredApprovalFinisher(app)
            await finisher.read_store()
            await finisher.settle()
        assert tried == ["paused"] * 3
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))
