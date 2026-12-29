"""A decision that comes before its run has let go gets one error, and works afterwards."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from tests.core import late_copy_back_support
from tests.core._run_once_process import identity
from tests.core.late_copy_back_support import Gate, Worker
from tests.core.test_dispatch import _dispatch_request
from tests.core.test_ended_run_lets_go import (
    PAUSED,
    Sometimes,
    add_agent,
    from_another_process,
    hold_copy_back,
    pause,
    stored,
)
from tests.core.test_late_copy_back import _files, backends
from tests.core.test_late_copy_back import workers as workers

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    ResumeRequest,
    RunRequest,
    SessionStatus,
)
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.runtime import _early_decision
from cayu.runtime.loop_policies import BeforeStopDecision, LoopPolicy
from cayu.sessions import (
    InterruptSessionRequest,
    SessionExecutionInProgress,
    SessionRunEnding,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus, TaskStoreDispatcher

ASKED = {EventType.TOOL_CALL_APPROVAL_REQUESTED, EventType.SESSION_AWAITING_USER_INPUT}


async def decision(worker, asks: str, **changes):
    """The decision an application can send once it has read the stored event."""

    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    if asks == "answer":
        waiting = checkpoint["pending_user_input"]
        fields = {"input_id": waiting["input_id"], "answer": "A"}
        return UserInputResponse(**{"session_id": worker.session_id, **fields, **changes})
    waiting = checkpoint["pending_tool_approval"]
    fields = {name: waiting[name] for name in ("approval_id", "tool_round_id", "tool_call_id")}
    fields["decision"] = ToolApprovalDecision(asks)
    return ToolApprovalRequest(**{"session_id": worker.session_id, **fields, **changes})


async def send(worker, request) -> list[EventType]:
    answers = isinstance(request, UserInputResponse)
    resolve = worker.app.resolve_user_input if answers else worker.app.resolve_tool_approval
    return [event.type async for event in resolve(request)]


async def _all(stream) -> list:
    return [event async for event in stream]


async def ask(worker, held: Gate, *, inside=None, **task) -> None:
    """Run until the decision can be read, and wait there while the run still pauses."""

    request = RunRequest(
        agent_name="writer",
        session_id=worker.session_id,
        messages=[Message.text("user", "write")],
        **task,
    )
    async for event in worker.app.run(request):
        if event.type is EventType.MODEL_STARTED:
            await worker.write("draft.txt", "of the paused turn")
        if event.type in ASKED:
            if inside is not None:
                await inside()
            await held()


@backends
@pytest.mark.parametrize("task", [False, True], ids=["", "task"])
@pytest.mark.parametrize("asks", ["approve", "deny", "answer"])
def test_a_decision_before_the_run_has_let_go(workers, monkeypatch, asks, task):
    monkeypatch.setattr(Worker, "tasks", InMemoryTaskStore() if task else None)

    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, asks)
        attached = {}
        if task:
            job = await first.app.create_task(TaskCreate(type="job", assigned_agent_name="writer"))
            attached["task_id"] = job.id
        asked, held = Gate(), hold_copy_back(first)

        async def refused(status: SessionStatus) -> None:
            request = await decision(first, asks)
            before = await stored(first)
            assert before[0] is status

            async def refuse(worker) -> None:
                with pytest.raises(SessionRunEnding, match="send the same call again shortly") as e:
                    await send(worker, request)
                assert e.value.status is status

            await refuse(first)
            await refuse(second)
            with monkeypatch.context() as elsewhere:
                from_another_process(elsewhere)
                await refuse(second)
            # Another message can't go on before the decision, so it isn't told "shortly".
            for worker in (first, second):
                with pytest.raises(Exception) as other:
                    await worker.resume()
                assert not isinstance(other.value, SessionRunEnding)
            # Neither is a decision that nobody waits for.
            unknown = {"input_id" if asks == "answer" else "approval_id": "another"}
            with pytest.raises(Exception) as other:
                await send(second, await decision(first, asks, **unknown))
            assert not isinstance(other.value, SessionRunEnding)
            assert await stored(first) == before

        running = asyncio.create_task(
            ask(first, asked, inside=lambda: refused(SessionStatus.RUNNING), **attached)
        )
        await asyncio.wait(
            {running, reached := asyncio.ensure_future(asked.reached.wait())},
            return_when=asyncio.FIRST_COMPLETED,
        )
        assert reached.done(), await running
        await refused(SessionStatus.RUNNING)
        asked.opened.set()
        await held.reached.wait()
        await refused(SessionStatus.INTERRUPTED)
        held.opened.set()
        await running

        assert (await send(second, await decision(first, asks)))[-1] is EventType.SESSION_COMPLETED
        written = {"answer.txt": "after of the paused turn"} if asks == "approve" else {}
        assert _files(second) == {**PAUSED, **written}
        if task:
            assert (await Worker.tasks.load_task(job.id)).status is TaskStatus.COMPLETED
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


async def _ask_and_stay(location, root, session_id) -> None:
    worker = Worker(location, root, session_id)
    add_agent(worker.app, "deny")

    async def tell():
        print("asked", flush=True)

    await ask(worker, Gate(), inside=tell)


@backends
def test_a_decision_is_accepted_once_the_asking_process_is_gone(workers):
    async def scenario():
        second = workers()
        add_agent(second.app, "deny")
        command = [sys.executable, "-m", "tests.core.test_early_decision", *workers.arguments]
        asking = await asyncio.create_subprocess_exec(
            *command, cwd=Path(__file__).parents[2], stdout=asyncio.subprocess.PIPE
        )
        try:
            assert await asking.stdout.readline() == b"asked\n"
            request = await decision(second, "deny")
            with pytest.raises(SessionRunEnding, match="lease has expired"):
                await send(second, request)
        finally:
            asking.kill()
            await asking.wait()
        while True:
            try:
                events = await send(second, request)
                break
            except SessionRunEnding:
                await asyncio.sleep(0.1)
        assert events[-1] is EventType.SESSION_COMPLETED
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
def test_the_same_decision_twice_at_once_runs_the_call_once(workers):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, "approve")
        await pause(first)
        request = await decision(first, "approve")
        outcomes = await asyncio.gather(
            send(first, request),
            send(first, request),
            send(second, request),
            return_exceptions=True,
        )
        assert any(type(outcome) is list for outcome in outcomes), outcomes
        # Whoever comes second isn't told that the run which asked still pauses.
        assert not any(isinstance(outcome, SessionRunEnding) for outcome in outcomes), outcomes
        events = [event.type for event in await first.store.load_events(first.session_id)]
        assert events.count(EventType.TOOL_CALL_COMPLETED) == 1
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("asks", ["approve", "answer"])
def test_a_decision_that_another_one_overtakes_is_a_second_one(workers, monkeypatch, asks):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, asks)
        copying, deciding = hold_copy_back(first), Gate()
        pausing = asyncio.create_task(pause(first))
        await copying.reached.wait()
        request = await decision(first, asks)
        holds, winners = _early_decision.live_run_holds, []

        async def win():
            resolve = first.app.resolve_user_input
            if asks == "approve":
                resolve = first.app.resolve_tool_approval
            async for event in resolve(request):
                if event.type is EventType.INTERACTION_RESUMED:
                    await deciding()

        async def overtaken(*args, **kwargs):
            assert await holds(*args, **kwargs)
            monkeypatch.setattr(_early_decision, "live_run_holds", holds)
            # The run lets go, and somebody else's decision is taken, before the next read.
            copying.opened.set()
            await pausing
            winners.append(asyncio.create_task(win()))
            await deciding.reached.wait()
            return True

        monkeypatch.setattr(_early_decision, "live_run_holds", overtaken)
        # As for any second decision while the first one's run goes on.
        with pytest.raises(SessionExecutionInProgress) as refused:
            await send(second, request)
        assert not isinstance(refused.value, SessionRunEnding)
        deciding.opened.set()
        await winners[0]
        assert (await second.store.load(first.session_id)).status is SessionStatus.COMPLETED
        events = [event.type for event in await first.store.load_events(first.session_id)]
        assert events.count(EventType.MODEL_STARTED) == 2
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("asks", ["approve", "deny", "answer"])
def test_a_run_that_lets_go_during_the_call(workers, monkeypatch, asks):
    """The call is accepted, or it is refused and the same call works right away."""

    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, asks)
        asked = Gate()
        asking = asyncio.create_task(ask(first, asked))
        await asked.reached.wait()
        request, looks = await decision(first, asks), _early_decision._still_waited_for

        async def lets_go_first(*args, **kwargs):
            asked.opened.set()
            await asking
            return await looks(*args, **kwargs)

        monkeypatch.setattr(_early_decision, "_still_waited_for", lets_go_first)
        with pytest.raises(SessionRunEnding, match="send the same call again shortly") as refused:
            await send(second, request)
        assert isinstance(refused.value.__cause__, SessionExecutionInProgress)
        assert refused.value.status is SessionStatus.INTERRUPTED
        assert (await send(second, request))[-1] is EventType.SESSION_COMPLETED
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("asks", ["approve", "deny", "answer"])
def test_a_run_that_lets_go_before_the_refusal_refuses_nothing(workers, monkeypatch, asks):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, asks)
        copying = hold_copy_back(first)
        pausing = asyncio.create_task(pause(first))
        await copying.reached.wait()
        request, holds = await decision(first, asks), _early_decision.live_run_holds

        async def held_until_now(*args, **kwargs):
            assert await holds(*args, **kwargs)
            copying.opened.set()
            await pausing
            return True

        monkeypatch.setattr(_early_decision, "live_run_holds", held_until_now)
        assert (await send(second, request))[-1] is EventType.SESSION_COMPLETED
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("asks", ["approve", "answer"])
def test_a_refused_decision_that_somebody_else_made_keeps_its_error(workers, monkeypatch, asks):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, asks)
        asked = Gate()
        asking = asyncio.create_task(ask(first, asked))
        await asked.reached.wait()
        request, looks = await decision(first, asks), _early_decision._still_waited_for

        async def made_first(*args, **kwargs):
            monkeypatch.setattr(_early_decision, "_still_waited_for", looks)
            asked.opened.set()
            await asking
            await send(first, request)
            return await looks(*args, **kwargs)

        monkeypatch.setattr(_early_decision, "_still_waited_for", made_first)
        with pytest.raises(SessionExecutionInProgress) as refused:
            await send(second, request)
        assert not isinstance(refused.value, SessionRunEnding)
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("asks", ["approve", "deny", "answer"])
def test_a_decision_after_a_stop_is_not_told_to_come_back(workers, asks):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, asks)
        asked, held = Gate(), hold_copy_back(first)
        asking = asyncio.create_task(ask(first, asked))
        await asked.reached.wait()
        request = await decision(first, asks)

        async def never(worker) -> None:
            with pytest.raises(Exception) as refused:
                await send(worker, request)
            assert not isinstance(refused.value, SessionRunEnding)

        async def without_the_stops_claim():
            status, epoch, checkpoint, events = await stored(first)
            # The stop goes on meanwhile and renews this.
            checkpoint.pop("incomplete_session_recovery_claim", None)
            return status, epoch, checkpoint, events

        stop = InterruptSessionRequest(session_id=first.session_id, reason="stop")
        stopping = asyncio.create_task(_all(second.app.interrupt_session(stop)))
        while (await stored(first))[0] is SessionStatus.RUNNING:
            await asyncio.sleep(0.01)
        # The stop has won, but its run hasn't seen it, so an approval is still stored.
        before = await without_the_stops_claim()
        assert before[0] is SessionStatus.INTERRUPTING
        assert ("pending_tool_approval" in before[2]) is (asks != "answer")
        for worker in (first, second):
            await never(worker)
        assert await without_the_stops_claim() == before
        asked.opened.set()
        await held.reached.wait()
        await never(second)
        held.opened.set()
        await asyncio.gather(asking, stopping, return_exceptions=True)
        await never(second)
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("fails", ["_inspect_session_execution_owner", "load_checkpoint"])
def test_a_look_that_fails_leaves_the_refusal_alone(workers, monkeypatch, fails):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, "approve")
        asked = Gate()
        asking = asyncio.create_task(ask(first, asked))
        await asked.reached.wait()
        request = await decision(first, "approve")
        look = "_asking_run" if fails.startswith("_inspect") else "_early_error"
        looks = getattr(_early_decision, look)

        async def with_a_broken_store(*args, **kwargs):
            async def broken(*_args, **_kwargs):
                raise ConnectionError("store unreachable")

            with monkeypatch.context() as patch:
                patch.setattr(second.app._runtime_session_store, fails, broken)
                return await looks(*args, **kwargs)

        monkeypatch.setattr(_early_decision, look, with_a_broken_store)
        with pytest.raises(SessionExecutionInProgress) as refused:
            await send(second, request)
        assert not isinstance(refused.value, SessionRunEnding)
        asked.opened.set()
        await asking
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


class StopsAtTheEnd(LoopPolicy):
    """Interrupts one worker's turn, without a decision that anybody has to make."""

    execution_profile_identity = identity("stops-at-the-end")

    def __init__(self, stops: bool) -> None:
        self.stops = stops

    async def before_stop(self, context) -> BeforeStopDecision:
        if self.stops:
            return BeforeStopDecision.interrupt("stop here")
        return BeforeStopDecision.complete()


@backends
@pytest.mark.parametrize("turn", ["failed", "interrupted"])
@pytest.mark.parametrize("lost", [False, True], ids=["", "lost"])
def test_a_message_after_an_ended_turn_says_whether_waiting_helps(workers, monkeypatch, turn, lost):
    monkeypatch.setattr(Worker, "tasks", InMemoryTaskStore())
    policies = [StopsAtTheEnd(turn == "interrupted"), StopsAtTheEnd(False)]

    def build(**options):
        return CayuApp(**options, loop_policies=[policies.pop(0)])

    monkeypatch.setattr(late_copy_back_support, "CayuApp", build)

    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            fails = worker is first and turn == "failed"
            worker.app.register_provider(Sometimes(fails=fails))
            worker.app.register_agent(
                AgentSpec(name="hopeful", model="fake-model", provider_name="sometimes")
            )
        held = hold_copy_back(first)
        request = RunRequest(
            agent_name="hopeful",
            session_id=first.session_id,
            messages=[Message.text("user", "answer")],
        )

        async def fail():
            async for _event in first.app.run(request):
                pass

        failing = asyncio.create_task(fail())
        await held.reached.wait()
        ended = await first.store.load(first.session_id)
        assert ended.status.value == turn
        if turn == "failed":
            with pytest.raises(SessionRunEnding, match=r"shortly.*recover_incomplete_session"):
                await first.resume()
        else:
            # Only a failed turn's error changed.
            with pytest.raises(SessionRunFenced):
                await first.resume()
        # The run lets go by moving the epoch, so waiting doesn't help who names it.
        pinned = ResumeRequest(
            session_id=first.session_id,
            messages=[Message.text("user", "go on")],
            expected_run_epoch=ended.run_epoch,
        )
        with pytest.raises(SessionRunFenced):
            await _all(first.app.resume(pinned))
        if lost:
            from_another_process(monkeypatch)
            await first.lose_lease()
            while (await second.store._inspect_session_execution_owner(first.session_id)).state == (
                "executing"
            ):
                await asyncio.sleep(0.1)
            # Waiting alone doesn't end this one, as the error said.
            with pytest.raises(SessionRunFenced, match="still owns"):
                await second.resume()
            await second.app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=first.session_id, inactive_for_seconds=1
                )
            )
        else:
            # The application that still finishes the run queues the next turn.
            dispatcher = TaskStoreDispatcher(Worker.tasks)
            await dispatcher.submit(first.app, _dispatch_request(first.session_id, "next"))
            left = await dispatcher.process_next(first.app, worker_id="first")
            assert left.metadata["requeued"] is True
            held.opened.set()
            await asyncio.gather(failing, return_exceptions=True)
            await dispatcher.process_next(second.app, worker_id="second")
        await second.resume()
        assert (await second.store.load(first.session_id)).status is SessionStatus.COMPLETED
        held.opened.set()
        await asyncio.gather(failing, return_exceptions=True)
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


def test_the_error_is_public_and_says_what_to_do() -> None:
    for status in (SessionStatus.RUNNING, SessionStatus.INTERRUPTED, SessionStatus.FAILED):
        error = SessionRunEnding("session", status)
        assert isinstance(error, SessionExecutionInProgress)
        text = str(error)
        assert text.index("stream") < text.index("shortly") < text.index("process is gone")
        assert ("recover_incomplete_session" in text) is (status is not SessionStatus.RUNNING)


if __name__ == "__main__":
    asyncio.run(_ask_and_stay(*sys.argv[1:]))
