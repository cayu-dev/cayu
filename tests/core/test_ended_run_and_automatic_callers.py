"""No write takes a session from a run that still copies its files back, whoever asks."""

import asyncio
from datetime import timedelta

import pytest
from tests.core._run_once_process import identity
from tests.core.late_copy_back_support import Gate, Worker
from tests.core.test_ended_run_lets_go import (
    PAUSED,
    Calls,
    Write,
    add_agent,
    decide,
    from_another_process,
    hold_copy_back,
    pause,
    stored,
)
from tests.core.test_late_copy_back import _files, backends
from tests.core.test_late_copy_back import workers as workers

from cayu import AgentSpec, EventType, Message, RunRequest, SessionStatus
from cayu.approvals.tools import ToolApprovalRecoveryOutcome
from cayu.environments import Environment, EnvironmentSpec
from cayu.providers import ModelStreamEvent
from cayu.runtime._failure_ownership import recover_unattended
from cayu.sessions import SessionRunEnding
from cayu.sessions.queries import SessionQuery
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tasks import InMemoryTaskStore, TaskStatus, run_task_worker, session_wakes
from cayu.tools import SleepUntilTool
from cayu.tools.rounds import ToolRoundRecoveryRequest
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.workspaces import LocalWorkspace


def _add_caller(app, agent: str, tool: str, arguments: dict, tools: list) -> None:
    """An agent that calls ``tool`` once and is done with its result."""

    def respond(request):
        if any(message.role == "tool" for message in request.messages):
            return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        return [
            ModelStreamEvent.tool_call(id="call-1", name=tool, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app.register_provider(Calls(response_factory=respond, name=agent))
    app.register_agent(AgentSpec(name=agent, model="fake-model", provider_name=agent), tools=tools)


async def _run(worker, agent: str) -> None:
    request = RunRequest(
        agent_name=agent,
        session_id=worker.session_id,
        messages=[Message.text("user", "go")],
    )
    async for event in worker.app.run(request):
        if event.type is EventType.MODEL_STARTED:
            await worker.write("draft.txt", PAUSED["draft.txt"])


async def _close(*workers) -> None:
    for worker in workers:
        assert (await worker.close()).settled


@backends
def test_a_copy_back_that_is_tried_again_keeps_the_session(workers):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, "approve")
        held, finalize, tries = (
            Gate(),
            first.lifecycle._finalize_binding_with_disposal_checkpoint,
            [],
        )

        async def fail_once(*args, **kwargs):
            tries.append(None)
            if len(tries) == 1:
                raise OSError("The disk is full.")
            await held()
            return await finalize(*args, **kwargs)

        first.lifecycle._finalize_binding_with_disposal_checkpoint = fail_once
        # Its stream has ended, and only the application still owes the files.
        await pause(first)
        assert "draft.txt" not in _files(first)
        # Between two tries nothing runs, and the files are owed all the same.
        between = await stored(first)
        with pytest.raises(SessionRunEnding):
            await decide(second, "approve")
        assert await stored(first) == between
        trying = asyncio.create_task(first.app.drain_environment_cleanups(timeout_s=60))
        await held.reached.wait()
        before = await stored(first)
        with pytest.raises(SessionRunEnding):
            await decide(second, "approve")
        assert await stored(first) == before
        held.opened.set()
        assert await trying
        assert _files(first) == PAUSED
        assert (await decide(second, "approve"))[-1] is EventType.SESSION_COMPLETED
        assert _files(second) == {**PAUSED, "answer.txt": "after of the paused turn"}
        await _close(first, second)

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("other_process", [False, True], ids=["other-app", "other-process"])
@pytest.mark.parametrize("cut", ["cancelled", "closed"])
def test_a_copy_back_that_was_cut_keeps_the_session(workers, monkeypatch, cut, other_process):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, "approve")
        copying = Gate()

        async def fail(*_args, **_kwargs):
            if cut == "cancelled":
                await copying()
            raise OSError("The disk is full.")

        finalize = first.lifecycle._finalize_binding_with_disposal_checkpoint
        first.lifecycle._finalize_binding_with_disposal_checkpoint = fail
        pausing = asyncio.create_task(pause(first))
        if cut == "cancelled":
            await copying.reached.wait()
            pausing.cancel()
        await asyncio.gather(pausing, return_exceptions=True)
        if cut == "closed":
            # It tried once more on its way out, and still owes the files.
            assert not (await first.app.aclose(timeout_s=5)).settled
        before = await stored(first)
        with monkeypatch.context() as elsewhere:
            if other_process:
                from_another_process(elsewhere)
            with pytest.raises(SessionRunEnding):
                await decide(second, "approve")
        assert await stored(first) == before
        assert "draft.txt" not in _files(second)

        if cut == "cancelled":
            first.lifecycle._finalize_binding_with_disposal_checkpoint = finalize
            assert await first.app.drain_environment_cleanups(timeout_s=60)
        else:
            # A person says that the run is lost, and the recovery makes its copy-back.
            await second.app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=second.session_id)
            )
        assert _files(second) == PAUSED
        assert (await decide(second, "approve"))[-1] is EventType.SESSION_COMPLETED
        assert _files(second) == {**PAUSED, "answer.txt": "after of the paused turn"}
        await second.close()
        await first.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


class _Stubborn(Write):
    """It takes its time to stop, and nobody learns what it did."""

    def __init__(self) -> None:
        self.started, self.stopping = asyncio.Event(), Gate()

    async def run(self, ctx, args):
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await self.stopping()


@backends
def test_a_stop_that_beats_a_manual_recovery_keeps_its_files(workers, monkeypatch):
    async def scenario():
        first, second, tool = workers(), workers(), _Stubborn()
        for worker in (first, second):
            _add_caller(worker.app, "free", "write", {}, [tool])
        held = hold_copy_back(first)

        async def stop():
            request = InterruptSessionRequest(session_id=first.session_id, reason="stop")
            async for _ in first.app.interrupt_session(request):
                pass

        running = asyncio.create_task(_run(first, "free"))
        await tool.started.wait()
        stopping = asyncio.create_task(stop())
        await tool.stopping.reached.wait()
        from_another_process(monkeypatch)
        status, epoch, checkpoint, _ = await stored(first)
        assert status is SessionStatus.INTERRUPTING
        ownership = second.app._recovery_ownership
        reserve, refused = ownership.reserve_and_fence_incomplete_recovery, []

        async def and_then_the_run_ends(*args, **kwargs):
            # The first try finds the stop. Before the second the run has ended.
            try:
                return await reserve(*args, **kwargs)
            except Exception as error:
                refused.append(type(error).__name__)
                raise
            finally:
                tool.stopping.opened.set()
                await held.reached.wait()

        ownership.reserve_and_fence_incomplete_recovery = and_then_the_run_ends
        opened = checkpoint["pending_tool_round"]
        recovery = ToolRoundRecoveryRequest(
            session_id=second.session_id,
            round_id=opened["tool_round_id"],
            tool_call_id=opened["tool_calls"][0]["tool_call_id"],
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="recorded outside",
        )
        with pytest.raises(SessionRunEnding):
            async for _ in second.app.recover_tool_round(recovery):
                pass
        assert refused == ["_ManualRecoveryInterrupted", "SessionRunEnding"]
        assert (await stored(first))[:2] == (SessionStatus.INTERRUPTED, epoch)
        held.opened.set()
        await asyncio.gather(running, stopping)
        assert _files(first) == PAUSED
        await _close(first, second)

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
def test_a_parent_goes_on_once_its_files_are_back(workers, monkeypatch):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, "approve")
            bare = EnvironmentSpec(name="bare", execution_profile_identity=identity("bare"))
            workspace = LocalWorkspace(worker.source, workspace_id="bare")
            worker.app.register_environment(Environment(bare, workspace=workspace))
            helper = SubagentSpec(agent_name="writer", environment_name="bare")
            delegate = SubagentTool(
                worker.app,
                agents={"helper": helper},
                execution_profile_identity=identity("subagent"),
            )
            asked = {"agent": "helper", "task": "write"}
            _add_caller(worker.app, "parent", "subagent", asked, [delegate])
        held = hold_copy_back(first)
        running = asyncio.create_task(_run(first, "parent"))
        await held.reached.wait()
        from_another_process(monkeypatch)
        before = await stored(first)
        family = SessionQuery(parent_session_id=first.session_id)
        [child] = (await first.store.list_sessions(family)).sessions
        parent, second.session_id = second.session_id, child.id
        assert (await decide(second, "deny"))[-1] is EventType.SESSION_COMPLETED
        second.session_id = parent
        await second.app.recover_persisted_event_side_effects()
        # The child's end stays owed to the parent.
        assert await stored(first) == before

        held.opened.set()
        await running
        assert _files(first) == PAUSED
        await second.app.recover_persisted_event_side_effects()
        assert (await stored(first))[0] is SessionStatus.COMPLETED
        await _close(first, second)

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
def test_a_wake_comes_back_once_the_files_are_back(workers, monkeypatch):
    monkeypatch.setattr(Worker, "tasks", InMemoryTaskStore())
    monkeypatch.setattr(session_wakes, "_RETRY_BACKOFF", timedelta(seconds=0.2))

    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            _add_caller(
                worker.app, "sleeper", "sleep_until", {"duration_seconds": 1}, [SleepUntilTool()]
            )
        held = hold_copy_back(first)
        running = asyncio.create_task(_run(first, "sleeper"))
        await held.reached.wait()
        from_another_process(monkeypatch)
        status, epoch, checkpoint, _ = await stored(first)
        wake = checkpoint["pending_wake"]["continuation"]["input_id"]

        async def no_other_work(_app, task, _worker_id):
            raise AssertionError(task)

        working = asyncio.create_task(
            run_task_worker(second.app, Worker.tasks, no_other_work, worker_id="second")
        )

        async def tried():
            return (await session_wakes.session_wake_attempts(second.app, wake))[0]

        while (await tried()).status is not TaskStatus.FAILED:
            await asyncio.sleep(0.05)
        assert (await tried()).error["error"] == "SessionRunEnding"
        assert (await stored(first))[:2] == (status, epoch)
        held.opened.set()
        await running
        assert _files(first) == PAUSED
        while (await stored(first))[0] is not SessionStatus.COMPLETED:
            assert not working.done(), working
            await asyncio.sleep(0.05)
        working.cancel()
        await asyncio.gather(working, return_exceptions=True)
        await _close(first, second)

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("asked", ["by-cayu", "by-a-person"])
def test_only_a_persons_word_takes_an_ending_run(workers, monkeypatch, asked):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, "approve")
        held = hold_copy_back(first)
        pausing = asyncio.create_task(pause(first))
        await held.reached.wait()
        from_another_process(monkeypatch)
        before = await stored(first)
        request = IncompleteSessionRecoveryRequest(session_id=first.session_id)
        if asked == "by-cayu":
            left = await recover_unattended(second.app, request)
            assert left.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
            assert await stored(first) == before
        else:
            await second.app.recover_incomplete_session(request)
            assert (await stored(first))[1] > before[1]
        held.opened.set()
        await asyncio.gather(pausing, return_exceptions=True)
        if asked == "by-cayu":
            assert _files(first) == PAUSED
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))
