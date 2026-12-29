"""Nobody takes a paused session from a run that is still copying its workspace back."""

import asyncio
import uuid

import pytest
from tests.core._run_once_process import identity
from tests.core.late_copy_back_support import Gate, Worker, open_store
from tests.core.test_dispatch import _dispatch_request
from tests.core.test_late_copy_back import _files, backends
from tests.core.test_late_copy_back import workers as workers

from cayu import AgentSpec, EventType, Message, RunRequest, SessionStatus
from cayu.approvals.tools import (
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import UserInputResponse
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime import _failure_ownership, _session_checkpoint_admission
from cayu.sessions import (
    InMemorySessionStore,
    PendingActionQuery,
    SessionIdentity,
    SessionRunEnding,
)
from cayu.sessions._ending_run import LeavesEndingRuns, leaving_ending_runs
from cayu.sessions.authority import SessionRunFenced
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskHandlerOutcome,
    TaskQuery,
    TaskStatus,
    TaskStoreDispatcher,
    run_task_worker,
)
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.tools.rounds import ToolRoundRecoveryRequest
from cayu.tools.user_input import UserInputTool

PAUSED = {"kept.txt": "kept", "draft.txt": "of the paused turn"}


class Write(Tool):
    spec = ToolSpec(
        name="write",
        description="Write the answer.",
        input_schema={"type": "object", "properties": {}},
        execution_profile_identity=identity("write"),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        draft = await ctx.workspace.read_bytes("draft.txt")
        await ctx.workspace.write_bytes("answer.txt", b"after " + draft.content)
        return ToolResult(content="Written.")


class Calls(ScriptedModelProvider):
    execution_profile_identity = identity("provider")


def add_agent(app, asks: str) -> None:
    name, arguments = ("ask_user", {"question": "Which?"}) if asks == "answer" else ("write", {})
    call = [
        ModelStreamEvent.tool_call(id="call-1", name=name, arguments=arguments),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]
    done = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]

    def respond(request):
        return done if any(message.role == "tool" for message in request.messages) else call

    app.register_provider(Calls(response_factory=respond, name="calls"))
    app.register_agent(
        AgentSpec(name="writer", model="fake-model", provider_name="calls"),
        tools=[Write(), UserInputTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["write"]),
    )


async def pause(worker, **task) -> None:
    request = RunRequest(
        agent_name="writer",
        session_id=worker.session_id,
        messages=[Message.text("user", "write")],
        **task,
    )
    async for event in worker.app.run(request):
        if event.type is EventType.MODEL_STARTED:
            await worker.write("draft.txt", "of the paused turn")


async def decide(worker, asks: str, **task) -> list[EventType]:
    [waiting] = (
        await worker.store.query_pending_actions(PendingActionQuery(session_id=worker.session_id))
    ).actions
    if asks == "answer":
        stream = worker.app.resolve_user_input(
            UserInputResponse(session_id=worker.session_id, input_id=waiting.input_id, answer="A")
        )
    else:
        stream = worker.app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=worker.session_id,
                approval_id=waiting.approval_id,
                tool_round_id=waiting.round_id,
                tool_call_id=waiting.tool_call_id,
                decision=ToolApprovalDecision(asks),
                **task,
            )
        )
    return [event.type async for event in stream]


def hold_copy_back(worker) -> Gate:
    """The worker stops after the pause is stored, before it copies its files back."""

    held = Gate()
    finalize = worker.lifecycle._finalize_binding_with_disposal_checkpoint

    async def hold(*args, **kwargs):
        await held()
        return await finalize(*args, **kwargs)

    worker.lifecycle._finalize_binding_with_disposal_checkpoint = hold
    return held


async def stored(worker):
    session = await worker.store.load(worker.session_id)
    events = await worker.store.load_events(worker.session_id)
    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    return session.status, session.run_epoch, checkpoint, len(events)


def from_another_process(monkeypatch) -> None:
    monkeypatch.setattr(_failure_ownership, "process_owner_id", lambda: "another-process")
    for name in ("process_has_active_session", "process_retains_environment_cleanup"):
        monkeypatch.setattr(_failure_ownership, name, lambda *_, **__: False)


@backends
@pytest.mark.parametrize("asks", ["approve", "deny", "answer"])
@pytest.mark.parametrize("other_process", [True, False], ids=["other-process", "other-app"])
def test_a_decision_is_refused_until_the_files_are_back(workers, monkeypatch, asks, other_process):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, asks)
        held = hold_copy_back(first)
        pausing = asyncio.create_task(pause(first))
        await held.reached.wait()
        if other_process:
            from_another_process(monkeypatch)
        before = await stored(first)
        assert before[0] is SessionStatus.INTERRUPTED
        for _ in range(2):
            with pytest.raises(SessionRunEnding, match="send the same call again shortly"):
                await decide(second, asks)
        # Nothing was claimed, and no workspace was bound.
        assert await stored(first) == before
        assert not second.lifecycle._active_environment_setups

        held.opened.set()
        await pausing
        assert _files(first) == PAUSED
        assert (await decide(second, asks))[-1] is EventType.SESSION_COMPLETED
        written = {"answer.txt": "after of the paused turn"} if asks == "approve" else {}
        assert _files(second) == {**PAUSED, **written}
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
@pytest.mark.parametrize("claimed", [True, False], ids=["by-a-worker", "by-the-run"])
def test_a_tasks_decision_is_refused_until_the_files_are_back(workers, monkeypatch, claimed):
    tasks = InMemoryTaskStore()
    monkeypatch.setattr(Worker, "tasks", tasks)
    jobs = TaskQuery(type="job")

    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, "approve")
        held = hold_copy_back(first)
        task = await first.app.create_task(TaskCreate(type="job", assigned_agent_name="writer"))

        async def handle(_app, mine, worker_id):
            lease = {"task_worker_id": worker_id, "task_lease_expires_at": mine.lease_expires_at}
            await pause(first, task_id=mine.id, **lease)
            return TaskHandlerOutcome.SESSION_INTERRUPTED

        async def go_on():
            named = str(uuid.uuid4())
            return await tasks.claim_interrupted_task_continuation("second", jobs, handoff_id=named)

        async def owned():
            # Its worker renews the lease meanwhile.
            now = await tasks.load_task(task.id)
            return now.status, now.worker_id, now.claim_generation

        work = pause(first, task_id=task.id)
        if claimed:
            work.close()
            options = {"query": jobs, "max_tasks": 1, "reclaim": False}
            work = run_task_worker(first.app, tasks, handle, worker_id="first", **options)
        pausing = asyncio.create_task(work)
        await held.reached.wait()
        from_another_process(monkeypatch)
        before = await stored(first), await owned()
        # The task itself is still the first run's, and says so before the session does.
        assert not claimed or (await go_on()).task is None
        # Waiting alone isn't enough for a worker's task, and the error says so.
        needed = "claim the continuation" if claimed else "send the same call again shortly"
        with pytest.raises(SessionRunEnding, match=needed):
            await decide(second, "approve")
        assert (await stored(first), await owned()) == before

        held.opened.set()
        await pausing
        assert _files(first) == PAUSED
        authority = {}
        if claimed:
            handoff = (await go_on()).task.interrupted_handoff_id
            authority = {"task_worker_id": "second", "task_handoff_id": handoff}
        assert (await decide(second, "approve", **authority))[-1] is EventType.SESSION_COMPLETED
        assert (await tasks.load_task(task.id)).status is TaskStatus.COMPLETED
        assert _files(second) == {**PAUSED, "answer.txt": "after of the paused turn"}
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
def test_an_open_round_is_left_alone_until_the_files_are_back(workers, monkeypatch):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, "approve")
            worker.app.register_agent(
                AgentSpec(name="free", model="fake-model", provider_name="calls"), tools=[Write()]
            )
        held, append = hold_copy_back(first), first.store.append_events

        async def lose_the_result(session_id, events):
            if any(event.type is EventType.TOOL_CALL_COMPLETED for event in events):
                raise OSError("The tool's event was not stored.")
            await append(session_id, events)

        first.store.append_events = lose_the_result
        request = RunRequest(
            agent_name="free",
            session_id=first.session_id,
            messages=[Message.text("user", "write")],
        )

        async def fail():
            async for event in first.app.run(request):
                if event.type is EventType.MODEL_STARTED:
                    await first.write("draft.txt", "of the failed turn")

        failing = asyncio.create_task(fail())
        await held.reached.wait()
        from_another_process(monkeypatch)
        before = await stored(first)
        assert before[0] is SessionStatus.FAILED
        opened = before[2]["pending_tool_round"]
        recovery = ToolRoundRecoveryRequest(
            session_id=second.session_id,
            round_id=opened["tool_round_id"],
            tool_call_id=opened["tool_calls"][0]["tool_call_id"],
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="recorded outside",
        )
        with pytest.raises(SessionRunFenced, match="still owns"):
            async for _ in second.app.recover_tool_round(recovery):
                pass
        assert await stored(first) == before
        held.opened.set()
        await asyncio.gather(failing, return_exceptions=True)
        assert _files(first) == {
            "kept.txt": "kept",
            "draft.txt": "of the failed turn",
            "answer.txt": "after of the failed turn",
        }
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


class Sometimes(ScriptedModelProvider):
    """A model that one of the workers can't reach."""

    execution_profile_identity = identity("sometimes")

    def __init__(self, *, fails: bool) -> None:
        super().__init__([], name="sometimes")
        self.fails = fails

    async def stream(self, request):
        if self.fails:
            raise ConnectionError("model unreachable")
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed()


@backends
@pytest.mark.parametrize("way", ["resume", "dispatch"])
def test_the_next_turn_waits_for_the_files_of_a_failed_one(workers, monkeypatch, way):
    monkeypatch.setattr(Worker, "tasks", InMemoryTaskStore())

    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            worker.app.register_provider(Sometimes(fails=worker is first))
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
            async for event in first.app.run(request):
                if event.type is EventType.MODEL_STARTED:
                    await first.write("answer.txt", "saved answer")

        failing = asyncio.create_task(fail())
        await held.reached.wait()
        from_another_process(monkeypatch)
        before = await stored(first)
        assert before[0] is SessionStatus.FAILED
        if way == "resume":
            # Its evidence is complete, so the admission itself refuses it.
            with pytest.raises(SessionRunEnding, match="shortly"):
                await second.resume()
        else:
            refusals = []
            require = _session_checkpoint_admission._require_released_predecessor

            def noted(*args):
                try:
                    require(*args)
                except SessionRunFenced as refusal:
                    refusals.append(type(refusal))
                    raise

            monkeypatch.setattr(
                _session_checkpoint_admission, "_require_released_predecessor", noted
            )
            dispatcher = TaskStoreDispatcher(Worker.tasks)
            queued = _dispatch_request(first.session_id, f"next-{uuid.uuid4().hex}")
            await dispatcher.submit(second.app, queued)
            left = await dispatcher.process_next(second.app, worker_id="second")
            assert left.metadata["requeued"] is True
            assert refusals == [_session_checkpoint_admission._PredecessorNotReleased]
        assert await stored(first) == before
        held.opened.set()
        await asyncio.gather(failing, return_exceptions=True)
        assert _files(first)["answer.txt"] == "saved answer"
        if way == "resume":
            await second.resume()
            assert _files(second)["next.txt"] == "next turn"
        else:
            await dispatcher.process_next(second.app, worker_id="second")
        assert _files(second)["answer.txt"] == "saved answer"
        assert (await second.store.load(second.session_id)).status is SessionStatus.COMPLETED
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


@backends
def test_a_lost_owner_is_waited_for_until_its_lease_ends(workers, monkeypatch):
    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, "answer")
        held = hold_copy_back(first)
        pausing = asyncio.create_task(pause(first))
        await held.reached.wait()
        from_another_process(monkeypatch)
        with pytest.raises(SessionRunEnding, match="execution lease has expired"):
            await decide(second, "answer")
        await first.lose_lease()
        while True:
            try:
                events = await decide(second, "answer")
                break
            except SessionRunEnding:
                await asyncio.sleep(0.1)
        assert EventType.SESSION_RESUMED in events
        held.opened.set()
        await asyncio.gather(pausing, return_exceptions=True)
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_store_looks_for_the_owner_in_its_write(request, tmp_path, backend) -> None:
    async def scenario(store, write):
        session_id = f"ended-{uuid.uuid4().hex}"
        await store.create(
            RunRequest(
                agent_name="writer", session_id=session_id, messages=[Message.text("user", "go")]
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        await store.transition_status(
            session_id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
        )
        claimed = await store._claim_session_execution(
            session_id,
            token=uuid.uuid4().hex,
            owner_id="the-run",
            owner_kind="in_process_runner",
            owner_label=None,
            lease_seconds=600,
        )
        assert claimed is not None
        session = await store.transition_status(
            session_id,
            from_statuses={SessionStatus.RUNNING},
            to_status=SessionStatus.INTERRUPTED,
        )

        def keep(_session, checkpoint, *_now):
            return checkpoint or {}

        async def take():
            if write == "transition":
                return await store.transition_status_and_checkpoint(
                    session_id,
                    from_statuses={SessionStatus.INTERRUPTED},
                    to_status=SessionStatus.RUNNING,
                    checkpoint_transform=keep,
                )
            if write == "fence":
                return await store.fence_run_and_transform_checkpoint(
                    session_id,
                    statuses={SessionStatus.INTERRUPTED},
                    checkpoint_transform=keep,
                )
            return await store.reserve_stalled_run_recovery(
                session_id,
                statuses={SessionStatus.INTERRUPTED},
                inactive_for_seconds=None,
                checkpoint_transform=keep,
            )

        with leaving_ending_runs(LeavesEndingRuns()), pytest.raises(SessionRunEnding):
            await take()
        unchanged = await store.load(session_id)
        assert (unchanged.status, unchanged.run_epoch) == (session.status, session.run_epoch)
        with leaving_ending_runs(LeavesEndingRuns(finished_owner_id="the-run")):
            assert await take() is not None

    async def every_write():
        location = str(tmp_path / "sessions.sqlite")
        if backend == "postgres":
            location = request.getfixturevalue("postgres_dsn")
        for write in ("transition", "fence", "reserve"):
            store = InMemorySessionStore() if backend == "memory" else open_store(location)
            await scenario(store, write)
            if backend != "memory":
                await store.close()

    asyncio.run(asyncio.wait_for(every_write(), 240))
