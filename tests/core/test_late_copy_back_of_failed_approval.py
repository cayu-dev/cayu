"""An approved call's failure stores that its files are owed, and then its worker is lost.

The worker is held after that and before it copies. Another one finishes the failure meanwhile, and the
first comes back when the files at the source are newer than its own.
"""

import asyncio

import pytest
from tests.core._run_once_process import identity
from tests.core.late_copy_back_support import MARKER, Gate
from tests.core.test_late_copy_back import EDITED, SAVED, _edit, _files, backends
from tests.core.test_late_copy_back import workers as workers

from cayu import AgentSpec, EventType, Message, RunRequest, SessionStatus
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime import _failure_ownership
from cayu.sessions import PendingActionQuery
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec


class Write(Tool):
    spec = ToolSpec(
        name="write",
        description="Write the answer.",
        input_schema={"type": "object", "properties": {}},
        execution_profile_identity=identity("write"),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        if ctx.workspace is not None:
            await ctx.workspace.write_bytes("answer.txt", b"saved answer")
        return ToolResult(content="Written.")


def add_writer(app) -> None:
    """An agent whose one call waits for an approval, and an environment without files."""

    calls = [
        ModelStreamEvent.tool_call(id="call-1", name="write", arguments={}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]
    app.register_provider(ScriptedModelProvider([calls], name="calls"))
    app.register_agent(
        AgentSpec(name="writer", model="fake-model", provider_name="calls"),
        tools=[Write()],
        tool_policy=AlwaysRequireApprovalToolPolicy(),
    )
    bare = EnvironmentSpec(name="bare", execution_profile_identity=identity("bare"))
    app.register_environment(Environment(bare))


def fail_after_the_close(app) -> None:
    """The approval closes, and then its transcript can't be read to go on."""

    store = app._runtime_session_store
    publish, read = store.publish_runtime_publication, store.load_transcript_snapshot
    closed = False

    async def note_the_close(published_id, **kwargs):
        nonlocal closed
        receipt = await publish(published_id, **kwargs)
        closed = closed or kwargs["request"].kind == "approval-close"
        return receipt

    async def lose_the_read(read_id):
        nonlocal closed
        if closed:
            closed = False
            raise OSError("The transcript was not read.")
        return await read(read_id)

    store.publish_runtime_publication = note_the_close
    store.load_transcript_snapshot = lose_the_read


def hold_the_failure(app, held: Gate) -> None:
    """The worker stops right after ``failed`` is stored."""

    publication = app._recovery_coordinator._terminal_event_publication
    publish = publication.publish_recovered

    async def hold_then_publish(request):
        await held()
        async for event in publish(request):
            yield event

    publication.publish_recovered = hold_then_publish


async def approve(app, session_id) -> None:
    [waiting] = (
        await app._runtime_session_store.query_pending_actions(
            PendingActionQuery(session_id=session_id)
        )
    ).actions
    request = ToolApprovalRequest(
        session_id=session_id,
        approval_id=waiting.approval_id,
        tool_round_id=waiting.round_id,
        tool_call_id=waiting.tool_call_id,
        decision=ToolApprovalDecision.APPROVE,
    )
    async for _ in app.resolve_tool_approval(request):
        pass


async def pause(worker, environment: str) -> None:
    add_writer(worker.app)
    request = RunRequest(
        agent_name="writer",
        session_id=worker.session_id,
        environment_name=environment,
        messages=[Message.text("user", "write")],
    )
    async for _ in worker.app.run(request):
        pass
    assert (await worker.store.load(worker.session_id)).status is SessionStatus.INTERRUPTED


async def failures(worker) -> int:
    events = await worker.store.load_events(worker.session_id)
    return [event.type for event in events].count(EventType.SESSION_FAILED)


async def finish_by_sweep(worker) -> None:
    while not await failures(worker):
        await worker.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        await asyncio.sleep(0.1)


def in_another_process(monkeypatch) -> None:
    """Nothing here knows that the first worker still runs."""

    for name in ("process_retains_environment_cleanup", "process_has_active_session"):
        monkeypatch.setattr(_failure_ownership, name, lambda *_, **__: False)


@backends
@pytest.mark.parametrize("noted", [True, False], ids=["noted", "cut off before it was noted"])
def test_a_failed_approval_leaves_files_newer_than_its_recovery(workers, monkeypatch, noted):
    async def scenario():
        first, held = workers(), Gate()
        await pause(first, "sync")
        before = await first.store.load_checkpoint(first.session_id)
        fail_after_the_close(first.app)
        if not noted:
            monkeypatch.setattr(first.lifecycle, "note_completion_marker", lambda *_: None)
        hold_the_failure(first.app, held)
        approving = asyncio.create_task(approve(first.app, first.session_id))
        await asyncio.wait_for(held.reached.wait(), 30)
        assert (await first.store.load(first.session_id)).status is SessionStatus.FAILED
        owed = await first.store.load_checkpoint(first.session_id)
        assert owed[MARKER]["outcome"] == "failed"
        # How the copy-back at the pause ended says nothing about this one.
        assert ["settled_copy_back" in stored for stored in (before, owed)] == [True, False]
        owner = first.lifecycle._active_environment_setups[first.session_id]
        assert owner.copy_back_claim.recorded is noted

        await first.lose_lease()
        second = workers()
        add_writer(second.app)
        in_another_process(monkeypatch)
        await finish_by_sweep(second)
        assert _files(second) == SAVED
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        _edit(second)

        held.opened.set()
        await asyncio.gather(approving, return_exceptions=True)
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == EDITED
        assert await failures(second) == 1
        assert (await second.store.load(second.session_id)).status is SessionStatus.FAILED
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))


@backends
def test_a_failed_approval_that_owes_no_files_stores_no_marker(workers, monkeypatch):
    async def scenario():
        first, held = workers(), Gate()
        await pause(first, "bare")
        fail_after_the_close(first.app)
        noted = []
        monkeypatch.setattr(first.lifecycle, "note_completion_marker", lambda *a: noted.append(a))
        hold_the_failure(first.app, held)
        approving = asyncio.create_task(approve(first.app, first.session_id))
        await asyncio.wait_for(held.reached.wait(), 30)
        owed = await first.store.load_checkpoint(first.session_id)
        assert MARKER not in owed

        await first.lose_lease()
        second = workers()
        add_writer(second.app)
        in_another_process(monkeypatch)
        await finish_by_sweep(second)
        held.opened.set()
        await asyncio.gather(approving, return_exceptions=True)
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert noted == []
        assert await failures(second) == 1
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        assert _files(second) == {"kept.txt": "kept"}
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))
