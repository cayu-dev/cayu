"""A peer that cannot inspect the approval's task must not complete failure without it."""

import asyncio

import pytest
from tests.core.test_tool_approval_profile_scope import (
    _CONTEXT_CHANGES,
    _app,
    _crash_after_close,
)

from cayu import EventType, SessionStatus
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus


@pytest.mark.parametrize("peer_store", ["owner_only", "absent", "empty", "unattached"])
def test_peer_without_attached_task_preserves_failure_of_closed_approval(monkeypatch, peer_store):
    store, tasks = InMemorySessionStore(), InMemoryTaskStore()
    tool = _crash_after_close(monkeypatch, store, tasks, "after_rejection", task=True)
    policy = _CONTEXT_CHANGES["context_selection"][1]

    async def scenario():
        task = await tasks.load_task("file-bug")
        assert task.status is TaskStatus.RUNNING
        assert task.session_id == "bug-report"
        session = await store.load(task.session_id)
        assert (
            session.status is SessionStatus.RUNNING
            and task.session_instance_id == session.instance_id
        )
        peer_tasks = InMemoryTaskStore() if peer_store in {"empty", "unattached"} else None
        if peer_store == "unattached":
            await peer_tasks.create_task(TaskCreate(task_id=task.id, type="file"))
        peer = _app(store, task_store=peer_tasks, context_policy=policy, tool=tool)
        owner = _app(store, task_store=tasks, context_policy=policy, tool=tool)
        try:
            if peer_store != "owner_only":
                before = await store.load_events(task.session_id)
                await peer.recover_abandoned_sessions(inactive_for_seconds=0)
                assert await store.load(task.session_id) == session
                assert await store.load_events(task.session_id) == before
            request = IncompleteSessionRecoveryRequest(session_id=task.session_id)
            await owner.recover_incomplete_session(request)
            again = await owner.recover_incomplete_session(request)
            types = [e.type for e in await store.load_events(task.session_id)]
            assert again.status is SessionStatus.FAILED
            assert (await tasks.load_task(task.id)).status is TaskStatus.FAILED, (
                again.actions,
                types[-3:],
            )
            assert types.count(EventType.TASK_FAILED) == types.count(EventType.SESSION_FAILED) == 1
            assert types.index(EventType.TASK_FAILED) < types.index(EventType.SESSION_FAILED)
            assert len(tool.calls) == 1
        finally:
            await peer.aclose()
            await owner.aclose()

    asyncio.run(scenario())
