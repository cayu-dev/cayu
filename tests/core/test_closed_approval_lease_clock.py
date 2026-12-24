"""Recovery of an expired approval worker follows the task store's lease clock."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_tool_approval_profile_scope import _CONTEXT_CHANGES, _app, _crash_after_close

from cayu import EventType, SessionStatus
from cayu.sessions.memory import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore, TaskStatus, run_task_worker_until_idle


@pytest.mark.parametrize("skew", [0, 2])
def test_replacement_worker_finishes_the_closed_approval_on_store_expiry(monkeypatch, skew):
    now = datetime.now(UTC)
    lease_now = now
    sessions = InMemorySessionStore()
    tasks = InMemoryTaskStore(clock=lambda: now, ownership_clock=lambda: lease_now)
    tool = _crash_after_close(
        monkeypatch, sessions, tasks, "after_rejection", task=True, worker_id="first"
    )
    task = asyncio.run(tasks.load_task("file-bug"))
    assert task.status is TaskStatus.RUNNING
    lease_now = task.lease_expires_at + timedelta(seconds=1)
    now = lease_now - timedelta(seconds=skew)

    async def scenario():
        app = _app(
            sessions,
            context_policy=_CONTEXT_CHANGES["context_selection"][1],
            tool=tool,
            task_store=tasks,
            clock=lambda: now,
        )

        async def no_work(*args):
            raise AssertionError("The approved call already ran")

        try:
            assert await tasks.load_expired_interrupted_task_handoff_candidate(task.id) == task
            assert (await sessions.load(task.session_id)).status is SessionStatus.RUNNING
            for _ in range(2):
                await run_task_worker_until_idle(
                    app, tasks, no_work, worker_id="replacement", reclaim=False
                )
            assert len(tool.calls) == 1
            current = await tasks.load_task(task.id)
            session = await sessions.load(task.session_id)
            assert (current.status.value, session.status.value) == ("failed", "failed")
            types = [event.type for event in await sessions.load_events(session.id)]
            assert types.count(EventType.SESSION_FAILED) == types.count(EventType.TASK_FAILED) == 1
        finally:
            await app.aclose()

    asyncio.run(scenario())
