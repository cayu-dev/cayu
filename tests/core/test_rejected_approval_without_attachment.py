"""Reject an approval whose attached task is gone without consuming the pause."""

import pytest
from tests.core.test_tool_approval_profile_adoption import _approve, _collect, _FileBug
from tests.core.test_tool_approval_profile_scope import _app

from cayu import EventType, Message, RunRequest, SessionStatus
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus


@pytest.mark.anyio
@pytest.mark.parametrize("cancel", [True, False], ids=["cancelled", "no-task-store"])
async def test_attached_approval_refusal_keeps_interrupted_session(cancel):
    store, tasks, tool = InMemorySessionStore(), InMemoryTaskStore(), _FileBug()
    app = _app(store, context_policy=None, task_store=tasks, tool=tool)
    sid = "bug-report"
    await tasks.create_task(TaskCreate(task_id="file-bug", type="file"))
    paused = await _collect(
        app.run(
            RunRequest(
                agent_name="reporter",
                session_id=sid,
                task_id="file-bug",
                messages=[Message.text("user", "Report the crash.")],
            )
        )
    )
    request = _approve(
        next(e.payload for e in paused if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
    )
    before = await store.load(sid)
    assert before.status is SessionStatus.INTERRUPTED
    if cancel:
        cancelled = await tasks.cancel_task("file-bug")
        assert cancelled.status is TaskStatus.CANCELLED
        resolver = app
    else:
        resolver = _app(store, context_policy=None, tool=tool)
    with pytest.raises(RuntimeError):
        await _collect(resolver.resolve_tool_approval(request))
    assert tool.calls == []
    after = await store.load(sid)
    checkpoint = await store.load_checkpoint(sid)
    assert after.status is SessionStatus.INTERRUPTED, (
        after.status,
        after.run_epoch,
        checkpoint.keys(),
    )
    assert after.run_epoch == before.run_epoch
    assert "approval_resolution_intent" not in checkpoint
    if not cancel:
        retry = await _collect(app.resolve_tool_approval(request))
        assert retry[-1].type is EventType.SESSION_COMPLETED
