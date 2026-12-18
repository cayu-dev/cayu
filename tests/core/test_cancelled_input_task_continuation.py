"""Answering a task's question must not run its remaining tools after cancellation."""

import pytest
from tests.core.test_tool_approval_profile_adoption import _FileBug
from tests.core.test_user_input import _ScriptedProvider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals import UserInputResponse
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore, TaskClaimLost, TaskCreate, TaskStatus
from cayu.tools import UserInputTool


@pytest.mark.anyio
@pytest.mark.parametrize("cancel", [False, True])
async def test_answer_cannot_run_tools_for_cancelled_task(cancel):
    store, tasks, report = InMemorySessionStore(), InMemoryTaskStore(), _FileBug()
    app = CayuApp(session_store=store, task_store=tasks, enable_logging=False)
    provider = _ScriptedProvider(
        [
            ("ask", "ask_user", {"question": "What version?"}),
            ("report", "file_bug", {"title": "Broken save"}),
        ]
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"), tools=[UserInputTool(), report]
    )
    sid = "cancelled-question"
    try:
        task = await tasks.create_task(TaskCreate(type="bug-report"))
        request = RunRequest(
            session_id=sid,
            agent_name="assistant",
            task_id=task.id,
            messages=[Message.text("user", "Please file a bug")],
        )
        paused = [e async for e in app.run(request)]
        question = next(e for e in paused if e.type is EventType.SESSION_AWAITING_USER_INPUT)
        assert (await store.load_checkpoint(sid))["pending_user_input"]["task_id"] == task.id
        assert not report.calls
        if cancel:
            cancelled = await tasks.cancel_task(task.id)
            assert cancelled.status is TaskStatus.CANCELLED
        answer = UserInputResponse(
            session_id=sid, input_id=question.payload["input_id"], answer="4"
        )
        try:
            _ = [e async for e in app.resolve_user_input(answer)]
        except (RuntimeError, TaskClaimLost):
            if not cancel:
                raise
        assert report.calls == ([] if cancel else [{"title": "Broken save"}])
    finally:
        await app.aclose()
