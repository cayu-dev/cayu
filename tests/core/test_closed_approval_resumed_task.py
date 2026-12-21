"""The task on a resumed turn can differ from session creation metadata."""

import asyncio

import pytest
from tests.core.test_tool_approval_profile_scope import (
    _CONTEXT_CHANGES,
    _app,
    _approve,
    _collect,
    _Crash,
    _Reporter,
    _validate_crashing_at_model_continuation,
)

from cayu import EventType, Message, ResumeRequest, RunRequest
from cayu.providers import ModelStreamEvent
from cayu.runtime._execution_profile_continuation import ExecutionProfileContinuation
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus


def test_approval_failure_on_resumed_turn_settles_its_task(monkeypatch):
    async def scenario():
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore()
        before, after = _CONTEXT_CHANGES["context_selection"]
        app = _app(sessions, task_store=tasks, context_policy=before)
        with monkeypatch.context() as patch:

            async def greet(self, request):
                yield ModelStreamEvent.text_delta("Hello")
                yield ModelStreamEvent.completed()

            patch.setattr(_Reporter, "stream", greet)
            first = await _collect(
                app.run(
                    RunRequest(
                        agent_name="reporter",
                        session_id="bug-report",
                        messages=[Message.text("user", "hello")],
                    )
                )
            )
            assert first[-1].type is EventType.SESSION_COMPLETED
        await tasks.create_running_task(
            TaskCreate(task_id="file", type="job", session_id="bug-report"),
            session_invocation=await sessions.load_invocation_snapshot("bug-report"),
        )
        paused = await _collect(
            app.resume(
                ResumeRequest(
                    session_id="bug-report", messages=[Message.text("user", "file a bug")]
                )
            )
        )
        requested = next(
            e.payload for e in paused if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
        )
        assert (await sessions.load_checkpoint("bug-report"))["pending_tool_approval"][
            "task_id"
        ] == "file"
        owner = _app(sessions, task_store=tasks, context_policy=after)
        with monkeypatch.context() as patch:
            patch.setattr(
                ExecutionProfileContinuation,
                "validate",
                _validate_crashing_at_model_continuation(
                    ExecutionProfileContinuation.validate, after_rejection=True
                ),
            )
            with pytest.raises(_Crash):
                await _collect(owner.resolve_tool_approval(_approve(requested)))
        recovering = _app(sessions, task_store=tasks, context_policy=after)
        request = IncompleteSessionRecoveryRequest(session_id="bug-report")
        await recovering.recover_incomplete_session(request)
        result = await recovering.recover_incomplete_session(request)
        types = [e.type for e in await sessions.load_events("bug-report")]
        task = await tasks.load_task("file")
        assert task.status is TaskStatus.FAILED, (result.actions, types[-3:])
        assert types.count(EventType.SESSION_FAILED) == types.count(EventType.TASK_FAILED) == 1

    asyncio.run(scenario())
