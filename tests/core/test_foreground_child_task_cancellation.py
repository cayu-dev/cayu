"""A revoked parent continuation must not consume the child's terminal delivery."""

import pytest
from tests.core.test_foreground_subagent_recovery import _identity, _Provider
from tests.core.test_runtime_event_writer import _RecordingSink
from tests.core.test_tool_approval_profile_adoption import _FileBug

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals import UserInputResponse
from cayu.providers.base import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.sessions.event_delivery import PersistedEventSideEffectStatus
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus
from cayu.tools import UserInputTool
from cayu.tools.subagents import SubagentSpec, SubagentTool


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["waiting", "preparing", "admitted", "completed", "live"])
async def test_child_delivery_checks_parent_task_authority(monkeypatch, stage):
    store, tasks, sink = InMemorySessionStore(), InMemoryTaskStore(), _RecordingSink()
    app = CayuApp(session_store=store, task_store=tasks, event_sinks=[sink], enable_logging=False)
    report = _FileBug()
    provider = _Provider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="start", name="ask_user", arguments={"question": "Start?"}
                ),
                ModelStreamEvent.tool_call(
                    id="delegate", name="subagent", arguments={"agent": "child", "task": "work"}
                ),
                ModelStreamEvent.tool_call(
                    id="report", name="file_bug", arguments={"title": "Broken save"}
                ),
                ModelStreamEvent.completed(),
            ],
            [
                ModelStreamEvent.tool_call(
                    id="confirm", name="ask_user", arguments={"question": "Continue?"}
                ),
                ModelStreamEvent.completed(),
            ],
            [ModelStreamEvent.text_delta("child done"), ModelStreamEvent.completed()],
            [ModelStreamEvent.text_delta("parent done"), ModelStreamEvent.completed()],
        ]
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="parent", model="test"),
        tools=[
            UserInputTool(),
            SubagentTool(
                app,
                agents={"child": SubagentSpec(agent_name="child")},
                execution_profile_identity=_identity("subagent"),
            ),
            report,
        ],
    )
    app.register_agent(AgentSpec(name="child", model="test"), tools=[UserInputTool()])

    async def answer(session_id):
        checkpoint = await store.load_checkpoint(session_id)
        response = UserInputResponse(
            session_id=session_id,
            input_id=checkpoint["pending_user_input"]["input_id"],
            answer="yes",
        )
        return [event async for event in app.resolve_user_input(response)]

    try:
        task = await tasks.create_task(TaskCreate(type="bug-report"))
        request = RunRequest(
            session_id="parent",
            agent_name="parent",
            task_id=task.id,
            max_steps=10,
            messages=[Message.text("user", "go")],
        )
        _ = [event async for event in app.run(request)]
        await answer("parent")
        waiting = await store.load_checkpoint("parent")
        child_id = waiting["foreground_child_wait"]["child_session_id"]
        coordinator = app._recovery_coordinator
        if stage == "waiting":
            await tasks.cancel_task(task.id)
        elif stage == "preparing":
            prepare = coordinator._prepare_gate_invocation

            async def cancel_during_preparation(**kwargs):
                if kwargs["session"].id == "parent":
                    await tasks.cancel_task(task.id)
                return await prepare(**kwargs)

            monkeypatch.setattr(coordinator, "_prepare_gate_invocation", cancel_during_preparation)
        elif stage == "admitted":
            ownership = coordinator._recovery_ownership
            rebind = ownership.fence_or_rebind_active_invocation

            async def cancel_after_rebind(session_id, **kwargs):
                session = await rebind(session_id, **kwargs)
                if session_id == "parent":
                    await tasks.cancel_task(task.id)
                return session

            monkeypatch.setattr(ownership, "fence_or_rebind_active_invocation", cancel_after_rebind)
        elif stage == "completed":
            # This also removes the active attachment, but is not a cancellation.
            await tasks.complete_task(task.id, {})

        events = await answer(child_id)
        terminal = next(e for e in events if e.type is EventType.SESSION_COMPLETED)
        persisted = (await store.summarize_outcome(child_id)).terminal_event
        delivery = await store.get_persisted_event_side_effect_delivery(
            session_id=child_id, event_id=persisted.event.id
        )
        assert report.calls == ([{"title": "Broken save"}] if stage == "live" else [])
        assert len(provider.requests) == (4 if stage == "live" else 3)
        if stage == "completed":
            assert delivery.status is PersistedEventSideEffectStatus.FAILED
            assert not any(e.id == terminal.id for e in sink.events)
        else:
            expected = TaskStatus.COMPLETED if stage == "live" else TaskStatus.CANCELLED
            assert (await tasks.load_task(task.id)).status is expected
            assert delivery.status is PersistedEventSideEffectStatus.DELIVERED
            assert sum(e.id == terminal.id for e in sink.events) == 1
        if stage not in {"admitted", "live"}:
            assert await store.load_checkpoint("parent") == waiting
    finally:
        await app.aclose()
