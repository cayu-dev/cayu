"""A standing event gets the current handler's default only at fresh admission."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_continuation_deadlines import skip_ahead as skip_ahead
from tests.core.test_standing import _app, _Clock, _scope, _stores, _text, _tool_call

from cayu import Message
from cayu.deadlines import (
    TASK_EVENT_BINDING_METADATA_KEY,
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    current_execution_deadline,
    current_handler_time_limit,
    default_run_deadline,
    execution_deadline_scope,
    task_event_deadline_scope,
)
from cayu.evals import ScriptedModelProvider
from cayu.runtime._continuation_deadline import plan_continuation_deadline, standing_turn_deadline
from cayu.sessions import ResumeRequest, SessionRunFenced, SessionStatusConflict
from cayu.tasks import TaskStatus, run_task_worker
from cayu.tools import UserInputTool


async def _run_one(app, agent, timeout, *, event=None):
    task = (
        None
        if event is None
        else await agent.enqueue(app, thread_key="thread", event_id=event, text=event)
    )
    seen = []

    async def handler(runtime, claimed, worker_id):
        limit = current_handler_time_limit()
        seen.append(None if limit is None else limit.deadline.expires_at)
        return await agent.handler(runtime, claimed, worker_id)

    assert (
        await run_task_worker(
            app,
            app.task_store,
            handler,
            query=agent.query,
            worker_id="worker",
            max_tasks=1,
            execution_timeout_s=timeout,
            execution_grace_s=None if timeout is None else 1,
        )
        == 1
    )
    if task is not None:
        row = await app.task_store.load_task(task.id)
        assert row.status is TaskStatus.COMPLETED, row.error
    return seen[0]


def _agent(app):
    from cayu.standing import register_standing_agent

    return register_standing_agent(app, "triage", scope=_scope(), defer_seconds=5)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_successive_worker_defaults_and_unbounded_turn(backend, tmp_path, skip_ahead):
    async def scenario():
        stores = _stores(backend, tmp_path, _Clock())
        timeouts = (None, 120, 180, 240, 60, None, 120)
        provider = ScriptedModelProvider([_text("ok") for _ in timeouts])
        async with _app(*stores, provider=provider) as app:
            agent = _agent(app)
            for index, timeout in enumerate(timeouts):
                if index in (2, 3):
                    skip_ahead(300)
                entered = await _run_one(app, agent, timeout, event=str(index))
                session = await stores[0].load(agent.session_id("thread"))
                deadline = session.execution_deadline
                assert deadline.expires_at == entered
                if timeout is not None:
                    assert (deadline.origin, deadline.source) == ("run_default", "task_worker")
                else:
                    assert deadline.expires_at is None
            assert len(provider.requests) == len(timeouts)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("case", ["live", "masked", "expired_same", "expired_new"])
def test_standing_turn_keeps_a_store_deadline_across_events(backend, tmp_path, case):
    async def scenario():
        stores = _stores(backend, tmp_path, _Clock())
        store = stores[0]
        calls = []

        def respond(request):
            calls.append(current_execution_deadline().expires_at)
            return _text("ok")

        async with _app(*stores, provider=ScriptedModelProvider(response_factory=respond)) as app:
            agent = _agent(app)
            sid = agent.session_id("thread")
            first = ExecutionDeadline.after(600, source="task_event")
            async with task_event_deadline_scope(first, event_id="first"):
                await _run_one(app, agent, 180, event="start")
            original = await store.load(sid)
            assert (
                original.metadata[TASK_EVENT_BINDING_METADATA_KEY]["base_origin"] == "run_default"
            )
            operator = ExecutionDeadline.after(
                {"live": 120, "masked": 800}.get(case, 0), source="operator"
            )
            await store.replace_execution_deadline(
                sid,
                operator,
                expected_session_instance_id=original.instance_id,
                expected_run_epoch=original.run_epoch,
            )
            edited = await store.load(sid)
            assert edited.execution_deadline.expires_at == min(
                first.expires_at, operator.expires_at
            )
            assert len(calls) == 1
            shorter = ExecutionDeadline.after(60, source="task_event")
            if case.startswith("expired"):
                task = await agent.enqueue(app, thread_key="thread", event_id="next", text="next")
                scope = ("first", first) if case == "expired_same" else ("second", shorter)
                async with task_event_deadline_scope(scope[1], event_id=scope[0]):
                    await _run_one(app, agent, 300)
                after = await store.load(sid)
                assert len(calls) == 1
                assert (after.run_epoch, after.metadata) == (edited.run_epoch, edited.metadata)
                assert (await stores[1].load_task(task.id)).status is TaskStatus.FAILED
                return

            # A tighter event can mask the operator's limit. A later event reveals it again.
            for index, (key, event) in enumerate(
                (("first", first), ("second", shorter), ("third", ExecutionDeadline.after(1000))),
                start=1,
            ):
                async with task_event_deadline_scope(event, event_id=key):
                    await _run_one(app, agent, 300, event=key)
                current = await store.load(sid)
                expected = min(event.expires_at, operator.expires_at)
                assert len(calls) == index + 1 and calls[-1] == expected
                assert current.execution_deadline.expires_at == expected
                binding = current.metadata[TASK_EVENT_BINDING_METADATA_KEY]
                assert binding["event_id"] == key
                assert binding["base_deadline"] == operator.model_dump(mode="json")
                assert binding["base_origin"] is None

    asyncio.run(scenario())


def test_standing_default_after_answer_and_replay(tmp_path, skip_ahead, monkeypatch):
    from cayu import deadlines
    from cayu.approvals.user_input import UserInputResponse

    monkeypatch.setattr("cayu.events.datetime", deadlines.datetime)

    async def scenario():
        clock = _Clock()
        stores = _stores("memory", tmp_path, clock)
        provider = ScriptedModelProvider(
            [
                _text("ok"),
                _tool_call("ask_user", {"question": "Which colour?"}, "ask"),
                _text("blue"),
            ]
        )
        async with _app(*stores, provider=provider, tools=[UserInputTool()]) as app:
            agent = _agent(app)
            sid = agent.session_id("thread")
            await _run_one(app, agent, 120, event="start")
            skip_ahead(300)
            waiting = await agent.enqueue(app, thread_key="thread", event_id="ask", text="ask")
            entered = await _run_one(app, agent, 180)
            paused = await stores[0].load(sid)
            assert paused.execution_deadline.expires_at == entered
            assert paused.execution_deadline.origin == "run_default"
            (action,) = (await stores[0].query_pending_actions_for_sessions([sid])).actions
            skip_ahead(300)
            assert paused.execution_deadline.expired
            async for _ in app.resolve_user_input(
                UserInputResponse(session_id=sid, input_id=action.input_id, answer="blue")
            ):
                pass
            answered = await stores[0].load(sid)
            assert answered.execution_deadline.origin == "run_default"
            assert not answered.execution_deadline.expired
            skip_ahead(300)
            clock.advance(10)
            await _run_one(app, agent, 900)
            assert (await stores[1].load_task(waiting.id)).status is TaskStatus.COMPLETED
            assert (await stores[0].load(sid)).metadata == answered.metadata
            assert len(provider.requests) == 3

    asyncio.run(scenario())


def test_standing_eligibility_and_event_base(tmp_path, skip_ahead):
    from cayu.approvals.wakes import PENDING_WAKE_CHECKPOINT_KEY
    from cayu.sessions._deadline_replacement import metadata_with_execution_deadline
    from cayu.sessions._pending_approval_reader import PENDING_TOOL_APPROVAL_CHECKPOINT_KEY

    async def scenario():
        stores = _stores("memory", tmp_path, _Clock())
        store = stores[0]
        async with _app(*stores, provider=ScriptedModelProvider(_text("ok"))) as app:
            agent = _agent(app)
            await _run_one(app, agent, 90, event="start")
            original = await store.load(agent.session_id("thread"))
            request = ResumeRequest(
                session_id=original.id,
                expected_session_instance_id=original.instance_id,
                expected_run_epoch=original.run_epoch,
                messages=[Message.text("user", "next")],
            )

            async def plan(session=original, req=request):
                return await plan_continuation_deadline(
                    app, session, req, participant_context=None, standing_turn=True
                )

            skip_ahead(100)
            assert original.execution_deadline.expired
            event = ExecutionDeadline.after(30, source="task_event")
            with default_run_deadline(ExecutionDeadline()):
                unlimited = (await plan()).timed_session()
                assert unlimited.execution_deadline.expires_at is None
                assert await standing_turn_deadline(store, unlimited, {}) == (None, False)
                async with task_event_deadline_scope(event, event_id="first"):
                    event_only = (await plan()).timed_session()
                    assert event_only.execution_deadline.expires_at == event.expires_at
            fresh = ExecutionDeadline.after(300, source="task_worker")
            with default_run_deadline(fresh):
                ordinary = await plan_continuation_deadline(
                    app, original, request, participant_context=None
                )
                assert ordinary is not None and ordinary.timed_session().execution_deadline.expired
                child = unlimited.model_copy(update={"parent_session_id": "parent"})
                assert await standing_turn_deadline(store, child, {}) == (None, False)
                for key in (
                    "pending_user_input",
                    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
                    PENDING_WAKE_CHECKPOINT_KEY,
                ):
                    with pytest.raises(SessionStatusConflict):
                        await standing_turn_deadline(store, original, {key: {"pending": True}})
                for change in (
                    {"expected_run_epoch": original.run_epoch + 1},
                    {"expected_session_instance_id": "other"},
                    {"execution_deadline": fresh},
                ):
                    with pytest.raises(SessionRunFenced):
                        await plan(req=request.model_copy(update=change))
                child = original.model_copy(update={"parent_session_id": "parent"})
                with pytest.raises(ExecutionDeadlineExceeded):
                    await plan(child)
                for origin, source in (
                    ("explicit", "task_worker"),
                    ("enclosing", "task_worker"),
                    ("run_default", "other"),
                ):
                    deadline = original.execution_deadline.model_copy(
                        update={"source": source}
                    ).with_origin(origin)
                    metadata = metadata_with_execution_deadline(original.metadata, deadline)
                    with pytest.raises(ExecutionDeadlineExceeded):
                        await plan(original.model_copy(update={"metadata": metadata}))
                async with execution_deadline_scope(ExecutionDeadline.after(30)):
                    with pytest.raises(ValueError, match="Cannot tighten"):
                        await plan()
                earlier = ExecutionDeadline.after(60, source="outer")
                with default_run_deadline(earlier):
                    assert (
                        await plan()
                    ).timed_session().execution_deadline.expires_at == earlier.expires_at

                async with task_event_deadline_scope(event, event_id="first"):
                    capped = (await plan(event_only)).timed_session()
                    for session in ((await plan()).timed_session(), capped):
                        assert session.execution_deadline.expires_at == event.expires_at
                        binding = session.metadata[TASK_EVENT_BINDING_METADATA_KEY]
                        assert binding["base_deadline"] == fresh.model_dump(mode="json")
                        assert binding["base_origin"] == "run_default"
                skip_ahead(40)
                with pytest.raises(ExecutionDeadlineExceeded):
                    await plan(capped)
                async with task_event_deadline_scope(
                    ExecutionDeadline.after(500), event_id="first"
                ):
                    with pytest.raises(ExecutionDeadlineExceeded):
                        await plan(capped)
                async with task_event_deadline_scope(ExecutionDeadline(), event_id="next"):
                    restored = await plan_continuation_deadline(
                        app, capped, request, participant_context=None
                    )
                    assert restored is not None
                    assert (
                        restored.timed_session().execution_deadline.expires_at == fresh.expires_at
                    )
            assert (await store.load(original.id)).metadata == original.metadata

    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["non_atomic", "rollback", "lost_reply"])
def test_worker_default_commits_only_with_the_turn(tmp_path, skip_ahead, monkeypatch, fault):
    import cayu.runtime._invocation_lifecycle as lifecycle
    from cayu.sessions._invocation_lifecycle import AdmitInvocationCommand
    from cayu.tasks.steps import TaskSteps

    async def scenario():
        clock = _Clock()
        stores = _stores("memory", tmp_path, clock)
        store = stores[0]
        provider = ScriptedModelProvider([_text("one"), _text("two")])
        async with _app(*stores, provider=provider) as app:
            agent = _agent(app)
            await _run_one(app, agent, 90, event="first")
            sid = agent.session_id("thread")
            before = await store.load(sid)
            skip_ahead(120)
            second = await agent.enqueue(app, thread_key="thread", event_id="second", text="again")
            calls = []
            if fault == "non_atomic":
                monkeypatch.setattr(
                    type(store), "_supports_atomic_resume_deadline_admission", False
                )
                begin = TaskSteps.begin

                async def track_begin(self, *args, **kwargs):
                    calls.append("begin")
                    return await begin(self, *args, **kwargs)

                monkeypatch.setattr(TaskSteps, "begin", track_begin)
            elif fault == "rollback":
                receipt = lifecycle.checkpoint_with_invocation_lifecycle_receipt

                def refuse(checkpoint, command, **kwargs):
                    if type(command) is AdmitInvocationCommand:
                        calls.append("rollback")
                        raise RuntimeError("admission rolled back")
                    return receipt(checkpoint, command, **kwargs)

                monkeypatch.setattr(
                    lifecycle, "checkpoint_with_invocation_lifecycle_receipt", refuse
                )
            else:
                admit = type(store).admit_session_invocation

                async def lose_reply(self, session_id, *, admission):
                    await admit(self, session_id, admission=admission)
                    calls.append("committed")
                    raise RuntimeError("lost reply")

                monkeypatch.setattr(type(store), "admit_session_invocation", lose_reply)
            entered = await _run_one(app, agent, 180)
            row = await stores[1].load_task(second.id)
            after = await store.load(sid)
            if fault == "lost_reply":
                # The managed handoff stops at a replayed admission. Its
                # original command committed, but no completion was proved.
                assert row.status is TaskStatus.PENDING
                assert after.run_epoch == before.run_epoch + 1
                assert after.execution_deadline.expires_at == entered
                assert after.execution_deadline.origin == "run_default"
                clock.advance(10)
                skip_ahead(300)
                await _run_one(app, agent, 900)
                assert (await store.load(sid)).metadata == after.metadata
                assert calls == ["committed"]
                assert len(provider.requests) == 1
            else:
                assert calls == ([] if fault == "non_atomic" else ["rollback"])
                assert row.status is TaskStatus.FAILED
                assert (after.metadata, after.run_epoch) == (before.metadata, before.run_epoch)
                assert len(provider.requests) == 1

    asyncio.run(scenario())
