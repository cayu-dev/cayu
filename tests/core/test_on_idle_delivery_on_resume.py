"""On-idle input queued before a resumed turn joins that turn's first step."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from tests.core._workload_secret_support import FakeProvider, SideEffectTool
from tests.core.test_queued_session_messages import (
    BlockingApprovalProvider,
    BlockingTool,
    BlockingTwoTurnProvider,
)
from tests.core.test_tool_round_runtime_publication import _FailingTerminalToolEventStore

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.events import EventType
from cayu.messages import Message, MessageRole
from cayu.providers.base import ModelStreamEvent
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.messaging import (
    EnqueueSessionMessageRequest,
    SessionMessageConditions,
    SessionMessageQuery,
    SessionMessageTarget,
)
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest, RunRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import ToolContext, ToolResult
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy

pytestmark = pytest.mark.store_semantics

SESSION_ID = "resume-on-idle"


@pytest.fixture(autouse=True)
def _own_session_id(monkeypatch):
    # PostgreSQL keeps one database per module, so each test needs its own session.
    monkeypatch.setattr(sys.modules[__name__], "SESSION_ID", f"resume-on-idle-{uuid4()}")


@pytest.fixture(params=["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def open_store(request, tmp_path):
    backend = request.param
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    @asynccontextmanager
    async def opened():
        if backend == "memory":
            yield InMemorySessionStore()
            return
        if backend == "sqlite":
            store = SQLiteSessionStore(tmp_path / "resume-on-idle.sqlite")
        else:
            from cayu.storage.migrations import SchemaMode
            from cayu.storage.postgres import PostgresSessionStore

            store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        try:
            if backend == "postgres":
                # Build the schema before any readiness wait starts timing.
                await store.ensure_schema()
            yield store
        finally:
            await store.close()

    return opened


def _app(store, provider) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    return app


async def _queue(app, key, content, mode="on_idle", **conditions) -> None:
    await app.enqueue_session_message(
        EnqueueSessionMessageRequest(
            session_id=SESSION_ID,
            idempotency_key=key,
            content=content,
            delivery_mode=mode,
            conditions=SessionMessageConditions(**conditions),
        )
    )


async def _capped_turn_with_queued(app, provider, *queued) -> None:
    """Run a one-step turn and queue messages while its only step is running."""

    async def execute():
        return [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=SESSION_ID,
                    messages=[Message.text("user", "initial")],
                    max_steps=1,
                )
            )
        ]

    task = asyncio.create_task(execute())
    try:
        await asyncio.wait_for(provider.first_started.wait(), 60)
        for item in queued:
            await _queue(app, *item)
        provider.release_first.set()
        events = await asyncio.wait_for(task, 60)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert any(event.type == EventType.SESSION_LIMIT_REACHED for event in events)


async def _statuses(store) -> dict[str, str]:
    inspection = await store.inspect_session_messages(SessionMessageQuery(session_id=SESSION_ID))
    return {
        record.message.idempotency_key: str(record.status)
        for record in inspection.records
        if record.message is not None
    }


def _texts(request) -> list[str]:
    return [
        part.text
        for message in request.messages
        for part in message.content
        if hasattr(part, "text")
    ]


async def _resume(app):
    return [
        event
        async for event in app.resume(
            ResumeRequest(session_id=SESSION_ID, messages=[Message.text("user", "continue")])
        )
    ]


def test_capped_turn_message_joins_resumed_turn_once(open_store) -> None:
    async def scenario() -> None:
        async with open_store() as store:
            provider = BlockingTwoTurnProvider()
            app = _app(store, provider)
            await _capped_turn_with_queued(app, provider, ("steer", "steer once"))
            stopped = await store.load(SESSION_ID)
            assert stopped is not None and stopped.status is SessionStatus.INTERRUPTED
            assert await _statuses(store) == {"steer": "queued"}

            await _resume(app)

            # One model request for the resumed turn, carrying the queued input.
            assert len(provider.requests) == 2
            assert _texts(provider.requests[1])[-2:] == ["continue", "steer once"]
            events = await store.load_events(SESSION_ID)
            delivered = [e for e in events if e.type == EventType.SESSION_MESSAGE_DELIVERED]
            assert len(delivered) == 1
            resumed = [e for e in events if e.type == EventType.SESSION_RESUMED]
            assert delivered[0].interaction_id == resumed[-1].interaction_id
            assert await _statuses(store) == {"steer": "delivered"}
            transcript_texts = [
                part.text
                for message in await store.load_transcript(SESSION_ID)
                for part in message.content
                if hasattr(part, "text")
            ]
            assert transcript_texts.count("steer once") == 1
            final = await store.load(SESSION_ID)
            assert final is not None and final.status is SessionStatus.COMPLETED

    asyncio.run(scenario())


def test_resumed_turn_delivers_next_turn_then_on_idle_in_order(open_store) -> None:
    async def scenario() -> None:
        async with open_store() as store:
            provider = BlockingTwoTurnProvider()
            app = _app(store, provider)
            await _capped_turn_with_queued(
                app,
                provider,
                ("idle-a", "idle a"),
                ("next-b", "next b", "next_turn"),
                ("idle-c", "idle c"),
            )
            await _resume(app)

            assert len(provider.requests) == 2
            assert _texts(provider.requests[1])[-4:] == ["continue", "next b", "idle a", "idle c"]
            assert await _statuses(store) == {
                "next-b": "delivered",
                "idle-a": "delivered",
                "idle-c": "delivered",
            }

    asyncio.run(scenario())


def test_message_queued_during_resumed_turn_waits_for_idle(open_store) -> None:
    async def scenario() -> None:
        async with open_store() as store:
            provider = BlockingTwoTurnProvider()
            app = _app(store, provider)

            async def execute():
                return [
                    event
                    async for event in app.run(
                        RunRequest(
                            agent_name="assistant",
                            session_id=SESSION_ID,
                            messages=[Message.text("user", "initial")],
                            max_steps=3,
                        )
                    )
                ]

            # Stop the first turn by interruption rather than the step cap, so
            # the resumed turn keeps an idle boundary that may deliver input.
            first = asyncio.create_task(execute())
            await asyncio.wait_for(provider.first_started.wait(), 60)
            await _queue(app, "early", "early steer")
            [
                event
                async for event in app.interrupt_session(
                    InterruptSessionRequest(session_id=SESSION_ID)
                )
            ]
            await asyncio.wait_for(first, 60)
            assert await _statuses(store) == {"early": "queued"}

            provider.block_second = True
            resumed = asyncio.create_task(_resume(app))
            try:
                await asyncio.wait_for(provider.second_started.wait(), 60)
                await _queue(app, "late", "late steer")
                assert await _statuses(store) == {"early": "delivered", "late": "queued"}
                provider.release_second.set()
                await asyncio.wait_for(resumed, 60)
            finally:
                provider.release_second.set()
                if not resumed.done():
                    resumed.cancel()
                await asyncio.gather(resumed, return_exceptions=True)

            # The late message waited for the resumed turn's end, then started
            # a successor interaction with its own model request.
            assert len(provider.requests) == 3
            assert _texts(provider.requests[1])[-2:] == ["continue", "early steer"]
            assert "late steer" not in _texts(provider.requests[1])
            assert _texts(provider.requests[2])[-1] == "late steer"
            assert await _statuses(store) == {"early": "delivered", "late": "delivered"}
            final = await store.load(SESSION_ID)
            assert final is not None and final.status is SessionStatus.COMPLETED

    asyncio.run(scenario())


def test_message_bound_to_the_ended_turn_is_retired_not_delivered(open_store) -> None:
    async def scenario() -> None:
        async with open_store() as store:
            provider = BlockingTwoTurnProvider()
            app = _app(store, provider)

            async def bound_to_current_turn():
                session = await store.load(SESSION_ID)
                assert session is not None
                return SessionMessageTarget(
                    session_instance_id=session.instance_id,
                    run_epoch=session.run_epoch,
                    transcript_cursor=await store.load_transcript_cursor(SESSION_ID),
                )

            async def execute():
                return [
                    event
                    async for event in app.run(
                        RunRequest(
                            agent_name="assistant",
                            session_id=SESSION_ID,
                            messages=[Message.text("user", "initial")],
                            max_steps=1,
                        )
                    )
                ]

            task = asyncio.create_task(execute())
            try:
                await asyncio.wait_for(provider.first_started.wait(), 60)
                await _queue(app, "kept", "kept steer")
                await _queue(
                    app, "bound", "only for this turn", target=await bound_to_current_turn()
                )
                provider.release_first.set()
                await asyncio.wait_for(task, 60)
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

            # The turn ended at its cap: nothing delivered. The message bound to
            # that turn is retired as stale; the other one waits for the resume.
            events = await store.load_events(SESSION_ID)
            assert not any(e.type == EventType.SESSION_MESSAGE_DELIVERED for e in events)
            assert await _statuses(store) == {"kept": "queued", "bound": "stale"}

            await _resume(app)

            assert len(provider.requests) == 2
            texts = _texts(provider.requests[1])
            assert "kept steer" in texts and "only for this turn" not in texts
            assert await _statuses(store) == {"kept": "delivered", "bound": "stale"}
            events = await store.load_events(SESSION_ID)
            assert sum(e.type == EventType.SESSION_MESSAGE_STALE for e in events) == 1
            assert sum(e.type == EventType.SESSION_MESSAGE_DELIVERED for e in events) == 1

    asyncio.run(scenario())


def test_first_run_delivers_input_queued_before_its_first_step(open_store) -> None:
    async def scenario() -> None:
        async with open_store() as store:
            provider = BlockingTwoTurnProvider()
            provider.release_first.set()
            app = _app(store, provider)
            queued = False
            async for _ in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=SESSION_ID,
                    messages=[Message.text("user", "initial")],
                    max_steps=3,
                )
            ):
                if not queued:
                    # The run's first event comes before its first model step
                    # is prepared, so this message joins that step.
                    queued = True
                    await _queue(app, "early", "idle steer")

            assert len(provider.requests) == 1
            assert _texts(provider.requests[0])[-2:] == ["initial", "idle steer"]
            events = await store.load_events(SESSION_ID)
            assert sum(e.type == EventType.SESSION_MESSAGE_DELIVERED for e in events) == 1
            assert await _statuses(store) == {"early": "delivered"}

    asyncio.run(scenario())


def test_approval_resolution_leaves_on_idle_input_for_idle(open_store) -> None:
    async def scenario() -> None:
        async with open_store() as store:
            provider = BlockingApprovalProvider()
            tool = BlockingTool()
            tool.release.set()
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider)
            app.register_agent(
                AgentSpec(name="assistant", model="fake-model"),
                tools=[tool],
                tool_policy=AlwaysRequireApprovalToolPolicy(),
            )

            async def execute():
                return [
                    event
                    async for event in app.run(
                        RunRequest(
                            agent_name="assistant",
                            session_id=SESSION_ID,
                            messages=[Message.text("user", "use the protected tool")],
                        )
                    )
                ]

            task = asyncio.create_task(execute())
            try:
                await asyncio.wait_for(provider.first_started.wait(), 60)
                await _queue(app, "idle", "after the approved tool")
                provider.release_first.set()
                run_events = await asyncio.wait_for(task, 60)
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            approval = next(
                e for e in run_events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED
            )
            assert await _statuses(store) == {"idle": "queued"}

            [
                event
                async for event in app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id=SESSION_ID,
                        approval_id=approval.payload["approval"]["approval_id"],
                        tool_round_id=approval.payload["tool_round_id"],
                        tool_call_id=approval.payload["tool_call_id"],
                        decision=ToolApprovalDecision.APPROVE,
                    )
                )
            ]

            # The request consuming the tool result carries nothing else; the
            # on-idle message comes once, at idle, in its own request.
            assert len(provider.requests) == 3
            assert [m.role for m in provider.requests[1].messages] == [
                MessageRole.USER,
                MessageRole.ASSISTANT,
                MessageRole.TOOL,
            ]
            assert _texts(provider.requests[2])[-1] == "after the approved tool"
            events = await store.load_events(SESSION_ID)
            assert sum(e.type == EventType.SESSION_MESSAGE_DELIVERED for e in events) == 1
            assert await _statuses(store) == {"idle": "delivered"}

    asyncio.run(scenario())


class _QueueingSideEffectTool(SideEffectTool):
    def __init__(self, app_ref: list[CayuApp]) -> None:
        super().__init__()
        self._app_ref = app_ref

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        if not self.calls:
            await _queue(self._app_ref[0], "idle", "after the recovered round")
        return await super().run(ctx, args)


def test_resume_over_a_pending_tool_round_delivers_nothing_before_its_first_step() -> None:
    async def scenario() -> None:
        # The first run's tool ran, but its terminal event failed to publish,
        # so the round stays pending and the session fails.
        store = _FailingTerminalToolEventStore()
        app_ref: list[CayuApp] = []
        tool = _QueueingSideEffectTool(app_ref)
        provider = FakeProvider(
            [
                [
                    ModelStreamEvent.tool_call(id="call_1", name="side_effect", arguments={}),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.text_delta("recovered"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
                [
                    ModelStreamEvent.text_delta("after idle input"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app_ref.append(app)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[tool])
        events = []
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=SESSION_ID,
                messages=[Message.text("user", "use the tool")],
            )
        ):
            if not events:
                # Delivered at the original first step, so that step's
                # delivery receipt is not empty.
                await _queue(app, "early", "EARLY")
            events.append(event)
        assert events[-1].type == EventType.SESSION_FAILED
        assert _texts(provider.requests[0]) == ["use the tool", "EARLY"]
        assert "pending_tool_round" in (await store.load_checkpoint(SESSION_ID) or {})
        assert await _statuses(store) == {"early": "delivered", "idle": "queued"}

        resumed = await _resume(app)

        # The resumed round's first model step answers the tool result. It
        # neither reads the queue nor replays the original first-step
        # delivery, and the on-idle message waits for that step's end.
        assert len(provider.requests) == 3
        assert _texts(provider.requests[1]) == ["use the tool", "EARLY", "continue"]
        assert _texts(provider.requests[2])[-1] == "after the recovered round"
        assert sum(e.type == EventType.SESSION_MESSAGE_DELIVERED for e in resumed) == 1
        assert await _statuses(store) == {"early": "delivered", "idle": "delivered"}

    asyncio.run(scenario())
