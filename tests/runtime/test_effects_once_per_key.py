"""A hook's custom event and task each happen once per key."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from tests.core.session_store_conformance.support import (
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_fork_controller_model_runs import _in_store
from tests.runtime.runtime_provider_support import FakeProvider
from tests.runtime.runtime_session_support import collect_events
from tests.runtime.runtime_tool_support import EchoTool

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.events import EventType
from cayu.messages import Message
from cayu.observability.hooks import RuntimeHook, RuntimeHookContext, ToolCallHookContext
from cayu.providers.base import ModelStreamEvent
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.requests import RunRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import InMemoryTaskStore, TaskCreate

__all__ = ["conformance_postgres_dsn", "session_store_case"]


def _says(text: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _calls_echo(call_id: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.tool_call(id=call_id, name="echo", arguments={"text": "hi"}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _app(store, provider, *hooks: RuntimeHook) -> CayuApp:
    app = CayuApp(
        session_store=store,
        task_store=InMemoryTaskStore(),
        runtime_hooks=list(hooks),
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="worker", model="fake-model"), tools=[EchoTool()])
    return app


def _run() -> RunRequest:
    return RunRequest(
        agent_name="worker", session_id="s1", messages=[Message.text("user", "Start.")]
    )


class _Down(FakeProvider):
    async def stream(self, request):
        self.requests.append(request)
        raise RuntimeError("The provider is down.")
        yield


def test_pruning_keeps_a_keyed_event(tmp_path) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        app = _app(store, _Down([]))
        await collect_events(app, _run())

        async def emit(attempt: int, key: str | None = "key-1"):
            return await app.emit_hook_event(
                session_id="s1",
                event_type="custom.app.seen",
                payload={"attempt": attempt},
                idempotency_key=key,
            )

        first = await emit(0)
        await emit(1, None)
        tomorrow = datetime.now(UTC) + timedelta(days=1)
        assert await store.prune_events(before=tomorrow, session_id="s1")
        assert (await emit(2)).payload == first.payload
        await emit(3, None)
        assert await store.prune_events(before=tomorrow)
        assert (await emit(4)).id == first.id
        left = await store.query_events(EventQuery(session_id="s1", limit=50))
        assert [record.event.payload for record in left] == [first.payload]
        await store.close()

    asyncio.run(scenario())


class _Repeating(RuntimeHook):
    """Makes each effect twice with the call's key, as a repeated hook call would."""

    def __init__(self) -> None:
        self.events: list = []
        self.tasks: list = []

    async def after_tool_call(self, context: ToolCallHookContext) -> None:
        key = context.tool_event.payload["idempotency_key"]
        for attempt in range(2):
            self.events.append(
                await context.emit_custom_event(
                    "custom.app.seen", payload={"attempt": attempt}, idempotency_key=key
                )
            )
            self.tasks.append(
                await context.create_task_once(
                    TaskCreate(type="follow-up", input={"attempt": attempt}, retry_key=key)
                )
            )
        await context.emit_custom_event("custom.app.other", idempotency_key=key)

    async def after_session_completed(self, context: RuntimeHookContext) -> None:
        for _ in range(2):
            await context.emit_custom_event("custom.app.unkeyed")


def test_a_hook_gets_its_first_event_and_task_back(session_store_case) -> None:
    async def scenario(store):
        hook = _Repeating()
        provider = FakeProvider([_calls_echo("call-1"), _calls_echo("call-2"), _says("done")])
        app = _app(store, provider, hook)
        events = await collect_events(app, _run())
        stored = await store.query_events(EventQuery(session_id="s1", limit=500))
        return hook, events, [record.event for record in stored]

    hook, events, stored = _in_store(session_store_case, scenario)
    assert EventType.HOOK_FAILED not in {event.type for event in events}

    def of(kind: str) -> list:
        return [event for event in stored if event.type == kind]

    assert [event.payload for event in of("custom.app.seen")] == [{"attempt": 0}] * 2
    assert len(of("custom.app.other")) == 2
    assert len(of("custom.app.unkeyed")) == 2
    first, again, other, _ = hook.events
    assert first.id == again.id != other.id
    assert again.payload == {"attempt": 0}
    assert [once.created for once in hook.tasks] == [True, False] * 2
    assert hook.tasks[0].task.id == hook.tasks[1].task.id != hook.tasks[2].task.id
    assert hook.tasks[1].task.input == {"attempt": 0}


def test_two_callers_with_one_event_key_store_one_event(session_store_case) -> None:
    async def scenario(store):
        app = _app(store, FakeProvider([_says("start")]))
        await collect_events(app, _run())
        emitted = await asyncio.gather(
            *(
                app.emit_hook_event(
                    session_id="s1",
                    event_type="custom.app.seen",
                    payload={"caller": caller},
                    idempotency_key="key-1",
                )
                for caller in range(4)
            )
        )
        stored = await store.query_events(
            EventQuery(session_id="s1", event_type="custom.app.seen", limit=10)
        )
        return emitted, stored

    emitted, stored = _in_store(session_store_case, scenario)
    assert len(stored) == 1
    assert {event.id for event in emitted} == {emitted[0].id}
    assert all(event.payload == stored[0].event.payload for event in emitted)
