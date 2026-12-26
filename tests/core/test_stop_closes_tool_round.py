"""A stop closes the open tool round, whatever the reader of the run does.

Each test stops one run three times from the same state: with a consumer that reads
on, one that waits for the stop before it reads on, and one that closes the stream.
What the store holds afterwards, and what the next turn does, must be the same.
"""

from __future__ import annotations

import asyncio
import contextvars
from typing import Any

import pytest
from tests.core.interruption_cascade_support import checkpoint_after_the_cascade
from tests.core.test_approval_pause_stop import _comparable, _StableApprovalPolicy
from tests.core.test_sleep_until import _collect, _StableScriptedProvider
from tests.runtime.runtime_tool_support import SideEffectTool

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest, ToolEffect
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime import _session_control
from cayu.runtime._pending_tool_round_recovery import PendingToolRoundRecovery
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import SQLiteSessionStore

_SESSION_ID = "stopped"


class _OneAtATime(SideEffectTool):
    """Calls that start in one order, so that the runs can be compared."""

    spec = SideEffectTool.spec.model_copy(update={"parallel_safe": False})


class _SafeToRepeat(_OneAtATime):
    spec = _OneAtATime.spec.model_copy(update={"effect": ToolEffect.IDEMPOTENT})


# The event of the run at which each state is reached.
_STOPPED_AT = {
    "no_call_started": EventType.MODEL_COMPLETED,
    "calls_returned": EventType.TOOL_CALL_COMPLETED,
    "approval_opened": EventType.TOOL_CALL_APPROVAL_REQUESTED,
    "recovered_round": EventType.SESSION_RESUMED,
    "recovered_round_approval_opened": EventType.TOOL_CALL_APPROVAL_REQUESTED,
    # The policy decision and the start of its first call are stored, and nothing ran.
    "recovered_planned_round": EventType.SESSION_RESUMED,
    # As above, and the stop comes when the run has begun to recover the round.
    "recovered_planned_round_in_recovery": EventType.SESSION_RESUMED,
}


def _respond(request: ModelRequest) -> list[ModelStreamEvent]:
    last = request.messages[-1]
    if last.role == "user" and last.content[0].text == "use the tool twice":
        return [
            ModelStreamEvent.tool_call(id="call_1", name="side_effect", arguments={}),
            ModelStreamEvent.tool_call(id="call_2", name="side_effect", arguments={}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
    return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]


def _app(store, tool: SideEffectTool, *, asks: bool, **options: Any) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False, **options)
    app.register_provider(_StableScriptedProvider(response_factory=_respond), default=True)
    policy = {"tool_policy": _StableApprovalPolicy()} if asks else {}
    app.register_agent(AgentSpec(name="worker", model="scripted-model"), tools=[tool], **policy)
    return app


async def _read(stream, until: EventType | None = None) -> bool:
    async for event in stream:
        if event.type is until:
            return True
    return False


def _resume(app: CayuApp, text: str):
    return app.resume(ResumeRequest(session_id=_SESSION_ID, messages=[Message.text("user", text)]))


async def _stop(
    stores, monkeypatch, *, state: str, stopped_from: str, consumer: str
) -> dict[str, Any]:
    """Stop a run in ``state``; say what the store holds and what a new turn then does."""

    # A waiting consumer makes its stop give up, so that one gives up soon. The others
    # end their stop, however slow the machine is.
    attempts = 20 if consumer == "waits" else 10_000
    monkeypatch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", attempts)
    store, other_store = stores
    # Recovery may answer or replay the calls of a safe tool, but not after a stop.
    tool = _SafeToRepeat() if state == "recovered_planned_round" else _OneAtATime()
    app = _app(store, tool, asks=state == "approval_opened")
    other = _app(other_store, tool, asks=state == "approval_opened")
    # Each step is a caller of its own, so none inherits the fence of the run.
    caller = contextvars.copy_context()

    async def alone(step):
        return await asyncio.create_task(step, context=caller.copy())

    try:
        stream = app.run(
            RunRequest(
                agent_name="worker",
                session_id=_SESSION_ID,
                messages=[Message.text("user", "use the tool twice")],
            )
        )
        if state.startswith("recovered"):
            # A run that is cut off here leaves its round to the next one.
            planned = state.startswith("recovered_planned")
            cut_at = EventType.TOOL_CALL_STARTED if planned else EventType.MODEL_COMPLETED
            assert await alone(_read(stream, cut_at))
            await alone(stream.aclose())
            assert "pending_tool_round" in await store.load_checkpoint(_SESSION_ID)
            stream = _resume(app, "sent while the round was open")
        assert await alone(_read(stream, _STOPPED_AT[state]))

        request = InterruptSessionRequest(session_id=_SESSION_ID, reason="stop now")
        stopping = (app if stopped_from == "same_app" else other).interrupt_session(request)

        async def start_the_stop() -> asyncio.Task:
            started = asyncio.create_task(_collect(stopping), context=caller.copy())
            while (await store.load(_SESSION_ID)).status is not SessionStatus.INTERRUPTING:
                assert not started.done()
                await asyncio.sleep(0)
            return started

        if state == "recovered_planned_round_in_recovery" and consumer != "closes":
            started_stops: list[asyncio.Task] = []
            recover = PendingToolRoundRecovery.recover_pending_tool_round

            async def stopped_in_recovery(self, **options):
                started_stops.append(await start_the_stop())
                async for event in recover(self, **options):
                    yield event

            with monkeypatch.context() as patch:
                patch.setattr(
                    PendingToolRoundRecovery, "recover_pending_tool_round", stopped_in_recovery
                )
                await alone(_read(stream))
            [stop] = started_stops
        else:
            stop = await start_the_stop()
        if consumer == "waits":
            await asyncio.wait([stop])
        if consumer != "closes":
            await alone(_read(stream))
        await alone(stream.aclose())
        [receipt] = await asyncio.gather(stop, return_exceptions=True)
        if consumer != "waits":
            # A run advances only while its stream is read, so a consumer that waits
            # at an event delivered before the stop makes the stop time out.
            assert [event.type for event in receipt] == [EventType.SESSION_INTERRUPTED]

        checkpoint = await checkpoint_after_the_cascade(store, _SESSION_ID)
        records = await store.query_events(EventQuery(session_id=_SESSION_ID, limit=500))
        events = [record.event for record in records]
        pending = await store.query_pending_actions(PendingActionQuery(session_id=_SESSION_ID))
        transcript = await store.load_transcript(_SESSION_ID)
        seen: dict[str, Any] = {
            "status": (await store.load(_SESSION_ID)).status,
            "checkpoint": sorted(checkpoint),
            "events": [event.type for event in events],
            "payloads": {
                f"{index} {event.type}": _comparable(event.payload)
                for index, event in enumerate(events)
            },
            "transcript": [_comparable(message.model_dump(mode="json")) for message in transcript],
            "roles": [str(message.role) for message in transcript],
            "held": await store.load_deferred_interaction_input(_SESSION_ID),
            "pending_actions": [str(action.kind) for action in pending.actions],
            "interruption": events[-1].payload["interruption_type"],
            "calls": len(tool.calls),
        }
        # The next turn runs in the process that did not run the stopped one.
        resumed = await alone(_collect(_resume(other, "go on")))
        seen["resumed"] = [event.type for event in resumed]
        seen["transcript_after"] = [
            _comparable(message.model_dump(mode="json"))
            for message in await store.load_transcript(_SESSION_ID)
        ]
        seen["calls_after"] = len(tool.calls)
        return seen
    finally:
        await app.aclose()
        await other.aclose()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("stopped_from", ["same_app", "another_app"])
@pytest.mark.parametrize("state", _STOPPED_AT)
def test_a_stop_closes_the_round_whatever_the_consumer_does(
    state, stopped_from, backend, tmp_path, monkeypatch
) -> None:
    def stores(name: str):
        if backend == "memory":
            store = InMemorySessionStore()
            return store, store
        path = tmp_path / f"{name}.db"
        return SQLiteSessionStore(path), SQLiteSessionStore(path)

    async def scenario() -> None:
        reads, waits, closes = [
            await _stop(
                stores(consumer),
                monkeypatch,
                state=state,
                stopped_from=stopped_from,
                consumer=consumer,
            )
            for consumer in ("reads", "waits", "closes")
        ]
        for seen in (waits, closes):
            for name, value in reads.items():
                assert seen[name] == value, name

        recovered = state.startswith("recovered")
        returned = 2 if state == "calls_returned" else 0
        assert reads["status"] is SessionStatus.INTERRUPTED
        assert reads["interruption"] == "operator_requested"
        assert reads["pending_actions"] == []
        assert not {"pending_tool_round", "pending_tool_approval"} & set(reads["checkpoint"])
        assert reads["events"].count(EventType.TOOL_CALL_COMPLETED) == returned
        closing = [EventType.TOOL_CALL_FAILED] * (2 - returned)
        closing += [
            EventType.TURN_COMPLETED,
            EventType.INTERACTION_INTERRUPTED,
            EventType.SESSION_INTERRUPTED,
        ]
        assert reads["events"][-len(closing) :] == closing
        # A message sent while the round was open is read by the next turn.
        assert reads["held"] is None
        assert reads["roles"] == ["user", "assistant", "tool", *(["user"] if recovered else [])]
        assert ("sent while the round was open" in reads["transcript"][-1]) is recovered
        assert reads["resumed"][-1] is EventType.SESSION_COMPLETED
        assert reads["calls"] == reads["calls_after"] == returned

    asyncio.run(scenario())
