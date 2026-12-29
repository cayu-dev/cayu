"""A stop closes the round of a session that waits on a foreground subagent."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace

import pytest
from tests.core.test_execution_profiles import IdentityConfiguredEnvironmentFactory
from tests.core.test_foreground_subagent_recovery import _app, _identity, _Provider
from tests.core.test_sleep_until import _collect
from tests.core.test_tool_round_execution_identities import _RecordingTool

from cayu import CayuApp, EventType, Message, RunRequest
from cayu._event_outcomes import event_outcome
from cayu._validation import canonical_durable_json_bytes
from cayu.agents import AgentSpec
from cayu.approvals.tools import ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.environments.base import EnvironmentSpec
from cayu.messages import TextPart, ToolResultPart
from cayu.providers.base import ModelStreamEvent
from cayu.runtime import (
    _foreground_child_continuation,
    _pending_tool_round_recovery,
    _session_finalization,
)
from cayu.runtime._durable_tool_round import DeferredInteractionInput, DurableToolRound
from cayu.runtime._foreground_child_stop import stopped_child_calls
from cayu.runtime._pending_tool_round_recovery import PendingToolRoundRecovery
from cayu.runtime._session_interruption_cleanup import SessionInterruptionCleanup
from cayu.runtime.session_closure import SessionClosureChildPolicy
from cayu.sessions import EnqueueSessionMessageRequest, SessionMessageDeliveryMode
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.pending_actions import pending_action_evidence_round_from_checkpoint
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tasks import InMemoryTaskStore, session_wakes
from cayu.tools import SleepUntilTool
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.tools.user_input import UserInputTool

_BACKENDS = ["memory", "sqlite", "postgres"]
_GATES = ["ordinary", "approval", "user_input"]
_ROUND_KEYS = {
    "foreground_child_terminal",
    "foreground_child_wait",
    "foreground_parent_continuation",
    "pending_tool_approval",
    "pending_tool_round",
    "pending_user_input",
}
_ASK = ("ask", "ask_user", {"question": "Start?"})
_SPAWN = ("spawn", "subagent", {"agent": "child", "task": "work"})
_CHILD_ASKS = ("child-ask", "ask_user", {"question": "Which value?"})


@pytest.fixture
def stores(backend, tmp_path, request):
    """The same sessions as two processes see them."""

    if backend == "memory":
        store = InMemorySessionStore()
        return store, store
    if backend == "sqlite":
        return tuple(SQLiteSessionStore(tmp_path / "sessions.db") for _ in range(2))
    dsn = request.getfixturevalue("postgres_test_dsn")
    return tuple(PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE) for _ in range(2))


def _says(text: str) -> list[ModelStreamEvent]:
    return [ModelStreamEvent.text_delta(text), ModelStreamEvent.completed()]


def _calls(*calls) -> list[ModelStreamEvent]:
    return [
        *(ModelStreamEvent.tool_call(id=i, name=name, arguments=args) for i, name, args in calls),
        ModelStreamEvent.completed(),
    ]


def _parent_app(store, provider, *, gate: str = "ordinary", tools=()) -> CayuApp:
    if not tools:
        return _app(store, provider, gate=gate, child_tools=[UserInputTool()])
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="parent", model="test"), tools=[_subagent(app, "child"), *tools]
    )
    app.register_agent(AgentSpec(name="child", model="test"), tools=[UserInputTool()])
    return app


def _nested_app(store, provider) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    for name, below in (("parent", "child"), ("child", "leaf")):
        app.register_agent(AgentSpec(name=name, model="test"), tools=[_subagent(app, below)])
    app.register_agent(AgentSpec(name="leaf", model="test"), tools=[UserInputTool()])
    return app


def _subagent(app: CayuApp, name: str) -> SubagentTool:
    return SubagentTool(
        app,
        agents={name: SubagentSpec(agent_name=name)},
        execution_profile_identity=_identity("subagent"),
    )


async def _wait_on_child(app: CayuApp, store, *, gate: str) -> dict:
    """Run the parent until its subagent asks a person, and return the parent's wait."""

    messages = [Message.text("user", "go")]
    await _collect(app.run(RunRequest(session_id="parent", agent_name="parent", messages=messages)))
    checkpoint = await store.load_checkpoint("parent")
    if gate == "approval":
        await _approve(app, checkpoint)
    if gate == "user_input":
        await _answer(app, "parent", checkpoint["pending_user_input"]["input_id"])
    checkpoint = await store.load_checkpoint("parent")
    assert _ROUND_KEYS & {*checkpoint} >= {"foreground_child_wait"}
    return checkpoint["foreground_child_wait"]


async def _approve(app: CayuApp, checkpoint: dict, *, session_id: str = "parent") -> None:
    approval = checkpoint["pending_tool_approval"]
    keys = ("approval_id", "tool_round_id", "tool_call_id")
    await _collect(
        app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=session_id, decision="approve", **{key: approval[key] for key in keys}
            )
        )
    )


async def _answer(app: CayuApp, session_id: str, input_id: str) -> None:
    await _collect(
        app.resolve_user_input(
            UserInputResponse(session_id=session_id, input_id=input_id, answer="yes")
        )
    )


async def _stop(app: CayuApp):
    return await _collect(
        app.interrupt_session(InterruptSessionRequest(session_id="parent", reason="stop"))
    )


async def _recover(app: CayuApp):
    return await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id="parent", inactive_for_seconds=0)
    )


async def _resume(app: CayuApp):
    return await _collect(
        app.resume(ResumeRequest(session_id="parent", messages=[Message.text("user", "go on")]))
    )


async def _parent(store) -> dict:
    """What the parent durably holds, without the marker a stop clears in the background."""

    session = await store.load("parent")
    checkpoint = await store.load_checkpoint("parent")
    actions = await store.query_pending_actions(PendingActionQuery(session_id="parent"))
    return {
        "status": session.status,
        "round": _ROUND_KEYS & {*checkpoint},
        "events": await store.load_events("parent"),
        "transcript": await store.load_transcript("parent"),
        "held": await store.load_deferred_interaction_input("parent"),
        "pending_actions": [str(action.kind) for action in actions.actions],
    }


def _results(transcript) -> dict[str, ToolResultPart]:
    return {
        part.tool_call_id: part
        for message in transcript
        for part in message.content
        if isinstance(part, ToolResultPart)
    }


def _assert_closed(stopped: dict, *, gate: str, child_session_id: str) -> None:
    assert stopped["status"] is SessionStatus.INTERRUPTED
    assert stopped["round"] == set() and stopped["pending_actions"] == []
    results = _results(stopped["transcript"])
    assert [*results] == (["ask", "spawn"] if gate == "user_input" else ["spawn"])
    if gate == "user_input":
        assert not results["ask"].is_error and "yes" in results["ask"].content
    assert results["spawn"].is_error
    assert results["spawn"].structured["child_session_id"] == child_session_id
    [ended] = [
        event
        for event in stopped["events"]
        if event.type is EventType.TOOL_CALL_FAILED and event.payload["tool_call_id"] == "spawn"
    ]
    assert event_outcome(ended) == "interrupted"


@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_stop_closes_the_round_that_waits_on_a_subagent(stores, backend, gate) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider(
            [_first(gate), _calls(_CHILD_ASKS), _says("child finished"), _says("parent continued")]
        )
        app, other = (_parent_app(each, provider, gate=gate) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate=gate)
            before = await _parent(store)
            [stop] = [e for e in await _stop(other) if e.type is EventType.SESSION_INTERRUPTED]
            await other.drain_background_interruptions(timeout_s=30)
            stopped = await _parent(store)
            _assert_closed(stopped, gate=gate, child_session_id=wait["child_session_id"])
            added = [event.type for event in stopped["events"][len(before["events"]) :]]
            assert added[-3:] == [
                EventType.TOOL_CALL_FAILED,
                EventType.INTERACTION_INTERRUPTED,
                EventType.SESSION_INTERRUPTED,
            ]
            # The subagent keeps waiting for its person, and its late end changes nothing here.
            child = await store.load(wait["child_session_id"])
            assert child.status is SessionStatus.INTERRUPTED
            await _answer(app, child.id, wait["child_action_id"])
            for _ in range(2):
                await app.recover_persisted_event_side_effects()
            assert (await store.load(child.id)).status is SessionStatus.COMPLETED
            assert await _parent(store) == stopped

            assert [event.id for event in await _stop(app)] == [stop.id]
            recovered = await _recover(other)
            assert recovered.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            assert await _parent(store) == stopped

            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
            assert len(provider.requests) == 4
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


class _Gated(_Provider):
    """Holds the model request with the given number until it is released."""

    def __init__(self, responses, *, hold: int) -> None:
        super().__init__(responses)
        self._hold = hold
        self.reached = asyncio.Event()
        self.release = asyncio.Event()

    async def stream(self, request):
        if len(self.requests) == self._hold:
            self.reached.set()
            await self.release.wait()
        async for event in super().stream(request):
            yield event


def _hang(monkeypatch, owner, name: str, *, before: bool = True) -> asyncio.Event:
    """Stop the next call of an async generator method there, as if its process were lost."""

    original = getattr(owner, name)
    reached = asyncio.Event()

    async def hanging(*args, **kwargs):
        monkeypatch.setattr(owner, name, original)
        if not before:
            async for _ in original(*args, **kwargs):
                pass
        reached.set()
        await asyncio.Event().wait()
        yield

    monkeypatch.setattr(owner, name, hanging)
    return reached


_CALL_ENDED = (PendingToolRoundRecovery, "emit_confirmed_native_tool_terminal")


def _hang_after(monkeypatch, owner, name: str) -> asyncio.Event:
    """Lose the process right after the next call of a method there."""

    original = getattr(owner, name)
    reached = asyncio.Event()

    async def hanging(*args, **kwargs):
        monkeypatch.setattr(owner, name, original)
        await original(*args, **kwargs)
        reached.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(owner, name, hanging)
    return reached


async def _abandon(task: asyncio.Task) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def _stop_and_leave_the_round(app: CayuApp, monkeypatch) -> None:
    """A stop that ends the interaction and leaves the round as it was."""

    async def leave_open(*_args, **_kwargs):
        return
        yield

    with monkeypatch.context() as patch:
        patch.setattr(
            SessionInterruptionCleanup,
            "close_durable_pending_tool_round_after_interrupt",
            leave_open,
        )
        patch.setattr(
            _session_finalization,
            "checkpoint_with_round_of_accepted_gate",
            lambda checkpoint, **_: checkpoint,
        )
        await _stop(app)


def _first(gate: str) -> list[ModelStreamEvent]:
    return _calls(_ASK, _SPAWN) if gate == "user_input" else _calls(_SPAWN)


@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("backend", _BACKENDS)
def test_recovery_closes_a_round_that_outlived_its_interaction(
    stores, backend, gate, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider([_first(gate), _calls(_CHILD_ASKS), _says("parent continued")])
        app, other = (_parent_app(each, provider, gate=gate) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate=gate)
            await _stop_and_leave_the_round(app, monkeypatch)
            await app.drain_background_interruptions(timeout_s=30)
            broken = await _parent(store)
            assert "foreground_child_wait" in broken["round"]
            assert broken["events"][-2].type is EventType.INTERACTION_INTERRUPTED

            recovered = await _recover(other)
            assert recovered.actions == (IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND,)
            repaired = await _parent(store)
            _assert_closed(repaired, gate=gate, child_session_id=wait["child_session_id"])
            added = repaired["events"][len(broken["events"]) :]
            # The interaction ended with the stop, so only the calls get their ends.
            assert {event.type for event in added} <= {
                EventType.TOOL_CALL_COMPLETED,
                EventType.TOOL_CALL_FAILED,
            }
            assert [event.type for event in recovered.events] == [event.type for event in added]
            again = await _recover(app)
            assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            assert await _parent(store) == repaired
            assert (await _resume(app))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("lost", ["stop_stored", "call_ended", "round_closed", "stop_published"])
@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("backend", _BACKENDS)
def test_recovery_finishes_a_stop_whose_process_was_lost(
    stores, backend, gate, lost, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider([_first(gate), _calls(_CHILD_ASKS), _says("parent continued")])
        app, other = (_parent_app(each, provider, gate=gate) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate=gate)
            before = await _parent(store)
            owner, name = {
                "stop_stored": (
                    app._interruption_cleanup,
                    "close_durable_pending_tool_round_after_interrupt",
                ),
                "round_closed": (app._session_finalization, "handle_session_interrupted"),
                "stop_published": (app._session_finalization, "handle_session_interrupted"),
            }.get(lost, (None, None))
            if lost == "call_ended":
                reached = _hang_after(monkeypatch, *_CALL_ENDED)
            else:
                reached = _hang(monkeypatch, owner, name, before=lost != "stop_published")
            stopping = asyncio.create_task(_stop(app))
            await asyncio.wait_for(reached.wait(), 30)
            published = lost == "stop_published"
            status = SessionStatus.INTERRUPTED if published else SessionStatus.INTERRUPTING
            assert (await store.load("parent")).status is status

            await _recover(other)
            recovered = await _parent(store)
            _assert_closed(recovered, gate=gate, child_session_id=wait["child_session_id"])
            added = [
                event.type
                for event in recovered["events"][len(before["events"]) :]
                if event.type is not EventType.SESSION_RUN_FENCED
            ]
            assert added[-3:] == [
                EventType.TOOL_CALL_FAILED,
                EventType.INTERACTION_INTERRUPTED,
                EventType.SESSION_INTERRUPTED,
            ]
            await _abandon(stopping)
            assert await _parent(store) == recovered
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("lost", ["call_ended", "round_closed"])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_second_recovery_finishes_one_that_was_lost(
    stores, backend, lost, held, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider([_calls(_SPAWN), _calls(_CHILD_ASKS), _says("parent continued")])
        app, other = (_parent_app(each, provider) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            if held:
                message = [Message.text("user", "held message")]
                await _collect(app.resume(ResumeRequest(session_id="parent", messages=message)))
            await _stop_and_leave_the_round(app, monkeypatch)
            await app.drain_background_interruptions(timeout_s=30)

            async def lose(*_args, **_kwargs):
                raise RuntimeError("process lost")

            with monkeypatch.context() as patch:
                if lost == "call_ended":
                    patch.setattr(DurableToolRound, "_commit_snapshot", lose)
                else:
                    patch.setattr(DeferredInteractionInput, "materialize_expected", lose)
                with pytest.raises(RuntimeError, match="process lost"):
                    await _recover(app)
            assert (await _parent(store))["round"] == (
                {"foreground_child_wait", "pending_tool_round"} if lost == "call_ended" else set()
            )
            await _recover(other)
            repaired = await _parent(store)
            _assert_closed(repaired, gate="ordinary", child_session_id=wait["child_session_id"])
            assert repaired["held"] is None
            assert str(repaired["transcript"]).count("held message") == held
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("point", ["before_delivery", "outcome_selected"])
@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_stop_keeps_the_result_of_a_subagent_that_had_finished(
    stores, backend, gate, point, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider(
            [_first(gate), _calls(_CHILD_ASKS), _says("done"), _says("parent continued")]
        )
        app, other = (_parent_app(each, provider, gate=gate) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate=gate)

            await _answer_undelivered(app, wait, monkeypatch)
            child = await store.load(wait["child_session_id"])
            assert child.status is SessionStatus.COMPLETED
            if point == "outcome_selected":
                outcome = await store.summarize_outcome(child.id)
                await store.transform_checkpoint(
                    "parent",
                    lambda _session, checkpoint: {
                        **checkpoint,
                        "foreground_child_terminal": _selected(wait, child, outcome),
                    },
                )
            await _stop(other)
            await other.drain_background_interruptions(timeout_s=30)
            stopped = await _parent(store)
            assert stopped["status"] is SessionStatus.INTERRUPTED and not stopped["round"]
            result = _results(stopped["transcript"])["spawn"]
            assert not result.is_error and result.content == "done"
            [ended] = [e for e in stopped["events"] if e.type is EventType.TOOL_CALL_COMPLETED][-1:]
            assert ended.payload["tool_call_id"] == "spawn" and ended.payload["recovered"] is True
            assert event_outcome(ended) == "completed"
            await app.recover_persisted_event_side_effects()
            assert await _parent(store) == stopped
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
            assert len(provider.requests) == 4
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


async def _answer_undelivered(app: CayuApp, wait: dict, monkeypatch) -> None:
    """Let the subagent finish without its parent hearing of it."""

    async def keep_for_later(*_args, **_kwargs) -> bool:
        return False

    with monkeypatch.context() as patch:
        patch.setattr(_foreground_child_continuation, "continue_foreground_parent", keep_for_later)
        await _answer(app, wait["child_session_id"], wait["child_action_id"])


async def _resume_undelivered(app: CayuApp, child_id: str, monkeypatch) -> None:
    """Continue a finished subagent on its own, without its parent hearing of it."""

    async def keep_for_later(*_args, **_kwargs) -> bool:
        return False

    more = [Message.text("user", "one more thing")]
    with monkeypatch.context() as patch:
        patch.setattr(_foreground_child_continuation, "continue_foreground_parent", keep_for_later)
        await _collect(app.resume(ResumeRequest(session_id=child_id, messages=more)))


def _selected(wait: dict, child, outcome) -> dict:
    event = outcome.terminal_event.event
    digest = canonical_durable_json_bytes(event.model_dump(mode="json"), "terminal")
    return {
        "wait": wait,
        "child_released_run_epoch": child.run_epoch,
        "event_id": event.id,
        "event_type": str(event.type),
        "event_digest": sha256(digest).hexdigest(),
    }


@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_stop_while_the_subagents_result_is_delivered(stores, backend, gate, monkeypatch) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Gated([_first(gate), _calls(_CHILD_ASKS), _says("done"), _says("x")], hold=3)
        app, other = (_parent_app(each, provider, gate=gate) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate=gate)
            answering = asyncio.create_task(
                _answer(app, wait["child_session_id"], wait["child_action_id"])
            )
            # The parent has the result, and its next model step is on its way.
            await asyncio.wait_for(provider.reached.wait(), 30)
            stopping = asyncio.create_task(_stop(app))
            await asyncio.wait_for(stopping, 30)
            provider.release.set()
            await asyncio.wait_for(asyncio.gather(answering, return_exceptions=True), 30)
            await app.drain_background_interruptions(timeout_s=30)
            stopped = await _parent(store)
            assert stopped["status"] is SessionStatus.INTERRUPTED
            assert not stopped["round"] - {"foreground_parent_continuation"}
            assert _results(stopped["transcript"])["spawn"].content == "done"
            await app.recover_persisted_event_side_effects()
            assert await _parent(store) == stopped
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("by", ["same_app", "another_app"])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_stop_while_the_subagent_runs(stores, backend, by) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Gated([_calls(_SPAWN), _says("done"), _says("x"), _says("y")], hold=1)
        app, other = (_parent_app(each, provider) for each in stores)
        try:
            running = asyncio.create_task(
                _collect(
                    app.run(
                        RunRequest(
                            session_id="parent",
                            agent_name="parent",
                            messages=[Message.text("user", "go")],
                        )
                    )
                )
            )
            await asyncio.wait_for(provider.reached.wait(), 30)
            stopping = asyncio.create_task(_stop(app if by == "same_app" else other))
            async with asyncio.timeout(30):
                while (await store.load("parent")).status is SessionStatus.RUNNING:
                    await asyncio.sleep(0.01)
            if by == "another_app":
                # The run learns of this stop only once its subagent has finished.
                provider.release.set()
            await asyncio.wait_for(asyncio.gather(running, stopping), 60)
            await app.drain_background_interruptions(timeout_s=30)
            stopped = await _parent(store)
            assert stopped["status"] is SessionStatus.INTERRUPTED and not stopped["round"]
            assert stopped["pending_actions"] == []
            result = _results(stopped["transcript"])["spawn"]
            assert result.is_error is (by == "same_app")
            recovered = await _recover(other)
            assert recovered.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            provider.release.set()
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_stop_answers_every_call_of_the_round_and_delivers_what_waited(stores, backend) -> None:
    async def scenario() -> None:
        store, _ = stores
        tool = _RecordingTool()
        provider = _Provider(
            [
                _calls(("first", "record", {"value": 1}), _SPAWN, ("last", "record", {"value": 2})),
                _calls(_CHILD_ASKS),
                _says("parent continued"),
            ]
        )
        app, other = (_parent_app(each, provider, tools=[tool]) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            await _collect(
                app.resume(
                    ResumeRequest(
                        session_id="parent", messages=[Message.text("user", "held message")]
                    )
                )
            )
            waiting = await _parent(store)
            assert "foreground_child_wait" in waiting["round"] and waiting["held"] is not None
            await other.enqueue_session_message(
                EnqueueSessionMessageRequest(
                    session_id="parent",
                    idempotency_key="later",
                    content="queued message",
                    delivery_mode=SessionMessageDeliveryMode.NEXT_TURN,
                    admit_idle=True,
                )
            )
            await _stop(other)
            stopped = await _parent(store)
            assert stopped["round"] == set() and stopped["held"] is None
            results = _results(stopped["transcript"])
            assert {call: part.is_error for call, part in results.items()} == {
                "first": False,
                "spawn": True,
                "last": True,
            }
            assert results["spawn"].structured["child_session_id"] == wait["child_session_id"]
            texts = [
                part.text
                for message in stopped["transcript"]
                for part in message.content
                if isinstance(part, TextPart)
            ]
            assert texts == ["go", "held message"]
            # The tool declares no identity, so only its own app continues the session.
            assert (await _resume(app))[-1].type is EventType.SESSION_COMPLETED
            assert tool.values == [1]
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_stop_after_the_subagent_was_deleted_closes_the_round(stores, backend) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider([_calls(_SPAWN), _calls(_CHILD_ASKS), _says("parent continued")])
        app, other = (_parent_app(each, provider) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            await app.delete_session(wait["child_session_id"], finished_only=False)
            assert await store.load(wait["child_session_id"]) is None
            await _stop(other)
            stopped = await _parent(store)
            _assert_closed(stopped, gate="ordinary", child_session_id=wait["child_session_id"])
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_an_app_without_the_subagent_tool_leaves_the_round_to_one_with_it(stores, backend) -> None:
    async def scenario() -> None:
        store, other_store = stores
        provider = _Provider([_calls(_SPAWN), _calls(_CHILD_ASKS), _says("parent continued")])
        app = _parent_app(store, provider)
        without = CayuApp(session_store=other_store, enable_logging=False)
        without.register_provider(provider, default=True)
        without.register_agent(AgentSpec(name="parent", model="test"))
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            await _stop(without)
            stopped = await _parent(store)
            assert stopped["status"] is SessionStatus.INTERRUPTED
            assert stopped["pending_actions"] == ["manual_recovery"]
            pending = await _recover(without)
            assert pending.actions == (IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT,)
            assert await _parent(store) == stopped

            recovered = await _recover(app)
            assert recovered.actions == (IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND,)
            _assert_closed(
                await _parent(store),
                gate="ordinary",
                child_session_id=wait["child_session_id"],
            )
            assert (await _resume(app))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await without.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("closed_by", ["stop", "recovery"])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_subagent_with_a_broken_wait_of_its_own_does_not_hold_the_stop(
    stores, backend, closed_by, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider(
            [
                _calls(_SPAWN),
                _calls(("nested", "subagent", {"agent": "leaf", "task": "work"})),
                _calls(_CHILD_ASKS),
                _says("parent continued"),
            ]
        )
        app, other = (_nested_app(each, provider) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            child_id = wait["child_session_id"]
            leaf_id = (await store.load_checkpoint(child_id))["foreground_child_wait"][
                "child_session_id"
            ]
            await app.delete_session(leaf_id, finished_only=False)
            if closed_by == "stop":
                await _stop(other)
            else:
                await _stop_and_leave_the_round(app, monkeypatch)
                await app.drain_background_interruptions(timeout_s=30)
                recovered = await _recover(other)
                assert recovered.actions == (IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND,)
            stopped = await _parent(store)
            _assert_closed(stopped, gate="ordinary", child_session_id=child_id)
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_stop_above_a_nested_wait_leaves_the_subagents_waiting(stores, backend) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider(
            [
                _calls(_SPAWN),
                _calls(("nested", "subagent", {"agent": "leaf", "task": "work"})),
                _calls(_CHILD_ASKS),
                _says("leaf done"),
                _says("child done"),
                _says("parent continued"),
            ]
        )
        app, other = (_nested_app(each, provider) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            child_id = wait["child_session_id"]
            nested = (await store.load_checkpoint(child_id))["foreground_child_wait"]
            await _stop(other)
            await other.drain_background_interruptions(timeout_s=30)
            stopped = await _parent(store)
            _assert_closed(stopped, gate="ordinary", child_session_id=child_id)
            assert "foreground_child_wait" in await store.load_checkpoint(child_id)

            # The leaf's answer still finishes the child, and goes no further up.
            await _answer(app, nested["child_session_id"], nested["child_action_id"])
            await app.recover_persisted_event_side_effects()
            assert (await store.load(child_id)).status is SessionStatus.COMPLETED
            assert await _parent(store) == stopped
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "closed_by", ["stop", "recovery", "recovery_after_the_stop", "recovery_after_the_archive"]
)
@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_round_whose_message_cannot_be_published_is_archived(
    stores, backend, gate, closed_by, monkeypatch
) -> None:
    """Its environment may resolve secrets, and the run that knew which is gone."""

    async def scenario() -> None:
        store, _ = stores
        provider = _Provider([_first(gate), _calls(_CHILD_ASKS), _says("parent continued")])
        app, other = (_parent_app(each, provider, gate=gate) for each in stores)
        for each in (app, other):
            each.register_environment_factory(
                EnvironmentSpec(name="place", execution_profile_identity=_identity("place")),
                IdentityConfiguredEnvironmentFactory(_identity("place-factory")),
                default=True,
            )
        try:
            # Reconstruct a wait whose original owner left before it could seal
            # its scope. Recovery cannot supply the missing proof on its behalf.
            from cayu.runtime import _foreground_child_wait as waits

            retain = waits.retain_foreground_child_wait

            async def without_projection(*args, **kwargs):
                kwargs.pop("seal_projection", None)
                await retain(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(waits, "retain_foreground_child_wait", without_projection)
                wait = await _wait_on_child(app, store, gate=gate)
            if gate == "ordinary":
                held = [Message.text("user", "held message")]
                await _collect(app.resume(ResumeRequest(session_id="parent", messages=held)))
                assert (await _parent(store))["held"] is not None
            if closed_by == "stop":
                await _stop(other)
            elif closed_by == "recovery_after_the_stop":
                await _stop_and_leave_the_round(app, monkeypatch)
                await app.drain_background_interruptions(timeout_s=30)
                assert "foreground_child_wait" in (await _parent(store))["round"]
                recovered = await _recover(other)
                assert IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND in recovered.actions
            else:
                with monkeypatch.context() as patch:
                    reached = (
                        _hang_after(patch, PendingToolRoundRecovery, "_archive_stopped_child_round")
                        if closed_by == "recovery_after_the_archive"
                        else _hang(
                            patch,
                            SessionInterruptionCleanup,
                            "close_durable_pending_tool_round_after_interrupt",
                        )
                    )
                    stopping = asyncio.create_task(_stop(app))
                    await asyncio.wait_for(reached.wait(), 30)
                    await _abandon(stopping)
                recovered = await _recover(other)
                assert recovered.status is SessionStatus.INTERRUPTED
            stopped = await _parent(store)
            assert stopped["status"] is SessionStatus.INTERRUPTED
            assert stopped["round"] == set() and stopped["pending_actions"] == []
            assert stopped["held"] is None and "spawn" not in _results(stopped["transcript"])
            assert ("held message" in str(stopped["transcript"])) is (gate == "ordinary")
            [ended] = [e for e in stopped["events"] if e.type is EventType.INTERACTION_INTERRUPTED]
            assert ended.interaction_id == wait["parent_effect"]["interaction_id"]
            archived = (await store.load_checkpoint("parent"))["abandoned_unreplayable_tool_round"]
            calls = [call["tool_call_id"] for call in archived["tool_round"]["tool_calls"]]
            assert "spawn" in calls
            # As for any session with an environment, the first one takes over the released run.
            await _recover(app)
            assert await _parent(store) == stopped
            again = await _recover(app)
            assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("backend", _BACKENDS)
def test_recovery_finishes_a_stop_lost_after_it_forgot_the_chosen_outcome(
    stores, backend, gate, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider(
            [_first(gate), _calls(_CHILD_ASKS), _says("done"), _says("parent continued")]
        )
        app, other = (_parent_app(each, provider, gate=gate) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate=gate)
            await _answer_undelivered(app, wait, monkeypatch)
            child = await store.load(wait["child_session_id"])
            outcome = await store.summarize_outcome(child.id)
            await store.transform_checkpoint(
                "parent",
                lambda _session, checkpoint: {
                    **checkpoint,
                    "foreground_child_terminal": _selected(wait, child, outcome),
                },
            )
            reached = _hang_after(
                monkeypatch, _pending_tool_round_recovery, "drop_selected_child_terminal"
            )
            stopping = asyncio.create_task(_stop(app))
            await asyncio.wait_for(reached.wait(), 30)
            await _recover(other)
            recovered = await _parent(store)
            assert recovered["status"] is SessionStatus.INTERRUPTED and not recovered["round"]
            assert _results(recovered["transcript"])["spawn"].content == "done"
            await _abandon(stopping)
            assert await _parent(store) == recovered
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("later", ["finished", "waits"])
@pytest.mark.parametrize("point", ["before_delivery", "outcome_selected"])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_stop_takes_no_later_answer_of_a_subagent_resumed_on_its_own(
    stores, backend, point, later, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider(
            [
                _calls(_SPAWN),
                _calls(_CHILD_ASKS),
                _says("done"),
                _says("later answer") if later == "finished" else _calls(_ASK),
                _says("parent continued"),
            ]
        )
        app, other = (_parent_app(each, provider) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            child_id = wait["child_session_id"]
            await _answer_undelivered(app, wait, monkeypatch)
            child, outcome = await store.load(child_id), await store.summarize_outcome(child_id)

            if point == "outcome_selected":
                await store.transform_checkpoint(
                    "parent",
                    lambda _session, checkpoint: {
                        **checkpoint,
                        "foreground_child_terminal": _selected(wait, child, outcome),
                    },
                )
            await _resume_undelivered(app, child_id, monkeypatch)
            await _stop(other)
            stopped = await _parent(store)
            _assert_closed(stopped, gate="ordinary", child_session_id=child_id)
            assert "later answer" not in str(stopped["transcript"])
            assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_call_whose_wait_was_never_stored_takes_its_subagents_first_answer(
    stores, backend, resumed, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider(
            [_calls(_SPAWN), _calls(_CHILD_ASKS), _says("done"), _says("later answer")]
        )
        app = _parent_app(store, provider)
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            await _answer_undelivered(app, wait, monkeypatch)
            if resumed:
                await _resume_undelivered(app, wait["child_session_id"], monkeypatch)
            checkpoint = await store.load_checkpoint("parent")
            del checkpoint["foreground_child_wait"]
            calls = await stopped_child_calls(
                store,
                session=await store.load("parent"),
                checkpoint=checkpoint,
                pending_round=pending_action_evidence_round_from_checkpoint(checkpoint),
                registered_agent=app._agents["parent"],
            )
            assert calls["spawn"].finished is not resumed
            if resumed:
                child_id = calls["spawn"].result.structured["child_session_id"]
                assert calls["spawn"].result.is_error and child_id == wait["child_session_id"]
            else:
                assert calls["spawn"].result.content == "done"
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("meanwhile", ["waits", "stopped_again", "first_deleted"])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_the_first_subagent_is_answered_while_the_parent_waits_on_another(
    stores, backend, meanwhile
) -> None:
    async def scenario() -> None:
        store, _ = stores
        done = [_says("first done")] if meanwhile != "first_deleted" else []
        after = [_says("second done"), _says("parent continued")]
        provider = _Provider(
            # The provider uses the same call id again.
            [_calls(_SPAWN), _calls(_CHILD_ASKS), _calls(_SPAWN), _calls(_CHILD_ASKS)]
            + done
            + (after[::-1] if meanwhile == "stopped_again" else after)
        )
        app, other = (_parent_app(each, provider) for each in stores)
        try:
            first = await _wait_on_child(app, store, gate="ordinary")
            await _stop(app)
            await _resume(other)
            second = (await store.load_checkpoint("parent"))["foreground_child_wait"]
            assert second["child_session_id"] != first["child_session_id"]
            if meanwhile == "stopped_again":
                await _stop(app)
                results = _results((await _parent(store))["transcript"])
                assert results["spawn"].structured["child_session_id"] == second["child_session_id"]
            waiting = await _parent(store)
            if meanwhile == "first_deleted":
                await app.delete_session(first["child_session_id"], finished_only=False)
            else:
                await _answer(app, first["child_session_id"], first["child_action_id"])
                await app.recover_persisted_event_side_effects()
                child = await store.load(first["child_session_id"])
                assert child.status is SessionStatus.COMPLETED
            assert await _parent(store) == waiting
            if meanwhile == "stopped_again":
                assert (await _resume(other))[-1].type is EventType.SESSION_COMPLETED
                waiting = await _parent(store)
            await _answer(other, second["child_session_id"], second["child_action_id"])
            await other.recover_persisted_event_side_effects()
            child = await store.load(second["child_session_id"])
            assert child.status is SessionStatus.COMPLETED
            finished = await _parent(store)
            assert finished["status"] is SessionStatus.COMPLETED
            assert finished["round"] <= {"foreground_parent_continuation"}
            if meanwhile == "stopped_again":
                assert finished == waiting
            else:
                assert _results(finished["transcript"])["spawn"].content == "second done"
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", _BACKENDS)
def test_the_first_subagent_is_approved_while_the_parent_waits_on_another(stores, backend) -> None:
    async def scenario() -> None:
        store, _ = stores
        record = _calls(("record", "record", {"value": 1}))
        provider = _Provider(
            [
                *[_calls(_SPAWN), record, _calls(_SPAWN), record],
                *[_says("first done"), _says("second done"), _says("parent continued")],
            ]
        )
        tool = _RecordingTool()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="parent", model="test"), tools=[_subagent(app, "child")])
        app.register_agent(
            AgentSpec(name="child", model="test"),
            tools=[tool],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["record"]),
        )
        try:
            first = await _wait_on_child(app, store, gate="ordinary")
            assert first["child_action_kind"] == "tool_approval"
            await _stop(app)
            await _resume(app)
            second = (await store.load_checkpoint("parent"))["foreground_child_wait"]
            waiting = await _parent(store)
            for wait in (first, second):
                child_id = wait["child_session_id"]
                await _approve(app, await store.load_checkpoint(child_id), session_id=child_id)
                await app.recover_persisted_event_side_effects()
                assert (await store.load(child_id)).status is SessionStatus.COMPLETED
                if wait is first:
                    assert await _parent(store) == waiting
            assert (await store.load("parent")).status is SessionStatus.COMPLETED
            assert tool.values == [1, 1]
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("parent", ["stopped", "deleted"])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_subagent_lost_after_its_answer_recovers_without_its_parent(
    stores, backend, parent, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        provider = _Provider([_calls(_SPAWN), _calls(_CHILD_ASKS), _says("done")])
        app, other = (_parent_app(each, provider) for each in stores)
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            child_id = wait["child_session_id"]

            reached = asyncio.Event()

            async def lose(*_args, **_kwargs):
                reached.set()
                await asyncio.Event().wait()
                yield

            with monkeypatch.context() as patch:
                patch.setattr(type(app._session_engine), "continue_run", lose)
                answering = asyncio.create_task(_answer(app, child_id, wait["child_action_id"]))
                await asyncio.wait_for(reached.wait(), 30)
            await _stop(other)
            stopped = await _parent(store)
            _assert_closed(stopped, gate="ordinary", child_session_id=child_id)
            if parent == "deleted":
                await other.delete_session(
                    "parent", finished_only=False, child_policy=SessionClosureChildPolicy.DETACH
                )
            # The lost process no longer renews its lease.
            for group in list(app._session_control.execution_presence.groups.values()):
                group.task.cancel()
                await asyncio.gather(group.task, return_exceptions=True)
            for each in {id(each): each for each in stores}.values():
                monkeypatch.setattr(
                    each, "_ownership_clock", lambda: datetime.now(UTC) + timedelta(hours=2)
                )
            await other.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=child_id, inactive_for_seconds=0)
            )
            await other.recover_persisted_event_side_effects()
            assert (await store.load(child_id)).status is SessionStatus.COMPLETED
            if parent == "stopped":
                assert await _parent(store) == stopped
            await _abandon(answering)
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_subagent_left_by_a_stop_sleeps_whatever_its_parent_does_since(
    stores, backend, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _ = stores
        sleeps = _calls(("nap", "sleep_until", {"duration_seconds": 60}))
        provider = _Provider([_calls(_SPAWN), _calls(_CHILD_ASKS), _calls(_ASK), sleeps])
        app = CayuApp(session_store=store, task_store=InMemoryTaskStore(), enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="parent", model="test"),
            tools=[_subagent(app, "child"), UserInputTool()],
        )
        app.register_agent(
            AgentSpec(name="child", model="test"), tools=[UserInputTool(), SleepUntilTool()]
        )
        try:
            wait = await _wait_on_child(app, store, gate="ordinary")
            await _stop(app)
            await _resume(app)
            waiting = await _parent(store)
            assert waiting["round"] == {"pending_user_input"}

            async def owner(_app, session_id: str):
                # The parent's new run belongs to a task that was handed off.
                assert session_id == "parent"
                return SimpleNamespace(worker_id=None)

            monkeypatch.setattr(session_wakes, "owning_task", owner)
            await _answer(app, wait["child_session_id"], wait["child_action_id"])
            assert "pending_wake" in await store.load_checkpoint(wait["child_session_id"])
            assert await _parent(store) == waiting
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_live_wait_seals_its_parent_projection_before_resuming(stores, backend, gate):
    async def scenario():
        store, _ = stores
        provider = _Provider(
            [
                _first(gate),
                _calls(_CHILD_ASKS),
                _says("child finished"),
                _says("parent continued"),
                _says("next turn"),
            ]
        )
        app = _parent_app(store, provider, gate=gate)
        app.register_environment_factory(
            EnvironmentSpec(name="place", execution_profile_identity=_identity("place")),
            IdentityConfiguredEnvironmentFactory(_identity("place-factory")),
            default=True,
        )
        try:
            wait = await _wait_on_child(app, store, gate=gate)
            await _answer(app, wait["child_session_id"], wait["child_action_id"])
            parent = await _parent(store)
            assert parent["status"] is SessionStatus.COMPLETED
            assert parent["round"] <= {"foreground_parent_continuation"}
            assert not parent["pending_actions"] and parent["held"] is None
            assert "spawn" in _results(parent["transcript"])
            assert (await _resume(app))[-1].type is EventType.SESSION_COMPLETED
        finally:
            await app.aclose()

    asyncio.run(scenario())
