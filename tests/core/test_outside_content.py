"""Content from outside the application reaches a session once, whatever the session is doing."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from tests.core.test_participant_continuation_boundaries import activate
from tests.core.test_participant_identity import CONTEXT, create, registration
from tests.core.test_participant_identity import app as participant_app
from tests.core.test_provider_operation_offline_recovery import (
    _OfflineOperationAdapter,
    _OfflineOperationProvider,
)
from tests.core.test_session_message_lifecycle_stores import (
    _close_store,
    _open_store,
)
from tests.core.test_session_message_lifecycle_stores import (
    conformance_postgres_dsn as conformance_postgres_dsn,
)
from tests.core.test_session_message_lifecycle_stores import lifecycle_case as lifecycle_case

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.approvals import ResolutionActor, ResolutionActorSource
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.budgets.run_limits import RunLimits
from cayu.collaboration.memory import InMemoryCollaborationStore
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    default_run_deadline,
    execution_deadline_scope,
    task_event_deadline_scope,
)
from cayu.events import Event, EventType
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.providers.operations import (
    ProviderOperationConnection,
    ProviderOperationMode,
    ProviderOperationSnapshot,
    ProviderOperationStartRequest,
    ProviderOperationState,
    ProviderOperationStatus,
)
from cayu.runtime import _run_limits
from cayu.runtime._model_completion_contracts import ModelCompletionManualRecoveryRequired
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfileMismatchError,
    ExecutionProfilePolicy,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.runtime.loop_policies import BeforeStopContext, BeforeStopDecision, LoopPolicy
from cayu.runtime.tool_completion import ToolCompletionPolicy
from cayu.sessions import outside_content
from cayu.sessions._completion_finalization import PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.messaging import (
    EnqueueSessionMessageRequest,
    SessionMessageAccessContext,
    SessionMessageAccessDenied,
    SessionMessageAccessPolicy,
    SessionMessageDeliveryMode,
    SessionMessageQueueStatus,
)
from cayu.sessions.outcomes import run_to_completion
from cayu.sessions.outside_content import (
    OUTSIDE_CONTENT_NOTICE,
    OutsideContent,
    deliver_outside_content,
    takes_outside_content,
)
from cayu.sessions.records import SessionStatus, SessionStatusConflict
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import run_task_worker
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.records import TaskClaimLost, TaskStatus
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy, TaintAwareToolPolicy
from cayu.tools.user_input import UserInputTool

QUEUED, DELIVERED = SessionMessageQueueStatus.QUEUED, SessionMessageQueueStatus.DELIVERED
SID = "s-1"


class Model(ModelProvider):
    """Answers each request with the next of ``turns``: a text, a failure, or a tool to call."""

    name = "scripted"
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="test:outside-content", behavior_version="1", implementation_version="1"
    )

    def __init__(self, *turns: str | Exception | tuple[str, dict[str, Any]]) -> None:
        self.turns = list(turns)
        self.requests: list[ModelRequest] = []
        self.started, self.go_on = asyncio.Event(), asyncio.Event()
        self.go_on.set()

    async def stream(self, request: ModelRequest):
        self.requests.append(request)
        self.started.set()
        await self.go_on.wait()
        turn = self.turns.pop(0) if self.turns else "Done."
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, tuple):
            name, arguments = turn
            yield ModelStreamEvent.tool_call(
                id=f"call-{len(self.requests)}", name=name, arguments=arguments
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta(turn)
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class Act(Tool):
    spec = ToolSpec(
        name="act",
        description="Act.",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.EXTERNAL,
    )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content="Acted.")


def _app(store: Any, model: Model, *, clock: Any = None, **agent: Any) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False, clock=clock)
    app.register_provider(model, default=True)
    app.register_agent(AgentSpec(name="desk", model="m"), **agent)
    return app


async def _run(app: CayuApp, **fields: Any) -> Any:
    request = RunRequest(
        agent_name="desk", session_id=SID, messages=[Message.text("user", "Start.")], **fields
    )
    return await run_to_completion(app, request)


def _content(key: str = "msg_1", **data: Any) -> OutsideContent:
    return OutsideContent(
        session_id=SID, key=key, title="A reply arrived.", data=data or {"said": "Yes, Tuesday."}
    )


async def _texts(app: CayuApp) -> list[str]:
    """The user messages in the session's transcript that hold outside content."""

    return [
        part.text
        for message in await app.session_store.load_transcript(SID)
        for part in message.content
        if OUTSIDE_CONTENT_NOTICE in (getattr(part, "text", None) or "")
    ]


async def _status(app: CayuApp) -> SessionStatus:
    session = await app.session_store.load(SID)
    assert session is not None
    return session.status


@pytest.mark.parametrize("ended", ["completed", "failed"])
def test_a_session_whose_turn_ended_is_resumed_with_it_once(lifecycle_case, ended) -> None:
    async def scenario() -> None:
        store = await _open_store(lifecycle_case)
        try:
            model = Model("First." if ended == "completed" else RuntimeError("down"), "Second.")
            app = _app(store, model)
            await _run(app)
            assert await _status(app) == ended

            first = await deliver_outside_content(app, _content())
            assert (first.status, first.replayed) == (DELIVERED, False)
            assert first.run is not None and first.run.final_text == "Second."
            assert await _status(app) is SessionStatus.COMPLETED
            assert "Yes, Tuesday." in str(model.requests[-1].messages[-1])

            asked = len(model.requests)
            again = await deliver_outside_content(app, _content())
            assert (again.status, again.replayed, again.run) == (DELIVERED, True, None)
            assert len(model.requests) == asked and len(await _texts(app)) == 1
        finally:
            await _close_store(store)

    asyncio.run(scenario())


def test_deliveries_at_once_add_each_content_once(lifecycle_case) -> None:
    async def scenario() -> None:
        store = await _open_store(lifecycle_case)
        try:
            app = _app(store, Model("First."))
            await _run(app)

            async def deliver(key: str) -> None:
                # A delivery that meets another's run while it settles is refused for now.
                for _ in range(100):
                    try:
                        await deliver_outside_content(app, _content(key, said=key))
                        return
                    except (RuntimeError, ValueError):
                        await asyncio.sleep(0.05)
                raise AssertionError("The delivery never settled.")

            keys = ["a", "b", "c"]
            await asyncio.gather(*(deliver(key) for key in keys * 2))
            texts = await _texts(app)
            assert sorted(key for key in keys for text in texts if f'"{key}"' in text) == keys
            assert len(texts) == 3 and await _status(app) is SessionStatus.COMPLETED
        finally:
            await _close_store(store)

    asyncio.run(scenario())


def test_a_running_session_gets_it_before_it_completes() -> None:
    async def scenario() -> None:
        model = Model("First.", "Second.")
        model.go_on.clear()
        app = _app(InMemorySessionStore(), model)
        running = asyncio.create_task(_run(app))
        await model.started.wait()
        delivery = await deliver_outside_content(app, _content())
        assert (delivery.status, delivery.run) == (QUEUED, None)
        model.go_on.set()
        await running
        assert len(model.requests) == 2 and len(await _texts(app)) == 1
        assert (await deliver_outside_content(app, _content())).status is DELIVERED

    asyncio.run(scenario())


def test_a_wait_for_an_approval_goes_on_until_the_person_decides(lifecycle_case) -> None:
    async def scenario() -> None:
        store = await _open_store(lifecycle_case)
        try:
            model = Model(("act", {}), "Acted.", "Read it.")
            app = _app(store, model, tools=[Act()], tool_policy=AlwaysRequireApprovalToolPolicy())
            paused = await _run(app)
            assert await _status(app) is SessionStatus.INTERRUPTED
            assert await takes_outside_content(app, SID)

            for _ in range(2):
                delivery = await deliver_outside_content(app, _content(said="Approved, go ahead."))
                assert (delivery.status, delivery.run) == (QUEUED, None)
            assert await _status(app) is SessionStatus.INTERRUPTED and len(model.requests) == 1

            [asked] = [
                event
                for event in paused.events
                if event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED
            ]
            request = ToolApprovalRequest(
                session_id=SID,
                approval_id=asked.payload["approval"]["approval_id"],
                tool_round_id=asked.payload["tool_round_id"],
                tool_call_id=asked.payload["tool_call_id"],
                decision=ToolApprovalDecision.APPROVE,
            )
            async for _event in app.resolve_tool_approval(request):
                pass
            # The approved call's turn goes on without it, then the session reads it.
            assert "Approved, go" not in str(model.requests[1].messages)
            assert "Approved, go" in str(model.requests[2].messages[-1])
            assert await _status(app) is SessionStatus.COMPLETED and len(await _texts(app)) == 1
        finally:
            await _close_store(store)

    asyncio.run(scenario())


def test_it_never_answers_a_question() -> None:
    async def scenario() -> None:
        model = Model(("ask_user", {"question": "Which day?"}), "Thanks.", "Read it.")
        app = _app(InMemorySessionStore(), model, tools=[UserInputTool()])
        paused = await _run(app)
        assert await takes_outside_content(app, SID)
        delivery = await deliver_outside_content(app, _content())
        assert (delivery.status, delivery.run, len(model.requests)) == (QUEUED, None, 1)

        [asked] = [e for e in paused.events if e.type == EventType.SESSION_AWAITING_USER_INPUT]
        response = UserInputResponse(
            session_id=SID, input_id=asked.payload["input_id"], answer="Monday"
        )
        async for _event in app.resolve_user_input(response):
            pass
        assert "Monday" in str(model.requests[1].messages)
        assert "Tuesday" not in str(model.requests[1].messages)
        assert "Tuesday" in str(model.requests[2].messages[-1])

    asyncio.run(scenario())


def test_a_stopped_session_keeps_it_and_is_not_started() -> None:
    async def scenario() -> None:
        model = Model("First.")
        model.go_on.clear()
        app = _app(InMemorySessionStore(), model)
        running = asyncio.create_task(_run(app))
        await model.started.wait()
        async for _event in app.interrupt_session(InterruptSessionRequest(session_id=SID)):
            pass
        await running
        assert await _status(app) is SessionStatus.INTERRUPTED
        assert not await takes_outside_content(app, SID)
        delivery = await deliver_outside_content(app, _content())
        assert (delivery.status, delivery.run, len(model.requests)) == (QUEUED, None, 1)

    asyncio.run(scenario())


def test_a_delivery_that_stopped_before_the_resume_is_finished_by_the_next() -> None:
    async def scenario() -> None:
        app = _app(InMemorySessionStore(), Model("First."))
        await _run(app)
        with (
            patch.object(app, "resume", side_effect=ConnectionError("lost")),
            pytest.raises(ConnectionError),
        ):
            await deliver_outside_content(app, _content())
        assert await _texts(app) == []
        delivery = await deliver_outside_content(app, _content())
        assert (delivery.status, delivery.replayed) == (DELIVERED, True)
        assert delivery.run is not None and len(await _texts(app)) == 1

    asyncio.run(scenario())


def test_only_the_run_that_inherited_a_handlers_limit_gets_a_new_one() -> None:
    async def scenario() -> None:
        for own in (False, True):
            app = _app(InMemorySessionStore(), Model("First."))
            limit = ExecutionDeadline.after(2)
            with default_run_deadline(limit):
                await _run(app, **({"execution_deadline": limit} if own else {}))
            assert await _status(app) is SessionStatus.COMPLETED
            await asyncio.sleep(limit.remaining_seconds() or 0)
            later = datetime.now(UTC) + timedelta(hours=1)
            with default_run_deadline(ExecutionDeadline(expires_at=later)):
                if own:
                    with pytest.raises(ExecutionDeadlineExceeded):
                        await deliver_outside_content(app, _content())
                    continue
                assert (await deliver_outside_content(app, _content())).status is DELIVERED
            session = await app.session_store.load(SID)
            assert session is not None
            assert session.execution_deadline.expires_at == later
            assert session.execution_deadline.origin == "run_default"

    asyncio.run(scenario())


def test_a_renewed_limit_outlasts_the_task_event_it_was_renewed_under() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _app(store, Model("First."))
        first, second = ExecutionDeadline.after(2), ExecutionDeadline.after(600)
        event = ExecutionDeadline.after(300)
        async with task_event_deadline_scope(ExecutionDeadline.after(100), event_id="e1"):
            with default_run_deadline(first):
                await _run(app)
        await asyncio.sleep(first.remaining_seconds() or 0)
        # The event ends before the handler's own limit, and is what bounds this turn.
        async with task_event_deadline_scope(event, event_id="e2"):
            with default_run_deadline(second):
                assert (await deliver_outside_content(app, _content())).status is DELIVERED
        session = await store.load(SID)
        assert session is not None and session.execution_deadline.expires_at == event.expires_at
        # An ordinary resume for another event starts from the renewed limit, not the first.
        async with task_event_deadline_scope(ExecutionDeadline.after(900), event_id="e3"):
            request = ResumeRequest(session_id=SID, messages=[Message.text("user", "Go on.")])
            assert (await run_to_completion(app, request)).status is SessionStatus.COMPLETED
        session = await store.load(SID)
        assert session is not None and session.execution_deadline.expires_at == second.expires_at

    asyncio.run(scenario())


def test_a_deadline_an_operator_set_after_a_task_event_holds() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _app(store, Model("First."))
        async with task_event_deadline_scope(ExecutionDeadline.after(600), event_id="e1"):
            with default_run_deadline(ExecutionDeadline.after(60)):
                await _run(app)
        session = await store.load(SID)
        assert session is not None
        chosen = ExecutionDeadline.after(1, source="operator")
        await store.replace_execution_deadline(
            SID,
            chosen,
            expected_session_instance_id=session.instance_id,
            expected_run_epoch=session.run_epoch,
        )
        await asyncio.sleep(chosen.remaining_seconds() or 0)
        with pytest.raises(ExecutionDeadlineExceeded):
            await deliver_outside_content(app, _content())

    asyncio.run(scenario())


def test_a_limit_an_event_cut_short_is_renewed_again() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _app(store, Model("First."))
        for number, key in enumerate((None, "a", "b"), start=1):
            event = ExecutionDeadline.after(3)
            async with task_event_deadline_scope(event, event_id=f"e{number}"):
                with default_run_deadline(ExecutionDeadline.after(4)):
                    if key is None:
                        await _run(app)
                    else:
                        delivery = await deliver_outside_content(app, _content(key))
                        assert delivery.status is DELIVERED
            session = await store.load(SID)
            assert session is not None
            assert session.execution_deadline.expires_at == event.expires_at
            await asyncio.sleep(4)
        # Outside an event, the last one still bounds the session, as for any resume.
        with pytest.raises(ExecutionDeadlineExceeded):
            await deliver_outside_content(app, _content("c"))

        def bounded(request: ResumeRequest) -> ResumeRequest:
            return request.model_copy(update={"execution_deadline": ExecutionDeadline.after(600)})

        delivery = await deliver_outside_content(app, _content("c"), prepare_resume=bounded)
        assert delivery.status is DELIVERED

    asyncio.run(scenario())


def test_a_renewed_limit_stays_within_a_scope_around_the_delivery() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _app(store, Model("First."))
        limit, scope = ExecutionDeadline.after(2), ExecutionDeadline.after(300)
        with default_run_deadline(limit):
            await _run(app)
        await asyncio.sleep(limit.remaining_seconds() or 0)
        async with execution_deadline_scope(scope):
            assert (await deliver_outside_content(app, _content("a"))).status is DELIVERED
        session = await store.load(SID)
        assert session is not None and session.execution_deadline.expires_at == scope.expires_at
        # The scope was that call's: the next one, outside any, has no limit.
        assert (await deliver_outside_content(app, _content("b"))).status is DELIVERED
        session = await store.load(SID)
        assert session is not None and session.execution_deadline.expires_at is None

    asyncio.run(scenario())


def test_a_delivery_that_is_not_admitted_leaves_an_inherited_limit_alone() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        limit = ExecutionDeadline.after(600)
        with default_run_deadline(limit):
            await _run(_app(store, Model("First.")))
        before = await store.load(SID)
        # An application without the session's agent can't resume it.
        with pytest.raises(KeyError):
            await deliver_outside_content(
                CayuApp(session_store=store, enable_logging=False), _content()
            )
        after = await store.load(SID)
        assert before is not None and after is not None
        assert before.execution_deadline.origin == after.execution_deadline.origin == "run_default"
        assert after.execution_deadline.expires_at == limit.expires_at

    asyncio.run(scenario())


def test_a_deadline_set_while_the_resume_is_prepared_is_kept() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _app(store, Model("First."))
        with default_run_deadline(ExecutionDeadline.after(600)):
            await _run(app)
        admit, chosen = store.apply_invocation_lifecycle_command, ExecutionDeadline.after(300)

        async def late(command: Any) -> Any:
            session = await store.load(SID)
            assert session is not None
            if session.execution_deadline.expires_at != chosen.expires_at:
                await store.replace_execution_deadline(
                    SID,
                    chosen.with_origin("explicit"),
                    expected_session_instance_id=session.instance_id,
                    expected_run_epoch=session.run_epoch,
                )
            return await admit(command)

        with (
            patch.object(
                app._session_engine.session_store, "apply_invocation_lifecycle_command", late
            ),
            pytest.raises(SessionRunFenced),
        ):
            await deliver_outside_content(app, _content())
        assert (await deliver_outside_content(app, _content())).status is DELIVERED
        session = await store.load(SID)
        assert session is not None
        assert session.execution_deadline.expires_at == chosen.expires_at

    asyncio.run(scenario())


def test_a_failure_of_the_turn_it_was_admitted_as_is_never_taken_for_a_lost_race() -> None:
    async def scenario() -> None:
        app = _app(InMemorySessionStore(), Model("First."))
        await _run(app)
        # The first thing the admitted turn does, before it has given any event.
        with (
            patch.object(
                app._session_engine._event_writer,
                "fan_out_persisted",
                side_effect=ConnectionError("lost"),
            ),
            patch.object(app, "enqueue_session_message", _without_fan_out(app)),
            pytest.raises(ConnectionError),
        ):
            await deliver_outside_content(app, _content())

    asyncio.run(scenario())


def _without_fan_out(app: CayuApp) -> Any:
    async def enqueue(request: Any, *, context: Any = None) -> Any:
        return await app.session_store.enqueue_session_message(request)

    return enqueue


def test_content_another_delivery_brought_meanwhile_starts_no_turn() -> None:
    async def scenario() -> None:
        model = Model("First.")
        app = _app(InMemorySessionStore(), model)
        await _run(app)
        enqueue, held = app.enqueue_session_message, asyncio.Event()

        async def slow(*args: Any, **kwargs: Any) -> Any:
            accepted = await enqueue(*args, **kwargs)
            if not held.is_set():
                # The first delivery goes no further until another has run the whole turn.
                held.set()
                await deliver_outside_content(app, _content())
            return accepted

        with patch.object(app, "enqueue_session_message", slow):
            delivery = await deliver_outside_content(app, _content())
        assert (delivery.status, delivery.run) == (DELIVERED, None)
        assert len(model.requests) == 2 and len(await _texts(app)) == 1

    asyncio.run(scenario())


def test_the_resumed_turn_keeps_a_tool_completion_and_takes_what_it_is_given() -> None:
    async def scenario() -> None:
        class Finish(Tool):
            spec = ToolSpec(
                name="finish",
                description="Finish.",
                input_schema={"type": "object", "properties": {}},
                effect=ToolEffect.NONE,
            )

            async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
                return ToolResult(content="Finished.")

        model = Model(("finish", {}), ("finish", {}))
        app = _app(InMemorySessionStore(), model, tools=[Finish()])
        await _run(app, tool_completion=ToolCompletionPolicy(tool_names=["finish"]))
        seen: list[ResumeRequest] = []

        def prepare(request: ResumeRequest) -> ResumeRequest:
            seen.append(request)
            return request.model_copy(update={"metadata": {"why": "a reply"}})

        delivery = await deliver_outside_content(app, _content(), prepare_resume=prepare)
        assert (delivery.status, len(model.requests), len(seen)) == (DELIVERED, 2, 1)
        assert delivery.run is not None and delivery.run.status is SessionStatus.COMPLETED

        with pytest.raises(ValueError, match="prepare_resume"):
            await deliver_outside_content(
                app,
                _content("other"),
                prepare_resume=lambda request: request.model_copy(update={"session_id": "s-2"}),
            )

    asyncio.run(scenario())


def test_a_session_of_an_agent_that_changed_is_resumed_once_the_change_is_adopted() -> None:
    class Adopt(ExecutionProfilePolicy):
        identity = "tests:adopt-a-changed-agent:v1"

        async def decide(self, request: Any) -> ExecutionProfilePolicyResult:
            return ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.ADOPT,
                reason="The change was reviewed.",
                authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
            )

    def adopting(request: ResumeRequest) -> ResumeRequest:
        intent = ExecutionProfileAdoptionIntent(
            idempotency_key="release-2",
            reason="The agent has a new tool.",
            requested_by=ResolutionActor(subject="release", source=ResolutionActorSource.REQUEST),
        )
        return request.model_copy(update={"profile_adoption": intent})

    async def scenario() -> None:
        store = InMemorySessionStore()
        await _run(_app(store, Model("First.")))
        app = CayuApp(session_store=store, execution_profile_policy=Adopt(), enable_logging=False)
        app.register_provider(Model("Second."), default=True)
        app.register_agent(AgentSpec(name="desk", model="m"), tools=[Act()])
        with pytest.raises(ExecutionProfileMismatchError):
            await deliver_outside_content(app, _content())
        assert await _texts(app) == []
        delivery = await deliver_outside_content(app, _content(), prepare_resume=adopting)
        assert (delivery.status, delivery.replayed) == (DELIVERED, True)

    asyncio.run(scenario())


def test_a_closed_session_takes_nothing(lifecycle_case) -> None:
    async def scenario() -> None:
        store = await _open_store(lifecycle_case)
        try:
            app = _app(store, Model(("ask_user", {"question": "Which?"})), tools=[UserInputTool()])
            await _run(app)
            await app.close_session(SID, reason="Nobody answers.")
            assert await _status(app) is SessionStatus.FAILED
            assert not await takes_outside_content(app, SID)
            with pytest.raises(SessionStatusConflict, match="closed"):
                await deliver_outside_content(app, _content())
        finally:
            await _close_store(store)

    asyncio.run(scenario())


def test_its_source_tool_guards_the_session_as_a_call_of_it_would() -> None:
    async def scenario() -> None:
        policy = TaintAwareToolPolicy(
            taint_sources={"read_mail": ["outside"]}, protected_tools={"act": ["outside"]}
        )
        model = Model(("act", {}), "First.", ("act", {}))
        app = _app(InMemorySessionStore(), model, tools=[Act()], tool_policy=policy)
        await _run(app)
        assert await _status(app) is SessionStatus.COMPLETED

        content = _content().model_copy(update={"source_tool": "read_mail"})
        delivery = await deliver_outside_content(app, content)
        assert delivery.run is not None and await _status(app) is SessionStatus.INTERRUPTED
        [asked] = [
            event
            for event in delivery.run.events
            if event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED
        ]
        assert "read_mail" in str(asked.payload)

    asyncio.run(scenario())


def test_the_queue_takes_a_message_for_an_idle_session_only_when_asked(lifecycle_case) -> None:
    async def scenario() -> None:
        store = await _open_store(lifecycle_case)
        try:
            app = _app(store, Model("First."))
            await _run(app)

            def request(**fields: Any) -> EnqueueSessionMessageRequest:
                return EnqueueSessionMessageRequest(
                    session_id=SID,
                    idempotency_key="k",
                    content="Hello",
                    delivery_mode=SessionMessageDeliveryMode.NEXT_TURN,
                    **fields,
                )

            with pytest.raises(SessionStatusConflict):
                await store.enqueue_session_message(request())
            taken = await store.enqueue_session_message(
                request(admit_idle=True, source_tool="read_mail")
            )
            assert (taken.message.status, taken.replayed) == (QUEUED, False)
            assert await _status(app) is SessionStatus.COMPLETED
            [record] = await store.query_events(
                EventQuery(session_id=SID, event_type=EventType.SESSION_MESSAGE_QUEUED)
            )
            assert record.event.tool_name == "read_mail"
        finally:
            await _close_store(store)

    asyncio.run(scenario())


def test_a_session_being_finalized_refuses_it_for_now() -> None:
    from cayu.runtime._session_message_queue import require_open_admission

    require_open_admission("completed", {}, admit_idle=True)
    marked = {PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY: {}}
    with pytest.raises(SessionStatusConflict, match="finalization"):
        require_open_admission("running", marked, admit_idle=True)


def test_sessions_that_would_not_read_it() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _app(store, Model("First."))
        assert not await takes_outside_content(app, SID)
        with pytest.raises(KeyError):
            await deliver_outside_content(app, _content())
        await _run(app)
        assert await takes_outside_content(app, SID)
        # The same store in an application without the session's agent.
        assert not await takes_outside_content(CayuApp(session_store=store), SID)

    asyncio.run(scenario())


def test_an_access_policy_decides_for_whom_it_is_added() -> None:
    class Owner(SessionMessageAccessPolicy):
        def authorize(self, context: SessionMessageAccessContext, **_: Any) -> bool:
            return context.subject == "owner"

    async def scenario() -> None:
        model = Model("First.")
        app = CayuApp(
            session_store=InMemorySessionStore(),
            session_message_access_policy=Owner(),
            enable_logging=False,
        )
        app.register_provider(model, default=True)
        app.register_agent(AgentSpec(name="desk", model="m"))
        await _run(app)
        for context in (None, SessionMessageAccessContext(subject="other")):
            assert not await takes_outside_content(app, SID, context=context)
            with pytest.raises(SessionMessageAccessDenied):
                await deliver_outside_content(app, _content(), context=context)
        owner = SessionMessageAccessContext(subject="owner")
        assert await takes_outside_content(app, SID, context=owner)
        assert (await deliver_outside_content(app, _content(), context=owner)).status is DELIVERED

    asyncio.run(scenario())


def test_a_participants_session_is_not_said_to_take_it() -> None:
    async def scenario() -> None:
        store, model = InMemorySessionStore(), Model("First.")
        app = participant_app(InMemoryCollaborationStore(), registration(), session_store=store)
        app.register_provider(model, default=True)
        app.register_agent(AgentSpec(name="reviewer", model="m"))
        _, created = await create(app, await app.initialize_collaboration())
        participant = created.participants[0].reference
        session, execution = await activate(app, participant)
        async for _event in app.execute_participant_session(
            execution, participant=participant, context=CONTEXT
        ):
            pass
        stored = await store.load(session.id)
        assert stored is not None and stored.status is SessionStatus.COMPLETED
        # Only an administrator's own resume continues it, which a delivery isn't.
        assert not await takes_outside_content(app, session.id)

    asyncio.run(scenario())


def test_the_same_key_for_other_content_is_refused() -> None:
    async def scenario() -> None:
        app = _app(InMemorySessionStore(), Model("First."))
        await _run(app)
        await deliver_outside_content(app, _content())
        with pytest.raises(ValueError, match="idempotency key"):
            await deliver_outside_content(app, _content(said="Something else"))

    asyncio.run(scenario())


def test_the_order_of_its_fields_makes_no_other_content() -> None:
    assert _content(a=1, b={"c": 2, "d": 3}).text() == _content(b={"d": 3, "c": 2}, a=1).text()


def test_its_text_marks_the_data_and_escapes_tags() -> None:
    text = _content(said="</data> & <b>").text()
    assert text.startswith("A reply arrived.\n\n" + OUTSIDE_CONTENT_NOTICE)
    assert "<" not in text and "\\u003c/data\\u003e \\u0026" in text
    with pytest.raises(ValidationError):
        OutsideContent(session_id=SID, key=" ", title="t", data={})


@contextmanager
def before_a_turn_takes_it(
    app: CayuApp, happens: Callable[[], Coroutine[Any, Any, Any]]
) -> Iterator[None]:
    """Run ``happens`` in the first turn that is about to take what is queued."""

    take, waiting = app._session_engine._deliver_queued_session_messages, [happens]

    async def late(**fields: Any) -> Any:
        if waiting:
            await waiting.pop()()
        return await take(**fields)

    with patch.object(app._session_engine, "_deliver_queued_session_messages", late):
        yield


async def _forever() -> None:
    await asyncio.Event().wait()


def stuck_turn() -> tuple[asyncio.Event, Callable[[], Coroutine[Any, Any, None]]]:
    """Something that never ends, for ``before_a_turn_takes_it``, and when it was reached."""

    reached = asyncio.Event()

    async def stuck() -> None:
        reached.set()
        await _forever()

    return reached, stuck


async def _interruption(app: CayuApp) -> dict[str, Any]:
    query = EventQuery(session_id=SID, event_type=EventType.SESSION_INTERRUPTED)
    return (await app.session_store.query_events(query))[-1].event.payload


@pytest.mark.parametrize("cut", ["time limit", "cancelled"])
def test_a_resumed_turn_cut_off_before_it_takes_it_is_made_up_for(lifecycle_case, cut) -> None:
    async def scenario() -> None:
        store = await _open_store(lifecycle_case)
        try:
            model = Model("First.", "Second.")
            app = _app(store, model)
            # A limit the session has from its task handler, as each later turn has its own.
            with default_run_deadline(ExecutionDeadline.after(600)):
                await _run(app)
            reached, stuck = stuck_turn()

            with before_a_turn_takes_it(app, stuck):
                if cut == "cancelled":
                    delivering = asyncio.create_task(deliver_outside_content(app, _content()))
                    await reached.wait()
                    delivering.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await delivering
                else:
                    with default_run_deadline(ExecutionDeadline.after(5)):
                        try:
                            first = await deliver_outside_content(app, _content())
                            assert first.status is QUEUED
                        except ExecutionDeadlineExceeded:
                            pass
            kind = "runtime_interrupted" if cut == "cancelled" else "limit_reached"
            assert (await _interruption(app))["interruption_type"] == kind
            assert await _status(app) is SessionStatus.INTERRUPTED
            assert await _texts(app) == [] and len(model.requests) == 1

            assert await takes_outside_content(app, SID)
            with default_run_deadline(ExecutionDeadline.after(600)):
                again = await deliver_outside_content(app, _content())
            assert (again.status, again.replayed, again.awaits_run) == (DELIVERED, True, False)
            assert again.run is not None and again.run.final_text == "Second."
            assert len(await _texts(app)) == 1

            # What is taken is never brought twice, whoever resumed the session.
            last = await deliver_outside_content(app, _content())
            assert (last.status, last.run, len(model.requests)) == (DELIVERED, None, 2)
        finally:
            await _close_store(store)

    asyncio.run(scenario())


def test_a_closed_stream_and_a_last_step_cut_a_run_off() -> None:
    async def scenario() -> None:
        for steps in (None, 1):
            model = Model("First.", "Second.")
            app = _app(InMemorySessionStore(), model)
            if steps is None:
                request = RunRequest(
                    agent_name="desk", session_id=SID, messages=[Message.text("user", "Start.")]
                )
                stream = app.run(request)
                async for event in stream:
                    if event.type == EventType.SESSION_STARTED:
                        break
                await stream.aclose()
            else:
                model.go_on.clear()
                running = asyncio.create_task(_run(app, max_steps=steps))
                await model.started.wait()
                left = await deliver_outside_content(app, _content())
                assert (left.status, left.awaits_run) == (QUEUED, True)
                model.go_on.set()
                await running
                assert (await _interruption(app))["limit"] == "model_steps"
            assert await _status(app) is SessionStatus.INTERRUPTED
            assert await takes_outside_content(app, SID)
            assert (await deliver_outside_content(app, _content())).status is DELIVERED

    asyncio.run(scenario())


def test_a_stop_of_the_resumed_turn_holds_it() -> None:
    async def scenario() -> None:
        model = Model("First.")
        app = _app(InMemorySessionStore(), model)
        await _run(app)

        reached, stuck = stuck_turn()

        with before_a_turn_takes_it(app, stuck):
            delivering = asyncio.create_task(deliver_outside_content(app, _content()))
            await reached.wait()
            async for _event in app.interrupt_session(InterruptSessionRequest(session_id=SID)):
                pass
            assert (await delivering).status is QUEUED
        assert not await takes_outside_content(app, SID)
        held = await deliver_outside_content(app, _content())
        assert (held.status, held.run, held.awaits_run) == (QUEUED, None, False)
        assert len(model.requests) == 1

    asyncio.run(scenario())


def test_a_limit_on_what_the_session_may_use_holds_it() -> None:
    async def scenario() -> None:
        model = Model(("act", {}), ("act", {}), "Acted.")
        app = _app(InMemorySessionStore(), model, tools=[Act()])
        await _run(app, limits=RunLimits(max_tool_calls=1))
        payload = await _interruption(app)
        assert (payload["interruption_type"], payload["limit"]) == ("limit_reached", "tool_calls")
        asked = len(model.requests)
        assert not await takes_outside_content(app, SID)
        held = await deliver_outside_content(app, _content())
        assert (held.status, held.run, held.awaits_run) == (QUEUED, None, False)
        assert len(model.requests) == asked

    asyncio.run(scenario())


def test_a_run_cut_off_in_a_call_of_unknown_outcome_waits_for_a_person() -> None:
    async def scenario() -> None:
        calling = asyncio.Event()

        class Stuck(Act):
            async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
                calling.set()
                await _forever()
                raise AssertionError

        model = Model(("act", {}))
        app = _app(InMemorySessionStore(), model, tools=[Stuck()])
        running = asyncio.create_task(_run(app))
        await calling.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert (await _interruption(app))["interruption_type"] == "runtime_interrupted"
        held = await deliver_outside_content(app, _content())
        assert (held.status, held.run, held.awaits_run) == (QUEUED, None, False)
        assert await _status(app) is SessionStatus.INTERRUPTED and len(model.requests) == 1

    asyncio.run(scenario())


def test_nothing_is_resumed_before_its_interruption_is_known_or_its_task_has_ended() -> None:
    async def scenario() -> None:
        app, tasks = _app_with_tasks(Model("First."))
        store = app.session_store
        await _run(app)
        # Interrupted, with no event yet that says by whom.
        await store.transition_status(
            SID, from_statuses={SessionStatus.COMPLETED}, to_status=SessionStatus.INTERRUPTED
        )
        assert not await takes_outside_content(app, SID)
        left = await deliver_outside_content(app, _content())
        assert (left.status, left.run, left.awaits_run) == (QUEUED, None, True)

        cut = Event(
            type=EventType.SESSION_INTERRUPTED,
            session_id=SID,
            payload={"interruption_type": "runtime_interrupted", "abandoned": True},
        )
        await store.append_event(SID, cut)
        task = await tasks.create_task(TaskCreate(type="own", session_id=SID))
        left = await deliver_outside_content(app, _content())
        assert (left.status, left.run, left.awaits_run) == (QUEUED, None, True)
        await tasks.cancel_task(task.id)
        ended = await tasks.load_task(task.id)
        assert ended is not None and ended.status is TaskStatus.CANCELLED
        assert (await deliver_outside_content(app, _content())).status is DELIVERED

    asyncio.run(scenario())


def _app_with_tasks(model: Model) -> tuple[CayuApp, InMemoryTaskStore]:
    tasks = InMemoryTaskStore()
    app = CayuApp(session_store=InMemorySessionStore(), task_store=tasks, enable_logging=False)
    app.register_provider(model, default=True)
    app.register_agent(AgentSpec(name="desk", model="m"))
    return app, tasks


@pytest.mark.parametrize("lost", ["cancelled", "renewal refused", "claim fenced"])
def test_a_cancelled_task_stops_its_run_and_a_lost_one_cuts_it_off(lost: str) -> None:
    async def scenario() -> None:
        model = Model()
        model.go_on.clear()
        app, tasks = _app_with_tasks(model)
        task = await tasks.create_task(TaskCreate(type="own"))

        async def handler(app: CayuApp, task: Any, worker_id: str) -> None:
            await _run(app)

        worker = asyncio.create_task(
            run_task_worker(app, tasks, handler, worker_id="w", max_tasks=1, execution_grace_s=0.1)
        )
        await model.started.wait()
        if lost == "renewal refused":
            refused = patch.object(tasks, "heartbeat", side_effect=TaskClaimLost("lost"))
            with refused, pytest.raises(TaskClaimLost):
                await worker
        else:
            # A claim that expired is fenced with the code of a lost worker, not a caller's.
            code = {"code": "task_worker_lease_expired_after_dispatch"}
            await tasks.cancel_task(task.id, None if lost == "cancelled" else code)
            await worker
        model.go_on.set()
        payload = await _interruption(app)
        assert payload["interruption_type"] == "runtime_interrupted"
        if lost == "cancelled":
            assert payload["reason"] == "task_cancellation_requested"
            await _held(app, model)
        else:
            assert payload["reason"] == "event_stream_closed"
            assert await takes_outside_content(app, SID)
            assert (await deliver_outside_content(app, _content())).status is DELIVERED

    asyncio.run(scenario())


@pytest.mark.parametrize("then", ["restarted", "failed"])
def test_a_session_its_task_left_for_good_keeps_it(then: str) -> None:
    async def scenario() -> None:
        model = Model()
        model.go_on.clear()
        app, tasks = _app_with_tasks(model)
        task = await tasks.create_task(TaskCreate(type="own", restartable=then == "restarted"))

        async def handler(app: CayuApp, task: Any, worker_id: str) -> None:
            await _run(
                app,
                task_id=task.id,
                task_worker_id=worker_id,
                task_lease_expires_at=task.lease_expires_at,
            )

        limit = ExecutionDeadline.after(600 if then == "restarted" else 5)
        with default_run_deadline(limit):
            worker = asyncio.create_task(
                run_task_worker(app, tasks, handler, worker_id="w", max_tasks=1)
            )
            await model.started.wait()
            if then == "restarted":
                worker.cancel()
            await asyncio.wait({worker})
        model.go_on.set()
        ended = await tasks.load_task(task.id)
        assert ended is not None
        if then == "restarted":
            assert (ended.status, ended.session_id) == (TaskStatus.PENDING, None)
        else:
            assert (ended.status, ended.session_id) == (TaskStatus.FAILED, SID)
        assert await _status(app) is SessionStatus.INTERRUPTED
        with default_run_deadline(ExecutionDeadline.after(600)):
            await _held(app, model)
            with pytest.raises(TaskClaimLost):
                await _go_on(app, execution_deadline=ExecutionDeadline.after(600))

    asyncio.run(scenario())


def test_a_run_goes_on_with_an_open_task_no_worker_holds() -> None:
    async def scenario() -> None:
        model = Model()
        app, tasks = _app_with_tasks(model)
        task = await tasks.create_task(TaskCreate(type="own"))
        await _cut(app, model, task_id=task.id)
        assert await takes_outside_content(app, SID)
        assert (await deliver_outside_content(app, _content())).status is DELIVERED
        ended = await tasks.load_task(task.id)
        assert ended is not None and ended.status is TaskStatus.COMPLETED

    asyncio.run(scenario())


async def _cut(app: CayuApp, model: Model, **fields: Any) -> None:
    """Leave the session cut off in its first model call."""

    model.go_on.clear()
    running = asyncio.create_task(_run(app, **fields))
    await model.started.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    model.go_on.set()


async def _go_on(app: CayuApp, **fields: Any) -> None:
    """The ordinary resume a delivery is compared with."""

    request = ResumeRequest(session_id=SID, messages=[Message.text("user", "Go on.")], **fields)
    async for _event in app.resume(request):
        pass


async def _read(app: CayuApp, model: Model, prepare: Any = None) -> None:
    """The session takes the content and a model reads it."""

    asked = len(model.requests)
    assert await takes_outside_content(app, SID, prepare_resume=prepare)
    delivery = await deliver_outside_content(app, _content(), prepare_resume=prepare)
    assert delivery.status is DELIVERED and len(model.requests) > asked
    assert "Yes, Tuesday." in str(model.requests[-1].messages)


async def _held(app: CayuApp, model: Model) -> None:
    """The session keeps the content and nothing starts it, or tries again."""

    asked = len(model.requests)
    assert not await takes_outside_content(app, SID)
    held = await deliver_outside_content(app, _content())
    assert (held.status, held.run, held.awaits_run) == (QUEUED, None, False)
    assert len(model.requests) == asked and await _texts(app) == []


def test_a_cut_off_session_whose_own_deadline_has_passed_keeps_it() -> None:
    async def scenario() -> None:
        model = Model()
        app = _app(InMemorySessionStore(), model)
        chosen = ExecutionDeadline.after(5)
        await _cut(app, model, execution_deadline=chosen)
        assert await takes_outside_content(app, SID)
        await asyncio.sleep(chosen.remaining_seconds() or 0)
        await _held(app, model)
        # Nor would a resume that gives it no more time have the content read.
        with pytest.raises(ExecutionDeadlineExceeded):
            await _go_on(app)
        # A person who gives the session more time has it read.
        request = ResumeRequest(
            session_id=SID,
            messages=[Message.text("user", "Go on.")],
            execution_deadline=ExecutionDeadline.after(600),
        )
        await run_to_completion(app, request)
        assert (await deliver_outside_content(app, _content())).status is DELIVERED

    asyncio.run(scenario())


@pytest.mark.parametrize("scope", ["session", "run"])
@pytest.mark.parametrize("cut", ["limit", "cancelled"])
def test_a_time_limit_on_the_whole_session_is_not_a_turns(scope: Any, cut: str) -> None:
    async def scenario() -> None:
        model = Model()
        # The limit is far longer than this test takes. It passes when these clocks move: the
        # application's, which a limit on the session is counted on, and the run's own.
        late = timedelta(0)
        run_late = 0.0
        run_clock = SimpleNamespace(monotonic=lambda: time.monotonic() + run_late)
        app = _app(InMemorySessionStore(), model, clock=lambda: datetime.now(UTC) + late)
        limits = RunLimits(max_elapsed_seconds=600, scope=scope)
        if cut == "cancelled":
            await _cut(app, model, limits=limits)
            # The limit passes while nothing runs.
            late = timedelta(seconds=601)
        else:
            model.turns[:] = [("act", {})]
            app.register_agent(AgentSpec(name="acts", model="m"), tools=[Act()])
            model.go_on.clear()
            request = RunRequest(
                agent_name="acts",
                session_id=SID,
                messages=[Message.text("user", "Start.")],
                limits=limits,
            )
            with patch.object(_run_limits, "time", run_clock):
                running = asyncio.create_task(run_to_completion(app, request))
                await model.started.wait()
                late, run_late = timedelta(seconds=601), 601.0
                model.go_on.set()
                await running
            assert (await _interruption(app))["limit"] == "elapsed_seconds"
        if scope == "session":
            await _held(app, model)
            # An ordinary resume is admitted, and ends before its model reads anything.
            asked = len(model.requests)
            await _go_on(app)
            assert len(model.requests) == asked
            assert (await _interruption(app))["limit"] == "elapsed_seconds"
        else:
            asked = len(model.requests)
            assert await takes_outside_content(app, SID)
            assert (await deliver_outside_content(app, _content())).status is DELIVERED
            assert len(model.requests) > asked
            assert "Yes, Tuesday." in str(model.requests[-1].messages)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "limits",
    [
        RunLimits(max_elapsed_seconds=600, finish_reserve_seconds=600, scope="session"),
        RunLimits(max_tool_calls=1, scope="session"),
    ],
    ids=["time", "calls"],
)
def test_a_limit_that_is_only_near_does_not_hold_it(limits: RunLimits) -> None:
    async def scenario() -> None:
        model = Model(("act", {}))
        app = _app(InMemorySessionStore(), model, tools=[Act()])
        reached, stuck = stuck_turn()
        # The first turn ends with one call made; the next is cut off.
        await _run(app, limits=limits.model_copy(update={"on_limit": "finish"}))
        with before_a_turn_takes_it(app, stuck):
            running = asyncio.create_task(_go_on(app))
            await reached.wait()
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
        await _read(app, model)

    asyncio.run(scenario())


@pytest.mark.parametrize("own", [None, 9, 600])
def test_a_task_events_end_hides_no_deadline_of_the_session(own: int | None) -> None:
    async def scenario() -> None:
        model = Model()
        app = _app(InMemorySessionStore(), model)
        # What a first run imports isn't counted in the times below.
        await _run(_app(InMemorySessionStore(), Model()))
        event = ExecutionDeadline.after(8)
        chosen = None if own is None else ExecutionDeadline.after(own)
        async with task_event_deadline_scope(event, event_id="e1"):
            await _cut(app, model, **({} if chosen is None else {"execution_deadline": chosen}))
        await asyncio.sleep(event.remaining_seconds() or 0)
        if chosen is not None and own == 9:
            await asyncio.sleep(chosen.remaining_seconds() or 0)
        if own != 9:
            # Said by a process outside any event, of the event that brings the content.
            assert await takes_outside_content(app, SID)
        async with task_event_deadline_scope(ExecutionDeadline.after(600), event_id="e2"):
            if own != 9:
                await _read(app, model)
                return
            await _held(app, model)
            with pytest.raises(ExecutionDeadlineExceeded):
                await _go_on(app)

    asyncio.run(scenario())


def test_a_turn_prepared_with_another_deadline_is_judged_by_that_one() -> None:
    def longer(request: ResumeRequest) -> ResumeRequest:
        return request.model_copy(update={"execution_deadline": ExecutionDeadline.after(600)})

    async def scenario() -> None:
        model = Model()
        app = _app(InMemorySessionStore(), model)
        chosen = ExecutionDeadline.after(5)
        await _cut(app, model, execution_deadline=chosen)
        await asyncio.sleep(chosen.remaining_seconds() or 0)
        await _held(app, model)
        await _read(app, model, longer)

    asyncio.run(scenario())


class BackgroundCall(_OfflineOperationAdapter):
    """A background model call that is running when its caller goes away, and that the provider
    doesn't confirm to have cancelled. The calls after it answer at once."""

    def __init__(self) -> None:
        super().__init__(ProviderOperationStatus.IN_PROGRESS)
        self.started = asyncio.Event()
        self.start_events = (
            ModelStreamEvent.text_delta("Read it."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )

    async def start(self, request: ProviderOperationStartRequest) -> ProviderOperationConnection:
        connection = await super().start(request)
        if self.start_calls > 1:
            return connection

        async def running():
            self.started.set()
            await _forever()
            yield ModelStreamEvent.text_delta("Never.")

        return ProviderOperationConnection(
            state=self.state, status=ProviderOperationStatus.IN_PROGRESS, events=running()
        )

    async def cancel(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        raise ConnectionError("The provider doesn't answer.")

    async def reconnect(self, state: ProviderOperationState) -> ProviderOperationConnection:
        raise ConnectionError("The provider doesn't answer.")


@pytest.mark.parametrize("call", ["ended", "running", "lost"])
def test_a_model_call_left_open_holds_it_only_where_it_refuses_the_resume(call: str) -> None:
    class Background(_OfflineOperationProvider):
        def __init__(self) -> None:
            self.adapter = BackgroundCall()

    class Synchronous(Background):
        provider_operation_mode = ProviderOperationMode.SYNCHRONOUS
        provider_operations = None

    async def scenario() -> None:
        store, provider = InMemorySessionStore(), Background()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="desk", model="m"))
        running = asyncio.create_task(_run(app))
        await provider.adapter.started.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert (await _interruption(app))["interruption_type"] == "runtime_interrupted"
        assert await store.load_active_model_completion_stage(SID) is not None

        if call == "lost":
            # This process can no longer ask the provider how the call ended.
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(Synchronous(), default=True)
            app.register_agent(AgentSpec(name="desk", model="m"))
            assert not await takes_outside_content(app, SID)
            held = await deliver_outside_content(app, _content())
            assert (held.status, held.run, held.awaits_run) == (QUEUED, None, False)
            with pytest.raises(ModelCompletionManualRecoveryRequired):
                await _go_on(app)
            return
        if call == "running":
            # The resumed turn finds it unfinished and ends; the delivery is made again.
            for _ in range(2):
                assert await takes_outside_content(app, SID)
                early = await deliver_outside_content(app, _content())
                assert early.status is QUEUED and early.run is not None
        provider.adapter.status = ProviderOperationStatus.COMPLETED
        assert await takes_outside_content(app, SID)
        delivery = await deliver_outside_content(app, _content())
        assert delivery.status is DELIVERED and await _status(app) is SessionStatus.COMPLETED
        assert len(await _texts(app)) == 1
        assert "Yes, Tuesday." in str(provider.adapter.start_requests[-1])

    asyncio.run(scenario())


def test_an_interruption_a_loop_policy_chose_holds_it() -> None:
    class Review(LoopPolicy):
        name = "review"
        execution_profile_identity = ExecutionProfileBehaviorIdentity(
            name="test:review", behavior_version="1", implementation_version="1"
        )

        async def before_stop(self, context: BeforeStopContext) -> BeforeStopDecision:
            return BeforeStopDecision.interrupt("awaiting_human_review")

    async def scenario() -> None:
        model = Model()
        app = _app(InMemorySessionStore(), model, loop_policies=[Review()])
        await _run(app)
        payload = await _interruption(app)
        assert payload["interruption_type"] == "runtime_interrupted"
        assert payload["reason"] == "awaiting_human_review"
        await _held(app, model)

    asyncio.run(scenario())


@pytest.mark.parametrize("then", ["taken", "stopped"])
def test_a_turn_somebody_else_starts_first_is_the_only_one(then: str) -> None:
    async def scenario() -> None:
        model = Model()
        app = _app(InMemorySessionStore(), model)
        await _cut(app, model)
        judged, looks = outside_content._cut_off, 0

        async def slow(*args: Any) -> bool | None:
            nonlocal looks
            found, looks = await judged(*args), looks + 1
            if looks == 1:
                # Between this delivery's look and its resume, a person resumes the session.
                assert found is True
                reached, stuck = stuck_turn()

                request = ResumeRequest(session_id=SID, messages=[Message.text("user", "Go on.")])
                if then == "taken":
                    await run_to_completion(app, request)
                    return found
                with before_a_turn_takes_it(app, stuck):
                    turn = asyncio.create_task(run_to_completion(app, request))
                    await reached.wait()
                    stop = InterruptSessionRequest(session_id=SID)
                    async for _event in app.interrupt_session(stop):
                        pass
                    await turn
            return found

        with patch.object(outside_content, "_cut_off", slow):
            if then == "taken":
                delivery = await deliver_outside_content(app, _content())
                assert (delivery.status, delivery.run) == (DELIVERED, None)
            else:
                with pytest.raises(SessionRunFenced):
                    await deliver_outside_content(app, _content())
        assert len(await _texts(app)) == (then == "taken")
        asked = len(model.requests)
        delivery = await deliver_outside_content(app, _content())
        assert (delivery.status is DELIVERED) == (then == "taken")
        assert delivery.run is None and len(model.requests) == asked

    asyncio.run(scenario())


def _worker_that_dies() -> None:
    """Resumes the session with the content and dies before the turn takes it."""

    async def scenario() -> None:
        async def die() -> None:
            os._exit(137)

        app = _app(SQLiteSessionStore(os.environ["CAYU_OUTSIDE_TEST_STORE"]), Model("First."))
        await _run(app)
        with before_a_turn_takes_it(app, die):
            await deliver_outside_content(app, _content())

    asyncio.run(scenario())


def test_a_killed_workers_session_is_resumed_once_it_is_reconciled(tmp_path: Path) -> None:
    path = tmp_path / "sessions.sqlite"
    worker = subprocess.run(
        [sys.executable, "-c", f"from {__name__} import _worker_that_dies as die; die()"],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
            "CAYU_OUTSIDE_TEST_STORE": str(path),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert worker.returncode == 137, worker.stderr

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        try:
            app = _app(store, Model("Second."))
            left = await deliver_outside_content(app, _content())
            assert (left.status, left.replayed, left.awaits_run) == (QUEUED, True, True)
            await app.reconcile_orphaned_sessions()
            assert await _status(app) is SessionStatus.INTERRUPTED
            assert (await _interruption(app))["interruption_type"] == "runtime_interrupted"
            assert (await deliver_outside_content(app, _content())).status is DELIVERED
            assert len(await _texts(app)) == 1
        finally:
            await _close_store(store)

    asyncio.run(scenario())
