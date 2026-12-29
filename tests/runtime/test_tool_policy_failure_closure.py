"""Tool-round closure when a tool policy raises before any call in the round starts."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from tests.core.test_targeted_tool_grants import _codec

from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    ResumeRequest,
    RunRequest,
    SessionStatus,
)
from cayu.approvals import ToolCallProposalStatus
from cayu.configuration import CayuConfig, ToolExecutionConfig
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.evals import ScriptedModelProvider
from cayu.events import EventType
from cayu.messages import ToolResultPart
from cayu.observability.hooks import BeforeToolCallDecision, RuntimeHook
from cayu.providers import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    IncompleteSessionRecoveryRequest,
    InMemorySessionStore,
    InterruptSessionRequest,
    SessionRunFenced,
)
from cayu.sessions._pending_tool_round import PendingToolRound
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tools import (
    PlannedToolRun,
    Tool,
    ToolContext,
    ToolEffect,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyResult,
    ToolResult,
    ToolSpec,
)
from cayu.tools.catalogue import SEARCH_TOOLS_NAME
from cayu.tools.discovery import ToolDiscoveryMode
from cayu.tools.exposure import StaticToolExposurePolicy
from cayu.tools.policy import TOOL_POLICY_REAUTHORIZATION_METADATA_KEY
from cayu.vaults import SecretRedactor

BACKENDS = ["memory", "sqlite", "postgres"]
POLICY_SECRET = "policy-failure-secret-token"
PRIVATE_ARG_SECRET = "private-arg-secret-value"


@asynccontextmanager
async def _stores(backend: str, request, sqlite_resources, *, codec=None):
    async with sqlite_resources as resources:
        opened = []
        if codec is None and backend == "postgres":
            codec = _codec()
        if backend == "memory":
            store = InMemorySessionStore(public_authority_alias_codec=codec)
            yield store, lambda: store
            return
        if backend == "sqlite":
            path = resources.path("tool_policy_failure.sqlite")

            def reopen():
                return resources.own(SQLiteSessionStore(path, public_authority_alias_codec=codec))
        else:
            dsn = request.getfixturevalue("postgres_dsn")

            def reopen():
                store = PostgresSessionStore(
                    dsn,
                    min_size=1,
                    max_size=2,
                    schema_mode=SchemaMode.CREATE,
                    public_authority_alias_codec=codec,
                )
                opened.append(store)
                return store

        try:
            yield reopen(), reopen
        finally:
            for store in opened:
                await store.close()


class _EchoTool(Tool):
    def __init__(
        self,
        name: str = "echo",
        *,
        publish_arguments: bool = True,
        parallel_safe: bool = False,
        effect: ToolEffect = ToolEffect.EXTERNAL,
    ) -> None:
        self.spec = ToolSpec(
            name=name,
            description=f"Echo tool {name}.",
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "additionalProperties": True,
            },
            effect=effect,
            parallel_safe=parallel_safe,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name=f"tests:{name}",
                behavior_version="1",
                implementation_version="1",
            ),
        )
        super().__init__()
        self._publish_arguments_flag = publish_arguments
        self.calls: list[dict[str, Any]] = []

    @property
    def _publish_arguments(self) -> bool:
        return self._publish_arguments_flag

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.calls.append(dict(args))
        return ToolResult(content=f"{self.name}:ok")


class _BatchTool(_EchoTool):
    def _policy_argument_sets(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], ...]:
        items = arguments.get("items")
        if isinstance(items, list) and items:
            return tuple({"value": item} for item in items)
        return (arguments,)


class _PolicyFn(ToolPolicy):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:policy-fn",
        behavior_version="1",
        implementation_version="1",
    )

    def __init__(self, handler) -> None:
        self._handler = handler

    async def authorize(self, request) -> ToolPolicyResult:
        result = self._handler(request)
        if asyncio.iscoroutine(result):
            return await result
        return result


class _EditSecondCallBeforeHook(RuntimeHook):
    def __init__(self, target_call_id: str) -> None:
        self._target_call_id = target_call_id

    async def before_tool_call(self, context) -> BeforeToolCallDecision | None:
        if context.tool_call_id == self._target_call_id:
            return BeforeToolCallDecision(
                action="proceed_modified",
                modified_arguments={**context.arguments, "edited": True},
            )
        return None


class _SimulatedProcessCrash(BaseException):
    """Hard process stop between durable writes (outside ``except Exception``)."""


async def _collect(stream):
    return [event async for event in stream]


def _reply_turn(text: str = "recovered reply") -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _tool_result_parts(transcript: list[Message]) -> list[Any]:
    return [part for message in transcript if message.role == "tool" for part in message.content]


@pytest.mark.parametrize("backend", BACKENDS)
def test_tool_policy_failure_closes_round_and_next_message_reaches_model(
    backend: str, request, sqlite_resources
) -> None:
    tool = _EchoTool("echo")
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    name="echo",
                    arguments={"value": "first"},
                    id="call-1",
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )
    policy = _PolicyFn(
        lambda _req: (_ for _ in ()).throw(RuntimeError(f"broken policy {POLICY_SECRET}"))
    )

    async def scenario():
        async with _stores(backend, request, sqlite_resources, codec=_codec()) as (store, _):
            app = CayuApp(
                session_store=store,
                enable_logging=False,
                secret_redactor=SecretRedactor([POLICY_SECRET]),
            )
            app.register_provider(provider, default=True)
            app.register_agent(
                AgentSpec(name="worker", model="scripted-model"),
                tools=[tool],
                tool_policy=policy,
            )
            sid = uuid4().hex
            first_events = await _collect(
                app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=sid,
                        messages=[Message.text("user", "Run the tool.")],
                    )
                )
            )
            failed_session = await store.load(sid)
            failed_checkpoint = await store.load_checkpoint(sid)
            failed_transcript = await store.load_transcript(sid)

            resumed_events = await _collect(
                app.resume(
                    ResumeRequest(
                        session_id=sid,
                        messages=[Message.text("user", "Never mind, just answer.")],
                    )
                )
            )
            resumed_session = await store.load(sid)
            return (
                first_events,
                failed_session,
                failed_checkpoint,
                failed_transcript,
                resumed_events,
                resumed_session,
            )

    (
        first_events,
        failed_session,
        failed_checkpoint,
        failed_transcript,
        resumed_events,
        resumed_session,
    ) = asyncio.run(scenario())

    assert failed_session is not None
    assert failed_session.status is SessionStatus.FAILED
    assert "pending_tool_round" not in (failed_checkpoint or {})
    assert "pending_tool_approval" not in (failed_checkpoint or {})

    blocked = [event for event in first_events if event.type is EventType.TOOL_CALL_BLOCKED]
    assert len(blocked) == 1
    assert blocked[0].payload["blocked_by"] == "tool_policy_failed"
    assert blocked[0].payload["reason"] == "tool_policy_failed"
    assert POLICY_SECRET not in str(blocked[0].payload)
    assert not [event for event in first_events if event.type is EventType.TOOL_CALL_STARTED]
    assert not [event for event in first_events if event.type is EventType.TOOL_CALL_FAILED]

    failed_events = [event for event in first_events if event.type is EventType.SESSION_FAILED]
    assert len(failed_events) == 1
    assert failed_events[0].payload["error_type"] == "RuntimeError"
    assert POLICY_SECRET not in str(failed_events[0].payload)

    assert failed_transcript[-1].role == "tool"
    tool_part = failed_transcript[-1].content[0]
    assert tool_part.is_error is True
    assert POLICY_SECRET not in tool_part.content
    assert (tool_part.structured or {}).get("reason") == "tool_policy_failed"

    assert resumed_session is not None
    assert resumed_session.status is SessionStatus.COMPLETED
    assert not [
        event for event in resumed_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    assert tool.calls == []
    assert len(provider.requests) == 2


def test_invalid_tool_policy_return_closes_round_and_fails_with_type_error() -> None:
    tool = _EchoTool("echo")
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="echo", arguments={"value": "a"}, id="call-1"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(lambda _req: None),
        )
        sid = uuid4().hex
        first = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Go.")],
                )
            )
        )
        cp = await store.load_checkpoint(sid)
        second = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Just answer.")],
                )
            )
        )
        return first, cp, second, await store.load(sid)

    first, cp, second, session = asyncio.run(scenario())
    assert "pending_tool_round" not in (cp or {})
    failed = next(event for event in first if event.type is EventType.SESSION_FAILED)
    assert failed.payload["error_type"] == "TypeError"
    blocked = [event for event in first if event.type is EventType.TOOL_CALL_BLOCKED]
    assert [event.payload["blocked_by"] for event in blocked] == ["tool_policy_failed"]
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert not [event for event in second if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
    assert tool.calls == []


def test_multi_call_round_closes_all_calls_when_later_call_raises() -> None:
    first_tool = _EchoTool("first")
    second_tool = _EchoTool("second")
    third_tool = _EchoTool("third")
    seen_calls: list[str] = []

    def decide(req) -> ToolPolicyResult:
        seen_calls.append(req.tool_call_id)
        if req.tool_call_id == "call-2":
            raise ValueError("second call policy crashed")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="first", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.tool_call(name="second", arguments={"value": "2"}, id="call-2"),
                ModelStreamEvent.tool_call(name="third", arguments={"value": "3"}, id="call-3"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[first_tool, second_tool, third_tool],
            tool_policy=_PolicyFn(decide),
        )
        sid = uuid4().hex
        first = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Run three.")],
                )
            )
        )
        cp = await store.load_checkpoint(sid)
        transcript = await store.load_transcript(sid)
        second = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Continue.")],
                )
            )
        )
        return first, cp, transcript, second, await store.load(sid)

    first, cp, transcript, second, session = asyncio.run(scenario())
    assert seen_calls == ["call-1", "call-2"]
    assert "pending_tool_round" not in (cp or {})
    blocked = [event for event in first if event.type is EventType.TOOL_CALL_BLOCKED]
    assert [event.tool_name for event in blocked] == ["first", "second", "third"]
    assert all(event.payload["blocked_by"] == "tool_policy_failed" for event in blocked)
    assert [part.tool_call_id for part in _tool_result_parts(transcript)] == [
        "call-1",
        "call-2",
        "call-3",
    ]
    failed = next(event for event in first if event.type is EventType.SESSION_FAILED)
    assert failed.payload["error_type"] == "ValueError"
    assert first_tool.calls == second_tool.calls == third_tool.calls == []
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert not [event for event in second if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]


def test_multi_call_round_with_held_first_call_creates_no_proposal_when_second_raises() -> None:
    first_tool = _EchoTool("first")
    second_tool = _EchoTool("second")

    def decide(req) -> ToolPolicyResult:
        if req.tool_call_id == "call-1":
            return ToolPolicyResult(decision=ToolPolicyDecision.HOLD, reason="hold first")
        raise RuntimeError("second call failed")

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="first", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.tool_call(name="second", arguments={"value": "2"}, id="call-2"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[first_tool, second_tool],
            tool_policy=_PolicyFn(decide),
        )
        sid = uuid4().hex
        first = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Run two.")],
                )
            )
        )
        sessions_after_fail = await store.list_sessions()
        transcript = await store.load_transcript(sid)
        second = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Continue.")],
                )
            )
        )
        return first, sessions_after_fail, transcript, second, await store.load(sid)

    first, sessions_after_fail, transcript, second, session = asyncio.run(scenario())
    assert len(sessions_after_fail.sessions) == 1
    blocked = [event for event in first if event.type is EventType.TOOL_CALL_BLOCKED]
    assert [event.tool_name for event in blocked] == ["first", "second"]
    assert all(event.payload["blocked_by"] == "tool_policy_failed" for event in blocked)
    assert [part.tool_call_id for part in _tool_result_parts(transcript)] == ["call-1", "call-2"]
    assert first_tool.calls == second_tool.calls == []
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert not [event for event in second if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]


def test_malformed_sibling_call_keeps_arguments_state_unavailable_on_policy_failure() -> None:
    bad_tool = _EchoTool("bad_tool")
    good_tool = _EchoTool("good_tool")
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    name="bad_tool",
                    arguments={},
                    id="call-bad",
                    arguments_state="unavailable",
                ),
                ModelStreamEvent.tool_call(
                    name="good_tool",
                    arguments={"value": "ok"},
                    id="call-good",
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[bad_tool, good_tool],
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("boom"))),
        )
        sid = uuid4().hex
        first = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Go.")],
                )
            )
        )
        transcript = await store.load_transcript(sid)
        second = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Answer.")],
                )
            )
        )
        return first, transcript, second, await store.load(sid)

    first, transcript, second, session = asyncio.run(scenario())
    blocked = {
        event.tool_name: event for event in first if event.type is EventType.TOOL_CALL_BLOCKED
    }
    assert set(blocked) == {"bad_tool", "good_tool"}
    assert blocked["bad_tool"].payload["arguments_state"] == "unavailable"
    assert "arguments" not in blocked["bad_tool"].payload
    assert blocked["good_tool"].payload["arguments_state"] == "finalized"
    assert blocked["good_tool"].payload["arguments"] == {"value": "ok"}
    assert [part.tool_call_id for part in _tool_result_parts(transcript)] == [
        "call-bad",
        "call-good",
    ]
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert not [event for event in second if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]


def test_batch_policy_argument_sets_failure_closes_round() -> None:
    batch_tool = _BatchTool("batch")

    def decide(req) -> ToolPolicyResult:
        if req.arguments.get("value") == "bad":
            raise RuntimeError("batch item policy failed")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    name="batch",
                    arguments={"items": ["good", "bad"]},
                    id="call-batch",
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[batch_tool],
            tool_policy=_PolicyFn(decide),
        )
        sid = uuid4().hex
        first = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Run batch.")],
                )
            )
        )
        cp = await store.load_checkpoint(sid)
        second = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Answer.")],
                )
            )
        )
        return first, cp, second, await store.load(sid)

    first, cp, second, session = asyncio.run(scenario())
    assert "pending_tool_round" not in (cp or {})
    blocked = [event for event in first if event.type is EventType.TOOL_CALL_BLOCKED]
    assert len(blocked) == 1
    assert blocked[0].payload["blocked_by"] == "tool_policy_failed"
    assert batch_tool.calls == []
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert not [event for event in second if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]


def test_planned_runs_policy_failure_closes_round() -> None:
    inner = _EchoTool("inner_run")
    inner.runs_in_place = True

    class _OuterPlannerTool(_EchoTool):
        runs_tools = (inner,)

        async def planned_runs(self, args: dict[str, Any]) -> tuple[PlannedToolRun, ...]:
            return (PlannedToolRun("inner_run", {"value": "inner-arg"}, "sandbox"),)

    outer = _OuterPlannerTool("outer_plan")

    def decide(req) -> ToolPolicyResult:
        if req.tool_name == "inner_run":
            raise RuntimeError("planned run policy failed")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    name="outer_plan",
                    arguments={"value": "outer"},
                    id="call-plan",
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[outer],
            tool_policy=_PolicyFn(decide),
        )
        sid = uuid4().hex
        first = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Plan it.")],
                )
            )
        )
        cp = await store.load_checkpoint(sid)
        second = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Answer.")],
                )
            )
        )
        return first, cp, second, await store.load(sid)

    first, cp, second, session = asyncio.run(scenario())
    assert "pending_tool_round" not in (cp or {})
    blocked = [event for event in first if event.type is EventType.TOOL_CALL_BLOCKED]
    assert len(blocked) == 1
    assert blocked[0].payload["blocked_by"] == "tool_policy_failed"
    assert outer.calls == inner.calls == []
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert not [event for event in second if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]


def test_private_arguments_do_not_leak_in_blocked_event_or_tool_result() -> None:
    tool = _EchoTool("secret_tool", publish_arguments=False)
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    name="secret_tool",
                    arguments={"value": PRIVATE_ARG_SECRET},
                    id="call-secret",
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )

    def decide(req) -> ToolPolicyResult:
        raise RuntimeError(f"rejected value={req.arguments['value']}")

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(decide),
        )
        sid = uuid4().hex
        events = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Send secret.")],
                )
            )
        )
        transcript = await store.load_transcript(sid)
        return events, transcript

    events, transcript = asyncio.run(scenario())
    blocked = next(event for event in events if event.type is EventType.TOOL_CALL_BLOCKED)
    assert blocked.payload["blocked_by"] == "tool_policy_failed"
    assert blocked.payload["arguments_state"] == "unavailable"
    assert PRIVATE_ARG_SECRET not in str(blocked.payload)
    tool_part = transcript[-1].content[0]
    assert PRIVATE_ARG_SECRET not in tool_part.content
    assert PRIVATE_ARG_SECRET not in str(tool_part.structured)


@pytest.mark.parametrize("parallel_safe", [False, True])
def test_already_started_call_reauthorization_failure_keeps_existing_handling(
    parallel_safe: bool,
) -> None:
    first_tool = _EchoTool("first", parallel_safe=parallel_safe, effect=ToolEffect.NONE)
    second_tool = _EchoTool("second", parallel_safe=parallel_safe, effect=ToolEffect.NONE)

    def decide(req) -> ToolPolicyResult:
        if req.metadata.get(TOOL_POLICY_REAUTHORIZATION_METADATA_KEY):
            raise RuntimeError("reauthorization crashed")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="first", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.tool_call(name="second", arguments={"value": "2"}, id="call-2"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(
            session_store=store,
            enable_logging=False,
            config=CayuConfig(
                tool_execution=ToolExecutionConfig(
                    max_parallel_tool_calls=4 if parallel_safe else 1
                )
            ),
            runtime_hooks=[_EditSecondCallBeforeHook("call-2")],
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[first_tool, second_tool],
            tool_policy=_PolicyFn(decide),
        )
        sid = uuid4().hex
        first = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Run both.")],
                )
            )
        )
        failed_session = await store.load(sid)
        failed_checkpoint = await store.load_checkpoint(sid)
        second = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Continue.")],
                )
            )
        )
        resumed_session = await store.load(sid)
        return first, failed_session, failed_checkpoint, second, resumed_session

    first, failed_session, failed_checkpoint, second, resumed_session = asyncio.run(scenario())
    assert failed_session is not None and failed_session.status is SessionStatus.FAILED
    assert not [
        event
        for event in first
        if event.type is EventType.TOOL_CALL_BLOCKED
        and event.payload.get("blocked_by") == "tool_policy_failed"
    ]
    assert (failed_checkpoint or {})["pending_tool_round"]["policy_state"] == "planned"
    if not parallel_safe:
        assert len(first_tool.calls) == 1
    assert second_tool.calls == []
    assert resumed_session is not None and resumed_session.status is SessionStatus.COMPLETED
    assert not [event for event in second if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]


def test_operator_interrupt_during_policy_authorize_wins_over_policy_error() -> None:
    tool = _EchoTool("echo")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def decide(_req) -> ToolPolicyResult:
        entered.set()
        await release.wait()
        raise RuntimeError("policy failed after interrupt")

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="echo", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(decide),
        )
        sid = uuid4().hex

        async def run_task():
            return await _collect(
                app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=sid,
                        messages=[Message.text("user", "Go.")],
                    )
                )
            )

        task = asyncio.create_task(run_task())
        await entered.wait()
        await _collect(app.interrupt_session(InterruptSessionRequest(session_id=sid)))
        release.set()
        events = await task
        return events, await store.load(sid), await store.load_checkpoint(sid)

    events, session, cp = asyncio.run(scenario())
    assert session is not None and session.status is SessionStatus.INTERRUPTED
    assert "pending_tool_round" not in (cp or {})
    assert not [
        event
        for event in events
        if event.type is EventType.TOOL_CALL_BLOCKED
        and event.payload.get("blocked_by") == "tool_policy_failed"
    ]
    assert any(event.type is EventType.SESSION_INTERRUPTED for event in events)


def test_caller_cancellation_and_execution_deadline_not_misclassified_as_policy_failure() -> None:
    tool = _EchoTool("echo")

    async def cancel_scenario():
        entered = asyncio.Event()

        async def hang(_req) -> ToolPolicyResult:
            entered.set()
            await asyncio.sleep(60)
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

        store = InMemorySessionStore()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(name="echo", arguments={"value": "1"}, id="call-1"),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(hang),
        )
        sid = uuid4().hex
        task = asyncio.create_task(
            _collect(
                app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=sid,
                        messages=[Message.text("user", "Go.")],
                    )
                )
            )
        )
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        stored_events = await store.load_events(sid)
        return stored_events, await store.load(sid)

    cancel_events, cancel_session = asyncio.run(cancel_scenario())
    assert cancel_session is not None and cancel_session.status is SessionStatus.INTERRUPTED
    assert not [
        event
        for event in cancel_events
        if event.type is EventType.TOOL_CALL_BLOCKED
        and event.payload.get("blocked_by") == "tool_policy_failed"
    ]

    async def deadline_scenario():
        deadline = ExecutionDeadline(
            expires_at=datetime.now(UTC) - timedelta(seconds=1),
            scope="session",
        )
        store = InMemorySessionStore()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(name="echo", arguments={"value": "1"}, id="call-1"),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(
                lambda _req: (_ for _ in ()).throw(ExecutionDeadlineExceeded(deadline, "policy"))
            ),
        )
        sid = uuid4().hex
        events = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Go.")],
                )
            )
        )
        return events, await store.load(sid)

    deadline_events, deadline_session = asyncio.run(deadline_scenario())
    assert deadline_session is not None and deadline_session.status is SessionStatus.FAILED
    assert not [
        event
        for event in deadline_events
        if event.type is EventType.TOOL_CALL_BLOCKED
        and event.payload.get("blocked_by") == "tool_policy_failed"
    ]
    failed = next(event for event in deadline_events if event.type is EventType.SESSION_FAILED)
    assert failed.payload["error_type"] == "ExecutionDeadlineExceeded"


def test_interrupt_and_run_fence_during_policy_closure(monkeypatch: pytest.MonkeyPatch) -> None:
    tool_a = _EchoTool("first")
    tool_b = _EchoTool("second")

    async def interrupt_during_closure_scenario():
        store = InMemorySessionStore()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(name="first", arguments={"value": "1"}, id="call-1"),
                    ModelStreamEvent.tool_call(
                        name="second", arguments={"value": "2"}, id="call-2"
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool_a, tool_b],
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("boom"))),
        )
        sid = uuid4().hex
        original_append = store.append_event
        interrupted = False

        async def interrupt_after_first_block(session_id: str, event):
            nonlocal interrupted
            result = await original_append(session_id, event)
            if not interrupted and event.type is EventType.TOOL_CALL_BLOCKED:
                interrupted = True
                await _collect(app.interrupt_session(InterruptSessionRequest(session_id=sid)))
            return result

        monkeypatch.setattr(store, "append_event", interrupt_after_first_block)
        events = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Go.")],
                )
            )
        )
        return (
            events,
            await store.load_events(sid),
            await store.load(sid),
            await store.load_checkpoint(sid),
            await store.load_transcript(sid),
        )

    events, stored_events, session, cp, transcript = asyncio.run(
        interrupt_during_closure_scenario()
    )
    assert session is not None and session.status is SessionStatus.INTERRUPTED
    assert "pending_tool_round" not in (cp or {})
    assert any(event.type is EventType.SESSION_INTERRUPTED for event in events)
    stored_terminals = [
        event
        for event in stored_events
        if event.type in {EventType.TOOL_CALL_BLOCKED, EventType.TOOL_CALL_FAILED}
    ]
    assert [event.tool_name for event in stored_terminals] == ["first", "second"]
    assert [part.tool_call_id for part in _tool_result_parts(transcript)] == ["call-1", "call-2"]

    async def fence_during_closure_scenario():
        store = InMemorySessionStore()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(name="first", arguments={"value": "1"}, id="call-1"),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool_a],
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("policy err"))),
        )
        sid = uuid4().hex

        async def fenced_close(_req):
            raise SessionRunFenced("stale epoch")
            yield  # pragma: no cover

        monkeypatch.setattr(
            app._session_engine._tool_round_executor,
            "_close_round_at_finish_cutoff",
            fenced_close,
        )
        events = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Go.")],
                )
            )
        )
        return events

    fence_events = asyncio.run(fence_during_closure_scenario())
    failed = next(event for event in fence_events if event.type is EventType.SESSION_FAILED)
    assert failed.payload["error_type"] == "SessionRunFenced"


def test_consumer_disconnect_on_first_blocked_yield_still_commits_full_round_closure() -> None:
    tool_a = _EchoTool("first")
    tool_b = _EchoTool("second")
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="first", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.tool_call(name="second", arguments={"value": "2"}, id="call-2"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn(),
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool_a, tool_b],
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("boom"))),
        )
        sid = uuid4().hex
        stream = app.run(
            RunRequest(
                agent_name="worker",
                session_id=sid,
                messages=[Message.text("user", "Go.")],
            )
        )
        seen = []
        try:
            async for event in stream:
                seen.append(event)
                if event.type is EventType.TOOL_CALL_BLOCKED:
                    break
        finally:
            await stream.aclose()
        cp = await store.load_checkpoint(sid)
        transcript = await store.load_transcript(sid)
        resumed = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Just answer.")],
                )
            )
        )
        return seen, cp, transcript, resumed, await store.load(sid)

    seen, cp, transcript, resumed, session = asyncio.run(scenario())
    assert sum(event.type is EventType.TOOL_CALL_BLOCKED for event in seen) == 1
    assert "pending_tool_round" not in (cp or {})
    assert "pending_tool_approval" not in (cp or {})
    assert [part.tool_call_id for part in _tool_result_parts(transcript)] == ["call-1", "call-2"]
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert not [event for event in resumed if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]


@pytest.mark.parametrize("backend", BACKENDS)
def test_crash_between_round_closure_and_session_failed_recovers_without_approval(
    backend: str,
    request,
    sqlite_resources,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _EchoTool("echo")
    provider_initial = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="echo", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
        ]
    )
    provider_after_restart = ScriptedModelProvider([_reply_turn("after restart")])

    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, reopen):
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider_initial, default=True)
            app.register_agent(
                AgentSpec(name="worker", model="scripted-model"),
                tools=[tool],
                tool_policy=_PolicyFn(
                    lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))
                ),
            )
            sid = uuid4().hex

            async def crash_before_session_failed(*_args, **_kwargs):
                raise _SimulatedProcessCrash("killed before session.failed")
                yield  # pragma: no cover

            monkeypatch.setattr(
                app._session_engine._session_outcomes,
                "fail",
                crash_before_session_failed,
            )
            with pytest.raises(_SimulatedProcessCrash):
                await _collect(
                    app.run(
                        RunRequest(
                            agent_name="worker",
                            session_id=sid,
                            messages=[Message.text("user", "Run tool.")],
                        )
                    )
                )

            crashed_store = reopen()
            crashed_session = await crashed_store.load(sid)
            crashed_checkpoint = await crashed_store.load_checkpoint(sid)
            crashed_transcript = await crashed_store.load_transcript(sid)

            restarted_app = CayuApp(session_store=crashed_store, enable_logging=False)
            restarted_app.register_provider(provider_after_restart, default=True)
            restarted_app.register_agent(
                AgentSpec(name="worker", model="scripted-model"),
                tools=[tool],
                tool_policy=_PolicyFn(
                    lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))
                ),
            )
            await restarted_app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=sid)
            )
            recovered_events = await crashed_store.load_events(sid)
            recovered_session = await crashed_store.load(sid)
            recovered_checkpoint = await crashed_store.load_checkpoint(sid)

            resumed_events = await _collect(
                restarted_app.resume(
                    ResumeRequest(
                        session_id=sid,
                        messages=[Message.text("user", "Continue after crash.")],
                    )
                )
            )
            resumed_session = await crashed_store.load(sid)
            return (
                crashed_session,
                crashed_checkpoint,
                crashed_transcript,
                recovered_events,
                recovered_session,
                recovered_checkpoint,
                resumed_events,
                resumed_session,
            )

    (
        crashed_session,
        crashed_checkpoint,
        crashed_transcript,
        recovered_events,
        recovered_session,
        recovered_checkpoint,
        resumed_events,
        resumed_session,
    ) = asyncio.run(scenario())

    assert crashed_session is not None and crashed_session.status is SessionStatus.RUNNING
    assert "pending_tool_round" not in (crashed_checkpoint or {})
    assert crashed_transcript[-1].role == "tool"

    assert recovered_session is not None and recovered_session.status is SessionStatus.INTERRUPTED
    assert "pending_tool_approval" not in (recovered_checkpoint or {})
    assert not [
        event for event in recovered_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]

    assert resumed_session is not None and resumed_session.status is SessionStatus.COMPLETED
    assert not [
        event for event in resumed_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    assert tool.calls == []
    assert len(provider_after_restart.requests) == 1


def test_propose_tool_call_when_policy_raises_returns_blocked_with_reason() -> None:
    tool = _EchoTool("echo")

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(ScriptedModelProvider([]), default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(
                lambda _req: (_ for _ in ()).throw(RuntimeError("proposal policy broke"))
            ),
        )
        sid = uuid4().hex
        outcome = await app.propose_tool_call(
            "worker",
            "echo",
            {"value": "proposed"},
            session_id=sid,
        )
        cp = await store.load_checkpoint(sid)
        return outcome, cp

    outcome, cp = asyncio.run(scenario())
    assert outcome.status is ToolCallProposalStatus.BLOCKED
    assert outcome.reason == "tool_policy_failed"
    assert "pending_tool_round" not in (cp or {})
    assert tool.calls == []


class _GatewaySearchProvider(ModelProvider):
    name = "gateway-policy-test"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:tool-policy-gateway:provider",
            behavior_version="1",
            implementation_version="1",
        )

    def __init__(self, call_value: str) -> None:
        self._call_value = call_value
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.requests.append(request)
        if len(self.requests) == 1:
            yield ModelStreamEvent.tool_call(
                id="search-1",
                name="search_tools",
                arguments={"query": "echo", "limit": 3},
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        if len(self.requests) == 2:
            search_results = [
                part
                for message in request.messages
                if message.role == "tool"
                for part in message.content
                if isinstance(part, ToolResultPart) and part.tool_name == "search_tools"
            ]
            assert search_results and search_results[-1].structured is not None
            [match] = search_results[-1].structured["matches"]
            yield ModelStreamEvent.tool_call(
                id="gateway-1",
                name="call_tool",
                arguments={
                    "tool_ref": match["tool_ref"],
                    "arguments": {"value": self._call_value},
                },
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("gateway recovered")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


@pytest.mark.parametrize("mode", ["clean", "private_args", "redacted_at_closure"])
def test_targeted_gateway_tool_call_policy_failure_closes_round(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.runtime import _durable_tool_round as durable_tool_round

    tool = _EchoTool("echo", publish_arguments=mode != "private_args")
    call_value = "gateway-clean" if mode == "clean" else f"gateway-{PRIVATE_ARG_SECRET}"
    provider = _GatewaySearchProvider(call_value)

    def decide(req) -> ToolPolicyResult:
        if req.tool_name == "echo":
            raise RuntimeError(f"gateway policy failed {POLICY_SECRET} {PRIVATE_ARG_SECRET}")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    async def scenario():
        store = InMemorySessionStore(public_authority_alias_codec=_codec())
        app = CayuApp(
            session_store=store,
            enable_logging=False,
            secret_redactor=SecretRedactor([POLICY_SECRET]),
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="gateway-model"),
            tools=[tool],
            tool_policy=_PolicyFn(decide),
            tool_discovery_mode=ToolDiscoveryMode.SEARCH_TOOLS,
        )
        if mode == "redacted_at_closure":
            original_redactor = durable_tool_round._redactor_for_tool_calls

            def redactor_with_tool_secret(base, *, registered_agent, tool_calls):
                resolved = original_redactor(
                    base, registered_agent=registered_agent, tool_calls=tool_calls
                )
                return resolved.with_secret(PRIVATE_ARG_SECRET)

            monkeypatch.setattr(
                durable_tool_round,
                "_redactor_for_tool_calls",
                redactor_with_tool_secret,
            )
        sid = uuid4().hex
        first = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Find and call echo.")],
                )
            )
        )
        failed_session = await store.load(sid)
        failed_cp = await store.load_checkpoint(sid)
        failed_transcript = await store.load_transcript(sid)
        resumed = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Never mind, answer directly.")],
                )
            )
        )
        resumed_session = await store.load(sid)
        return first, failed_session, failed_cp, failed_transcript, resumed, resumed_session

    first, failed_session, failed_cp, failed_transcript, resumed, resumed_session = asyncio.run(
        scenario()
    )
    assert failed_session is not None and failed_session.status is SessionStatus.FAILED
    assert "pending_tool_round" not in (failed_cp or {})
    assert "pending_tool_approval" not in (failed_cp or {})

    blocked = [event for event in first if event.type is EventType.TOOL_CALL_BLOCKED]
    assert len(blocked) == 1
    assert blocked[0].tool_name == "echo"
    assert blocked[0].payload["blocked_by"] == "tool_policy_failed"
    assert blocked[0].payload["reason"] == "tool_policy_failed"
    assert blocked[0].payload["dispatch_kind"] == "gateway"
    assert blocked[0].payload["model_tool_name"] == "call_tool"
    assert POLICY_SECRET not in str(blocked[0].payload)
    assert PRIVATE_ARG_SECRET not in str(blocked[0].payload)
    if mode == "clean":
        assert blocked[0].payload["arguments_state"] == "finalized"
        assert blocked[0].payload["arguments"] == {"value": "gateway-clean"}
    else:
        assert blocked[0].payload["arguments_state"] == "unavailable"
        assert "arguments" not in blocked[0].payload

    failed_event = next(event for event in first if event.type is EventType.SESSION_FAILED)
    assert failed_event.payload["error_type"] == "RuntimeError"
    assert POLICY_SECRET not in str(failed_event.payload)
    assert failed_transcript[-1].role == "tool"
    assert failed_transcript[-1].content[0].is_error is True
    assert POLICY_SECRET not in failed_transcript[-1].content[0].content
    assert PRIVATE_ARG_SECRET not in failed_transcript[-1].content[0].content

    assert resumed_session is not None and resumed_session.status is SessionStatus.COMPLETED
    assert not [event for event in resumed if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
    assert tool.calls == []
    assert len(provider.requests) == 3


def test_session_run_fenced_during_policy_closure_on_interrupted_session_skips_interrupt_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _EchoTool("echo")
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="echo", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("policy err"))),
        )
        sid = uuid4().hex
        close_after_interrupt_calls: list[BaseException] = []
        runner_exceptions: list[BaseException] = []
        closure_entered = asyncio.Event()
        release_closure = asyncio.Event()

        async def fenced_close_after_interrupt(_request):
            close_after_interrupt_calls.append(RuntimeError("should not run"))
            yield  # pragma: no cover

        async def fenced_finish_cutoff(_request):
            closure_entered.set()
            with suppress(asyncio.CancelledError):
                await release_closure.wait()
            raise SessionRunFenced("stale run epoch")
            yield  # pragma: no cover

        original_create_run = app._session_engine._tool_round_executor.create_run

        def wrapped_create_run(*args: Any, **kwargs: Any):
            run = original_create_run(*args, **kwargs)
            original_run = run.run

            async def observed_run(*run_args: Any, **run_kwargs: Any):
                try:
                    async for event in original_run(*run_args, **run_kwargs):
                        yield event
                except BaseException as exc:
                    runner_exceptions.append(exc)
                    raise

            monkeypatch.setattr(run, "run", observed_run)
            return run

        monkeypatch.setattr(
            app._session_engine._tool_round_executor,
            "_close_interrupted_round",
            fenced_close_after_interrupt,
        )
        monkeypatch.setattr(
            app._session_engine._tool_round_executor,
            "_close_round_at_finish_cutoff",
            fenced_finish_cutoff,
        )
        monkeypatch.setattr(
            app._session_engine._tool_round_executor,
            "create_run",
            wrapped_create_run,
        )
        run_task = asyncio.create_task(
            _collect(
                app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=sid,
                        messages=[Message.text("user", "Go.")],
                    )
                )
            )
        )
        await closure_entered.wait()
        interrupt_task = asyncio.create_task(
            _collect(app.interrupt_session(InterruptSessionRequest(session_id=sid)))
        )
        while not await app._session_engine._session_control.interrupt_requested(sid):
            await asyncio.sleep(0.01)
        release_closure.set()
        await run_task
        await interrupt_task
        return runner_exceptions, close_after_interrupt_calls

    runner_exceptions, close_after_interrupt_calls = asyncio.run(scenario())
    assert len(runner_exceptions) == 1
    assert isinstance(runner_exceptions[0], SessionRunFenced)
    assert close_after_interrupt_calls == []


@pytest.mark.parametrize("raise_where", ["policy_plan", "policy_closure"])
def test_grouped_session_interrupted_settles_interrupted_and_clears_pending_round(
    raise_where: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.runtime._session_control import SessionInterruptedByRequest

    tool = _EchoTool("echo")
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="echo", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn("after grouped interrupt"),
        ]
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        grouped = ExceptionGroup(
            "grouped interruption",
            [SessionInterruptedByRequest("operator stop")],
        )
        policy_error: Exception = (
            grouped if raise_where == "policy_plan" else RuntimeError("policy err")
        )
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(policy_error)),
        )
        sid = uuid4().hex
        if raise_where == "policy_closure":

            async def grouped_interrupt_finish_cutoff(_request):
                raise grouped
                yield  # pragma: no cover

            monkeypatch.setattr(
                app._session_engine._tool_round_executor,
                "_close_round_at_finish_cutoff",
                grouped_interrupt_finish_cutoff,
            )

        first_events = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Go.")],
                )
            )
        )
        after_first_session = await store.load(sid)
        after_first_cp = await store.load_checkpoint(sid)
        resumed_events = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Continue after grouped interrupt.")],
                )
            )
        )
        resumed_session = await store.load(sid)
        return first_events, after_first_session, after_first_cp, resumed_events, resumed_session

    first_events, after_first_session, after_first_cp, resumed_events, resumed_session = (
        asyncio.run(scenario())
    )
    assert after_first_session is not None
    assert after_first_session.status is SessionStatus.INTERRUPTED
    assert "pending_tool_round" not in (after_first_cp or {})
    assert "pending_tool_approval" not in (after_first_cp or {})
    assert any(event.type is EventType.SESSION_INTERRUPTED for event in first_events)
    assert resumed_session is not None and resumed_session.status is SessionStatus.COMPLETED
    assert not [
        event for event in resumed_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    assert tool.calls == []
    assert len(provider.requests) == 2


@pytest.mark.parametrize("scope_case", ["missing_publication", "dynamic_scope"])
def test_mid_closure_crash_recovery_respects_recorded_secret_resolution_scope(
    scope_case: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool_a = _EchoTool("first")
    tool_b = _EchoTool("second")
    provider_initial = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    name="first", arguments={"value": "first-arg"}, id="call-1"
                ),
                ModelStreamEvent.tool_call(
                    name="second", arguments={"value": PRIVATE_ARG_SECRET}, id="call-2"
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
        ]
    )
    provider_after_restart = ScriptedModelProvider([_reply_turn("after scope-safe recovery")])

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider_initial, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool_a, tool_b],
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))),
        )
        sid = uuid4().hex
        original_append = store.append_event
        blocked_seen = 0

        async def crash_after_first_block(session_id: str, event):
            nonlocal blocked_seen
            result = await original_append(session_id, event)
            if event.type is EventType.TOOL_CALL_BLOCKED:
                blocked_seen += 1
                if blocked_seen == 1:
                    raise _SimulatedProcessCrash("killed after first blocked event")
            return result

        monkeypatch.setattr(store, "append_event", crash_after_first_block)
        with pytest.raises(_SimulatedProcessCrash):
            await _collect(
                app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=sid,
                        messages=[Message.text("user", "Run both.")],
                    )
                )
            )
        monkeypatch.setattr(store, "append_event", original_append)

        # Simulate legacy missing assistant_publication or a recorded dynamic secret scope.
        def rewrite_scope(_session, checkpoint):
            updated = dict(checkpoint or {})
            pending = dict(updated["pending_tool_round"])
            if scope_case == "missing_publication":
                pending["assistant_publication"] = None
            else:
                publication = dict(pending["assistant_publication"])
                publication["secret_resolution_scope"] = "dynamic"
                pending["assistant_publication"] = publication
            updated["pending_tool_round"] = pending
            return updated

        await store.transform_checkpoint(sid, rewrite_scope)

        restarted_app = CayuApp(session_store=store, enable_logging=False)
        restarted_app.register_provider(provider_after_restart, default=True)
        restarted_app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool_a, tool_b],
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))),
        )
        await restarted_app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=sid)
        )
        events = await store.load_events(sid)
        recovered_cp = await store.load_checkpoint(sid)
        resumed = await _collect(
            restarted_app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Continue.")],
                )
            )
        )
        return events, recovered_cp, resumed, await store.load(sid)

    events, recovered_cp, resumed, final_session = asyncio.run(scenario())
    assert "pending_tool_round" not in (recovered_cp or {})
    assert "pending_tool_approval" not in (recovered_cp or {})
    blocked_by_tool = {
        event.tool_name: event for event in events if event.type is EventType.TOOL_CALL_BLOCKED
    }
    assert set(blocked_by_tool) == {"first", "second"}
    second_blocked = blocked_by_tool["second"]
    assert second_blocked.payload["blocked_by"] == "tool_policy_failed"
    assert second_blocked.payload["arguments_state"] == "unavailable"
    assert "arguments" not in second_blocked.payload
    assert PRIVATE_ARG_SECRET not in str(second_blocked.payload)
    assert final_session is not None and final_session.status is SessionStatus.COMPLETED
    assert not [event for event in resumed if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]


@pytest.mark.parametrize("crash_after", ["first_block", "all_blocks"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_crash_between_policy_blocked_emission_and_publication_recovers_without_approval(
    backend: str,
    crash_after: str,
    request,
    sqlite_resources,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool_a = _EchoTool("first")
    tool_b = _EchoTool("second")
    provider_initial = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="first", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.tool_call(name="second", arguments={"value": "2"}, id="call-2"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
        ]
    )
    provider_after_restart = ScriptedModelProvider([_reply_turn("after mid-closure crash")])

    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, reopen):
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider_initial, default=True)
            app.register_agent(
                AgentSpec(name="worker", model="scripted-model"),
                tools=[tool_a, tool_b],
                tool_policy=_PolicyFn(
                    lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))
                ),
            )
            sid = uuid4().hex
            if crash_after == "first_block":
                original_append = store.append_event
                blocked_seen = 0

                async def crash_after_first_block(session_id: str, event):
                    nonlocal blocked_seen
                    result = await original_append(session_id, event)
                    if event.type is EventType.TOOL_CALL_BLOCKED:
                        blocked_seen += 1
                        if blocked_seen == 1:
                            raise _SimulatedProcessCrash("killed after first blocked event")
                    return result

                monkeypatch.setattr(store, "append_event", crash_after_first_block)
            else:
                original_publish = store.publish_runtime_publication
                crashed_once = False

                async def crash_before_tool_round_publish(
                    session_id: str, *args: Any, **kwargs: Any
                ):
                    nonlocal crashed_once
                    pub_request = args[0] if args else kwargs["request"]
                    if not crashed_once and pub_request.kind == "tool-round":
                        crashed_once = True
                        raise _SimulatedProcessCrash("killed before tool-round publication")
                    return await original_publish(session_id, *args, **kwargs)

                monkeypatch.setattr(
                    store,
                    "publish_runtime_publication",
                    crash_before_tool_round_publish,
                )

            with pytest.raises(_SimulatedProcessCrash):
                await _collect(
                    app.run(
                        RunRequest(
                            agent_name="worker",
                            session_id=sid,
                            messages=[Message.text("user", "Run both.")],
                        )
                    )
                )

            crashed_store = reopen()
            crashed_checkpoint = await crashed_store.load_checkpoint(sid)
            assert "pending_tool_round" in (crashed_checkpoint or {})
            assert crashed_checkpoint["pending_tool_round"]["policy_state"] == "unplanned"

            restarted_app = CayuApp(session_store=crashed_store, enable_logging=False)
            restarted_app.register_provider(provider_after_restart, default=True)
            restarted_app.register_agent(
                AgentSpec(name="worker", model="scripted-model"),
                tools=[tool_a, tool_b],
                tool_policy=_PolicyFn(
                    lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))
                ),
            )
            await restarted_app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=sid)
            )
            recovered_session = await crashed_store.load(sid)
            recovered_checkpoint = await crashed_store.load_checkpoint(sid)
            recovered_events = await crashed_store.load_events(sid)

            resumed_events = await _collect(
                restarted_app.resume(
                    ResumeRequest(
                        session_id=sid,
                        messages=[Message.text("user", "Continue after crash.")],
                    )
                )
            )
            resumed_session = await crashed_store.load(sid)
            final_events = await crashed_store.load_events(sid)
            return (
                recovered_session,
                recovered_checkpoint,
                recovered_events,
                resumed_events,
                resumed_session,
                final_events,
            )

    (
        recovered_session,
        recovered_checkpoint,
        recovered_events,
        resumed_events,
        resumed_session,
        final_events,
    ) = asyncio.run(scenario())

    assert recovered_session is not None and recovered_session.status is SessionStatus.INTERRUPTED
    assert "pending_tool_round" not in (recovered_checkpoint or {})
    assert "pending_tool_approval" not in (recovered_checkpoint or {})
    assert not [
        event for event in recovered_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]

    blocked_events = [event for event in final_events if event.type is EventType.TOOL_CALL_BLOCKED]
    assert [event.tool_name for event in blocked_events] == ["first", "second"]
    assert all(event.payload["blocked_by"] == "tool_policy_failed" for event in blocked_events)

    assert resumed_session is not None and resumed_session.status is SessionStatus.COMPLETED
    assert not [
        event for event in resumed_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    assert tool_a.calls == tool_b.calls == []
    assert len(provider_after_restart.requests) == 1


@pytest.mark.parametrize("fail_at", ["second_block", "publish_round"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_transient_store_error_during_policy_closure_recovers_cleanly_on_resume(
    backend: str,
    fail_at: str,
    request,
    sqlite_resources,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool_a = _EchoTool("first")
    tool_b = _EchoTool("second")
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="first", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.tool_call(name="second", arguments={"value": "2"}, id="call-2"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn("after transient store error"),
        ]
    )

    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, _):
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(
                AgentSpec(name="worker", model="scripted-model"),
                tools=[tool_a, tool_b],
                tool_policy=_PolicyFn(
                    lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))
                ),
            )
            sid = uuid4().hex
            if fail_at == "second_block":
                original_append = store.append_event
                blocked_attempts = 0

                async def fail_second_block(session_id: str, event):
                    nonlocal blocked_attempts
                    if event.type is EventType.TOOL_CALL_BLOCKED:
                        blocked_attempts += 1
                        if blocked_attempts == 2:
                            raise RuntimeError("transient append failure")
                    return await original_append(session_id, event)

                monkeypatch.setattr(store, "append_event", fail_second_block)
            else:
                original_publish = store.publish_runtime_publication
                failed_once = False

                async def fail_publish_once(session_id: str, *args: Any, **kwargs: Any):
                    nonlocal failed_once
                    pub_request = args[0] if args else kwargs["request"]
                    if not failed_once and pub_request.kind == "tool-round":
                        failed_once = True
                        raise RuntimeError("transient publish failure")
                    return await original_publish(session_id, *args, **kwargs)

                monkeypatch.setattr(store, "publish_runtime_publication", fail_publish_once)

            first_events = await _collect(
                app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=sid,
                        messages=[Message.text("user", "Run both.")],
                    )
                )
            )
            failed_session = await store.load(sid)
            failed_checkpoint = await store.load_checkpoint(sid)
            assert failed_session is not None and failed_session.status is SessionStatus.FAILED
            assert "pending_tool_round" in (failed_checkpoint or {})
            assert failed_checkpoint["pending_tool_round"]["policy_state"] == "unplanned"

            resumed_events = await _collect(
                app.resume(
                    ResumeRequest(
                        session_id=sid,
                        messages=[Message.text("user", "Continue after transient failure.")],
                    )
                )
            )
            resumed_session = await store.load(sid)
            resumed_checkpoint = await store.load_checkpoint(sid)
            all_events = await store.load_events(sid)
            return first_events, resumed_events, resumed_session, resumed_checkpoint, all_events

    first_events, resumed_events, resumed_session, resumed_checkpoint, all_events = asyncio.run(
        scenario()
    )
    assert any(event.type is EventType.SESSION_FAILED for event in first_events)
    first_blocked = [event for event in first_events if event.type is EventType.TOOL_CALL_BLOCKED]
    resumed_blocked = [
        event for event in resumed_events if event.type is EventType.TOOL_CALL_BLOCKED
    ]
    expected_first = ["first"] if fail_at == "second_block" else ["first", "second"]
    assert [event.tool_name for event in first_blocked] == expected_first
    assert [event.tool_name for event in (*first_blocked, *resumed_blocked)] == [
        "first",
        "second",
    ]
    assert resumed_session is not None and resumed_session.status is SessionStatus.COMPLETED
    assert "pending_tool_round" not in (resumed_checkpoint or {})
    assert "pending_tool_approval" not in (resumed_checkpoint or {})
    assert not [
        event for event in resumed_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    blocked_events = [event for event in all_events if event.type is EventType.TOOL_CALL_BLOCKED]
    assert [event.tool_name for event in blocked_events] == ["first", "second"]
    assert all(event.payload["blocked_by"] == "tool_policy_failed" for event in blocked_events)
    assert tool_a.calls == tool_b.calls == []
    assert len(provider.requests) == 2


@pytest.mark.parametrize("order", ["proposal_first", "exposed_first"])
@pytest.mark.parametrize("unexposed_kind", ["proposal_only", "static_exposure_filter"])
def test_unexposed_sibling_preserves_exposure_refusal_and_hides_arguments_on_policy_failure(
    order: str,
    unexposed_kind: str,
) -> None:
    exposed_tool = _EchoTool("exposed_tool", publish_arguments=True)
    hidden_tool = _EchoTool("hidden_tool", publish_arguments=True)
    hidden_arg_value = "hidden-sibling-payload-value"
    exposed_call = ModelStreamEvent.tool_call(
        name="exposed_tool",
        arguments={"value": "allowed-payload"},
        id="call-exposed",
    )
    hidden_call = ModelStreamEvent.tool_call(
        name="hidden_tool",
        arguments={"value": hidden_arg_value},
        id="call-hidden",
    )
    ordered_calls = (
        [hidden_call, exposed_call] if order == "proposal_first" else [exposed_call, hidden_call]
    )
    provider = ScriptedModelProvider(
        [
            [*ordered_calls, ModelStreamEvent.completed({"finish_reason": "tool_calls"})],
            _reply_turn("after mixed unexposed policy failure"),
        ]
    )
    store = InMemorySessionStore()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    if unexposed_kind == "proposal_only":
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[exposed_tool],
            proposal_tools=[hidden_tool],
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))),
        )
    else:
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[exposed_tool, hidden_tool],
            tool_exposure_policy=StaticToolExposurePolicy(
                profile_id="exposed-only",
                tools=("exposed_tool",),
            ),
            tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))),
        )

    async def scenario():
        sid = uuid4().hex
        first_events = await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Run both.")],
                )
            )
        )
        resumed_events = await _collect(
            app.resume(
                ResumeRequest(
                    session_id=sid,
                    messages=[Message.text("user", "Continue.")],
                )
            )
        )
        all_events = await store.load_events(sid)
        transcript = await store.load_transcript(sid)
        session = await store.load(sid)
        return first_events, resumed_events, all_events, transcript, session

    first_events, resumed_events, all_events, transcript, session = asyncio.run(scenario())

    assert any(event.type is EventType.SESSION_FAILED for event in first_events)
    assert session is not None and session.status is SessionStatus.COMPLETED
    assert not [
        event for event in resumed_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    assert exposed_tool.calls == hidden_tool.calls == []
    assert len(provider.requests) == 2

    blocked_by_name = {
        event.tool_name: event for event in all_events if event.type is EventType.TOOL_CALL_BLOCKED
    }
    assert set(blocked_by_name) == {"exposed_tool", "hidden_tool"}

    hidden_event = blocked_by_name["hidden_tool"]
    assert hidden_event.payload["blocked_by"] == "tool_exposure"
    assert hidden_event.payload["reason"] == "not_exposed_in_request"
    assert hidden_event.payload["arguments_state"] == "unavailable"
    assert "arguments" not in hidden_event.payload
    assert "effective_arguments" not in hidden_event.payload
    assert isinstance(hidden_event.payload.get("profile_id"), str)
    assert len(hidden_event.payload.get("exposure_fingerprint", "")) == 64
    assert hidden_event.payload["result"]["is_error"] is True
    assert hidden_event.payload["result"]["structured"] is None
    assert hidden_arg_value not in repr(hidden_event.payload)
    assert hidden_arg_value not in repr(transcript)

    exposed_event = blocked_by_name["exposed_tool"]
    assert exposed_event.payload["blocked_by"] == "tool_policy_failed"
    assert exposed_event.payload["reason"] == "tool_policy_failed"


@pytest.mark.parametrize("order", ["proposal_first", "exposed_first"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_mid_closure_crash_recovery_preserves_exposure_refusal_for_unexposed_sibling(
    backend: str,
    order: str,
    request,
    sqlite_resources,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exposed_tool = _EchoTool("exposed_tool", publish_arguments=True)
    proposal_tool = _EchoTool("proposal_tool", publish_arguments=True)
    hidden_arg_value = "recovered-hidden-proposal-arg"
    exposed_call = ModelStreamEvent.tool_call(
        name="exposed_tool",
        arguments={"value": "exposed-arg"},
        id="call-exposed",
    )
    proposal_call = ModelStreamEvent.tool_call(
        name="proposal_tool",
        arguments={"value": hidden_arg_value},
        id="call-proposal",
    )
    ordered_calls = (
        [proposal_call, exposed_call]
        if order == "proposal_first"
        else [exposed_call, proposal_call]
    )
    provider_initial = ScriptedModelProvider(
        [[*ordered_calls, ModelStreamEvent.completed({"finish_reason": "tool_calls"})]]
    )
    provider_after_restart = ScriptedModelProvider(
        [_reply_turn("after mixed mid-closure crash recovery")]
    )

    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, reopen):
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider_initial, default=True)
            app.register_agent(
                AgentSpec(name="worker", model="scripted-model"),
                tools=[exposed_tool],
                proposal_tools=[proposal_tool],
                tool_policy=_PolicyFn(
                    lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))
                ),
            )
            sid = uuid4().hex
            original_append = store.append_event
            blocked_seen = 0

            async def crash_after_first_block(session_id: str, event):
                nonlocal blocked_seen
                result = await original_append(session_id, event)
                if event.type is EventType.TOOL_CALL_BLOCKED:
                    blocked_seen += 1
                    if blocked_seen == 1:
                        raise _SimulatedProcessCrash("killed after first mixed blocked event")
                return result

            monkeypatch.setattr(store, "append_event", crash_after_first_block)

            with pytest.raises(_SimulatedProcessCrash):
                await _collect(
                    app.run(
                        RunRequest(
                            agent_name="worker",
                            session_id=sid,
                            messages=[Message.text("user", "Run mixed round.")],
                        )
                    )
                )

            crashed_store = reopen()
            restarted_app = CayuApp(session_store=crashed_store, enable_logging=False)
            restarted_app.register_provider(provider_after_restart, default=True)
            restarted_app.register_agent(
                AgentSpec(name="worker", model="scripted-model"),
                tools=[exposed_tool],
                proposal_tools=[proposal_tool],
                tool_policy=_PolicyFn(
                    lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))
                ),
            )
            await restarted_app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=sid)
            )
            recovered_session = await crashed_store.load(sid)
            recovered_checkpoint = await crashed_store.load_checkpoint(sid)
            recovered_events = await crashed_store.load_events(sid)

            resumed_events = await _collect(
                restarted_app.resume(
                    ResumeRequest(
                        session_id=sid,
                        messages=[Message.text("user", "Continue after mixed crash.")],
                    )
                )
            )
            resumed_session = await crashed_store.load(sid)
            final_events = await crashed_store.load_events(sid)
            transcript = await crashed_store.load_transcript(sid)
            return (
                recovered_session,
                recovered_checkpoint,
                recovered_events,
                resumed_events,
                resumed_session,
                final_events,
                transcript,
            )

    (
        recovered_session,
        recovered_checkpoint,
        recovered_events,
        resumed_events,
        resumed_session,
        final_events,
        transcript,
    ) = asyncio.run(scenario())

    assert recovered_session is not None and recovered_session.status is SessionStatus.INTERRUPTED
    assert "pending_tool_round" not in (recovered_checkpoint or {})
    assert "pending_tool_approval" not in (recovered_checkpoint or {})
    assert not [
        event for event in recovered_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    assert not [
        event for event in resumed_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    assert resumed_session is not None and resumed_session.status is SessionStatus.COMPLETED
    assert exposed_tool.calls == proposal_tool.calls == []
    assert len(provider_after_restart.requests) == 1

    blocked_by_name = {
        event.tool_name: event
        for event in final_events
        if event.type is EventType.TOOL_CALL_BLOCKED
    }
    assert set(blocked_by_name) == {"exposed_tool", "proposal_tool"}

    proposal_event = blocked_by_name["proposal_tool"]
    assert proposal_event.payload["blocked_by"] == "tool_exposure"
    assert proposal_event.payload["reason"] == "not_exposed_in_request"
    assert proposal_event.payload["arguments_state"] == "unavailable"
    assert "arguments" not in proposal_event.payload
    assert "effective_arguments" not in proposal_event.payload
    assert hidden_arg_value not in repr(proposal_event.payload)
    assert hidden_arg_value not in repr(transcript)

    exposed_event = blocked_by_name["exposed_tool"]
    assert exposed_event.payload["blocked_by"] == "tool_policy_failed"
    assert exposed_event.payload["reason"] == "tool_policy_failed"


@pytest.mark.parametrize("backend", BACKENDS)
def test_transient_error_on_first_blocked_event_single_call_round_recovers_without_approval(
    backend: str,
    request,
    sqlite_resources,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _EchoTool("only")
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="only", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn("after first blocked append failure"),
        ]
    )

    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, _):
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(
                AgentSpec(name="worker", model="scripted-model"),
                tools=[tool],
                tool_policy=_PolicyFn(
                    lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))
                ),
            )
            sid = uuid4().hex
            original_append = store.append_event
            failed_once = False

            async def fail_first_block_once(session_id: str, event):
                nonlocal failed_once
                if event.type is EventType.TOOL_CALL_BLOCKED and not failed_once:
                    failed_once = True
                    raise RuntimeError("transient first blocked append failure")
                return await original_append(session_id, event)

            monkeypatch.setattr(store, "append_event", fail_first_block_once)

            first_events = await _collect(
                app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=sid,
                        messages=[Message.text("user", "Run tool.")],
                    )
                )
            )
            failed_session = await store.load(sid)
            failed_checkpoint = await store.load_checkpoint(sid)
            failed_blocked = [
                event
                for event in await store.load_events(sid)
                if event.type is EventType.TOOL_CALL_BLOCKED
            ]

            resumed_events = await _collect(
                app.resume(
                    ResumeRequest(
                        session_id=sid,
                        messages=[Message.text("user", "Continue after first append failure.")],
                    )
                )
            )
            resumed_session = await store.load(sid)
            resumed_checkpoint = await store.load_checkpoint(sid)
            all_events = await store.load_events(sid)
            return (
                first_events,
                failed_session,
                failed_checkpoint,
                failed_blocked,
                resumed_events,
                resumed_session,
                resumed_checkpoint,
                all_events,
            )

    (
        first_events,
        failed_session,
        failed_checkpoint,
        failed_blocked,
        resumed_events,
        resumed_session,
        resumed_checkpoint,
        all_events,
    ) = asyncio.run(scenario())

    assert any(event.type is EventType.SESSION_FAILED for event in first_events)
    assert failed_session is not None and failed_session.status is SessionStatus.FAILED
    assert failed_blocked == []
    assert "pending_tool_round" in (failed_checkpoint or {})
    assert failed_checkpoint["pending_tool_round"]["policy_state"] == "unplanned"

    assert resumed_session is not None and resumed_session.status is SessionStatus.COMPLETED
    assert "pending_tool_round" not in (resumed_checkpoint or {})
    assert "pending_tool_approval" not in (resumed_checkpoint or {})
    assert not [
        event for event in resumed_events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
    ]
    assert failed_checkpoint["pending_tool_round"].get("tool_policy_failure_closure") is True
    blocked_events = [event for event in all_events if event.type is EventType.TOOL_CALL_BLOCKED]
    assert [event.tool_name for event in blocked_events] == ["only"]
    assert blocked_events[0].payload["blocked_by"] == "tool_policy_failed"
    assert tool.calls == []
    assert len(provider.requests) == 2


def test_ambiguous_unplanned_checkpoint_without_closure_intent_still_fails_closed_to_approval() -> (
    None
):
    tool = _EchoTool("only")
    provider_initial = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(name="only", arguments={"value": "1"}, id="call-1"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
        ]
    )
    provider_after_restart = ScriptedModelProvider([_reply_turn("should not reach model")])
    store = InMemorySessionStore()

    async def scenario():
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider_initial, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(
                lambda _req: (_ for _ in ()).throw(
                    _SimulatedProcessCrash("process died during policy evaluation")
                )
            ),
        )
        sid = uuid4().hex
        with pytest.raises(_SimulatedProcessCrash):
            await _collect(
                app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=sid,
                        messages=[Message.text("user", "Run tool.")],
                    )
                )
            )
        crashed_checkpoint = await store.load_checkpoint(sid)
        assert crashed_checkpoint is not None and "pending_tool_round" in crashed_checkpoint
        assert "tool_policy_failure_closure" not in crashed_checkpoint["pending_tool_round"]

        restarted_app = CayuApp(session_store=store, enable_logging=False)
        restarted_app.register_provider(provider_after_restart, default=True)
        restarted_app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[tool],
            tool_policy=_PolicyFn(lambda _req: ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)),
        )
        await restarted_app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=sid)
        )
        recovered_session = await store.load(sid)
        recovered_checkpoint = await store.load_checkpoint(sid)
        recovered_events = await store.load_events(sid)
        return recovered_session, recovered_checkpoint, recovered_events

    recovered_session, recovered_checkpoint, recovered_events = asyncio.run(scenario())
    assert recovered_session is not None and recovered_session.status is SessionStatus.INTERRUPTED
    assert "pending_tool_approval" in (recovered_checkpoint or {})
    assert any(event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED for event in recovered_events)
    assert tool.calls == []
    assert provider_after_restart.requests == []


def test_search_tools_runtime_sibling_stays_policy_failure_not_unexposed() -> None:
    exposed_tool = _EchoTool("exposed_tool", publish_arguments=True)
    hidden_tool = _EchoTool("hidden_tool", publish_arguments=True)
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    name=SEARCH_TOOLS_NAME,
                    arguments={"query": "exposed"},
                    id="call-search",
                ),
                ModelStreamEvent.tool_call(
                    name="exposed_tool",
                    arguments={"value": "hello"},
                    id="call-exposed",
                ),
                ModelStreamEvent.tool_call(
                    name="hidden_tool",
                    arguments={"value": "secret-hidden-arg"},
                    id="call-hidden",
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _reply_turn("after search_tools mixed policy failure"),
        ]
    )
    store = InMemorySessionStore()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="worker", model="scripted-model"),
        tools=[exposed_tool, hidden_tool],
        tool_exposure_policy=StaticToolExposurePolicy(
            profile_id="exposed-only",
            tools=("exposed_tool",),
        ),
        tool_discovery_mode=ToolDiscoveryMode.SEARCH_TOOLS,
        tool_policy=_PolicyFn(lambda _req: (_ for _ in ()).throw(RuntimeError("policy boom"))),
    )

    async def scenario():
        sid = uuid4().hex
        await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=sid,
                    messages=[Message.text("user", "Search and call.")],
                )
            )
        )
        return await store.load_events(sid)

    all_events = asyncio.run(scenario())
    blocked_by_name = {
        event.tool_name: event for event in all_events if event.type is EventType.TOOL_CALL_BLOCKED
    }
    assert set(blocked_by_name) == {SEARCH_TOOLS_NAME, "exposed_tool", "hidden_tool"}
    assert blocked_by_name[SEARCH_TOOLS_NAME].payload["blocked_by"] == "tool_policy_failed"
    assert blocked_by_name["exposed_tool"].payload["blocked_by"] == "tool_policy_failed"
    assert blocked_by_name["hidden_tool"].payload["blocked_by"] == "tool_exposure"
    assert blocked_by_name["hidden_tool"].payload["reason"] == "not_exposed_in_request"
    assert blocked_by_name["hidden_tool"].payload["arguments_state"] == "unavailable"
    assert "arguments" not in blocked_by_name["hidden_tool"].payload


def test_pending_tool_round_policy_failure_closure_serialization_and_validation() -> None:
    base_payload: dict[str, Any] = {
        "tool_round_id": f"tround_{uuid4().hex}",
        "model_step_id": f"mstep_{uuid4().hex}",
        "model_attempt_id": f"matt_{uuid4().hex}",
        "agent_name": "worker",
        "tool_calls": [
            {
                "tool_call_id": "call-1",
                "tool_name": "echo",
                "arguments": {"value": "1"},
                "policy_evidence": "unplanned",
            }
        ],
        "policy_state": "unplanned",
        "policy_context_version": 1,
    }
    deserialized = PendingToolRound.model_validate(base_payload)
    assert deserialized.tool_policy_failure_closure is None
    assert "tool_policy_failure_closure" not in deserialized.model_dump(mode="json")

    closing = deserialized.model_copy(update={"tool_policy_failure_closure": True})
    assert closing.model_dump(mode="json")["tool_policy_failure_closure"] is True

    planned_payload = {
        **base_payload,
        "policy_state": "planned",
        "tool_policy_failure_closure": True,
        "tool_calls": [
            {
                "tool_call_id": "call-1",
                "tool_name": "echo",
                "arguments": {"value": "1"},
                "policy_evidence": "authoritative",
                "policy_decision": "allow",
            }
        ],
    }
    with pytest.raises(ValueError, match="unplanned pending tool round"):
        PendingToolRound.model_validate(planned_payload)
