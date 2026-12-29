"""Tests for preserving validated paid answers when post-completion stream cleanup fails."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import BaseModel
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    _reopen_store,
)
from tests.core.session_store_conformance.support import (
    conformance_postgres_dsn as conformance_postgres_dsn,
)
from tests.core.test_model_completion_executor_publication import _create_model_run
from tests.core.test_provider_operation_cursor_recovery import (
    _CursorReplayAdapter,
    _CursorReplayProvider,
    _stage_partial_operation,
)

import cayu.providers.bedrock as bedrock_module
from cayu import (
    AgentSpec,
    CayuApp,
    Event,
    EventType,
    Message,
    RunRequest,
)
from cayu.configuration import CayuConfig, RunDefaults
from cayu.context import StructuredOutputSpec, StructuredOutputStrategy
from cayu.context.base import _compaction_model_completed_payload, _provider_completed_metadata
from cayu.context.structured_output import STRUCTURED_OUTPUT_TOOL_NAME
from cayu.execution_units import new_model_step_identity
from cayu.providers import (
    BedrockProvider,
    HttpxOpenAITransport,
    ModelProvider,
    ModelProviderError,
    ModelRequest,
    ModelStreamEvent,
    OpenAIProvider,
    ProviderOperationAdapter,
    ProviderOperationConnection,
    ProviderOperationMode,
    ProviderOperationRecoveryMetadata,
    ProviderOperationSnapshot,
    ProviderOperationStartRequest,
    ProviderOperationState,
    ProviderOperationStatus,
    ProviderStreamDeadlines,
    RetryPolicy,
)
from cayu.providers._credential_boundary import (
    ProviderStreamCleanupError,
    aclosing_provider_stream,
    is_cleanup_only_provider_stream_error,
)
from cayu.runtime._event_projection import prepare_new_runtime_event, project_runtime_event
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tools import Tool, ToolContext, ToolResult, ToolSpec
from cayu.vaults import SecretRedactor


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def cleanup_store_case(
    request: pytest.FixtureRequest, tmp_path: Any
) -> tuple[str, Any, str | None]:
    if request.param == "postgres":
        if not os.environ.get("CAYU_TEST_POSTGRES_DSN") and os.environ.get(
            "CAYU_REQUIRE_POSTGRES_TESTS", ""
        ).strip().lower() not in {"1", "true", "yes", "on"}:
            pytest.skip("Set CAYU_TEST_POSTGRES_DSN to run PostgreSQL cleanup tests.")
        return request.param, tmp_path, request.getfixturevalue("conformance_postgres_dsn")
    return request.param, tmp_path, None


async def _collect_run_events(app: CayuApp, request: RunRequest) -> list[Event]:
    return [event async for event in app.run(request)]


def _assistant_text(message: Message) -> str:
    return "".join(getattr(part, "text", "") for part in message.content)


class _ClosingEvents:
    def __init__(
        self,
        events: list[ModelStreamEvent],
        *,
        close_error: BaseException | None = None,
        post_events_error: BaseException | None = None,
        block_after_events: bool = False,
        on_close: Any = None,
    ) -> None:
        self._events = list(events)
        self._index = 0
        self._close_error = close_error
        self._post_events_error = post_events_error
        self._block_after_events = block_after_events
        self._on_close = on_close
        self.closed = False
        self.close_calls = 0

    def __aiter__(self) -> _ClosingEvents:
        return self

    async def __anext__(self) -> ModelStreamEvent:
        if self._index < len(self._events):
            item = self._events[self._index]
            self._index += 1
            return item
        if self._post_events_error is not None:
            error = self._post_events_error
            self._post_events_error = None
            raise error
        if self._block_after_events:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.closed = True
        self.close_calls += 1
        if self._on_close is not None:
            await self._on_close()
        if self._close_error is not None:
            raise self._close_error


class _ScriptedSyncProvider(ModelProvider):
    name = "scripted-sync-cleanup"

    def __init__(self, turns: list[AsyncIterator[ModelStreamEvent]]) -> None:
        self._turns = list(turns)
        self.calls = 0

    def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        del request
        index = self.calls
        self.calls += 1
        return self._turns[index]


class _RecordEffectTool(Tool):
    spec = ToolSpec(
        name="record_effect",
        description="Record a synthetic tool effect.",
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        max_terminal_payload_bytes=256,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:post-completion-cleanup:record-effect",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    def __init__(self) -> None:
        self.observed: list[str] = []

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        del ctx
        value = str(args["value"])
        self.observed.append(value)
        return ToolResult(content=f"recorded:{value}")


class _BackgroundCleanupAdapter(_CursorReplayAdapter):
    def __init__(
        self,
        *,
        start_events: _ClosingEvents | None = None,
        reconnect_events: _ClosingEvents | None = None,
    ) -> None:
        super().__init__()
        self.initial_state = ProviderOperationState(
            operation_id="op_bg_cleanup_1",
            stream_protocol="responses-v1",
            recovery_metadata=ProviderOperationRecoveryMetadata(
                cursor=0,
                opaque={"token": "start"},
            ),
        )
        self.start_events = start_events
        self.reconnect_events = reconnect_events
        self.start_calls = 0
        self.reconnect_calls: list[ProviderOperationState] = []

    async def start(self, request: ProviderOperationStartRequest) -> ProviderOperationConnection:
        del request
        self.start_calls += 1
        assert self.start_events is not None
        return ProviderOperationConnection(
            state=self.initial_state,
            status=ProviderOperationStatus.IN_PROGRESS,
            events=self.start_events,
        )

    async def retrieve(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        raise AssertionError(f"unexpected retrieve for {state.operation_id}")

    async def reconnect(self, state: ProviderOperationState) -> ProviderOperationConnection:
        self.reconnect_calls.append(state)
        assert self.reconnect_events is not None
        return ProviderOperationConnection(
            state=state,
            status=ProviderOperationStatus.IN_PROGRESS,
            events=self.reconnect_events,
        )

    async def cancel(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        raise AssertionError(f"unexpected cancel for {state.operation_id}")


class _BackgroundCleanupProvider(_CursorReplayProvider):
    name = "scripted-bg-cleanup"

    def __init__(self, adapter: _BackgroundCleanupAdapter) -> None:
        self.adapter = adapter

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:post-completion-cleanup:background",
            behavior_version="1",
            implementation_version="1",
        )

    @property
    def provider_operation_mode(self) -> ProviderOperationMode:
        return ProviderOperationMode.BACKGROUND

    @property
    def provider_operations(self) -> ProviderOperationAdapter:
        return self.adapter

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        raise AssertionError(f"background provider must not stream synchronously: {request.model}")
        yield  # pragma: no cover


def test_live_sync_preserves_answer_and_tool_round_on_post_completion_close_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        secret_detail = "secret-close-token-do-not-log"
        turn_one = _ClosingEvents(
            [
                ModelStreamEvent.tool_call(
                    id="call_1", name="record_effect", arguments={"value": "paid-step"}
                ),
                ModelStreamEvent.completed(
                    {
                        "finish_reason": "tool_calls",
                        "usage": {"input_tokens": 5, "output_tokens": 3},
                    }
                ),
            ],
            close_error=RuntimeError(secret_detail),
        )
        turn_two = _ClosingEvents(
            [
                ModelStreamEvent.text_delta("All done."),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 7, "output_tokens": 2}}
                ),
            ],
            close_error=RuntimeError(secret_detail),
        )
        provider = _ScriptedSyncProvider([turn_one, turn_two])
        tool = _RecordEffectTool()
        store = InMemorySessionStore()
        app = CayuApp(
            session_store=store,
            enable_logging=False,
            config=CayuConfig(
                run=RunDefaults(retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0))
            ),
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[tool])

        with caplog.at_level(logging.WARNING, logger="cayu.runtime._live_model_attempt"):
            events = await _collect_run_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_sync_tool_cleanup_preserve",
                    messages=[Message.text("user", "do the work")],
                ),
            )

        assert provider.calls == 2
        assert turn_one.closed and turn_two.closed
        assert tool.observed == ["paid-step"]
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert EventType.MODEL_RETRY not in {event.type for event in events}
        assert EventType.MODEL_ERROR not in {event.type for event in events}
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 2
        assert all(event.payload.get("stream_cleanup_failed") is True for event in completed)
        assert completed[0].payload["step_classification"]["type"] == "continue"
        assert completed[1].payload["step_classification"]["type"] == "final"
        transcript = await store.load_transcript("sess_sync_tool_cleanup_preserve")
        assert transcript[-1].role == "assistant"
        assert _assistant_text(transcript[-1]) == "All done."
        assert len(caplog.records) >= 2
        assert all(secret_detail not in record.getMessage() for record in caplog.records)

    asyncio.run(scenario())


def test_bedrock_preserves_answer_on_post_completion_close_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        raw_stream_events = [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "bedrock paid"}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "end_turn"}},
            {
                "metadata": {
                    "usage": {"inputTokens": 4, "outputTokens": 2, "totalTokens": 6},
                }
            },
        ]

        class _ClosingRawBedrockStream:
            def __init__(self) -> None:
                self._items = iter(raw_stream_events)
                self.closed = False

            def __aiter__(self) -> _ClosingRawBedrockStream:
                return self

            async def __anext__(self) -> dict[str, Any]:
                try:
                    return next(self._items)
                except StopIteration:
                    raise StopAsyncIteration from None

            async def aclose(self) -> None:
                self.closed = True
                raise RuntimeError("synthetic bedrock socket close failure")

        raw_stream = _ClosingRawBedrockStream()
        monkeypatch.setattr(
            bedrock_module,
            "_boto3_stream_events",
            lambda *_args, **_kwargs: raw_stream,
        )

        class _DummyClient:
            meta = SimpleNamespace(region_name="us-east-1")

        provider = BedrockProvider(client=_DummyClient(), region_name="us-east-1")
        store = InMemorySessionStore()
        app = CayuApp(
            session_store=store,
            enable_logging=False,
            config=CayuConfig(
                run=RunDefaults(retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0))
            ),
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="us.anthropic.claude-sonnet-4-6-v1"))

        events = await _collect_run_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_bedrock_post_completion_close",
                messages=[Message.text("user", "hello")],
            ),
        )

        assert raw_stream.closed is True
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert EventType.MODEL_RETRY not in {event.type for event in events}
        assert EventType.MODEL_ERROR not in {event.type for event in events}
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload.get("stream_cleanup_failed") is True
        transcript = await store.load_transcript("sess_bedrock_post_completion_close")
        assert [message.role for message in transcript] == ["user", "assistant"]
        assert _assistant_text(transcript[-1]) == "bedrock paid"

    asyncio.run(scenario())


def test_live_background_preserves_answer_on_post_completion_close_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        secret_detail = "secret-bg-close-detail"
        start_events = _ClosingEvents(
            [
                ModelStreamEvent.text_delta(
                    "paid background answer",
                    recovery_metadata={"cursor": 1, "opaque": {"token": "delta"}},
                ),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 3, "output_tokens": 2}},
                    recovery_metadata={"cursor": 2, "opaque": {"token": "terminal"}},
                ),
            ],
            close_error=RuntimeError(secret_detail),
            block_after_events=True,
        )
        adapter = _BackgroundCleanupAdapter(start_events=start_events)
        provider = _BackgroundCleanupProvider(adapter)
        store = InMemorySessionStore()
        app = CayuApp(
            session_store=store,
            enable_logging=False,
            config=CayuConfig(
                run=RunDefaults(retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0))
            ),
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        with caplog.at_level(logging.WARNING, logger="cayu.runtime._live_model_attempt"):
            events = await _collect_run_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_bg_cleanup_preserve",
                    messages=[Message.text("user", "hello")],
                ),
            )

        assert adapter.start_calls == 1
        assert start_events.closed is True
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert EventType.MODEL_RETRY not in {event.type for event in events}
        assert EventType.MODEL_ERROR not in {event.type for event in events}
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "final"
        assert completed[0].payload.get("stream_cleanup_failed") is True
        transcript = await store.load_transcript("sess_bg_cleanup_preserve")
        assert [message.role for message in transcript] == ["user", "assistant"]
        assert _assistant_text(transcript[-1]) == "paid background answer"
        assert len(caplog.records) >= 1
        assert all(secret_detail not in record.getMessage() for record in caplog.records)

    asyncio.run(scenario())


def test_offline_recovery_preserves_answer_on_post_completion_close_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        secret_detail = "secret-recovery-close-detail"
        store = InMemorySessionStore()
        reconnect_stream = _ClosingEvents(
            [
                ModelStreamEvent.text_delta(
                    "lo",
                    recovery_metadata={"cursor": 2, "opaque": {"token": "after-lo"}},
                ),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 3, "output_tokens": 2}},
                    recovery_metadata={"cursor": 3, "opaque": {"token": "terminal"}},
                ),
            ],
            close_error=RuntimeError(secret_detail),
            block_after_events=True,
        )
        adapter = _BackgroundCleanupAdapter(reconnect_events=reconnect_stream)
        provider = _BackgroundCleanupProvider(adapter)
        session_id = "sess_offline_recovery_cleanup_preserve"
        await _stage_partial_operation(
            store,
            session_id=session_id,
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        with caplog.at_level(
            logging.WARNING, logger="cayu.runtime._provider_operation_recovery_owner"
        ):
            outcome = await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )

        assert outcome.status is SessionStatus.INTERRUPTED
        assert len(adapter.reconnect_calls) == 1
        assert reconnect_stream.closed is True
        stored = await store.load_events(session_id)
        completed = [event for event in stored if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "final"
        assert completed[0].payload.get("stream_cleanup_failed") is True
        assert EventType.PROVIDER_OPERATION_RECONCILED in {event.type for event in stored}
        transcript = await store.load_transcript(session_id)
        assert [message.role for message in transcript] == ["user", "assistant"]
        assert _assistant_text(transcript[-1]) == "hello"
        assert len(caplog.records) >= 1
        assert all(secret_detail not in record.getMessage() for record in caplog.records)

    asyncio.run(scenario())


def test_offline_recovery_preserves_tool_round_on_post_completion_close_failure() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        tool = _RecordEffectTool()
        reconnect_stream = _ClosingEvents(
            [
                ModelStreamEvent.tool_call(
                    id="call_rec_1",
                    name="record_effect",
                    arguments={"value": "recovered-tool"},
                    recovery_metadata={"cursor": 2, "opaque": {"token": "tool"}},
                ),
                ModelStreamEvent.completed(
                    {
                        "finish_reason": "tool_calls",
                        "usage": {"input_tokens": 4, "output_tokens": 2},
                    },
                    recovery_metadata={"cursor": 3, "opaque": {"token": "terminal"}},
                ),
            ],
            close_error=RuntimeError("reconnect close failed"),
            block_after_events=True,
        )
        adapter = _BackgroundCleanupAdapter(reconnect_events=reconnect_stream)
        provider = _BackgroundCleanupProvider(adapter)
        session_id = "sess_offline_recovery_tool_cleanup_preserve"
        await _stage_partial_operation(
            store,
            session_id=session_id,
            provider=provider,
            tools=(tool,),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[tool])

        outcome = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        assert IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND in outcome.actions
        assert reconnect_stream.closed is True
        stored = await store.load_events(session_id)
        completed = [event for event in stored if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "continue"
        assert completed[0].payload.get("stream_cleanup_failed") is True
        assert EventType.PROVIDER_OPERATION_RECONCILED in {event.type for event in stored}

    asyncio.run(scenario())


def test_direct_provider_stream_caller_still_receives_cleanup_error() -> None:
    async def scenario() -> None:
        stream = _ClosingEvents(
            [
                ModelStreamEvent.text_delta("hello"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
            close_error=RuntimeError("close failed"),
        )
        provider = _ScriptedSyncProvider([stream])
        received: list[ModelStreamEvent] = []
        with pytest.raises(ProviderStreamCleanupError) as raised:
            async with aclosing_provider_stream(
                provider.stream(ModelRequest(model="fake-model", messages=[]))
            ) as events:
                async for event in events:
                    assert isinstance(event, ModelStreamEvent)
                    received.append(event)
        assert len(received) == 2
        assert is_cleanup_only_provider_stream_error(raised.value) is True

    asyncio.run(scenario())


def test_nested_double_close_failure_preserves_cleanup_only_classification() -> None:
    async def scenario() -> None:
        inner = _ClosingEvents(
            [
                ModelStreamEvent.text_delta("nested paid"),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 2, "output_tokens": 2}}
                ),
            ],
            close_error=RuntimeError("inner close failed"),
        )

        class _OuterFailingStream:
            def __init__(self) -> None:
                self.outer_closed = False
                self._gen: AsyncIterator[ModelStreamEvent] | None = None

            def __aiter__(self) -> _OuterFailingStream:
                return self

            async def _iterate(self) -> AsyncIterator[ModelStreamEvent]:
                async with aclosing_provider_stream(inner) as inner_events:
                    async for event in inner_events:
                        assert isinstance(event, ModelStreamEvent)
                        yield event

            async def __anext__(self) -> ModelStreamEvent:
                if self._gen is None:
                    self._gen = self._iterate()
                return await anext(self._gen)

            async def aclose(self) -> None:
                self.outer_closed = True
                if self._gen is not None:
                    close = getattr(self._gen, "aclose", None)
                    if callable(close):
                        await close()
                raise RuntimeError("outer close failed")

        outer = _OuterFailingStream()

        class _NestedProvider(ModelProvider):
            name = "nested-double-close"

            def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
                del request
                return outer

        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(_NestedProvider(), default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = await _collect_run_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_nested_double_close",
                messages=[Message.text("user", "hi")],
            ),
        )

        assert inner.closed is True
        assert outer.outer_closed is True
        assert events[-1].type is EventType.SESSION_COMPLETED
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload.get("stream_cleanup_failed") is True
        transcript = await store.load_transcript("sess_nested_double_close")
        assert _assistant_text(transcript[-1]) == "nested paid"

    asyncio.run(scenario())


def test_compound_operation_and_cleanup_failure_still_drops_answer() -> None:
    async def scenario() -> None:
        stream = _ClosingEvents(
            [
                ModelStreamEvent.text_delta("must be dropped"),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 3, "output_tokens": 2}}
                ),
            ],
            post_events_error=RuntimeError("post-completion read error"),
            close_error=RuntimeError("close also failed"),
        )
        provider = _ScriptedSyncProvider([stream])
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = await _collect_run_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_compound_op_and_cleanup_failure",
                messages=[Message.text("user", "hi")],
            ),
        )

        assert stream.closed is True
        assert events[-1].type is EventType.SESSION_FAILED
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "failed"
        transcript = await store.load_transcript("sess_compound_op_and_cleanup_failure")
        assert [message.role for message in transcript] == ["user"]

    asyncio.run(scenario())


def test_forged_provider_stream_cleanup_error_from_anext_still_drops_answer() -> None:
    async def scenario() -> None:
        forged = ProviderStreamCleanupError(
            "Provider stream cleanup failed.",
            provider="forged",
            error_type="ProviderStreamCleanupError",
            retryable=False,
        )
        assert is_cleanup_only_provider_stream_error(forged) is False
        stream = _ClosingEvents(
            [
                ModelStreamEvent.text_delta("forged answer"),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 3, "output_tokens": 2}}
                ),
            ],
            post_events_error=forged,
        )
        provider = _ScriptedSyncProvider([stream])
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = await _collect_run_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_forged_cleanup_error",
                messages=[Message.text("user", "hi")],
            ),
        )

        assert events[-1].type is EventType.SESSION_FAILED
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "failed"
        transcript = await store.load_transcript("sess_forged_cleanup_error")
        assert [message.role for message in transcript] == ["user"]

    asyncio.run(scenario())


def test_forged_stream_cleanup_failed_payload_key_is_stripped_on_clean_close() -> None:
    async def scenario() -> None:
        stream = _ClosingEvents(
            [
                ModelStreamEvent.text_delta("clean close"),
                ModelStreamEvent.completed(
                    {
                        "finish_reason": "stop",
                        "stream_cleanup_failed": True,
                        "usage": {"input_tokens": 2, "output_tokens": 1},
                    }
                ),
            ],
        )
        provider = _ScriptedSyncProvider([stream])
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = await _collect_run_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_forged_payload_flag",
                messages=[Message.text("user", "hi")],
            ),
        )

        assert events[-1].type is EventType.SESSION_COMPLETED
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert "stream_cleanup_failed" not in completed[0].payload

    asyncio.run(scenario())


def test_trailing_event_after_completed_plus_close_failure_still_drops_answer() -> None:
    async def scenario() -> None:
        stream = _ClosingEvents(
            [
                ModelStreamEvent.text_delta("answer"),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 3, "output_tokens": 1}}
                ),
                ModelStreamEvent.text_delta("illegal trailing delta"),
            ],
            close_error=RuntimeError("close failed after trailing event"),
        )
        provider = _ScriptedSyncProvider([stream])
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = await _collect_run_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_trailing_event_and_close_failure",
                messages=[Message.text("user", "hi")],
            ),
        )

        assert stream.closed is True
        assert events[-1].type is EventType.SESSION_FAILED
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "failed"
        assert completed[0].payload.get("stream_cleanup_failed") is True
        transcript = await store.load_transcript("sess_trailing_event_and_close_failure")
        assert [message.role for message in transcript] == ["user"]

    asyncio.run(scenario())


def test_invalid_transcript_plus_close_failure_keeps_validation_failure_authoritative() -> None:
    async def scenario() -> None:
        stream = _ClosingEvents(
            [
                ModelStreamEvent.tool_call(
                    id="dup_call", name="record_effect", arguments={"value": "a"}
                ),
                ModelStreamEvent.tool_call(
                    id="dup_call", name="record_effect", arguments={"value": "b"}
                ),
                ModelStreamEvent.completed(
                    {
                        "finish_reason": "tool_calls",
                        "usage": {"input_tokens": 3, "output_tokens": 2},
                    }
                ),
            ],
            close_error=RuntimeError("close failed after invalid transcript"),
        )
        provider = _ScriptedSyncProvider([stream])
        tool = _RecordEffectTool()
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[tool])

        events = await _collect_run_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_invalid_transcript_and_close_failure",
                messages=[Message.text("user", "hi")],
            ),
        )

        assert stream.closed is True
        assert tool.observed == []
        assert events[-1].type is EventType.SESSION_FAILED
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "failed"
        assert completed[0].payload.get("stream_cleanup_failed") is True
        assert completed[0].payload.get("completion_outcome") == "invalid_transcript_state"
        transcript = await store.load_transcript("sess_invalid_transcript_and_close_failure")
        assert [message.role for message in transcript] == ["user"]

    asyncio.run(scenario())


def test_structured_output_validation_still_runs_after_post_completion_close_failure() -> None:
    class _AnswerSchema(BaseModel):
        answer: int

    async def scenario() -> None:
        stream = _ClosingEvents(
            [
                ModelStreamEvent.tool_call(
                    id="so_call_1",
                    name=STRUCTURED_OUTPUT_TOOL_NAME,
                    arguments={"answer": "not-an-int"},
                ),
                ModelStreamEvent.completed(
                    {
                        "finish_reason": "tool_calls",
                        "usage": {"input_tokens": 3, "output_tokens": 2},
                    }
                ),
            ],
            close_error=RuntimeError("close failed before structured output check"),
        )
        provider = _ScriptedSyncProvider([stream])
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = await _collect_run_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_structured_output_after_close_failure",
                messages=[Message.text("user", "give a number")],
                structured_output=StructuredOutputSpec(
                    json_schema=_AnswerSchema.model_json_schema(),
                    strategy=StructuredOutputStrategy.TOOL,
                    max_retries=0,
                ),
            ),
        )

        assert stream.closed is True
        assert events[-1].type is EventType.SESSION_FAILED
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload.get("stream_cleanup_failed") is True

    asyncio.run(scenario())


def test_caller_cancellation_during_background_aclose_remains_authoritative() -> None:
    async def scenario() -> None:
        close_started = asyncio.Event()
        release_close = asyncio.Event()

        async def block_close() -> None:
            close_started.set()
            await release_close.wait()

        start_events = _ClosingEvents(
            [
                ModelStreamEvent.text_delta(
                    "answer during cancel",
                    recovery_metadata={"cursor": 1, "opaque": {"token": "delta"}},
                ),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 3, "output_tokens": 2}},
                    recovery_metadata={"cursor": 2, "opaque": {"token": "terminal"}},
                ),
            ],
            close_error=RuntimeError("close error under cancellation"),
            block_after_events=True,
            on_close=block_close,
        )
        adapter = _BackgroundCleanupAdapter(start_events=start_events)
        provider = _BackgroundCleanupProvider(adapter)
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        session_id = "sess_bg_cancel_during_aclose"

        async def run_session() -> None:
            async for _ in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "hello")],
                )
            ):
                pass

        task = asyncio.create_task(run_session())
        await asyncio.wait_for(close_started.wait(), timeout=5.0)
        task.cancel("caller cancelled during close")
        release_close.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        stored = await store.load_events(session_id)
        completed = [event for event in stored if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "failed"
        transcript = await store.load_transcript(session_id)
        assert [message.role for message in transcript] == ["user"]

    asyncio.run(scenario())


def test_caller_cancellation_during_offline_recovery_aclose_remains_authoritative() -> None:
    async def scenario() -> None:
        close_started = asyncio.Event()
        close_owner: list[asyncio.Task[Any] | None] = [None]
        release_close = asyncio.Event()

        async def block_close() -> None:
            close_owner[0] = asyncio.current_task()
            close_started.set()
            await release_close.wait()

        store = InMemorySessionStore()
        reconnect_stream = _ClosingEvents(
            [
                ModelStreamEvent.text_delta(
                    "lo",
                    recovery_metadata={"cursor": 2, "opaque": {"token": "after-lo"}},
                ),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 3, "output_tokens": 2}},
                    recovery_metadata={"cursor": 3, "opaque": {"token": "terminal"}},
                ),
            ],
            close_error=RuntimeError("reconnect close error under cancellation"),
            block_after_events=True,
            on_close=block_close,
        )
        adapter = _BackgroundCleanupAdapter(reconnect_events=reconnect_stream)
        provider = _BackgroundCleanupProvider(adapter)
        session_id = "sess_recovery_cancel_during_aclose"
        await _stage_partial_operation(
            store,
            session_id=session_id,
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        task = asyncio.create_task(
            app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await asyncio.wait_for(close_started.wait(), timeout=5.0)
        task.cancel("caller cancelled recovery during close")
        assert close_owner[0] is not None
        close_owner[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        stored = await store.load_events(session_id)
        completed = [event for event in stored if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "failed"
        transcript = await store.load_transcript(session_id)
        assert [message.role for message in transcript] == ["user"]

    asyncio.run(scenario())


def test_session_interruption_during_close_failure_remains_authoritative() -> None:
    async def scenario() -> None:
        session_id = "sess_interrupt_during_close_failure"
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)

        async def interrupt_during_close() -> None:
            async for _ in app.interrupt_session(
                InterruptSessionRequest(session_id=session_id, reason="stop now")
            ):
                pass

        stream = _ClosingEvents(
            [
                ModelStreamEvent.text_delta("interrupted answer"),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 3, "output_tokens": 2}}
                ),
            ],
            close_error=RuntimeError("close failed while interrupting"),
            on_close=interrupt_during_close,
        )
        provider = _ScriptedSyncProvider([stream])
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = await _collect_run_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "hi")],
            ),
        )

        assert stream.closed is True
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "failed"
        assert completed[0].payload.get("stream_cleanup_failed") is True
        transcript = await store.load_transcript(session_id)
        assert [message.role for message in transcript] == ["user"]

    asyncio.run(scenario())


def test_short_secret_redaction_preserves_stream_cleanup_failed_on_model_completed() -> None:
    redactor = SecretRedactor(["true", "True", "fail"])
    event = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="sess_redact_cleanup_flag",
        agent_name="assistant",
        payload={
            "provider_name": "demo",
            "requested_model": "fake-model",
            "step": 1,
            "attempt": 1,
            "max_attempts": 1,
            "stream_cleanup_failed": True,
            "step_classification": {"type": "final", "reason": "assistant produced content"},
        },
    )
    prepared = prepare_new_runtime_event(event, redactor=redactor)
    assert prepared.payload["stream_cleanup_failed"] is True
    projected = project_runtime_event(prepared, sequence=1, redactor=redactor)
    assert projected.payload["stream_cleanup_failed"] is True


def test_post_completion_close_failure_persists_across_store_backends(
    cleanup_store_case: tuple[str, Any, str | None],
) -> None:
    kind, _tmp_path, _dsn = cleanup_store_case

    async def scenario() -> None:
        store = await _open_store(cleanup_store_case)
        reopened = None
        try:
            stream = _ClosingEvents(
                [
                    ModelStreamEvent.text_delta("durable paid answer"),
                    ModelStreamEvent.completed(
                        {"finish_reason": "stop", "usage": {"input_tokens": 6, "output_tokens": 3}}
                    ),
                ],
                close_error=RuntimeError("socket close failed"),
            )
            provider = _ScriptedSyncProvider([stream])
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))

            session_id = f"sess_store_conformance_cleanup_{kind}"
            events = await _collect_run_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "hello")],
                ),
            )

            assert events[-1].type is EventType.SESSION_COMPLETED
            reopened = await _reopen_store(cleanup_store_case, store)
            durable_events = await reopened.load_events(session_id)
            completed = [
                event for event in durable_events if event.type is EventType.MODEL_COMPLETED
            ]
            assert len(completed) == 1
            assert completed[0].payload.get("stream_cleanup_failed") is True
            assert completed[0].payload["step_classification"]["type"] == "final"
            transcript = await reopened.load_transcript(session_id)
            assert [message.role for message in transcript] == ["user", "assistant"]
            assert _assistant_text(transcript[-1]) == "durable paid answer"
        finally:
            if reopened is not None and reopened is not store:
                await _close_store(reopened)
            elif reopened is None:
                await _close_store(store)

    asyncio.run(scenario())


def test_crash_between_writes_and_recovery_with_close_failure_across_stores(
    cleanup_store_case: tuple[str, Any, str | None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kind, _tmp_path, _dsn = cleanup_store_case

    class _SimulatedProcessCrash(BaseException):
        pass

    async def scenario() -> None:
        store = await _open_store(cleanup_store_case)
        reopened = None
        reopened_final = None
        try:
            # Phase 1: Crash BEFORE promote_model_completion_stage commits after
            # COMPLETED arrived and stream aclose() failed.
            session_before = f"sess_crash_before_promote_{kind}"
            start_events = _ClosingEvents(
                [
                    ModelStreamEvent.text_delta(
                        "crash-safe answer",
                        recovery_metadata={"cursor": 1, "opaque": {"token": "delta"}},
                    ),
                    ModelStreamEvent.completed(
                        {"finish_reason": "stop", "usage": {"input_tokens": 5, "output_tokens": 4}},
                        recovery_metadata={"cursor": 2, "opaque": {"token": "terminal"}},
                    ),
                ],
                close_error=RuntimeError("live close failed"),
                block_after_events=True,
            )
            reconnect_events = _ClosingEvents(
                [
                    ModelStreamEvent.text_delta(
                        "crash-safe answer",
                        recovery_metadata={"cursor": 1, "opaque": {"token": "delta"}},
                    ),
                    ModelStreamEvent.completed(
                        {"finish_reason": "stop", "usage": {"input_tokens": 5, "output_tokens": 4}},
                        recovery_metadata={"cursor": 2, "opaque": {"token": "terminal"}},
                    ),
                ],
                close_error=RuntimeError("reconnect close failed"),
                block_after_events=True,
            )
            adapter = _BackgroundCleanupAdapter(
                start_events=start_events,
                reconnect_events=reconnect_events,
            )
            provider = _BackgroundCleanupProvider(adapter)
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))

            original_complete = store.complete_model_completion_stage
            crash_once = {"armed": True}

            async def crash_before_complete(*args: Any, **kwargs: Any) -> Any:
                if crash_once["armed"]:
                    crash_once["armed"] = False
                    raise _SimulatedProcessCrash("process killed before durable completion stage")
                return await original_complete(*args, **kwargs)

            monkeypatch.setattr(store, "complete_model_completion_stage", crash_before_complete)

            with pytest.raises(_SimulatedProcessCrash):
                await _collect_run_events(
                    app,
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_before,
                        messages=[Message.text("user", "hello")],
                    ),
                )

            assert start_events.closed is True
            assert adapter.start_calls == 1
            # Reopen store as a fresh process and verify stage is still active.
            reopened = await _reopen_store(cleanup_store_case, store)
            active_stage = await reopened.load_active_model_completion_stage(session_before)
            assert active_stage is not None
            assert [m.role for m in await reopened.load_transcript(session_before)] == ["user"]

            # Phase 2: Recover in the new process (where reconnect close ALSO fails),
            # and crash immediately AFTER promote commits before reconciliation event.
            recovery_app = CayuApp(session_store=reopened, enable_logging=False)
            recovery_app.register_provider(provider, default=True)
            recovery_app.register_agent(AgentSpec(name="assistant", model="fake-model"))

            original_emit = recovery_app._event_writer.emit
            crash_after_promote = {"armed": True}

            async def crash_on_reconciled(event: Event) -> Event:
                if (
                    crash_after_promote["armed"]
                    and event.type is EventType.PROVIDER_OPERATION_RECONCILED
                ):
                    crash_after_promote["armed"] = False
                    raise _SimulatedProcessCrash("process killed right after promote commit")
                return await original_emit(event)

            monkeypatch.setattr(recovery_app._event_writer, "emit", crash_on_reconciled)

            with pytest.raises(_SimulatedProcessCrash):
                await recovery_app.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(
                        session_id=session_before,
                        inactive_for_seconds=0,
                    )
                )

            assert reconnect_events.closed is True
            assert len(adapter.reconnect_calls) == 1
            assert adapter.start_calls == 1

            # Phase 3: Fresh recovery after post-promotion crash sees the promoted
            # answer and completes without re-dispatching or reconnecting again.
            reopened_final = await _reopen_store(cleanup_store_case, reopened)
            assert await reopened_final.load_active_model_completion_stage(session_before) is None
            transcript = await reopened_final.load_transcript(session_before)
            assert [m.role for m in transcript] == ["user", "assistant"]
            assert _assistant_text(transcript[-1]) == "crash-safe answer"

            final_app = CayuApp(session_store=reopened_final, enable_logging=False)
            final_app.register_provider(provider, default=True)
            final_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            final_outcome = await final_app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_before,
                    inactive_for_seconds=0,
                )
            )
            assert final_outcome.status is SessionStatus.INTERRUPTED
            assert adapter.start_calls == 1
            assert len(adapter.reconnect_calls) == 1
            stored = await reopened_final.load_events(session_before)
            completed = [event for event in stored if event.type is EventType.MODEL_COMPLETED]
            assert len(completed) == 1
            assert completed[0].payload.get("stream_cleanup_failed") is True
        finally:
            active_store = reopened_final or reopened or store
            await _close_store(active_store)

    asyncio.run(scenario())


def test_openai_post_terminal_drain_compound_operation_and_cleanup_failure_drops_answer() -> None:
    async def scenario() -> None:
        completed_payload = {
            "type": "response.completed",
            "response": {
                "id": "resp_compound_drain_1",
                "model": "synthetic-model",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "must not publish",
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 2,
                    "output_tokens": 1,
                    "total_tokens": 3,
                },
            },
        }
        completed_frame = (
            f"event: response.completed\ndata: {json.dumps(completed_payload)}\n\n"
        ).encode()

        class _CompoundDrainSource:
            def __init__(self) -> None:
                self._yielded = False
                self.close_started = False

            def __aiter__(self) -> _CompoundDrainSource:
                return self

            async def __anext__(self) -> bytes:
                if not self._yielded:
                    self._yielded = True
                    return completed_frame
                raise RuntimeError("real provider failure on post-terminal tail")

            async def aclose(self) -> None:
                self.close_started = True
                await asyncio.Event().wait()

        sources: list[_CompoundDrainSource] = []

        class _CompoundDrainBody(httpx.AsyncByteStream):
            def __init__(self, source: _CompoundDrainSource) -> None:
                self._source = source

            async def __aiter__(self) -> AsyncIterator[bytes]:
                async with aclosing_provider_stream(self._source) as guarded:
                    async for chunk in guarded:
                        assert isinstance(chunk, bytes)
                        yield chunk

            async def aclose(self) -> None:
                pass

        requests = 0

        def mock_handle(_request: httpx.Request) -> httpx.Response:
            nonlocal requests
            requests += 1
            source = _CompoundDrainSource()
            sources.append(source)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_CompoundDrainBody(source),
            )

        store = InMemorySessionStore()
        transport = HttpxOpenAITransport()
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handle)) as client:
            transport._client._client = client
            provider = OpenAIProvider(
                api_key="synthetic-key",
                transport=transport,
                stream_deadlines=ProviderStreamDeadlines(
                    semantic_progress_timeout_s=2.0,
                    transport_idle_timeout_s=5.0,
                    protocol_idle_timeout_s=5.0,
                    absolute_stream_timeout_s=10.0,
                ),
            )
            app = CayuApp(
                session_store=store,
                enable_logging=False,
                config=CayuConfig(
                    run=RunDefaults(retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0))
                ),
            )
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="synthetic-model"))

            events = await _collect_run_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_openai_compound_drain_failure",
                    messages=[Message.text("user", "hello")],
                ),
            )
            await provider.aclose()

        assert requests == 1
        assert len(sources) == 1 and sources[0].close_started is True
        assert events[-1].type is EventType.SESSION_FAILED
        assert EventType.MODEL_RETRY not in {event.type for event in events}
        completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed) == 1
        assert completed[0].payload["step_classification"]["type"] == "failed"
        transcript = await store.load_transcript("sess_openai_compound_drain_failure")
        assert [message.role for message in transcript] == ["user"]

    asyncio.run(scenario())


@pytest.mark.parametrize("forged_value", [True, "not-a-bool", 123])
def test_compaction_provider_completed_metadata_strips_stream_cleanup_failed(
    forged_value: object,
) -> None:
    raw = {
        "finish_reason": "stop",
        "stream_cleanup_failed": forged_value,
        "usage": {"input_tokens": 4, "output_tokens": 2},
    }
    metadata = _provider_completed_metadata(raw)
    assert "stream_cleanup_failed" not in metadata

    payload = _compaction_model_completed_payload(
        completed_payload=raw,
        provider_name="demo",
        fallback_model="fake-model",
        compactor="summary",
    )
    assert "stream_cleanup_failed" not in payload
    event = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="sess_compaction_strip_cleanup_flag",
        agent_name="assistant",
        payload=payload,
    )
    prepared = prepare_new_runtime_event(event, redactor=SecretRedactor(()))
    assert "stream_cleanup_failed" not in prepared.payload


def test_unstaged_model_step_run_does_not_swallow_post_completion_close_failure() -> None:
    async def scenario() -> None:
        stream = _ClosingEvents(
            [
                ModelStreamEvent.text_delta("unstaged answer"),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 3, "output_tokens": 2}}
                ),
            ],
            close_error=RuntimeError("unstaged close failed"),
        )
        provider = _ScriptedSyncProvider([stream])
        store = InMemorySessionStore()
        model_run, model_request, _session, user_message = await _create_model_run(
            store=store,
            provider=provider,
            session_id="sess_unstaged_close_failure",
            publisher=None,
            retry_policy=RetryPolicy(max_attempts=1),
        )
        with pytest.raises(ModelProviderError, match="Provider stream cleanup failed"):
            async for _ in model_run._execute_request(
                model_request=model_request,
                step=1,
                messages=[user_message],
                model_step_identity=new_model_step_identity(),
            ):
                pass
        assert stream.closed is True

    asyncio.run(scenario())
