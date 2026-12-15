"""Truncated compaction summaries fail cleanly and preserve provider error codes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from typing import Any

import pytest

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.context.base import (
    CheckpointCompactionContextPolicy,
    CompactionRequest,
    ContextBuildError,
    ModelCompactor,
    PromptCacheCompactor,
)
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import (
    ModelCompletion,
    ModelFinishReason,
    ModelProvider,
    ModelProviderError,
    ModelRequest,
    ModelStreamEvent,
    ModelStreamEventType,
)
from cayu.providers.openai import OpenAIProvider
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import CompactSessionRequest, RunRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.records import TaskStatus


class AssistantProvider(ModelProvider):
    name = "fake-assistant"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:truncated-compaction-assistant",
            behavior_version="1",
            implementation_version="1",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        yield ModelStreamEvent.text_delta("Done.")
        yield ModelStreamEvent.completed({"usage": {"input_tokens": 5, "output_tokens": 2}})


class TruncatingCompactorProvider(ModelProvider):
    name = "openai"

    def __init__(
        self,
        *,
        text: str = "Partial summary that stopped mid-sent",
        completion: ModelCompletion | None = None,
        payload: dict[str, Any] | None = None,
        post_completion_error: ModelProviderError | None = None,
    ) -> None:
        self.text = text
        self.completion = completion
        self.payload = payload
        self.post_completion_error = post_completion_error
        self.requests: list[ModelRequest] = []

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:truncated-compaction-provider",
            behavior_version="1",
            implementation_version="1",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.requests.append(request)
        if self.text:
            yield ModelStreamEvent.text_delta(self.text)
        payload = (
            dict(self.payload)
            if self.payload is not None
            else {
                "status": "incomplete",
                "usage": {"input_tokens": 120, "output_tokens": 1_500},
            }
        )
        yield ModelStreamEvent(
            type=ModelStreamEventType.COMPLETED,
            payload=payload,
            completion=self.completion,
        )
        if self.post_completion_error is not None:
            raise self.post_completion_error


class FakeResponsesTransport:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events
        self.payloads: list[dict[str, Any]] = []

    async def create_response(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        del url, headers, payload, timeout_s
        raise AssertionError("Expected streamed Responses transport call.")

    async def stream_response_events(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        **_deadlines: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        del url, headers
        self.payloads.append(dict(payload))
        for event in self.events:
            yield event


def _responses_incomplete_events(*, reason: str | None, output_tokens: int) -> list[dict[str, Any]]:
    response: dict[str, Any] = {
        "id": "resp_truncated_summary",
        "model": "gpt-summary",
        "status": "incomplete",
        "output": [
            {
                "type": "message",
                "id": "msg_truncated_summary",
                "role": "assistant",
                "status": "incomplete",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Partial summary: kept step one and then",
                        "annotations": [],
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": 500,
            "output_tokens": output_tokens,
            "total_tokens": 500 + output_tokens,
        },
    }
    if reason is not None:
        response["incomplete_details"] = {"reason": reason}
    return [
        {
            "type": "response.output_text.delta",
            "output_index": 0,
            "content_index": 0,
            "item_id": "msg_truncated_summary",
            "delta": "Partial summary: kept step one and then",
        },
        {
            "type": "response.incomplete",
            "response": response,
        },
    ]


async def _compact_directly(compactor: ModelCompactor) -> Any:
    store = InMemorySessionStore()
    session = await store.create(
        RunRequest(agent_name="assistant", messages=[]),
        identity=SessionIdentity(provider_name=compactor.provider.name, model=compactor.model),
    )
    return await compactor.compact(
        CompactionRequest(
            session=session,
            agent=AgentSpec(name="assistant", model=compactor.model),
            messages=[Message.text("user", "Preserve every completed step.")],
        )
    )


@pytest.mark.parametrize(
    ("completion", "payload", "expected_reason"),
    [
        (
            ModelCompletion(
                finish_reason=ModelFinishReason.LENGTH,
                raw_finish_reason="max_output_tokens",
                status="incomplete",
            ),
            {"status": "incomplete", "usage": {"input_tokens": 120, "output_tokens": 1_500}},
            "(max_output_tokens) after 1,500 output tokens",
        ),
        (
            ModelCompletion(finish_reason=ModelFinishReason.LENGTH, status="completed"),
            {"status": "completed", "usage": {"input_tokens": 120, "output_tokens": 1_500}},
            "(length) after 1,500 output tokens",
        ),
        (
            ModelCompletion(finish_reason=ModelFinishReason.CONTENT_FILTER, status="completed"),
            {"status": "completed", "usage": {"input_tokens": 120, "output_tokens": 1_500}},
            "(content_filter) after 1,500 output tokens",
        ),
        (
            ModelCompletion(
                finish_reason=ModelFinishReason.UNKNOWN,
                raw_finish_reason="server_shutting_down",
                status="incomplete",
            ),
            {"status": "incomplete", "usage": {"input_tokens": 120, "output_tokens": 1_500}},
            "(server_shutting_down) after 1,500 output tokens",
        ),
        (
            ModelCompletion(finish_reason=ModelFinishReason.UNKNOWN, status="incomplete"),
            {"status": "incomplete", "usage": {"input_tokens": 120, "output_tokens": 1_500}},
            "(incomplete) after 1,500 output tokens",
        ),
        (
            None,
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 120, "output_tokens": 1_500},
            },
            "(max_output_tokens) after 1,500 output tokens",
        ),
        (
            ModelCompletion(finish_reason=ModelFinishReason.UNKNOWN, status=None),
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"prompt_tokens": 120, "completion_tokens": 1_500},
            },
            "(max_output_tokens) after 1,500 output tokens",
        ),
    ],
)
def test_model_compactor_rejects_truncated_summaries_without_retry(
    completion: ModelCompletion | None,
    payload: dict[str, Any],
    expected_reason: str,
) -> None:
    provider = TruncatingCompactorProvider(completion=completion, payload=payload)
    compactor = ModelCompactor(
        provider=provider,
        model="gpt-summary",
        retry_policy=RetryPolicy(max_attempts=3, initial_delay_s=0.0),
    )

    with pytest.raises(ModelProviderError) as raised:
        asyncio.run(_compact_directly(compactor))

    assert raised.value.error_code == "compaction_output_truncated"
    assert raised.value.retryable is False
    assert expected_reason in str(raised.value)
    assert len(provider.requests) == 1


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("max_output_tokens", "(max_output_tokens) after 1,500 output tokens"),
        ("server_shutting_down", "(server_shutting_down) after 1,500 output tokens"),
        (None, "(incomplete) after 1,500 output tokens"),
    ],
)
def test_openai_responses_incomplete_summary_fails_with_output_tokens(
    reason: str | None,
    expected: str,
) -> None:
    async def run() -> None:
        transport = FakeResponsesTransport(
            _responses_incomplete_events(reason=reason, output_tokens=1_500)
        )
        provider = OpenAIProvider(api_key="offline-test", transport=transport)
        try:
            compactor = ModelCompactor(
                provider=provider,
                model="gpt-summary",
                retry_policy=RetryPolicy(max_attempts=3, initial_delay_s=0.0),
            )
            with pytest.raises(ModelProviderError) as raised:
                await _compact_directly(compactor)
            assert raised.value.error_code == "compaction_output_truncated"
            assert raised.value.retryable is False
            assert expected in str(raised.value)
            assert len(transport.payloads) == 1
        finally:
            await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_automatic_compaction_records_truncated_summary_error_code_on_all_failure_records(
    tmp_path,
    backend: str,
) -> None:
    async def run() -> None:
        session_store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "sessions.db")
        )
        task_store = InMemoryTaskStore()
        provider = TruncatingCompactorProvider(
            completion=ModelCompletion(
                finish_reason=ModelFinishReason.LENGTH,
                raw_finish_reason="max_output_tokens",
                status="incomplete",
            )
        )
        app = CayuApp(
            session_store=session_store,
            task_store=task_store,
            enable_logging=False,
        )
        app.register_provider(AssistantProvider(), default=True)
        app.register_provider(provider)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=ModelCompactor(
                    provider=provider,
                    model="gpt-summary",
                    retry_policy=RetryPolicy(max_attempts=3, initial_delay_s=0.0),
                ),
                max_user_turns=1,
                compact_after_messages=2,
            ),
        )
        try:
            task = await task_store.create_task(
                TaskCreate(
                    type="agent_run",
                    input={"agent_name": "assistant"},
                )
            )
            returned = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="sess_truncated_auto",
                        task_id=task.id,
                        messages=[
                            Message.text("user", "old turn"),
                            Message.text("assistant", "old reply"),
                            Message.text("user", "current turn"),
                        ],
                    )
                )
            ]
            durable = await session_store.load_events("sess_truncated_auto")
            assert len(provider.requests) == 1

            for events in (returned, durable):
                completions = [
                    event
                    for event in events
                    if event.type is EventType.MODEL_COMPLETED
                    and event.payload.get("purpose") == "context_compaction"
                ]
                assert len(completions) == 1
                assert completions[0].payload["compaction_outcome"] == "truncated_summary"
                assert completions[0].payload["usage_metrics"]["output_tokens"] == 1_500
                # Completed attempts keep their model.completed record without a duplicate model.error.
                assert not [
                    event
                    for event in events
                    if event.type is EventType.MODEL_ERROR
                    and event.payload.get("purpose") == "context_compaction"
                ]

                [compaction_failed] = [
                    event for event in events if event.type is EventType.CONTEXT_COMPACTION_FAILED
                ]
                assert compaction_failed.payload["provider_error_code"] == (
                    "compaction_output_truncated"
                )
                assert compaction_failed.payload["provider_retryable"] is False
                assert compaction_failed.payload["retry_disposition"] == "explicit_nonretryable"

                terminal = events[-1]
                assert terminal.type is EventType.SESSION_FAILED
                assert terminal.payload["compaction_failure"]["provider_error_code"] == (
                    "compaction_output_truncated"
                )
                assert terminal.payload["compaction_failure"]["provider_retryable"] is False
                assert (
                    terminal.payload["compaction_failure"]["retry_disposition"]
                    == "explicit_nonretryable"
                )

            checkpoint = await session_store.load_checkpoint("sess_truncated_auto")
            assert checkpoint is None or "context_compaction" not in checkpoint
            stored_task = await task_store.load_task(task.id)
            assert stored_task is not None
            assert stored_task.status is TaskStatus.FAILED
            assert stored_task.error is not None
            assert stored_task.error["compaction_failure"]["provider_error_code"] == (
                "compaction_output_truncated"
            )
            assert stored_task.error["compaction_failure"]["provider_retryable"] is False
        finally:
            if isinstance(session_store, SQLiteSessionStore):
                await session_store.close()

    asyncio.run(run())


def test_explicit_compaction_records_truncated_summary_error_code() -> None:
    async def run() -> None:
        session_store = InMemorySessionStore()
        provider = TruncatingCompactorProvider(
            completion=ModelCompletion(
                finish_reason=ModelFinishReason.LENGTH,
                raw_finish_reason="max_output_tokens",
                status="incomplete",
            )
        )
        app = CayuApp(session_store=session_store, enable_logging=False)
        app.register_provider(AssistantProvider(), default=True)
        app.register_provider(provider)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=ModelCompactor(
                    provider=provider,
                    model="gpt-summary",
                    retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0),
                ),
                max_user_turns=1,
                compact_after_messages=20,
            ),
        )
        first = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_truncated_explicit",
                    messages=[
                        Message.text("user", "old turn"),
                        Message.text("assistant", "old reply"),
                        Message.text("user", "current turn"),
                    ],
                )
            )
        ]
        assert first[-1].type is EventType.SESSION_COMPLETED
        session = await session_store.load("sess_truncated_explicit")
        assert session is not None
        transcript = await session_store.load_transcript(session.id)

        with pytest.raises(ContextBuildError) as raised:
            async for _event in app.compact_session(
                CompactSessionRequest(
                    session_id=session.id,
                    idempotency_key="compact-truncated-explicit",
                    expected_run_epoch=session.run_epoch,
                    expected_transcript_cursor=len(transcript),
                )
            ):
                pass
        assert isinstance(raised.value.cause, ModelProviderError)
        assert raised.value.cause.error_code == "compaction_output_truncated"

        events = await session_store.load_events(session.id)
        completions = [
            event
            for event in events
            if event.type is EventType.MODEL_COMPLETED
            and event.payload.get("purpose") == "context_compaction"
        ]
        assert len(completions) == 1
        assert completions[0].payload["compaction_outcome"] == "truncated_summary"
        assert completions[0].payload["usage_metrics"]["output_tokens"] == 1_500

        [compaction_failed] = [
            event for event in events if event.type is EventType.CONTEXT_COMPACTION_FAILED
        ]
        assert compaction_failed.payload["provider_error_code"] == "compaction_output_truncated"
        assert compaction_failed.payload["provider_retryable"] is False
        assert compaction_failed.payload["retry_disposition"] == "explicit_nonretryable"

    asyncio.run(run())


def test_post_completion_provider_error_and_exhausted_empty_summary_preserve_error_code() -> None:
    async def run() -> None:
        custom_provider = TruncatingCompactorProvider(
            text="Valid summary text.",
            completion=ModelCompletion(finish_reason=ModelFinishReason.STOP, status="completed"),
            payload={"status": "completed", "usage": {"input_tokens": 50, "output_tokens": 25}},
            post_completion_error=ModelProviderError(
                "Custom wrapper rejected summary.",
                provider="openai",
                error_code="custom_post_completion_rejection",
                retryable=False,
            ),
        )
        app = CayuApp(enable_logging=False)
        app.register_provider(AssistantProvider(), default=True)
        app.register_provider(custom_provider)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=ModelCompactor(
                    provider=custom_provider,
                    model="gpt-summary",
                    retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0),
                ),
                max_user_turns=1,
                compact_after_messages=2,
            ),
        )
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_custom_post_completion",
                    messages=[
                        Message.text("user", "old"),
                        Message.text("assistant", "reply"),
                        Message.text("user", "new"),
                    ],
                )
            )
        ]
        [compaction_failed] = [
            event for event in events if event.type is EventType.CONTEXT_COMPACTION_FAILED
        ]
        assert compaction_failed.payload["provider_error_code"] == (
            "custom_post_completion_rejection"
        )
        assert compaction_failed.payload["provider_retryable"] is False
        assert events[-1].type is EventType.SESSION_FAILED
        assert events[-1].payload["compaction_failure"]["provider_error_code"] == (
            "custom_post_completion_rejection"
        )

        blank_provider = TruncatingCompactorProvider(
            text="",
            completion=ModelCompletion(finish_reason=ModelFinishReason.STOP, status="completed"),
            payload={"status": "completed", "usage": {"input_tokens": 50, "output_tokens": 0}},
        )
        blank_app = CayuApp(enable_logging=False)
        blank_app.register_provider(AssistantProvider(), default=True)
        blank_app.register_provider(blank_provider)
        blank_app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=ModelCompactor(
                    provider=blank_provider,
                    model="gpt-summary",
                    retry_empty_summaries=True,
                    retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0),
                ),
                max_user_turns=1,
                compact_after_messages=2,
            ),
        )
        blank_events = [
            event
            async for event in blank_app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_empty_summary_exhausted",
                    messages=[
                        Message.text("user", "old"),
                        Message.text("assistant", "reply"),
                        Message.text("user", "new"),
                    ],
                )
            )
        ]
        [blank_failed] = [
            event for event in blank_events if event.type is EventType.CONTEXT_COMPACTION_FAILED
        ]
        assert blank_failed.payload["provider_error_code"] == "compaction_empty_summary"
        assert blank_failed.payload["provider_retryable"] is True
        assert blank_failed.payload["retry_disposition"] == "configured_attempt_exhaustion"
        assert blank_events[-1].payload["compaction_failure"]["provider_error_code"] == (
            "compaction_empty_summary"
        )

    asyncio.run(run())


def test_prompt_cache_compactor_rejects_truncated_summary() -> None:
    async def run() -> None:
        provider = TruncatingCompactorProvider(
            completion=ModelCompletion(
                finish_reason=ModelFinishReason.LENGTH,
                raw_finish_reason="max_output_tokens",
                status="incomplete",
            )
        )
        app = CayuApp(enable_logging=False)
        app.register_provider(AssistantProvider(), default=True)
        app.register_provider(provider)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=PromptCacheCompactor(
                    provider=provider,
                    model="gpt-summary",
                    retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0),
                ),
                max_user_turns=1,
                compact_after_messages=2,
            ),
        )
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_prompt_cache_truncated",
                    messages=[
                        Message.text("user", "old"),
                        Message.text("assistant", "reply"),
                        Message.text("user", "new"),
                    ],
                )
            )
        ]
        completions = [
            event
            for event in events
            if event.type is EventType.MODEL_COMPLETED
            and event.payload.get("purpose") == "context_compaction"
        ]
        assert len(completions) == 1
        assert completions[0].payload["compaction_outcome"] == "truncated_summary"
        [compaction_failed] = [
            event for event in events if event.type is EventType.CONTEXT_COMPACTION_FAILED
        ]
        assert compaction_failed.payload["provider_error_code"] == "compaction_output_truncated"
        assert events[-1].type is EventType.SESSION_FAILED
        assert events[-1].payload["compaction_failure"]["provider_error_code"] == (
            "compaction_output_truncated"
        )

    asyncio.run(run())
