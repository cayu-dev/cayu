"""Rolling a completed session over into a successor seeded with its summary."""

from __future__ import annotations

import asyncio
import hashlib

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.context import AdaptiveCompactionContextPolicy, TranscriptDigestCompactor
from cayu.context._rollover_seed import successor_context_seed
from cayu.context.base import (
    CheckpointCompactionContextPolicy,
    CompactionRequest,
    CompactionResult,
    ContextCompactor,
)
from cayu.evals import ScriptedModelProvider
from cayu.messages import MessageRole, PeerContentPart, TextPart
from cayu.observability.events import InMemoryEventSink
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.forks import ForkRequestConflict
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import ResumeRequest


class _SummaryCompactor(ContextCompactor):
    def provider_budget_identity(self, _session) -> None:
        return None

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:rollover-compactor", behavior_version="1", implementation_version="1"
        )

    async def compact(self, request: CompactionRequest) -> CompactionResult:
        texts = [_text(message) for message in request.messages]
        summary = "summary of: " + ", ".join(texts)
        if request.existing_summary is not None:
            summary = f"{request.existing_summary}; {summary}"
        return CompactionResult(
            summary=summary,
            covered_message_count=len(request.messages),
            represented_existing_summary_sha256=(
                hashlib.sha256(request.existing_summary.encode("utf-8")).hexdigest()
                if request.existing_summary is not None
                else None
            ),
        )


def _text(message: Message) -> str:
    return "".join(part.text for part in message.content if type(part) is TextPart)


def _answer(text: str) -> list[ModelStreamEvent]:
    return [ModelStreamEvent.text_delta(text), ModelStreamEvent.completed()]


def _app(
    provider: ScriptedModelProvider,
    *,
    compacting: bool = True,
    session_store=None,
    event_sinks=None,
) -> CayuApp:
    app = CayuApp(enable_logging=False, session_store=session_store, event_sinks=event_sinks)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="agent", model="small", system_prompt="You check things daily."),
        **(
            {
                "context_policy": CheckpointCompactionContextPolicy(
                    compactor=_SummaryCompactor(), max_user_turns=1, compact_after_messages=3
                )
            }
            if compacting
            else {}
        ),
    )
    return app


async def _drain(stream) -> list:
    return [event async for event in stream]


async def _compacted_source(app: CayuApp) -> str:
    events = await _drain(
        app.run(
            RunRequest(
                session_id="daily-check",
                agent_name="agent",
                messages=[Message.text("user", "check monday")],
            )
        )
    )
    assert events[-1].type is EventType.SESSION_COMPLETED
    for day in ("tuesday", "wednesday"):
        events = await _drain(
            app.resume(
                ResumeRequest(session_id="daily-check", messages=[Message.text("user", day)])
            )
        )
        assert events[-1].type is EventType.SESSION_COMPLETED
    checkpoint = await app.session_store.load_checkpoint("daily-check")
    assert checkpoint is not None and "summary" in checkpoint["context_compaction"]
    return "daily-check"


def test_rollover_starts_a_linked_successor_from_the_summary() -> None:
    async def scenario() -> None:
        provider = ScriptedModelProvider(
            [
                _answer("monday ok"),
                _answer("tuesday ok"),
                _answer("wednesday ok"),
                _answer("thursday ok"),
            ],
            name="fake",
        )
        sink = InMemoryEventSink()
        app = _app(provider, event_sinks=[sink])
        source_id = await _compacted_source(app)
        source_cursor = await app.session_store.load_transcript_cursor(source_id)

        rollover = await app.roll_over_session(source_id, successor_session_id="daily-check-2")

        assert rollover.source_session_id == source_id
        assert rollover.successor_session_id == "daily-check-2"
        assert rollover.transcript_cursor == 1
        assert rollover.carried_message_count == source_cursor - rollover.summarized_through > 0
        successor = await app.session_store.load("daily-check-2")
        assert successor is not None
        assert successor.parent_session_id == source_id
        assert successor.agent_name == "agent"
        transcript = await app.session_store.load_transcript("daily-check-2")
        assert [message.role for message in transcript] == [MessageRole.SYSTEM]
        summary = (await app.session_store.load_checkpoint("daily-check-2"))["context_compaction"]
        assert summary["compacted_transcript_cursor"] == 1
        assert "summary of: check monday" in summary["summary"]
        assert "wednesday ok" in summary["summary"]
        assert len(summary["summary"]) == rollover.summary_chars
        records = await app.session_store.query_events(EventQuery(session_id="daily-check-2"))
        assert records[0].event.type is EventType.SESSION_FORKED
        assert records[0].event.payload["source_session_id"] == source_id
        seeded = [r for r in records if r.event.type is EventType.SESSION_CHECKPOINTED]
        assert len(seeded) == 1
        assert seeded[0].event.payload["reason"] == "session_rollover"
        # The seed event reaches event sinks like the fork's own events.
        assert [
            event.payload.get("reason")
            for event in sink.events
            if event.session_id == "daily-check-2" and event.type == EventType.SESSION_CHECKPOINTED
        ] == ["session_rollover"]
        assert successor.metadata["cayu:session_rollover"]["source_transcript_cursor"] == (
            source_cursor
        )
        # The source is left as it was.
        assert await app.session_store.load_transcript_cursor(source_id) == source_cursor

        # Calling again returns the same successor without seeding it twice.
        again = await app.roll_over_session(source_id, successor_session_id="daily-check-2")
        assert again == rollover
        assert len(
            await app.session_store.query_events(EventQuery(session_id="daily-check-2"))
        ) == len(records)

        events = await _drain(
            app.resume(
                ResumeRequest(
                    session_id="daily-check-2", messages=[Message.text("user", "thursday")]
                )
            )
        )
        assert events[-1].type is EventType.SESSION_COMPLETED
        sent = provider.requests[-1].messages
        assert [message.role for message in sent] == [
            MessageRole.SYSTEM,
            MessageRole.USER,
            MessageRole.USER,
        ]
        assert "summary of: check monday" in _text(sent[1])
        assert _text(sent[2]) == "thursday"

    asyncio.run(scenario())


def test_a_rollover_after_the_source_moved_on_starts_a_new_successor() -> None:
    async def scenario() -> None:
        provider = ScriptedModelProvider(
            [
                _answer("monday ok"),
                _answer("tuesday ok"),
                _answer("wednesday ok"),
                _answer("thursday ok"),
            ],
            name="fake",
        )
        app = _app(provider)
        source_id = await _compacted_source(app)
        first = await app.roll_over_session(source_id)
        assert await app.roll_over_session(source_id) == first

        events = await _drain(
            app.resume(ResumeRequest(session_id=source_id, messages=[Message.text("user", "thu")]))
        )
        assert events[-1].type is EventType.SESSION_COMPLETED
        second = await app.roll_over_session(source_id)

        assert second.successor_session_id != first.successor_session_id
        assert second.summarized_through > first.summarized_through
        for rollover in (first, second):
            checkpoint = await app.session_store.load_checkpoint(rollover.successor_session_id)
            summary = checkpoint["context_compaction"]["summary"]
            assert len(summary) == rollover.summary_chars
        newest = await app.session_store.load_checkpoint(second.successor_session_id)
        assert "thursday ok" in newest["context_compaction"]["summary"]
        assert await app.roll_over_session(source_id) == second
        # An explicit id that names the earlier successor is not handed back.
        with pytest.raises(ForkRequestConflict):
            await app.roll_over_session(source_id, successor_session_id=first.successor_session_id)
        stale = await app.session_store.load_checkpoint(first.successor_session_id)
        assert "thursday ok" not in stale["context_compaction"]["summary"]

    asyncio.run(scenario())


def test_rollover_refuses_without_a_summary_or_a_compacting_policy() -> None:
    async def scenario() -> None:
        provider = ScriptedModelProvider([_answer("ok")], name="fake")
        app = _app(provider)
        await _drain(
            app.run(
                RunRequest(
                    session_id="fresh", agent_name="agent", messages=[Message.text("user", "hi")]
                )
            )
        )
        with pytest.raises(ValueError, match="no context summary"):
            await app.roll_over_session("fresh")

        plain = _app(ScriptedModelProvider([_answer("ok")], name="fake"), compacting=False)
        await _drain(
            plain.run(
                RunRequest(
                    session_id="plain", agent_name="agent", messages=[Message.text("user", "hi")]
                )
            )
        )
        with pytest.raises(ValueError, match="CheckpointCompactionContextPolicy"):
            await plain.roll_over_session("plain")

    asyncio.run(scenario())


def test_rollover_refuses_a_session_that_is_not_completed() -> None:
    async def scenario() -> None:
        provider = ScriptedModelProvider(
            [_answer("monday ok"), _answer("tuesday ok"), _answer("wednesday ok")], name="fake"
        )
        app = _app(provider)
        source_id = await _compacted_source(app)
        await app.session_store.update_status(source_id, SessionStatus.FAILED)
        with pytest.raises(ValueError, match="Only a completed session"):
            await app.roll_over_session(source_id)

    asyncio.run(scenario())


def test_size_based_seed_keeps_the_original_task_and_renders_later_messages() -> None:
    policy = CheckpointCompactionContextPolicy(
        compact_after_estimated_context_tokens=1000, max_recent_context_tokens=100
    )
    messages = [
        Message.text("system", "prompt"),
        Message.text("user", "the task"),
        Message.text("assistant", "first answer"),
        Message.text("user", "again"),
        Message.text("assistant", "second answer"),
    ]
    checkpoint = {
        "context_compaction": {
            "version": 2,
            "summary": "the first answer",
            "compacted_transcript_cursor": 3,
            "metadata": {},
        }
    }

    seed = successor_context_seed(policy, messages, checkpoint)

    assert seed.transcript_cursor == 2
    assert seed.summarized_through == 3
    assert seed.carried_message_count == 2
    record = seed.checkpoint["context_compaction"]
    assert record["compacted_transcript_cursor"] == 2
    assert record["summary"].startswith("Summary of the session this one continues:\n")
    assert "user: again\nassistant: second answer" in record["summary"]


def test_adaptive_seed_keeps_the_original_task_and_renders_later_messages() -> None:
    policy = AdaptiveCompactionContextPolicy(compactor=TranscriptDigestCompactor())
    messages = [
        Message.text("system", "prompt"),
        Message.text("user", "the task"),
        Message.text("assistant", "first answer"),
        Message.text("user", "again"),
        Message.text("assistant", "second answer"),
    ]

    seed = successor_context_seed(policy, messages, _summary_checkpoint("the first answer", 3))

    assert seed.transcript_cursor == 2
    assert seed.summarized_through == 3
    assert seed.carried_message_count == 2
    record = seed.checkpoint["context_compaction"]
    assert record["compacted_transcript_cursor"] == 2
    assert "the first answer" in record["summary"]
    assert "user: again\nassistant: second answer" in record["summary"]


def test_seed_refuses_a_session_holding_peer_content() -> None:
    policy = CheckpointCompactionContextPolicy()
    peer = PeerContentPart(
        text="a finding from another participant",
        sender_participant_id="participant-a",
        sender_participant_incarnation="1",
        sender_session_id="peer-session",
        sender_session_instance_id="instance-1",
        occurrence_id="occurrence-1",
        append_key_json="{}",
        operation_key="operation-1",
        projection_id="projection-1",
        provenance_sha256="0" * 64,
    )
    messages = [
        Message.text("system", "prompt"),
        Message.text("user", "the task"),
        Message(role=MessageRole.ASSISTANT, content=(peer,)),
        Message.text("user", "again"),
        Message.text("assistant", "answer"),
    ]
    checkpoint = {
        "context_compaction": {
            "version": 2,
            "summary": "earlier work",
            "compacted_transcript_cursor": 3,
            "metadata": {},
        }
    }

    with pytest.raises(ValueError, match="peer content"):
        successor_context_seed(policy, messages, checkpoint)


def _summary_checkpoint(summary: str, cursor: int) -> dict:
    return {
        "context_compaction": {
            "version": 2,
            "summary": summary,
            "compacted_transcript_cursor": cursor,
            "metadata": {},
        }
    }


def test_seed_length_is_bounded_only_by_what_the_policy_can_send() -> None:
    messages = [
        Message.text("system", "prompt"),
        Message.text("user", "the task"),
        Message.text("assistant", "answer"),
    ]
    long_summary = " ".join(["fact"] * 50_000)

    # Turn-based selection sets no size bound: a long seed is kept whole.
    turns = successor_context_seed(
        CheckpointCompactionContextPolicy(), messages, _summary_checkpoint(long_summary, 3)
    )
    assert turns.summary_chars == len(long_summary)

    # Size-based selection refuses a successor that would start past its trigger.
    sized = CheckpointCompactionContextPolicy(
        compact_after_estimated_context_tokens=4_000, max_recent_context_tokens=1_000
    )
    with pytest.raises(ValueError, match="compact_after_estimated_context_tokens=4000"):
        successor_context_seed(sized, messages, _summary_checkpoint(long_summary, 3))
    fits = successor_context_seed(sized, messages, _summary_checkpoint("short summary", 3))
    assert fits.summary_chars == len("short summary")
