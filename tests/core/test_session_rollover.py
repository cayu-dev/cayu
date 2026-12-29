"""Rolling a completed session over into a successor seeded with its summary."""

from __future__ import annotations

import asyncio
import hashlib

import pytest
from tests.core.test_adaptive_compaction import CATALOG, _request, words
from tests.core.test_tool_approval_profile_adoption import _AdoptExplicitRequests, _intent

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.context import (
    AdaptiveCompactionContextPolicy,
    TranscriptDigestCompactor,
    UnknownModelCapacityError,
)
from cayu.context._rollover_seed import successor_context_fit, successor_context_seed
from cayu.context.base import (
    CheckpointCompactionContextPolicy,
    CompactionRequest,
    CompactionResult,
    ContextCompactor,
)
from cayu.context.thinking import ThinkingConfig
from cayu.evals import ScriptedModelProvider
from cayu.messages import MessageRole, PeerContentPart, TextPart
from cayu.observability.events import InMemoryEventSink
from cayu.providers.base import ModelProviderError, ModelStreamEvent
from cayu.providers.request_controls import ModelRequestControls
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import ModelFailoverPolicy, ModelTarget
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.forks import ForkExecutionProfileSelection, ForkRequestConflict
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import CompactSessionRequest, ForkSessionRequest, ResumeRequest
from cayu.sessions.rollover import SuccessorContextTooLarge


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


def test_rollover_after_failover_adoption_carries_only_the_unsummarized_tail() -> None:
    async def scenario() -> None:
        def primary_response(request):
            if len(primary.requests) == 1:
                raise ModelProviderError(
                    "busy", provider="primary", status_code=503, retryable=True
                )
            return _answer("Done")

        def route(name):
            return ModelFailoverPolicy(fallbacks=(ModelTarget(provider_name=name, model="large"),))

        primary = ScriptedModelProvider(name="primary", response_factory=primary_response)
        opaque_answers = [
            [
                ModelStreamEvent.completed(
                    {"provider_state": [{"provider": "backup", "state": {"id": key}}]}
                )
            ]
            for key in ("r1", "r2")
        ]
        async with CayuApp(
            enable_logging=False, execution_profile_policy=_AdoptExplicitRequests()
        ) as app:
            app.register_provider(primary, default=True)
            app.register_provider(ScriptedModelProvider(opaque_answers, name="backup"))
            app.register_provider(ScriptedModelProvider([], name="alternate"))
            app.register_agent(
                AgentSpec(name="agent", model="small"),
                context_policy=CheckpointCompactionContextPolicy(
                    compact_after_messages=1, max_user_turns=1
                ),
            )
            retry = RetryPolicy(max_attempts=1)
            initial = RunRequest(
                agent_name="agent",
                session_id="shipment",
                messages=[Message.text("user", "Begin")],
                retry_policy=retry,
                failover=route("backup"),
            )
            assert (await _drain(app.run(initial)))[-1].type is EventType.SESSION_COMPLETED
            constraint = "The shipment must go to Milan"
            second = ResumeRequest(
                session_id="shipment",
                messages=[Message.text("user", constraint)],
                retry_policy=retry,
            )
            third = ResumeRequest(
                session_id="shipment",
                messages=[Message.text("user", "Where?")],
                retry_policy=retry,
                failover=route("alternate"),
                profile_adoption=_intent("replace-backup"),
            )
            for request in (second, third):
                assert (await _drain(app.resume(request)))[-1].type is EventType.SESSION_COMPLETED

            rollover = await app.roll_over_session("shipment", successor_session_id="next")
            seed = (await app.session_store.load_checkpoint("next"))["context_compaction"][
                "summary"
            ]
            assert seed.count(constraint) == 1
            assert seed.endswith("user: Where?\nassistant: Done")
            assert rollover.summarized_through == rollover.carried_message_count == 2
            successor = await app.session_store.load("next")
            assert successor.metadata["cayu:session_rollover"]["source_transcript_cursor"] == 6

    asyncio.run(scenario())


def test_rollover_of_a_model_changing_fork_keeps_the_unsummarized_user_message() -> None:
    async def scenario() -> None:
        opaque = ModelStreamEvent.completed(
            {"provider_state": [{"provider": "fake", "state": {"id": "r1"}}]}
        )
        async with CayuApp(
            enable_logging=False, execution_profile_policy=_AdoptExplicitRequests()
        ) as app:
            app.register_provider(
                ScriptedModelProvider([[opaque], _answer("Done")], name="fake"), default=True
            )
            app.register_agent(
                AgentSpec(name="agent", model="small"),
                context_policy=CheckpointCompactionContextPolicy(
                    compact_after_messages=1, max_user_turns=1
                ),
            )
            initial = RunRequest(
                agent_name="agent", session_id="parent", messages=[Message.text("user", "Begin")]
            )
            assert (await _drain(app.run(initial)))[-1].type is EventType.SESSION_COMPLETED
            constraint = "The shipment must go to Milan"
            second = ResumeRequest(session_id="parent", messages=[Message.text("user", constraint)])
            assert (await _drain(app.resume(second)))[-1].type is EventType.SESSION_COMPLETED
            fork = ForkSessionRequest(
                source_session_id="parent",
                session_id="child",
                model="large",
                execution_profile_selection=ForkExecutionProfileSelection.CURRENT_CHILD,
                profile_adoption=_intent("change-model"),
            )
            await _drain(app.fork_session(fork))

            rollover = await app.roll_over_session("child", successor_session_id="next")
            parent = (await app.session_store.load_checkpoint("parent"))["context_compaction"]
            child = (await app.session_store.load_checkpoint("child"))["context_compaction"]
            seed = (await app.session_store.load_checkpoint("next"))["context_compaction"]
            assert constraint not in parent["summary"]
            assert seed["summary"].count(constraint) == 1
            assert parent["compacted_transcript_cursor"] == 2
            assert child["compacted_transcript_cursor"] == rollover.summarized_through == 1
            assert rollover.carried_message_count == 2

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


def test_rollover_refuses_a_session_that_still_runs() -> None:
    async def scenario() -> None:
        provider = ScriptedModelProvider(
            [_answer("monday ok"), _answer("tuesday ok"), _answer("wednesday ok")], name="fake"
        )
        app = _app(provider)
        source_id = await _compacted_source(app)
        await app.session_store.update_status(source_id, SessionStatus.RUNNING)
        with pytest.raises(ValueError, match="Only a completed or failed or interrupted session"):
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


def _fit(policy, messages: list[Message], summary: str, **request):
    seed = successor_context_seed(policy, messages, _summary_checkpoint(summary, len(messages)))
    kept = messages[: seed.transcript_cursor]
    return asyncio.run(successor_context_fit(policy, _request(kept, **request), seed))


_MESSAGES = [
    Message.text("system", "prompt"),
    Message.text("user", "the task"),
    Message.text("assistant", "answer"),
]


def test_turn_based_selection_sets_no_bound() -> None:
    long_summary = words(50_000)
    policy = CheckpointCompactionContextPolicy()
    seed = successor_context_seed(policy, _MESSAGES, _summary_checkpoint(long_summary, 3))
    assert seed.summary_chars == len(long_summary)
    assert _fit(policy, _MESSAGES, long_summary) is None


def test_a_fixed_trigger_bounds_the_seed_by_the_policy_setting() -> None:
    sized = CheckpointCompactionContextPolicy(
        compact_after_estimated_context_tokens=4_000,
        max_recent_context_tokens=1_000,
        reserved_output_tokens=500,
    )
    over = _fit(sized, _MESSAGES, words(50_000))
    assert over is not None and not over.fits
    assert over.bound_tokens == 3_500
    assert over.bound_source == "policy_setting"
    assert "compact_after_estimated_context_tokens=4000" in over.basis
    short = _fit(sized, _MESSAGES, "short summary")
    assert short is not None and short.fits


def test_the_adaptive_bound_is_the_trigger_it_works_out_for_the_model() -> None:
    policy = AdaptiveCompactionContextPolicy(compactor=TranscriptDigestCompactor())
    request = _request(_MESSAGES[:2], cap=4_096)
    trigger = policy.resolve_budget(request).trigger_tokens

    short = _fit(policy, _MESSAGES, "short summary", cap=4_096)
    assert short is not None and short.fits
    assert short.bound_tokens == trigger
    assert short.bound_source == "model_catalog"
    assert "anthropic/claude-haiku-4-5" in short.basis

    # The provider's count decides once the byte bound reaches the trigger.
    over = _fit(policy, _MESSAGES, words(trigger), cap=4_096)
    assert over is not None and not over.fits
    assert over.reading == "provider_count"

    # A model the catalog doesn't know is refused as the policy's requests would be.
    with pytest.raises(UnknownModelCapacityError, match="no-such-model"):
        _fit(policy, _MESSAGES, "short summary", model="no-such-model")
    fallback = AdaptiveCompactionContextPolicy(
        compactor=TranscriptDigestCompactor(),
        fallback_context_window=50_000,
        fallback_max_output_tokens=2_000,
    )
    known = _fit(fallback, _MESSAGES, "short summary", model="no-such-model")
    assert known is not None and known.bound_source == "fallback"
    assert known.bound_tokens == 50_000 - 2_000 - 8_000


class _ShortCompactor(ContextCompactor):
    """Summarizes whatever it is given into the next of ``summaries``, then the last."""

    def __init__(self, *summaries: str) -> None:
        self.summaries = list(summaries)
        self.calls = 0
        self.fail_next = False

    def provider_budget_identity(self, _session) -> None:
        return None

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:rollover-short-compactor", behavior_version="1", implementation_version="1"
        )

    async def compact(self, request: CompactionRequest) -> CompactionResult:
        self.calls += 1
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("the compactor's provider is unavailable")
        summary = self.summaries.pop(0) if len(self.summaries) > 1 else self.summaries[0]
        return CompactionResult(
            summary=summary,
            covered_message_count=len(request.messages),
            represented_existing_summary_sha256=(
                hashlib.sha256(request.existing_summary.encode("utf-8")).hexdigest()
                if request.existing_summary is not None
                else None
            ),
        )


class _ThinkingCapProvider(ScriptedModelProvider):
    """Reports a 500-token output cap plus the thinking budget the request carries."""

    def preflight_thinking(self, *, model: str, thinking: ThinkingConfig | None) -> None:
        del model, thinking

    def request_controls(self, request) -> ModelRequestControls:
        thinking = request.options.get("thinking") or {}
        return ModelRequestControls(max_output_tokens=500 + (thinking.get("max_tokens") or 0))


def _adaptive_app(
    provider: ScriptedModelProvider,
    compactor: _ShortCompactor,
    *,
    thinking: ThinkingConfig | None = None,
    **options,
) -> CayuApp:
    app = CayuApp(enable_logging=False, **options)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(
            name="agent",
            model="fake-model",
            system_prompt="You check things daily.",
            thinking=thinking,
        ),
        context_policy=AdaptiveCompactionContextPolicy(
            compactor=compactor,
            reserved_summary_tokens=1_000,
            model_catalog=CATALOG,
        ),
    )
    return app


async def _adaptive_source(
    *summaries: str,
    compactor: _ShortCompactor | None = None,
    thinking: ThinkingConfig | None = None,
    **options,
) -> CayuApp:
    """A completed session whose last answer took it past its adaptive trigger.

    The test model has a 32,000-token window and a 4,000-token output limit, so with
    a 1,000-token summary reserve the trigger is 27,000 tokens.
    """

    answers = [_answer("first answer"), _answer(words(28_000)), _answer("thursday ok")]
    answers.append(_answer("friday ok"))
    provider = (
        ScriptedModelProvider(answers, name="fake")
        if thinking is None
        else _ThinkingCapProvider(answers, name="fake")
    )
    app = _adaptive_app(
        provider, compactor or _ShortCompactor(*summaries), thinking=thinking, **options
    )
    await _drain(
        app.run(
            RunRequest(
                session_id="daily-check",
                agent_name="agent",
                messages=[Message.text("user", "the task")],
            )
        )
    )
    await _compact(app, "daily-check", "first-turn")
    events = await _drain(
        app.resume(ResumeRequest(session_id="daily-check", messages=[Message.text("user", "go")]))
    )
    assert events[-1].type is EventType.SESSION_COMPLETED
    return app


async def _compact(app: CayuApp, session_id: str, key: str) -> None:
    session = await app.session_store.load(session_id)
    cursor = await app.session_store.load_transcript_cursor(session_id)
    await _drain(
        app.compact_session(
            CompactSessionRequest(
                session_id=session_id,
                idempotency_key=key,
                expected_run_epoch=session.run_epoch,
                expected_transcript_cursor=cursor,
            )
        )
    )


@pytest.mark.parametrize(
    "ending", [SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.INTERRUPTED]
)
def test_an_adaptive_rollover_compacts_a_source_past_its_trigger_first(
    ending: SessionStatus,
) -> None:
    async def scenario() -> None:
        app = await _adaptive_source("the work so far")
        await app.session_store.update_status("daily-check", ending)
        before = (await app.session_store.load_checkpoint("daily-check"))["context_compaction"]

        # The clock is the real one: each plan is made at another time.
        rollover = await asyncio.wait_for(
            app.roll_over_session("daily-check", successor_session_id="next"), 60
        )

        assert rollover.compacted_source
        assert rollover.context_bound_source == "model_catalog"
        assert rollover.context_bound_tokens == 32_000 - 4_000 - 1_000
        assert rollover.context_tokens is not None
        assert rollover.context_tokens < rollover.context_bound_tokens
        source = (await app.session_store.load_checkpoint("daily-check"))["context_compaction"]
        # The source's new summary covers the long answer.
        assert source["compacted_transcript_cursor"] > before["compacted_transcript_cursor"]
        assert rollover.summarized_through == source["compacted_transcript_cursor"]
        seeded = (await app.session_store.load_checkpoint("next"))["context_compaction"]
        assert seeded["summary"] == "the work so far"
        # Calling again returns the same successor without compacting again.
        again = await app.roll_over_session("daily-check", successor_session_id="next")
        assert again.successor_session_id == "next" and not again.compacted_source

        events = await _drain(
            app.resume(ResumeRequest(session_id="next", messages=[Message.text("user", "thu")]))
        )
        assert events[-1].type is EventType.SESSION_COMPLETED

    asyncio.run(scenario())


def test_a_rollover_that_compaction_cannot_fit_names_the_bound() -> None:
    async def scenario() -> None:
        # A compactor that breaks its own reserve: its second summary alone is past
        # the trigger.
        app = await _adaptive_source("the first turn", words(30_000))
        cursor = await app.session_store.load_transcript_cursor("daily-check")

        with pytest.raises(SuccessorContextTooLarge) as refused:
            await app.roll_over_session("daily-check")

        message = str(refused.value)
        assert "bound of 27000" in message
        assert "fake/fake-model" in message
        assert "32000-token context window from model_catalog" in message
        assert "larger context window" in message
        assert await app.session_store.load_transcript_cursor("daily-check") == cursor

    asyncio.run(scenario())


def test_the_bound_reserves_the_agents_thinking_budget() -> None:
    async def scenario() -> None:
        # The adapter's cap is 500 tokens plus the 2,000-token thinking budget, so the
        # reply reserve is 2,500 and the trigger 32,000 - 2,500 - 1,000.
        app = await _adaptive_source("the work so far", thinking=ThinkingConfig(max_tokens=2_000))

        rollover = await app.roll_over_session("daily-check")

        assert rollover.context_bound_tokens == 32_000 - 2_500 - 1_000
        assert rollover.context_tokens is not None
        assert rollover.context_tokens < rollover.context_bound_tokens

    asyncio.run(scenario())


def test_a_retry_after_a_failed_compaction_compacts_again() -> None:
    async def scenario() -> None:
        compactor = _ShortCompactor("the work so far")
        app = await _adaptive_source(compactor=compactor)
        calls = compactor.calls
        compactor.fail_next = True

        with pytest.raises(SuccessorContextTooLarge, match="failed \\(see the cause\\)"):
            await app.roll_over_session("daily-check")
        assert compactor.calls == calls + 1

        # The failed attempt is not replayed: the retry runs the compactor again.
        rollover = await app.roll_over_session("daily-check")
        assert compactor.calls == calls + 2
        assert rollover.compacted_source
        assert rollover.context_tokens < rollover.context_bound_tokens

    asyncio.run(scenario())
