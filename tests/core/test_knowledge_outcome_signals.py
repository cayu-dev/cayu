"""Cayu's own signals, turned on, count as rejected work through the ordinary outcome path."""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from cayu import AgentSpec, CayuApp, Event, Message, RunRequest
from cayu.approvals import ResolutionActor, ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.actors import ResolutionActorSource
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals import EvalCase
from cayu.evals.runner import run_eval_case
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.outcome_signals import (
    APPROVAL_DENIED_KIND,
    DENIED_APPROVALS_WATCHER,
    EVAL_FAILED_KIND,
    KnowledgeOutcomeSignals,
    knowledge_signal_key,
    record_denied_approval,
    record_failed_eval,
)
from cayu.knowledge.outcomes import (
    KNOWLEDGE_OUTCOME_EVENT_TYPE,
    RejectedWorkFlags,
    knowledge_outcomes,
    knowledge_shown_in_session,
    report_knowledge_outcome,
)
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.messages import MessageRole
from cayu.notices import InMemoryNoticeStore
from cayu.observability.watchers import InMemoryEventWatcherStore
from cayu.providers import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy, SubagentSpec, SubagentTool
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.knowledge import ReadKnowledgeTool, SearchKnowledgeTool
from cayu.vaults import SecretRedactor

SCOPE = KnowledgeAccessScope.privileged()
GUIDANCE = KnowledgeRevisionRef(entry_id="discount-guidance", revision=1)
NOTE = KnowledgeRevisionRef(entry_id="rounding-note", revision=1)
REFUNDED: list[dict] = []


class IssueRefund(Tool):
    spec = ToolSpec(
        name="issue_refund",
        description="Refund an order.",
        input_schema={"type": "object", "properties": {"order": {"type": "string"}}},
        effect=ToolEffect.EXTERNAL,
        max_terminal_payload_bytes=1024,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        REFUNDED.append(dict(args))
        return ToolResult(content="Refunded.")


# The model searches, asks to refund, then reads another note once that settled.
_WORK = [
    ("search_knowledge", {"query": "discount"}),
    ("issue_refund", {"order": "order-1"}),
    ("read_knowledge", {"entry_id": NOTE.entry_id}),
]


def _scripted(calls):
    def respond(request):
        done = sum(message.role == MessageRole.TOOL for message in request.messages)
        if done >= len(calls):
            return [ModelStreamEvent.completed({"finish_reason": "stop"})]
        name, arguments = calls[done]
        return [
            ModelStreamEvent.tool_call(id=f"call-{done}", name=name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    return respond


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        return InMemorySessionStore()
    return SQLiteSessionStore(tmp_path / "sessions.sqlite")


@pytest.fixture(autouse=True)
def _reset_refunds():
    REFUNDED.clear()


async def _knowledge() -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    for ref, text in (
        (GUIDANCE, "Offer returning customers a 10% discount."),
        (NOTE, "Totals off by one cent are not a bug."),
    ):
        await store.create_entry(KnowledgeEntry(id=ref.entry_id, text=text))
    return store


def _app(
    sessions,
    knowledge,
    *,
    signals: KnowledgeOutcomeSignals | None = None,
    calls=None,
    expires_in_seconds: float | None = None,
    secret: str | None = None,
) -> CayuApp:
    app = CayuApp(
        session_store=sessions,
        enable_logging=False,
        secret_redactor=None if secret is None else SecretRedactor(secret),
        knowledge_outcome_signals=signals,
        event_watcher_store=InMemoryEventWatcherStore(),
    )
    script = _scripted(_WORK if calls is None else calls)
    app.register_provider(ScriptedModelProvider(response_factory=script), default=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local"), knowledge_store=knowledge, knowledge_access_scope=SCOPE
        ),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="pricing", model="model"),
        tools=[SearchKnowledgeTool(), ReadKnowledgeTool(), IssueRefund()],
        tool_policy=AlwaysRequireApprovalToolPolicy(
            tools=["issue_refund"], expires_in_seconds=expires_in_seconds
        ),
    )
    return app


async def _drain(stream) -> list:
    async with aclosing(stream):
        return [event async for event in stream]


async def _run(app: CayuApp, session_id: str, agent: str = "pricing") -> None:
    request = RunRequest(
        agent_name=agent, session_id=session_id, messages=[Message.text("user", "Price it")]
    )
    await _drain(app.run(request))


async def _denial(app: CayuApp, session_id: str | None = None) -> ToolApprovalRequest:
    """The request that denies the session's waiting approval (any session's if None)."""

    [asked] = await app.session_store.query_events(
        EventQuery(session_id=session_id, event_type=EventType.TOOL_CALL_APPROVAL_REQUESTED)
    )
    payload = asked.event.payload
    return ToolApprovalRequest(
        session_id=asked.event.session_id,
        decision=ToolApprovalDecision.DENY,
        **{key: payload[key] for key in ("approval_id", "tool_round_id", "tool_call_id")},
    )


async def _pause(app: CayuApp, session_id: str) -> ToolApprovalRequest:
    """Run until the refund waits for a person; the request that would deny it."""

    await _run(app, session_id)
    return await _denial(app, session_id)


async def _outcome_events(app: CayuApp, session_id: str) -> list:
    return await app.session_store.query_events(
        EventQuery(session_id=session_id, event_type=KNOWLEDGE_OUTCOME_EVENT_TYPE)
    )


async def _denials(app: CayuApp, session_id: str) -> list:
    return await app.session_store.query_events(
        EventQuery(session_id=session_id, event_type=EventType.TOOL_CALL_APPROVAL_DENIED)
    )


async def _watch(app: CayuApp) -> None:
    await app.run_event_watchers(app.event_watchers)


async def _deny(app: CayuApp, session_id: str, **changes) -> ToolApprovalRequest:
    denial = (await _pause(app, session_id)).model_copy(update=changes)
    await _drain(app.resolve_tool_approval(denial))
    return denial


@dataclass(frozen=True)
class _Result:
    revision: str
    status: str
    created_at: datetime


def _eval(status: str = "failed", revision: str = "a", at: datetime | None = None) -> _Result:
    at = datetime.now(UTC) if at is None else at
    return _Result(revision="sha256:" + revision * 64, status=status, created_at=at)


async def _after_lookups(app: CayuApp, session_id: str) -> datetime:
    """A time after the session's newest stored lookup, whatever the clock's grain."""

    [newest] = await app.session_store.query_events(
        EventQuery(
            session_id=session_id,
            event_type=EventType.KNOWLEDGE_LOOKUP,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    return newest.event.timestamp.astimezone(UTC) + timedelta(microseconds=1)


def _rule(knowledge, sessions, notices, **options) -> RejectedWorkFlags:
    return RejectedWorkFlags(
        knowledge, sessions, notices, namespace="default", access_scope=SCOPE, **options
    )


def test_nothing_counts_unless_the_application_turns_a_signal_on() -> None:
    async def scenario():
        sessions = InMemorySessionStore()
        app = _app(sessions, await _knowledge())
        try:
            assert app.knowledge_outcome_signals == KnowledgeOutcomeSignals()
            assert app.event_watchers == ()
            await _deny(app, "off")
            [denied] = await _denials(app, "off")
            assert await record_denied_approval(app, denied) is None
            assert await record_failed_eval(app, session_id="off", result=_eval()) is None
            assert await _outcome_events(app, "off") == []
            assert GUIDANCE in await knowledge_shown_in_session(sessions, "off")
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_a_denied_approval_counts_once_at_its_own_time(store) -> None:
    async def scenario():
        sessions = store
        knowledge = await _knowledge()
        signals = KnowledgeOutcomeSignals(denied_approvals=True)
        app = _app(sessions, knowledge, signals=signals)
        try:
            denial = await _deny(app, "denied")
            assert REFUNDED == []
            # The note read after the denial was shown too, but not before it.
            assert NOTE in await knowledge_shown_in_session(sessions, "denied")
            [delivered] = await app.run_event_watchers(app.event_watchers)
            assert delivered.watcher_name == DENIED_APPROVALS_WATCHER
            [recorded] = await _outcome_events(app, "denied")
            [stored] = await _denials(app, "denied")
            outcome = await record_denied_approval(app, stored)
            assert outcome is not None
            assert outcome.kind == APPROVAL_DENIED_KIND and outcome.refs == (GUIDANCE,)
            assert outcome.key == knowledge_signal_key(
                APPROVAL_DENIED_KIND, "denied", denial.approval_id
            )
            assert outcome.reported_at == stored.event.timestamp.astimezone(UTC)
            # It keeps the denial event's public reference to the call, never a stored id.
            public = app._project_persisted_event_record_for_exposure(stored)
            assert outcome.signal is not None
            assert outcome.signal.tool_call_id == public.event.payload["tool_call_id"]
            assert outcome.signal.tool_call_id != denial.tool_call_id
            assert "approval_id" not in recorded.event.payload["signal"]
            assert outcome.evidence == "A person denied a tool call in work that relied on it."

            # A replayed denial, and a restart whose watcher store starts empty and so
            # delivers every denial again, record nothing more.
            await _drain(app.resolve_tool_approval(denial))
            restarted = _app(sessions, knowledge, signals=signals)
            try:
                await _watch(restarted)
            finally:
                await restarted.aclose()
            assert len(await _denials(app, "denied")) == 1
            assert [r.event.id for r in await _outcome_events(app, "denied")] == [recorded.event.id]

            # Called directly with the stored event, it keeps no reference to the call.
            await _deny(app, "direct")
            [raw] = await _denials(app, "direct")
            direct = await record_denied_approval(app, raw)
            assert direct is not None and direct.signal is not None
            assert direct.signal.tool_call_id is None

            # It counts through the application's rule, beside an application report.
            notices = InMemoryNoticeStore()
            rule = _rule(knowledge, sessions, notices, outcomes=3, writer=notices)
            assert await rule.flag(outcome.refs) == ()
            reported = await report_knowledge_outcome(app, session_id="denied", key="order-1")
            assert reported.signal is None and "signal" not in reported.model_dump()
            [flag] = await rule.flag([GUIDANCE])
            assert flag.ref == GUIDANCE and "3 separate outcomes" in flag.title
        finally:
            await app.aclose()
            if isinstance(sessions, SQLiteSessionStore):
                await sessions.close()

    asyncio.run(scenario())


def test_turning_it_on_counts_retained_denials_without_reopening_later_confirmations() -> None:
    async def scenario():
        sessions = InMemorySessionStore()
        knowledge = await _knowledge()
        notices = InMemoryNoticeStore()
        off = _app(sessions, knowledge)
        await _deny(off, "earlier")
        [denied] = await _denials(off, "earlier")
        rule = _rule(knowledge, sessions, notices, outcomes=1)
        reported = await report_knowledge_outcome(
            off, session_id="earlier", key="order-1", refs=[GUIDANCE]
        )
        [flag] = await rule.flag(reported.refs)
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="ada")
        on = _app(sessions, knowledge, signals=KnowledgeOutcomeSignals(denied_approvals=True))
        await _watch(on)
        signal = [o for o in await knowledge_outcomes(sessions) if o.signal is not None]
        assert [o.reported_at for o in signal] == [denied.event.timestamp.astimezone(UTC)]
        # The person confirmed the entry after that denial, so it is not asked again.
        [still] = await rule.flag([GUIDANCE])
        assert still.status == "acknowledged"
        # Old denials two days apart count at their own times, so no day holds three.
        for day in range(3):
            await _run(off, f"old-{day}")
            at = _BASE + timedelta(days=2 * day)
            denial = EventType.TOOL_CALL_APPROVAL_DENIED
            await _append(sessions, f"old-{day}", denial, at, approval_id=f"old-{day}")
        await _watch(on)
        assert len(await knowledge_outcomes(sessions)) == 5
        daily = _rule(knowledge, sessions, InMemoryNoticeStore(), outcomes=3, within=timedelta(1))
        assert await daily.flag() == ()
        unbounded = _rule(knowledge, sessions, InMemoryNoticeStore(), outcomes=3)
        assert [f.ref for f in await unbounded.flag()] == [GUIDANCE]
        for app in (off, on):
            await app.aclose()

    asyncio.run(scenario())


def test_a_denial_counts_in_a_session_whose_id_its_events_show_by_an_alias() -> None:
    async def scenario():
        sessions = InMemorySessionStore()
        knowledge = await _knowledge()
        # The session id holds what is later registered as a secret, so the watcher is
        # handed the denial under a public alias of the session id, not the stored id.
        session_id = "order-example-secret-value"
        off = _app(sessions, knowledge)
        await _deny(off, session_id)
        on = _app(
            sessions,
            knowledge,
            signals=KnowledgeOutcomeSignals(denied_approvals=True),
            secret="example-secret-value",
        )
        [stored] = await _denials(on, session_id)
        public = on._project_persisted_event_record_for_exposure(stored)
        assert public.event.session_id != session_id
        await _watch(on)
        await _watch(on)
        [outcome] = await knowledge_outcomes(sessions)
        assert (outcome.session_id, outcome.refs) == (session_id, (GUIDANCE,))
        for app in (off, on):
            await app.aclose()

    asyncio.run(scenario())


def test_only_a_person_denying_ordinary_work_counts() -> None:
    async def scenario():
        knowledge = await _knowledge()
        signals = KnowledgeOutcomeSignals(denied_approvals=True)
        sessions = InMemorySessionStore()
        app = _app(sessions, knowledge, signals=signals)
        approval = await _pause(app, "approved")
        await _drain(
            app.resolve_tool_approval(
                approval.model_copy(update={"decision": ToolApprovalDecision.APPROVE})
            )
        )
        assert REFUNDED == [{"order": "order-1"}]
        actor = ResolutionActor(subject="timers", source=ResolutionActorSource.SYSTEM)
        await _deny(app, "system", resolved_by=actor)
        await _pause(app, "closed")
        await app.close_session("closed", reason="Nobody will refund it.")
        assert await _denials(app, "closed") == []

        expiring = _app(sessions, knowledge, signals=signals, expires_in_seconds=0.05)
        late = await _pause(expiring, "expired")
        await asyncio.sleep(0.2)
        await _drain(expiring.resolve_tool_approval(late))
        [expired] = await _denials(expiring, "expired")
        assert expired.event.payload["expired"] is True

        # An eval trial pauses on the approval like any run; denying it counts nothing.
        case = EvalCase(
            id="refund",
            request=RunRequest(agent_name="pricing", messages=[Message.text("user", "Price it")]),
        )
        [trial] = (await run_eval_case(app, case, suite_id="refunds")).trials
        assert trial.session_id is not None
        await _drain(app.resolve_tool_approval(await _denial(app, trial.session_id)))
        assert len(await _denials(app, trial.session_id)) == 1

        await _watch(app)
        assert await knowledge_outcomes(sessions) == []
        for each in (app, expiring):
            await each.aclose()

    asyncio.run(scenario())


def test_a_subagent_denial_counts_against_what_the_subagent_was_shown() -> None:
    def respond(request):
        helper = any(
            m.role == MessageRole.SYSTEM and "helper" in str(m.content) for m in request.messages
        )
        calls = (
            [("search_knowledge", {"query": "discount"}), ("issue_refund", {"order": "o"})]
            if helper
            else [
                ("read_knowledge", {"entry_id": NOTE.entry_id}),
                ("subagent", {"agent": "helper", "task": "Refund it."}),
            ]
        )
        return _scripted(calls)(request)

    async def scenario():
        sessions = InMemorySessionStore()
        app = CayuApp(
            session_store=sessions,
            enable_logging=False,
            knowledge_outcome_signals=KnowledgeOutcomeSignals(denied_approvals=True),
        )
        app.register_provider(ScriptedModelProvider(response_factory=respond), default=True)
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                knowledge_store=await _knowledge(),
                knowledge_access_scope=SCOPE,
            ),
            default=True,
        )
        subagents = SubagentTool(
            app,
            agents={"helper": SubagentSpec(agent_name="helper")},
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:signals:lead", behavior_version="1", implementation_version="1"
            ),
        )
        app.register_agent(
            AgentSpec(name="lead", model="m", system_prompt="lead"),
            tools=[ReadKnowledgeTool(), subagents],
        )
        app.register_agent(
            AgentSpec(name="helper", model="m", system_prompt="helper"),
            tools=[SearchKnowledgeTool(), IssueRefund()],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["issue_refund"]),
        )
        try:
            await _run(app, "lead", agent="lead")
            # The child's approval and lookups are the child session's own.
            denial = await _denial(app)
            assert denial.session_id != "lead"
            await _drain(app.resolve_tool_approval(denial))
            await _watch(app)
            [outcome] = await knowledge_outcomes(sessions)
            assert (outcome.session_id, outcome.refs) == (denial.session_id, (GUIDANCE,))
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_a_failed_eval_counts_each_piece_of_work_once() -> None:
    async def scenario():
        sessions = InMemorySessionStore()
        signals = KnowledgeOutcomeSignals(failed_evals=True)
        app = _app(sessions, await _knowledge(), signals=signals, calls=_WORK[:1])
        try:
            await _run(app, "scored")
            for status in ("passed", "unavailable", "error"):
                assert (
                    await record_failed_eval(app, session_id="scored", result=_eval(status)) is None
                )
            result = _eval(at=await _after_lookups(app, "scored"))
            first = await record_failed_eval(app, session_id="scored", result=result)
            assert first is not None and first.kind == EVAL_FAILED_KIND
            assert first.refs == (GUIDANCE,) and first.reported_at == result.created_at
            assert first.signal is not None and first.signal.eval_result == result.revision
            # Another failed evaluation of the same work is the same outcome.
            assert (
                await record_failed_eval(
                    app, session_id="scored", result=_eval(revision="b", at=result.created_at)
                )
                == first
            )
            # New work counts only what it showed since.
            await app.emit_event(
                Event(
                    type=EventType.KNOWLEDGE_LOOKUP,
                    session_id="scored",
                    payload={
                        "namespace": "default",
                        "entry_ids": [],
                        "shown_ids": [NOTE.entry_id],
                        "shown_revisions": [1],
                        "shown_as": ["text"],
                    },
                )
            )
            later = await _after_lookups(app, "scored")
            second = await record_failed_eval(
                app, session_id="scored", result=_eval(revision="c", at=later)
            )
            assert second is not None and second.key != first.key
            assert second.refs == (NOTE,)
            # Evaluated again with nothing new shown, it is the same outcome.
            again = _eval(revision="d", at=later + timedelta(seconds=1))
            assert await record_failed_eval(app, session_id="scored", result=again) == second
            assert len(await _outcome_events(app, "scored")) == 2
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_an_outcome_signal_is_read_leniently_and_never_dated_ahead() -> None:
    async def scenario():
        sessions = InMemorySessionStore()
        app = _app(sessions, await _knowledge(), calls=_WORK[:1])
        try:
            await _run(app, "later")
            ahead = datetime.now(UTC) + timedelta(days=30)
            for key, signal in (
                ("unknown", {"signal": "a_later_kind", "at": ahead.isoformat()}),
                ("ahead", {"signal": "approval_denied", "at": ahead.isoformat()}),
                (
                    "watermark",
                    {"signal": "eval_failed", "at": ahead.isoformat(), "through_sequence": 0},
                ),
            ):
                await app.emit_event(
                    Event(
                        type=KNOWLEDGE_OUTCOME_EVENT_TYPE,
                        session_id="later",
                        payload={
                            "key": key,
                            "kind": "rejected",
                            "refs": [GUIDANCE.model_dump()],
                            "signal": signal,
                        },
                    )
                )
            unknown, dated, watermark = await knowledge_outcomes(sessions)
            assert unknown.key == "unknown" and unknown.signal is None
            assert watermark.key == "watermark" and watermark.signal is None
            assert dated.signal is not None and dated.reported_at < ahead
            [event] = [
                r for r in await _outcome_events(app, "later") if r.event.payload["key"] == "ahead"
            ]
            assert dated.reported_at == event.event.timestamp.astimezone(UTC)
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_the_option_takes_only_booleans() -> None:
    with pytest.raises(TypeError):
        KnowledgeOutcomeSignals(denied_approvals="yes")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        CayuApp(enable_logging=False, knowledge_outcome_signals=True)  # ty: ignore[invalid-argument-type]


# The model searches, asks to refund, reads another note, then asks again.
_TWICE = [*_WORK, _WORK[1]]


def _shown(ref: KnowledgeRevisionRef) -> dict:
    return {
        "namespace": "default",
        "entry_ids": [],
        "shown_ids": [ref.entry_id],
        "shown_revisions": [ref.revision],
        "shown_as": ["text"],
    }


async def _append(sessions, session_id: str, kind, at: datetime | None = None, **payload) -> None:
    event = Event(type=kind, session_id=session_id, payload=payload)
    if at is not None:
        event = event.model_copy(update={"timestamp": at})
    await sessions.append_event(session_id, event)


async def _settle_newest(app: CayuApp, session_id: str, decision: ToolApprovalDecision) -> None:
    asked = await app.session_store.query_events(
        EventQuery(session_id=session_id, event_type=EventType.TOOL_CALL_APPROVAL_REQUESTED)
    )
    payload = asked[-1].event.payload
    request = ToolApprovalRequest(
        session_id=session_id,
        decision=decision,
        **{key: payload[key] for key in ("approval_id", "tool_round_id", "tool_call_id")},
    )
    await _drain(app.resolve_tool_approval(request))


@pytest.mark.parametrize("first", [ToolApprovalDecision.APPROVE, ToolApprovalDecision.DENY])
def test_a_denial_counts_only_what_was_shown_since_the_previous_decision(first) -> None:
    async def scenario():
        sessions = InMemorySessionStore()
        knowledge = await _knowledge()
        signals = KnowledgeOutcomeSignals(denied_approvals=True)
        app = _app(sessions, knowledge, signals=signals, calls=_TWICE)
        try:
            await _run(app, "twice")
            await _settle_newest(app, "twice", first)
            await _settle_newest(app, "twice", ToolApprovalDecision.DENY)
            await _watch(app)
            outcomes = await knowledge_outcomes(sessions)
            # The first decision counts everything before it; the second only the note
            # read since, whichever way the first went.
            expected = (
                [(NOTE,)] if first is ToolApprovalDecision.APPROVE else [(GUIDANCE,), (NOTE,)]
            )
            assert [o.refs for o in outcomes] == expected
        finally:
            await app.aclose()

    asyncio.run(scenario())


# Each session's events in order: a lookup showing a revision, or an approval requested,
# approved or denied; and what each denial counts. Calls x and y are asked about in one
# round, the others each in a round of its own.
_WINDOWS = {
    "approved-sibling": (["G", "R x", "R y", "A x", "D y"], {"y": (GUIDANCE,)}),
    "denied-both": (["G", "R x", "R y", "D x", "D y"], {"x": (GUIDANCE,), "y": None}),
    "denied-first": (["G", "R x", "R y", "D y", "A x"], {"y": (GUIDANCE,)}),
    "rounds": (["G", "R a", "A a", "N", "R b", "A b", "G", "R c", "D c"], {"c": (GUIDANCE,)}),
    "request-pruned": (["G", "A a", "N", "D b"], {"b": (NOTE,)}),
    # A subagent's window is its own session's: its parent's decision doesn't end it.
    "child": (["G", "R z", "parent:A p", "D z"], {"z": (GUIDANCE,)}),
}


def test_each_denial_has_its_own_window_by_event_sequence() -> None:
    async def scenario():
        sessions = InMemorySessionStore()
        signals = KnowledgeOutcomeSignals(denied_approvals=True, failed_evals=True)
        app = _app(sessions, await _knowledge(), signals=signals, calls=[])
        kinds = {
            "R": EventType.TOOL_CALL_APPROVAL_REQUESTED,
            "A": EventType.TOOL_CALL_APPROVED,
            "D": EventType.TOOL_CALL_APPROVAL_DENIED,
        }
        try:
            await _run(app, "parent")
            for name, (steps, _) in _WINDOWS.items():
                await _run(app, name)
                for step in steps:
                    session, step = step.split(":") if ":" in step else (name, step)
                    if step in ("G", "N"):
                        ref = GUIDANCE if step == "G" else NOTE
                        await _append(sessions, session, EventType.KNOWLEDGE_LOOKUP, **_shown(ref))
                        continue
                    kind, call = step.split()
                    await _append(
                        sessions,
                        session,
                        kinds[kind],
                        approval_id=call,
                        tool_call_id=f"call-{call}",
                        model_step_id="round" if call in "xy" else call,
                    )
            for session, (_, expected) in _WINDOWS.items():
                counted = {}
                for denied in await _denials(app, session):
                    outcome = await record_denied_approval(app, denied)
                    call = denied.event.payload["approval_id"]
                    counted[call] = None if outcome is None else outcome.refs
                assert counted == expected, session
            # A failed eval keeps its own window, which decisions don't end.
            result = _eval(at=await _after_lookups(app, "rounds"))
            failed = await record_failed_eval(app, session_id="rounds", result=result)
            assert failed is not None and failed.refs == (GUIDANCE, NOTE)
        finally:
            await app.aclose()

    asyncio.run(scenario())


_BASE = (datetime.now(UTC) - timedelta(days=400)).replace(
    hour=12, minute=0, second=0, microsecond=0
)


async def _reported(app: CayuApp, key: str, at: datetime, ref: KnowledgeRevisionRef) -> None:
    """An outcome on ``ref`` reported at ``at``: a signal's own time, never the clock's."""

    await app.emit_event(
        Event(
            type=KNOWLEDGE_OUTCOME_EVENT_TYPE,
            session_id="work",
            payload={
                "key": key,
                "kind": "rejected",
                "refs": [ref.model_dump()],
                "signal": {"signal": "approval_denied", "at": at.isoformat()},
            },
        )
    )


def _maintenance(knowledge, notices, rule: RejectedWorkFlags) -> KnowledgeFlagMaintenance:
    return KnowledgeFlagMaintenance(
        knowledge, notices, namespace="default", access_scope=SCOPE, producers=[rule.producer()]
    )


def test_a_window_counts_only_outcomes_inside_one_rolling_span() -> None:
    async def scenario():
        sessions = InMemorySessionStore()
        knowledge = await _knowledge()
        notices = InMemoryNoticeStore()
        app = _app(sessions, knowledge, calls=[])
        try:
            await _run(app, "work")
            for bad in (timedelta(0), timedelta(seconds=-1), 3600):
                with pytest.raises(ValueError):
                    _rule(knowledge, sessions, notices, outcomes=3, within=bad)
            daily = _rule(knowledge, sessions, notices, outcomes=3, within=timedelta(days=1))
            # Three on each revision over 40 hours: too spread out for one day.
            for ref in (GUIDANCE, NOTE):
                for hours in (0, 20, 40):
                    await _reported(
                        app, f"{ref.entry_id}-{hours}", _BASE + timedelta(hours=hours), ref
                    )
            assert await daily.flag() == ()
            # A fourth 24 hours after the second puts three in one day, though no calendar
            # day holds three; a microsecond later it would not.
            await _reported(app, "guidance-44", _BASE + timedelta(hours=44), GUIDANCE)
            late = _BASE + timedelta(hours=44, microseconds=1)
            await _reported(app, "note-44", late, NOTE)
            [flag] = await daily.flag()
            assert flag.ref == GUIDANCE and "3 separate outcomes" in flag.title
            # The outcomes that made it due, newest first; the older one is left out.
            keys = [line.split()[1] for line in (flag.text or "").splitlines()]
            assert keys == ["guidance-44", "discount-guidance-40", "discount-guidance-20"]
            # With no window, or the longest there is, every retained outcome counts.
            for within in (None, timedelta.max):
                wide = _rule(knowledge, sessions, InMemoryNoticeStore(), outcomes=3, within=within)
                assert {f.ref for f in await wide.flag()} == {GUIDANCE, NOTE}
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_after_a_confirmation_only_later_outcomes_in_one_window_ask_again(monkeypatch) -> None:
    async def scenario():
        sessions = InMemorySessionStore()
        knowledge = await _knowledge()
        notices = InMemoryNoticeStore()
        app = _app(sessions, knowledge, calls=[])
        try:
            await _run(app, "work")
            rule = _rule(knowledge, sessions, notices, outcomes=2, within=timedelta(hours=1))
            maintenance = _maintenance(knowledge, notices, rule)
            # Two bursts each reach the number; the flag lists the newer one on.
            for key, minutes in (("a", 0), ("b", 10), ("c", 720), ("d", 740), ("e", 750)):
                await _reported(app, key, _BASE + timedelta(minutes=minutes), GUIDANCE)
            [flag] = (await maintenance.run()).raised
            assert "3 separate outcomes" in flag.title
            assert [line.split()[1] for line in (flag.text or "").splitlines()] == ["e", "d", "c"]
            monkeypatch.setattr("cayu.notices._now", lambda: _BASE + timedelta(days=1))
            await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="ada")
            monkeypatch.undo()
            # Two after the confirmation but two hours apart: not asked again.
            await _reported(app, "f", _BASE + timedelta(days=2), GUIDANCE)
            await _reported(app, "g", _BASE + timedelta(days=2, hours=2), GUIDANCE)
            [still] = await rule.flag()
            assert (still.status, still.notice.occurrence) == ("acknowledged", 1)
            # A third within the hour of the second asks again, once.
            await _reported(app, "h", _BASE + timedelta(days=2, hours=2, minutes=30), GUIDANCE)
            [opened] = await rule.flag()
            assert (opened.status, opened.notice.occurrence) == ("open", 2)
            [raised] = (await maintenance.run()).raised
            assert (raised.status, raised.notice.occurrence) == ("open", 2)
            # Long after its window, with one more outcome far from the rest, the pass
            # keeps it.
            await _reported(app, "i", _BASE + timedelta(days=5), GUIDANCE)
            result = await maintenance.run(now=datetime.now(UTC) + timedelta(days=30))
            assert result.resolved == ()
            [kept] = await list_knowledge_flags(notices, statuses=("open",))
            assert kept.notice.occurrence == 2 and "rejected i " in (kept.text or "")
        finally:
            await app.aclose()

    asyncio.run(scenario())
