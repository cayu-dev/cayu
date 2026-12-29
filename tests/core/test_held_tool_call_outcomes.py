"""A later turn tells the model once how a call it holds ended."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from tests.core.session_store_conformance.support import (
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_automatic_recall_context import (
    TRANSCRIPT_LEXICAL_CHANNEL,
    _admission,
    _fusion,
)
from tests.core.test_held_tool_call_proposals import _identity
from tests.core.test_held_tool_call_rules import HOLD, Clock, _decide
from tests.core.test_held_tool_calls import (
    MAIL,
    PerTool,
    ScriptedModelProvider,
    SendMail,
    _approve,
    calls,
    make_app,
    proposals,
    say,
    turn,
)
from tests.core.test_settled_delivery import _drain_delivery, _SQLiteTestDeliveryOwner
from tests.core.test_tool_call_subjects import _existing_store

from cayu import CayuApp, Message
from cayu.agents import AgentSpec
from cayu.approvals import ToolApprovalDecision
from cayu.approvals.user_input import UserInputResponse
from cayu.context.base import (
    ContextPolicy,
    ContextRequest,
    MessageWindowContextPolicy,
    RecentTurnsContextPolicy,
)
from cayu.context.footprints import RequestFootprintConfig
from cayu.events import EventType
from cayu.memory.context import AutomaticRecallContextPolicy, AutomaticRecallSourceConfig
from cayu.messages import MessageRole, TextPart
from cayu.runtime._held_tool_call_outcomes import UNTOLD_CHECKPOINT_KEY, remember_told
from cayu.runtime._settled_delivery import _SettledDeliveryPin
from cayu.sessions import ForkSessionRequest, ResumeRequest
from cayu.tools.base import ToolContext, ToolResult
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult
from cayu.tools.user_input import UserInputTool

__all__ = ["conformance_postgres_dsn", "session_store_case"]
NOTE = "This note is from the runtime"


class Mail(SendMail):
    failing = False

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        await super().run(ctx, args)
        return ToolResult(content="Read by nobody else.", is_error=self.failing)


class HoldForAMinute(PerTool):
    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        decided = await super().authorize(request)
        if decided.decision is HOLD:
            decided.approval_expires_in_seconds = 60
        return decided


async def said(app: CayuApp) -> list[str]:
    transcript = await app.session_store.load_transcript("talk")
    return [
        part.text
        for message in transcript
        if message.role is MessageRole.USER
        for part in message.content
        if isinstance(part, TextPart)
    ]


def noted(note: str, text: str) -> Message:
    return Message(role="user", content=(TextPart(text=note), TextPart(text=text)))


async def untold(app: CayuApp) -> dict:
    return (await app.session_store.load_checkpoint("talk") or {}).get(UNTOLD_CHECKPOINT_KEY, {})


@pytest.mark.parametrize(
    ("became", "how"),
    [
        ("ran", "approved this call and it ran"),
        ("failed", "did not succeed"),
        ("denied", "a person denied this call"),
        ("expired", "nobody approved this call in time"),
        ("closed", "was closed"),
        ("deleted", "can't be seen"),
    ],
)
def test_the_next_turn_says_once_how_a_held_call_ended(became, how) -> None:
    async def scenario() -> None:
        clock, mail = Clock(), Mail()
        mail.failing = became == "failed"
        app, provider = make_app(
            [calls(MAIL), say(), say(), say(), say()],
            [mail],
            policy=HoldForAMinute(send_mail=HOLD),
            clock=clock,
        )
        await turn(app)
        [name] = await proposals(app)
        assert await untold(app) == {name: "send_mail"}
        # Nothing to tell while it waits.
        await turn(app, "Hello.")
        assert await said(app) == ["Write to a.", "Hello."]

        if became in {"ran", "failed"}:
            await _approve(app, await app.read_tool_call_proposal(name))
        elif became == "denied":
            await _decide(app, name, ToolApprovalDecision.DENY)
        elif became == "expired":
            clock.now += timedelta(minutes=5)
        else:
            await app.close_session(name, reason="Not needed.")
            if became == "deleted":
                await app.delete_session(name)

        events = await turn(app, "And now?")
        assert events[-1].type == EventType.SESSION_COMPLETED
        [*_, note, asked] = await said(app)
        assert note.startswith(NOTE) and asked == "And now?"
        assert "- send_mail: " in note and how in note and name in note
        # What the tool returned isn't in it, nor anywhere the model reads.
        assert "Read by nobody else" not in str(provider.requests[-1].messages)
        assert provider.requests[-1].messages[-1] == noted(note, "And now?")
        assert await untold(app) == {}

        await turn(app, "Thanks.")
        assert sum(text.startswith(NOTE) for text in await said(app)) == 1

    asyncio.run(scenario())


def test_a_turn_that_is_refused_or_started_twice_tells_it_once(session_store_case) -> None:
    async def scenario() -> None:
        store = await _open_store(session_store_case)
        durable = session_store_case[0] != "memory"
        other_store = _existing_store(session_store_case) if durable else store
        mail = Mail()
        app, _ = make_app([calls(MAIL), say(), say()], [mail], store=store)
        other, _ = make_app([say()], [mail], store=other_store)
        await turn(app)
        [name] = await proposals(app)
        await _approve(app, await app.read_tool_call_proposal(name))

        talk = await app.session_store.load("talk")
        late = ResumeRequest(
            session_id="talk",
            messages=[Message.text("user", "Too late.")],
            expected_run_epoch=talk.run_epoch - 1,
        )
        with pytest.raises(Exception, match="epoch|run"):
            async for _ in app.resume(late):
                pass
        assert await untold(app) == {name: "send_mail"}
        assert not any(text.startswith(NOTE) for text in await said(app))

        ended = await asyncio.gather(turn(app, "One."), turn(other, "Two."), return_exceptions=True)
        assert any(not isinstance(result, BaseException) for result in ended), ended
        assert sum(text.startswith(NOTE) for text in await said(app)) == 1
        assert await untold(app) == {}

    asyncio.run(scenario())


def test_a_result_that_tells_the_outcome_leaves_nothing_to_tell() -> None:
    """A worker lost before the result was stored answers again, and by then the call ran."""

    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say()], [Mail()])
        await turn(app)
        [name] = await proposals(app)
        for status, left in [("unsettled", {name: "send_mail"}), ("completed", {})]:
            told = ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                metadata={"held_tool_call": name, "held_tool_call_status": status},
            )
            await remember_told(app.session_store, "talk", "send_mail", told)
            assert await untold(app) == left

    asyncio.run(scenario())


def test_automatic_recall_still_asks_about_what_the_user_said() -> None:
    asked: list[str] = []

    class Recalls(AutomaticRecallContextPolicy):
        async def _recall_for_interaction(self, request, *, query, **kwargs):
            asked.append(query)
            return await super()._recall_for_interaction(request, query=query, **kwargs)

    async def scenario() -> None:
        recalls = Recalls(
            admission_policy=_admission(),
            fusion_config=_fusion(TRANSCRIPT_LEXICAL_CHANNEL),
            sources=AutomaticRecallSourceConfig(include_knowledge=False, knowledge_required=False),
        )
        app = CayuApp(
            request_footprint=RequestFootprintConfig(
                fingerprint_key_id="test-memory-key",
                fingerprint_key="automatic-recall-test-key-material",
            ),
            enable_logging=False,
        )
        provider = ScriptedModelProvider([calls(MAIL), say(), say()])
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="mailer", model="scripted"),
            tools=[Mail()],
            tool_policy=PerTool(send_mail=HOLD),
            context_policy=recalls,
        )
        events = await turn(app)
        assert events[-1].type == EventType.SESSION_COMPLETED, events[-1].payload
        [name] = await proposals(app)
        await _approve(app, await app.read_tool_call_proposal(name))
        await turn(app, "Where is the atlas?")
        assert asked == ["Write to a.", "Where is the atlas?"]
        assert (await said(app))[-2].startswith(NOTE)

    asyncio.run(scenario())


@pytest.mark.parametrize("beside", ["question", "approval"])
def test_a_call_answered_after_a_pause_is_told_later_too(beside, session_store_case) -> None:
    class Pay(Mail):
        spec = Mail.spec.model_copy(update={"name": "pay"})

    async def scenario() -> None:
        store = await _open_store(session_store_case)
        other = ("ask_user", {"question": "Which one?"}) if beside == "question" else ("pay", {})
        app, _ = make_app(
            [calls(MAIL, other), say(), say()],
            [Mail(), Pay(), UserInputTool()],
            policy=PerTool(send_mail=HOLD, pay=ToolPolicyDecision.REQUIRE_APPROVAL),
            store=store,
        )
        events = await turn(app)
        [name] = await proposals(app)
        # The model was told nothing yet: the round is still open.
        assert await untold(app) == {}
        if beside == "question":
            [asked] = [e for e in events if e.type == EventType.SESSION_AWAITING_USER_INPUT]
            answer = UserInputResponse(
                session_id="talk", input_id=asked.payload["input_id"], answer="The first."
            )
            events = [event async for event in app.resolve_user_input(answer)]
        else:
            events = await _decide(app, "talk", ToolApprovalDecision.APPROVE)
        assert events[-1].type == EventType.SESSION_COMPLETED
        assert await untold(app) == {name: "send_mail"}

        await _approve(app, await app.read_tool_call_proposal(name))
        await turn(app, "And now?")
        [*_, note, asked_now] = await said(app)
        assert note.startswith(NOTE) and name in note and asked_now == "And now?"
        assert await untold(app) == {}

    asyncio.run(scenario())


def test_a_delivered_event_begins_with_the_note(tmp_path) -> None:
    async def scenario() -> None:
        app, provider = make_app([calls(MAIL), say(), say()], [Mail()])
        await turn(app)
        [name] = await proposals(app)
        await _approve(app, await app.read_tool_call_proposal(name))
        talk = await app.session_store.load("talk")
        pin = _SettledDeliveryPin(
            session_id="talk",
            session_instance_id=talk.instance_id,
            expected_run_epoch=talk.run_epoch,
            agent_name="mailer",
            text="An event.",
        )
        owner = _SQLiteTestDeliveryOwner(
            tmp_path / "owner.db", store_identity="memory", access_scope="default", event_key="one"
        )
        assert await _drain_delivery(app, owner, pin) == (True, None)
        [*_, note, event] = await said(app)
        assert note.startswith(NOTE) and event == "An event."
        assert provider.requests[-1].messages[-1] == noted(note, "An event.")
        # The delivery is found again as admitted, and isn't made twice.
        delivered, probe = await _drain_delivery(app, owner, pin)
        assert not delivered and probe.completion is not None

    asyncio.run(scenario())


class OnlyTheLastMessage(ContextPolicy):
    execution_profile_identity = _identity("only-the-last-message")

    async def build(self, request: ContextRequest) -> list[Message]:
        return request.messages[-1:]


@pytest.mark.parametrize(
    "context",
    [
        RecentTurnsContextPolicy(max_user_turns=1),
        MessageWindowContextPolicy(max_messages=1),
        OnlyTheLastMessage(),
    ],
    ids=["turns", "messages", "custom"],
)
def test_no_context_policy_can_cut_the_note_off(context) -> None:
    async def scenario() -> None:
        app, provider = make_app(
            [calls(MAIL), say(), say(), say()],
            [Mail()],
            context_policy=context,
        )
        await turn(app)
        [name] = await proposals(app)
        await _approve(app, await app.read_tool_call_proposal(name))
        await turn(app, "And now?")
        [note, _] = (await said(app))[-2:]
        assert name in note
        assert provider.requests[-1].messages == [noted(note, "And now?")]
        await turn(app, "Thanks.")
        assert provider.requests[-1].messages == [Message.text("user", "Thanks.")]

    asyncio.run(scenario())


def test_a_fork_with_the_checkpoint_is_told_as_its_source_is() -> None:
    async def scenario() -> None:
        app, provider = make_app([calls(MAIL), say(), say(), say()], [Mail()])
        await turn(app)
        [name] = await proposals(app)
        fork = ForkSessionRequest(source_session_id="talk", session_id="fork")
        assert [event async for event in app.fork_session(fork)]
        await _approve(app, await app.read_tool_call_proposal(name))
        for session_id in ("fork", "talk"):
            await turn(app, "And now?", session_id)
            told = provider.requests[-1].messages[-1].content[0].text
            assert told.startswith(NOTE) and name in told

    asyncio.run(scenario())
