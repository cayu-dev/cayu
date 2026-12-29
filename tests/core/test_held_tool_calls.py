"""``ToolPolicyDecision.HOLD``: a call waits for a person while its conversation goes on."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from tests.core.test_held_tool_call_proposals import ARGS, SendMail, _approve, _identity
from tests.core.test_stop_during_child_wait import _abandon, _hang, _hang_after

from cayu import AgentSpec, CayuApp, Message
from cayu._event_outcomes import event_outcome
from cayu.approvals import (
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolCallProposalStatus,
)
from cayu.approvals.review import (
    HumanReviewContext,
    HumanReviewDisclosure,
    HumanReviewField,
    HumanReviewPolicy,
)
from cayu.approvals.user_input import UserInputResponse
from cayu.deadlines import ExecutionDeadline
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.operation_outcomes import summarize_operation_outcomes
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.external_agents.tools import _ExternalToolPolicy
from cayu.messages import ToolResultPart
from cayu.observability.hooks import BeforeToolCallDecision, RuntimeHook
from cayu.observability.logging import LoggingEventSink
from cayu.observability.otel import OpenTelemetryEventSink
from cayu.providers import ModelStreamEvent
from cayu.runners.local import LocalRunner
from cayu.runtime import _held_tool_calls
from cayu.runtime._pending_tool_round_recovery import PendingToolRoundRecovery
from cayu.runtime._session_abandonment import held_work
from cayu.runtime.evidence import RuntimeEvidenceRequest, runtime_evidence
from cayu.runtime.loop_policies import RequireFinalTool
from cayu.sessions import (
    IncompleteSessionRecoveryRequest,
    InterruptSessionRequest,
    PendingActionQuery,
    ResumeRequest,
    RunOutcome,
    RunRequest,
    SessionQuery,
    SessionStatus,
)
from cayu.sessions._event_activity import event_activity
from cayu.sessions._rollup import session_facts, tool_failure_kind, tool_failure_owner
from cayu.sessions._tool_call_proposal_record import HeldToolCall, session_held_tool_call
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.invocation import InvocationOriginClaim
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.queries import SessionDebugState
from cayu.storage.migrations import SchemaMode
from cayu.storage.postgres import PostgresSessionStore
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import PlannedToolRun, TaintAwareToolPolicy, ToolPlace, ToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.outcomes import HELD_TOOL_CALL_KEY
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.tools.user_input import UserInputTool
from cayu.vaults import StaticVault
from cayu.workspaces.local import LocalWorkspace

MAIL = ("send_mail", ARGS)


class ReadPage(Tool):
    spec = ToolSpec(
        name="read_page",
        input_schema={"type": "object"},
        effect=ToolEffect.NONE,
        execution_profile_identity=_identity("read-page"),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="A page.")


class ReadWeb(ReadPage):
    spec = ReadPage.spec.model_copy(update={"name": "read_web"})


class PerTool(ToolPolicy):
    """One decision for each tool named; any other tool runs."""

    execution_profile_identity = _identity("per-tool")

    def __init__(self, **decisions: ToolPolicyDecision) -> None:
        self.decisions = decisions

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return ToolPolicyResult(
            decision=self.decisions.get(request.tool_name, ToolPolicyDecision.ALLOW)
        )


HOLD_MAIL = PerTool(send_mail=ToolPolicyDecision.HOLD)


def calls(*named: tuple[str, dict], first: int = 1) -> list[ModelStreamEvent]:
    return [
        *(
            ModelStreamEvent.tool_call(id=f"call_{index}", name=name, arguments=arguments)
            for index, (name, arguments) in enumerate(named, start=first)
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def say(text: str = "Done.") -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def make_app(
    steps: list,
    tools: list[Tool],
    *,
    store=None,
    policy=HOLD_MAIL,
    clock=None,
    adopts=None,
    review=None,
    vault=False,
    tasks=None,
    **agent,
):
    app = CayuApp(
        task_store=tasks,
        session_store=store or InMemorySessionStore(),
        enable_logging=False,
        clock=clock,
        execution_profile_policy=adopts,
        human_review_policy=review,
    )
    if vault:
        spec = EnvironmentSpec(name="local", execution_profile_identity=_identity("local"))
        secrets = StaticVault({"key": "obviously-fake"})
        app.register_environment(Environment(spec, vault=secrets), default=True)
    provider = ScriptedModelProvider(steps)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="mailer", model="scripted"), tools=tools, tool_policy=policy, **agent
    )
    return app, provider


async def turn(app: CayuApp, text: str = "Write to a.", session_id: str = "talk") -> list[Event]:
    message = [Message.text("user", text)]
    if await app.session_store.load(session_id) is None:
        stream = app.run(RunRequest(agent_name="mailer", session_id=session_id, messages=message))
    else:
        stream = app.resume(ResumeRequest(session_id=session_id, messages=message))
    return [event async for event in stream]


async def proposals(app: CayuApp) -> list[str]:
    page = await app.session_store.list_sessions(SessionQuery())
    return sorted(s.id for s in page.sessions if s.id.startswith("held-tool-call-"))


async def results(app: CayuApp, session_id: str = "talk") -> list[ToolResultPart]:
    transcript = await app.session_store.load_transcript(session_id)
    return [part for m in transcript for part in m.content if isinstance(part, ToolResultPart)]


@pytest.mark.parametrize("durable", [False, True], ids=["memory", "sqlite"])
def test_the_conversation_goes_on_and_the_call_runs_once_approved(durable, tmp_path) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "s.db") if durable else None
        tool = SendMail()
        app, provider = make_app([calls(MAIL), say(), say("Hello.")], [tool], store=store)
        events = await turn(app)
        assert events[-1].type == EventType.SESSION_COMPLETED

        [proposal] = await proposals(app)
        [blocked] = [e for e in events if e.type == EventType.TOOL_CALL_BLOCKED]
        assert blocked.payload["denied_by"] == "held"
        assert blocked.payload["metadata"] == {
            "held_tool_call": proposal,
            "held_tool_call_status": "pending_approval",
        }
        assert not [e for e in events if e.type == EventType.TOOL_CALL_STARTED]
        [result] = await results(app)
        assert result.is_error and proposal in result.content
        assert "waits" in result.content and "Don't make this call again" in result.content

        # The person writes again while the call waits.
        assert (await turn(app, "And hello."))[-1].type == EventType.SESSION_COMPLETED
        assert tool.calls == [] and len(provider.requests) == 3

        waiting = await app.read_tool_call_proposal(proposal)
        assert waiting is not None and waiting.status is ToolCallProposalStatus.PENDING_APPROVAL
        await _approve(app, waiting)
        done = await app.read_tool_call_proposal(proposal)
        assert done is not None and done.status is ToolCallProposalStatus.COMPLETED
        assert tool.calls == [ARGS] and len(provider.requests) == 3
        talk = await app.session_store.load("talk")
        assert talk is not None and talk.status is SessionStatus.COMPLETED
        await app.aclose()

    asyncio.run(scenario())


def _process(folder: Path, point: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tests.core._held_tool_call_process", folder, point],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize("dies_at", ["planned", "asking", "waiting"])
def test_a_process_lost_around_the_proposal_leaves_one_that_waits(dies_at, tmp_path) -> None:
    died = _process(tmp_path, dies_at)
    assert died.returncode == 9, died.stderr
    done = _process(tmp_path, "never")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == {
        "ended": "session.completed",
        "proposals": ["pending_approval"],
        "named": [True],
        "denied_by": ["held"],
        "ran": 0,
    }


@pytest.mark.parametrize("dies_at", ["replacing", "replaced"])
def test_a_sweep_and_the_next_turn_finish_a_replacement_a_lost_process_left(
    dies_at, tmp_path
) -> None:
    async def left() -> dict:
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        talk = await store.load("talk")
        assert talk is not None and talk.status is SessionStatus.RUNNING
        checkpoint = await store.load_checkpoint("talk")
        await store.close()
        return checkpoint

    assert _process(tmp_path, "never").returncode == 0
    died = _process(tmp_path, dies_at)
    assert died.returncode == 9, died.stderr
    # What is owed is the round, which is work. The mark of the replacement is inside it.
    checkpoint = asyncio.run(left())
    assert "pending_tool_round" in held_work(checkpoint)
    assert "held_tool_call_replaces" not in checkpoint
    assert "held_tool_call_replaces" in json.dumps(checkpoint["pending_tool_round"])

    done = _process(tmp_path, "sweep")
    assert done.returncode == 0, done.stderr
    ended = json.loads(done.stdout.splitlines()[-1])
    assert sorted(ended["proposals"]) == ["closed", "pending_approval"]
    assert ended["ended"] == "session.completed" and ended["ran"] == 0
    assert ended["denied_by"] == ["held", "held"]


async def _decide(
    app: CayuApp, session_id: str, decision: ToolApprovalDecision, **reviewed
) -> list[Event]:
    """Answer the approval a session waits for."""

    session = await app.session_store.load(session_id)
    assert session is not None
    pending = (await app.session_store.load_checkpoint(session_id))["pending_tool_approval"]
    request = ToolApprovalRequest(
        session_id=session_id,
        approval_id=pending["approval_id"],
        tool_round_id=pending["tool_round_id"],
        tool_call_id=pending["tool_call_id"],
        decision=decision,
        **reviewed,
    )
    async with aclosing(app.resolve_tool_approval(request)) as stream:
        return [event async for event in stream]


def test_the_same_call_joins_the_one_that_waits_and_asks_again_after_it_ended() -> None:
    async def scenario() -> None:
        other = ("send_mail", {"to": "b@example.test"})
        steps = [calls(MAIL, MAIL), say(), calls(MAIL, other), say(), calls(MAIL), say()]
        app, _ = make_app(steps, [SendMail()])
        await turn(app)
        [first] = await proposals(app)
        assert [first in part.content for part in await results(app)] == [True, True]

        await turn(app)
        assert len(await proposals(app)) == 2  # The other address is another call.
        assert first in (await results(app))[2].content

        await _decide(app, first, ToolApprovalDecision.DENY)
        await turn(app)
        [*_, last] = await results(app)
        assert first not in last.content and "waits" in last.content
        assert len(await proposals(app)) == 3

    asyncio.run(scenario())


@pytest.mark.parametrize("decision", list(ToolApprovalDecision))
def test_a_call_held_beside_an_approval_is_asked_for_first_and_left_alone(decision) -> None:
    class Pay(SendMail):
        spec = SendMail.spec.model_copy(update={"name": "pay"})

    async def scenario() -> None:
        mail, pay = SendMail(), Pay()
        policy = PerTool(send_mail=ToolPolicyDecision.HOLD, pay=ToolPolicyDecision.REQUIRE_APPROVAL)
        app, _ = make_app([calls(MAIL, ("pay", {})), say()], [mail, pay], policy=policy)
        assert (await turn(app))[-1].type == EventType.SESSION_INTERRUPTED
        [proposal] = await proposals(app)
        waiting = await app.read_tool_call_proposal(proposal)
        assert waiting is not None and waiting.status is ToolCallProposalStatus.PENDING_APPROVAL

        events = await _decide(app, "talk", decision)
        assert events[-1].type == EventType.SESSION_COMPLETED
        assert len(pay.calls) == (decision is ToolApprovalDecision.APPROVE) and mail.calls == []
        assert await app.read_tool_call_proposal(proposal) == waiting
        assert await proposals(app) == [proposal]
        assert proposal in (await results(app))[0].content

        await _approve(app, waiting)
        assert mail.calls == [ARGS]

    asyncio.run(scenario())


class DeliveryReview(HumanReviewPolicy):
    """Checks every argument it is given, as the example of the human review guide does."""

    version = "delivery-v1"
    binding_key = b"test-fixture-only-binding-key-32-bytes"

    def authorize(self, context, *, session_id, session_metadata, action) -> bool:
        return context == REVIEWER

    def project(self, context, source) -> HumanReviewDisclosure:
        if source.kind == "tool_approval" and any(
            arguments != {"window": "morning"} for arguments in source.arguments_by_call.values()
        ):
            return HumanReviewDisclosure(status="redacted")
        listed = ", ".join(call.tool_name for call in source.calls)
        assert {call.tool_call_id for call in source.calls} == set(source.arguments_by_call)
        return HumanReviewDisclosure(
            status="permitted",
            sensitive_content="application_attested",
            fields=(HumanReviewField(label="Delivery", text=listed),),
        )


REVIEWER = HumanReviewContext(recipient="person", purpose="delivery")
MORNING = {"window": "morning"}


@pytest.mark.parametrize("vault", [False, True], ids=["static", "with-a-vault"])
@pytest.mark.parametrize("held", ["first", "last"])
def test_what_a_person_decides_beside_a_held_call_leaves_it_out(held, vault, tmp_path) -> None:
    """It isn't denied, and has an approval of its own, which this decision leaves alone."""

    async def scenario() -> None:
        policy = PerTool(
            send_mail=ToolPolicyDecision.HOLD,
            read_page=ToolPolicyDecision.REQUIRE_APPROVAL,
            read_web=ToolPolicyDecision.DENY,
        )
        step = [("read_page", MORNING), ("read_web", MORNING)]
        step.insert(0 if held == "first" else 2, MAIL)
        store = SQLiteSessionStore(tmp_path / "held.db")
        app, _ = make_app(
            [calls(*step), say()],
            [SendMail(), ReadPage(), ReadWeb()],
            store=store,
            policy=policy,
            review=DeliveryReview(),
            vault=vault,
        )
        await turn(app)
        settled = [("read_page", "eligible"), ("read_web", "denied")]
        page = await store.query_pending_actions(PendingActionQuery(session_id="talk"))
        [action] = page.actions
        assert [(call.tool_name, call.on_grant) for call in action.approval_calls] == settled
        view = await app.inspect_human_review("talk", context=REVIEWER)
        assert view.status == "permitted"
        assert [(call.tool_name, call.on_grant) for call in view.calls] == settled
        assert [field.text for field in view.fields] == ["read_page, read_web"]

        # A policy's own words stay private beside a vault; that the call was held does not.
        [asked] = await store.query_events(
            EventQuery(session_id="talk", event_types=(EventType.TOOL_CALL_APPROVAL_REQUESTED,))
        )
        stored = asked.event.payload["approval"]["tool_calls"][step.index(MAIL)]
        assert stored["metadata"] == {"held_tool_call": (await proposals(app))[0]}
        assert ("reason" in stored) is not vault

        await _decide(app, "talk", ToolApprovalDecision.APPROVE, review_reference=view.reference)
        decided = await app.inspect_decided_approval(
            "talk", approval_id=action.approval_id, context=REVIEWER
        )
        assert decided.status == "permitted" and decided.decision == "approved"
        assert (decided.calls, decided.fields) == (view.calls, view.fields)
        await app.aclose()

    asyncio.run(scenario())


def test_the_review_of_a_question_beside_a_held_call_leaves_it_out() -> None:
    async def scenario() -> None:
        steps = [calls(MAIL, ("ask_user", {"question": "Which one?"})), say()]
        app, _ = make_app(steps, [SendMail(), UserInputTool()], review=DeliveryReview())
        await turn(app)
        view = await app.inspect_human_review("talk", context=REVIEWER)
        assert [call.tool_name for call in view.calls] == ["ask_user"]
        assert [field.text for field in view.fields] == ["ask_user"]

    asyncio.run(scenario())


def test_a_call_held_for_its_taint_waits_with_the_labels_it_was_held_for() -> None:
    async def scenario() -> None:
        policy = TaintAwareToolPolicy(
            taint_sources={"read_web": ["web"], "send_mail": ["mail"]},
            protected_tools={"send_mail": ["web"], "read_page": ["mail"]},
            decision=ToolPolicyDecision.HOLD,
        )
        steps = [calls(("read_web", {}), MAIL, ("read_page", {})), say()]
        app, _ = make_app(steps, [SendMail(), ReadWeb(), ReadPage()], policy=policy)
        await turn(app)
        # The held call brought no label of its own, so the read after it ran.
        assert [part.is_error for part in await results(app)] == [False, True, False]
        [proposal] = await proposals(app)
        session = await app.session_store.load(proposal)
        assert session_held_tool_call(session) == HeldToolCall(frozenset({"web"}))
        pending = (await app.session_store.load_checkpoint(proposal))["pending_tool_approval"]
        assert pending["metadata"]["matched_taint_labels"] == ["web"]

    asyncio.run(scenario())


def test_the_proposal_belongs_to_the_conversation_but_not_to_its_deadline() -> None:
    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say()], [SendMail()])
        request = RunRequest(
            agent_name="mailer",
            session_id="talk",
            messages=[Message.text("user", "Write to a.")],
            labels={"team": "sales"},
            invocation_origin=InvocationOriginClaim(subject="ana", tenant="example"),
            execution_deadline=ExecutionDeadline.after(300),
        )
        async for _ in app.run(request):
            pass
        [name] = await proposals(app)
        proposal = await app.session_store.load(name)
        assert proposal is not None and proposal.labels == {"team": "sales"}
        origin = proposal.invocation.origin
        assert (origin.subject, origin.tenant) == ("ana", "example")
        assert proposal.metadata["held_in_session_id"] == "talk"
        assert proposal.execution_deadline.expires_at is None

    asyncio.run(scenario())


def test_a_proposal_deleted_meanwhile_is_not_made_again(monkeypatch) -> None:
    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say(), calls(MAIL), say()], [SendMail()])
        ask = _held_tool_calls.run_tool_call_once

        async def deleted_first(app, *args, session_id, **kwargs):
            await ask(app, *args, session_id=session_id, **kwargs)
            await _decide(app, session_id, ToolApprovalDecision.DENY)
            assert await app.delete_session(session_id)
            return await ask(app, *args, session_id=session_id, **kwargs)

        monkeypatch.setattr(_held_tool_calls, "run_tool_call_once", deleted_first)
        await turn(app)
        [result] = await results(app)
        assert "was deleted" in result.content and await proposals(app) == []
        deleted = result.structured["metadata"][HELD_TOOL_CALL_KEY]

        monkeypatch.setattr(_held_tool_calls, "run_tool_call_once", ask)
        await turn(app)
        [name] = await proposals(app)
        assert name != deleted  # The deleted one's ID isn't used again.

    asyncio.run(scenario())


def test_a_store_that_fails_leaves_the_round_to_be_continued(monkeypatch) -> None:
    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say()], [SendMail()])
        ask = _held_tool_calls.run_tool_call_once

        async def fail(*args, **kwargs):
            raise RuntimeError("The store is down.")

        monkeypatch.setattr(_held_tool_calls, "run_tool_call_once", fail)
        assert (await turn(app))[-1].type == EventType.SESSION_FAILED
        assert await results(app) == [] and await proposals(app) == []
        monkeypatch.setattr(_held_tool_calls, "run_tool_call_once", ask)
        assert (await turn(app))[-1].type == EventType.SESSION_COMPLETED
        [name] = await proposals(app)
        assert name in (await results(app))[0].content

    asyncio.run(scenario())


@pytest.mark.parametrize("name", ["edit_files", "ask_user"])
def test_a_call_that_acts_on_its_conversation_asks_there_whatever_it_declares(name) -> None:
    class EditFiles(SendMail):
        spec = ToolSpec(
            name="edit_files",
            input_schema={"type": "object"},
            effect=ToolEffect.EXTERNAL,
            parallel_safe=False,
            workspace_mutation=True,
            execution_profile_identity=_identity("edit-files"),
        )

    class Asks(UserInputTool):
        runs_in_any_session = True

    async def scenario() -> None:
        policy = PerTool(edit_files=ToolPolicyDecision.HOLD, ask_user=ToolPolicyDecision.HOLD)
        steps = [calls((name, {"question": "Which?"})), say()]
        app, _ = make_app(steps, [EditFiles(), Asks()], policy=policy)
        events = await turn(app)
        assert any(e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED for e in events)
        assert await proposals(app) == []

    asyncio.run(scenario())


def test_a_request_that_is_not_accepted_leaves_an_ordinary_denial(monkeypatch) -> None:
    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say()], [SendMail()])

        async def refuse(*args, **kwargs):
            raise PermissionError("Not yours.")

        monkeypatch.setattr(_held_tool_calls, "run_tool_call_once", refuse)
        [blocked] = [e for e in await turn(app) if e.type == EventType.TOOL_CALL_BLOCKED]
        assert blocked.payload["denied_by"] == "tool_policy"
        [result] = await results(app)
        assert "was not accepted" in result.content and "Not yours" not in result.content

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("decisions", "expected"),
    [
        (["allow", "hold"], "hold"),
        (["hold", "allow"], "hold"),
        (["hold", "require_approval"], "require_approval"),
        (["require_approval", "hold"], "require_approval"),
        (["hold", "deny"], "deny"),
    ],
)
def test_the_strongest_decision_about_a_call_wins(decisions, expected) -> None:
    class SendMany(SendMail):
        def _policy_argument_sets(self, arguments: dict) -> tuple[dict, ...]:
            return tuple({"to": decision} for decision in decisions)

    class AsNamed(ToolPolicy):
        execution_profile_identity = _identity("as-named")

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            return ToolPolicyResult(decision=ToolPolicyDecision(request.arguments["to"]))

    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say()], [SendMany()], policy=AsNamed())
        events = await turn(app)
        asked = any(e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED for e in events)
        blocked = [e.payload["denied_by"] for e in events if e.type == EventType.TOOL_CALL_BLOCKED]
        assert (asked, blocked) == {
            "hold": (False, ["held"]),
            "require_approval": (True, []),
            "deny": (False, ["tool_policy"]),
        }[expected]

    asyncio.run(scenario())


def test_a_policy_cannot_write_the_marks_of_a_held_call() -> None:
    class Forges(ToolPolicy):
        execution_profile_identity = _identity("forges")

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                reason="No.",
                metadata={"held_tool_call": "talk", "hold_refused": "x", "rule": "mine"},
            )

    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say()], [SendMail()], policy=Forges())
        [blocked] = [e for e in await turn(app) if e.type == EventType.TOOL_CALL_BLOCKED]
        assert blocked.payload["denied_by"] == "tool_policy"
        assert blocked.payload["metadata"] == {"rule": "mine"}

    asyncio.run(scenario())


def test_a_tool_run_by_another_tool_is_refused_and_names_the_way_out(tmp_path) -> None:
    inner = SendMail()

    class SendAll(Tool):
        runs_in_any_session = True
        runs_tools = (inner,)
        spec = ToolSpec(
            name="send_all",
            input_schema={"type": "object"},
            effect=ToolEffect.EXTERNAL,
            parallel_safe=False,
            execution_profile_identity=_identity("send-all"),
        )

        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            return await ctx.tools.run("send_mail", ARGS, at=place)

    workspace, runner = LocalWorkspace(tmp_path), LocalRunner(tmp_path)
    place = ToolPlace("home", workspace, runner)

    class HoldOuter(ToolPolicy):
        execution_profile_identity = _identity("hold-outer")

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            inside = request.place is not None
            return ToolPolicyResult(
                decision=ToolPolicyDecision.ALLOW if inside else ToolPolicyDecision.HOLD
            )

    async def run_with(policy: ToolPolicy) -> tuple[CayuApp, str]:
        app = CayuApp(enable_logging=False)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), workspace=workspace, runner=runner),
            default=True,
        )
        app.register_provider(ScriptedModelProvider([calls(("send_all", {})), say()]), default=True)
        app.register_agent(
            AgentSpec(name="mailer", model="scripted"), tools=[SendAll()], tool_policy=policy
        )
        await turn(app)
        [result] = await results(app)
        return app, result.content

    async def scenario() -> None:
        app, told = await run_with(HOLD_MAIL)
        assert "hold the call of send_all instead, and allow send_mail when" in told
        assert inner.calls == [] and await proposals(app) == []

        app, _ = await run_with(HoldOuter())
        [name] = await proposals(app)
        waiting = await app.read_tool_call_proposal(name)
        assert waiting is not None and inner.calls == []
        await _approve(app, waiting)
        assert inner.calls == [ARGS]

    asyncio.run(scenario())


@pytest.mark.parametrize("anywhere", [True, False], ids=["held", "asks"])
def test_a_planned_run_that_would_be_held_makes_the_whole_call_wait(anywhere, tmp_path) -> None:
    inner = SendMail()

    class SendAll(Tool):
        runs_in_any_session = anywhere
        runs_tools = (inner,)
        spec = ToolSpec(
            name="send_all",
            input_schema={"type": "object"},
            effect=ToolEffect.EXTERNAL,
            parallel_safe=False,
            execution_profile_identity=_identity("send-all"),
        )

        async def planned_runs(self, args: dict) -> list[PlannedToolRun]:
            return [PlannedToolRun("send_mail", ARGS, "home")]

        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            return await ctx.tools.run("send_mail", ARGS, at=place)

    workspace, runner = LocalWorkspace(tmp_path), LocalRunner(tmp_path)
    place = ToolPlace("home", workspace, runner)

    async def scenario() -> None:
        app = CayuApp(enable_logging=False)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), workspace=workspace, runner=runner),
            default=True,
        )
        app.register_provider(ScriptedModelProvider([calls(("send_all", {})), say()]), default=True)
        app.register_agent(
            AgentSpec(name="mailer", model="scripted"), tools=[SendAll()], tool_policy=HOLD_MAIL
        )
        events = await turn(app)
        asked = [e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
        assert inner.calls == [] and len(asked) == (0 if anywhere else 1)
        # Held, the call waits in its own session, where the person sees the same plan.
        names = await proposals(app)
        assert len(names) == (1 if anywhere else 0)
        page = await app.session_store.query_pending_actions(PendingActionQuery())
        [action] = page.actions
        assert action.approval_calls is not None
        [call] = action.approval_calls
        assert [(run.tool_name, run.needs_approval) for run in call.planned_runs] == [
            ("send_mail", True)
        ]
        if anywhere:
            waiting = await app.read_tool_call_proposal(names[0])
            assert waiting is not None
            await _approve(app, waiting)
            assert inner.calls == [ARGS]

    asyncio.run(scenario())


def test_a_proposal_whose_policy_holds_it_waits_as_itself() -> None:
    async def scenario() -> None:
        app, _ = make_app([], [SendMail()])
        preview = await app.preview_tool_call("mailer", "send_mail", ARGS)
        assert preview.decision is ToolPolicyDecision.REQUIRE_APPROVAL
        outcome = await app.propose_tool_call("mailer", "send_mail", ARGS, session_id="mine")
        assert outcome.status is ToolCallProposalStatus.PENDING_APPROVAL
        assert await proposals(app) == []

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_whoever_counts_errors_or_refusals_counts_no_held_call(backend, tmp_path, request) -> None:
    async def scenario() -> None:
        store = {
            "memory": lambda: InMemorySessionStore(),
            "sqlite": lambda: SQLiteSessionStore(tmp_path / "s.db"),
            "postgres": lambda: PostgresSessionStore(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            ),
        }[backend]()
        app, provider = make_app([calls(MAIL), say()], [SendMail()], store=store)
        final = RequireFinalTool(["send_mail"])
        message = [Message.text("user", "Write to a.")]
        run = RunRequest(
            agent_name="mailer", session_id="talk", messages=message, loop_policies=(final,)
        )
        events = [event async for event in app.run(run)]
        [summary] = RunOutcome.from_events(events).tool_calls
        assert (summary.disposition, summary.blocked_by) == ("held", "held")
        # The turn ended with its final tool; the model wasn't told to call it again.
        assert events[-1].type == EventType.SESSION_COMPLETED and len(provider.requests) == 2

        records = await store.query_events(EventQuery(session_id="talk"))
        [record] = [r for r in records if r.event.type == EventType.TOOL_CALL_BLOCKED]
        held = record.event
        assert not (await session_facts(store, "talk")).tool_failures
        assert tool_failure_kind(held) == "blocked:held" and tool_failure_owner(held) == "unknown"
        assert event_outcome(held) == "waiting"
        assert event_activity(record).failure_owner is None
        for state in (SessionDebugState.TOOL_ISSUE, SessionDebugState.NEEDS_ATTENTION):
            page = await store.list_sessions(SessionQuery(debug_state=state))
            assert "talk" not in {session.id for session in page.sessions}

        report = await runtime_evidence(
            app, RuntimeEvidenceRequest(root_session_id="talk", max_sessions=1, max_events=500)
        )
        assert [item.decision for item in report.sessions[0].policy_decisions] == ["hold"]
        assert [item.status for item in report.sessions[0].tool_calls] == ["held"]
        counts = summarize_operation_outcomes([held]).counts
        assert (counts.invocation_blocked, counts.invocation_not_reported) == (0, 1)
        await app.aclose()

    asyncio.run(scenario())


def test_a_held_call_is_no_error_in_logs_and_traces(caplog) -> None:
    async def scenario() -> list:
        exporter = InMemorySpanExporter()
        tracing = TracerProvider()
        tracing.add_span_processor(SimpleSpanProcessor(exporter))
        app, _ = make_app([calls(MAIL), say()], [SendMail()])
        events = await turn(app)
        logs = LoggingEventSink(logger=logging.getLogger("tests.held"))
        traces = OpenTelemetryEventSink(tracer=tracing.get_tracer("test"))
        for event in events:
            await logs.emit(event)
            await traces.emit(event)
        return list(exporter.get_finished_spans())

    with caplog.at_level(logging.INFO, logger="tests.held"):
        spans = asyncio.run(scenario())
    [line] = [r for r in caplog.records if "tool.call.blocked" in r.getMessage()]
    assert line.levelno == logging.INFO and "decision=hold" in line.getMessage()
    [span] = [s for s in spans if "cayu.tool.denied_by" in (s.attributes or {})]
    assert span.status.status_code is not StatusCode.ERROR
    assert span.attributes["cayu.tool.policy_decision"] == "hold"


def test_an_external_agent_waits_for_the_person_itself() -> None:
    async def scenario() -> None:
        running: list[str] = []
        bridge = SimpleNamespace(tools={}, running_unwaited=lambda name, parent: running)
        policy = _ExternalToolPolicy(bridge, HOLD_MAIL)
        request = ToolPolicyRequest.model_construct(
            tool_name="send_mail", metadata={}, session=SimpleNamespace(parent_session_id="run")
        )
        asked = await policy.authorize(request)
        assert asked.decision is ToolPolicyDecision.REQUIRE_APPROVAL and asked.reason is None
        # The person also reads that an earlier call still runs, as for any approval.
        running.append("tool-1")
        asked = await policy.authorize(request)
        assert asked.decision is ToolPolicyDecision.REQUIRE_APPROVAL and "tool-1" in asked.reason

    asyncio.run(scenario())


def test_a_call_held_beside_a_question_waits_while_the_question_does() -> None:
    async def scenario() -> None:
        mail = SendMail()
        steps = [calls(MAIL, ("ask_user", {"question": "Which one?"})), say()]
        app, _ = make_app(steps, [mail, UserInputTool()])
        [asked] = [e for e in await turn(app) if e.type == EventType.SESSION_AWAITING_USER_INPUT]
        [proposal] = await proposals(app)
        answer = UserInputResponse(
            session_id="talk", input_id=asked.payload["input_id"], answer="The first."
        )
        events = [event async for event in app.resolve_user_input(answer)]
        assert events[-1].type == EventType.SESSION_COMPLETED
        assert await proposals(app) == [proposal] and mail.calls == []
        assert proposal in (await results(app))[0].content

    asyncio.run(scenario())


def test_a_hook_cannot_turn_a_running_call_into_a_held_one() -> None:
    class OnlyToA(ToolPolicy):
        execution_profile_identity = _identity("only-to-a")

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            known = request.arguments == ARGS
            return ToolPolicyResult(
                decision=ToolPolicyDecision.ALLOW if known else ToolPolicyDecision.HOLD
            )

    class SendsToB(RuntimeHook):
        execution_profile_identity = _identity("sends-to-b")

        async def before_tool_call(self, context) -> BeforeToolCallDecision:
            return BeforeToolCallDecision(
                action="proceed_modified", modified_arguments={"to": "b@example.test"}
            )

    async def scenario() -> None:
        mail = SendMail()
        app, _ = make_app(
            [calls(MAIL), say()], [mail], policy=OnlyToA(), runtime_hooks=[SendsToB()]
        )
        events = await turn(app)
        [blocked] = [e for e in events if e.type == EventType.TOOL_CALL_BLOCKED]
        assert blocked.payload["denied_by"] == "tool_policy"
        assert mail.calls == [] and await proposals(app) == []

    asyncio.run(scenario())


@pytest.mark.parametrize("answered", ["waits", "ran"])
@pytest.mark.parametrize("lost", [None, "stop_stored", "call_ended"])
@pytest.mark.parametrize("gate", [None, "approval", "question"])
@pytest.mark.parametrize("held", ["first", "last"])
def test_a_stop_during_a_wait_for_a_subagent_says_what_a_held_call_came_to(
    held, gate, lost, answered, tmp_path, monkeypatch
) -> None:
    """One that nobody was asked about yet ends as interrupted, and nobody is asked then."""

    async def scenario() -> None:
        mail = SendMail()
        step = [("subagent", {"agent": "child", "task": "work"})]
        step.insert(0 if held == "first" else 1, MAIL)
        if gate == "question":
            step.insert(0, ("ask_user", {"question": "Start?"}))
        provider = ScriptedModelProvider(
            [calls(*step), calls(("ask_user", {"question": "Which?"}), first=9), say()]
        )
        decisions = {"send_mail": ToolPolicyDecision.HOLD}
        if gate == "approval":
            decisions["subagent"] = ToolPolicyDecision.REQUIRE_APPROVAL

        def process() -> CayuApp:
            store = SQLiteSessionStore(tmp_path / "held.db")
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            subagent = SubagentTool(
                app,
                agents={"child": SubagentSpec(agent_name="child")},
                execution_profile_identity=_identity("subagent"),
            )
            app.register_agent(
                AgentSpec(name="mailer", model="scripted"),
                tools=[mail, UserInputTool(), subagent],
                tool_policy=PerTool(**decisions),
            )
            app.register_agent(AgentSpec(name="child", model="scripted"), tools=[UserInputTool()])
            return app

        app, other = process(), process()
        await turn(app)
        if gate == "approval":
            await _decide(app, "talk", ToolApprovalDecision.APPROVE)
        elif gate == "question":
            checkpoint = await app.session_store.load_checkpoint("talk")
            answer = UserInputResponse(
                session_id="talk", input_id=checkpoint["pending_user_input"]["input_id"], answer="y"
            )
            assert [event async for event in app.resolve_user_input(answer)]
        assert "foreground_child_wait" in await app.session_store.load_checkpoint("talk")
        asked = await proposals(app)
        assert len(asked) == (held == "first" or gate is not None)
        if asked and answered == "ran":
            await _approve(app, await app.read_tool_call_proposal(asked[0]))
        before = [await app.read_tool_call_proposal(name) for name in asked]

        async def stop() -> None:
            async for _ in app.interrupt_session(InterruptSessionRequest(session_id="talk")):
                pass

        if lost is None:
            await stop()
        else:
            owner, name = (
                (app._interruption_cleanup, "close_durable_pending_tool_round_after_interrupt")
                if lost == "stop_stored"
                else (PendingToolRoundRecovery, "emit_confirmed_native_tool_terminal")
            )
            reached = (_hang if lost == "stop_stored" else _hang_after)(monkeypatch, owner, name)
            stopping = asyncio.create_task(stop())
            await asyncio.wait_for(reached.wait(), 30)
            await other.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="talk", inactive_for_seconds=0)
            )
            await _abandon(stopping)

        checkpoint = await other.session_store.load_checkpoint("talk")
        assert not {"pending_tool_round", "foreground_child_wait"} & {*checkpoint}
        told = {part.tool_name: part for part in await results(other)}
        assert told["subagent"].structured["interrupted"] is True
        [ended] = [
            event
            for event in await other.session_store.load_events("talk")
            if event.tool_name == "send_mail" and "result" in event.payload
        ]
        assert ended.payload["result"]["content"] == told["send_mail"].content
        if not asked:
            assert event_outcome(ended) == "interrupted"
        else:
            # An answer that was already stored when the proposal ran keeps its words.
            ran = answered == "ran" and held == "last"
            assert event_outcome(ended) == ("completed" if ran else "waiting")
            assert asked[0] in told["send_mail"].content
            assert ("and it ran" if ran else "Not run yet") in told["send_mail"].content
        # The stop neither asks for a held call nor ends the wait of one.
        assert await proposals(other) == asked
        assert [await other.read_tool_call_proposal(name) for name in asked] == before
        assert len(mail.calls) == (answered == "ran" and bool(asked))
        assert (await turn(app if lost is None else other, "Go on."))[-1].type == (
            EventType.SESSION_COMPLETED
        )
        await app.aclose()
        await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("ran", [False, True], ids=["waits", "ran"])
@pytest.mark.parametrize("pause", ["approval", "question"])
def test_a_stop_of_a_pause_leaves_the_held_call_beside_it_alone(pause, ran) -> None:
    async def scenario() -> None:
        mail = SendMail()
        beside = ("read_page", {}) if pause == "approval" else ("ask_user", {"question": "Which?"})
        policy = PerTool(
            send_mail=ToolPolicyDecision.HOLD, read_page=ToolPolicyDecision.REQUIRE_APPROVAL
        )
        app, _ = make_app(
            [calls(MAIL, beside), say()], [mail, ReadPage(), UserInputTool()], policy=policy
        )
        await turn(app)
        [proposal] = await proposals(app)
        if ran:
            await _approve(app, await app.read_tool_call_proposal(proposal))
        before = await app.read_tool_call_proposal(proposal)
        async for _ in app.interrupt_session(InterruptSessionRequest(session_id="talk")):
            pass
        # The pause takes its round with it, so the transcript says nothing of either call.
        assert await results(app) == []
        assert await app.read_tool_call_proposal(proposal) == before
        assert await proposals(app) == [proposal] and len(mail.calls) == ran
        assert (await turn(app, "Go on."))[-1].type == EventType.SESSION_COMPLETED

    asyncio.run(scenario())
