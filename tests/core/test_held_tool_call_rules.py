"""What a held call keeps: its strength, its conversation's authority, and its state as it is now."""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from tests.connector_broker_support import served
from tests.core.test_held_tool_call_proposals import ARGS, SendMail, _approve, _identity
from tests.core.test_held_tool_calls import (
    MAIL,
    PerTool,
    _decide,
    calls,
    make_app,
    proposals,
    results,
    say,
    turn,
)
from tests.runtime.authorization_grant_support import GatedPolicy, Harness, _command_turn

from cayu import AgentSpec, CayuApp, Message
from cayu._event_outcomes import event_outcome
from cayu.approvals import (
    TOOL_APPROVAL_GATE_METADATA_KEY,
    TOOL_AUTHORIZATION_GRANT_OFFER_METADATA_KEY,
    TOOL_MANDATORY_APPROVAL_METADATA_KEY,
    InMemoryToolAuthorizationGrantStore,
    InMemoryToolCallPreauthorizationStore,
    PreauthorizedToolCallPolicy,
    ToolApprovalDecision,
    ToolAuthorizationGrantControl,
    ToolAuthorizationGrantPolicy,
    ToolAuthorizationGrantRequest,
    ToolAuthorizationGrantScopeKind,
    ToolCallProposalStatus,
)
from cayu.budgets import BudgetLimit
from cayu.connections._asker import forwarded_identity
from cayu.connections._tools import ConnectorPackageTool
from cayu.connectors.email.toolkit import _EmailTool
from cayu.connectors.github.toolkit import _GitHubTool
from cayu.connectors.slack.toolkit import _SlackTool
from cayu.connectors.snowflake.toolkit import _SnowflakeTool
from cayu.environments import Environment, EnvironmentSpec
from cayu.events import Event, EventType
from cayu.external_agents.tools import _ExternalToolPolicy
from cayu.observability.hooks import BeforeToolCallDecision, RuntimeHook
from cayu.runtime.loop_policies import RequireFinalTool
from cayu.sessions import RunRequest
from cayu.sessions._pending_approval_reader import pending_approval_from_checkpoint
from cayu.sessions._tool_call_proposal_record import HeldToolCall
from cayu.sessions.invocation import (
    InvocationOrigin,
    InvocationOriginClaim,
    InvocationOriginTrust,
    SessionExecutionSource,
)
from cayu.sessions.requests import run_request_with_runtime_invocation
from cayu.tools import ApprovalFloorToolPolicy, GuardedToolPolicy, ToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolResult
from cayu.tools.files import ReadFileTool
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult
from cayu.tools.policy_router import ToolPolicyRouter
from cayu.tools.shared_artifacts import PublishWorkspaceArtifactTool
from cayu.tools.user_input import UserInputTool
from cayu.workspaces.local import LocalWorkspace

ALLOW, HOLD = ToolPolicyDecision.ALLOW, ToolPolicyDecision.HOLD
ASK, DENY = ToolPolicyDecision.REQUIRE_APPROVAL, ToolPolicyDecision.DENY
OWNER = InvocationOrigin(
    trust=InvocationOriginTrust.SERVER_VERIFIED, subject="ana", tenant="example"
)


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 10, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


class Answers(ToolPolicy):
    """Gives its results in turn, and the last one from then on."""

    execution_profile_identity = _identity("answers")

    def __init__(self, *results: ToolPolicyResult) -> None:
        self.results = list(results)

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


class SendTwo(SendMail):
    def _policy_argument_sets(self, arguments: dict) -> tuple[dict, ...]:
        return ({"to": "a"}, {"to": "b"})


def _blocked(events: list[Event]) -> dict:
    [event] = [e for e in events if e.type == EventType.TOOL_CALL_BLOCKED]
    return event.payload


def _asked(events: list[Event]) -> bool:
    return any(e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED for e in events)


async def _pending(app: CayuApp, session_id: str) -> dict:
    return (await app.session_store.load_checkpoint(session_id))["pending_tool_approval"]


# A hold is as strong as requiring an approval


@pytest.mark.parametrize("decision", [ALLOW, HOLD, ASK, DENY])
@pytest.mark.parametrize("mandatory", [False, True], ids=["ordinary", "mandatory"])
def test_no_reader_of_a_decision_makes_a_hold_weaker_than_an_approval(decision, mandatory) -> None:
    metadata = {TOOL_MANDATORY_APPROVAL_METADATA_KEY: True} if mandatory else {}
    then = Answers(ToolPolicyResult(decision=decision, metadata=metadata))
    grants = {
        "policy_id": "p",
        "store": InMemoryToolAuthorizationGrantStore(),
        "grantable": {"send_mail": "tool_call"},
    }
    control = [ToolAuthorizationGrantControl(tool_name="send_mail")]
    readers = {
        "floor": ApprovalFloorToolPolicy({"send_mail": "Ask."}, then),
        "router": ToolPolicyRouter({"send_mail": then}, default=then),
        "guarded": GuardedToolPolicy(guards=(), then=then),
        "external agent": _ExternalToolPolicy(
            SimpleNamespace(tools={}, running_unwaited=lambda name, parent: []), then
        ),
        "grants": ToolAuthorizationGrantPolicy(**grants, then=then),
        "control": ToolAuthorizationGrantPolicy(**grants, then=then, mandatory_controls=control),
        "preauthorized": PreauthorizedToolCallPolicy(
            store=InMemoryToolCallPreauthorizationStore(), tools=["send_mail"], then=then
        ),
    }
    # Any other reader leaves the decision as it is.
    changed = {
        ("floor", ALLOW): ASK,
        ("control", ALLOW): ASK,
        ("external agent", HOLD): ASK,
    }

    async def scenario() -> None:
        app, _ = make_app([say()], [SendMail()])
        await turn(app)
        session = await app.session_store.load("talk")
        assert session is not None
        request = ToolPolicyRequest(
            session=session,
            agent=AgentSpec(name="mailer", model="scripted"),
            tool_name="send_mail",
            tool_call_id="call_1",
            arguments=ARGS,
        )
        read = {name: await policy.authorize(request) for name, policy in readers.items()}
        assert {name: result.decision for name, result in read.items()} == {
            name: changed.get((name, decision), decision) for name in readers
        }
        # What says that no grant may answer it is there for the next policy out.
        offer = read["control"].metadata.get(TOOL_AUTHORIZATION_GRANT_OFFER_METADATA_KEY)
        assert (offer is not None and offer["grantable"] is False) == (decision is not DENY)

    asyncio.run(scenario())


@pytest.mark.parametrize("marked", ["by the policy", "by a control"])
def test_a_grant_never_answers_a_mandatory_hold(marked, tmp_path) -> None:
    class Then(GatedPolicy):
        decision, mark = ASK, {}

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            return ToolPolicyResult(
                decision=self.decision,
                metadata={TOOL_APPROVAL_GATE_METADATA_KEY: self.gate, **self.mark},
            )

    async def scenario() -> None:
        then = Then()
        harness = Harness(tmp_path, turns=_command_turn("call_1", ["make", "test"]), then=then)
        await harness.run("s1")
        await harness.remember(
            "s1", ToolAuthorizationGrantRequest(scope=ToolAuthorizationGrantScopeKind.SESSION)
        )
        session = await harness.sessions.load("s1")
        assert session is not None
        request = ToolPolicyRequest(
            session=session,
            agent=AgentSpec(name="assistant", model="fake-model"),
            tool_name="exec_command",
            tool_call_id="call_2",
            tool_round_id="round_2",
            arguments={"argv": ["make", "test"]},
            environment_name="local",
            workspace_id="ws-1",
            workspace_id_explicit=True,
        )
        then.decision = HOLD
        # The grant answers an ordinary hold, as it answers an ordinary approval.
        assert (await harness.policy.authorize(request)).decision is ALLOW
        policy = harness.policy
        if marked == "by the policy":
            then.mark = {TOOL_MANDATORY_APPROVAL_METADATA_KEY: True}
        else:
            policy = ToolAuthorizationGrantPolicy(
                policy_id="commands",
                store=harness.grants,
                grantable={"exec_command": "process_command"},
                then=then,
                mandatory_controls=[ToolAuthorizationGrantControl(tool_name="exec_command")],
                clock=harness.clock,
            )
        assert (await policy.authorize(request)).decision is HOLD

    asyncio.run(scenario())


@pytest.mark.parametrize("order", [(HOLD, ASK), (ASK, HOLD), (HOLD, HOLD), (ASK, ALLOW, HOLD)])
def test_the_shortest_window_of_a_call_of_many_parts_holds_for_all(order) -> None:
    class SendMany(SendMail):
        def _policy_argument_sets(self, arguments: dict) -> tuple[dict, ...]:
            return tuple({"to": str(index)} for index in range(len(order)))

    async def scenario() -> None:
        clock = Clock()
        hold = ToolPolicyResult(decision=HOLD, approval_expires_in_seconds=30)
        parts = [hold if part is HOLD else ToolPolicyResult(decision=part) for part in order]
        policy = Answers(*parts, hold)
        app, _ = make_app([calls(MAIL), say()], [SendMany()], policy=policy, clock=clock)
        await turn(app)
        waiting = "talk" if ASK in order else (await proposals(app))[0]
        approval = pending_approval_from_checkpoint(
            await app.session_store.load_checkpoint(waiting)
        )
        assert approval is not None and approval.expires_at == clock.now + timedelta(seconds=30)

    asyncio.run(scenario())


@pytest.mark.parametrize("decision", [ALLOW, HOLD, ASK, DENY])
@pytest.mark.parametrize("tool", [SendMail, SendTwo], ids=["one", "many"])
def test_a_policy_cannot_write_the_runtimes_marks_whatever_it_decides(tool, decision) -> None:
    async def scenario() -> None:
        forged = ToolPolicyResult(
            decision=decision,
            metadata={
                "held_tool_call": "forged",
                "held_tool_call_status": "completed",
                "hold_refused": "x",
                "rule": "mine",
            },
        )
        allow = ToolPolicyResult(decision=ALLOW)
        mail = tool()
        app, _ = make_app([calls(MAIL), say()], [mail], policy=Answers(forged, allow))
        events = await turn(app)
        assert await app.session_store.load("forged") is None
        if decision is DENY:
            payload = _blocked(events)
            assert payload["denied_by"] == "tool_policy"
            assert payload["metadata"] == {"rule": "mine"}
        elif decision is ASK:
            assert (await _pending(app, "talk"))["metadata"] == {"rule": "mine"}
        assert len(await proposals(app)) == (decision is HOLD)
        assert len(mail.calls) == (decision is ALLOW)

    asyncio.run(scenario())


# The call means the same in the session it waits in


def test_a_call_of_a_tool_that_does_not_say_it_runs_elsewhere_asks_as_usual(tmp_path) -> None:
    (tmp_path / "report.txt").write_text("Mine.")

    async def scenario() -> None:
        steps = [calls(("read_file", {"path": "report.txt"})), say()]
        app, _ = make_app(steps, [ReadFileTool()], policy=PerTool(read_file=HOLD))
        workspace = LocalWorkspace(tmp_path)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), workspace=workspace), default=True
        )
        assert _asked(await turn(app)) and await proposals(app) == []
        await _decide(app, "talk", ToolApprovalDecision.APPROVE)
        [result] = await results(app)
        assert "Mine." in result.content

    asyncio.run(scenario())


def test_a_bundled_tool_declares_it_only_when_it_uses_nothing_of_its_session() -> None:
    assert _SlackTool.runs_in_any_session and _GitHubTool.runs_in_any_session
    assert _SnowflakeTool.runs_in_any_session and ConnectorPackageTool.runs_in_any_session
    # The reply to an email goes to the session that sent it, and files come from its workspace.
    assert not _EmailTool.runs_in_any_session
    assert not ReadFileTool.runs_in_any_session
    assert not PublishWorkspaceArtifactTool.runs_in_any_session


def test_a_call_a_store_cannot_number_asks_as_usual(monkeypatch) -> None:
    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say()], [SendMail()])

        async def unsupported(prefix: str, **_bounds) -> None:
            raise NotImplementedError

        monkeypatch.setattr(app.session_store, "load_last_numbered_session", unsupported)
        assert _asked(await turn(app))
        assert await proposals(app) == []

    asyncio.run(scenario())


class Asks(SendMail):
    """Records who the call would be made for."""

    def __init__(self) -> None:
        super().__init__()
        self.asked_by: list[str | None] = []

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.asked_by.append(forwarded_identity())
        return await super().run(ctx, args)


def _verified(**fields) -> RunRequest:
    request = RunRequest(
        agent_name="mailer",
        session_id="talk",
        messages=[Message.text("user", "Write to a.")],
        **fields,
    )
    return run_request_with_runtime_invocation(
        request, source=SessionExecutionSource.HTTP_RUN, verified_origin=OWNER
    )


@pytest.mark.parametrize(("approver", "asked_by"), [("ana", "the-token"), ("ben", None)])
def test_an_approved_call_is_made_for_the_verified_owner_only(approver, asked_by) -> None:
    async def scenario() -> None:
        tool = Asks()
        app, _ = make_app([calls(MAIL), say()], [tool])
        async for _event in app.run(_verified()):
            pass
        [name] = await proposals(app)
        proposal = await app.session_store.load(name)
        assert proposal is not None and proposal.invocation.origin == OWNER
        waiting = await app.read_tool_call_proposal(name)
        await served(
            "the-token", lambda: _approve(app, waiting), subject=approver, tenant="example"
        )
        assert tool.asked_by == [asked_by]

    asyncio.run(scenario())


def test_what_a_host_claims_stays_a_claim() -> None:
    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say()], [SendMail()])
        request = RunRequest(
            agent_name="mailer",
            session_id="talk",
            messages=[Message.text("user", "Write to a.")],
            invocation_origin=InvocationOriginClaim(subject="ana", tenant="example"),
        )
        async for _event in app.run(request):
            pass
        [name] = await proposals(app)
        proposal = await app.session_store.load(name)
        assert proposal is not None
        assert proposal.invocation.origin.trust is InvocationOriginTrust.HOST_ASSERTED

    asyncio.run(scenario())


def test_an_sdk_caller_cannot_claim_a_verified_origin() -> None:
    async def scenario() -> None:
        app, _ = make_app([], [SendMail()])

        async def propose(session_id: str, **fields):
            return await app.propose_tool_call(
                "mailer", "send_mail", ARGS, session_id=session_id, **fields
            )

        with pytest.raises(TypeError, match="only the runtime"):
            HeldToolCall(_origin=OWNER)
        with pytest.raises(TypeError, match="only the runtime"):
            HeldToolCall(_origin=(object(), OWNER))
        with pytest.raises(TypeError):
            await propose("held", _held=OWNER)
        with pytest.raises(ValueError):
            await propose("origin", invocation_origin=OWNER)
        for name in ("_verified_invocation_origin", "verified_origin"):
            with pytest.raises(ValueError):
                await propose("field", **{name: OWNER})
        await propose("plain", _held=HeldToolCall())
        plain = await app.session_store.load("plain")
        assert plain is not None
        assert plain.invocation.origin.trust is InvocationOriginTrust.UNATTRIBUTED

    asyncio.run(scenario())


def test_what_the_call_spends_counts_against_the_conversations_budget() -> None:
    async def scenario() -> None:
        app, _ = make_app([calls(MAIL), say()], [SendMail()])
        limits = (
            BudgetLimit.usd("5", scope="causal", key="shared", allow_unpriced=True),
            BudgetLimit.usd("5", allow_unpriced=True),
        )
        async for _event in app.run(_verified(causal_budget_id="shared", budget_limits=limits)):
            pass
        [name] = await proposals(app)
        proposal = await app.session_store.load(name)
        assert proposal is not None and proposal.causal_budget_id == "shared"
        [limit] = (await _pending(app, name))["budget_limits"]
        assert (limit["scope"], limit["key"]) == ("causal", "shared")
        await _approve(app, await app.read_tool_call_proposal(name))
        done = await app.read_tool_call_proposal(name)
        assert done is not None and done.status is ToolCallProposalStatus.COMPLETED

    asyncio.run(scenario())


# What is said of a held call is what is so now


def test_the_same_call_asks_again_after_the_window_of_the_first_closed() -> None:
    async def scenario() -> None:
        clock = Clock()
        window = Answers(ToolPolicyResult(decision=HOLD, approval_expires_in_seconds=60))
        steps = [calls(MAIL), say(), calls(MAIL), say(), calls(MAIL), say()]
        app, _ = make_app(steps, [SendMail()], policy=window, clock=clock)
        await turn(app)
        [first] = await proposals(app)
        clock.now += timedelta(seconds=59)
        await turn(app)
        assert await proposals(app) == [first]
        clock.now += timedelta(minutes=5)
        await turn(app)
        [*_, last] = await results(app)
        assert len(await proposals(app)) == 2
        assert first not in last.content and "waits" in last.content

    asyncio.run(scenario())


class Pay(SendMail):
    spec = SendMail.spec.model_copy(update={"name": "pay"})


async def _beside_an_approval(app: CayuApp, answer) -> list[Event]:
    """Hold a call beside an approval, ``answer`` it, and then let the conversation go on."""

    assert (await turn(app))[-1].type == EventType.SESSION_INTERRUPTED
    [name] = await proposals(app)
    await answer(name)
    return await _decide(app, "talk", ToolApprovalDecision.DENY)


@pytest.mark.parametrize(
    ("became", "denied_by", "outcome", "says"),
    [
        ("waiting", "held", "waiting", "waits"),
        ("completed", "held", "completed", "it ran"),
        ("denied", "tool_policy", "blocked", "denied"),
        ("expired", "tool_policy", "blocked", "in time"),
        ("closed", "tool_policy", "blocked", "closed"),
        ("failed", "tool_policy", "blocked", "did not succeed"),
        # It started and broke off, so a person has to say whether it had its effect.
        ("unknown", "held", "waiting", "isn't recorded"),
    ],
)
def test_a_continuation_says_what_became_of_the_held_call(became, denied_by, outcome, says) -> None:
    class Fails(SendMail):
        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            if became == "failed":
                return ToolResult(content="No route.", is_error=True)
            if became == "unknown":
                raise RuntimeError("Broke off.")
            return await super().run(ctx, args)

    async def scenario() -> None:
        clock = Clock()

        class Both(PerTool):
            async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
                decided = await super().authorize(request)
                if decided.decision is HOLD:
                    decided.approval_expires_in_seconds = 60
                return decided

        steps = [calls(MAIL, ("pay", {})), say()]
        policy = Both(send_mail=HOLD, pay=ASK)
        app, _ = make_app(steps, [Fails(), Pay()], policy=policy, clock=clock)

        async def answer(name: str) -> None:
            if became in {"completed", "failed", "unknown"}:
                await _approve(app, await app.read_tool_call_proposal(name))
            elif became == "denied":
                await _decide(app, name, ToolApprovalDecision.DENY)
            elif became == "expired":
                clock.now += timedelta(minutes=5)
            elif became == "closed":
                await app.close_session(name, reason="Not needed.")

        events = await _beside_an_approval(app, answer)
        [held] = [
            e for e in events if e.type == EventType.TOOL_CALL_BLOCKED and e.tool_name != "pay"
        ]
        assert held.payload["denied_by"] == denied_by
        assert event_outcome(held) == outcome
        # The ID is there whatever became of the call.
        assert held.payload["metadata"]["held_tool_call"] == (await proposals(app))[0]
        [mail, _paid] = await results(app)
        assert mail.is_error and says in mail.content
        # Only a call that waits, or ran, ends a turn that has to end with it.
        final = RequireFinalTool(["send_mail"])
        decision = await final.before_stop(
            _stopping(await app.session_store.load_transcript("talk"))
        )
        assert (decision.action == "complete") == (denied_by == "held")

    asyncio.run(scenario())


CHANGED = {"to": "team@example.test"}


@pytest.mark.parametrize(
    ("became", "used", "says"),
    [
        ("completed", "the call used their arguments", "it ran"),
        ("failed", "If it ran", "did not succeed"),
        ("unknown", "If it ran", "isn't recorded"),
        ("closed", "If it ran", "isn't known"),
        ("refused", "didn't run with theirs or with yours", "refused before it ran"),
    ],
)
def test_the_conversation_learns_that_a_person_changed_the_call(became, used, says) -> None:
    class Runs(SendMail):
        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            self.calls.append(args)
            if became in {"unknown", "closed"}:
                raise RuntimeError("Broke off.")
            return ToolResult(content="Sent.", is_error=became == "failed")

    class NotToTheTeam(RuntimeHook):
        execution_profile_identity = _identity("not-to-the-team")

        async def before_tool_call(self, context) -> BeforeToolCallDecision:
            return BeforeToolCallDecision(action="block", block_reason="Not to the team.")

    async def scenario() -> None:
        tool, hooks = Runs(), [NotToTheTeam()] if became == "refused" else []
        steps = [calls(MAIL, ("pay", {})), say(), calls(("send_mail", CHANGED)), say()]
        policy = PerTool(send_mail=HOLD, pay=ASK)
        app, _ = make_app(steps, [tool, Pay()], policy=policy, runtime_hooks=hooks)

        async def answer(name: str) -> None:
            await _approve(app, await app.read_tool_call_proposal(name), CHANGED)
            if became == "closed":
                await app.close_session(name, reason="Not needed.")

        await _beside_an_approval(app, answer)
        [mail, _paid] = await results(app)
        assert mail.content.startswith("A person changed this call's arguments")
        assert used in mail.content and says in mail.content and "team@" not in mail.content
        assert tool.calls == ([] if became == "refused" else [CHANGED])
        if became == "refused":
            return
        # The changed call, made by the model itself, is one that nobody was asked about.
        first = await proposals(app)
        await turn(app, "Write to the team.")
        [second] = [name for name in await proposals(app) if name not in first]
        waiting = await app.read_tool_call_proposal(second)
        assert waiting is not None and waiting.status is ToolCallProposalStatus.PENDING_APPROVAL
        assert "waits" in (await results(app))[-1].content and tool.calls == [CHANGED]

    asyncio.run(scenario())


def _stopping(messages: list[Message]):
    return SimpleNamespace(
        _messages=messages,
        _withheld_tool_names=frozenset(),
        continuation_message_indices=frozenset(),
    )


@pytest.mark.parametrize(
    ("beside", "closes_at"),
    [
        (("pay", {}), EventType.TOOL_CALL_APPROVAL_REQUESTED),
        (("ask_user", {"question": "Which?"}), EventType.SESSION_AWAITING_USER_INPUT),
    ],
    ids=["approval", "question"],
)
def test_a_reader_that_leaves_at_the_pause_leaves_the_held_call_waiting(beside, closes_at) -> None:
    async def scenario() -> None:
        policy = PerTool(send_mail=HOLD, pay=ASK)
        tools: list[Tool] = [SendMail(), Pay(), UserInputTool()]
        app, _ = make_app([calls(MAIL, beside), say()], tools, policy=policy)
        request = RunRequest(
            agent_name="mailer", session_id="talk", messages=[Message.text("user", "Go.")]
        )
        async with aclosing(app.run(request)) as stream:
            async for event in stream:
                if event.type == closes_at:
                    break
        [name] = await proposals(app)
        waiting = await app.read_tool_call_proposal(name)
        assert waiting is not None and waiting.status is ToolCallProposalStatus.PENDING_APPROVAL

    asyncio.run(scenario())
