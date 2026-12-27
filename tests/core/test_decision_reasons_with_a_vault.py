"""What a person writes with a decision is kept when the environment has a vault."""

from __future__ import annotations

import asyncio

import pytest

from cayu import CayuApp
from cayu.agents import AgentSpec
from cayu.approvals import DenialMemory
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.business import (
    BUSINESS_APPROVAL_RESOLUTION_METADATA_KEY,
    BusinessApprovalOutcome,
    BusinessApprovalRouting,
    TieredApprovalPolicy,
    resolve_business_approval,
)
from cayu.approvals.tools import (
    PendingToolApprovalEventView,
    ToolApprovalDecision,
    ToolApprovalRequest,
)
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._approval_support import public_resolution_audit_fields
from cayu.sessions import RunRequest
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage import InMemoryKnowledgeStore
from cayu.tools import AlwaysRequireApprovalToolPolicy, Tool, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.vaults import REDACTED_SECRET, SecretRedactor, SecretRef
from cayu.vaults.static import StaticVault

ADA = ResolutionActor(subject="ada", source=ResolutionActorSource.HTTP_AUTH)
KNOWN, IN_VAULT = "known-secret-value", "value-in-the-vault"
FROM_ARGUMENTS = "taken-from-the-arguments"


class FileIssue(Tool):
    spec = ToolSpec(
        name="file_issue",
        description="File an issue.",
        input_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        },
    )

    async def run(self, ctx, args):
        return ToolResult(content="filed")


class QuotesArguments(ToolPolicy):
    async def authorize(self, request):
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            reason=f"Asked for {request.arguments['title']}",
            metadata={"title": request.arguments["title"]},
        )


def _app(policy) -> CayuApp:
    app = CayuApp(
        session_store=InMemorySessionStore(),
        secret_redactor=SecretRedactor([KNOWN]),
        enable_logging=False,
    )
    app.register_environment(
        Environment(EnvironmentSpec(name="vault"), vault=StaticVault({"key": IN_VAULT})),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="filer", model="unused"), tools=[FileIssue()], tool_policy=policy
    )
    return app


async def _decide(app, pending, decision, **fields):
    request = ToolApprovalRequest(
        session_id=pending.session_id,
        approval_id=pending.approval_id,
        tool_round_id=pending.tool_round_id,
        tool_call_id=pending.tool_call_id,
        decision=decision,
        resolved_by=ADA,
        **fields,
    )
    async for _ in app.resolve_tool_approval(request):
        pass
    return await app.session_store.load_events(pending.session_id)


@pytest.mark.parametrize("decision", list(ToolApprovalDecision))
def test_a_reason_is_kept_and_redacted_by_the_application(decision):
    async def scenario():
        app = _app(QuotesArguments())
        pending = await app.propose_tool_call("filer", "file_issue", {"title": FROM_ARGUMENTS})
        events = await _decide(
            app,
            pending,
            decision,
            reason=f"duplicate: see {KNOWN}",
            metadata={"ticket": 12, "note": KNOWN},
        )
        kind = (
            EventType.TOOL_CALL_APPROVED
            if decision is ToolApprovalDecision.APPROVE
            else EventType.TOOL_CALL_APPROVAL_DENIED
        )
        [decided] = [event for event in events if event.type == kind]
        assert decided.payload["reason"] == f"duplicate: see {REDACTED_SECRET}"
        assert decided.payload["metadata"] == {"ticket": 12, "note": REDACTED_SECRET}
        assert KNOWN not in repr(events)
        # What the policy said about the arguments is still withheld.
        assert "Asked for" not in repr(events)
        await app.aclose()

    asyncio.run(scenario())


def test_a_denial_is_remembered_with_the_kind_its_reason_gives():
    async def scenario():
        app = _app(QuotesArguments())
        pending = await app.propose_tool_call("filer", "file_issue", {"title": "Crash"})
        await _decide(app, pending, ToolApprovalDecision.DENY, reason="duplicate: ticket 12")
        memory = DenialMemory(
            InMemoryKnowledgeStore(access_scope=KnowledgeAccessScope.for_namespace("denials")),
            namespace="denials",
            kinds=["duplicate"],
            default_kind="not a bug",
        )
        outcome = await app.read_tool_call_proposal(pending.session_id)
        denial = await memory.record(outcome, subject="Crash")
        assert (denial.kind, denial.detail, denial.denied_by.subject) == (
            "duplicate",
            "ticket 12",
            "ada",
        )
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "outcome", [BusinessApprovalOutcome.CONDITIONED, BusinessApprovalOutcome.DECLINED]
)
def test_a_business_approval_keeps_what_the_approver_said_and_not_the_policys_routing(outcome):
    async def scenario():
        app = _app(
            TieredApprovalPolicy(
                compute_routing=lambda request: BusinessApprovalRouting(
                    required_tier=request.arguments["title"],
                    chain=(request.arguments["title"], "lead"),
                )
            )
        )
        pending = await app.propose_tool_call("filer", "file_issue", {"title": FROM_ARGUMENTS})
        condition = "Only once" if outcome is BusinessApprovalOutcome.CONDITIONED else None
        stream = await resolve_business_approval(
            app,
            session_id=pending.session_id,
            approval_id=pending.approval_id,
            approver_id="ada",
            approver_tier="lead",
            outcome=outcome,
            condition_text=condition,
        )
        async for _ in stream:
            pass
        events = await app.session_store.load_events(pending.session_id)
        kinds = {EventType.TOOL_CALL_APPROVED, EventType.TOOL_CALL_APPROVAL_DENIED}
        [decided] = [event for event in events if event.type in kinds]
        assert decided.payload["metadata"][BUSINESS_APPROVAL_RESOLUTION_METADATA_KEY] == {
            "kind": "cayu.business_approval.v1",
            "outcome": outcome.value,
            "approver_id": "ada",
            "approver_tier": "lead",
            "condition_text": condition,
        }
        if outcome is BusinessApprovalOutcome.DECLINED:
            assert FROM_ARGUMENTS not in repr(events)
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("scope", ["static", "dynamic", "unknown"])
def test_only_known_metadata_of_cayus_own_is_published_without_a_static_scope(scope):
    routed = {"kind": "k", "outcome": "declined", "required_tier": "from the policy", "chain": []}
    metadata = {
        "ticket": 12,
        "cayu:business_approval": routed,
        "cayu:authorization_grant": {"grant_id": "g", "scope_kind": "session", "scope_id": "s"},
        "cayu:approval_revision": {"proposed_digest": "a", "approved_digest": "b"},
        "cayu.user_input.decision_reason": "Checked",
        "cayu:business_approval_routing": {"required_tier": "from the policy"},
        "cayu.something.new": "from an argument",
    }
    published = public_resolution_audit_fields(
        secret_resolution_scope=scope, reason=None, metadata=metadata, redactor=SecretRedactor([])
    )["metadata"]
    if scope == "static":
        assert published == metadata
        return
    expected = {**metadata, "cayu:business_approval": {"kind": "k", "outcome": "declined"}}
    del expected["cayu:business_approval_routing"], expected["cayu.something.new"]
    assert published == expected


class UsesTheVault(Tool):
    spec = ToolSpec(
        name="use_key",
        description="Use the key.",
        input_schema={"type": "object", "properties": {}},
    )

    async def run(self, ctx, args):
        await ctx.vault.resolve(SecretRef(name="key"))
        return ToolResult(content="used")


def test_a_vaults_value_is_not_recognized_in_a_reason_even_after_a_tool_used_it():
    """Only the turn that resolves a value knows it, and a decision comes in a later one."""

    def calls(name, call_id, arguments):
        return [
            ModelStreamEvent.tool_call(id=call_id, name=name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    async def scenario():
        app = _app(AlwaysRequireApprovalToolPolicy(tools=["file_issue"]))
        app.register_provider(
            ScriptedModelProvider(
                [
                    calls("use_key", "first", {}),
                    calls("file_issue", "second", {"title": "Crash"}),
                    [ModelStreamEvent.completed({"finish_reason": "stop"})],
                ]
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="worker", model="scripted"),
            tools=[UsesTheVault(), FileIssue()],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["file_issue"]),
        )
        request = RunRequest(
            agent_name="worker", session_id="session", messages=[Message.text("user", "go")]
        )
        async for _ in app.run(request):
            pass
        events = await app.session_store.load_events("session")
        [asked] = [e for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED]
        pending = PendingToolApprovalEventView.from_event(asked)
        denial = ToolApprovalRequest(
            session_id="session",
            approval_id=pending.approval_id,
            tool_round_id=pending.tool_round_id,
            tool_call_id=pending.tool_call_id,
            decision=ToolApprovalDecision.DENY,
            reason=f"No: {IN_VAULT}",
        )
        async for _ in app.resolve_tool_approval(denial):
            pass
        events = await app.session_store.load_events("session")
        [denied] = [e for e in events if e.type == EventType.TOOL_CALL_APPROVAL_DENIED]
        assert denied.payload["reason"] == f"No: {IN_VAULT}"
        await app.aclose()

    asyncio.run(scenario())
