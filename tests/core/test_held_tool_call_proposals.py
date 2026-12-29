"""A proposal of a call that was held elsewhere waits for a person, whatever policy allows."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from contextlib import aclosing
from pathlib import Path

import pytest

from cayu import AgentSpec, CayuApp, Message
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest, ToolCallProposalStatus
from cayu.environments import Environment, EnvironmentSpec
from cayu.providers import ModelProvider
from cayu.runners.local import LocalRunner
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime.evidence import RuntimeEvidenceRequest, runtime_evidence
from cayu.sessions import ResumeRequest, RunOnceMismatch, SessionQuery
from cayu.sessions._tool_call_proposal_record import (
    TOOL_CALL_PROPOSAL_METADATA_KEY,
    HeldToolCall,
    session_held_tool_call,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.queries import HELD_TOOL_PROPOSAL_PROVIDER_NAME
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import TaintAwareToolPolicy, ToolPlace, ToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult
from cayu.workspaces.local import LocalWorkspace

ARGS = {"to": "a@example.test"}


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:held:{name}", behavior_version="1", implementation_version="1"
    )


class SendMail(Tool):
    runs_in_place = True
    runs_in_any_session = True
    spec = ToolSpec(
        name="send_mail",
        description="Send one email.",
        input_schema={"type": "object", "properties": {"to": {"type": "string"}}},
        effect=ToolEffect.EXTERNAL,
        parallel_safe=False,
        max_terminal_payload_bytes=4096,
        execution_profile_identity=_identity("send-mail"),
    )

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.calls.append(dict(args))
        return ToolResult(content="Sent.")


class Decide(ToolPolicy):
    execution_profile_identity = _identity("decide")

    def __init__(self, decision: ToolPolicyDecision) -> None:
        self.decision = decision

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return ToolPolicyResult(decision=self.decision, metadata={"rule": "mail"})


def _app(tools: list[Tool], store=None, **agent) -> CayuApp:
    app = CayuApp(session_store=store or InMemorySessionStore(), enable_logging=False)
    app.register_agent(AgentSpec(name="mailer", model="unused"), tools=tools, **agent)
    return app


def _propose(app: CayuApp, tool: str = "send_mail", *, held=HeldToolCall(), session_id="mail-1"):  # noqa: B008
    return app.propose_tool_call("mailer", tool, ARGS, session_id=session_id, _held=held)


async def _approve(app: CayuApp, outcome, arguments: dict | None = None) -> None:
    request = ToolApprovalRequest(
        session_id=outcome.session_id,
        approval_id=outcome.approval_id,
        tool_round_id=outcome.tool_round_id,
        tool_call_id=outcome.tool_call_id,
        decision=ToolApprovalDecision.APPROVE,
        arguments=arguments,
    )
    async with aclosing(app.resolve_tool_approval(request)) as stream:
        async for _ in stream:
            pass


@pytest.mark.parametrize("durable", [False, True], ids=["memory", "sqlite"])
def test_a_held_call_waits_where_policy_allows_it_and_runs_once_approved(durable, tmp_path) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "s.db") if durable else InMemorySessionStore()
        tool = SendMail()
        app = _app([tool], store, tool_policy=Decide(ToolPolicyDecision.ALLOW))
        # The same call that nobody held runs at once.
        ordinary = await _propose(app, held=None, session_id="ordinary")
        assert ordinary.status is ToolCallProposalStatus.COMPLETED and len(tool.calls) == 1

        waiting = await _propose(app)
        assert waiting.status is ToolCallProposalStatus.PENDING_APPROVAL
        assert len(tool.calls) == 1
        again = await app.run_tool_call_once(
            "mailer", "send_mail", ARGS, session_id="mail-1", _held=HeldToolCall()
        )
        assert again.approval_id == waiting.approval_id and again.approval_refusal is None
        await _approve(app, waiting)
        done = await app.read_tool_call_proposal("mail-1")
        assert done is not None and done.status is ToolCallProposalStatus.COMPLETED
        assert tool.calls == [ARGS, ARGS]

        listed = await store.list_sessions(SessionQuery(include_tool_proposals=False))
        assert listed.sessions == []
        await app.aclose()

    asyncio.run(scenario())


def test_policy_can_still_deny_a_held_call() -> None:
    async def scenario() -> None:
        tool = SendMail()
        app = _app([tool], tool_policy=Decide(ToolPolicyDecision.DENY))
        assert (await _propose(app)).status is ToolCallProposalStatus.BLOCKED
        assert tool.calls == []

    asyncio.run(scenario())


def test_a_held_call_brings_the_taint_labels_it_was_held_for() -> None:
    async def scenario() -> None:
        tool = SendMail()
        policy = TaintAwareToolPolicy(
            taint_sources={"read_web": ["web"]},
            protected_tools={"send_mail": ["web"]},
            decision=ToolPolicyDecision.DENY,
        )
        app = _app([tool], tool_policy=policy)
        # Without them the new session looks clean, and a person is asked.
        clean = await _propose(app, session_id="clean")
        assert clean.status is ToolCallProposalStatus.PENDING_APPROVAL
        tainted = await _propose(app, held=HeldToolCall(taint_labels=frozenset({"web"})))
        assert tainted.status is ToolCallProposalStatus.BLOCKED
        assert tool.calls == []
        evidence = await runtime_evidence(
            app, RuntimeEvidenceRequest(root_session_id="mail-1", max_sessions=1, max_events=100)
        )
        assert evidence.sessions[0].effective_taint_labels == ("web",)

    asyncio.run(scenario())


def test_a_tool_the_approved_call_runs_inside_itself_is_not_asked_for(tmp_path) -> None:
    tool = SendMail()

    class SendAll(Tool):
        runs_tools = (tool,)
        spec = ToolSpec(
            name="send_all",
            input_schema={"type": "object"},
            effect=ToolEffect.EXTERNAL,
            parallel_safe=False,
            execution_profile_identity=_identity("send-all"),
        )

        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            return await ctx.tools.run("send_mail", args, at=place)

    async def scenario() -> None:
        app = CayuApp(enable_logging=False)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), workspace=workspace, runner=runner),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="mailer", model="unused"),
            tools=[SendAll()],
            tool_policy=Decide(ToolPolicyDecision.ALLOW),
        )
        waiting = await _propose(app, "send_all")
        assert waiting.status is ToolCallProposalStatus.PENDING_APPROVAL and tool.calls == []
        await _approve(app, waiting)
        done = await app.read_tool_call_proposal("mail-1")
        assert done is not None and done.status is ToolCallProposalStatus.COMPLETED, done
        assert tool.calls == [ARGS]

    workspace, runner = LocalWorkspace(tmp_path), LocalRunner(tmp_path)
    place = ToolPlace("home", workspace, runner)
    asyncio.run(scenario())


def test_a_session_that_did_not_hold_the_call_is_not_taken_for_one_that_did() -> None:
    async def scenario() -> None:
        tool = SendMail()
        app = _app([tool])
        await _propose(app, held=None)
        with pytest.raises(RunOnceMismatch, match="without the hold"):
            await app.run_tool_call_once(
                "mailer", "send_mail", ARGS, session_id="mail-1", _held=HeldToolCall()
            )
        assert len(tool.calls) == 1

    asyncio.run(scenario())


def test_a_build_that_does_not_know_held_calls_cannot_go_on_with_one() -> None:
    """Their provider has a name of its own, which an earlier release doesn't resolve."""

    async def scenario() -> None:
        store, tool = InMemorySessionStore(), SendMail()
        waiting = await _propose(_app([tool], store))
        session = await store.load("mail-1")
        assert session.provider_name == HELD_TOOL_PROPOSAL_PROVIDER_NAME

        earlier = _app([tool], store)
        del earlier._provider_registry._tool_call_proposal_providers[session.provider_name]
        with pytest.raises(KeyError, match="Provider not registered"):
            await _approve(earlier, waiting)
        with pytest.raises(KeyError, match="Provider not registered"):
            request = ResumeRequest(session_id="mail-1", messages=[Message.text("user", "Go on.")])
            async with aclosing(earlier.resume(request)) as stream:
                async for _ in stream:
                    pass
        assert tool.calls == []

    asyncio.run(scenario())


def test_the_held_provider_name_belongs_to_the_runtime() -> None:
    class Impostor(ModelProvider):
        name = HELD_TOOL_PROPOSAL_PROVIDER_NAME

        async def stream(self, request):
            yield

    with pytest.raises(ValueError, match="runtime-owned"):
        _app([SendMail()]).register_provider(Impostor())


def test_a_hold_that_cannot_be_read_is_refused() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        await _propose(_app([SendMail()], store))
        session = await store.load("mail-1")
        assert session_held_tool_call(session) == HeldToolCall()
        record = dict(session.metadata[TOOL_CALL_PROPOSAL_METADATA_KEY])
        for damaged in ({**record, "held_taint_labels": "web"}, {**record, "version": 2}, None):
            metadata = {**session.metadata, TOOL_CALL_PROPOSAL_METADATA_KEY: damaged}
            with pytest.raises(ValueError, match="unreadable"):
                session_held_tool_call(session.model_copy(update={"metadata": metadata}))

    asyncio.run(scenario())


@pytest.mark.parametrize("dies_at", ["setup", "first_step", "policy"])
def test_a_held_call_whose_process_died_before_it_waited_still_waits(dies_at, tmp_path) -> None:
    def process(point: str) -> subprocess.CompletedProcess:
        module = "tests.core._tool_call_once_process"
        return subprocess.run(
            [sys.executable, "-m", module, tmp_path, "external", point, "held"],
            cwd=Path(__file__).parents[2],
            capture_output=True,
            text=True,
            timeout=60,
        )

    died = process(dies_at)
    assert died.returncode == 9, died.stderr
    done = process("never")
    assert done.returncode == 0, done.stderr
    state = json.loads(done.stdout.splitlines()[-1])
    assert (state["status"], state["requests"]) == ("pending_approval", 0)


@pytest.mark.parametrize("batched", [False, True])
def test_a_person_can_correct_a_held_call_into_one_the_policy_allows(batched) -> None:
    class SendMany(SendMail):
        def _policy_argument_sets(self, arguments: dict) -> tuple[dict, ...]:
            return (arguments, {**arguments, "copy": "yes"})

    class AskOutside(ToolPolicy):
        execution_profile_identity = _identity("ask-outside")

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            if request.arguments["to"] == "team@example.test":
                return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
            return ToolPolicyResult(
                decision=ToolPolicyDecision.REQUIRE_APPROVAL, metadata={"rule": "outside"}
            )

    async def scenario() -> None:
        tool = SendMany() if batched else SendMail()
        app = _app([tool], tool_policy=AskOutside())
        waiting = await _propose(app)
        assert waiting.status is ToolCallProposalStatus.PENDING_APPROVAL
        await _approve(app, waiting, {"to": "team@example.test"})
        done = await app.read_tool_call_proposal("mail-1")
        assert done is not None and done.status is ToolCallProposalStatus.COMPLETED
        assert tool.calls == [{"to": "team@example.test"}]

    asyncio.run(scenario())


def test_an_approval_keeps_why_the_call_waits() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        await _propose(_app([SendMail()], store, tool_policy=Decide(ToolPolicyDecision.ALLOW)))
        waiting = (await store.load_checkpoint("mail-1"))["pending_tool_approval"]
        assert waiting["reason"] == "The call was held until a person approves it."
        # What the policy said about the call it allowed is kept with it.
        assert waiting["metadata"] == {"rule": "mail"}

    asyncio.run(scenario())
