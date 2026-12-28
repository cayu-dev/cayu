"""A call that waits for approval counts as a taint source for the later calls of its round."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tests.core.test_approval_adoption_retry import _SQLiteStore
from tests.core.test_tool_approval_profile_adoption import _AdoptExplicitRequests, _intent

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.approvals import (
    ToolApprovalArgumentsRefused,
    ToolApprovalDecision,
    ToolApprovalProfileAdoptionRefused,
    ToolApprovalRequest,
)
from cayu.evals import ScriptedModelProvider
from cayu.messages import MessageRole
from cayu.providers import ModelStreamEvent
from cayu.runtime import _approval_support as approval_support
from cayu.runtime import _execution_profile_continuation as execution_profile_continuation
from cayu.runtime import _tool_round_executor as tool_round_executor
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.tools import (
    ApprovalFloorToolPolicy,
    TaintAwareToolPolicy,
    ToolEffect,
    ToolPlace,
    ToolPolicyDecision,
)
from cayu.workspaces import LocalWorkspace

APPROVE, DENY = ToolApprovalDecision.APPROVE, ToolApprovalDecision.DENY


def identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:{name}", behavior_version="1", implementation_version="1"
    )


def recording(name: str, ran: list[str]) -> Tool:
    class Recording(Tool):
        execution_profile_identity = identity(name)
        spec = ToolSpec(
            name=name,
            input_schema={"type": "object"},
            effect=ToolEffect.EXTERNAL,
            max_terminal_payload_bytes=1024,
        )

        async def run(self, ctx, args):
            ran.append(name)
            return ToolResult(content="ok")

    return Recording()


class Wrap(Tool):
    """Runs ``change`` inside its own call."""

    spec = ToolSpec(
        name="wrap",
        input_schema={"type": "object"},
        effect=ToolEffect.EXTERNAL,
        max_terminal_payload_bytes=1024,
        execution_profile_identity=identity("wrap"),
    )

    def __init__(self, root, ran: list[str]) -> None:
        super().__init__()
        change = recording("change", ran)
        change.runs_in_place = True
        self.runs_tools = (change,)
        self.place = ToolPlace("copy", LocalWorkspace(root))

    async def run(self, ctx, args):
        assert ctx.tools is not None
        return await ctx.tools.run("change", {}, at=self.place)


class Provider(ScriptedModelProvider):
    execution_profile_identity = identity("provider")


class Round:
    """One round of ``calls``, in as many processes as a test opens on its store."""

    def __init__(
        self,
        path,
        *calls: str,
        waits: tuple[str, ...] = ("read",),
        decision: ToolPolicyDecision = ToolPolicyDecision.DENY,
    ) -> None:
        self.path, self.calls = path, calls
        self.ran: list[str] = []
        self.adopts: _AdoptExplicitRequests | None = None
        self.ends_early = False
        policy = TaintAwareToolPolicy(
            taint_sources={"read": ["mail"]},
            protected_tools={"change": ["mail"]},
            decision=decision,
        )
        self.policy = ApprovalFloorToolPolicy(dict.fromkeys(waits, "A person decides."), policy)

    def open(self) -> CayuApp:
        def respond(request) -> list[ModelStreamEvent]:
            if any(message.role is MessageRole.TOOL for message in request.messages):
                return [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]
            return [
                *(
                    ModelStreamEvent.tool_call(id=f"call-{n}", name=name, arguments={})
                    for n, name in enumerate(self.calls)
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]

        # The process ends when it is about to start its first call.
        store = _SQLiteStore(self.path)
        store.stop_before_dispatch, self.ends_early = self.ends_early, False
        app = CayuApp(
            session_store=store,
            enable_logging=False,
            execution_profile_policy=self.adopts,
        )
        app.register_provider(Provider(response_factory=respond), default=True)
        app.register_agent(
            AgentSpec(name="desk", model="scripted"),
            tools=[
                Wrap(self.path.parent, self.ran) if name == "wrap" else recording(name, self.ran)
                for name in ("read", "note", "wrap" if "wrap" in self.calls else "change")
            ],
            tool_policy=self.policy,
        )
        return app

    async def pause(self) -> dict[str, Any]:
        """The payload of the approval the round asks for, from a process that then ends."""

        app = self.open()
        request = RunRequest(
            agent_name="desk", session_id="s", messages=[Message.text("user", "go")]
        )
        events = [event async for event in app.run(request)]
        await self.end(app)
        [asked] = [e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
        return asked.payload

    async def settle(
        self, asked: dict[str, Any], decision: ToolApprovalDecision, **options: Any
    ) -> list[str]:
        """The calls the policy blocked, once another process has settled the round."""

        app = self.open()
        try:
            request = ToolApprovalRequest(
                session_id="s",
                decision=decision,
                **{key: asked[key] for key in ("approval_id", "tool_round_id", "tool_call_id")},
                **options,
            )
            events = [event async for event in app.resolve_tool_approval(request)]
            ended = app.session_store.injected  # type: ignore[attr-defined]
            assert events[-1].type is (
                EventType.SESSION_INTERRUPTED if ended else EventType.SESSION_COMPLETED
            )
            stored = await app.session_store.load_events("s")
            return [str(e.tool_name) for e in stored if e.type is EventType.TOOL_CALL_BLOCKED]
        finally:
            await self.end(app)

    async def paused_approval(self, app: CayuApp):
        checkpoint = await app.session_store.load_checkpoint("s")
        return pending_approval_reader.pending_approval_from_checkpoint(checkpoint)

    async def end(self, app: CayuApp) -> None:
        await app.aclose()
        await app.session_store.close()  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("calls", "waits", "decision", "ran", "blocked"),
    [
        (("read", "change"), ("read",), APPROVE, ["read"], ["change"]),
        # Judged as if the read had run, which is the safe side: a denial runs none of them.
        (("read", "change"), ("read",), DENY, [], ["change"]),
        (("change", "read"), ("read",), APPROVE, ["change", "read"], []),
        (("note", "read", "change"), ("note", "read"), APPROVE, ["note", "read"], ["change"]),
        (("read", "note", "change"), ("read", "note"), APPROVE, ["read", "note"], ["change"]),
        # A waiting call that reads nothing from outside brings no label.
        (("note", "change"), ("note",), APPROVE, ["note", "change"], []),
    ],
)
def test_the_later_calls_are_judged_as_after_the_waiting_one(
    tmp_path, calls, waits, decision, ran, blocked
) -> None:
    async def main() -> None:
        paused = Round(tmp_path / "s.sqlite", *calls, waits=waits)
        assert await paused.settle(await paused.pause(), decision) == blocked
        assert paused.ran == ran

    asyncio.run(main())


def test_a_later_call_that_has_to_wait_too_is_stored_and_shown_so(tmp_path) -> None:
    async def main() -> None:
        paused = Round(
            tmp_path / "s.sqlite", "read", "change", decision=ToolPolicyDecision.REQUIRE_APPROVAL
        )
        asked = await paused.pause()
        reason = "Tool call is protected after untrusted data entered the session."
        shown = [
            (
                call["tool_name"],
                call["policy_decision"],
                call["reason"],
                call["active_taint_labels"],
            )
            for call in asked["approval"]["tool_calls"]
        ]
        assert shown == [
            ("read", "require_approval", "A person decides.", []),
            ("change", "require_approval", reason, ["mail"]),
        ]
        app = paused.open()
        try:
            [action] = (await app.session_store.query_pending_actions(PendingActionQuery())).actions
            assert [(call.tool_name, call.reason) for call in action.approval_calls or ()] == [
                ("read", "A person decides."),
                ("change", reason),
            ]
        finally:
            await paused.end(app)

    asyncio.run(main())


@pytest.mark.parametrize(
    ("source", "later", "labels"),
    [
        ("require_approval", None, {"mail"}),
        ("require_approval", "no_longer_known", {"mail"}),
        ("deny", None, set()),
        # Recovery refuses these calls, so they never read anything.
        (None, "allow", set()),
        ("no_longer_known", "allow", set()),
    ],
)
def test_a_round_judged_again_after_a_crash_keeps_the_label(
    tmp_path, source, later, labels
) -> None:
    async def main() -> None:
        paused = Round(tmp_path / "s.sqlite", "read", "change")
        await paused.pause()
        app = paused.open()
        try:
            session = await app.session_store.load("s")
            approval = await paused.paused_approval(app)
            assert session is not None and approval is not None
            # A decision can be missing, when the process stopped before it was stored, or be
            # one that only an older version knew.
            read, change = (
                call.model_copy(
                    update={
                        "policy_decision": stored,
                        "policy_evidence": None,
                        "active_taint_labels": [],
                    }
                )
                for call, stored in zip(approval.tool_calls, (source, later), strict=True)
            )
            plan = await app._tool_invocation.admission.fail_closed_recovery_policy_plan(
                session=session,
                registered_agent=app._agents["desk"],
                tool_calls=[
                    approval_support.tool_call_request_from_pending(call) for call in (read, change)
                ],
                request_metadata={},
                durable_tool_calls=[read, change],
            )
            assert plan.active_taint_labels == {
                read.tool_call_id: frozenset(),
                change.tool_call_id: frozenset(labels),
            }
        finally:
            await paused.end(app)

    asyncio.run(main())


async def paused_by_an_older_version(paused: Round, monkeypatch) -> dict[str, Any]:
    """Pause with the older rule; the process that settles it then runs a newer version."""

    def version(number: str) -> None:
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: number)

    labels = tool_round_executor._taint_labels_for_source_tool

    def older(agent, name, *, policy_result):
        waits = policy_result.decision is ToolPolicyDecision.REQUIRE_APPROVAL
        return set() if waits else labels(agent, name, policy_result=policy_result)

    version("0.1.0")
    with monkeypatch.context() as patched:
        patched.setattr(tool_round_executor, "_taint_labels_for_source_tool", older)
        asked = await paused.pause()
    stored = asked["approval"]["tool_calls"]
    assert [call["policy_decision"] for call in stored] == ["require_approval", "allow"]
    assert [call["active_taint_labels"] for call in stored] == [[], []]
    version("0.2.0")
    return asked


@pytest.mark.parametrize("decision", [APPROVE, DENY])
def test_a_round_stored_by_an_older_version_is_judged_again(
    tmp_path, monkeypatch, decision
) -> None:
    async def main() -> None:
        paused = Round(tmp_path / "s.sqlite", "read", "change")
        asked = await paused_by_an_older_version(paused, monkeypatch)
        if decision is APPROVE:
            with pytest.raises(ToolApprovalProfileAdoptionRefused, match="paused call to change"):
                await paused.settle(asked, APPROVE)
            app = paused.open()
            assert await paused.paused_approval(app) is not None
            await paused.end(app)
        # It stays there for a person to deny, and the agent can ask again.
        await paused.settle(asked, DENY)
        assert paused.ran == []

    asyncio.run(main())


@pytest.mark.parametrize("ends_early", [True, False])
@pytest.mark.parametrize("older", [True, False])
def test_what_a_later_call_runs_inside_itself_is_judged_with_the_label(
    tmp_path, monkeypatch, older, ends_early
) -> None:
    async def main() -> None:
        paused = Round(tmp_path / "s.sqlite", "read", "wrap")
        asked = await (paused_by_an_older_version(paused, monkeypatch) if older else paused.pause())
        if ends_early:
            # The approval and the new version are stored, and no call has started.
            paused.ends_early = True
            await paused.settle(asked, APPROVE)
            assert paused.ran == []
        # The outer call isn't protected, so it runs; the run inside it is refused.
        assert await paused.settle(asked, APPROVE) == []
        assert paused.ran == ["read"]

    asyncio.run(main())


def test_changed_arguments_are_judged_with_the_labels_of_an_adopted_policy(tmp_path) -> None:
    async def main() -> None:
        paused = Round(tmp_path / "s.sqlite", "read", "change", waits=("change",))
        protects = paused.policy
        paused.policy = ApprovalFloorToolPolicy({"change": "A person decides."})
        asked = await paused.pause()
        # Since then the application counts ``read`` as a source and protects ``change``.
        paused.policy, paused.adopts = protects, _AdoptExplicitRequests()
        with pytest.raises(ToolApprovalArgumentsRefused, match="Tool policy denied"):
            await paused.settle(
                asked, APPROVE, arguments={"to": "someone"}, profile_adoption=_intent()
            )
        assert paused.ran == []

    asyncio.run(main())
