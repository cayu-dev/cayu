"""A call that waits for approval counts as a taint source for the later calls of its round."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.core.test_approval_adoption_retry import _SQLiteStore
from tests.core.test_tool_approval_profile_adoption import _AdoptExplicitRequests, _intent

from cayu import (
    AgentSpec,
    CayuApp,
    Event,
    EventType,
    Message,
    RunRequest,
    Tool,
    ToolResult,
    ToolSpec,
)
from cayu.approvals import (
    ToolApprovalArgumentsRefused,
    ToolApprovalDecision,
    ToolApprovalDecisionConflict,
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
from cayu.sessions.records import SessionStatus
from cayu.tools import (
    AlwaysRequireApprovalToolPolicy,
    ApprovalFloorToolPolicy,
    TaintAwareToolPolicy,
    ToolEffect,
    ToolPlace,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRouter,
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


async def paused_by_an_older_version(paused: Round, monkeypatch, *, then=None) -> dict[str, Any]:
    """Pause with the older rule; the process that settles it then runs a newer version.

    ``then`` is what the older version still did with the paused round.
    """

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
        if then is not None:
            await then(asked)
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


def expiring_policy() -> ToolPolicy:
    """The same rule, where the approval that ``read`` waits for expires."""

    return ToolPolicyRouter(
        routes={"read": AlwaysRequireApprovalToolPolicy(tools=["read"], expires_in_seconds=3600)},
        default=TaintAwareToolPolicy(
            taint_sources={"read": ["mail"]},
            protected_tools={"change": ["mail"]},
            decision=ToolPolicyDecision.DENY,
        ),
    )


class _EndsAt(_SQLiteStore):
    """The process ends as it stores one event; its successor has another store."""

    invocation_lifecycle_command_version = 1
    ends_at: tuple[EventType, str] | None = None
    reads_fail = False

    async def append_events(self, session_id, events):
        if any((event.type, event.tool_name) == self.ends_at for event in events):
            raise ConnectionError("the process ended")
        return await super().append_events(session_id, events)

    async def load_events(self, session_id, *args, **kwargs):
        if self.reads_fail:
            self.reads_fail = False
            raise ConnectionError("a read failed")
        return await super().load_events(session_id, *args, **kwargs)


async def decided(
    paused: Round,
    asked: dict[str, Any],
    decision: ToolApprovalDecision,
    *,
    ends_at: tuple[EventType, str] | None = None,
    reads_fail: bool = False,
    clock=None,
) -> Event:
    """The last event of one decision, made in a process of its own."""

    app = paused.open()
    store = app.session_store
    store.__class__ = _EndsAt
    store.ends_at, store.reads_fail = ends_at, reads_fail  # type: ignore[attr-defined]
    if clock is not None:
        app._recovery_coordinator._clock = clock
    try:
        request = ToolApprovalRequest(
            session_id="s",
            decision=decision,
            **{key: asked[key] for key in ("approval_id", "tool_round_id", "tool_call_id")},
        )
        return [event async for event in app.resolve_tool_approval(request)][-1]
    finally:
        await paused.end(app)


async def adoptions(paused: Round) -> int:
    app = paused.open()
    try:
        events = await app.session_store.load_events("s")
        return sum(e.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED for e in events)
    finally:
        await paused.end(app)


def two_hours_later() -> datetime:
    return datetime.now(UTC) + timedelta(hours=2)


async def close(paused: Round) -> SessionStatus:
    app = paused.open()
    try:
        await app.close_session("s", reason="Approved before the upgrade.")
        session = await app.session_store.load("s")
        assert session is not None
        return session.status
    finally:
        await paused.end(app)


@pytest.mark.parametrize(
    ("ends_at", "ran"),
    [
        # Only the decision is stored; then also the grant; then also the first call's result.
        ((EventType.TOOL_CALL_APPROVED, "read"), []),
        ((EventType.TOOL_CALL_STARTED, "read"), []),
        ((EventType.TOOL_CALL_STARTED, "change"), ["read"]),
    ],
)
@pytest.mark.parametrize("decisions", [(APPROVE, DENY, APPROVE), (DENY, APPROVE, DENY)])
@pytest.mark.parametrize("expired", [False, True])
def test_an_approved_round_never_adopts_through_a_denial(
    tmp_path, monkeypatch, ends_at, ran, decisions, expired
) -> None:
    async def main() -> None:
        paused = Round(tmp_path / "s.sqlite", "read", "change")
        if expired:
            paused.policy = expiring_policy()
        asked = await paused_by_an_older_version(
            paused, monkeypatch, then=lambda asked: decided(paused, asked, APPROVE, ends_at=ends_at)
        )
        for decision in decisions:
            if decision is DENY and not ran:
                with pytest.raises(ToolApprovalDecisionConflict) as conflict:
                    await decided(
                        paused, asked, decision, clock=two_hours_later if expired else None
                    )
                assert conflict.value.stored_decision is APPROVE
                continue
            # After dispatch a denial must still explain the earlier effects.
            says = (
                "This denial ran nothing; calls of the round that finished before it stay done, "
                "and the session records them. End the session with close_session."
                if decision is DENY
                else "refuses the paused call to change"
            )
            with pytest.raises(ToolApprovalProfileAdoptionRefused, match=says):
                await decided(paused, asked, decision, clock=two_hours_later if expired else None)
        assert (paused.ran, await adoptions(paused)) == (ran, 0)
        assert await close(paused) is SessionStatus.FAILED

    asyncio.run(main())


@pytest.mark.parametrize("expired", [False, True])
def test_a_decision_that_cannot_read_the_history_does_not_adopt_unchecked(
    tmp_path, monkeypatch, expired
) -> None:
    async def main() -> None:
        paused = Round(tmp_path / "s.sqlite", "read", "change")
        if expired:
            paused.policy = expiring_policy()
        clock = two_hours_later if expired else None
        asked = await paused_by_an_older_version(paused, monkeypatch)
        with pytest.raises(ConnectionError, match="a read failed"):
            await decided(paused, asked, DENY, reads_fail=True, clock=clock)
        with pytest.raises(ToolApprovalProfileAdoptionRefused, match="refuses the paused call"):
            await decided(paused, asked, APPROVE, reads_fail=True, clock=clock)
        assert (paused.ran, await adoptions(paused)) == ([], 0)
        # Once the history can be read, the same denial settles the round.
        assert (await decided(paused, asked, DENY)).type is EventType.SESSION_COMPLETED
        assert paused.ran == []

    asyncio.run(main())


@pytest.mark.parametrize("expired", [False, True])
def test_a_round_adopted_by_its_denial_runs_nothing_later(tmp_path, monkeypatch, expired) -> None:
    async def main() -> None:
        paused = Round(tmp_path / "s.sqlite", "read", "change")
        if expired:
            paused.policy = expiring_policy()
        asked = await paused_by_an_older_version(paused, monkeypatch)
        # An approval that comes after the expiry is carried out as a denial.
        settles = APPROVE if expired else DENY
        clock = two_hours_later if expired else None
        ends_at = (EventType.TOOL_CALL_APPROVAL_DENIED, "read")
        last = await decided(paused, asked, settles, ends_at=ends_at, clock=clock)
        assert last.type is EventType.SESSION_INTERRUPTED
        assert (paused.ran, await adoptions(paused)) == ([], 1)
        # The other decision is refused. Then the first one again, with the clock set back.
        with pytest.raises(ToolApprovalDecisionConflict) as conflict:
            await decided(paused, asked, DENY if expired else APPROVE)
        assert conflict.value.stored_decision is settles
        last = await decided(paused, asked, settles)
        assert paused.ran == []
        assert last.type is EventType.SESSION_COMPLETED

    asyncio.run(main())
