"""An accepted parent gate goes on after its child, and a review policy isn't bypassed."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from tests.core.test_foreground_child_restart import _RestartRecordingTool
from tests.core.test_foreground_subagent_recovery import _identity, _Provider
from tests.core.test_user_input import _crashed_user_input_resume_events

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.approvals.review import (
    HumanReviewContext,
    HumanReviewDisclosure,
    HumanReviewField,
    HumanReviewPolicy,
)
from cayu.approvals.tools import ToolApprovalRecoveryOutcome, ToolApprovalRequest
from cayu.approvals.user_input import UserInputRecoveryRequest, UserInputResponse
from cayu.providers.base import ModelStreamEvent
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.queries import SessionQuery
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.tools.user_input import UserInputTool


class _Review(HumanReviewPolicy):
    version = "first"
    binding_key = b"foreground-review-test-key-32-bytes"

    def __init__(self, *, refuses_parent=False):
        if refuses_parent:
            self.version = "tightened"
        self.refuses_parent = refuses_parent
        self.decided = []

    def authorize(self, context, *, session_id, session_metadata, action):
        if action == "decide":
            self.decided.append(session_id)
        return not (self.refuses_parent and session_id == "parent")

    def project(self, context, source):
        return HumanReviewDisclosure(
            status="permitted",
            fields=(HumanReviewField(label="Action", text="Continue the fixture."),),
            sensitive_content="application_attested",
        )


def _call(call_id, name, **arguments):
    return ModelStreamEvent.tool_call(id=call_id, name=name, arguments=arguments)


async def _drain(stream):
    return [event async for event in stream]


class _Case:
    """One conversation; ``policy`` is what the application is configured with now."""

    def __init__(self, store, gate, *, children=1, first_calls=()):
        self.store, self.gate = store, gate
        self.tool = _RestartRecordingTool()
        parent = [*first_calls]
        if gate == "input":
            parent.append(_call("start", "ask_user", question="Start?"))
        for index in range(children):
            parent.append(_call(f"spawn-{index}", "subagent", agent="child", task="work"))
        child = [
            [_call("question", "ask_user", question="Continue?"), ModelStreamEvent.completed()],
            [ModelStreamEvent.text_delta("child done"), ModelStreamEvent.completed()],
        ]
        self.provider = _Provider(
            [
                [*parent, ModelStreamEvent.completed()],
                *child * children,
                [ModelStreamEvent.text_delta("parent done"), ModelStreamEvent.completed()],
            ]
        )

    @asynccontextmanager
    async def app(self, policy):
        app = CayuApp(session_store=self.store, enable_logging=False, human_review_policy=policy)
        app.register_provider(self.provider, default=True)
        app.register_agent(
            AgentSpec(name="parent", model="test"),
            tools=[
                SubagentTool(
                    app,
                    agents={"child": SubagentSpec(agent_name="child")},
                    execution_profile_identity=_identity("reviewed-gate"),
                ),
                UserInputTool(),
                self.tool,
            ],
            tool_policy=AlwaysRequireApprovalToolPolicy(
                tools=["subagent"] if self.gate == "approval" else []
            ),
        )
        app.register_agent(AgentSpec(name="child", model="test"), tools=[UserInputTool()])
        self.policy = policy
        try:
            yield app
        finally:
            assert await app.drain_background_interruptions(timeout_s=10)

    async def reference(self, app, session_id):
        if self.policy is None:
            return None
        view = await app.inspect_human_review(
            session_id, context=HumanReviewContext(recipient="operator", purpose="test")
        )
        assert view.reference is not None, view
        return view.reference

    async def answer(self, app, session_id):
        checkpoint = await self.store.load_checkpoint(session_id)
        return UserInputResponse(
            session_id=session_id,
            input_id=checkpoint["pending_user_input"]["input_id"],
            answer="yes",
            review_reference=await self.reference(app, session_id),
        )

    async def start(self, app):
        await _drain(
            app.run(
                RunRequest(
                    session_id="parent", agent_name="parent", messages=[Message.text("user", "go")]
                )
            )
        )

    async def accept_parent(self, app):
        if self.gate == "input":
            events = await _drain(app.resolve_user_input(await self.answer(app, "parent")))
        else:
            pending = (await self.store.load_checkpoint("parent"))["pending_tool_approval"]
            events = await _drain(
                app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id="parent",
                        approval_id=pending["approval_id"],
                        tool_round_id=pending["tool_round_id"],
                        tool_call_id=pending["tool_call_id"],
                        decision="approve",
                        review_reference=await self.reference(app, "parent"),
                    )
                )
            )
        assert _waits_on_child(events)

    async def finish_child(self, app):
        children = await self.store.list_sessions(SessionQuery(parent_session_id="parent"))
        [waiting] = [child.id for child in children.sessions if child.status == "interrupted"]
        await _drain(app.resolve_user_input(await self.answer(app, waiting)))
        assert (await self.store.load(waiting)).status == "completed"
        await app.recover_persisted_event_side_effects()

    async def parent_status(self):
        return (await self.store.load("parent")).status


def _waits_on_child(events):
    return any(e.payload.get("interruption_type") == "waiting_on_child_action" for e in events)


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        return InMemorySessionStore()
    return SQLiteSessionStore(tmp_path / "reviewed-gate.sqlite")


@pytest.mark.parametrize("gate", ["approval", "input"])
def test_a_reviewed_parent_continues_through_all_its_children(store, gate):
    async def scenario():
        case = _Case(store, gate, children=2)
        async with case.app(_Review()) as app:
            await case.start(app)
            await case.accept_parent(app)
            decided = case.policy.decided.count("parent")
            await case.finish_child(app)
            assert await case.parent_status() == "interrupted"
            await case.finish_child(app)
            assert await case.parent_status() == "completed"
            assert len(case.provider.requests) == 6
            # Going on is no new decision about the parent.
            assert case.policy.decided.count("parent") == decided

    asyncio.run(scenario())


@pytest.mark.parametrize("gate", ["approval", "input"])
def test_a_policy_tightened_since_keeps_the_reviewed_decision(store, gate):
    async def scenario():
        case = _Case(store, gate)
        async with case.app(_Review()) as app:
            await case.start(app)
            await case.accept_parent(app)
        async with case.app(_Review(refuses_parent=True)) as app:
            await case.finish_child(app)
            assert await case.parent_status() == "completed"
            assert "parent" not in case.policy.decided

    asyncio.run(scenario())


@pytest.mark.parametrize("gate", ["approval", "input"])
def test_a_decision_without_a_review_stays_refused_once_a_policy_is_set(store, gate):
    async def scenario():
        case = _Case(store, gate)
        async with case.app(None) as app:
            await case.start(app)
            await case.accept_parent(app)
        async with case.app(_Review()) as app:
            await case.finish_child(app)
            assert await case.parent_status() == "interrupted"
            assert len(case.provider.requests) == 3
            await app.close_session("parent", reason="Nobody reviewed it")
            await app.recover_persisted_event_side_effects()
            assert await case.parent_status() == "failed"
            assert len(case.provider.requests) == 3

    asyncio.run(scenario())


def test_a_reviewed_recovery_of_an_unreviewed_answer_continues(store):
    async def scenario():
        case = _Case(store, "input", first_calls=[_call("external", "record", value=1)])
        async with case.app(None) as app:
            await case.start(app)
            accepted = await case.answer(app, "parent")
            # The process was lost while the round's first tool ran.
            await store.append_events(
                "parent",
                _crashed_user_input_resume_events(
                    await store.load_events("parent"), session_id="parent", tool_call_id="external"
                ),
            )
            stopped = await _drain(app.resolve_user_input(accepted))
            assert any(e.payload.get("manual_recovery_required") for e in stopped)
        async with case.app(_Review()) as app:
            events = await _drain(
                app.recover_user_input(
                    UserInputRecoveryRequest(
                        session_id="parent",
                        input_id=accepted.input_id,
                        answer=accepted.answer,
                        accepted_answer=accepted,
                        tool_call_id="external",
                        outcome=ToolApprovalRecoveryOutcome.COMPLETED,
                        message="checked by hand",
                        review_reference=await case.reference(app, "parent"),
                    )
                )
            )
            assert _waits_on_child(events)
            await case.finish_child(app)
            assert await case.parent_status() == "completed"

    asyncio.run(scenario())
