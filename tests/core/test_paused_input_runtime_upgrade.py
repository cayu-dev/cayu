"""A pending question or a due wake continues after only Cayu itself was upgraded."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
from tests.core.test_foreground_subagent_recovery import _identity
from tests.core.test_fork_controller_simulated_calls import _woken_fork
from tests.core.test_tool_approval_profile_adoption import (
    _AdoptExplicitRequests,
    _approve,
    _AskFirst,
    _collect,
    _decided,
    _durable_store,
    _FileBug,
    _Reporter,
    _use_cayu,
)

from cayu import tasks
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ToolApprovalProfileAdoptionRefused
from cayu.approvals.user_input import UserInputResponse
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.messages import Message, ToolResultPart
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime import _recovery_coordinator
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import (
    EXECUTION_PROFILE_METADATA_KEY,
    ExecutionProfileMismatchError,
)
from cayu.runtime.tool_completion import ToolCompletionPolicy
from cayu.sessions import _foreground_child_checkpoint
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest, RunRequest
from cayu.tasks import InMemoryTaskStore, SessionWakeOutcome, deliver_session_wake
from cayu.tasks.session_wakes import SessionWakeNotContinued
from cayu.tools import SleepUntilTool, UserInputTool
from cayu.tools.base import ToolEffect
from cayu.tools.policy import (
    StaticToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
)
from cayu.tools.subagents import SubagentSpec, SubagentTool

_PAUSES = ["question", "wake"]
_CALLS: dict[str, tuple[str, dict[str, Any]]] = {
    "question": ("ask_user", {"question": "Which bug?"}),
    "wake": ("sleep_until", {"until": "2020-01-01T00:00:01Z"}),
}


class _Clock:
    """Stays before the wake's deadline until a test moves it."""

    def __init__(self) -> None:
        from datetime import UTC, datetime

        self.now = datetime(2020, 1, 1, tzinfo=UTC)

    def __call__(self):
        return self.now

    def reach_deadline(self) -> None:
        from datetime import timedelta

        self.now += timedelta(seconds=5)


class _Provider(ScriptedModelProvider):
    def __init__(self, pause: str, *, sibling: bool = False, then: str | None = None) -> None:
        super().__init__(response_factory=self._respond, name="fake")
        self._pause = pause
        self._sibling = sibling
        self._then = then

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("paused-input-provider")

    def _respond(self, request: ModelRequest) -> list[ModelStreamEvent]:
        text = "".join(getattr(part, "text", "") for part in request.messages[-1].content)
        if request.messages[-1].role == "tool" and self._then is not None:
            name, self._then = self._then, None
            return [
                ModelStreamEvent.tool_call(id="call-then", name=name, arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        if request.messages[-1].role == "tool" or text == "Carry on.":
            return [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]
        names = [tool["name"] for tool in request.tools]
        if "subagent" in names:
            calls = [("subagent", {"agent": "child", "task": "wait"})]
        else:
            calls = [_CALLS[self._pause]]
        if self._sibling:
            calls.append(("file_bug", {"title": "Crash on save"}))
        return [
            *(
                ModelStreamEvent.tool_call(id=f"call-{index}", name=name, arguments=arguments)
                for index, (name, arguments) in enumerate(calls)
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]


class _Reserve(_FileBug):
    """An idempotent tool a run may complete on."""

    def __init__(self) -> None:
        super().__init__()
        self.spec = self.spec.model_copy(
            update={"name": "reserve", "effect": ToolEffect.IDEMPOTENT}
        )


class _Decide(ToolPolicy):
    """A policy whose rule lives outside its identity, such as a list a person edits."""

    def __init__(self, decision: ToolPolicyDecision = ToolPolicyDecision.ALLOW) -> None:
        self.decision = decision

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("paused-input-policy")

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return ToolPolicyResult(decision=self.decision)


class _Work:
    """One application's durable state, reopened by each worker of a deploy."""

    def __init__(self, sessions, pause: str, *, sibling: bool = False) -> None:
        self.sessions, self.pause, self.sibling = sessions, pause, sibling
        # PostgreSQL tests of this module share one database.
        self.session_id = f"paused-{uuid4().hex}"
        self.clock = _Clock()
        self.tasks = InMemoryTaskStore(clock=self.clock)

    def app(
        self,
        *,
        tool: _FileBug | None = None,
        policy=None,
        profile_policy=None,
        child: bool = False,
        then: str | None = None,
    ) -> CayuApp:
        app = CayuApp(
            session_store=self.sessions,
            task_store=self.tasks,
            execution_profile_policy=profile_policy,
            enable_logging=False,
            clock=self.clock,
        )
        self.provider = _Provider(self.pause, sibling=self.sibling, then=then)
        app.register_provider(self.provider, default=True)
        tools = [UserInputTool(), SleepUntilTool(), tool or _FileBug(), _Reserve()]
        if child:
            app.register_agent(AgentSpec(name="child", model="fake-model"), tools=tools)
            tools = [
                SubagentTool(
                    app,
                    agents={"child": SubagentSpec(agent_name="child", mode="foreground")},
                    execution_profile_identity=_identity("upgraded-child"),
                )
            ]
        app.register_agent(
            AgentSpec(name="worker", model="fake-model"),
            tools=tools,
            tool_policy=policy or _Decide(),
        )
        return app

    async def start(self, app: CayuApp, **request: Any) -> None:
        await _collect(
            app.run(
                RunRequest(
                    agent_name="worker",
                    session_id=self.session_id,
                    messages=[Message.text("user", "Find the bug.")],
                    **request,
                )
            )
        )

    async def pending(self, session_id: str | None = None) -> dict[str, Any]:
        checkpoint = await self.sessions.load_checkpoint(session_id or self.session_id) or {}
        asleep = checkpoint.get("pending_wake")
        return checkpoint["pending_user_input"] if asleep is None else asleep["continuation"]

    async def proceed(self, app: CayuApp, session_id: str | None = None) -> list[Event]:
        """Answer the question or deliver the due wake, and return what that added."""

        session_id = session_id or self.session_id
        before = len(await self.sessions.load_events(session_id))
        pending = await self.pending(session_id)
        if self.pause == "question":
            await _collect(
                app.resolve_user_input(
                    UserInputResponse(
                        session_id=session_id, input_id=pending["input_id"], answer="The editor."
                    )
                )
            )
        else:
            outcome = await deliver_session_wake(
                app, session_id=session_id, wake_id=pending["input_id"]
            )
            assert outcome is SessionWakeOutcome.CONTINUED
        return (await self.sessions.load_events(session_id))[before:]

    async def results(self, session_id: str | None = None) -> list[ToolResultPart]:
        return [
            part
            for message in await self.sessions.load_transcript(session_id or self.session_id)
            for part in message.content
            if isinstance(part, ToolResultPart)
        ]


@contextlib.contextmanager
def _worker_lost_after_its_claim(monkeypatch) -> Iterator[None]:
    """Cut a continuation off once its claim, adoption included, is durable."""

    async def lost(**_kwargs):
        raise RuntimeError("The worker lost its database.")

    with monkeypatch.context() as patch:
        patch.setattr(_recovery_coordinator.PausedToolRound, "prepare", lost)
        yield


def _run(store_kind: str, tmp_path, request, exercise) -> None:
    async def scenario() -> None:
        store = _durable_store(store_kind, tmp_path, request)
        try:
            await exercise(store)
        finally:
            if not isinstance(store, InMemorySessionStore):
                await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("pause", _PAUSES)
@pytest.mark.parametrize("store_kind", ["memory", "sqlite", "postgres"])
def test_a_cayu_upgrade_continues_the_pause(
    monkeypatch, tmp_path, request, store_kind: str, pause: str
) -> None:
    async def exercise(store) -> None:
        work = _Work(store, pause)
        _use_cayu(monkeypatch, "0.15.0")
        await work.start(work.app())
        work.clock.reach_deadline()

        _use_cayu(monkeypatch, "0.16.0")
        app = work.app()
        events = await work.proceed(app)

        [decided] = _decided(events)
        assert decided.payload["decision"] == "adopted"
        assert decided.payload["policy_identity"] == "cayu:runtime-upgrade-adoption:v1"
        assert decided.payload["changed_component_classes"] == ["runtime"]
        assert decided.payload["actor"]["source"] == "system"
        session = await store.load(work.session_id)
        assert session is not None and session.status is SessionStatus.COMPLETED
        assert session.runtime_version == "0.16.0"
        assert (
            session.metadata[EXECUTION_PROFILE_METADATA_KEY]["expected"]
            == decided.payload["candidate_profile"]
        )
        assert len(await work.results()) == 1

        # The next turn already runs under the adopted profile, and a rollback moves back.
        async def next_turn(app: CayuApp) -> list[str]:
            request = ResumeRequest(
                session_id=work.session_id, messages=[Message.text("user", "Carry on.")]
            )
            added = await _collect(app.resume(request))
            assert added[-1].type == EventType.SESSION_COMPLETED
            return [event.payload["decision"] for event in _decided(added)]

        assert "adopted" not in await next_turn(app)
        _use_cayu(monkeypatch, "0.15.0")
        assert await next_turn(work.app()) == ["adopted"]

    _run(store_kind, tmp_path, request, exercise)


@pytest.mark.parametrize("pause", _PAUSES)
@pytest.mark.parametrize("store_kind", ["sqlite", "postgres"])
def test_a_continuation_lost_after_it_adopted_is_retried_once(
    monkeypatch, tmp_path, request, store_kind: str, pause: str
) -> None:
    async def exercise(store) -> None:
        work = _Work(store, pause, sibling=pause == "question")
        _use_cayu(monkeypatch, "0.15.0")
        await work.start(work.app())
        opened = await work.pending()
        work.clock.reach_deadline()
        _use_cayu(monkeypatch, "0.16.0")
        with (
            _worker_lost_after_its_claim(monkeypatch),
            contextlib.suppress(SessionWakeNotContinued),
        ):
            lost = await work.proceed(work.app())
            assert lost[-1].type == EventType.SESSION_INTERRUPTED
        assert (await store.load(work.session_id)).status is SessionStatus.INTERRUPTED
        # The pause still names the profile it opened under, as its receipts do.
        pending = await work.pending()
        assert pending["execution_profile_fingerprint"] == opened["execution_profile_fingerprint"]

        # Another upgrade meanwhile is one more adoption from there.
        _use_cayu(monkeypatch, "0.17.0")
        tool = _FileBug()
        events = await work.proceed(work.app(tool=tool))
        assert [event.payload["decision"] for event in _decided(events)] == ["adopted"]
        assert len(tool.calls) == (1 if pause == "question" else 0)
        assert len(await work.results()) == (2 if pause == "question" else 1)
        assert (await store.load(work.session_id)).status is SessionStatus.COMPLETED

    _run(store_kind, tmp_path, request, exercise)


@pytest.mark.parametrize("pause", _PAUSES)
def test_a_wait_refused_by_an_earlier_release_continues(monkeypatch, pause: str) -> None:
    """The release before this one closed the wake, then refused its continuation."""

    async def exercise() -> None:
        work = _Work(InMemorySessionStore(), pause)
        _use_cayu(monkeypatch, "0.15.0")
        await work.start(work.app())
        work.clock.reach_deadline()
        _use_cayu(monkeypatch, "0.16.0")
        refusing = work.app(profile_policy=_AdoptExplicitRequests())
        with pytest.raises(ExecutionProfileMismatchError):
            await work.proceed(refusing)
        checkpoint = await work.sessions.load_checkpoint(work.session_id)
        assert "pending_user_input" in checkpoint and "pending_wake" not in checkpoint

        events = await work.proceed(work.app())
        assert [event.payload["decision"] for event in _decided(events)] == ["adopted"]
        assert (await work.sessions.load(work.session_id)).status is SessionStatus.COMPLETED

    asyncio.run(exercise())


@pytest.mark.parametrize("pause", _PAUSES)
def test_only_cayus_own_change_is_adopted(monkeypatch, pause: str) -> None:
    async def exercise() -> None:
        work = _Work(InMemorySessionStore(), pause)
        _use_cayu(monkeypatch, "0.15.0")
        await work.start(work.app())
        work.clock.reach_deadline()
        _use_cayu(monkeypatch, "0.16.0")

        with pytest.raises(ExecutionProfileMismatchError) as changed_tool:
            await work.proceed(work.app(tool=_FileBug(behavior_version="2")))
        assert {item.value for item in changed_tool.value.changed_component_classes} == {
            "runtime",
            "tool_implementations",
        }

        # With an application policy the built-in rule is off, and the policy isn't asked:
        # what it could adopt without a request may need more than this claim does.
        policy = _AdoptExplicitRequests()
        with pytest.raises(ExecutionProfileMismatchError):
            await work.proceed(work.app(profile_policy=policy))
        assert policy.requests == []
        assert (await work.sessions.load(work.session_id)).status is SessionStatus.INTERRUPTED
        assert await work.results() == []
        assert _decided(await work.sessions.load_events(work.session_id))[1:] == []

        await work.proceed(work.app())
        assert (await work.sessions.load(work.session_id)).status is SessionStatus.COMPLETED

    asyncio.run(exercise())


def test_a_call_beside_the_question_must_still_be_allowed(monkeypatch) -> None:
    async def exercise() -> None:
        work = _Work(InMemorySessionStore(), "question", sibling=True)
        _use_cayu(monkeypatch, "0.15.0")
        await work.start(work.app())
        _use_cayu(monkeypatch, "0.16.0")
        tool = _FileBug()
        policy = _Decide(ToolPolicyDecision.DENY)
        with pytest.raises(ToolApprovalProfileAdoptionRefused, match="file_bug"):
            await work.proceed(work.app(tool=tool, policy=policy))
        assert tool.calls == [] and await work.results() == []
        await work.pending()

        policy.decision = ToolPolicyDecision.ALLOW
        await work.proceed(work.app(tool=tool, policy=policy))
        assert tool.calls == [{"title": "Crash on save"}]

    asyncio.run(exercise())


@pytest.mark.parametrize("pause", _PAUSES)
def test_a_pause_inside_a_subagent_continues(monkeypatch, pause: str) -> None:
    async def exercise() -> None:
        work = _Work(InMemorySessionStore(), pause)
        _use_cayu(monkeypatch, "0.15.0")
        await work.start(work.app(child=True))
        [child] = (
            await work.sessions.list_sessions(SessionQuery(parent_session_id=work.session_id))
        ).sessions
        work.clock.reach_deadline()
        _use_cayu(monkeypatch, "0.16.0")
        app = work.app(child=True)
        build = _foreground_child_checkpoint.post_action_continuation_for_close
        restarts: list[tuple[str, str]] = []

        def recorded(checkpoint, **arguments):
            marker = build(checkpoint, **arguments)
            active = active_invocation_execution_profile_from_checkpoint(checkpoint)
            if marker is not None and active is not None:
                restarts.append(
                    (
                        marker["pending_tool_round"]["execution_profile_fingerprint"],
                        active.profile.fingerprint,
                    )
                )
            return marker

        monkeypatch.setattr(
            _foreground_child_checkpoint, "post_action_continuation_for_close", recorded
        )
        await work.proceed(app, child.id)
        await app.aclose()
        # A process lost after the close restarts the child from this round, so it has to
        # name the profile the child now runs under.
        assert restarts and all(round_ == active for round_, active in restarts)
        assert (await work.sessions.load(child.id)).status is SessionStatus.COMPLETED
        # The parent's call that started the child is an external effect of the build that
        # made it, so this build doesn't continue the parent; nothing of it is lost.
        assert (await work.sessions.load(work.session_id)).status is SessionStatus.INTERRUPTED
        checkpoint = await work.sessions.load_checkpoint(work.session_id)
        assert "pending_tool_round" in checkpoint

    asyncio.run(exercise())


@pytest.mark.parametrize("pause", _PAUSES)
def test_the_runs_completion_policy_survives_the_adoption(monkeypatch, pause: str) -> None:
    """A tool the run completes on still ends the turn without another model call."""

    async def exercise() -> None:
        work = _Work(InMemorySessionStore(), pause)
        _use_cayu(monkeypatch, "0.15.0")
        await work.start(work.app(), tool_completion=ToolCompletionPolicy(tool_names=("reserve",)))
        work.clock.reach_deadline()
        _use_cayu(monkeypatch, "0.16.0")
        await work.proceed(work.app(then="reserve"))
        assert len(work.provider.requests) == 1
        assert (await work.sessions.load(work.session_id)).status is SessionStatus.COMPLETED

    asyncio.run(exercise())


@pytest.mark.parametrize("pause", _PAUSES)
def test_a_stop_between_the_claim_and_its_execution_wins(monkeypatch, pause: str) -> None:
    async def exercise() -> None:
        work = _Work(InMemorySessionStore(), pause)
        _use_cayu(monkeypatch, "0.15.0")
        await work.start(work.app())
        work.clock.reach_deadline()
        _use_cayu(monkeypatch, "0.16.0")
        app = work.app()
        admit = _recovery_coordinator.RecoveryCoordinator._admit_user_input_resolution_execution

        async def stopped_first(self, **arguments):
            await _collect(
                work.app().interrupt_session(
                    InterruptSessionRequest(session_id=work.session_id, reason="Stop.")
                )
            )
            return await admit(self, **arguments)

        monkeypatch.setattr(
            _recovery_coordinator.RecoveryCoordinator,
            "_admit_user_input_resolution_execution",
            stopped_first,
        )
        with contextlib.suppress(Exception):
            await work.proceed(app)
        assert work.provider.requests == [] and await work.results() == []
        session = await work.sessions.load(work.session_id)
        assert session.status in {SessionStatus.INTERRUPTING, SessionStatus.INTERRUPTED}
        assert "pending_user_input" not in (
            await work.sessions.load_checkpoint(work.session_id) or {}
        )

    asyncio.run(exercise())


def test_an_approval_keeps_the_runs_completion_policy_too(monkeypatch) -> None:
    async def exercise() -> None:
        store = InMemorySessionStore()

        def app() -> tuple[CayuApp, _Reporter]:
            built = CayuApp(session_store=store, enable_logging=False)
            provider = _Reporter()
            built.register_provider(provider, default=True)
            tool = _FileBug()
            tool.spec = tool.spec.model_copy(update={"effect": ToolEffect.IDEMPOTENT})
            built.register_agent(
                AgentSpec(name="reporter", model="fake-model"),
                tools=[tool],
                tool_policy=_AskFirst(),
            )
            return built, provider

        _use_cayu(monkeypatch, "0.15.0")
        events = await _collect(
            app()[0].run(
                RunRequest(
                    agent_name="reporter",
                    session_id="bug-report",
                    messages=[Message.text("user", "Save crashes the editor.")],
                    tool_completion=ToolCompletionPolicy(tool_names=("file_bug",)),
                )
            )
        )
        requested = next(e for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED)
        _use_cayu(monkeypatch, "0.16.0")
        upgraded, provider = app()
        events = await _collect(upgraded.resolve_tool_approval(_approve(requested.payload)))
        assert provider.requests == []
        assert events[-1].type == EventType.SESSION_COMPLETED

    asyncio.run(exercise())


def test_a_forks_simulated_calls_reach_no_policy_after_the_adoption(monkeypatch) -> None:
    asked: list[str] = []
    authorize = StaticToolPolicy.authorize
    deliver = tasks.deliver_session_wake

    async def recorded(self, request):
        asked.append(request.tool_name)
        return await authorize(self, request)

    async def upgraded_first(app, **arguments):
        _use_cayu(monkeypatch, "0.16.0")
        asked.clear()
        return await deliver(app, **arguments)

    _use_cayu(monkeypatch, "0.15.0")
    monkeypatch.setattr(StaticToolPolicy, "authorize", recorded)
    monkeypatch.setattr(tasks, "deliver_session_wake", upgraded_first)
    tools, outcomes, events = asyncio.run(_woken_fork(deny=()))
    assert outcomes == [SessionWakeOutcome.CONTINUED]
    assert "adopted" in [event.payload["decision"] for event in _decided(events)]
    assert not {"wire_funds", "post_journal"} & set(asked)
    assert tools["wire_funds"].calls == [] and tools["post_journal"].calls == []
