"""A queued dispatch to a session that was closed for good fails; one to a busy session waits."""

from __future__ import annotations

import asyncio
import sqlite3
from contextvars import Context
from uuid import uuid4

import pytest
from tests.core.test_dispatch import _dispatch_request
from tests.core.test_resume_deadline_admission import make_intent

from cayu import (
    AgentSpec,
    CayuApp,
    Event,
    EventType,
    Message,
    ResumeRequest,
    RunRequest,
    SessionStatus,
)
from cayu.approvals.tools import (
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import UserInputRecoveryRequest, UserInputResponse
from cayu.environments import Environment, EnvironmentSpec
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime._closed_refusals import says_closed
from cayu.sessions import InMemorySessionStore, SessionClosedConflict, SessionStatusConflict
from cayu.sessions._model_failover import ModelTarget
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.messaging import EnqueueSessionMessageRequest
from cayu.sessions.outside_content import OutsideContent, deliver_outside_content
from cayu.sessions.queries import SessionQuery
from cayu.storage import (
    PostgresSessionStore,
    PostgresTaskStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
)
from cayu.storage.migrations import SchemaMode
from cayu.tasks import InMemoryTaskStore, TaskStatus, TaskStoreDispatcher
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskClaimLost
from cayu.tools import (
    SubagentExecutionMode,
    SubagentSpec,
    SubagentTool,
    Tool,
    ToolEffect,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyResult,
    ToolSpec,
    UserInputTool,
)
from cayu.tools.exposure import ToolCapabilityCeiling

BACKENDS = ["memory", "sqlite", "postgres"]


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:closed-dispatch:{name}", behavior_version="1", implementation_version="1"
    )


# What the provider calls when it is asked to.
_CALLS = {
    "delegate": ("subagent", {"agent": "child", "task": "child work"}),
    "approve": ("post", {"ask": True}),
    "post": ("post", {"ask": False}),
    "ask": ("ask_user", {"question": "Which?"}),
}


class _Provider(ModelProvider):
    """Answers, unless the message asks it to wait or to start a child."""

    execution_profile_identity = _identity("provider")

    def __init__(self, name: str = "scripted") -> None:
        self.name = name
        self.waiting = asyncio.Event()
        self.answered: list[str] = []

    async def stream(self, request):
        text = str(request.messages[-1].content)
        if "wait" in text:
            self.waiting.set()
            await asyncio.Event().wait()
        call = next((call for asked, call in _CALLS.items() if asked in text), None)
        if call is not None:
            yield ModelStreamEvent.tool_call(id="call", name=call[0], arguments=call[1])
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        self.answered.append(text)
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _Post(Tool):
    spec = ToolSpec(
        name="post",
        description="Post something outside.",
        input_schema={"type": "object", "properties": {"ask": {"type": "boolean"}}},
        effect=ToolEffect.EXTERNAL,
        max_terminal_payload_bytes=4096,
        execution_profile_identity=_identity("post"),
    )

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def run(self, ctx, args):
        self.started.set()
        await asyncio.Event().wait()


class _AskBeforePosting(ToolPolicy):
    execution_profile_identity = _identity("policy")

    async def authorize(self, request):
        asks = request.tool_name == "post" and request.arguments["ask"]
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL if asks else ToolPolicyDecision.ALLOW,
            reason="Posting needs an approval.",
        )


def _closing(base: type) -> type:
    class Store(base):
        """Closes the session just before the admission of its next run."""

        invocation_lifecycle_command_version = 1
        close_first = None

        async def admit_session_invocation(self, session_id, *, admission):
            if self.close_first is not None:
                close, self.close_first = self.close_first, None
                # Another process does it, so none of this run's context is there.
                await asyncio.create_task(close(session_id), context=Context())
            return await super().admit_session_invocation(session_id, admission=admission)

    return Store


class _World:
    def __init__(self, sessions, tasks) -> None:
        self.sessions, self.tasks = sessions, tasks
        # The tests of a module share one PostgreSQL database. A queue of its own keeps what
        # a failed one left from the others.
        self.queue = f"dispatch-{uuid4().hex}"
        self.dispatcher = TaskStoreDispatcher(tasks, task_type=self.queue)
        self.provider = _Provider()
        self.post = _Post()
        self.app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            dispatcher=self.dispatcher,
            enable_logging=False,
        )
        self.other = _Provider("other")
        self.box = Environment(
            EnvironmentSpec(name="box", execution_profile_identity=_identity("box"))
        )
        self.app.register_provider(self.provider, default=True)
        self.app.register_provider(self.other)
        self.app.register_environment(self.box)
        self.app.register_agent(
            AgentSpec(name="other", model="scripted-model", provider_name="other")
        )
        self.app.register_agent(AgentSpec(name="child", model="scripted-model"))
        subagent = SubagentTool(
            self.app,
            agents={"child": SubagentSpec(agent_name="child", mode=SubagentExecutionMode.DURABLE)},
            execution_profile_identity=_identity("subagent"),
        )
        self.tools = [subagent, UserInputTool(), self.post]
        self.app.register_agent(
            AgentSpec(name="root", model="scripted-model"),
            tools=self.tools,
            tool_policy=_AskBeforePosting(),
        )

    async def run(self, session_id: str, text: str, agent_name: str = "root", **options) -> None:
        messages = [Message.text("user", text)]
        request = RunRequest(
            agent_name=agent_name, session_id=session_id, messages=messages, **options
        )
        async for _ in self.app.run(request):
            pass

    async def cut_off(self, session_id: str, text: str = "wait", **options) -> None:
        self.provider.waiting.clear()
        running = asyncio.create_task(self.run(session_id, text, **options))
        await (self.post.started if text == "post" else self.provider.waiting).wait()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)

    async def close(self, session_id: str) -> None:
        await self.app.close_session(session_id, reason="Not wanted.")

    async def step(self):
        return await self.dispatcher.process_next(self.app, worker_id="worker")

    async def task(self, handle):
        return await self.tasks.load_task(handle.metadata["queue_task_id"])


@pytest.fixture
def unique():
    run = uuid4().hex
    return lambda name: f"{name}-{run}"


@pytest.fixture
def world(request, sqlite_resources):
    def run(scenario, backend):
        async def main():
            async with sqlite_resources as resources:
                if backend == "memory":
                    stores = InMemorySessionStore(), InMemoryTaskStore()
                elif backend == "sqlite":
                    path = resources.path("closed.sqlite")
                    stores = SQLiteSessionStore(path), SQLiteTaskStore(path)
                    for store in stores:
                        resources.own(store)
                else:
                    dsn = request.getfixturevalue("postgres_dsn")
                    options = {"min_size": 1, "max_size": 2, "schema_mode": SchemaMode.CREATE}
                    stores = (
                        PostgresSessionStore(dsn, **options),
                        PostgresTaskStore(dsn, **options),
                    )
                stores[0].__class__ = _closing(type(stores[0]))
                try:
                    await scenario(_World(*stores))
                finally:
                    if backend == "postgres":
                        for store in stores:
                            await store.close()

        asyncio.run(asyncio.wait_for(main(), 300))

    return run


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("when", ["before the claim", "after the claim"])
def test_a_dispatch_to_a_closed_session_fails_once_and_the_next_one_runs(
    when, backend, world, unique
) -> None:
    async def scenario(world):
        closed, open_ = unique("closed"), unique("open")
        await world.run(open_, "hello")
        await world.cut_off(closed)
        first = await world.app.dispatch(_dispatch_request(closed, unique("first")))
        behind = await world.app.dispatch(_dispatch_request(open_, unique("behind")))
        if when == "before the claim":
            await world.close(closed)
        else:
            world.sessions.close_first = world.close
        answered = len(world.provider.answered)
        assert (await world.step()).status.value == "failed"
        refused = await world.task(first)
        assert refused.status is TaskStatus.FAILED
        assert refused.error["error_type"] == "SessionClosedConflict"
        assert "closed for good" in refused.error["error"]
        assert (await world.sessions.load(closed)).status is SessionStatus.FAILED
        assert (await world.step()).dispatch_id == behind.dispatch_id
        assert (await world.task(behind)).status is TaskStatus.COMPLETED
        assert len(world.provider.answered) == answered + 1
        assert await world.step() is None

    world(scenario, backend)


DECIDED = EventType.SESSION_EXECUTION_PROFILE_DECIDED
REJECTED = EventType.SESSION_EXECUTION_PROFILE_REJECTED
# What the worker that claims the dispatch lacks, or has changed, since it was queued.
CHANGES = ["agent", "provider", "tool", "discovery", "policy", "environment", "target"]


def _changed(world, change):
    app = CayuApp(
        session_store=world.sessions,
        task_store=world.tasks,
        dispatcher=world.dispatcher,
        enable_logging=False,
    )
    app.register_provider(world.other, default=True)
    app.register_agent(AgentSpec(name="other", model="scripted-model", provider_name="other"))
    if change != "provider":
        app.register_provider(world.provider)
    if change != "agent":
        app.register_agent(
            AgentSpec(name="root", model="scripted-model"),
            tools=[] if change == "tool" else world.tools,
            tool_policy=None if change == "policy" else _AskBeforePosting(),
            tool_discovery_mode="search_tools" if change == "discovery" else None,
        )
    if change != "environment":
        app.register_environment(world.box)
    return app


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("change", CHANGES)
def test_a_closed_session_fails_its_dispatch_on_a_worker_that_changed(
    change, backend, world, unique
) -> None:
    async def scenario(world):
        closed, open_ = unique("closed"), unique("open")
        await world.run(open_, "hello", agent_name="other")
        await world.cut_off(closed, environment_name="box")
        first = _dispatch_request(closed, unique("first")).model_copy(
            update={
                "tool_capability_ceiling": ToolCapabilityCeiling(tool_names=("post",)),
                "target": (
                    ModelTarget(provider_name="gone", model="gone") if change == "target" else None
                ),
            }
        )
        if change == "target":
            world.app.register_provider(_Provider("gone"))
        first = await world.app.dispatch(first)
        # With a ceiling too, so that both wait in the same queue.
        behind = _dispatch_request(open_, unique("behind")).model_copy(
            update={"tool_capability_ceiling": ToolCapabilityCeiling()}
        )
        behind = await world.app.dispatch(behind)
        await world.close(closed)
        world.app = _changed(world, change)
        assert (await world.step()).status.value == "failed"
        refused = await world.task(first)
        assert refused.status is TaskStatus.FAILED
        assert refused.error["error_type"] == "SessionClosedConflict"
        assert (await world.step()).dispatch_id == behind.dispatch_id
        assert (await world.task(behind)).status is TaskStatus.COMPLETED

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("read", ["before the refusal", "is it closed", "is the dispatch valid"])
def test_a_worker_stopped_during_a_read_of_the_dispatch_waits_for_it_only(
    read, backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        closed, open_ = unique("closed"), unique("open")
        await world.run(open_, "hello", agent_name="other")
        await world.cut_off(closed, environment_name="box")
        first = await world.app.dispatch(_dispatch_request(closed, unique("first")))
        behind = await world.app.dispatch(_dispatch_request(open_, unique("behind")))
        await world.close(closed)
        world.app = _changed(world, "agent")
        coordinator = world.app._queued_dispatch_coordinator
        owner, name = {
            "before the refusal": (coordinator, "_load_session_snapshot"),
            "is it closed": (world.app, "_resolve_public_session_authority"),
            "is the dispatch valid": (world.app, "_queued_dispatch_settlement_state"),
        }[read]
        call, execute = getattr(owner, name), coordinator.execute
        at, go = asyncio.Event(), asyncio.Event()

        async def held(*args, **kwargs):
            if not at.is_set():
                at.set()
                await go.wait()
            return await call(*args, **kwargs)

        def begun(envelope):
            # The dispatcher makes the same reads before this, and those a stop ends.
            monkeypatch.setattr(owner, name, held)
            return execute(envelope)

        monkeypatch.setattr(coordinator, "execute", begun)
        worker = asyncio.create_task(world.step())
        await at.wait()
        worker.cancel()
        # A stopped worker lets the dispatch it began come to its own end.
        assert not (await asyncio.wait({worker}, timeout=0.2))[0]
        go.set()
        with pytest.raises(asyncio.CancelledError):
            await worker
        assert (await world.task(first)).status is TaskStatus.CANCELLED
        assert (await world.step()).dispatch_id == behind.dispatch_id
        assert (await world.task(behind)).status is TaskStatus.COMPLETED

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("change", ["nothing", *CHANGES])
def test_a_resume_says_closed_after_any_refusal_and_repeats_a_decision(
    change, backend, world, unique
) -> None:
    async def scenario(world):
        open_, closed, decided = unique("open"), unique("closed"), unique("decided")
        ceiling = ToolCapabilityCeiling(tool_names=("ask_user", "post"))
        if change == "target":
            world.app.register_provider(_Provider("gone"))

        async def resume(name, key, text="ask", target=None):
            request = ResumeRequest(
                session_id=name,
                messages=[Message.text("user", text)],
                tool_capability_ceiling=ceiling,
                profile_adoption=make_intent(key),
                target=target,
            )
            return await _drain(world.app.resume(request))

        for name in (open_, closed, decided):
            await world.cut_off(name, environment_name="box", tool_capability_ceiling=ceiling)
        await resume(decided, "known")
        await world.close(closed)
        await world.close(decided)
        before = {name: await world.sessions.load_events(name) for name in (closed, decided)}
        world.app = _changed(world, change)
        target = ModelTarget(provider_name="gone", model="gone") if change == "target" else None

        cause = SessionStatusConflict
        if change == "nothing":
            await resume(open_, "new")
        else:
            with pytest.raises(Exception) as on_open:
                await resume(open_, "new", target=target)
            assert not isinstance(on_open.value, SessionClosedConflict)
            cause = type(on_open.value)
        with pytest.raises(SessionClosedConflict) as on_closed:
            await resume(closed, "new", target=target)
        if change != "nothing":
            assert type(on_closed.value.__cause__) is cause

        # Repeating the decision needs the application that made it, on any session.
        if change in ("nothing", "target"):
            [repeated] = await resume(decided, "known")
            assert repeated.type == DECIDED
        else:
            with pytest.raises(SessionClosedConflict):
                await resume(decided, "known")
        with pytest.raises(SessionClosedConflict):
            await resume(decided, "known", text="something else")
        for name, events in before.items():
            added = (await world.sessions.load_events(name))[len(events) :]
            # A changed profile is recorded as refused, on a closed session too.
            assert {event.type for event in added} <= {REJECTED}

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dispatch_to_a_busy_session_still_waits(backend, world, unique) -> None:
    async def scenario(world):
        name = unique("busy")
        await world.run(name, "hello")
        queued = await world.app.dispatch(_dispatch_request(name, unique("first")))
        messages = [Message.text("user", "wait")]

        async def resume():
            async for _ in world.app.resume(ResumeRequest(session_id=name, messages=messages)):
                pass

        running = asyncio.create_task(resume())
        await world.provider.waiting.wait()
        try:
            assert (await world.step()).status.value == "submitted"
            assert (await world.task(queued)).status is TaskStatus.PENDING
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
        assert (await world.step()).status.value == "completed"
        assert (await world.task(queued)).status is TaskStatus.COMPLETED

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("when", ["before the claim", "after the claim"])
def test_a_prepared_child_that_was_closed_fails(when, backend, world, unique) -> None:
    async def scenario(world):
        await world.run(unique("parent"), "delegate")
        [child] = (
            await world.sessions.list_sessions(SessionQuery(parent_session_id=unique("parent")))
        ).sessions
        [task] = [
            task
            for task in await world.tasks.list_tasks(TaskQuery(status=TaskStatus.PENDING))
            if child.id in str(task.input)
        ]
        if when == "before the claim":
            await world.close(child.id)
        else:
            world.sessions.close_first = world.close
        assert (await world.step()).status.value == "failed"
        refused = await world.tasks.load_task(task.id)
        assert refused.status is TaskStatus.FAILED
        assert refused.error["error_type"] == "SessionClosedConflict"
        assert await world.step() is None

    world(scenario, backend)


async def _drain(stream):
    return [event async for event in stream]


def _messages(*, admit_idle):
    async def message(world, name, _gate):
        request = EnqueueSessionMessageRequest(
            session_id=name,
            idempotency_key="more",
            content="More.",
            delivery_mode="on_idle",
            admit_idle=admit_idle,
        )
        await world.app.enqueue_session_message(request)

    return message


async def _resumes(world, name, _gate):
    messages = [Message.text("user", "more")]
    await _drain(world.app.resume(ResumeRequest(session_id=name, messages=messages)))


async def _resumes_after_a_change(world, name, gate):
    changed = CayuApp(session_store=world.sessions, enable_logging=False)
    changed.register_provider(world.provider, default=True)
    changed.register_agent(AgentSpec(name="root", model="scripted-model", system_prompt="New."))
    messages = [Message.text("user", "more")]
    await _drain(changed.resume(ResumeRequest(session_id=name, messages=messages)))


async def _delivers(world, name, _gate):
    content = OutsideContent(session_id=name, key="mail", title="A mail", data={"a": 1})
    await deliver_outside_content(world.app, content)


def _approval_ids(gate):
    names = ("approval_id", "tool_round_id", "tool_call_id")
    return {name: gate.get(name, "gone") for name in names}


async def _approves(world, name, gate):
    ids = _approval_ids(gate)
    request = ToolApprovalRequest(session_id=name, decision="approve", **ids)
    await _drain(world.app.resolve_tool_approval(request))


async def _answers(world, name, gate):
    input_id = gate.get("input_id", "gone")
    answer = UserInputResponse(session_id=name, input_id=input_id, answer="Blue.")
    await _drain(world.app.resolve_user_input(answer))


_HAPPENED = {"outcome": ToolApprovalRecoveryOutcome.COMPLETED, "message": "It was posted."}


async def _recovers_an_approval(world, name, gate):
    request = ToolApprovalRecoveryRequest(session_id=name, **_approval_ids(gate), **_HAPPENED)
    await _drain(world.app.recover_tool_approval(request))


async def _recovers_an_answer(world, name, gate):
    input_id = gate.get("input_id", "gone")
    request = UserInputRecoveryRequest(
        session_id=name, input_id=input_id, answer="Blue.", tool_call_id="call", **_HAPPENED
    )
    await _drain(world.app.recover_user_input(request))


async def _closed(world, name, text):
    """Close a session that waits for a person or was cut off, and return what it waited for."""
    if text == "wait":
        await world.cut_off(name)
    else:
        await world.run(name, text)
    records = await world.sessions.query_events(EventQuery(session_id=name))
    await world.close(name)
    gates = {"approval_id", "input_id"}
    return next((r.event.payload for r in records if gates & r.event.payload.keys()), {})


async def _abandoned(world, name, _text):
    """Abandon a session whose external call has an unknown outcome."""
    await world.cut_off(name, "post")
    await world.app.abandon_session(name)
    return {}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("entrance", ["an answer", "a denial", "a message"])
def test_a_closed_session_still_repeats_what_it_already_took(
    entrance, backend, world, unique
) -> None:
    async def scenario(world):
        name = unique("closed")
        if entrance == "a message":
            await world.cut_off(name)
        else:
            await world.run(name, "ask" if entrance == "an answer" else "approve")
        records = await world.sessions.query_events(EventQuery(session_id=name))
        gates = {"approval_id", "input_id"}
        gate = next((r.event.payload for r in records if gates & r.event.payload.keys()), {})

        async def take(text):
            if entrance == "a message":
                return await world.app.enqueue_session_message(
                    EnqueueSessionMessageRequest(
                        session_id=name,
                        idempotency_key="one",
                        content=text,
                        delivery_mode="on_idle",
                        admit_idle=True,
                    )
                )
            if entrance == "an answer":
                answer = UserInputResponse(session_id=name, input_id=gate["input_id"], answer=text)
                stream = world.app.resolve_user_input(answer)
            else:
                denial = ToolApprovalRequest(
                    session_id=name, decision="deny", reason=text, **_approval_ids(gate)
                )
                stream = world.app.resolve_tool_approval(denial)
            return [event.type for event in await _drain(stream)]

        if entrance == "a message":
            await take("wait")
        else:
            running = asyncio.create_task(take("wait"))
            await world.provider.waiting.wait()
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
        while_open = await take("wait")
        await world.close(name)
        before = await world.sessions.load_events(name)
        repeated = await take("wait")
        if entrance != "a message":
            assert repeated == while_open
        # The queue says that its key was used, as it does for an open session.
        conflict = ValueError if entrance == "a message" else SessionClosedConflict
        with pytest.raises(conflict):
            await take("wait, something else")
        assert await world.sessions.load_events(name) == before

    world(scenario, backend)


class _Closed:
    """An application whose every session is closed for good, if its store answers."""

    def __init__(self, lookup: Exception | None = None) -> None:
        self.session_store, self.lookup, self.lookups = self, lookup, 0

    async def _resolve_public_session_authority(self, session_id):
        return session_id, None

    async def load_checkpoint(self, session_id):
        self.lookups += 1
        if self.lookup is not None:
            raise self.lookup
        return {"abandoned_session": {}}


@pytest.mark.parametrize(
    ("raised", "started", "lookup", "says"),
    [
        pytest.param(RuntimeError("No tool."), False, None, SessionClosedConflict, id="refusal"),
        pytest.param(RuntimeError("Broke."), True, None, RuntimeError, id="after the start"),
        pytest.param(ValueError("No."), False, OSError("Lost."), ValueError, id="failed lookup"),
        pytest.param(sqlite3.OperationalError("Locked."), False, None, None, id="store"),
        pytest.param(ConnectionError("Gone."), False, None, None, id="connection"),
        pytest.param(PermissionError("Not yours."), False, None, None, id="no access"),
        pytest.param(TaskClaimLost("Taken."), False, None, None, id="lost claim"),
        pytest.param(asyncio.CancelledError(), False, None, None, id="cancel"),
    ],
)
def test_only_a_refusal_before_the_start_is_asked_about(raised, started, lookup, says) -> None:
    async def entrance(_app, _request):
        if started:
            yield Event(type=EventType.INTERACTION_STARTED, session_id="one")
        raise raised
        yield

    async def scenario():
        app = _Closed(lookup)
        messages = [Message.text("user", "more")]
        request = ResumeRequest(session_id="one", messages=messages)
        with pytest.raises(BaseException) as error:
            await _drain(says_closed(entrance)(app, request))
        assert app.lookups == (says is not None and not started)
        if says is SessionClosedConflict:
            assert type(error.value) is says and error.value.__cause__ is raised
        else:
            assert error.value is raised

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("end", [_closed, _abandoned])
@pytest.mark.parametrize(
    ("enter", "waits_for"),
    [
        pytest.param(_resumes, "wait", id="resume"),
        pytest.param(_resumes_after_a_change, "wait", id="resume after a change"),
        pytest.param(_messages(admit_idle=False), "wait", id="message"),
        pytest.param(_messages(admit_idle=True), "wait", id="message when idle"),
        pytest.param(_delivers, "wait", id="outside content"),
        pytest.param(_approves, "approve", id="approval"),
        pytest.param(_answers, "ask", id="user input"),
        pytest.param(_recovers_an_approval, "approve", id="approval recovery"),
        pytest.param(_recovers_an_answer, "ask", id="user input recovery"),
    ],
)
def test_every_entrance_says_that_the_session_is_closed(
    enter, waits_for, end, backend, world, unique
) -> None:
    async def scenario(world):
        name = unique("closed")
        gate = await end(world, name, waits_for)
        assert bool(gate) is (end is _closed and waits_for != "wait")
        assert "abandoned_session" in await world.sessions.load_checkpoint(name)
        with pytest.raises(SessionClosedConflict):
            await enter(world, name, gate)

    world(scenario, backend)


def _unchanged(session, checkpoint):
    return checkpoint


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_store_says_closed_before_it_says_which_status_it_has(backend, world, unique) -> None:
    waiting = {SessionStatus.PENDING, SessionStatus.INTERRUPTED}

    async def scenario(world):
        store = world.sessions

        async def refusals(name):
            for change in (
                store.transition_status(
                    name, from_statuses=waiting, to_status=SessionStatus.RUNNING
                ),
                store.transition_status_and_checkpoint(
                    name,
                    from_statuses=waiting,
                    to_status=SessionStatus.RUNNING,
                    checkpoint_transform=_unchanged,
                ),
                store.fence_run_and_transform_checkpoint(
                    name, statuses=waiting, checkpoint_transform=_unchanged
                ),
            ):
                with pytest.raises(SessionStatusConflict) as refused:
                    await change
                yield refused.type

        closed, completed = unique("closed"), unique("completed")
        await world.cut_off(closed)
        await world.close(closed)
        await world.run(completed, "hello")
        assert [kind async for kind in refusals(closed)] == [SessionClosedConflict] * 3
        assert [kind async for kind in refusals(completed)] == [SessionStatusConflict] * 3

    world(scenario, backend)
