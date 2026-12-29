"""Queued dispatches below a closed ancestor fail once; manual resume and forks go on."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any
from uuid import uuid4

import pytest
from pydantic import SecretStr

from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    ResumeRequest,
    RunRequest,
    SessionStatus,
)
from cayu.budgets import RunLimits
from cayu.context.base import (
    CheckpointCompactionContextPolicy,
    CompactionRequest,
    CompactionResult,
    ContextCompactor,
)
from cayu.environments import Environment, EnvironmentSpec
from cayu.providers import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.sessions import (
    ForkSessionRequest,
    InMemorySessionStore,
    Session,
    SessionStore,
    run_once,
    run_once_attempt_id,
)
from cayu.sessions._abandonment_checkpoint import (
    ABANDONED_SESSION_CHECKPOINT_KEY,
    abandonment_checkpoint_publication,
)
from cayu.sessions._terminal_evidence import QueuedDispatchTerminalReceiptQuery
from cayu.sessions.queries import SessionQuery
from cayu.storage import (
    PostgresSessionStore,
    PostgresTaskStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
)
from cayu.storage.migrations import SchemaMode
from cayu.tasks import (
    DispatchHandle,
    DispatchRequest,
    DispatchStatus,
    InMemoryTaskStore,
    Task,
    TaskStatus,
    TaskStore,
    TaskStoreDispatcher,
)
from cayu.tasks.dispatch import _QueuedDispatchEnvelope
from cayu.tasks.queries import TaskQuery
from cayu.tools import (
    SubagentExecutionMode,
    SubagentSpec,
    SubagentTool,
    Tool,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.vaults.redaction import SecretRedactor

BACKENDS = ["memory", "sqlite", "postgres"]
SEED = "Checked first half. Next: finish remaining items."


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:closed-ancestor-dispatch:{name}",
        behavior_version="1",
        implementation_version="1",
    )


class _SummaryCompactor(ContextCompactor):
    def provider_budget_identity(self, session: Session) -> tuple[str, str] | None:
        del session
        return None

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("compactor")

    async def compact(self, request: CompactionRequest) -> CompactionResult:
        summary = "summary"
        if request.existing_summary is not None:
            summary = f"{request.existing_summary}; {summary}"
        return CompactionResult(
            summary=summary,
            covered_message_count=len(request.messages),
            represented_existing_summary_sha256=(
                hashlib.sha256(request.existing_summary.encode("utf-8")).hexdigest()
                if request.existing_summary is not None
                else None
            ),
        )


def _rollover_policy() -> CheckpointCompactionContextPolicy:
    return CheckpointCompactionContextPolicy(
        compactor=_SummaryCompactor(),
        max_user_turns=1,
        compact_after_messages=3,
    )


class _ScriptedProvider(ModelProvider):
    """Drives deterministic model responses, waits, failures, and tool calls."""

    execution_profile_identity = _identity("provider")

    def __init__(self, name: str = "scripted") -> None:
        self.name = name
        self.waiting = asyncio.Event()
        self.calls: list[str] = []

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelStreamEvent, None]:
        last = request.messages[-1]
        text = str(last.content)
        self.calls.append(text)
        if "wait" in text:
            self.waiting.set()
            await asyncio.Event().wait()
        if "fail-now" in text:
            raise RuntimeError("Scripted provider failure.")
        if "post-block" in text:
            yield ModelStreamEvent.tool_call(id="call-post", name="post", arguments={})
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        if "post-step" in text or (last.role == "tool" and "step-done" in text):
            yield ModelStreamEvent.tool_call(
                id=f"call-step-{len(self.calls)}",
                name="step_tool",
                arguments={},
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        if "delegate" in text:
            yield ModelStreamEvent.tool_call(
                id="call-sub",
                name="subagent",
                arguments={"agent": "child", "task": "child work"},
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _PostTool(Tool):
    spec = ToolSpec(
        name="post",
        description="External side effect that blocks until cancelled.",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.EXTERNAL,
        max_terminal_payload_bytes=4096,
        execution_profile_identity=_identity("post"),
    )

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.started.set()
        await asyncio.Event().wait()
        return ToolResult(content="posted")


class _StepTool(Tool):
    spec = ToolSpec(
        name="step_tool",
        description="Local step tool to trip RunLimits cleanly.",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.NONE,
        max_terminal_payload_bytes=4096,
        execution_profile_identity=_identity("step_tool"),
    )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content="step-done")


class _TrackingMemorySessionStore(InMemorySessionStore):
    """Memory store that can inject one checkpoint read error or record reads."""

    invocation_lifecycle_command_version = 1

    def __init__(
        self, *, public_authority_alias_codec: PublicAuthorityAliasCodec | None = None
    ) -> None:
        super().__init__(public_authority_alias_codec=public_authority_alias_codec)
        self.fail_checkpoint_for: str | None = None
        self.recording_reads = False
        self.recorded_reads: list[tuple[str, str]] = []

    async def load(self, session_id: str) -> Session | None:
        if self.recording_reads:
            self.recorded_reads.append(("load", session_id))
        return await super().load(session_id)

    async def load_checkpoint(self, session_id: str) -> dict[str, Any] | None:
        if self.recording_reads:
            self.recorded_reads.append(("load_checkpoint", session_id))
        if self.fail_checkpoint_for == session_id:
            self.fail_checkpoint_for = None
            raise ConnectionError("Transient store outage.")
        return await super().load_checkpoint(session_id)


def _build_app(
    sessions: SessionStore,
    tasks: TaskStore,
    dispatcher: TaskStoreDispatcher,
    *,
    provider: _ScriptedProvider,
    other_provider: _ScriptedProvider,
    post: _PostTool,
    step_tool: _StepTool,
    box: Environment,
    secret_redactor: SecretRedactor | None = None,
) -> CayuApp:
    app = CayuApp(
        session_store=sessions,
        task_store=tasks,
        dispatcher=dispatcher,
        enable_logging=False,
        secret_redactor=secret_redactor,
    )
    app.register_provider(provider, default=True)
    app.register_provider(other_provider)
    app.register_environment(box)
    app.register_agent(AgentSpec(name="other", model="scripted-model", provider_name="other"))
    app.register_agent(
        AgentSpec(name="child", model="scripted-model"),
        context_policy=_rollover_policy(),
    )
    subagent_tool = SubagentTool(
        app,
        agents={"child": SubagentSpec(agent_name="child", mode=SubagentExecutionMode.DURABLE)},
        execution_profile_identity=_identity("subagent"),
    )
    app.register_agent(
        AgentSpec(name="root", model="scripted-model"),
        tools=[subagent_tool, post, step_tool],
        context_policy=_rollover_policy(),
    )
    return app


class _World:
    def __init__(
        self,
        sessions: SessionStore,
        tasks: TaskStore,
        *,
        secret_redactor: SecretRedactor | None = None,
    ) -> None:
        self.sessions = sessions
        self.tasks = tasks
        self.queue = f"dispatch-ancestor-{uuid4().hex}"
        self.dispatcher = TaskStoreDispatcher(tasks, task_type=self.queue)
        self.provider = _ScriptedProvider()
        self.other_provider = _ScriptedProvider("other")
        self.post = _PostTool()
        self.step_tool = _StepTool()
        self.box = Environment(
            EnvironmentSpec(name="box", execution_profile_identity=_identity("box"))
        )
        self.app = _build_app(
            sessions,
            tasks,
            self.dispatcher,
            provider=self.provider,
            other_provider=self.other_provider,
            post=self.post,
            step_tool=self.step_tool,
            box=self.box,
            secret_redactor=secret_redactor,
        )

    def clone_app(self, *, secret_redactor: SecretRedactor | None = None) -> CayuApp:
        return _build_app(
            self.sessions,
            self.tasks,
            self.dispatcher,
            provider=self.provider,
            other_provider=self.other_provider,
            post=self.post,
            step_tool=self.step_tool,
            box=self.box,
            secret_redactor=secret_redactor,
        )

    async def run(
        self,
        session_id: str,
        text: str,
        *,
        agent_name: str = "root",
        parent_session_id: str | None = None,
        environment_name: str | None = None,
        limits: RunLimits | None = None,
    ) -> None:
        request = RunRequest(
            agent_name=agent_name,
            session_id=session_id,
            messages=[Message.text("user", text)],
            parent_session_id=parent_session_id,
            environment_name=environment_name,
            limits=limits if limits is not None else RunLimits(),
        )
        async for _ in self.app.run(request):
            pass

    async def cut_off(self, session_id: str, text: str = "wait") -> None:
        self.provider.waiting.clear()
        self.post.started.clear()
        running = asyncio.create_task(self.run(session_id, text))
        gate = self.post.started if text == "post-block" else self.provider.waiting
        ready = asyncio.create_task(gate.wait())
        done, _ = await asyncio.wait({ready, running}, return_when=asyncio.FIRST_COMPLETED)
        if running in done:
            ready.cancel()
            await running
            raise AssertionError("cut_off run finished before hitting the wait gate.")
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)

    async def cut_off_resume(self, session_id: str, text: str = "wait") -> None:
        self.provider.waiting.clear()
        running = asyncio.create_task(self.resume(session_id, text))
        ready = asyncio.create_task(self.provider.waiting.wait())
        done, _ = await asyncio.wait({ready, running}, return_when=asyncio.FIRST_COMPLETED)
        if running in done:
            ready.cancel()
            await running
            raise AssertionError("cut_off_resume finished before hitting the wait gate.")
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)

    async def resume(self, session_id: str, text: str = "manual continue") -> None:
        request = ResumeRequest(
            session_id=session_id,
            messages=[Message.text("user", text)],
        )
        async for _ in self.app.resume(request):
            pass

    async def enqueue(
        self,
        session_id: str,
        dispatch_id: str,
        text: str = "queued continue",
        *,
        app: CayuApp | None = None,
    ) -> DispatchHandle:
        request = DispatchRequest(
            session_id=session_id,
            dispatch_id=dispatch_id,
            messages=[Message.text("user", text)],
        )
        return await (app or self.app).dispatch(request)

    async def step(self, app: CayuApp | None = None) -> DispatchHandle | None:
        return await self.dispatcher.process_next(app or self.app, worker_id="worker")

    async def task(self, handle: DispatchHandle) -> Task:
        task_id = handle.metadata["queue_task_id"]
        assert isinstance(task_id, str)
        loaded = await self.tasks.load_task(task_id)
        assert loaded is not None
        return loaded


def _run_world(
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
    backend: str,
    scenario: Callable[[_World], Awaitable[None]],
    *,
    codec: PublicAuthorityAliasCodec | None = None,
    secret_redactor: SecretRedactor | None = None,
    tracking_memory_store: bool = False,
) -> None:
    async def main() -> None:
        async with sqlite_resources as resources:
            sessions: SessionStore
            tasks: TaskStore
            if backend == "memory":
                sessions = (
                    _TrackingMemorySessionStore(public_authority_alias_codec=codec)
                    if tracking_memory_store
                    else InMemorySessionStore(public_authority_alias_codec=codec)
                )
                tasks = InMemoryTaskStore()
            elif backend == "sqlite":
                path = resources.path("closed-ancestor.sqlite")
                sessions = SQLiteSessionStore(path, public_authority_alias_codec=codec)
                tasks = SQLiteTaskStore(path)
                resources.own(sessions)
                resources.own(tasks)
            else:
                dsn = request.getfixturevalue("postgres_dsn")
                sessions = PostgresSessionStore(
                    dsn,
                    min_size=1,
                    max_size=2,
                    schema_mode=SchemaMode.CREATE,
                    public_authority_alias_codec=codec,
                )
                tasks = PostgresTaskStore(
                    dsn,
                    min_size=1,
                    max_size=2,
                    schema_mode=SchemaMode.CREATE,
                )
            try:
                await scenario(_World(sessions, tasks, secret_redactor=secret_redactor))
            finally:
                if isinstance(sessions, PostgresSessionStore):
                    await sessions.close()
                if isinstance(tasks, PostgresTaskStore):
                    await tasks.close()

    asyncio.run(asyncio.wait_for(main(), 300))


def _unique() -> Callable[[str], str]:
    suffix = uuid4().hex
    return lambda name: f"{name}-{suffix}"


async def _prepare_parent_for_closer(world: _World, parent: str, closer: str) -> None:
    if closer == "close_session":
        await world.cut_off(parent, "wait")
    elif closer == "abandon_session":
        await world.cut_off(parent, "post-block")
    elif closer in {"run_once", "roll_over_failed"}:
        await world.run(parent, "fail-now")
        loaded = await world.sessions.load(parent)
        assert loaded is not None and loaded.status is SessionStatus.FAILED
    elif closer == "roll_over_interrupted":
        await world.run(parent, "post-step", limits=RunLimits(max_tool_calls=1))
        loaded = await world.sessions.load(parent)
        assert loaded is not None and loaded.status is SessionStatus.INTERRUPTED
    else:
        raise AssertionError(f"Unknown closer: {closer}")


async def _close_parent(world: _World, parent: str, closer: str) -> str | None:
    if closer == "close_session":
        await world.app.close_session(parent, reason="No longer needed.")
        return None
    if closer == "abandon_session":
        await world.app.abandon_session(parent)
        return None
    if closer == "run_once":
        outcome = await run_once(
            world.app,
            RunRequest(
                agent_name="root",
                session_id=parent,
                messages=[Message.text("user", "ok")],
            ),
            attempts=2,
        )
        expected_next = run_once_attempt_id(parent, 2)
        assert outcome.session_id == expected_next
        return expected_next
    if closer in {"roll_over_failed", "roll_over_interrupted"}:
        rollover = await world.app.roll_over_session(
            parent,
            successor_session_id=f"{parent}-next",
            seed=SEED,
        )
        return rollover.successor_session_id
    raise AssertionError(f"Unknown closer: {closer}")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "closer",
    [
        "close_session",
        "abandon_session",
        "run_once",
        "roll_over_failed",
        "roll_over_interrupted",
    ],
)
def test_queued_dispatch_for_completed_subagent_fails_under_closed_ancestor(
    closer: str,
    backend: str,
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        parent, child, open_session = name("parent"), name("child"), name("open")
        await world.run(open_session, "hello", agent_name="other")
        await _prepare_parent_for_closer(world, parent, closer)
        await world.run(child, "initial child work", agent_name="child", parent_session_id=parent)
        loaded_child = await world.sessions.load(child)
        assert loaded_child is not None and loaded_child.status is SessionStatus.COMPLETED

        before_close = await world.enqueue(child, name("before-close"), "queued before close")
        unrelated = await world.enqueue(open_session, name("unrelated"), "unrelated work")

        following = await _close_parent(world, parent, closer)
        after_close = await world.enqueue(child, name("after-close"), "queued after close")

        events_before = await world.sessions.load_events(child)
        calls_before = len(world.provider.calls)

        first_handle = await world.step()
        assert first_handle is not None and first_handle.status is DispatchStatus.FAILED
        first_task = await world.task(before_close)
        assert first_task.status is TaskStatus.FAILED
        assert first_task.error is not None
        assert first_task.error["error_type"] == "SessionClosedConflict"
        assert "closed for good" in first_task.error["error"]
        assert parent in first_task.error["error"]
        if following is not None:
            assert following in first_task.error["error"]

        unrelated_handle = await world.step()
        assert (
            unrelated_handle is not None and unrelated_handle.dispatch_id == unrelated.dispatch_id
        )
        assert (await world.task(unrelated)).status is TaskStatus.COMPLETED

        second_handle = await world.step()
        assert second_handle is not None and second_handle.status is DispatchStatus.FAILED
        second_task = await world.task(after_close)
        assert second_task.status is TaskStatus.FAILED
        assert second_task.error is not None
        assert second_task.error["error_type"] == "SessionClosedConflict"
        assert parent in second_task.error["error"]
        if following is not None:
            assert following in second_task.error["error"]

        assert await world.step() is None
        assert await world.sessions.load_events(child) == events_before
        assert len(world.provider.calls) == calls_before
        still_completed = await world.sessions.load(child)
        assert still_completed is not None and still_completed.status is SessionStatus.COMPLETED

        # Explicit manual resume by hand remains allowed.
        await world.resume(child, "explicit manual resume")
        assert len(world.provider.calls) == calls_before + 1
        assert len(await world.sessions.load_events(child)) > len(events_before)
        resumed_child = await world.sessions.load(child)
        assert resumed_child is not None and resumed_child.status is SessionStatus.COMPLETED

    _run_world(request, sqlite_resources, backend, scenario)


@pytest.mark.parametrize("backend", BACKENDS)
def test_queued_dispatch_for_completed_durable_subagent_fails_under_closed_parent(
    backend: str,
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        parent = name("parent")
        await world.run(parent, "delegate")
        children = (
            await world.sessions.list_sessions(SessionQuery(parent_session_id=parent))
        ).sessions
        assert len(children) == 1
        child = children[0].id
        # Run the prepared durable subagent to completion first.
        initial_handle = await world.step()
        assert initial_handle is not None and initial_handle.status is DispatchStatus.COMPLETED
        loaded_child = await world.sessions.load(child)
        assert loaded_child is not None and loaded_child.status is SessionStatus.COMPLETED

        # Cut off the parent in a later turn and close it for good.
        await world.cut_off_resume(parent, "wait")

        queued = await world.enqueue(child, name("durable-child-follow-up"))
        await world.app.close_session(parent, reason="Stopped.")

        events_before = await world.sessions.load_events(child)
        handle = await world.step()
        assert handle is not None and handle.status is DispatchStatus.FAILED
        failed_task = await world.task(queued)
        assert failed_task.status is TaskStatus.FAILED
        assert failed_task.error is not None
        assert failed_task.error["error_type"] == "SessionClosedConflict"
        assert parent in failed_task.error["error"]
        assert await world.sessions.load_events(child) == events_before
        assert await world.step() is None

        # Explicit manual resume still succeeds.
        await world.resume(child, "manual follow-up")
        assert len(await world.sessions.load_events(child)) > len(events_before)

    _run_world(request, sqlite_resources, backend, scenario)


@pytest.mark.parametrize("backend", BACKENDS)
def test_queued_dispatch_fails_for_multi_level_descendant_under_closed_root(
    backend: str,
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        root, child, grandchild = name("root"), name("child"), name("grandchild")
        await world.cut_off(root, "wait")
        await world.run(child, "child work", agent_name="child", parent_session_id=root)
        await world.run(grandchild, "grandchild work", agent_name="child", parent_session_id=child)

        queued = await world.enqueue(grandchild, name("grandchild-dispatch"))
        await world.app.close_session(root, reason="Root closed.")

        events_before = await world.sessions.load_events(grandchild)
        handle = await world.step()
        assert handle is not None and handle.status is DispatchStatus.FAILED
        failed_task = await world.task(queued)
        assert failed_task.status is TaskStatus.FAILED
        assert failed_task.error is not None
        assert failed_task.error["error_type"] == "SessionClosedConflict"
        assert root in failed_task.error["error"]
        assert await world.sessions.load_events(grandchild) == events_before
        assert await world.step() is None

        await world.resume(grandchild, "manual grandchild resume")
        assert len(await world.sessions.load_events(grandchild)) > len(events_before)

    _run_world(request, sqlite_resources, backend, scenario)


@pytest.mark.parametrize("backend", BACKENDS)
def test_forks_rollover_successors_and_completed_rollover_are_exempt(
    backend: str,
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        # 1. Completed source rolled over is NOT closed for good -> child dispatch runs.
        completed_source = name("completed-source")
        completed_child = name("completed-child")
        await world.run(completed_source, "done")
        await world.run(
            completed_child,
            "child work",
            agent_name="child",
            parent_session_id=completed_source,
        )
        await world.app.roll_over_session(
            completed_source,
            successor_session_id=name("completed-successor"),
            seed=SEED,
        )
        completed_child_dispatch = await world.enqueue(completed_child, name("completed-child-q"))
        completed_handle = await world.step()
        assert completed_handle is not None and completed_handle.status is DispatchStatus.COMPLETED
        assert (await world.task(completed_child_dispatch)).status is TaskStatus.COMPLETED

        # 2. Failed source rolled over IS closed for good, but forks & successors & their subagents run.
        source = name("failed-source")
        child = name("source-child")
        fork_of_source = name("fork-of-source")
        child_of_fork = name("child-of-fork")
        fork_of_child = name("fork-of-child")
        successor = name("successor")
        child_of_successor = name("child-of-successor")

        await world.run(source, "fail-now")
        await world.run(child, "child work", agent_name="child", parent_session_id=source)
        async for _ in world.app.fork_session(
            ForkSessionRequest(source_session_id=source, session_id=fork_of_source)
        ):
            pass
        await world.run(
            child_of_fork,
            "child of fork",
            agent_name="child",
            parent_session_id=fork_of_source,
        )
        async for _ in world.app.fork_session(
            ForkSessionRequest(source_session_id=child, session_id=fork_of_child)
        ):
            pass

        await world.app.roll_over_session(source, successor_session_id=successor, seed=SEED)
        await world.run(
            child_of_successor,
            "child of successor",
            agent_name="child",
            parent_session_id=successor,
        )

        exempt_targets = [
            successor,
            child_of_successor,
            fork_of_source,
            child_of_fork,
            fork_of_child,
        ]
        handles = [
            await world.enqueue(target, name(f"exempt-{index}"))
            for index, target in enumerate(exempt_targets)
        ]
        for handle in handles:
            step_result = await world.step()
            assert step_result is not None and step_result.status is DispatchStatus.COMPLETED
            assert (await world.task(handle)).status is TaskStatus.COMPLETED
        assert await world.step() is None

        # 3. Closing the fork itself DOES block queued dispatches for subagents below that fork.
        await world.cut_off_resume(fork_of_source, "wait")
        await world.app.close_session(fork_of_source, reason="Fork closed.")

        blocked = await world.enqueue(child_of_fork, name("blocked-under-closed-fork"))
        blocked_handle = await world.step()
        assert blocked_handle is not None and blocked_handle.status is DispatchStatus.FAILED
        blocked_task = await world.task(blocked)
        assert blocked_task.status is TaskStatus.FAILED
        assert blocked_task.error is not None
        assert blocked_task.error["error_type"] == "SessionClosedConflict"
        assert fork_of_source in blocked_task.error["error"]

    _run_world(request, sqlite_resources, backend, scenario)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("missing", ["agent", "provider", "environment"])
def test_incompatible_worker_fails_queued_dispatch_under_closed_ancestor_once(
    missing: str,
    backend: str,
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        parent, child, open_session = name("parent"), name("child"), name("open")
        await world.run(open_session, "hello", agent_name="other")
        await world.cut_off(parent, "wait")
        await world.run(
            child,
            "child work",
            agent_name="child",
            parent_session_id=parent,
            environment_name="box",
        )
        queued = await world.enqueue(child, name("queued-child"))
        behind = await world.enqueue(open_session, name("behind"))
        await world.app.close_session(parent, reason="Closed.")

        changed_app = CayuApp(
            session_store=world.sessions,
            task_store=world.tasks,
            dispatcher=world.dispatcher,
            enable_logging=False,
        )
        changed_app.register_provider(world.other_provider, default=True)
        changed_app.register_agent(
            AgentSpec(name="other", model="scripted-model", provider_name="other")
        )
        if missing != "provider":
            changed_app.register_provider(world.provider)
        if missing != "agent":
            changed_app.register_agent(
                AgentSpec(name="child", model="scripted-model"),
                context_policy=_rollover_policy(),
            )
        if missing != "environment":
            changed_app.register_environment(world.box)

        handle = await world.step(changed_app)
        assert handle is not None and handle.status is DispatchStatus.FAILED
        failed_task = await world.task(queued)
        assert failed_task.status is TaskStatus.FAILED
        assert failed_task.error is not None
        assert failed_task.error["error_type"] == "SessionClosedConflict"
        assert parent in failed_task.error["error"]

        next_handle = await world.step(changed_app)
        assert next_handle is not None and next_handle.dispatch_id == behind.dispatch_id
        assert (await world.task(behind)).status is TaskStatus.COMPLETED
        assert await world.step(changed_app) is None

    _run_world(request, sqlite_resources, backend, scenario)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("closer", ["close_session", "run_once", "roll_over_failed"])
def test_crash_between_writes_already_admitted_dispatch_settles_completed_after_ancestor_closes(
    closer: str,
    backend: str,
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        parent, child = name("parent"), name("child")
        await _prepare_parent_for_closer(world, parent, closer)
        await world.run(child, "child work", agent_name="child", parent_session_id=parent)

        # Enqueue a dispatch for child and execute it to terminal commit in SessionStore
        # WITHOUT terminalizing the TaskStore row (simulating worker crash between writes).
        queued = await world.enqueue(child, name("in-flight-before-close"))
        queued_task = await world.task(queued)
        assert queued_task.status is TaskStatus.PENDING
        envelope = _QueuedDispatchEnvelope.model_validate(queued_task.input["dispatch"])
        events = [event async for event in world.app._dispatch_queued(envelope)]
        assert events[-1].type == "session.completed"

        receipts_before = await world.sessions.list_queued_dispatch_terminal_receipts(
            QueuedDispatchTerminalReceiptQuery()
        )
        assert any(r.queue_task_id == queued_task.id for r in receipts_before)

        # Now close the parent for good before the replacement worker claims the task.
        await _close_parent(world, parent, closer)

        # Replacement worker claims the task: must settle COMPLETED and clear the receipt.
        settled = await world.step()
        assert settled is not None and settled.status is DispatchStatus.COMPLETED
        final_task = await world.task(queued)
        assert final_task.status is TaskStatus.COMPLETED
        receipts_after = await world.sessions.list_queued_dispatch_terminal_receipts(
            QueuedDispatchTerminalReceiptQuery()
        )
        assert not any(r.queue_task_id == queued_task.id for r in receipts_after)

        # Narrow replay window: directly calling coordinator.execute on the already-committed
        # terminal event after ancestor closure must replay the terminal event instead of refusing.
        replayed = [event async for event in world.app._dispatch_queued(envelope)]
        assert [event.id for event in replayed] == [events[-1].id]
        assert replayed[0].type == "session.completed"

    _run_world(request, sqlite_resources, backend, scenario)


@pytest.mark.parametrize("backend", BACKENDS)
def test_ordinary_failed_and_pending_prepared_subagents_under_closed_ancestor_fail(
    backend: str,
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        # 1. Ordinary FAILED child under a rolled-over failed parent.
        parent = name("parent-failed")
        failed_child = name("failed-child")
        await world.run(parent, "fail-now")
        await world.run(failed_child, "fail-now", agent_name="child", parent_session_id=parent)
        loaded_child = await world.sessions.load(failed_child)
        assert loaded_child is not None and loaded_child.status is SessionStatus.FAILED
        child_cp = await world.sessions.load_checkpoint(failed_child) or {}
        assert ABANDONED_SESSION_CHECKPOINT_KEY not in child_cp

        rollover = await world.app.roll_over_session(
            parent,
            successor_session_id=f"{parent}-next",
            seed=SEED,
        )
        queued_failed = await world.enqueue(failed_child, name("resume-failed-child"))
        handle = await world.step()
        assert handle is not None and handle.status is DispatchStatus.FAILED
        failed_task = await world.task(queued_failed)
        assert failed_task.status is TaskStatus.FAILED
        assert failed_task.error is not None
        assert failed_task.error["error_type"] == "SessionClosedConflict"
        assert parent in failed_task.error["error"]
        assert rollover.successor_session_id in failed_task.error["error"]

        # 2. PENDING prepared_subagent whose parent has already been marked closed
        #    (simulating an interrupted close before _close_below reached the child).
        parent_two = name("parent-prepared")
        await world.run(parent_two, "delegate")
        children = (
            await world.sessions.list_sessions(SessionQuery(parent_session_id=parent_two))
        ).sessions
        assert len(children) == 1
        pending_child = children[0].id
        pending_loaded = await world.sessions.load(pending_child)
        assert pending_loaded is not None and pending_loaded.status is SessionStatus.PENDING

        def mark_parent_closed(
            _session: Any,
            checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any]:
            return {
                **(checkpoint or {}),
                ABANDONED_SESSION_CHECKPOINT_KEY: {
                    "reason": "Simulated partial close.",
                    "open_below": [pending_child],
                },
            }

        with abandonment_checkpoint_publication():
            await world.sessions.transform_checkpoint(parent_two, mark_parent_closed)

        pending_tasks = [
            t
            for t in await world.tasks.list_tasks(TaskQuery(status=TaskStatus.PENDING))
            if pending_child in str(t.input)
        ]
        assert len(pending_tasks) == 1
        prep_handle = await world.step()
        assert prep_handle is not None and prep_handle.status is DispatchStatus.FAILED
        prep_task = await world.tasks.load_task(pending_tasks[0].id)
        assert prep_task is not None and prep_task.status is TaskStatus.FAILED
        assert prep_task.error is not None
        assert prep_task.error["error_type"] == "SessionClosedConflict"
        assert parent_two in prep_task.error["error"]
        still_pending = await world.sessions.load(pending_child)
        assert still_pending is not None and still_pending.status is SessionStatus.PENDING

    _run_world(request, sqlite_resources, backend, scenario)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_closed_ancestor_projects_public_session_alias_and_never_leaks_secret(
    backend: str,
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    secret_marker = "example-redacted-marker"
    codec = PublicAuthorityAliasCodec(
        PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr("A" * 43)})
    )
    name = _unique()

    async def scenario(world: _World) -> None:
        parent = f"{name('parent')}-{secret_marker}"
        successor = f"{name('next')}-{secret_marker}"
        child = name("child")

        # Create the pre-existing secret-bearing sessions before the secret is configured
        # on the worker's redactor, then inspect/claim via a redacting worker app.
        await world.run(parent, "fail-now")
        await world.run(child, "child work", agent_name="child", parent_session_id=parent)
        await world.app.roll_over_session(parent, successor_session_id=successor, seed=SEED)

        redacting_app = world.clone_app(secret_redactor=SecretRedactor(secret_marker))
        expected_parent_alias = redacting_app.project_session_id_for_exposure(parent)
        expected_successor_alias = redacting_app.project_session_id_for_exposure(successor)
        assert secret_marker not in expected_parent_alias
        assert secret_marker not in expected_successor_alias

        queued = await world.enqueue(child, name("aliased-child"), app=redacting_app)
        handle = await world.step(redacting_app)
        assert handle is not None and handle.status is DispatchStatus.FAILED
        failed_task = await world.task(queued)
        assert failed_task.status is TaskStatus.FAILED
        assert failed_task.error is not None
        assert failed_task.error["error_type"] == "SessionClosedConflict"
        message = failed_task.error["error"]
        assert secret_marker not in message
        assert expected_parent_alias in message
        assert expected_successor_alias in message

    _run_world(
        request,
        sqlite_resources,
        backend,
        scenario,
        codec=codec,
    )


def test_closed_ancestor_redacts_secret_without_alias_keyring(
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    secret_marker = "example-redacted-marker"
    name = _unique()

    async def scenario(world: _World) -> None:
        parent = f"{name('parent')}-{secret_marker}"
        child = name("child")
        await world.cut_off(parent, "wait")
        await world.run(child, "child work", agent_name="child", parent_session_id=parent)
        await world.app.close_session(parent, reason="Closed.")

        redacting_app = world.clone_app(secret_redactor=SecretRedactor(secret_marker))
        queued = await world.enqueue(child, name("no-keyring"), app=redacting_app)
        handle = await world.step(redacting_app)
        assert handle is not None and handle.status is DispatchStatus.FAILED
        failed_task = await world.task(queued)
        assert failed_task.status is TaskStatus.FAILED
        assert failed_task.error is not None
        assert failed_task.error["error_type"] == "SessionClosedConflict"
        assert secret_marker not in failed_task.error["error"]
        assert "closed for good" in failed_task.error["error"]

    _run_world(
        request,
        sqlite_resources,
        "memory",
        scenario,
        codec=None,
    )


def test_corrupted_ancestor_cycle_and_deleted_ancestor_terminate_cleanly(
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        assert isinstance(world.sessions, InMemorySessionStore)
        # 1. Corrupted parent cycle A -> B -> A terminates cleanly without looping.
        node_a, node_b = name("node-a"), name("node-b")
        await world.run(node_a, "hello")
        await world.run(node_b, "hello", agent_name="child", parent_session_id=node_a)
        loaded_a = await world.sessions.load(node_a)
        assert loaded_a is not None
        world.sessions._sessions[node_a] = loaded_a.model_copy(update={"parent_session_id": node_b})

        cycle_dispatch = await world.enqueue(node_b, name("cycle-dispatch"))
        cycle_handle = await world.step()
        assert cycle_handle is not None and cycle_handle.status is DispatchStatus.COMPLETED
        assert (await world.task(cycle_dispatch)).status is TaskStatus.COMPLETED

        # 2. Deleted/missing ancestor stops walk cleanly and lets dispatch proceed.
        orphan_parent, orphan_child = name("orphan-parent"), name("orphan-child")
        await world.run(orphan_parent, "hello")
        await world.run(
            orphan_child,
            "hello",
            agent_name="child",
            parent_session_id=orphan_parent,
        )
        await world.sessions.delete_session(orphan_parent)

        orphan_dispatch = await world.enqueue(orphan_child, name("orphan-dispatch"))
        orphan_handle = await world.step()
        assert orphan_handle is not None and orphan_handle.status is DispatchStatus.COMPLETED
        assert (await world.task(orphan_dispatch)).status is TaskStatus.COMPLETED

    _run_world(request, sqlite_resources, "memory", scenario)


def test_transient_store_error_during_ancestor_lookup_fails_closed_and_requeues(
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        assert isinstance(world.sessions, _TrackingMemorySessionStore)
        parent, child = name("parent"), name("child")
        await world.cut_off(parent, "wait")
        await world.run(child, "child work", agent_name="child", parent_session_id=parent)
        await world.app.close_session(parent, reason="Closed.")
        queued = await world.enqueue(child, name("transient-fault"))

        world.sessions.fail_checkpoint_for = parent
        calls_before = len(world.provider.calls)
        events_before = await world.sessions.load_events(child)

        # First attempt hits the transient error: fails closed, child does NOT run, task requeued.
        with pytest.raises(ConnectionError, match="Transient store outage"):
            await world.step()
        assert world.sessions.fail_checkpoint_for is None
        assert (await world.task(queued)).status is TaskStatus.PENDING
        assert len(world.provider.calls) == calls_before
        assert await world.sessions.load_events(child) == events_before

        # Once the store recovers, the next claim refuses with SessionClosedConflict.
        second_result = await world.step()
        assert second_result is not None and second_result.status is DispatchStatus.FAILED
        final_task = await world.task(queued)
        assert final_task.status is TaskStatus.FAILED
        assert final_task.error is not None
        assert final_task.error["error_type"] == "SessionClosedConflict"
        assert parent in final_task.error["error"]

    _run_world(
        request,
        sqlite_resources,
        "memory",
        scenario,
        tracking_memory_store=True,
    )


def test_zero_extra_reads_for_top_level_and_fork_sessions(
    request: pytest.FixtureRequest,
    sqlite_resources: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _unique()

    async def scenario(world: _World) -> None:
        assert isinstance(world.sessions, _TrackingMemorySessionStore)
        top = name("top")
        fork = name("fork")
        await world.run(top, "hello")
        async for _ in world.app.fork_session(
            ForkSessionRequest(source_session_id=top, session_id=fork)
        ):
            pass

        top_dispatch = await world.enqueue(top, name("top-q"))
        fork_dispatch = await world.enqueue(fork, name("fork-q"))

        coordinator = world.app._queued_dispatch_coordinator
        original_execute = coordinator.execute
        original_dispatch = coordinator._dispatch

        async def tracked_dispatch(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
            assert isinstance(world.sessions, _TrackingMemorySessionStore)
            world.sessions.recording_reads = False
            async for event in original_dispatch(*args, **kwargs):
                yield event

        async def tracked_execute(envelope: _QueuedDispatchEnvelope) -> AsyncGenerator[Any, None]:
            assert isinstance(world.sessions, _TrackingMemorySessionStore)
            world.sessions.recording_reads = True
            try:
                async for event in original_execute(envelope):
                    yield event
            finally:
                world.sessions.recording_reads = False

        monkeypatch.setattr(coordinator, "_dispatch", tracked_dispatch)
        monkeypatch.setattr(coordinator, "execute", tracked_execute)

        assert (await world.step()) is not None
        assert (await world.task(top_dispatch)).status is TaskStatus.COMPLETED
        assert all(sid == top for _, sid in world.sessions.recorded_reads)

        world.sessions.recorded_reads.clear()
        assert (await world.step()) is not None
        assert (await world.task(fork_dispatch)).status is TaskStatus.COMPLETED
        assert all(sid == fork for _, sid in world.sessions.recorded_reads)

    _run_world(
        request,
        sqlite_resources,
        "memory",
        scenario,
        tracking_memory_store=True,
    )
