"""An agent registered with an ``AgentKnowledgeScope`` works in its part of the knowledge.

Every knowledge operation its sessions make in their tool calls and context building is
narrowed to the scope: the namespaces it reads, the one it writes, the labels it requires.
That holds for the model-facing tools, for a tool that holds a store itself, for automatic
recall, and for a subagent, whose session uses its own agent's scope.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cayu import AgentSpec, CayuApp, Message
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.knowledge.access import agent_knowledge_scope
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import ForkSessionRequest, ResumeRequest, RunRequest
from cayu.storage import (
    AgentKnowledgeScope,
    InMemoryKnowledgeStore,
    KnowledgeAccessDenied,
    KnowledgeAccessScope,
    KnowledgeEntry,
    KnowledgeListQuery,
    KnowledgeStatus,
)
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
from cayu.tools import (
    ListKnowledgeTool,
    RememberKnowledgeTool,
    SearchKnowledgeTool,
    Tool,
    ToolContext,
    ToolResult,
    ToolSpec,
)
from cayu.tools.subagents import SubagentSpec, SubagentTool

APP_SCOPE = KnowledgeAccessScope(
    allowed_namespaces=["research", "sales", "shared"],
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
)
RESEARCH = AgentKnowledgeScope(
    namespace="research", read_namespaces=["shared"], required_labels={"team": "research"}
)
SALES = AgentKnowledgeScope(namespace="sales")


def _store(backend: str, tmp_path: Path):
    if backend == "memory":
        return InMemoryKnowledgeStore(access_scope=APP_SCOPE)
    return SQLiteKnowledgeStore(tmp_path / "knowledge.db", access_scope=APP_SCOPE)


async def _close(store) -> None:
    if not isinstance(store, InMemoryKnowledgeStore):
        await store.close()


async def _seed(store) -> None:
    for entry_id, namespace, labels in (
        ("research-notes", "research", {"team": "research"}),
        ("research-other-team", "research", {"team": "other"}),
        ("shared-guide", "shared", {"team": "research"}),
        ("shared-unlabelled", "shared", {}),
        ("sales-pipeline", "sales", {"team": "research"}),
    ):
        await store.create_entry(
            KnowledgeEntry(
                id=entry_id,
                namespace=namespace,
                labels=labels,
                text=f"Atlas launch notes from {entry_id}.",
            )
        )


async def _readable(store) -> set[str]:
    result = await store.list_entries(
        KnowledgeListQuery(statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING], limit=100)
    )
    return {item.entry.id for item in result.entries}


class _Probe(Tool):
    """Reads through the context's store and a store it holds itself, then tries a write."""

    spec = ToolSpec(
        name="probe",
        description="Probe knowledge.",
        input_schema={"type": "object", "properties": {}},
    )

    def __init__(self, held, seen: dict[str, object]) -> None:
        super().__init__()
        self._held = held
        self._seen = seen

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        assert ctx.knowledge_store is not None
        self._seen["held"] = await _readable(self._held)
        try:
            await self._held.create_entry(
                KnowledgeEntry(id="written-to-shared", namespace="shared", text="Not here.")
            )
        except KnowledgeAccessDenied:
            self._seen["shared_write"] = "denied"
        else:
            self._seen["shared_write"] = "written"
        return ToolResult(content="ok")


def _turns(*calls: tuple[str, dict]) -> list:
    return [
        *(
            [
                ModelStreamEvent.tool_call(id=f"call_{index}", name=name, arguments=arguments),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
            for index, (name, arguments) in enumerate(calls)
        ),
        [
            ModelStreamEvent.text_delta("done"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ],
    ]


def _app(store, provider) -> CayuApp:
    app = CayuApp(
        session_store=InMemorySessionStore(),
        knowledge_store=store,
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_environment(
        Environment(EnvironmentSpec(name="local"), knowledge_store=store), default=True
    )
    return app


async def _run(app: CayuApp, agent: str) -> list:
    try:
        return [
            event
            async for event in app.run(
                RunRequest(agent_name=agent, messages=[Message.text("user", "go")])
            )
        ]
    finally:
        await app.aclose()


def _tool_results(events: list) -> list[dict]:
    """Each tool call's structured result, in call order."""

    return [
        event.payload["result"]["structured"]
        for event in events
        if event.type.value in {"tool.call.completed", "tool.call.failed"}
    ]


def test_an_agent_scope_wider_than_the_applications_is_refused_at_registration() -> None:
    app = CayuApp(
        session_store=InMemorySessionStore(),
        knowledge_store=InMemoryKnowledgeStore(
            access_scope=KnowledgeAccessScope.for_namespace(
                "research", required_labels={"team": "research"}
            )
        ),
        enable_logging=False,
    )
    with pytest.raises(ValueError, match="namespaces outside the application's"):
        app.register_agent(
            AgentSpec(name="reader", model="model"),
            knowledge_scope=AgentKnowledgeScope(namespace="research", read_namespaces=["sales"]),
        )
    with pytest.raises(ValueError, match="requires labels the application's"):
        app.register_agent(
            AgentSpec(name="other-team", model="model"),
            knowledge_scope=AgentKnowledgeScope(
                namespace="research", required_labels={"team": "sales"}
            ),
        )
    with pytest.raises(TypeError, match="AgentKnowledgeScope"):
        app.register_agent(
            AgentSpec(name="untyped", model="model"),
            knowledge_scope=KnowledgeAccessScope.for_namespace("research"),  # type: ignore[arg-type]
        )
    app.register_agent(
        AgentSpec(name="narrow", model="model"),
        knowledge_scope=AgentKnowledgeScope(
            namespace="research", required_labels={"team": "research", "topic": "launch"}
        ),
    )
    assert app.list_agents() == ("narrow",)


def test_narrowing_to_nothing_is_refused_rather_than_widened() -> None:
    other = KnowledgeAccessScope.for_namespace("sales")
    with pytest.raises(KnowledgeAccessDenied, match="shares no namespace"):
        RESEARCH.narrow(other, write=False)
    labelled = KnowledgeAccessScope.for_namespace("research", required_labels={"team": "x"})
    with pytest.raises(KnowledgeAccessDenied, match="requires label 'team'"):
        RESEARCH.narrow(labelled, write=True)
    narrowed = RESEARCH.narrow(KnowledgeAccessScope.privileged(), write=False)
    assert narrowed.allowed_namespaces == ["research", "shared"]
    assert narrowed.required_labels == {"team": "research"}
    assert RESEARCH.narrow(APP_SCOPE, write=True).allowed_namespaces == ["research"]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_an_agents_tools_read_and_write_only_its_scope(backend: str, tmp_path: Path) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path)
        seen: dict[str, object] = {}
        try:
            await _seed(store)
            provider = ScriptedModelProvider(
                _turns(
                    ("list_knowledge", {}),
                    ("search_knowledge", {"query": "Atlas launch"}),
                    ("remember_knowledge", {"text": "Atlas launches on Friday."}),
                    ("probe", {}),
                )
            )
            app = _app(store, provider)
            app.register_agent(
                AgentSpec(name="researcher", model="model"),
                knowledge_scope=RESEARCH,
                tools=[
                    ListKnowledgeTool(),
                    SearchKnowledgeTool(),
                    RememberKnowledgeTool(),
                    _Probe(store, seen),
                ],
            )
            listed_result, searched_result, remembered_result, _ = _tool_results(
                await _run(app, "researcher")
            )

            listed = {item["entry_id"] for item in listed_result["entries"]}
            assert listed == {"research-notes", "shared-guide"}
            # A search without a namespace looks in the agent's own.
            searched = {hit["entry_id"] for hit in searched_result["hits"]}
            assert searched == {"research-notes"}
            remembered = await store.get_entry(remembered_result["entry"]["entry_id"])
            assert remembered is not None
            assert remembered.namespace == "research"
            assert remembered.labels == {"team": "research"}
            # A store the tool holds itself is narrowed too, and may not write to a
            # namespace the agent only reads.
            assert seen["held"] == {"research-notes", "shared-guide", remembered.id}
            assert seen["shared_write"] == "denied"
            # Outside the agent's work the application sees all of it.
            assert await _readable(store) >= {"research-other-team", "sales-pipeline"}
        finally:
            await _close(store)

    asyncio.run(scenario())


class _Records(Tool):
    """Records what the calling agent reads, or that its reads are refused."""

    spec = ToolSpec(
        name="records",
        description="Record what this agent reads.",
        input_schema={"type": "object", "properties": {}},
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:records", behavior_version="1", implementation_version="1"
        ),
        max_terminal_payload_bytes=1024,
    )

    def __init__(self, store, seen: dict[str, object]) -> None:
        super().__init__()
        self._store = store
        self._seen = seen

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        assert ctx.agent_name is not None
        try:
            self._seen[ctx.agent_name] = await _readable(self._store)
        except KnowledgeAccessDenied:
            self._seen[ctx.agent_name] = "denied"
        return ToolResult(content="ok")


def _spawn(agent: str) -> list:
    return [
        ModelStreamEvent.tool_call(
            id=f"spawn_{agent}",
            name="subagent",
            arguments={"agent": agent, "task": "look up the launch"},
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _recall_policy(namespace: str):
    from cayu.memory.base import AutomaticRecallPolicy
    from cayu.memory.context import AutomaticRecallContextPolicy, AutomaticRecallSourceConfig
    from cayu.memory.recall import (
        KNOWLEDGE_LEXICAL_CHANNEL,
        KNOWLEDGE_SEMANTIC_CHANNEL,
        TRANSCRIPT_LEXICAL_CHANNEL,
    )
    from cayu.memory.retrieval import (
        WEIGHTED_RECIPROCAL_RANK_FUSION_VERSION,
        WeightedReciprocalRankFusionConfig,
    )

    return AutomaticRecallContextPolicy(
        admission_policy=AutomaticRecallPolicy(
            calibration_version="agent-scope-calibration-v1",
            fusion_strategy_version=WEIGHTED_RECIPROCAL_RANK_FUSION_VERSION,
            fusion_configuration_version="agent-scope-fusion-v1",
            minimum_inject_score=0.01,
            minimum_offer_score=0.005,
        ),
        fusion_config=WeightedReciprocalRankFusionConfig(
            configuration_version="agent-scope-fusion-v1",
            channel_weights={
                KNOWLEDGE_LEXICAL_CHANNEL: 1.0,
                KNOWLEDGE_SEMANTIC_CHANNEL: 1.0,
                TRANSCRIPT_LEXICAL_CHANNEL: 1.0,
            },
            max_candidates_per_channel=20,
            fused_head_limit=20,
        ),
        sources=AutomaticRecallSourceConfig(knowledge_namespace=namespace),
    )


def _recall_app(store, provider, **kwargs) -> CayuApp:
    from cayu.context.footprints import RequestFootprintConfig

    app = CayuApp(
        request_footprint=RequestFootprintConfig(
            fingerprint_key_id="agent-scope-test-key",
            fingerprint_key="agent-scope-test-fingerprint-key-material",
        ),
        enable_logging=False,
        **{"session_store": InMemorySessionStore(), **kwargs},
    )
    app.register_provider(provider, default=True)
    app.register_environment(
        Environment(EnvironmentSpec(name="local"), knowledge_store=store), default=True
    )
    return app


def _prompt(request) -> str:
    return "\n".join(
        getattr(part, "text", "") for message in request.messages for part in message.content
    )


def test_automatic_recall_recalls_only_the_agents_knowledge() -> None:
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        provider = ScriptedModelProvider(_turns())
        app = _recall_app(store, provider)
        app.register_agent(
            AgentSpec(name="researcher", model="model"),
            knowledge_scope=RESEARCH,
            context_policy=_recall_policy("research"),
        )
        try:
            async for _event in app.run(
                RunRequest(
                    agent_name="researcher",
                    messages=[Message.text("user", "What do the Atlas launch notes say?")],
                )
            ):
                pass
        finally:
            await app.aclose()
        (request,) = provider.requests
        assert "research-notes" in _prompt(request)
        assert "research-other-team" not in _prompt(request)

    asyncio.run(scenario())


def test_an_unscoped_subagent_stays_inside_its_coordinators_scope() -> None:
    """Delegating to an agent without a scope doesn't widen what the coordinator reads,
    in the subagent's tools or its automatic recall."""

    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        seen: dict[str, object] = {}
        provider = ScriptedModelProvider([_spawn("helper"), *_turns(("records", {})), *_turns()])
        app = _recall_app(store, provider)
        app.register_agent(
            AgentSpec(name="researcher", model="model"),
            knowledge_scope=RESEARCH,
            tools=[SubagentTool(app, agents={"helper": SubagentSpec(agent_name="helper")})],
        )
        app.register_agent(
            AgentSpec(name="helper", model="model"),
            tools=[_Records(store, seen)],
            context_policy=_recall_policy("research"),
        )
        await _run(app, "researcher")
        assert seen == {"helper": {"research-notes", "shared-guide"}}
        child_prompt = _prompt(provider.requests[1])
        assert "research-notes" in child_prompt
        assert "research-other-team" not in child_prompt

    asyncio.run(scenario())


def test_a_background_subagent_stays_inside_its_coordinators_scope() -> None:
    from cayu.tools.subagents import SubagentExecutionMode

    def respond(request):
        offered = {tool.get("name") for tool in request.tools}
        answered = any(message.role.value == "tool" for message in request.messages)
        if answered:
            return _turns()[0]
        return _spawn("helper") if "subagent" in offered else _turns(("records", {}))[0]

    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        seen: dict[str, object] = {}
        app = _app(store, ScriptedModelProvider(response_factory=respond))
        app.register_agent(
            AgentSpec(name="researcher", model="model"),
            knowledge_scope=RESEARCH,
            tools=[
                SubagentTool(
                    app,
                    agents={
                        "helper": SubagentSpec(
                            agent_name="helper", mode=SubagentExecutionMode.BACKGROUND
                        )
                    },
                )
            ],
        )
        app.register_agent(AgentSpec(name="helper", model="model"), tools=[_Records(store, seen)])
        try:
            async for _event in app.run(
                RunRequest(agent_name="researcher", messages=[Message.text("user", "go")])
            ):
                pass
            for _ in range(200):
                if "helper" in seen:
                    break
                await asyncio.sleep(0.05)
        finally:
            await app.aclose()
        assert seen == {"helper": {"research-notes", "shared-guide"}}

    asyncio.run(scenario())


def test_a_scoped_subagent_gets_the_intersection_with_its_coordinators_scope() -> None:
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        seen: dict[str, object] = {}
        provider = ScriptedModelProvider(
            [
                _spawn("analyst"),
                *_turns(("records", {}), ("remember_knowledge", {"text": "Atlas is late."})),
                _spawn("seller"),
                *_turns(("records", {})),
                *_turns(("records", {})),
            ]
        )
        app = _app(store, provider)
        app.register_agent(
            AgentSpec(name="coordinator", model="model"),
            knowledge_scope=AgentKnowledgeScope(namespace="research", read_namespaces=["shared"]),
            tools=[
                SubagentTool(
                    app,
                    agents={
                        "analyst": SubagentSpec(agent_name="analyst"),
                        "seller": SubagentSpec(agent_name="seller"),
                    },
                ),
                _Records(store, seen),
            ],
        )
        app.register_agent(
            AgentSpec(name="analyst", model="model"),
            knowledge_scope=AgentKnowledgeScope(
                namespace="research",
                read_namespaces=["sales"],
                required_labels={"team": "research"},
            ),
            tools=[_Records(store, seen), RememberKnowledgeTool()],
        )
        app.register_agent(
            AgentSpec(name="seller", model="model"),
            knowledge_scope=SALES,
            tools=[_Records(store, seen)],
        )
        await _run(app, "coordinator")
        # Both read research; only the analyst requires team=research; neither sales nor
        # shared is readable by both.
        assert seen["analyst"] == {"research-notes"}
        # A scope sharing no namespace with its coordinator's gets nothing.
        assert seen["seller"] == "denied"
        coordinator = seen["coordinator"]
        assert isinstance(coordinator, set)
        assert "sales-pipeline" not in coordinator
        (remembered,) = coordinator - {
            "research-notes",
            "research-other-team",
            "shared-guide",
            "shared-unlabelled",
        }
        entry = await store.get_entry(remembered)
        assert entry is not None
        assert (entry.namespace, entry.labels) == ("research", {"team": "research"})

    asyncio.run(scenario())


def _session_and_task_stores(backend: str, request: pytest.FixtureRequest):
    if backend == "memory":
        from cayu.tasks.memory import InMemoryTaskStore

        return InMemorySessionStore(), InMemoryTaskStore()
    if backend == "sqlite":
        from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore

        path = request.getfixturevalue("tmp_path")
        return SQLiteSessionStore(path / "sessions.db"), SQLiteTaskStore(path / "tasks.db")
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.postgres import PostgresSessionStore
    from cayu.storage.tasks_postgres import PostgresTaskStore

    dsn = request.getfixturevalue("postgres_test_dsn")
    return (
        PostgresSessionStore(dsn, min_size=1, max_size=4, schema_mode=SchemaMode.CREATE),
        PostgresTaskStore(dsn, min_size=1, max_size=4, schema_mode=SchemaMode.CREATE),
    )


async def _close_stores(*stores) -> None:
    for store in stores:
        close = getattr(store, "close", None)
        if close is not None:
            await close()


_SUBAGENT_IDENTITY = ExecutionProfileBehaviorIdentity(
    name="tests:subagent", behavior_version="1", implementation_version="1"
)


@pytest.mark.store_semantics
@pytest.mark.parametrize("worker_agents", ["all", "helper_only"])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_durable_subagent_run_by_another_app_keeps_its_coordinators_scope(
    backend: str, worker_agents: str, request: pytest.FixtureRequest
) -> None:
    """A durable child picked up by another application instance (as a worker in a fresh
    process would) is narrowed by the scope it inherited when it was submitted, even
    when that worker registers only the unscoped helper it runs."""

    from cayu.tasks.dispatch import TaskStoreDispatcher
    from cayu.tools.subagents import SubagentExecutionMode

    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        sessions, tasks = _session_and_task_stores(backend, request)
        seen: dict[str, object] = {}
        provider = ScriptedModelProvider([_spawn("helper"), *_turns(), *_turns(("records", {}))])

        def build(*, coordinator: bool) -> tuple[CayuApp, TaskStoreDispatcher]:
            dispatcher = TaskStoreDispatcher(tasks)
            app = CayuApp(
                session_store=sessions,
                task_store=tasks,
                dispatcher=dispatcher,
                enable_logging=False,
            )
            app.register_provider(provider, default=True)
            if coordinator:
                app.register_agent(
                    AgentSpec(name="researcher", model="model"),
                    knowledge_scope=RESEARCH,
                    tools=[
                        SubagentTool(
                            app,
                            execution_profile_identity=_SUBAGENT_IDENTITY,
                            agents={
                                "helper": SubagentSpec(
                                    agent_name="helper", mode=SubagentExecutionMode.DURABLE
                                )
                            },
                        )
                    ],
                )
            app.register_agent(
                AgentSpec(name="helper", model="model"), tools=[_Records(store, seen)]
            )
            return app, dispatcher

        parent, _ = build(coordinator=True)
        try:
            async for _event in parent.run(
                RunRequest(agent_name="researcher", messages=[Message.text("user", "go")])
            ):
                pass
            worker, dispatcher = build(coordinator=worker_agents == "all")
            try:
                handle = await dispatcher.process_next(worker, worker_id="worker")
                assert handle is not None and handle.status.value == "completed"
            finally:
                await worker.aclose()
        finally:
            await parent.aclose()
            await _close_stores(sessions, tasks)
        assert seen == {"helper": {"research-notes", "shared-guide"}}

    asyncio.run(scenario())


def test_a_child_resumed_after_its_coordinator_is_deleted_keeps_its_scope() -> None:
    """Deleting the coordinator detaches its children; a retained helper's work continued
    later still runs inside the scope it inherited."""

    from cayu.sessions.queries import SessionQuery

    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        seen: dict[str, object] = {}
        provider = ScriptedModelProvider(
            [_spawn("helper"), *_turns(), *_turns(), *_turns(("records", {}))]
        )
        sessions = InMemorySessionStore()
        app = CayuApp(session_store=sessions, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), knowledge_store=store), default=True
        )
        app.register_agent(
            AgentSpec(name="researcher", model="model"),
            knowledge_scope=RESEARCH,
            tools=[SubagentTool(app, agents={"helper": SubagentSpec(agent_name="helper")})],
        )
        app.register_agent(AgentSpec(name="helper", model="model"), tools=[_Records(store, seen)])
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(agent_name="researcher", messages=[Message.text("user", "go")])
                )
            ]
            coordinator_id = events[0].session_id
            (child,) = (
                await sessions.list_sessions(SessionQuery(parent_session_id=coordinator_id))
            ).sessions
            # The store detaches surviving children (as SQL's ON DELETE SET NULL does).
            await sessions.delete_session(coordinator_id)
            detached = await sessions.load(child.id)
            assert detached is not None and detached.parent_session_id is None
            # A detached session's own invocation history can't be resumed, so its work
            # continues in a fork, which keeps what the helper inherited.
            async for _event in app.fork_session(
                ForkSessionRequest(source_session_id=child.id, session_id="helper-fork")
            ):
                pass
            async for _event in app.resume(
                ResumeRequest(
                    session_id="helper-fork", messages=[Message.text("user", "look again")]
                )
            ):
                pass
        finally:
            await app.aclose()
        assert seen == {"helper": {"research-notes", "shared-guide"}}

    asyncio.run(scenario())


class _Steps:
    """Runs workflow steps, each with a records call then a structured result."""

    SCHEMA = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    }

    @staticmethod
    def turns() -> list:
        from cayu.context.structured_output import STRUCTURED_OUTPUT_TOOL_NAME

        return [
            *_turns(("records", {}))[:1],
            [
                ModelStreamEvent.tool_call(
                    id="call_out", name=STRUCTURED_OUTPUT_TOOL_NAME, arguments={"output": {"n": 1}}
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
        ]

    @staticmethod
    def context(app: CayuApp, session_id: str):
        from cayu.workflows import WorkflowBase, WorkflowSpec

        class Harness(WorkflowBase):
            spec = WorkflowSpec(name="knowledge-steps")

            async def run(self, session_id: str):  # pragma: no cover - only its context
                yield await self.context(session_id).start()

        return Harness(app, spec=WorkflowSpec(name="knowledge-steps")).context(session_id)


def test_workflow_steps_work_in_their_agents_scope_beside_scoped_agents() -> None:
    """A workflow's journal anchor isn't an agent; that a scoped agent exists elsewhere
    in the app doesn't take knowledge away from its steps."""

    from cayu.workflows import step

    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        seen: dict[str, object] = {}
        app = _app(store, ScriptedModelProvider([*_Steps.turns(), *_Steps.turns()]))
        app.register_agent(AgentSpec(name="helper", model="model"), tools=[_Records(store, seen)])
        app.register_agent(
            AgentSpec(name="seller", model="model"),
            knowledge_scope=SALES,
            tools=[_Records(store, seen)],
        )
        ctx = _Steps.context(app, "wf-knowledge")
        try:
            await ctx.start()
            await step(ctx, agent="helper", step_id="unscoped", prompt="go", schema=_Steps.SCHEMA)
            await step(ctx, agent="seller", step_id="scoped", prompt="go", schema=_Steps.SCHEMA)
        finally:
            await app.aclose()
        assert seen["seller"] == {"sales-pipeline"}
        assert seen["helper"] == {
            "research-notes",
            "research-other-team",
            "sales-pipeline",
            "shared-guide",
            "shared-unlabelled",
        }

    asyncio.run(scenario())


def test_workflow_steps_started_by_a_scoped_agent_stay_inside_its_scope() -> None:
    from cayu.workflows import step

    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        seen: dict[str, object] = {}

        class RunsSteps(Tool):
            spec = ToolSpec(
                name="run_steps",
                description="Run a workflow of steps.",
                input_schema={"type": "object", "properties": {}},
                max_terminal_payload_bytes=1024,
            )

            async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
                workflow = _Steps.context(app, "wf-from-researcher")
                await workflow.start()
                for agent in ("helper", "analyst"):
                    await step(
                        workflow, agent=agent, step_id=agent, prompt="go", schema=_Steps.SCHEMA
                    )
                return ToolResult(content="ok")

        provider = ScriptedModelProvider(
            [*_turns(("run_steps", {}))[:1], *_Steps.turns(), *_Steps.turns(), *_turns()]
        )
        app = _app(store, provider)
        app.register_agent(
            AgentSpec(name="researcher", model="model"),
            knowledge_scope=RESEARCH,
            tools=[RunsSteps()],
        )
        app.register_agent(AgentSpec(name="helper", model="model"), tools=[_Records(store, seen)])
        app.register_agent(
            AgentSpec(name="analyst", model="model"),
            knowledge_scope=AgentKnowledgeScope(namespace="research"),
            tools=[_Records(store, seen)],
        )
        await _run(app, "researcher")
        assert seen == {
            "helper": {"research-notes", "shared-guide"},
            "analyst": {"research-notes"},
        }

    asyncio.run(scenario())


def test_agents_sharing_a_namespace_with_different_labels_keep_separate_entries() -> None:
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=KnowledgeAccessScope.privileged())
        tool = RememberKnowledgeTool()
        written = {}
        for team in ("research", "sales"):
            scope = AgentKnowledgeScope(namespace="notes", required_labels={"team": team})
            with agent_knowledge_scope(scope):
                result = await tool.run(
                    ToolContext(session_id=team, agent_name=team, knowledge_store=store),
                    {"text": "Atlas launches on Friday."},
                )
            assert result.structured is not None
            assert result.structured.get("written") is True, result.structured
            written[team] = result.structured["entry"]["entry_id"]
        assert written["research"] != written["sales"]
        for team, entry_id in written.items():
            entry = await store.get_entry(entry_id)
            assert entry is not None and entry.labels == {"team": team}
        # Remembering it again in one agent finds that agent's entry, not the other's.
        with agent_knowledge_scope(
            AgentKnowledgeScope(namespace="notes", required_labels={"team": "sales"})
        ):
            again = await tool.run(
                ToolContext(session_id="sales-2", agent_name="sales", knowledge_store=store),
                {"text": "Atlas launches on Friday."},
            )
        assert again.structured is not None
        assert again.structured["entry"]["entry_id"] == written["sales"]
        assert again.structured["written"] is False

    asyncio.run(scenario())


def test_nested_work_runs_in_every_enclosing_agents_scope() -> None:
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        with agent_knowledge_scope(RESEARCH):
            assert await _readable(store) == {"research-notes", "shared-guide"}
            with agent_knowledge_scope(None):
                assert await _readable(store) == {"research-notes", "shared-guide"}
            with (
                agent_knowledge_scope(SALES),
                pytest.raises(KnowledgeAccessDenied, match="shares no namespace"),
            ):
                await _readable(store)
        assert "sales-pipeline" in await _readable(store)

    asyncio.run(scenario())


class _AdoptsProfiles:
    """An execution-profile policy that lets an operator fork onto another agent."""

    @staticmethod
    def policy():
        from cayu.runtime.execution_profiles import (
            ExecutionProfileAuthorityDecision,
            ExecutionProfilePolicy,
            ExecutionProfilePolicyAction,
            ExecutionProfilePolicyResult,
        )

        class Adopts(ExecutionProfilePolicy):
            @property
            def identity(self) -> str:
                return "tests:agent-scope-adoption:v1"

            async def decide(self, request) -> ExecutionProfilePolicyResult:
                return ExecutionProfilePolicyResult(
                    action=ExecutionProfilePolicyAction.ADOPT,
                    reason="Approved test profile adoption.",
                    authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
                )

        return Adopts()

    @staticmethod
    async def fork(app: CayuApp, source_id: str, fork_id: str, agent: str | None) -> None:
        from cayu.approvals.tools import ResolutionActor, ResolutionActorSource
        from cayu.runtime.execution_profiles import ExecutionProfileAdoptionIntent
        from cayu.sessions.forks import ForkExecutionProfileSelection

        request = (
            ForkSessionRequest(source_session_id=source_id, session_id=fork_id)
            if agent is None
            else ForkSessionRequest(
                source_session_id=source_id,
                session_id=fork_id,
                agent_name=agent,
                execution_profile_selection=ForkExecutionProfileSelection.CURRENT_CHILD,
                profile_adoption=ExecutionProfileAdoptionIntent(
                    idempotency_key=f"fork-{fork_id}",
                    reason="Hand the work to the helper.",
                    requested_by=ResolutionActor(
                        subject="operator", source=ResolutionActorSource.REQUEST
                    ),
                ),
            )
        )
        async for _event in app.fork_session(request):
            pass

    @staticmethod
    async def resume(app: CayuApp, session_id: str, text: str = "look again") -> None:
        events = [
            event
            async for event in app.resume(
                ResumeRequest(session_id=session_id, messages=[Message.text("user", text)])
            )
        ]
        assert events[-1].type.value == "session.completed", [
            (event.type.value, event.payload) for event in events[-3:]
        ]


def _stored_scopes(session) -> list[dict]:
    from cayu.session_metadata import AGENT_KNOWLEDGE_SCOPE_METADATA_KEY

    return session.metadata.get(AGENT_KNOWLEDGE_SCOPE_METADATA_KEY, {}).get("scopes", [])


def test_forking_a_scoped_agents_session_onto_an_unscoped_agent_keeps_the_scope() -> None:
    """The fork carries the source's transcript, so it carries what the scoped agent read:
    it keeps the source agent's scope, through its tools and automatic recall, and so does
    a fork of that fork."""

    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        seen: dict[str, object] = {}
        provider = ScriptedModelProvider(
            [*_turns(), *_turns(("records", {})), *_turns(("records", {}))]
        )
        app = _recall_app(store, provider, execution_profile_policy=_AdoptsProfiles.policy())
        # Its tools are the fork's capability ceiling.
        app.register_agent(
            AgentSpec(name="researcher", model="model"),
            knowledge_scope=RESEARCH,
            tools=[_Records(store, seen)],
        )
        app.register_agent(
            AgentSpec(name="helper", model="model"),
            tools=[_Records(store, seen)],
            context_policy=_recall_policy("research"),
        )
        app.register_agent(AgentSpec(name="writer", model="model"), tools=[_Records(store, seen)])
        try:
            async for _event in app.run(
                RunRequest(
                    agent_name="researcher",
                    session_id="root",
                    messages=[Message.text("user", "Read the Atlas launch notes.")],
                )
            ):
                pass
            root = await app.session_store.load("root")
            assert root is not None
            assert _stored_scopes(root) == [RESEARCH.model_dump(mode="json")]
            await _AdoptsProfiles.fork(app, "root", "helper-fork", "helper")
            await _AdoptsProfiles.resume(app, "helper-fork", "What do the Atlas launch notes say?")
            assert seen.pop("helper") == {"research-notes", "shared-guide"}
            helper_prompt = _prompt(provider.requests[1])
            assert "research-notes" in helper_prompt
            assert "research-other-team" not in helper_prompt
            await _AdoptsProfiles.fork(app, "helper-fork", "writer-fork", "writer")
            await _AdoptsProfiles.resume(app, "writer-fork")
            assert seen == {"writer": {"research-notes", "shared-guide"}}
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_forking_a_session_stored_without_a_scope_takes_its_agents_registered_scope() -> None:
    """A session created before its agent had a scope (or before scopes were stored) has
    no entry; a fork made where the agent is registered with a scope takes it then."""

    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        sessions = InMemorySessionStore()
        seen: dict[str, object] = {}
        provider = ScriptedModelProvider([*_turns(), *_turns(("records", {}))])

        def build(*, scoped: bool) -> CayuApp:
            app = CayuApp(
                session_store=sessions,
                enable_logging=False,
                execution_profile_policy=_AdoptsProfiles.policy(),
            )
            app.register_provider(provider, default=True)
            app.register_environment(
                Environment(EnvironmentSpec(name="local"), knowledge_store=store), default=True
            )
            app.register_agent(
                AgentSpec(name="researcher", model="model"),
                tools=[_Records(store, seen)],
                **({"knowledge_scope": RESEARCH} if scoped else {}),
            )
            app.register_agent(
                AgentSpec(name="helper", model="model"), tools=[_Records(store, seen)]
            )
            return app

        before = build(scoped=False)
        try:
            async for _event in before.run(
                RunRequest(
                    agent_name="researcher", session_id="old", messages=[Message.text("user", "go")]
                )
            ):
                pass
        finally:
            await before.aclose()
        old = await sessions.load("old")
        assert old is not None and _stored_scopes(old) == []
        now = build(scoped=True)
        try:
            await _AdoptsProfiles.fork(now, "old", "helper-fork", "helper")
            await _AdoptsProfiles.resume(now, "helper-fork")
        finally:
            await now.aclose()
        assert seen == {"helper": {"research-notes", "shared-guide"}}

    asyncio.run(scenario())


def test_a_session_whose_agent_is_unknown_here_cannot_be_forked() -> None:
    """Whether a session's agent is scoped can't be told where that agent isn't
    registered, so forking it there is refused rather than left unrestricted."""

    async def scenario() -> None:
        sessions = InMemorySessionStore()
        first = CayuApp(session_store=sessions, enable_logging=False)
        first.register_provider(ScriptedModelProvider(_turns()), default=True)
        first.register_agent(AgentSpec(name="researcher", model="model"))
        try:
            async for _event in first.run(
                RunRequest(
                    agent_name="researcher", session_id="old", messages=[Message.text("user", "go")]
                )
            ):
                pass
        finally:
            await first.aclose()
        other = CayuApp(
            session_store=sessions,
            enable_logging=False,
            execution_profile_policy=_AdoptsProfiles.policy(),
        )
        other.register_provider(ScriptedModelProvider([]), default=True)
        other.register_agent(AgentSpec(name="helper", model="model"), knowledge_scope=SALES)
        try:
            with pytest.raises(KeyError, match="Source agent must be registered"):
                await _AdoptsProfiles.fork(other, "old", "helper-fork", "helper")
            assert await sessions.load("helper-fork") is None
        finally:
            await other.aclose()

    asyncio.run(scenario())


def test_a_rollover_successor_of_a_scoped_session_keeps_its_scope() -> None:
    from tests.core.test_session_rollover import _SummaryCompactor

    from cayu.context.base import CheckpointCompactionContextPolicy

    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=APP_SCOPE)
        await _seed(store)
        seen: dict[str, object] = {}
        provider = ScriptedModelProvider(
            [*_turns(), *_turns(), *_turns(), *_turns(("records", {})), *_turns(("records", {}))]
        )
        app = CayuApp(enable_logging=False, execution_profile_policy=_AdoptsProfiles.policy())
        app.register_provider(provider, default=True)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), knowledge_store=store), default=True
        )
        app.register_agent(
            AgentSpec(name="researcher", model="model"),
            knowledge_scope=RESEARCH,
            tools=[_Records(store, seen)],
            context_policy=CheckpointCompactionContextPolicy(
                compactor=_SummaryCompactor(), max_user_turns=1, compact_after_messages=3
            ),
        )
        app.register_agent(AgentSpec(name="helper", model="model"), tools=[_Records(store, seen)])
        try:
            async for _event in app.run(
                RunRequest(
                    agent_name="researcher",
                    session_id="daily",
                    messages=[Message.text("user", "check monday")],
                )
            ):
                pass
            for day in ("tuesday", "wednesday"):
                async for _event in app.resume(
                    ResumeRequest(session_id="daily", messages=[Message.text("user", day)])
                ):
                    pass
            rollover = await app.roll_over_session("daily", successor_session_id="daily-2")
            successor = await app.session_store.load(rollover.successor_session_id)
            assert successor is not None
            assert _stored_scopes(successor) == [RESEARCH.model_dump(mode="json")]
            await _AdoptsProfiles.resume(app, "daily-2")
            assert seen.pop("researcher") == {"research-notes", "shared-guide"}
            await _AdoptsProfiles.fork(app, "daily-2", "helper-fork", "helper")
            await _AdoptsProfiles.resume(app, "helper-fork")
            assert seen == {"helper": {"research-notes", "shared-guide"}}
        finally:
            await app.aclose()

    asyncio.run(scenario())
