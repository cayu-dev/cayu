"""A controller's host-tool allowance given as a rule over what each tool declares."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_session_fork_overlays import (
    CONTROLLER,
    HOST_AGENT,
    LOOKUP,
    SUBJECT,
    USAGE,
    ControllerMcpSession,
    RecordingToolPolicy,
    ScriptedProvider,
    _calls,
    _completed,
    _controller_server,
    _controller_toolset,
    _drain,
    _forbidden,
    _fork_request,
    _http,
    _overlay,
    _run_trunk,
    durable_budget_ledger,
    fork_budget_limit,
)

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.events import Event
from cayu.fork_controllers import (
    ForkAgentHostTools,
    ForkController,
    ForkControllerDenied,
    ForkHostToolRule,
)
from cayu.mcp import McpServerSpec, McpToolDefinition, McpToolset
from cayu.observability.hooks import RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.runtime._tool_effect_state import ToolEffectReconciliationRequired
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import SessionExecutionProfiles
from cayu.sessions.checkpoints import INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionsRecoveryRequest,
)
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.session_wakes import (
    SessionWakeOutcome,
    deliver_session_wake,
    reconcile_session_wakes,
    session_wake_attempts,
)
from cayu.tools import ToolCapabilityCeiling
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.sleep_until import SleepUntilTool
from cayu.tools.subagents import SubagentSpec, SubagentTool

RULE = ForkHostToolRule.EFFECT_FREE_WITHOUT_APPROVAL
PAYROLL = "payroll"
# The host MCP server's read tool: its ``none`` effect comes from the server's readOnlyHint.
MCP_FIND = "mcp__ledgerdb__find"


class HostTool(Tool):
    """A host tool that declares ``effect`` and records each call that reaches it."""

    def __init__(self, name: str, effect: ToolEffect) -> None:
        super().__init__(
            ToolSpec(
                name=name,
                description=f"The host's {name.replace('_', ' ')}.",
                input_schema={"type": "object"},
                effect=effect,
                max_terminal_payload_bytes=4096,
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name=f"tests:host-tool-rule:{name}",
                    behavior_version="1",
                    implementation_version="1",
                ),
            )
        )
        self.calls: list[dict[str, Any]] = []

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.calls.append(args)
        return ToolResult(content=f"{self.spec.name} ran")


def _host_mcp_toolset() -> McpToolset:
    session = ControllerMcpSession(
        (
            McpToolDefinition(
                name="find",
                description="Find a ledger row.",
                input_schema={"type": "object"},
                annotations={"readOnlyHint": True},
            ),
        )
    )
    spec = McpServerSpec(name="ledgerdb", connection_id="ledgerdb", url="https://db.example/mcp")
    return McpToolset(server=spec, session=session, definitions=session.definitions)


def _tools(read_ledger_effect: ToolEffect = ToolEffect.NONE) -> dict[str, HostTool]:
    return {
        # Effect-free, and policy lets it run: the only tool the rule admits.
        "read_ledger": HostTool("read_ledger", read_ledger_effect),
        # Writes somewhere, with no idempotency claim.
        "post_journal": HostTool("post_journal", ToolEffect.EXTERNAL),
        # Writes, but a repeat collapses downstream: still a write.
        "reserve_number": HostTool("reserve_number", ToolEffect.IDEMPOTENT),
        # Effect-free, but a person approves every call.
        "submit_close": HostTool("submit_close", ToolEffect.NONE),
    }


def _app(
    store,
    provider: ScriptedProvider,
    *,
    tools: dict[str, HostTool] | None = None,
    gated: frozenset[str] = frozenset({"submit_close"}),
    controller: dict[str, Any] | None = None,
    served: bool = True,
    enroll: bool = True,
    hooks: tuple[Any, ...] = (),
) -> tuple[CayuApp, dict[str, HostTool], Any]:
    tools = _tools() if tools is None else tools
    app = CayuApp(
        session_store=store, enable_logging=False, budget_ledger=durable_budget_ledger(store)
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name=HOST_AGENT, model="fake-model", system_prompt="Close the books."),
        tools=[*tools.values(), *_host_mcp_toolset().tools],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=gated),
        runtime_hooks=list(hooks),
    )
    # A custom policy Cayu can't read: every tool's approval is unknown.
    app.register_agent(
        AgentSpec(name=PAYROLL, model="fake-model"),
        tools=[HostTool("read_ledger", ToolEffect.NONE)],
        tool_policy=RecordingToolPolicy(),
    )
    toolset, controller_server = _controller_toolset() if served else (None, None)
    if enroll:
        options: dict[str, Any] = {"host_tool_rule": RULE}
        options.update(controller or {})
        app.enroll_fork_controller(
            ForkController(
                name=CONTROLLER,
                subjects=(SUBJECT,),
                agents=(HOST_AGENT, PAYROLL),
                mcp_toolsets=() if toolset is None else (toolset,),
                allow_model_runs=True,
                fork_budget_limit=fork_budget_limit(),
                **options,
            )
        )
    return app, tools, controller_server


def test_the_rule_admits_effect_free_tools_that_run_without_approval() -> None:
    async def scenario():
        provider = ScriptedProvider(
            [_completed("closed"), _calls("read_ledger", {"month": "09"}), _completed("found")]
        )
        store = InMemorySessionStore()
        app, tools, controller_server = _app(store, provider)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        enrollment = controller.enrollment()
        # The fork omits its ceiling, so it gets what the rule admits.
        await _drain(controller.fork(_fork_request(tool_capability_ceiling=None)))
        await _drain(
            controller.resume(
                ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Read.")])
            )
        )
        refused = {}
        for index, name in enumerate(
            ("post_journal", "reserve_number", "submit_close", MCP_FIND), start=1
        ):
            refused[name] = await _forbidden(
                controller.fork(
                    _fork_request(
                        f"compass-refused-{index}",
                        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=(name,)),
                    )
                )
            )
        http = await _http(
            _controller_server(app),
            "POST",
            "/fork-controller/fork",
            json=_fork_request(
                "compass-http",
                tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("post_journal",)),
            ).model_dump(mode="json"),
        )
        answer = await _http(_controller_server(app), "GET", "/fork-controller/enrollment")
        return store, provider, tools, controller_server, enrollment, refused, http, answer

    store, provider, tools, controller_server, enrollment, refused, http, answer = asyncio.run(
        scenario()
    )
    trunk = asyncio.run(store.load("trunk"))
    assert trunk is not None
    assert {"read_ledger", "post_journal", "submit_close", MCP_FIND} <= set(
        trunk.tool_capability_ceiling.tool_names
    )
    child = asyncio.run(store.load("compass-child"))
    assert child is not None
    assert child.tool_capability_ceiling.tool_names == ("read_ledger", LOOKUP)
    assert sorted(tool["name"] for tool in provider.requests[1].tools) == sorted(
        ["read_ledger", LOOKUP]
    )
    # The admitted tool ran for real; nothing else was reachable.
    assert tools["read_ledger"].calls == [{"month": "09"}]
    assert all(not tool.calls for name, tool in tools.items() if name != "read_ledger")
    assert controller_server.calls == []
    # Every other kind is refused before any child exists, exactly as an unlisted name is.
    assert all(isinstance(denial, ForkControllerDenied) for denial in refused.values())
    for index in range(1, 5):
        assert asyncio.run(store.load(f"compass-refused-{index}")) is None
    assert http.status_code == 403 and http.json() == {"detail": "Fork controller access denied."}
    assert asyncio.run(store.load("compass-http")) is None
    # The enrollment says which tools run, per agent. Payroll's policy can't be read, so
    # its effect-free tool is not admitted.
    assert enrollment.host_tool_rule is RULE
    assert enrollment.host_tools == ()
    assert enrollment.agent_host_tools == (
        ForkAgentHostTools(agent=HOST_AGENT, host_tools=("read_ledger",), by_rule=("read_ledger",)),
        ForkAgentHostTools(agent=PAYROLL, host_tools=(), by_rule=()),
    )
    assert answer.status_code == 200
    body = answer.json()
    assert body == enrollment.model_dump(mode="json")
    assert body["host_tool_rule"] == "effect_free_without_approval"
    assert body["excluded_host_tools"] == []
    assert body["agent_host_tools"] == [
        {"agent": HOST_AGENT, "host_tools": ["read_ledger"], "by_rule": ["read_ledger"]},
        {"agent": PAYROLL, "host_tools": [], "by_rule": []},
    ]


def test_the_allowance_is_the_forked_agents_own() -> None:
    """A tool the rule admits for one agent is not admitted for another that shares its name."""

    async def scenario():
        provider = ScriptedProvider([_completed("paid")])
        store = InMemorySessionStore()
        app, _tools, _server = _app(store, provider, served=False)
        await _drain(
            app.run(
                RunRequest(
                    session_id="trunk",
                    agent_name=PAYROLL,
                    messages=[Message.text("user", "Run payroll.")],
                )
            )
        )
        controller = app.fork_controller_access(SUBJECT)
        explicit = await _forbidden(
            controller.fork(
                _fork_request(
                    "payroll-explicit",
                    tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("read_ledger",)),
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        await _drain(
            controller.fork(
                _fork_request(
                    "payroll-inherited",
                    tool_capability_ceiling=None,
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        return store, explicit

    store, explicit = asyncio.run(scenario())
    assert isinstance(explicit, ForkControllerDenied)
    assert asyncio.run(store.load("payroll-explicit")) is None
    inherited = asyncio.run(store.load("payroll-inherited"))
    assert inherited is not None and inherited.tool_capability_ceiling.tool_names == ()


def test_names_and_the_rule_combine_and_exclusions_narrow_only_the_rule() -> None:
    async def scenario(controller: dict[str, Any]):
        store = InMemorySessionStore()
        app, _tools, _server = _app(
            store, ScriptedProvider([_completed("closed")]), controller=controller
        )
        await _run_trunk(app)
        access = app.fork_controller_access(SUBJECT)
        await _drain(access.fork(_fork_request(tool_capability_ceiling=None)))
        child = await store.load("compass-child")
        assert child is not None
        return child.tool_capability_ceiling.tool_names, access.enrollment()

    # A name is allowed whatever its effect, as without the rule; the rule adds to it.
    names_and_rule, enrollment = asyncio.run(scenario({"host_tools": ("post_journal",)}))
    assert names_and_rule == ("read_ledger", "post_journal", LOOKUP)
    assert enrollment.agent_host_tools[0] == ForkAgentHostTools(
        agent=HOST_AGENT, host_tools=("post_journal", "read_ledger"), by_rule=("read_ledger",)
    )
    # An exclusion keeps a tool out of the rule. A name no agent registers is ignored.
    excluded, enrollment = asyncio.run(
        scenario({"excluded_host_tools": ("read_ledger", "dropped_in_a_later_release")})
    )
    assert excluded == (LOOKUP,)
    assert enrollment.excluded_host_tools == ("read_ledger", "dropped_in_a_later_release")
    assert enrollment.agent_host_tools[0] == ForkAgentHostTools(agent=HOST_AGENT, host_tools=())


def test_contradictory_rule_configuration_is_refused() -> None:
    def controller(**options: Any) -> ForkController:
        return ForkController(name=CONTROLLER, subjects=(SUBJECT,), agents=(HOST_AGENT,), **options)

    assert controller().host_tool_rule is None
    assert controller().excluded_host_tools == ()
    assert controller(host_tool_rule="effect_free_without_approval").host_tool_rule is RULE
    with pytest.raises(ValueError, match="needs one"):
        controller(excluded_host_tools=("read_ledger",))
    with pytest.raises(ValueError, match="both name post_journal"):
        controller(
            host_tool_rule=RULE,
            host_tools=("post_journal",),
            excluded_host_tools=("post_journal",),
        )
    with pytest.raises(ValueError, match="no other rule exists"):
        controller(host_tool_rule="effect_free")
    with pytest.raises(TypeError, match="ForkHostToolRule"):
        controller(host_tool_rule=1)
    with pytest.raises(ValueError, match="must not repeat"):
        controller(host_tool_rule=RULE, excluded_host_tools=("a", "a"))
    with pytest.raises(TypeError, match="iterable of strings"):
        controller(host_tool_rule=RULE, excluded_host_tools="read_ledger")


def test_a_rule_that_admits_nothing_enrolls() -> None:
    app, _tools, _server = _app(
        InMemorySessionStore(),
        ScriptedProvider([]),
        tools={"post_journal": HostTool("post_journal", ToolEffect.EXTERNAL)},
    )
    enrollment = app.fork_controller_access(SUBJECT).enrollment()
    assert [entry.by_rule for entry in enrollment.agent_host_tools] == [(), ()]


@pytest.mark.parametrize("change", ["effect", "policy"])
def test_a_tool_that_stops_qualifying_revokes_existing_forks(tmp_path: Path, change: str) -> None:
    """A later release that changes the tool is the existing "removed from host_tools" case."""

    database = tmp_path / "host.sqlite"
    adoption = _fork_request().profile_adoption
    assert adoption is not None
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("read_ledger",)),
        profile_adoption=adoption.model_copy(
            update={
                "requested_by": ResolutionActor(
                    subject=SUBJECT, source=ResolutionActorSource.HTTP_AUTH
                )
            }
        ),
    )
    resume = ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Read.")])

    async def first_release() -> str:
        app, _tools, _server = _app(
            SQLiteSessionStore(database), ScriptedProvider([_completed("closed")])
        )
        await _run_trunk(app)
        events = await _drain(app.fork_controller_access(SUBJECT).fork(request))
        return events[0].id

    async def release(qualifies: bool):
        tools = _tools(ToolEffect.NONE if qualifies or change == "policy" else ToolEffect.EXTERNAL)
        gated = frozenset({"submit_close"})
        if not qualifies and change == "policy":
            gated = gated | {"read_ledger"}
        provider = ScriptedProvider([])
        app, tools, _server = _app(SQLiteSessionStore(database), provider, tools=tools, gated=gated)
        controller = app.fork_controller_access(SUBJECT)
        replay: list[Event] | BaseException
        try:
            replay = await _drain(controller.fork(request))
        except ForkControllerDenied as exc:
            replay = exc
        resumed = await _forbidden(controller.resume(resume))
        server = _controller_server(app)
        http_replay = await _http(
            server, "POST", "/fork-controller/fork", json=request.model_dump(mode="json")
        )
        http_resume = await _http(
            server, "POST", "/fork-controller/resume", json=resume.model_dump(mode="json")
        )
        return replay, resumed, http_replay, http_resume, provider, tools, controller.enrollment()

    fork_event_id = asyncio.run(first_release())
    replay, resumed, http_replay, http_resume, provider, tools, enrollment = asyncio.run(
        release(qualifies=False)
    )
    assert isinstance(replay, ForkControllerDenied)
    assert isinstance(resumed, ForkControllerDenied)
    assert http_replay.status_code == 403 and http_resume.status_code == 403
    assert provider.requests == []
    assert tools["read_ledger"].calls == []
    assert enrollment.agent_host_tools[0].by_rule == ()
    child = asyncio.run(SQLiteSessionStore(database).load("compass-child"))
    # The durable ceiling is never rewritten; the rule is evaluated against it.
    assert child is not None
    assert child.tool_capability_ceiling.tool_names == ("read_ledger", LOOKUP)

    # Once the tool qualifies again, the same fork replays exactly.
    replay, *_rest = asyncio.run(release(qualifies=True))
    assert not isinstance(replay, BaseException)
    assert [event.id for event in replay] == [fork_event_id]


def _profiles(profiles: SessionExecutionProfiles) -> dict[str, Any]:
    """A session's stored profiles, without the id each invocation draws at random."""

    dumped = profiles.model_dump(mode="json")
    if dumped["active_invocation"] is not None:
        dumped["active_invocation"].pop("interaction_id")
    return dumped


def test_the_rule_changes_no_execution_profile() -> None:
    """The agent's own sessions are unaffected, and a fork's profile is the named one's."""

    async def scenario(controller: dict[str, Any] | None):
        store = InMemorySessionStore()
        app, _tools, _server = _app(
            store,
            ScriptedProvider([_completed("closed")]),
            enroll=controller is not None,
            controller=controller,
        )
        own = await app.inspect_run_execution_profile(
            RunRequest(agent_name=HOST_AGENT, messages=[Message.text("user", "Close.")])
        )
        await _run_trunk(app)
        trunk = _profiles(await app.inspect_session_execution_profiles("trunk"))
        if controller is None:
            return own, trunk, None, None
        await _drain(
            app.fork_controller_access(SUBJECT).fork(_fork_request(tool_capability_ceiling=None))
        )
        child = await store.load("compass-child")
        assert child is not None
        return (
            own,
            trunk,
            child.tool_capability_ceiling,
            _profiles(await app.inspect_session_execution_profiles("compass-child")),
        )

    without = asyncio.run(scenario(None))
    by_rule = asyncio.run(scenario({}))
    # The same allowance as the rule's, given as a name and with no rule.
    by_name = asyncio.run(scenario({"host_tool_rule": None, "host_tools": ("read_ledger",)}))
    assert by_rule[0] == by_name[0] == without[0]
    assert by_rule[1] == by_name[1] == without[1]
    assert by_rule[1]["expected"] is not None
    assert by_rule[2] == by_name[2] == ToolCapabilityCeiling(tool_names=("read_ledger", LOOKUP))
    assert by_rule[3] == by_name[3]
    assert by_rule[3] is not None and by_rule[3]["expected"] is not None


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2027, 1, 15, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def _sleeper_app(
    sessions,
    tasks,
    clock: _Clock,
    provider: ScriptedProvider,
    *,
    controller: dict[str, Any] | None,
    hooks: tuple[Any, ...] = (),
) -> tuple[CayuApp, dict[str, HostTool]]:
    tools = {
        "read_ledger": HostTool("read_ledger", ToolEffect.NONE),
        "post_journal": HostTool("post_journal", ToolEffect.EXTERNAL),
        "reserve_number": HostTool("reserve_number", ToolEffect.IDEMPOTENT),
    }
    app = CayuApp(
        session_store=sessions,
        task_store=tasks,
        clock=clock,
        enable_logging=False,
        budget_ledger=durable_budget_ledger(sessions),
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name=HOST_AGENT, model="fake-model", system_prompt="Close the books."),
        tools=[SleepUntilTool(), *tools.values()],
        runtime_hooks=list(hooks),
    )
    # Another agent, so a controller can be enrolled without the host agent.
    app.register_agent(AgentSpec(name=PAYROLL, model="fake-model"))
    if controller is not None:
        options: dict[str, Any] = {
            "name": CONTROLLER,
            "subjects": (SUBJECT,),
            "allow_model_runs": True,
            "fork_budget_limit": fork_budget_limit(),
            "host_tool_rule": RULE,
            **controller,
        }
        app.enroll_fork_controller(ForkController(**{"agents": (HOST_AGENT,), **options}))
    return app, tools


def test_the_rule_never_admits_a_tool_that_pauses_the_session() -> None:
    """A fork could park itself and be continued by its wake, outside the controller."""

    from cayu.fork_controllers import tool_pauses_session

    sessions = InMemorySessionStore()
    app, _tools = _sleeper_app(
        sessions, InMemoryTaskStore(), _Clock(), ScriptedProvider([]), controller={}
    )
    enrollment = app.fork_controller_access(SUBJECT).enrollment()
    assert enrollment.agent_host_tools[0].by_rule == ("read_ledger",)
    registered = app._get_registered_agent(HOST_AGENT)
    assert tool_pauses_session(registered.tools["sleep_until"].tool)
    assert not tool_pauses_session(registered.tools["read_ledger"].tool)
    # A host that names it still can, and its forks stay under the checks below.
    named, _tools = _sleeper_app(
        InMemorySessionStore(),
        InMemoryTaskStore(),
        _Clock(),
        ScriptedProvider([]),
        controller={"host_tools": ("sleep_until",)},
    )
    entry = named.fork_controller_access(SUBJECT).enrollment().agent_host_tools[0]
    assert entry.host_tools == ("read_ledger", "sleep_until")
    assert entry.by_rule == ("read_ledger",)


#: How the host revokes a sleeping fork, as the restart it wakes into enrolls it.
REVOCATIONS: dict[str, dict[str, Any] | None] = {
    # The host took read_ledger off the rule.
    "narrowed": {"host_tools": ("sleep_until",), "excluded_host_tools": ("read_ledger",)},
    # The host no longer enrolls the controller at all.
    "unenrolled": None,
    # The host enrolls it with model runs off.
    "model_runs_off": {
        "host_tools": ("sleep_until",),
        "allow_model_runs": False,
        "fork_budget_limit": None,
    },
    # Only an unrelated controller is enrolled.
    "another_controller_only": {
        "name": "auditor",
        "subjects": ("svc:auditor",),
        "host_tools": ("sleep_until",),
    },
}


@pytest.mark.parametrize(
    ("revocation", "same_round"),
    [
        ("narrowed", False),
        ("narrowed", True),
        ("unenrolled", True),
        ("model_runs_off", True),
        ("another_controller_only", True),
    ],
)
def test_a_woken_fork_does_not_run_once_its_controller_may_not_run_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, revocation: str, same_round: bool
) -> None:
    """A wake continues a fork with no controller; it must not run past a revocation.

    The fork sleeps, and the host restarts having narrowed the allowance,
    unenrolled the controller, turned its model runs off, or enrolled only
    another controller. With ``same_round`` the model planned ``read_ledger``
    beside the sleep, so the woken round itself would run it. The wake is
    delivered, the call is refused before it starts, and the next step's gate
    fails the fork: one ending, with the reason, and nothing left pending.
    """

    sessions_path, tasks_path = tmp_path / "sessions.sqlite", tmp_path / "tasks.sqlite"
    clock = _Clock()
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("sleep_until", "read_ledger")),
        execution_profile_selection="inherit_parent",
        profile_adoption=None,
        overlay=_overlay(tools=()),
    )
    sleep = ModelStreamEvent.tool_call(
        id="call-sleep", name="sleep_until", arguments={"duration_seconds": 30}
    )
    read = ModelStreamEvent.tool_call(id="call-read", name="read_ledger", arguments={"month": "09"})
    calls = ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE})

    async def first_release() -> dict[str, Any]:
        sessions = SQLiteSessionStore(sessions_path)
        provider = ScriptedProvider(
            [_completed("closed"), [sleep, read, calls] if same_round else [sleep, calls]]
        )
        app, tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            provider,
            controller={"host_tools": ("sleep_until",)},
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(request))
        await _drain(
            controller.resume(
                ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Wait.")])
            )
        )
        child = await sessions.load("compass-child")
        assert child is not None and child.status is SessionStatus.INTERRUPTED
        assert tools["read_ledger"].calls == []
        checkpoint = await sessions.load_checkpoint("compass-child")
        assert checkpoint is not None
        return checkpoint["pending_wake"]["continuation"]

    async def later_release(pending: dict[str, Any]):
        sessions = SQLiteSessionStore(sessions_path)
        # Were the fork to run on, it would read the ledger and then answer.
        provider = ScriptedProvider([[read, calls], _completed("read it")])
        app, tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            provider,
            controller=REVOCATIONS[revocation],
        )
        clock.now += timedelta(seconds=30)
        woke = await deliver_session_wake(
            app, session_id="compass-child", wake_id=pending["input_id"]
        )
        attempts = len(await session_wake_attempts(app, pending["input_id"]))
        await reconcile_session_wakes(app)
        after_reconcile = len(await session_wake_attempts(app, pending["input_id"]))
        actions = await sessions.query_pending_actions(
            PendingActionQuery(session_id="compass-child")
        )
        child = await sessions.load("compass-child")
        events = await sessions.load_events("compass-child")
        return woke, child, events, tools, provider, (attempts, after_reconcile), actions

    pending = asyncio.run(first_release())
    with caplog.at_level(logging.WARNING):
        woke, child, events, tools, provider, attempts, actions = asyncio.run(
            later_release(pending)
        )
    assert woke is SessionWakeOutcome.CONTINUED
    # Nothing of the round ran and no model step ran.
    assert tools["read_ledger"].calls == []
    assert provider.requests == []
    reads = [event for event in events if event.tool_name == "read_ledger"]
    if same_round:
        assert [event.type for event in reads] == [EventType.TOOL_CALL_BLOCKED]
        assert reads[0].payload["blocked_by"] == "fork_controller_allowance"
    else:
        assert reads == []
    # One ending, with the reason and the way forward, and nothing left pending.
    assert child is not None and child.status is SessionStatus.FAILED
    assert [event.type for event in events].count(EventType.SESSION_FAILED) == 1
    assert events[-1].type is EventType.SESSION_FAILED
    assert events[-1].payload["error_type"] == "ForkControllerDenied"
    reason = events[-1].payload["error"]
    if revocation == "narrowed":
        assert "read_ledger" in reason and "Fork again from the source" in reason
    elif revocation == "model_runs_off":
        assert "allow_model_runs" in reason
    else:
        assert "no longer enrolled" in reason
    assert actions.actions == []
    assert attempts[1] == attempts[0]
    assert not [record for record in caplog.records if "retry window" in record.getMessage()]


def test_without_a_controller_a_sleeping_session_is_unchanged() -> None:
    """The checks read nothing outside a controller's lineage: the agent's own session wakes."""

    async def scenario():
        clock = _Clock()
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore(clock=clock)
        provider = ScriptedProvider(
            [
                _calls("sleep_until", {"duration_seconds": 30}),
                _calls("read_ledger", {"month": "09"}),
                _completed("read it"),
            ]
        )
        app, tools = _sleeper_app(sessions, tasks, clock, provider, controller=None)
        own = await app.inspect_run_execution_profile(
            RunRequest(agent_name=HOST_AGENT, messages=[Message.text("user", "Close.")])
        )
        await _run_trunk(app)
        checkpoint = await sessions.load_checkpoint("trunk")
        assert checkpoint is not None
        pending = checkpoint["pending_wake"]["continuation"]
        clock.now += timedelta(seconds=30)
        woke = await deliver_session_wake(app, session_id="trunk", wake_id=pending["input_id"])
        return own, woke, await sessions.load("trunk"), tools

    own, woke, trunk, tools = asyncio.run(scenario())
    assert woke is SessionWakeOutcome.CONTINUED
    assert trunk is not None and trunk.status is SessionStatus.COMPLETED
    assert tools["read_ledger"].calls == [{"month": "09"}]

    # Enrolling a controller with the rule changes neither the agent's profile
    # nor how its own session sleeps and wakes.
    async def enrolled():
        clock = _Clock()
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore(clock=clock)
        provider = ScriptedProvider(
            [
                _calls("sleep_until", {"duration_seconds": 30}),
                _calls("read_ledger", {"month": "09"}),
                _completed("read it"),
            ]
        )
        app, tools = _sleeper_app(
            sessions, tasks, clock, provider, controller={"excluded_host_tools": ("read_ledger",)}
        )
        profile = await app.inspect_run_execution_profile(
            RunRequest(agent_name=HOST_AGENT, messages=[Message.text("user", "Close.")])
        )
        await _run_trunk(app)
        checkpoint = await sessions.load_checkpoint("trunk")
        assert checkpoint is not None
        pending = checkpoint["pending_wake"]["continuation"]
        clock.now += timedelta(seconds=30)
        await deliver_session_wake(app, session_id="trunk", wake_id=pending["input_id"])
        return profile, await sessions.load("trunk"), tools

    profile, trunk, tools = asyncio.run(enrolled())
    assert profile == own
    assert trunk is not None and trunk.status is SessionStatus.COMPLETED
    assert tools["read_ledger"].calls == [{"month": "09"}]


@pytest.mark.parametrize("rule", [False, True])
def test_a_subagent_under_a_fork_keeps_its_agents_tools(rule: bool) -> None:
    """A session created under a fork holds its own agent's ceiling, as before this check.

    A controller named the delegation tool; the fork's subagent calls a tool of
    its own agent that no allowance names. It runs, and the child's events are
    the same as with the allowance check taken out, with or without the rule.
    """

    async def scenario(checked: bool):
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _calls("subagent", {"agent": "helper", "task": "Look up vendor v1."}, "call-sub"),
                _calls("lookup_vendor", {"id": "v1"}, "call-vendor"),
                _completed("found"),
                _completed("done"),
            ]
        )
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        vendor = HostTool("lookup_vendor", ToolEffect.EXTERNAL)
        app.register_agent(
            AgentSpec(name=HOST_AGENT, model="fake-model", system_prompt="Close the books."),
            tools=[
                SubagentTool(
                    app,
                    agents={"helper": SubagentSpec(agent_name="helper", description="Look up.")},
                ),
                HostTool("read_ledger", ToolEffect.NONE),
            ],
        )
        app.register_agent(AgentSpec(name="helper", model="fake-model"), tools=[vendor])
        app.enroll_fork_controller(
            ForkController(
                name=CONTROLLER,
                subjects=(SUBJECT,),
                agents=(HOST_AGENT,),
                host_tools=("subagent",),
                allow_model_runs=True,
                fork_budget_limit=fork_budget_limit(),
                host_tool_rule=RULE if rule else None,
            )
        )
        if not checked:
            # As before the allowance was checked per call.
            app._tool_invocation._fork_lineage_tool_allowed = None
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(
                _fork_request(
                    tool_capability_ceiling=None,
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        await _drain(
            controller.resume(
                ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Go.")])
            )
        )
        [child] = (
            await store.list_sessions(SessionQuery(parent_session_id="compass-child"))
        ).sessions
        events = [
            (EventType(event.type).value, event.tool_name, event.payload.get("result"))
            for event in await store.load_events(child.id)
        ]
        return child, events, vendor

    child, events, vendor = asyncio.run(scenario(checked=True))
    _baseline, baseline, _vendor = asyncio.run(scenario(checked=False))
    assert child.agent_name == "helper"
    assert vendor.calls == [{"id": "v1"}]
    assert events == baseline
    assert not any(kind == "tool.call.blocked" for kind, _name, _result in events)


@pytest.mark.parametrize(
    ("revoked", "how"),
    [
        ("during_the_step", "narrowed"),
        ("as_the_round_starts", "narrowed"),
        ("as_the_round_starts", "unenrolled"),
        ("as_the_round_starts", "model_runs_off"),
    ],
)
def test_a_pausing_call_is_refused_once_the_allowance_drops_it(
    monkeypatch: pytest.MonkeyPatch, revoked: str, how: str
) -> None:
    """A fork whose next round holds only a pausing call no longer allowed: nothing sleeps.

    The host named ``sleep_until`` and takes it away while the fork runs,
    standing in for a restart. Changed during the model step, the budget
    evaluation after the step refuses the fork before its round. Changed as the
    round starts, the round plans the call as refused, so it neither pauses nor
    runs, and the fork is refused at its next check.
    """

    from dataclasses import replace

    from cayu.runtime._tool_round_executor import ToolRoundExecutor

    holder: dict[str, CayuApp] = {}

    def revoke() -> None:
        registry = holder["app"]._agent_registry
        enrolled = registry.fork_controller(CONTROLLER)
        if how == "unenrolled":
            del registry._fork_controllers[CONTROLLER]
        elif how == "model_runs_off":
            registry._fork_controllers[CONTROLLER] = replace(
                enrolled, allow_model_runs=False, fork_budget_limit=None
            )
        else:
            registry._fork_controllers[CONTROLLER] = replace(enrolled, host_tools=())

    class RevokingProvider(ScriptedProvider):
        async def stream(self, request):
            if revoked == "during_the_step" and len(self.requests) == 1:
                revoke()
            async for event in super().stream(request):
                yield event

    plan = ToolRoundExecutor.policy_plan

    async def revoking_plan(self, **kwargs):
        if revoked == "as_the_round_starts" and kwargs["session"].id == "compass-child":
            revoke()
        return await plan(self, **kwargs)

    monkeypatch.setattr(ToolRoundExecutor, "policy_plan", revoking_plan)

    async def scenario():
        clock = _Clock()
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore(clock=clock)
        provider = RevokingProvider(
            [_completed("closed"), _calls("sleep_until", {"duration_seconds": 30})]
        )
        app, _tools = _sleeper_app(
            sessions, tasks, clock, provider, controller={"host_tools": ("sleep_until",)}
        )
        holder["app"] = app
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(
                _fork_request(
                    tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("sleep_until",)),
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        with contextlib.suppress(ForkControllerDenied):
            await _drain(
                controller.resume(
                    ResumeRequest(
                        session_id="compass-child", messages=[Message.text("user", "Wait.")]
                    )
                )
            )
        return (
            await sessions.load("compass-child"),
            await sessions.load_events("compass-child"),
            await sessions.load_checkpoint("compass-child"),
            await tasks.list_tasks(),
            provider,
        )

    child, events, checkpoint, tasks, provider = asyncio.run(scenario())
    assert child is not None and child.status is SessionStatus.FAILED
    assert events[-1].type is EventType.SESSION_FAILED
    assert events[-1].payload["error_type"] == "ForkControllerDenied"
    # Nothing sleeps: no wake is pending, no wake task was written, and no
    # model step ran after the proposal.
    assert checkpoint is None or "pending_wake" not in checkpoint
    assert tasks == []
    assert len(provider.requests) == 2
    sleeps = [event for event in events if event.tool_name == "sleep_until"]
    if revoked == "during_the_step":
        assert sleeps == []
    else:
        # One blocked terminal and nothing else: no start, no hook, no tool.
        assert [event.type for event in sleeps] == [EventType.TOOL_CALL_BLOCKED]
        assert sleeps[0].payload["blocked_by"] == "fork_controller_allowance"


@pytest.mark.parametrize("tool", ["post_journal", "submit_close"])
def test_a_host_run_under_a_fork_behaves_as_before(tool: str) -> None:
    """A controller without a rule; the host runs a session with a fork as its parent.

    Its agent's tools behave exactly as with the allowance check taken out: an
    external tool runs, and a gated one asks a person, as before this check.
    """

    async def scenario(checked: bool):
        provider = ScriptedProvider(
            [_completed("closed"), _calls(tool, {"amount": 100}, "call-1"), _completed("done")]
        )
        store = InMemorySessionStore()
        app, tools, _server = _app(
            store,
            provider,
            served=False,
            controller={"host_tool_rule": None, "host_tools": ("read_ledger",)},
        )
        if not checked:
            app._tool_invocation._fork_lineage_tool_allowed = None
        await _run_trunk(app)
        await _drain(
            app.fork_controller_access(SUBJECT).fork(
                _fork_request(
                    tool_capability_ceiling=None,
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        await _drain(
            app.run(
                RunRequest(
                    agent_name=HOST_AGENT,
                    session_id="under-the-fork",
                    parent_session_id="compass-child",
                    messages=[Message.text("user", "Do it.")],
                )
            )
        )
        events = [
            (EventType(event.type).value, event.tool_name, event.payload.get("result"))
            for event in await store.load_events("under-the-fork")
        ]
        return events, tools, await store.load("under-the-fork")

    events, tools, child = asyncio.run(scenario(checked=True))
    baseline, _tools, _child = asyncio.run(scenario(checked=False))
    assert events == baseline
    assert child is not None
    if tool == "post_journal":
        assert tools["post_journal"].calls == [{"amount": 100}]
        assert child.status is SessionStatus.COMPLETED
    else:
        # The gate asks a person, as it does for any session the host runs.
        assert ("tool.call.approval_requested", "submit_close", None) in events
        assert tools["submit_close"].calls == []
    assert not any(kind == "tool.call.blocked" for kind, _name, _result in events)


def test_a_revoked_lineage_runs_nothing_in_a_subagent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once the controller is unenrolled, a subagent's planned call is not run either."""

    from cayu.runtime._tool_round_executor import ToolRoundExecutor

    holder: dict[str, CayuApp] = {}
    plan = ToolRoundExecutor.policy_plan

    async def unenrolling_plan(self, **kwargs):
        if kwargs["session"].parent_session_id == "compass-child":
            holder["app"]._agent_registry._fork_controllers.pop(CONTROLLER, None)
        return await plan(self, **kwargs)

    monkeypatch.setattr(ToolRoundExecutor, "policy_plan", unenrolling_plan)

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _calls("subagent", {"agent": "helper", "task": "Look up vendor v1."}, "call-sub"),
                _calls("lookup_vendor", {"id": "v1"}, "call-vendor"),
                _completed("found"),
                _completed("done"),
            ]
        )
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        holder["app"] = app
        app.register_provider(provider, default=True)
        vendor = HostTool("lookup_vendor", ToolEffect.EXTERNAL)
        app.register_agent(
            AgentSpec(name=HOST_AGENT, model="fake-model", system_prompt="Close the books."),
            tools=[
                SubagentTool(
                    app,
                    agents={"helper": SubagentSpec(agent_name="helper", description="Look up.")},
                )
            ],
        )
        app.register_agent(AgentSpec(name="helper", model="fake-model"), tools=[vendor])
        app.enroll_fork_controller(
            ForkController(
                name=CONTROLLER,
                subjects=(SUBJECT,),
                agents=(HOST_AGENT,),
                host_tools=("subagent",),
                allow_model_runs=True,
                fork_budget_limit=fork_budget_limit(),
            )
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(
                _fork_request(
                    tool_capability_ceiling=None,
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        with contextlib.suppress(ForkControllerDenied):
            await _drain(
                controller.resume(
                    ResumeRequest(
                        session_id="compass-child", messages=[Message.text("user", "Go.")]
                    )
                )
            )
        [child] = (
            await store.list_sessions(SessionQuery(parent_session_id="compass-child"))
        ).sessions
        return vendor, await store.load_events(child.id)

    vendor, events = asyncio.run(scenario())
    assert vendor.calls == []
    [blocked] = [event for event in events if event.type is EventType.TOOL_CALL_BLOCKED]
    assert blocked.tool_name == "lookup_vendor"
    assert blocked.payload["blocked_by"] == "fork_controller_allowance"


class RecordingHook(RuntimeHook):
    """Records every tool hook it is asked to run."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:host-tool-rule:recording-hook",
            behavior_version="1",
            implementation_version="1",
        )

    async def before_tool_call(self, context):
        self.calls.append(("before", context.tool_name))
        return None

    async def after_tool_call(self, context):
        self.calls.append(("after", context.tool_name))
        return None


#: A tool of each effect class: none (held by the rule), external and idempotent (named).
EFFECT_CLASSES = ("read_ledger", "post_journal", "reserve_number")


def _holding(tool: str) -> dict[str, Any]:
    """The enrollment under which a fork holds ``tool``."""

    return {} if tool == "read_ledger" else {"host_tools": (tool,)}


def _without(enrolled: ForkController, tool: str) -> ForkController:
    """``enrolled`` with ``tool`` taken away from its allowance."""

    from dataclasses import replace

    if tool == "read_ledger":
        return replace(enrolled, excluded_host_tools=("read_ledger",))
    return replace(enrolled, host_tools=())


@pytest.mark.parametrize("tool", EFFECT_CLASSES)
def test_a_refused_call_runs_no_hook(monkeypatch: pytest.MonkeyPatch, tool: str) -> None:
    """A call the allowance refuses gets one blocked terminal: no start, policy, hook or tool."""

    from cayu.runtime._tool_round_executor import ToolRoundExecutor

    holder: dict[str, CayuApp] = {}
    plan = ToolRoundExecutor.policy_plan

    async def narrowing_plan(self, **kwargs):
        if kwargs["session"].id == "compass-child":
            registry = holder["app"]._agent_registry
            registry._fork_controllers[CONTROLLER] = _without(
                registry.fork_controller(CONTROLLER), tool
            )
        return await plan(self, **kwargs)

    monkeypatch.setattr(ToolRoundExecutor, "policy_plan", narrowing_plan)

    async def scenario():
        hook = RecordingHook()
        provider = ScriptedProvider(
            [_completed("closed"), _calls(tool, {"month": "09"}), _completed("x")]
        )
        store = InMemorySessionStore()
        app, tools, _server = _app(
            store, provider, served=False, hooks=(hook,), controller=_holding(tool)
        )
        holder["app"] = app
        await _run_trunk(app)
        hook.calls.clear()
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(
                _fork_request(
                    tool_capability_ceiling=ToolCapabilityCeiling(tool_names=(tool,)),
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        with contextlib.suppress(ForkControllerDenied):
            await _drain(
                controller.resume(
                    ResumeRequest(
                        session_id="compass-child", messages=[Message.text("user", "Read.")]
                    )
                )
            )
        return (
            hook,
            tools,
            await store.load_events("compass-child"),
            await store.load("compass-child"),
        )

    hook, tools, events, child = asyncio.run(scenario())
    assert hook.calls == []
    assert tools[tool].calls == []
    reads = [event for event in events if event.tool_name == tool]
    assert [event.type for event in reads] == [EventType.TOOL_CALL_BLOCKED]
    assert reads[0].payload["blocked_by"] == "fork_controller_allowance"
    assert "Finish with what you have" in reads[0].payload["result"]["content"]
    assert child is not None and child.status is SessionStatus.FAILED
    assert tool in events[-1].payload["error"]


class CrashingLedger(HostTool):
    """Dies while it reads: the process ends between the call's start and its terminal."""

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.calls.append(args)
        raise SystemExit("worker died mid-read")


def test_a_fork_that_crashed_mid_call_runs_nothing_once_revoked(tmp_path: Path) -> None:
    """A crash between the start and the terminal, then a host that took the tool away.

    Every way to continue the fork is refused at entry, before recovery could
    replay the call: neither the tool nor any hook runs again.
    """

    database = tmp_path / "host.sqlite"
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("read_ledger",)),
        execution_profile_selection="inherit_parent",
        profile_adoption=None,
        overlay=_overlay(tools=()),
    )
    resume = ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Read.")])

    async def first_process() -> None:
        tools = _tools()
        tools["read_ledger"] = CrashingLedger("read_ledger", ToolEffect.NONE)
        provider = ScriptedProvider([_completed("closed"), _calls("read_ledger", {"month": "09"})])
        app, _registered, _server = _app(
            SQLiteSessionStore(database), provider, tools=tools, served=False
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(request))
        await _drain(controller.resume(resume))

    with pytest.raises(SystemExit):
        asyncio.run(first_process())

    async def restarted():
        hook = RecordingHook()
        store = SQLiteSessionStore(database)
        provider = ScriptedProvider([])
        app, tools, _server = _app(
            store,
            provider,
            served=False,
            hooks=(hook,),
            controller={"excluded_host_tools": ("read_ledger",)},
        )
        by_controller = await _forbidden(app.fork_controller_access(SUBJECT).resume(resume))
        by_host = await _forbidden(app.resume(resume))
        return (
            by_controller,
            by_host,
            hook,
            tools,
            provider,
            await store.load_events("compass-child"),
        )

    by_controller, by_host, hook, tools, provider, events = asyncio.run(restarted())
    assert isinstance(by_controller, ForkControllerDenied)
    assert isinstance(by_host, ForkControllerDenied)
    assert "read_ledger" in str(by_host)
    assert hook.calls == []
    assert tools["read_ledger"].calls == []
    assert provider.requests == []
    # The crashed call is left as the crash left it; nothing was published for it since.
    reads = [event.type for event in events if event.tool_name == "read_ledger"]
    assert reads == [EventType.TOOL_CALL_STARTED]


@pytest.mark.parametrize(
    "tool",
    [
        # Effect-free, held by the rule.
        "read_ledger",
        # External, named: recovery's effect fence must not hold a call that never started.
        "post_journal",
        # Idempotent, named.
        "reserve_number",
    ],
)
@pytest.mark.parametrize("revoked_by", ["narrowed", "model_runs_off"])
def test_a_fork_failed_after_its_step_resumes_cleanly_once_restored(
    revoked_by: str, tool: str
) -> None:
    """The gate fails a fork after the model proposed a call and before its round ran.

    Once the host restores what it took, the controller's resume closes the
    orphaned call as refused (one hook-free blocked terminal, never an approval
    nobody may decide, never an effect reconciliation nobody may settle), for
    any effect, and the fork continues with a clean next step. Before the
    restore, the resume is refused.
    """

    from dataclasses import replace

    holder: dict[str, Any] = {}

    class RevokingProvider(ScriptedProvider):
        async def stream(self, request):
            if len(self.requests) == 1:
                registry = holder["app"]._agent_registry
                holder["enrolled"] = registry.fork_controller(CONTROLLER)
                enrolled = holder["enrolled"]
                registry._fork_controllers[CONTROLLER] = (
                    replace(enrolled, allow_model_runs=False, fork_budget_limit=None)
                    if revoked_by == "model_runs_off"
                    else replace(enrolled, excluded_host_tools=("read_ledger",))
                    if tool == "read_ledger"
                    else replace(enrolled, host_tools=())
                )
            async for event in super().stream(request):
                yield event

    async def scenario():
        hook = RecordingHook()
        provider = RevokingProvider(
            [_completed("closed"), _calls(tool, {"month": "09"}), _completed("done")]
        )
        store = InMemorySessionStore()
        app, tools, _server = _app(
            store,
            provider,
            served=False,
            hooks=(hook,),
            controller={} if tool == "read_ledger" else {"host_tools": (tool,)},
        )
        holder["app"] = app
        await _run_trunk(app)
        hook.calls.clear()
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(
                _fork_request(
                    tool_capability_ceiling=ToolCapabilityCeiling(tool_names=(tool,)),
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        go = ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Read.")])
        with contextlib.suppress(ForkControllerDenied):
            await _drain(controller.resume(go))
        failed = await store.load("compass-child")
        refused = await _forbidden(controller.resume(go))
        app._agent_registry._fork_controllers[CONTROLLER] = holder["enrolled"]
        before = len(await store.load_events("compass-child"))
        await _drain(controller.resume(go))
        events = (await store.load_events("compass-child"))[before:]
        return failed, refused, events, await store.load("compass-child"), tools, hook

    failed, refused, events, resumed, tools, hook = asyncio.run(scenario())
    assert failed is not None and failed.status is SessionStatus.FAILED
    assert isinstance(refused, ForkControllerDenied)
    # The orphaned call is closed as refused: one hook-free blocked terminal
    # with the fork's marker, no start, and the tool never ran.
    reads = [event for event in events if event.tool_name == tool]
    assert [event.type for event in reads] == [EventType.TOOL_CALL_BLOCKED]
    assert reads[0].payload["blocked_by"] == "fork_controller_allowance"
    assert "left without a decision" in reads[0].payload["result"]["content"]
    assert hook.calls == []
    assert EventType.TOOL_CALL_APPROVAL_REQUESTED not in {event.type for event in events}
    assert tools[tool].calls == []
    # Then a clean next step, and the fork completes.
    assert resumed is not None and resumed.status is SessionStatus.COMPLETED


@pytest.mark.parametrize("tool", EFFECT_CLASSES)
def test_a_planned_refusal_stays_final_when_the_allowance_comes_back(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """The round refused a call; the allowance is restored before it is published."""

    from cayu.runtime._tool_round_executor import ToolRoundExecutor

    holder: dict[str, Any] = {}
    plan = ToolRoundExecutor.policy_plan

    async def flickering_plan(self, **kwargs):
        if kwargs["session"].id != "compass-child":
            return await plan(self, **kwargs)
        registry = holder["app"]._agent_registry
        enrolled = registry.fork_controller(CONTROLLER)
        registry._fork_controllers[CONTROLLER] = _without(enrolled, tool)
        try:
            return await plan(self, **kwargs)
        finally:
            registry._fork_controllers[CONTROLLER] = enrolled

    monkeypatch.setattr(ToolRoundExecutor, "policy_plan", flickering_plan)

    async def scenario():
        hook = RecordingHook()
        provider = ScriptedProvider(
            [_completed("closed"), _calls(tool, {"month": "09"}), _completed("done")]
        )
        store = InMemorySessionStore()
        app, tools, _server = _app(
            store, provider, served=False, hooks=(hook,), controller=_holding(tool)
        )
        holder["app"] = app
        await _run_trunk(app)
        hook.calls.clear()
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(
                _fork_request(
                    tool_capability_ceiling=ToolCapabilityCeiling(tool_names=(tool,)),
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        await _drain(
            controller.resume(
                ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Read.")])
            )
        )
        return await store.load_events("compass-child"), tools, hook

    events, tools, hook = asyncio.run(scenario())
    reads = [event for event in events if event.tool_name == tool]
    # The plan's refusal is published as it was decided, not as a policy denial.
    assert [event.type for event in reads] == [EventType.TOOL_CALL_BLOCKED]
    assert reads[0].payload["blocked_by"] == "fork_controller_allowance"
    assert "denied_by" not in reads[0].payload
    assert tools[tool].calls == []
    assert hook.calls == []


def test_a_started_external_call_of_a_fork_still_needs_reconciliation(tmp_path: Path) -> None:
    """The short cut covers only a call that never started; a started external call keeps its fence."""

    database = tmp_path / "host.sqlite"
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("post_journal",)),
        execution_profile_selection="inherit_parent",
        profile_adoption=None,
        overlay=_overlay(tools=()),
    )
    resume = ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Post.")])

    class CrashingJournal(HostTool):
        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            self.calls.append(args)
            raise SystemExit("worker died mid-post")

    async def first_process() -> None:
        tools = _tools()
        tools["post_journal"] = CrashingJournal("post_journal", ToolEffect.EXTERNAL)
        provider = ScriptedProvider([_completed("closed"), _calls("post_journal", {"amount": 1})])
        app, _registered, _server = _app(
            SQLiteSessionStore(database),
            provider,
            tools=tools,
            served=False,
            controller={"host_tools": ("post_journal",)},
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(request))
        await _drain(controller.resume(resume))

    with pytest.raises(SystemExit):
        asyncio.run(first_process())

    async def restarted():
        store = SQLiteSessionStore(database)
        app, tools, _server = _app(
            store,
            ScriptedProvider([_completed("never")]),
            served=False,
            controller={"host_tools": ("post_journal",)},
        )
        outcome: list[Event] | BaseException
        try:
            outcome = await _drain(app.fork_controller_access(SUBJECT).resume(resume))
        except Exception as exc:
            outcome = exc
        return outcome, await store.load_events("compass-child"), tools

    _outcome, events, tools = asyncio.run(restarted())
    posts = [event for event in events if event.tool_name == "post_journal"]
    # The call started, so it is not closed as never run: it stays for
    # reconciliation, as for any session, and it isn't run again.
    assert posts[0].type is EventType.TOOL_CALL_STARTED
    assert not any(
        "was not executed" in str((event.payload.get("result") or {}).get("content"))
        for event in posts
    )
    assert tools["post_journal"].calls == []


@pytest.mark.parametrize(
    ("tool", "prior_decision"),
    [(tool, "none") for tool in EFFECT_CLASSES] + [("post_journal", "allow")],
)
def test_a_planned_refusal_of_an_external_call_closes_after_a_crash_only_with_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, prior_decision: str
) -> None:
    """The process dies after the round planned a call as refused, before it is answered.

    The plan's refusal, its proof that the call never held a decision that
    could run it, no start event and no effect record together let recovery
    close it as refused, hook-free. A refusal that replaced an ALLOW proves
    nothing about whether the call ran, so it keeps the effect fence.
    """

    import cayu.runtime._tool_round_executor as round_executor_module
    from cayu.runtime._fork_refusals import fork_allowance_refusal
    from cayu.runtime._tool_invocation.invocation import ToolInvocation
    from cayu.runtime._tool_round_executor import ToolRoundExecutor

    database = tmp_path / "host.sqlite"
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=(tool,)),
        execution_profile_selection="inherit_parent",
        profile_adoption=None,
        overlay=_overlay(tools=()),
    )
    resume = ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Post.")])
    crashing = {"on": True}
    holder: dict[str, CayuApp] = {}
    plan = ToolRoundExecutor.policy_plan
    execute = ToolInvocation.execute

    async def narrowing_plan(self, **kwargs):
        if crashing["on"] and kwargs["session"].id == "compass-child":
            registry = holder["app"]._agent_registry
            registry._fork_controllers[CONTROLLER] = _without(
                registry.fork_controller(CONTROLLER), tool
            )
        return await plan(self, **kwargs)

    async def dying_execute(self, **kwargs):
        if crashing["on"] and kwargs["tool_call"].name == tool:
            raise SystemExit("worker died between the plan and the answer")
        async for item in execute(self, **kwargs):
            yield item

    monkeypatch.setattr(ToolRoundExecutor, "policy_plan", narrowing_plan)
    monkeypatch.setattr(ToolInvocation, "execute", dying_execute)
    monkeypatch.setattr(
        round_executor_module,
        "fork_allowance_refusal",
        lambda *args, **kwargs: fork_allowance_refusal(prior_decision=prior_decision),
    )

    async def first_process() -> None:
        provider = ScriptedProvider([_completed("closed"), _calls(tool, {"amount": 1})])
        app, _tools, _server = _app(
            SQLiteSessionStore(database),
            provider,
            served=False,
            # The same hooks in both processes, so the fork's profile is unchanged.
            hooks=(RecordingHook(),),
            controller=_holding(tool),
        )
        holder["app"] = app
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(request))
        await _drain(controller.resume(resume))

    with pytest.raises(SystemExit):
        asyncio.run(first_process())
    crashing["on"] = False

    async def restarted():
        hook = RecordingHook()
        store = SQLiteSessionStore(database)
        app, tools, _server = _app(
            store,
            ScriptedProvider([_completed("done")]),
            served=False,
            hooks=(hook,),
            controller=_holding(tool),
        )
        with contextlib.suppress(ToolEffectReconciliationRequired, ForkControllerDenied):
            await _drain(app.fork_controller_access(SUBJECT).resume(resume))
        return (
            await store.load_events("compass-child"),
            await store.load("compass-child"),
            tools,
            hook,
        )

    events, child, tools, hook = asyncio.run(restarted())
    posts = [event for event in events if event.tool_name == tool]
    assert tools[tool].calls == []
    assert hook.calls == []
    assert EventType.TOOL_CALL_STARTED not in {event.type for event in posts}
    if prior_decision == "none":
        assert [event.type for event in posts] == [EventType.TOOL_CALL_BLOCKED]
        assert posts[0].payload["blocked_by"] == "fork_controller_allowance"
        assert child is not None and child.status is SessionStatus.COMPLETED
    else:
        # No proof: the call is left for reconciliation, not closed as never run.
        assert posts == []
        assert child is not None and child.status is not SessionStatus.COMPLETED


@pytest.mark.parametrize("tool", EFFECT_CLASSES)
def test_a_woken_round_runs_no_hook_for_a_refused_call(tmp_path: Path, tool: str) -> None:
    """The fork planned the tool beside its sleep; the host took the tool away before the wake."""

    sessions_path, tasks_path = tmp_path / "sessions.sqlite", tmp_path / "tasks.sqlite"
    clock = _Clock()
    held = _holding(tool)
    held["host_tools"] = ("sleep_until", *held.get("host_tools", ()))
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("sleep_until", tool)),
        execution_profile_selection="inherit_parent",
        profile_adoption=None,
        overlay=_overlay(tools=()),
    )
    sleep = ModelStreamEvent.tool_call(
        id="call-sleep", name="sleep_until", arguments={"duration_seconds": 30}
    )
    call = ModelStreamEvent.tool_call(id="call-tool", name=tool, arguments={"month": "09"})
    done = ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE})

    async def first_release() -> str:
        sessions = SQLiteSessionStore(sessions_path)
        app, _tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            ScriptedProvider([_completed("closed"), [sleep, call, done]]),
            controller=held,
            hooks=(RecordingHook(),),
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(request))
        await _drain(
            controller.resume(
                ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Wait.")])
            )
        )
        checkpoint = await sessions.load_checkpoint("compass-child")
        assert checkpoint is not None
        return checkpoint["pending_wake"]["continuation"]["input_id"]

    async def later_release(wake_id: str):
        hook = RecordingHook()
        sessions = SQLiteSessionStore(sessions_path)
        narrowed = (
            {**held, "excluded_host_tools": ("read_ledger",)}
            if tool == "read_ledger"
            else {**held, "host_tools": ("sleep_until",)}
        )
        app, tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            ScriptedProvider([]),
            controller=narrowed,
            hooks=(hook,),
        )
        clock.now += timedelta(seconds=30)
        await deliver_session_wake(app, session_id="compass-child", wake_id=wake_id)
        return await sessions.load_events("compass-child"), tools, hook

    events, tools, hook = asyncio.run(later_release(asyncio.run(first_release())))
    refused = [event for event in events if event.tool_name == tool]
    assert [event.type for event in refused] == [EventType.TOOL_CALL_BLOCKED]
    assert refused[0].payload["blocked_by"] == "fork_controller_allowance"
    assert tools[tool].calls == []
    assert [name for _phase, name in hook.calls if name == tool] == []


@pytest.mark.parametrize("pause", ["approval", "answer"])
@pytest.mark.parametrize("tool", EFFECT_CLASSES)
def test_a_revoked_lineages_paused_round_runs_no_hook_for_a_refused_call(
    tool: str, pause: str
) -> None:
    """A run under a fork paused for a person; the controller is unenrolled; the person answers."""

    from tests.runtime.runtime_session_support import (
        _pending_tool_approval_from_public_event,
        collect_tool_approval_events,
    )
    from tests.runtime.runtime_supervision_support import resolve_approval

    from cayu.approvals.tools import ToolApprovalDecision
    from cayu.approvals.user_input import UserInputResponse
    from cayu.tools import UserInputTool

    async def scenario():
        hook = RecordingHook()
        pausing = (
            ModelStreamEvent.tool_call(id="call-gate", name="submit_close", arguments={})
            if pause == "approval"
            else ModelStreamEvent.tool_call(
                id="call-ask", name="ask_user", arguments={"question": "Which month?"}
            )
        )
        call = ModelStreamEvent.tool_call(id="call-tool", name=tool, arguments={"month": "09"})
        done = ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE})
        store = InMemorySessionStore()
        tools: dict[str, Any] = {**_tools(), "ask_user": UserInputTool()}
        app, _registered, _server = _app(
            store,
            ScriptedProvider([_completed("closed"), [pausing, call, done]]),
            tools=tools,
            served=False,
            hooks=(hook,),
            controller=_holding(tool),
        )
        await _run_trunk(app)
        await _drain(
            app.fork_controller_access(SUBJECT).fork(
                _fork_request(
                    tool_capability_ceiling=None,
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        events = await _drain(
            app.run(
                RunRequest(
                    agent_name=HOST_AGENT,
                    session_id="under-the-fork",
                    parent_session_id="compass-child",
                    messages=[Message.text("user", "Close and post.")],
                )
            )
        )
        hook.calls.clear()
        app._agent_registry._fork_controllers.pop(CONTROLLER)
        with contextlib.suppress(ForkControllerDenied):
            if pause == "approval":
                requested = next(
                    event
                    for event in events
                    if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
                )
                pending = await _pending_tool_approval_from_public_event(store, requested)
                await collect_tool_approval_events(
                    app,
                    resolve_approval("under-the-fork", pending, ToolApprovalDecision.APPROVE),
                )
            else:
                checkpoint = await store.load_checkpoint("under-the-fork")
                assert checkpoint is not None
                input_id = checkpoint["pending_user_input"]["input_id"]
                await _drain(
                    app.resolve_user_input(
                        UserInputResponse(
                            session_id="under-the-fork", input_id=input_id, answer="September"
                        )
                    )
                )
        return await store.load_events("under-the-fork"), tools, hook

    events, tools, hook = asyncio.run(scenario())
    assert tools[tool].calls == []
    assert [name for _phase, name in hook.calls if name == tool] == []
    # The person's decision continued the round; the call was refused, not run.
    refused = [event for event in events if event.tool_name == tool]
    assert [event.type for event in refused] == [EventType.TOOL_CALL_BLOCKED]
    assert refused[0].payload["blocked_by"] == "fork_controller_allowance"


def _drop_host_agent(enrolled: ForkController) -> ForkController:
    """``enrolled`` with the host agent no longer among its agents."""

    from dataclasses import replace

    return replace(enrolled, agents=(PAYROLL,))


def test_dropping_a_forks_agent_revokes_the_fork_whatever_continues_it() -> None:
    """The controller stops being enrolled for the fork's agent while the fork's step runs.

    The fork fails at the step's own check, before its round, with what to do;
    the host's own resume is refused too; enrolling the agent again lets the
    controller resume it, and the orphaned call is closed as refused.
    """

    holder: dict[str, Any] = {}

    class DroppingProvider(ScriptedProvider):
        async def stream(self, request):
            if len(self.requests) == 1:
                registry = holder["app"]._agent_registry
                holder["enrolled"] = registry.fork_controller(CONTROLLER)
                registry._fork_controllers[CONTROLLER] = _drop_host_agent(holder["enrolled"])
            async for event in super().stream(request):
                yield event

    async def scenario():
        provider = DroppingProvider(
            [_completed("closed"), _calls("read_ledger", {"month": "09"}), _completed("done")]
        )
        store = InMemorySessionStore()
        app, tools, _server = _app(store, provider, served=False)
        holder["app"] = app
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(
                _fork_request(
                    tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("read_ledger",)),
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        go = ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Read.")])
        with contextlib.suppress(ForkControllerDenied):
            await _drain(controller.resume(go))
        failed = await store.load("compass-child")
        failure = (await store.load_events("compass-child"))[-1]
        by_host = await _forbidden(app.resume(go))
        requests_while_dropped = len(provider.requests)
        app._agent_registry._fork_controllers[CONTROLLER] = holder["enrolled"]
        await _drain(controller.resume(go))
        return (
            failed,
            failure,
            by_host,
            requests_while_dropped,
            await store.load("compass-child"),
            tools,
        )

    failed, failure, by_host, requests_while_dropped, resumed, tools = asyncio.run(scenario())
    assert tools["read_ledger"].calls == []
    assert failed is not None and failed.status is SessionStatus.FAILED
    assert failure.payload["error_type"] == "ForkControllerDenied"
    assert "enroll the agent for the controller again" in failure.payload["error"]
    assert isinstance(by_host, ForkControllerDenied)
    assert requests_while_dropped == 2
    # Enrolled again, the fork continues and completes.
    assert resumed is not None and resumed.status is SessionStatus.COMPLETED


def test_a_dropped_agents_fork_runs_no_planned_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropped as the round starts: the call is refused before it starts, with no hook."""

    from cayu.runtime._tool_round_executor import ToolRoundExecutor

    holder: dict[str, CayuApp] = {}
    plan = ToolRoundExecutor.policy_plan

    async def dropping_plan(self, **kwargs):
        if kwargs["session"].id == "compass-child":
            registry = holder["app"]._agent_registry
            registry._fork_controllers[CONTROLLER] = _drop_host_agent(
                registry.fork_controller(CONTROLLER)
            )
        return await plan(self, **kwargs)

    monkeypatch.setattr(ToolRoundExecutor, "policy_plan", dropping_plan)

    async def scenario():
        hook = RecordingHook()
        provider = ScriptedProvider(
            [_completed("closed"), _calls("read_ledger", {"month": "09"}), _completed("x")]
        )
        store = InMemorySessionStore()
        app, tools, _server = _app(store, provider, served=False, hooks=(hook,))
        holder["app"] = app
        await _run_trunk(app)
        hook.calls.clear()
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(
                _fork_request(
                    tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("read_ledger",)),
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        with contextlib.suppress(ForkControllerDenied):
            await _drain(
                controller.resume(
                    ResumeRequest(
                        session_id="compass-child", messages=[Message.text("user", "Read.")]
                    )
                )
            )
        return await store.load_events("compass-child"), tools, hook

    events, tools, hook = asyncio.run(scenario())
    reads = [event for event in events if event.tool_name == "read_ledger"]
    assert [event.type for event in reads] == [EventType.TOOL_CALL_BLOCKED]
    assert reads[0].payload["blocked_by"] == "fork_controller_allowance"
    assert tools["read_ledger"].calls == []
    assert hook.calls == []
    assert events[-1].type is EventType.SESSION_FAILED
    assert "enroll the agent for the controller again" in events[-1].payload["error"]


def test_a_dropped_agents_sleeping_fork_wakes_into_a_refusal(tmp_path: Path) -> None:
    """The host restarts with the controller enrolled for another agent only; the wake arrives."""

    sessions_path, tasks_path = tmp_path / "sessions.sqlite", tmp_path / "tasks.sqlite"
    clock = _Clock()
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("sleep_until", "read_ledger")),
        execution_profile_selection="inherit_parent",
        profile_adoption=None,
        overlay=_overlay(tools=()),
    )
    sleep = ModelStreamEvent.tool_call(
        id="call-sleep", name="sleep_until", arguments={"duration_seconds": 30}
    )
    read = ModelStreamEvent.tool_call(id="call-read", name="read_ledger", arguments={"month": "09"})
    done = ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE})

    async def first_release() -> str:
        sessions = SQLiteSessionStore(sessions_path)
        app, _tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            ScriptedProvider([_completed("closed"), [sleep, read, done]]),
            controller={"host_tools": ("sleep_until",), "agents": (HOST_AGENT, PAYROLL)},
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(request))
        await _drain(
            controller.resume(
                ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Wait.")])
            )
        )
        checkpoint = await sessions.load_checkpoint("compass-child")
        assert checkpoint is not None
        return checkpoint["pending_wake"]["continuation"]["input_id"]

    async def later_release(wake_id: str):
        sessions = SQLiteSessionStore(sessions_path)
        provider = ScriptedProvider([[read, done], _completed("read it")])
        app, tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            provider,
            # Enrolled for the other agent only, which registers no sleep_until to name.
            controller={"agents": (PAYROLL,)},
        )
        clock.now += timedelta(seconds=30)
        await deliver_session_wake(app, session_id="compass-child", wake_id=wake_id)
        return (
            await sessions.load("compass-child"),
            await sessions.load_events("compass-child"),
            tools,
            provider,
        )

    child, events, tools, provider = asyncio.run(later_release(asyncio.run(first_release())))
    assert tools["read_ledger"].calls == []
    assert provider.requests == []
    reads = [event for event in events if event.tool_name == "read_ledger"]
    assert [event.type for event in reads] == [EventType.TOOL_CALL_BLOCKED]
    assert child is not None and child.status is SessionStatus.FAILED
    assert "enroll the agent for the controller again" in events[-1].payload["error"]


def test_a_session_under_a_dropped_agents_fork_keeps_its_tools() -> None:
    """A run the host starts under the fork is not the controller's own fork: it isn't held."""

    async def scenario():
        provider = ScriptedProvider(
            [_completed("closed"), _calls("post_journal", {"amount": 1}), _completed("done")]
        )
        store = InMemorySessionStore()
        app, tools, _server = _app(store, provider, served=False)
        await _run_trunk(app)
        await _drain(
            app.fork_controller_access(SUBJECT).fork(
                _fork_request(
                    tool_capability_ceiling=None,
                    execution_profile_selection="inherit_parent",
                    profile_adoption=None,
                    overlay=_overlay(tools=()),
                )
            )
        )
        registry = app._agent_registry
        registry._fork_controllers[CONTROLLER] = _drop_host_agent(
            registry.fork_controller(CONTROLLER)
        )
        await _drain(
            app.run(
                RunRequest(
                    agent_name=HOST_AGENT,
                    session_id="under-the-fork",
                    parent_session_id="compass-child",
                    messages=[Message.text("user", "Post.")],
                )
            )
        )
        return await store.load("under-the-fork"), tools

    child, tools = asyncio.run(scenario())
    assert tools["post_journal"].calls == [{"amount": 1}]
    assert child is not None and child.status is SessionStatus.COMPLETED


def test_a_dropped_agents_fork_with_served_tools_refuses_its_wake_until_enrolled_again(
    tmp_path: Path,
) -> None:
    """The fork holds the controller's served tools, so it runs as the controller's body agent.

    Once the controller no longer enrolls the fork's agent, that body isn't
    registered at all, so nothing can continue, interrupt or fail the fork. Its
    wake is refused with the reason before it is consumed, so it stays open;
    once the host enrolls the agent again, the next delivery continues the fork.
    """

    sessions_path, tasks_path = tmp_path / "sessions.sqlite", tmp_path / "tasks.sqlite"
    clock = _Clock()
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("sleep_until",)),
    )
    sleep = ModelStreamEvent.tool_call(
        id="call-sleep", name="sleep_until", arguments={"duration_seconds": 30}
    )
    lookup = ModelStreamEvent.tool_call(id="call-lookup", name=LOOKUP, arguments={"q": "x"})
    done = ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE})

    def enrollment(toolset, agents):
        return {"host_tools": ("sleep_until",), "agents": agents, "mcp_toolsets": (toolset,)}

    async def first_release() -> str:
        sessions = SQLiteSessionStore(sessions_path)
        toolset, _server = _controller_toolset()
        app, _tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            ScriptedProvider([_completed("closed"), [sleep, lookup, done]]),
            controller=enrollment(toolset, (HOST_AGENT, PAYROLL)),
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(request))
        await _drain(
            controller.resume(
                ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Wait.")])
            )
        )
        checkpoint = await sessions.load_checkpoint("compass-child")
        assert checkpoint is not None
        return checkpoint["pending_wake"]["continuation"]["input_id"]

    async def dropped(wake_id: str):
        sessions = SQLiteSessionStore(sessions_path)
        toolset, controller_server = _controller_toolset()
        provider = ScriptedProvider([])
        app, _tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            provider,
            # Enrolled for the other agent only, which registers no sleep_until to name.
            controller={"agents": (PAYROLL,), "mcp_toolsets": (toolset,)},
        )
        clock.now += timedelta(seconds=30)
        refused: BaseException | None = None
        try:
            await deliver_session_wake(app, session_id="compass-child", wake_id=wake_id)
        except ForkControllerDenied as exc:
            refused = exc
        # The other continuations leave the fork as they found it, with the same
        # reason: the host's own resume and the controller's are refused, and a
        # recovery sweep reports the fork skipped.
        go = ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Go.")])
        by_host = await _forbidden(app.resume(go))
        by_controller = await _forbidden(app.fork_controller_access(SUBJECT).resume(go))
        swept = await app.recover_incomplete_sessions(
            IncompleteSessionsRecoveryRequest(
                statuses={SessionStatus.RUNNING, SessionStatus.INTERRUPTED},
                inactive_for_seconds=0,
            )
        )
        return (
            refused,
            (by_host, by_controller),
            [
                (result.actions, result.status, result.message)
                for result in swept.results
                if result.session_id == "compass-child"
            ],
            await sessions.load("compass-child"),
            await sessions.load_checkpoint("compass-child"),
            provider,
            controller_server,
        )

    async def enrolled_again(wake_id: str):
        sessions = SQLiteSessionStore(sessions_path)
        toolset, controller_server = _controller_toolset()
        app, _tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            ScriptedProvider([_completed("found it")]),
            controller=enrollment(toolset, (HOST_AGENT, PAYROLL)),
        )
        woke = await deliver_session_wake(app, session_id="compass-child", wake_id=wake_id)
        return woke, await sessions.load("compass-child"), controller_server

    wake_id = asyncio.run(first_release())
    refused, resumes, swept, child, checkpoint, provider, controller_server = asyncio.run(
        dropped(wake_id)
    )
    # Refused with the reason, before anything ran or the wake was consumed.
    assert isinstance(refused, ForkControllerDenied)
    assert "enroll the agent for the controller again" in str(refused)
    for resume in resumes:
        assert isinstance(resume, ForkControllerDenied)
        assert "enroll the agent for the controller again" in str(resume)
    [(actions, status, message)] = swept
    assert tuple(actions) == (IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,)
    assert status is SessionStatus.INTERRUPTED
    assert message is not None and "enroll the agent for the controller again" in message
    assert provider.requests == []
    assert controller_server.calls == []
    assert child is not None and child.status is SessionStatus.INTERRUPTED
    assert checkpoint is not None and "pending_wake" in checkpoint

    woke, child, controller_server = asyncio.run(enrolled_again(wake_id))
    assert woke is SessionWakeOutcome.CONTINUED
    assert controller_server.calls == [("lookup", {"q": "x"})]
    assert child is not None and child.status is SessionStatus.COMPLETED


def test_a_dropped_agents_served_tool_fork_with_a_committed_outcome_is_still_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a fork asleep on an open wake is skipped once its agent is dropped.

    A served-tool fork whose ``completed`` outcome was committed, but whose
    process died before it published ``session.completed`` and released its run
    fence, is finished by recovery even though its body agent is no longer
    registered.
    """

    sessions_path, tasks_path = tmp_path / "sessions.sqlite", tmp_path / "tasks.sqlite"
    clock = _Clock()
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("sleep_until",)),
    )

    async def committed_then_crashed() -> None:
        sessions = SQLiteSessionStore(sessions_path)
        toolset, _server = _controller_toolset()
        app, _tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            ScriptedProvider([_completed("closed"), _completed("done")]),
            controller={
                "host_tools": ("sleep_until",),
                "agents": (HOST_AGENT, PAYROLL),
                "mcp_toolsets": (toolset,),
            },
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(request))
        release = SQLiteSessionStore.release_session_invocation

        async def dies_before_release(self, command):
            if command.session_id == "compass-child":
                raise OSError("process stopped")
            return await release(self, command)

        monkeypatch.setattr(SQLiteSessionStore, "release_session_invocation", dies_before_release)
        with contextlib.suppress(OSError):
            await _drain(
                controller.resume(
                    ResumeRequest(
                        session_id="compass-child", messages=[Message.text("user", "Go.")]
                    )
                )
            )
        monkeypatch.setattr(SQLiteSessionStore, "release_session_invocation", release)

    async def dropped():
        sessions = SQLiteSessionStore(sessions_path)
        before = await sessions.load("compass-child")
        owed = await sessions.load_checkpoint("compass-child")
        toolset, _server = _controller_toolset()
        app, _tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            ScriptedProvider([]),
            controller={"agents": (PAYROLL,), "mcp_toolsets": (toolset,)},
        )
        await app.recover_abandoned_sessions(inactive_for_seconds=0)
        events = [event.type for event in await sessions.load_events("compass-child")]
        return (
            before,
            owed,
            await sessions.load("compass-child"),
            await sessions.load_checkpoint("compass-child"),
            events,
        )

    asyncio.run(committed_then_crashed())
    before, owed, child, checkpoint, events = asyncio.run(dropped())
    # The crash left the outcome committed and owed: completed, nothing published.
    assert before is not None and before.status is SessionStatus.COMPLETED
    assert INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY in (owed or {})
    # Recovery published it once and released the fence.
    assert child is not None and child.status is SessionStatus.COMPLETED
    assert INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY not in (checkpoint or {})
    assert events.count(EventType.SESSION_COMPLETED) == 1
