"""Tools outside a controller's allowance, held by its forks as simulated calls."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_fork_controller_host_tool_rule import MCP_FIND, HostTool, _host_mcp_toolset
from tests.core.test_session_fork_overlays import (
    CONTROLLER,
    HOST_AGENT,
    SUBJECT,
    ScriptedProvider,
    _calls,
    _completed,
    _controller_server,
    _drain,
    _forbidden,
    _fork_request,
    _http,
    _overlay,
    _run_trunk,
    durable_budget_ledger,
    fork_budget_limit,
)

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    changed_execution_profile_components,
)
from cayu.fork_controllers import ForkController, ForkControllerDenied, ForkHostToolRule
from cayu.observability.events import EventSink
from cayu.observability.hooks import RuntimeHook
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import SessionExecutionProfiles
from cayu.sessions._fork_simulation import (
    FORK_SIMULATED_TOOLS_METADATA_KEY,
    fork_simulated_tools,
)
from cayu.sessions.execution import SessionExecutionConfig
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryAction, IncompleteSessionRecoveryRequest
from cayu.sessions.requests import ForkSessionRequest
from cayu.storage import SQLiteSessionStore
from cayu.tools import ToolCapabilityCeiling
from cayu.tools.base import ToolContext, ToolEffect, ToolResult
from cayu.tools.policy import (
    AlwaysRequireApprovalToolPolicy,
    StaticToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
)
from cayu.tools.user_input import UserInputTool

RULE = ForkHostToolRule.EFFECT_FREE_WITHOUT_APPROVAL
NOT_CARRIED_OUT = "This call was recorded and not carried out: the tool is simulated in this fork."
TERMINALS = {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}


class NeverRun(HostTool):
    """A host tool a simulated call must never reach."""

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.calls.append(args)
        raise AssertionError(f"{self.spec.name} ran in a fork that simulates it.")


class PrivateArguments(NeverRun):
    """A tool whose arguments are never published, simulated or not."""

    @property
    def _publish_arguments(self) -> bool:
        return False


def _tools() -> dict[str, HostTool]:
    return {
        # Effect-free and runs without approval: the rule holds it for real.
        "read_ledger": HostTool("read_ledger", ToolEffect.NONE),
        # Everything else is simulated: a write, an idempotent write, a gated read.
        "post_journal": NeverRun("post_journal", ToolEffect.EXTERNAL),
        "reserve_number": NeverRun("reserve_number", ToolEffect.IDEMPOTENT),
        "submit_close": NeverRun("submit_close", ToolEffect.NONE),
    }


class Hooks(RuntimeHook):
    """Records every tool hook; a simulated call must reach none."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str]] = []

    async def before_tool_call(self, context):
        self.seen.append(("before", context.tool_name))

    async def after_tool_call(self, context):
        self.seen.append(("after", context.tool_name))


def _app(
    store,
    provider: ScriptedProvider,
    *,
    simulate: bool = True,
    tools: dict[str, HostTool] | None = None,
    hooks: Hooks | None = None,
    event_sinks: list[EventSink] | None = None,
    enroll: bool = True,
    policy: ToolPolicy | None = None,
    session_execution: SessionExecutionConfig | None = None,
    host_tools: tuple[str, ...] = (),
    stand_ins: tuple[str, ...] = (),
    max_tool_calls_per_fork: int | None = None,
    artifact_root: Path | None = None,
    allow_model_runs: bool = True,
    tool_exposure_policy: Any = None,
    **app_options: Any,
) -> tuple[CayuApp, dict[str, HostTool]]:
    tools = _tools() if tools is None else tools
    app = CayuApp(
        session_store=store,
        enable_logging=False,
        budget_ledger=durable_budget_ledger(store),
        **({} if hooks is None else {"runtime_hooks": [hooks]}),
        **({} if event_sinks is None else {"event_sinks": event_sinks}),
        **({} if session_execution is None else {"session_execution": session_execution}),
        **app_options,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name=HOST_AGENT, model="fake-model", system_prompt="Close the books."),
        tools=[*tools.values(), UserInputTool(), *_host_mcp_toolset().tools],
        **({} if tool_exposure_policy is None else {"tool_exposure_policy": tool_exposure_policy}),
        tool_policy=(
            AlwaysRequireApprovalToolPolicy(tools=frozenset({"submit_close"}))
            if policy is None
            else policy
        ),
    )
    if enroll:
        app.enroll_fork_controller(
            ForkController(
                name=CONTROLLER,
                subjects=(SUBJECT,),
                agents=(HOST_AGENT,),
                host_tool_rule=RULE,
                host_tools=host_tools,
                simulate_host_tools=simulate,
                stand_in_tools=stand_ins,
                max_tool_calls_per_fork=max_tool_calls_per_fork,
                allow_model_runs=allow_model_runs,
                fork_budget_limit=fork_budget_limit() if allow_model_runs else None,
            )
        )
    if artifact_root is not None:
        # An environment with an artifact store, where a projection policy could write.
        from tests.core.test_tool_start_argument_quarantine import _portable_environment_spec

        from cayu.artifacts.local import LocalArtifactStore
        from cayu.environments.base import Environment

        app.register_environment(
            Environment(
                _portable_environment_spec("with-artifacts"),
                artifact_store=LocalArtifactStore(artifact_root, store_id="fork-artifacts"),
            ),
            default=True,
        )
    return app, tools


def _fork(session_id: str = "compass-child", **changes: Any) -> ForkSessionRequest:
    values: dict[str, Any] = {
        "overlay": _overlay(tools=()),
        "tool_capability_ceiling": None,
        "execution_profile_selection": "inherit_parent",
        "profile_adoption": None,
    }
    values.update(changes)
    return _fork_request(session_id, **values)


async def _resume(controller, session_id: str = "compass-child") -> list[Event]:
    return await _drain(
        controller.resume(
            ResumeRequest(session_id=session_id, messages=[Message.text("user", "Close it.")])
        )
    )


def _two_calls(*calls: tuple[str, dict[str, Any]]) -> list[Any]:
    from tests.core.test_session_fork_overlays import USAGE

    from cayu.providers.base import ModelStreamEvent

    return [
        *(
            ModelStreamEvent.tool_call(id=f"call-{name}", name=name, arguments=arguments)
            for name, arguments in calls
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE}),
    ]


async def _events(store, session_id: str) -> list[Event]:
    return await store.load_events(session_id)


def _terminals(events: list[Event]) -> dict[str, Event]:
    return {event.tool_name: event for event in events if event.type in TERMINALS}


def test_simulated_tools_never_run_never_wait_and_are_marked() -> None:
    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _two_calls(
                    ("post_journal", {"amount": 100}),
                    ("submit_close", {"month": "09"}),
                    ("read_ledger", {"month": "09"}),
                ),
                _calls("reserve_number", {"kind": "journal"}),
                _completed("Proposed the September close."),
            ]
        )
        store = InMemorySessionStore()
        hooks = Hooks()
        app, tools = _app(store, provider, hooks=hooks)
        await _run_trunk(app)
        hooks.seen.clear()
        controller = app.fork_controller_access(SUBJECT)
        enrollment = controller.enrollment()
        await _drain(controller.fork(_fork()))
        events = await _resume(controller)
        return store, provider, tools, hooks, enrollment, events

    store, provider, tools, hooks, enrollment, events = asyncio.run(scenario())
    assert enrollment.simulate_host_tools is True
    [agent] = enrollment.agent_host_tools
    assert agent.host_tools == ("read_ledger",)
    # Every other tool but the question, which pauses for a person.
    assert agent.simulated_tools == (MCP_FIND, "post_journal", "reserve_number", "submit_close")
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert [tools[name].calls for name in ("post_journal", "reserve_number", "submit_close")] == [
        [],
        [],
        [],
    ]
    assert tools["read_ledger"].calls == [{"month": "09"}]
    # Hooks ran for the real call only.
    assert {name for _phase, name in hooks.seen} == {"read_ledger"}
    child = asyncio.run(store.load("compass-child"))
    assert child is not None
    assert fork_simulated_tools(child.metadata) == {
        MCP_FIND,
        "post_journal",
        "reserve_number",
        "submit_close",
    }
    # The model is offered the agent's tools as the agent offers them, the question aside.
    offered = {tool["name"] for tool in provider.requests[1].tools}
    assert offered >= {"read_ledger", "post_journal", "reserve_number", "submit_close", MCP_FIND}
    assert "ask_user" not in offered
    stored = asyncio.run(_events(store, "compass-child"))
    terminals = _terminals(stored)
    for name in ("post_journal", "submit_close", "reserve_number"):
        payload = terminals[name].payload
        assert terminals[name].type is EventType.TOOL_CALL_COMPLETED
        assert payload["simulated"] is True
        assert payload["simulated_by"] == "not_carried_out"
        assert payload["result"]["content"] == NOT_CARRIED_OUT
        assert payload["result"]["structured"] == {
            "status": "simulated",
            "source": "not_carried_out",
        }
    assert "simulated" not in terminals["read_ledger"].payload
    started = {
        event.tool_name: event.payload
        for event in stored
        if event.type is EventType.TOOL_CALL_STARTED
    }
    assert started["post_journal"]["simulated"] is True
    assert "simulated" not in started["read_ledger"]
    # Nothing waited for a person.
    assert not any(event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED for event in stored)


def test_an_explicit_ceiling_may_name_simulated_tools_over_http() -> None:
    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _two_calls(("post_journal", {"amount": 7}), ("set_password", {"new": "hunter2"})),
                _completed("done"),
            ]
        )
        store = InMemorySessionStore()
        tools = {**_tools(), "set_password": PrivateArguments("set_password", ToolEffect.EXTERNAL)}
        app, tools = _app(store, provider, tools=tools)
        await _run_trunk(app)
        server = _controller_server(app)
        created = await _http(
            server,
            "POST",
            "/fork-controller/fork",
            json=_fork(
                tool_capability_ceiling=ToolCapabilityCeiling(
                    tool_names=("read_ledger", "post_journal", "set_password")
                )
            ).model_dump(mode="json"),
        )
        resumed = await _http(
            server,
            "POST",
            "/fork-controller/resume",
            json=ResumeRequest(
                session_id="compass-child", messages=[Message.text("user", "Post it.")]
            ).model_dump(mode="json"),
        )
        read = await _http(server, "GET", "/fork-controller/sessions/compass-child/events")
        # A pausing tool is never simulated, so it stays refused, as with simulation off.
        question = await _http(
            server,
            "POST",
            "/fork-controller/fork",
            json=_fork(
                "compass-question",
                tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("ask_user",)),
            ).model_dump(mode="json"),
        )
        answer = await _http(server, "GET", "/fork-controller/enrollment")
        return tools, created, resumed, read, question, answer

    tools, created, resumed, read, question, answer = asyncio.run(scenario())
    assert created.status_code == 200, created.text
    assert resumed.status_code == 200, resumed.text
    assert tools["post_journal"].calls == [] and tools["set_password"].calls == []
    assert read.status_code == 200
    terminals = {
        event["tool_name"]: event["payload"]
        for event in read.json()["events"]
        if event["type"] in {"tool.call.completed", "tool.call.failed"}
    }
    for name in ("post_journal", "set_password"):
        assert terminals[name]["simulated"] is True
        assert terminals[name]["simulated_by"] == "not_carried_out"
        assert terminals[name]["result"]["content"] == NOT_CARRIED_OUT
    # Arguments follow each tool's own publication rule, as for a call that ran.
    assert terminals["post_journal"]["arguments"] == {"amount": 7}
    assert terminals["set_password"]["arguments_state"] == "unavailable"
    assert terminals["set_password"].get("arguments") in (None, {})
    assert "hunter" not in read.text
    assert question.status_code == 403
    body = answer.json()
    assert body["simulate_host_tools"] is True
    assert body["agent_host_tools"][0]["simulated_tools"] == [
        MCP_FIND,
        "post_journal",
        "reserve_number",
        "set_password",
        "submit_close",
    ]


def test_with_simulation_off_nothing_changes() -> None:
    async def scenario():
        provider = ScriptedProvider([_completed("closed")])
        store = InMemorySessionStore()
        app, _tools_by_name = _app(store, provider, simulate=False)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        refused = await _forbidden(
            controller.fork(
                _fork(
                    "compass-refused",
                    tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("post_journal",)),
                )
            )
        )
        return store, controller.enrollment(), refused

    store, enrollment, refused = asyncio.run(scenario())
    assert refused
    assert enrollment.simulate_host_tools is False
    assert enrollment.agent_host_tools[0].simulated_tools == ()
    # The answer has the shape it had before simulation existed.
    answer = enrollment.model_dump(mode="json")
    assert "simulate_host_tools" not in answer
    assert "simulated_tools" not in answer["agent_host_tools"][0]
    child = asyncio.run(store.load("compass-child"))
    assert child is not None
    assert FORK_SIMULATED_TOOLS_METADATA_KEY not in child.metadata
    assert child.tool_capability_ceiling.tool_names == ("read_ledger",)


def test_the_live_agents_sessions_keep_their_profile_with_simulation_on() -> None:
    async def run(simulate: bool | None) -> tuple[str, str]:
        provider = ScriptedProvider([_completed("closed")])
        store = InMemorySessionStore()
        app, _tools_by_name = _app(
            store, provider, simulate=bool(simulate), enroll=simulate is not None
        )
        own = await app.inspect_run_execution_profile(
            RunRequest(agent_name=HOST_AGENT, messages=[Message.text("user", "Close.")])
        )
        await _run_trunk(app)
        profiles = await app.inspect_session_execution_profiles("trunk")
        assert isinstance(profiles, SessionExecutionProfiles)
        assert profiles.expected is not None
        return own, profiles.expected.fingerprint

    assert asyncio.run(run(True)) == asyncio.run(run(False)) == asyncio.run(run(None))


@pytest.mark.parametrize("selection", ["inherit_parent", "current_child"])
def test_a_simulating_forks_profile_differs_only_in_its_tools(selection: str) -> None:
    async def scenario():
        provider = ScriptedProvider(
            [_completed("closed"), _calls("post_journal", {"amount": 1}), _completed("done")]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        options: dict[str, Any] = {"execution_profile_selection": selection}
        if selection == "current_child":
            options["profile_adoption"] = _fork_request().profile_adoption
        await _drain(controller.fork(_fork(**options)))
        events = await _resume(controller)
        source = await app.inspect_session_execution_profiles("trunk")
        fork = await app.inspect_session_execution_profiles("compass-child")
        return tools, events, source.expected, fork.expected

    tools, events, source, fork = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert tools["post_journal"].calls == []
    assert source is not None and fork is not None
    changed = set(changed_execution_profile_components(source, fork))
    assert ExecutionProfileComponentClass.EFFECT_AUTHORITY in changed
    assert changed <= {
        ExecutionProfileComponentClass.EFFECT_AUTHORITY,
        ExecutionProfileComponentClass.TOOL_VIEW_GRANTS,
        ExecutionProfileComponentClass.RUNTIME,
        ExecutionProfileComponentClass.FINALIZATION,
    }


def test_callers_cannot_set_or_fake_the_simulation_record() -> None:
    record = {"schema_version": 1, "tools": ["post_journal"], "effect_authority": "0" * 64}
    with pytest.raises(ValueError, match="fork-simulation authority"):
        RunRequest(
            agent_name=HOST_AGENT,
            messages=[Message.text("user", "x")],
            metadata={FORK_SIMULATED_TOOLS_METADATA_KEY: record},
        )
    with pytest.raises(ValueError, match="fork-simulation authority"):
        ForkSessionRequest(
            source_session_id="trunk", metadata={FORK_SIMULATED_TOOLS_METADATA_KEY: record}
        )
    # A record outside a controller's fork can't be trusted to say what may run.
    with pytest.raises(ValueError, match="fails closed"):
        fork_simulated_tools({FORK_SIMULATED_TOOLS_METADATA_KEY: record})
    assert fork_simulated_tools({}) == frozenset()


def test_turning_simulation_off_revokes_a_simulating_fork(tmp_path: Path) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")

    async def create():
        provider = ScriptedProvider([_completed("closed")])
        app, _tools_by_name = _app(store, provider)
        await _run_trunk(app)
        await _drain(app.fork_controller_access(SUBJECT).fork(_fork()))

    async def after_restart(simulate: bool, host_tools: tuple[str, ...] = ()):
        provider = ScriptedProvider([_completed("done")])
        app, _tools_by_name = _app(store, provider, simulate=simulate, host_tools=host_tools)
        controller = app.fork_controller_access(SUBJECT)
        replay = await _forbidden(controller.fork(_fork()))
        resume = await _forbidden(
            controller.resume(
                ResumeRequest(session_id="compass-child", messages=[Message.text("user", "Go.")])
            )
        )
        return replay, resume

    asyncio.run(create())
    refused = asyncio.run(after_restart(False))
    assert all(isinstance(item, BaseException) for item in refused)
    # Every simulated tool now allowed by name still doesn't bring the fork back:
    # its record keeps them simulated, and the host has turned simulation off.
    simulated = asyncio.run(store.load("compass-child")).metadata[FORK_SIMULATED_TOOLS_METADATA_KEY]
    now_allowed = tuple(name for name in simulated["tools"] if name != MCP_FIND)
    refused = asyncio.run(after_restart(False, (*now_allowed, MCP_FIND)))
    assert all(isinstance(item, BaseException) for item in refused)
    assert asyncio.run(after_restart(True)) == (None, None)


def test_a_fork_of_a_fork_keeps_every_simulated_tool() -> None:
    async def scenario():
        provider = ScriptedProvider(
            [_completed("closed"), _completed("first"), _completed("second")]
        )
        store = InMemorySessionStore()
        app, _tools_by_name = _app(store, provider)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        await _drain(
            controller.fork(_fork("compass-grandchild", source_session_id="compass-child"))
        )
        events = await _resume(controller, "compass-grandchild")
        child = await store.load("compass-child")
        grandchild = await store.load("compass-grandchild")
        return events, child, grandchild

    events, child, grandchild = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert child is not None and grandchild is not None
    assert fork_simulated_tools(grandchild.metadata) == fork_simulated_tools(child.metadata)
    assert (
        grandchild.metadata[FORK_SIMULATED_TOOLS_METADATA_KEY]
        == (child.metadata[FORK_SIMULATED_TOOLS_METADATA_KEY])
    )


class ProcessLoss(BaseException):
    """The process stops right after a durable write."""


def _lose_process_at(app: CayuApp, stop: str, tool: str) -> None:
    """Stop before the simulated write starts, or after its start event and before its terminal."""

    invocation = app._tool_round_executor.invocation  # type: ignore[attr-defined]
    if stop == "planned":
        execute = invocation.execute

        def stopping_execute(**kwargs):
            if kwargs["tool_call"].name != tool:
                return execute(**kwargs)

            async def lost():
                raise ProcessLoss()
                yield

            return lost()

        invocation.execute = stopping_execute
        return
    publish_result = invocation.terminals.publish_result

    def stopping_publish(**kwargs):
        if kwargs["event"].payload.get("simulated") is not True:
            return publish_result(**kwargs)

        async def lost():
            raise ProcessLoss()
            yield

        return lost()

    invocation.terminals.publish_result = stopping_publish


@pytest.mark.parametrize(
    ("stop", "tool"),
    [
        # An external write: recovery would otherwise hand it to a person.
        ("planned", "post_journal"),
        ("started", "post_journal"),
        # An effect-free gated read: recovery would otherwise replay it, asking policy.
        ("started", "submit_close"),
    ],
)
def test_recovery_answers_a_simulated_call_without_a_person(
    tmp_path: Path, stop: str, tool: str
) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")

    async def crash():
        provider = ScriptedProvider([_completed("closed"), _calls(tool, {"amount": 3})])
        app, tools = _app(store, provider)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, stop, tool)
        with pytest.raises(ProcessLoss):
            await _resume(controller)
        return tools, await _events(store, "compass-child")

    async def recover():
        provider = ScriptedProvider([_completed("Recovered.")])
        app, tools = _app(store, provider)
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        events = await _events(store, "compass-child")
        continued = await _resume(app.fork_controller_access(SUBJECT))
        return tools, result, events, continued

    crashed_tools, before = asyncio.run(crash())
    started = [
        event
        for event in before
        if event.type is EventType.TOOL_CALL_STARTED and event.tool_name == tool
    ]
    assert len(started) == (1 if stop == "started" else 0)
    assert not _terminals(before)
    tools, result, events, continued = asyncio.run(recover())
    assert crashed_tools[tool].calls == [] and tools[tool].calls == []
    assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions
    assert IncompleteSessionRecoveryAction.PENDING_APPROVAL not in result.actions
    terminal = _terminals(events)[tool]
    assert terminal.payload["simulated"] is True
    assert terminal.payload["simulated_by"] == "not_carried_out"
    assert terminal.payload["recovered"] is True
    assert terminal.payload["result"]["content"] == NOT_CARRIED_OUT
    assert continued[-1].type is EventType.SESSION_COMPLETED


def test_recovery_of_an_unplanned_round_never_gates_a_simulated_call(tmp_path: Path) -> None:
    """A crash between staging the model's calls and planning them."""

    store = SQLiteSessionStore(tmp_path / "sessions.db")

    async def crash():
        provider = ScriptedProvider([_completed("closed"), _calls("post_journal", {"amount": 4})])
        app, _tools_by_name = _app(store, provider)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        original = app._tool_round_executor.policy_plan  # type: ignore[attr-defined]

        async def lost(**kwargs):
            raise ProcessLoss()

        app._tool_round_executor.policy_plan = lost  # type: ignore[attr-defined]
        try:
            with pytest.raises(ProcessLoss):
                await _resume(controller)
        finally:
            app._tool_round_executor.policy_plan = original  # type: ignore[attr-defined]

    async def recover():
        provider = ScriptedProvider([_completed("Recovered.")])
        app, tools = _app(store, provider)
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        session = await store.load("compass-child")
        return tools, result, session, await _events(store, "compass-child")

    asyncio.run(crash())
    tools, result, session, events = asyncio.run(recover())
    assert tools["post_journal"].calls == []
    assert IncompleteSessionRecoveryAction.PENDING_APPROVAL not in result.actions
    assert session is not None
    assert not any(event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED for event in events)


def test_a_round_with_a_real_gate_pauses_only_for_the_real_call() -> None:
    """A host-named gated tool still stops the fork; its simulated sibling never asks."""

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _two_calls(("post_journal", {"amount": 5}), ("submit_close", {"month": "09"})),
            ]
        )
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        tools = _tools()
        app.register_agent(
            AgentSpec(name=HOST_AGENT, model="fake-model", system_prompt="Close the books."),
            tools=list(tools.values()),
            tool_policy=AlwaysRequireApprovalToolPolicy(
                tools=frozenset({"submit_close", "post_journal"})
            ),
        )
        app.enroll_fork_controller(
            ForkController(
                name=CONTROLLER,
                subjects=(SUBJECT,),
                agents=(HOST_AGENT,),
                # Named, so held for real even though a person must approve it.
                host_tools=("submit_close",),
                simulate_host_tools=True,
                allow_model_runs=True,
                fork_budget_limit=fork_budget_limit(),
            )
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        events = await _resume(controller)
        return store, tools, events

    store, tools, events = asyncio.run(scenario())
    assert tools["post_journal"].calls == [] and tools["submit_close"].calls == []
    approvals = [event for event in events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
    assert [event.tool_name for event in approvals] == ["submit_close"]
    assert events[-1].type is EventType.SESSION_INTERRUPTED
    checkpoint = asyncio.run(store.load_checkpoint("compass-child"))
    assert checkpoint is not None
    planned = {call["tool_name"]: call for call in checkpoint["pending_tool_round"]["tool_calls"]}
    assert planned["post_journal"]["policy_decision"] == "allow"
    assert planned["post_journal"]["metadata"] == {
        "simulated": True,
        "policy_coverage": "approval_required",
    }
    assert planned["submit_close"]["policy_decision"] == "require_approval"


def test_the_environment_turns_simulation_on() -> None:
    from tests.server.test_fork_controller_environment import _environment

    from cayu.server.fork_controller import (
        FORK_CONTROLLER_ENVIRONMENT_VARIABLES,
        fork_controller_from_environment,
    )

    assert "CAYU_FORK_CONTROLLER_SIMULATE_HOST_TOOLS" in FORK_CONTROLLER_ENVIRONMENT_VARIABLES
    unset = fork_controller_from_environment(_environment())
    on = fork_controller_from_environment(
        _environment(CAYU_FORK_CONTROLLER_SIMULATE_HOST_TOOLS="true")
    )
    off = fork_controller_from_environment(
        _environment(CAYU_FORK_CONTROLLER_SIMULATE_HOST_TOOLS="false")
    )
    assert unset is not None and on is not None and off is not None
    assert unset.controller.simulate_host_tools is False
    assert on.controller.simulate_host_tools is True
    assert off.controller.simulate_host_tools is False
    with pytest.raises(ValueError, match="SIMULATE_HOST_TOOLS must be true or false"):
        fork_controller_from_environment(
            _environment(CAYU_FORK_CONTROLLER_SIMULATE_HOST_TOOLS="yes")
        )
    with pytest.raises(TypeError, match="simulate_host_tools must be a bool"):
        ForkController(
            name=CONTROLLER,
            subjects=(SUBJECT,),
            agents=(HOST_AGENT,),
            simulate_host_tools="true",  # type: ignore[arg-type]
        )


def _blocked(events: list[Event], tool: str) -> Event:
    [event] = [e for e in events if e.type is EventType.TOOL_CALL_BLOCKED and e.tool_name == tool]
    return event


def test_a_denied_tool_is_blocked_in_the_fork_as_in_production() -> None:
    """The model sees the same tool list, and the same refusal production gives."""

    async def scenario():
        tools = {**_tools(), "wire_funds": NeverRun("wire_funds", ToolEffect.EXTERNAL)}
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _calls("wire_funds", {"usd": 5}),
                _completed("refused"),
                _calls("wire_funds", {"usd": 5}),
                _completed("refused"),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(
            store, provider, tools=tools, policy=StaticToolPolicy(deny={"wire_funds"})
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        enrollment = controller.enrollment()
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        # Production: the same call on the agent's own session.
        await _drain(
            app.resume(ResumeRequest(session_id="trunk", messages=[Message.text("user", "Pay.")]))
        )
        return (
            tools,
            enrollment,
            await _events(store, "compass-child"),
            await _events(store, "trunk"),
        )

    tools, enrollment, fork_events, trunk_events = asyncio.run(scenario())
    assert "wire_funds" in enrollment.agent_host_tools[0].simulated_tools
    assert tools["wire_funds"].calls == []
    fork, trunk = _blocked(fork_events, "wire_funds"), _blocked(trunk_events, "wire_funds")
    # The same refusal; only the policy's own metadata, which a static reading can't
    # reproduce, is left out.
    assert fork.payload["result"]["content"] == trunk.payload["result"]["content"]
    assert fork.payload["result"]["is_error"] is trunk.payload["result"]["is_error"] is True
    for field in ("decision", "reason"):
        assert (
            fork.payload["result"]["structured"][field]
            == (trunk.payload["result"]["structured"][field])
        )
    for field in ("blocked_by", "denied_by", "decision", "reason"):
        assert fork.payload.get(field) == trunk.payload.get(field), field
    assert fork.payload["simulated"] is True
    assert fork.payload["simulated_by"] == "blocked"
    assert fork.payload["policy_coverage"] == "denied"
    assert "simulated" not in trunk.payload
    assert not _terminals(fork_events).get("wire_funds")


def test_terminals_say_what_production_policy_would_decide() -> None:
    """Allowed, approval-required and undecidable tools are answered; coverage says which."""

    class PerCall(ToolPolicy):
        asked: list[str] = []

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            PerCall.asked.append(request.tool_name)
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    async def scenario(policy: ToolPolicy | None):
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _two_calls(("post_journal", {"amount": 1}), ("submit_close", {"month": "09"})),
                _completed("done"),
            ]
        )
        store = InMemorySessionStore()
        app, _tools_by_name = _app(store, provider, policy=policy)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        return _terminals(await _events(store, "compass-child"))

    gated = asyncio.run(scenario(None))
    assert gated["post_journal"].payload["policy_coverage"] == "allowed"
    assert gated["submit_close"].payload["policy_coverage"] == "approval_required"
    PerCall.asked.clear()
    opaque = asyncio.run(scenario(PerCall()))
    assert opaque["post_journal"].payload["policy_coverage"] == "unknown"
    assert opaque["post_journal"].payload["simulated_by"] == "not_carried_out"
    # The fork's simulated calls never asked the policy; only the trunk's run did.
    assert "post_journal" not in PerCall.asked and "submit_close" not in PerCall.asked


def test_invalid_arguments_are_blocked_without_hooks() -> None:
    async def scenario():
        provider = ScriptedProvider(
            [_completed("closed"), _calls("post_journal", {"amount": "lots"}), _completed("ok")]
        )
        store = InMemorySessionStore()
        hooks = Hooks()
        app, tools = _app(
            store, provider, hooks=hooks, tools={**_tools(), "post_journal": _strict()}
        )
        await _run_trunk(app)
        hooks.seen.clear()
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        return tools, hooks, await _events(store, "compass-child")

    tools, hooks, events = asyncio.run(scenario())
    assert tools["post_journal"].calls == []
    assert hooks.seen == []
    blocked = _blocked(events, "post_journal")
    assert blocked.payload["simulated"] is True
    assert blocked.payload["simulated_by"] == "blocked"
    assert blocked.payload["result"]["structured"]["metadata"] == {"reason": "invalid_arguments"}


def test_recovery_blocks_invalid_arguments_as_the_live_call_does(tmp_path: Path) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")

    async def crash():
        provider = ScriptedProvider([_completed("closed"), _calls("post_journal", {"amount": "x"})])
        app, _tools_by_name = _app(store, provider, tools={**_tools(), "post_journal": _strict()})
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, "planned", "post_journal")
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def recover():
        app, tools = _app(
            store, ScriptedProvider([]), tools={**_tools(), "post_journal": _strict()}
        )
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        return tools, result, await _events(store, "compass-child")

    asyncio.run(crash())
    tools, result, events = asyncio.run(recover())
    assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions
    assert tools["post_journal"].calls == []
    blocked = _blocked(events, "post_journal")
    assert blocked.payload["recovered"] is True
    assert blocked.payload["simulated_by"] == "blocked"
    assert "post_journal" not in _terminals(events)


def _strict() -> NeverRun:
    tool = NeverRun("post_journal", ToolEffect.EXTERNAL)
    tool.spec = tool.spec.model_copy(
        update={
            "input_schema": {
                "type": "object",
                "properties": {"amount": {"type": "integer"}},
                "required": ["amount"],
            }
        }
    )
    return tool


def test_session_creation_refuses_the_simulation_record() -> None:
    from cayu.sessions.creation import session_metadata_for_creation
    from cayu.sessions.records import SessionIdentity
    from cayu.tools.subagents import _subagent_arguments

    record = {"schema_version": 1, "tools": ["post_journal"], "effect_authority": "0" * 64}
    with pytest.raises(ValueError, match="fork-simulation authority"):
        session_metadata_for_creation(
            {FORK_SIMULATED_TOOLS_METADATA_KEY: record},
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
    # A model cannot seed it through a subagent's arguments either.
    _alias, _task, metadata = _subagent_arguments(
        {
            "agent": "helper",
            "task": "x",
            "metadata": {FORK_SIMULATED_TOOLS_METADATA_KEY: record, "note": "kept"},
        }
    )
    assert FORK_SIMULATED_TOOLS_METADATA_KEY not in metadata


def test_recovery_never_replays_a_simulated_call_and_never_asks_its_policy(
    tmp_path: Path,
) -> None:
    """A takeover of an abandoned fork elects replays; a simulated call is answered instead."""

    class NeverAsked(ToolPolicy):
        @property
        def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
            return ExecutionProfileBehaviorIdentity(
                name="tests:never-asked", behavior_version="1", implementation_version="1"
            )

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            if request.tool_name == "submit_close":
                raise AssertionError("A simulated call's policy was asked.")
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    database = tmp_path / "sessions.db"
    execution = SessionExecutionConfig(heartbeat_interval_seconds=0.05, lease_seconds=1.5)

    async def crash():
        provider = ScriptedProvider([_completed("closed"), _calls("submit_close", {"month": "09"})])
        app, _tools_by_name = _app(
            SQLiteSessionStore(database), provider, policy=NeverAsked(), session_execution=execution
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, "started", "submit_close")
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def take_over():
        # The dead owner's lease runs out before another process takes the fork over.
        await asyncio.sleep(2)
        provider = ScriptedProvider([_completed("Taken over.")])
        store = SQLiteSessionStore(database)
        app, tools = _app(store, provider, policy=NeverAsked(), session_execution=execution)
        events = await _resume(app.fork_controller_access(SUBJECT))
        return tools, events, await _events(store, "compass-child")

    asyncio.run(crash())
    tools, events, stored = asyncio.run(take_over())
    assert tools["submit_close"].calls == []
    assert events[-1].type is EventType.SESSION_COMPLETED, [event.type for event in events]
    terminal = _terminals(stored)["submit_close"]
    assert terminal.payload["simulated_by"] == "not_carried_out"
    assert "replayed_after_recovery" not in terminal.payload


def test_an_interrupted_simulated_call_stays_marked() -> None:
    """A fork cancelled after planning and before its simulated call is answered."""

    from cayu.sessions.requests import InterruptSessionRequest

    class InterruptingRead(HostTool):
        def __init__(self) -> None:
            super().__init__("read_ledger", ToolEffect.NONE)
            self.spec = self.spec.model_copy(update={"parallel_safe": False})
            self.app: CayuApp | None = None
            self.interrupting: asyncio.Task[Any] | None = None

        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            assert self.app is not None
            # Another caller's interruption: none of this run's context comes along.
            self.interrupting = asyncio.create_task(
                _drain(
                    self.app.interrupt_session(InterruptSessionRequest(session_id="compass-child"))
                ),
                context=contextvars.Context(),
            )
            # Held until the interruption cancels it, as a slow read would be.
            await asyncio.sleep(30)
            return ToolResult(content="read")

    async def scenario():
        read = InterruptingRead()
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _two_calls(("read_ledger", {"month": "09"}), ("post_journal", {"amount": 2})),
            ]
        )
        store = InMemorySessionStore()
        hooks = Hooks()
        app, _tools_by_name = _app(
            store, provider, hooks=hooks, tools={**_tools(), "read_ledger": read}
        )
        read.app = app
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        hooks.seen.clear()
        await _resume(controller)
        if read.interrupting is not None:
            await read.interrupting
        return hooks, await _events(store, "compass-child")

    hooks, events = asyncio.run(scenario())
    [terminal] = [
        event
        for event in events
        if event.tool_name == "post_journal"
        and event.type in {*TERMINALS, EventType.TOOL_CALL_BLOCKED}
    ]
    assert terminal.payload.get("interrupted") is True
    assert terminal.payload["simulated"] is True
    assert terminal.payload["simulated_by"] == "not_carried_out"
    assert ("after", "post_journal") not in hooks.seen


def test_a_runtime_without_simulation_computes_a_different_profile() -> None:
    """Why a rollback refuses a simulating fork: its stored profile wraps the effects."""

    from cayu.execution_profiles import _execution_profile_with_simulated_tools

    async def scenario():
        provider = ScriptedProvider([_completed("closed")])
        store = InMemorySessionStore()
        app, _tools_by_name = _app(store, provider)
        await _run_trunk(app)
        await _drain(app.fork_controller_access(SUBJECT).fork(_fork()))
        trunk = await app.inspect_session_execution_profiles("trunk")
        child = await app.inspect_session_execution_profiles("compass-child")
        record = (await store.load("compass-child")).metadata[FORK_SIMULATED_TOOLS_METADATA_KEY]
        return trunk.expected, child.expected, record

    trunk, child, record = asyncio.run(scenario())
    assert trunk is not None and child is not None
    effects = ExecutionProfileComponentClass.EFFECT_AUTHORITY
    # Without the record, the effect authority is the unwrapped one, which differs.
    assert child.component(effects) != trunk.component(effects)
    rewrapped = _execution_profile_with_simulated_tools(
        trunk, record["tools"], effect_authority_fingerprint=record["effect_authority"]
    )
    assert rewrapped.component(effects) == child.component(effects)


async def _woken_fork(
    *,
    hooks: Hooks | None = None,
    crash: bool = False,
    database: Path | None = None,
    order: tuple[str, ...] = ("sleep_until", "wire_funds", "post_journal"),
    post_journal: HostTool | None = None,
    arguments: Mapping[str, dict[str, Any]] | None = None,
    stand_ins: tuple[str, ...] = (),
    restart_stand_ins: tuple[str, ...] | None = None,
    lose: Callable[[CayuApp], None] | None = None,
    deny: tuple[str, ...] = ("wire_funds",),
    **app_options: Any,
):
    """A fork that holds ``sleep_until`` for real sleeps, then a wake continues its round.

    The round also holds a simulated call the policy denies and one it would run.
    With ``crash`` the process is lost inside the woken round, after the simulated
    write's start and before its terminal (or where ``lose`` makes it lost);
    recovery and a second wake follow, trusting ``restart_stand_ins``
    (default: ``stand_ins``).
    """

    from datetime import UTC, datetime

    from tests.core.test_sleep_until import _Clock

    from cayu.tasks import InMemoryTaskStore, SessionWakeOutcome, deliver_session_wake
    from cayu.tools import SleepUntilTool

    clock = _Clock(datetime.now(UTC))
    if database is None:
        store: Any = InMemorySessionStore()
        tasks: Any = InMemoryTaskStore(clock=clock)
    else:
        from cayu.storage import SQLiteTaskStore

        # Durable, so the app that recovers shares the crashed app's budget ledger.
        store = SQLiteSessionStore(database)
        tasks = SQLiteTaskStore(database.with_name("tasks.db"))
    tools = {
        **_tools(),
        "wire_funds": NeverRun("wire_funds", ToolEffect.EXTERNAL),
        "sleep_until": SleepUntilTool(),
        **({} if post_journal is None else {"post_journal": post_journal}),
    }
    call_arguments = {
        "sleep_until": {"duration_seconds": 1},
        "wire_funds": {"usd": 5},
        "post_journal": {"amount": 6},
        **(arguments or {}),
    }

    def build(provider: ScriptedProvider, trusted: tuple[str, ...] = stand_ins):
        return _app(
            store,
            provider,
            tools=tools,  # type: ignore[arg-type]
            hooks=hooks,
            policy=StaticToolPolicy(deny=set(deny)),
            host_tools=("sleep_until",),
            task_store=tasks,
            clock=clock,
            stand_ins=trusted,
            **app_options,
        )

    provider = ScriptedProvider(
        [
            _completed("closed"),
            _two_calls(*((name, call_arguments[name]) for name in order)),
            _completed("done"),
        ]
    )
    app, _tools_by_name = build(provider)
    await _run_trunk(app)
    controller = app.fork_controller_access(SUBJECT)
    await _drain(controller.fork(_fork()))
    if hooks is not None:
        hooks.seen.clear()
    await _resume(controller)
    checkpoint = await store.load_checkpoint("compass-child")
    assert checkpoint is not None
    wake = (checkpoint.get("pending_wake") or {}).get("continuation") or checkpoint[
        "pending_user_input"
    ]
    clock.advance(1.1)
    outcomes: list[SessionWakeOutcome] = []
    if crash:
        if lose is None:
            _lose_process_at(app, "started", "post_journal")
        else:
            lose(app)
        with pytest.raises(ProcessLoss):
            await deliver_session_wake(app, session_id="compass-child", wake_id=wake["input_id"])
        from tests.core._execution_profile_fixtures import rebind_test_invocation

        from cayu.tasks.session_wakes import _cancel_session_wake_attempts

        app, _tools_by_name = build(
            ScriptedProvider([_completed("done")]),
            stand_ins if restart_stand_ins is None else restart_stand_ins,
        )
        await rebind_test_invocation(store, "compass-child")
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child")
        )
        await _cancel_session_wake_attempts(app, wake["input_id"])
    outcomes.append(
        await deliver_session_wake(app, session_id="compass-child", wake_id=wake["input_id"])
    )
    return tools, outcomes, await _events(store, "compass-child")


def test_a_woken_round_answers_its_simulated_calls_as_a_live_round_does() -> None:
    """A wake continues a fork's round with no person; its simulated calls stay simulated."""

    hooks = Hooks()
    tools, outcomes, events = asyncio.run(_woken_fork(hooks=hooks))
    assert [outcome.value for outcome in outcomes] == ["continued"]
    assert tools["wire_funds"].calls == [] and tools["post_journal"].calls == []
    denied = _blocked(events, "wire_funds")
    assert denied.payload["simulated"] is True
    assert denied.payload["simulated_by"] == "blocked"
    assert denied.payload["policy_coverage"] == "denied"
    assert _terminals(events)["post_journal"].payload["simulated_by"] == "not_carried_out"
    assert not {name for _phase, name in hooks.seen} & {"wire_funds", "post_journal"}


def test_a_crash_inside_a_woken_round_never_strands_a_simulated_call(tmp_path: Path) -> None:
    tools, outcomes, events = asyncio.run(
        _woken_fork(crash=True, database=tmp_path / "sessions.db")
    )
    assert [outcome.value for outcome in outcomes] == ["continued"]
    assert tools["post_journal"].calls == [] and tools["wire_funds"].calls == []
    # Each simulated call gets its live answer once, marked and recovered; none is
    # handed to manual recovery, which nobody can settle in a fork.
    answered = [
        event
        for event in events
        if event.tool_name in {"post_journal", "wire_funds"}
        and event.type in {*TERMINALS, EventType.TOOL_CALL_BLOCKED}
    ]
    assert sorted((event.tool_name, event.payload["simulated_by"]) for event in answered) == [
        ("post_journal", "not_carried_out"),
        ("wire_funds", "blocked"),
    ]
    assert all(event.payload["simulated"] is True for event in answered)
    assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload


@pytest.mark.parametrize("restart", ["simulation_off", "tool_dropped"])
def test_recovery_after_the_host_changed_keeps_a_simulated_call_simulated(
    tmp_path: Path, restart: str
) -> None:
    """Turned off, or its tool dropped by a release: the call never ran, and says so."""

    database = tmp_path / "sessions.db"

    async def crash():
        provider = ScriptedProvider([_completed("closed"), _calls("post_journal", {"amount": 3})])
        app, _tools_by_name = _app(SQLiteSessionStore(database), provider)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, "started", "post_journal")
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def recover():
        tools = _tools()
        if restart == "tool_dropped":
            del tools["post_journal"]
        store = SQLiteSessionStore(database)
        app, _tools_by_name = _app(
            store,
            ScriptedProvider([]),
            tools=tools,
            simulate=restart != "simulation_off",
        )
        try:
            result = await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
            )
        except Exception as exc:  # a changed release needs an adoption first
            return None, exc, await _events(store, "compass-child")
        return result, None, await _events(store, "compass-child")

    asyncio.run(crash())
    result, refused, events = asyncio.run(recover())
    if restart == "tool_dropped":
        # Pending work continues only under the profile it started with. A release
        # that drops a tool the fork holds is profile drift, refused as such with
        # its remedy (restore the tool, then recover), before anything is answered:
        # nothing ran, and nothing claims otherwise.
        from cayu.runtime.execution_profiles import ExecutionProfileMismatchError

        assert isinstance(refused, ExecutionProfileMismatchError)
        assert ExecutionProfileComponentClass.DIRECT_TOOLS in refused.changed_component_classes
        assert "post_journal" not in _terminals(events)
        return
    assert refused is None
    assert result is not None
    assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions
    terminal = _terminals(events)["post_journal"]
    assert terminal.payload["simulated"] is True
    assert terminal.payload["simulated_by"] == "not_carried_out"
    assert terminal.payload["result"]["content"] == NOT_CARRIED_OUT


def test_a_retried_wake_answers_a_started_simulated_call_once(tmp_path: Path) -> None:
    """The simulated write starts before the sleep, so the crash leaves nothing staged."""

    tools, outcomes, events = asyncio.run(
        _woken_fork(
            crash=True,
            database=tmp_path / "sessions.db",
            order=("post_journal", "sleep_until"),
        )
    )
    assert [outcome.value for outcome in outcomes] == ["continued"]
    assert tools["post_journal"].calls == []
    post_journal = [event for event in events if event.tool_name == "post_journal"]
    assert [event.type for event in post_journal] == [
        EventType.TOOL_CALL_STARTED,
        EventType.TOOL_CALL_COMPLETED,
    ]
    assert post_journal[-1].payload["simulated_by"] == "not_carried_out"
    assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload


def test_siblings_answered_after_a_lost_scope_never_claim_empty_arguments(
    tmp_path: Path,
) -> None:
    """Arguments the restarted round can't publish are unavailable, never ``{}``."""

    _tools_by_name, _outcomes, events = asyncio.run(
        _woken_fork(crash=True, database=tmp_path / "sessions.db")
    )
    answered = [
        event
        for event in events
        if event.tool_name in {"post_journal", "wire_funds"}
        and event.type in {*TERMINALS, EventType.TOOL_CALL_BLOCKED}
    ]
    assert answered
    for event in answered:
        assert event.payload["arguments_state"] == "unavailable", event.payload
        assert event.payload.get("arguments") in (None, {}) or event.payload["arguments_state"] == (
            "unavailable"
        )


def test_with_simulation_off_no_new_fork_inherits_simulated_tools(tmp_path: Path) -> None:
    """Even with the simulated tool since allowed by name, a fork of the fork is refused."""

    database = tmp_path / "sessions.db"

    async def scenario():
        app, _tools_by_name = _app(
            SQLiteSessionStore(database), ScriptedProvider([_completed("ok"), _completed("ok")])
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        restarted, _tools_by_name = _app(
            SQLiteSessionStore(database),
            ScriptedProvider([]),
            simulate=False,
            host_tools=("post_journal", MCP_FIND, "reserve_number", "submit_close"),
        )
        refused = await _forbidden(
            restarted.fork_controller_access(SUBJECT).fork(
                _fork("compass-grandchild", source_session_id="compass-child")
            )
        )
        return refused, await SQLiteSessionStore(database).load("compass-grandchild")

    refused, grandchild = asyncio.run(scenario())
    assert refused is not None
    assert grandchild is None


def test_a_simulated_call_with_invalid_arguments_is_planned_as_denied() -> None:
    """So it adds no taint to the round's later calls, as production plans it."""

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _two_calls(("post_journal", {"amount": "lots"}), ("submit_close", {"month": "09"})),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(
            store,
            provider,
            tools={**_tools(), "post_journal": _strict()},
            host_tools=("submit_close",),
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        return tools, await store.load_checkpoint("compass-child")

    tools, checkpoint = asyncio.run(scenario())
    assert tools["post_journal"].calls == []
    assert checkpoint is not None
    planned = {call["tool_name"]: call for call in checkpoint["pending_tool_round"]["tool_calls"]}
    assert planned["post_journal"]["policy_decision"] == "deny"
    assert planned["submit_close"]["policy_decision"] == "require_approval"


def test_startup_recovery_repairs_a_started_simulated_call_automatically(tmp_path: Path) -> None:
    """The recovery planner a server runs at startup sees no unknown effect in it."""

    from cayu.sessions.recovery import (
        RecoveryDecision,
        RecoveryExecutionRequest,
        RecoveryPlanAction,
        RecoveryPlanRequest,
        RecoveryPlanSelection,
    )

    database = tmp_path / "sessions.db"

    async def crash():
        provider = ScriptedProvider([_completed("closed"), _calls("post_journal", {"amount": 3})])
        app, _tools_by_name = _app(SQLiteSessionStore(database), provider)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at(app, "started", "post_journal")
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def startup():
        store = SQLiteSessionStore(database)
        app, tools = _app(store, ScriptedProvider([]))
        plan = await app.plan_recovery(
            RecoveryPlanRequest(selection=RecoveryPlanSelection(session_ids=("compass-child",)))
        )
        [item] = plan.items
        allowed, blockers = item.allowed_actions, item.blockers
        await app.execute_recovery(
            RecoveryExecutionRequest(
                plan=plan,
                execution_id="startup",
                decisions=(
                    RecoveryDecision(
                        item_id=item.item_id, action=RecoveryPlanAction.AUTOMATIC_REPAIR
                    ),
                ),
            )
        )
        return tools, allowed, blockers, await _events(store, "compass-child")

    asyncio.run(crash())
    tools, allowed, blockers, events = asyncio.run(startup())
    assert RecoveryPlanAction.AUTOMATIC_REPAIR in allowed
    assert not blockers
    assert tools["post_journal"].calls == []
    terminal = _terminals(events)["post_journal"]
    assert terminal.payload["simulated_by"] == "not_carried_out"
    assert terminal.payload["recovered"] is True


#: How the host revokes a sleeping fork, as the restart its wake runs in enrolls it.
WAKE_REVOCATIONS: dict[str, dict[str, Any]] = {
    # The lineage may run nothing: every call is refused, simulated or not.
    "unenrolled": {"enroll": False},
    "model_runs_off": {"allow_model_runs": False},
    # The fork's agent is no longer among the controller's agents.
    "agent_dropped": {},
    # Only the fork's own allowance changed: its simulated tools stay simulated.
    "simulation_off": {"simulate": False},
    "narrowed": {"host_tools": ()},
}


@pytest.mark.parametrize("revocation", sorted(WAKE_REVOCATIONS))
def test_a_revoked_forks_wake_answers_its_simulated_calls_by_the_lineage(
    tmp_path: Path, revocation: str
) -> None:
    """The wake is delivered; then the fork fails at its next step.

    Where the lineage may run nothing, a simulated call left in the woken round
    is refused like every other call: one unmarked block, no start. Where only
    the fork's allowance changed, it is still answered as simulated.
    """

    from datetime import UTC, datetime

    from tests.core.test_sleep_until import _Clock

    from cayu.storage import SQLiteTaskStore
    from cayu.tasks import deliver_session_wake
    from cayu.tools import SleepUntilTool

    database = tmp_path / "sessions.db"
    clock = _Clock(datetime.now(UTC))
    tools = {**_tools(), "sleep_until": SleepUntilTool()}

    def build(provider: ScriptedProvider, **options: Any):
        options = {"host_tools": ("sleep_until",), **options}
        return _app(
            SQLiteSessionStore(database),
            provider,
            tools=tools,  # type: ignore[arg-type]
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            clock=clock,
            **options,
        )

    async def asleep() -> str:
        app, _tools_by_name = build(
            ScriptedProvider(
                [
                    _completed("closed"),
                    _two_calls(
                        ("sleep_until", {"duration_seconds": 1}), ("post_journal", {"amount": 6})
                    ),
                ]
            )
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        checkpoint = await SQLiteSessionStore(database).load_checkpoint("compass-child")
        assert checkpoint is not None
        return checkpoint["pending_wake"]["continuation"]["input_id"]

    async def woken(wake_id: str):
        provider = ScriptedProvider([_completed("done")])
        app, _tools_by_name = build(provider, **WAKE_REVOCATIONS[revocation])
        if revocation == "agent_dropped":
            from dataclasses import replace

            registry = app._agent_registry
            registry._fork_controllers[CONTROLLER] = replace(
                registry.fork_controller(CONTROLLER), agents=("payroll",)
            )
        clock.advance(1.1)
        with contextlib.suppress(ForkControllerDenied):
            await deliver_session_wake(app, session_id="compass-child", wake_id=wake_id)
        store = SQLiteSessionStore(database)
        return provider, await store.load("compass-child"), await _events(store, "compass-child")

    provider, child, events = asyncio.run(woken(asyncio.run(asleep())))
    assert provider.requests == []
    assert tools["post_journal"].calls == []
    assert child is not None and child.status is SessionStatus.FAILED
    journal = [event for event in events if event.tool_name == "post_journal"]
    [terminal] = [
        event for event in journal if event.type in {*TERMINALS, EventType.TOOL_CALL_BLOCKED}
    ]
    if revocation in {"unenrolled", "model_runs_off", "agent_dropped"}:
        assert [event.type for event in journal] == [EventType.TOOL_CALL_BLOCKED]
        assert terminal.payload["blocked_by"] == "fork_controller_allowance"
        assert "simulated" not in terminal.payload
    else:
        assert terminal.payload["simulated"] is True
        assert terminal.payload["simulated_by"] == "not_carried_out"


@pytest.mark.parametrize("revoked_by", ["model_runs_off", "simulation_off"])
def test_a_simulated_call_orphaned_by_a_failed_fork_is_closed_with_the_others(
    revoked_by: str,
) -> None:
    """The gate fails the fork after its step; the resume closes the call, unanswered.

    Once the host restores what it took, the controller's resume closes the
    orphaned simulated call as every orphaned call is closed (one fork-refusal
    block, no start), never answered as simulated after the fork failed.
    """

    from dataclasses import replace

    holder: dict[str, Any] = {}

    class RevokingProvider(ScriptedProvider):
        async def stream(self, request):
            if len(self.requests) == 1:
                registry = holder["app"]._agent_registry
                holder["enrolled"] = registry.fork_controller(CONTROLLER)
                registry._fork_controllers[CONTROLLER] = (
                    replace(holder["enrolled"], simulate_host_tools=False)
                    if revoked_by == "simulation_off"
                    else replace(holder["enrolled"], allow_model_runs=False, fork_budget_limit=None)
                )
            async for event in super().stream(request):
                yield event

    async def scenario():
        provider = RevokingProvider(
            [_completed("closed"), _calls("post_journal", {"amount": 3}), _completed("done")]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider)
        holder["app"] = app
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        with contextlib.suppress(ForkControllerDenied):
            await _resume(controller)
        failed = await store.load("compass-child")
        app._agent_registry._fork_controllers[CONTROLLER] = holder["enrolled"]
        before = len(await store.load_events("compass-child"))
        await _resume(controller)
        events = (await store.load_events("compass-child"))[before:]
        return failed, events, await store.load("compass-child"), tools

    failed, events, resumed, tools = asyncio.run(scenario())
    assert failed is not None and failed.status is SessionStatus.FAILED
    journal = [event for event in events if event.tool_name == "post_journal"]
    assert [event.type for event in journal] == [EventType.TOOL_CALL_BLOCKED]
    assert journal[0].payload["blocked_by"] == "fork_controller_allowance"
    assert "simulated" not in journal[0].payload
    assert tools["post_journal"].calls == []
    assert resumed is not None and resumed.status is SessionStatus.COMPLETED


def _lose_paused_round_at(tool: str, monkeypatch: pytest.MonkeyPatch) -> Callable[[CayuApp], None]:
    """Lose the process when the woken round reaches ``tool``, once its earlier calls are staged."""

    from cayu.runtime._paused_tool_round import PausedToolRound

    def lose(app: CayuApp) -> None:
        del app
        lost = {"done": False}

        def stopping(method):
            def wrapper(self, *args, **kwargs):
                if kwargs["tool_call"].name != tool or lost["done"]:
                    return method(self, *args, **kwargs)
                lost["done"] = True

                async def gone():
                    raise ProcessLoss()
                    yield

                return gone()

            return wrapper

        for name in ("execute", "reject_policy", "publish_result"):
            monkeypatch.setattr(PausedToolRound, name, stopping(getattr(PausedToolRound, name)))

    return lose


@pytest.mark.parametrize("refused", ["unexposed", "denied"])
def test_a_restarted_wake_leaves_a_refused_sibling_to_its_rejection(
    tmp_path: Path, refused: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sibling the plan refused keeps its refusal after a crash in the woken round.

    The process is lost once the sleep's terminal is staged; the retried wake
    gives the sibling the same answer an uninterrupted wake gives (the fixed
    exposure block, or production's refusal), and the round closes.
    """

    from cayu.tools.exposure import StaticToolExposurePolicy

    sibling = "post_journal" if refused == "unexposed" else "wire_funds"
    options: dict[str, Any] = {"order": ("sleep_until", sibling)}
    if refused == "unexposed":
        options["tool_exposure_policy"] = StaticToolExposurePolicy(
            profile_id="sleeper", tools=("sleep_until",)
        )
    tools, _outcomes, uninterrupted = asyncio.run(_woken_fork(**options))
    tools, outcomes, recovered = asyncio.run(
        _woken_fork(
            **options,
            crash=True,
            database=tmp_path / "sessions.db",
            lose=_lose_paused_round_at(sibling, monkeypatch),
        )
    )
    assert [outcome.value for outcome in outcomes] == ["continued"]
    assert tools[sibling].calls == []
    live = [
        event
        for event in uninterrupted
        if event.tool_name == sibling and event.type in {*TERMINALS, EventType.TOOL_CALL_BLOCKED}
    ]
    after_crash = [
        event
        for event in recovered
        if event.tool_name == sibling and event.type in {*TERMINALS, EventType.TOOL_CALL_BLOCKED}
    ]
    assert [event.type for event in after_crash] == [EventType.TOOL_CALL_BLOCKED]
    assert [event.type for event in live] == [EventType.TOOL_CALL_BLOCKED]
    if refused == "unexposed":
        assert after_crash[0].payload["blocked_by"] == "tool_exposure"
        assert "simulated" not in after_crash[0].payload
    else:
        assert after_crash[0].payload["simulated_by"] == "blocked"
    assert after_crash[0].payload["result"] == live[0].payload["result"]


def test_a_dropped_agents_served_tool_fork_answers_no_simulated_call_on_its_wake(
    tmp_path: Path,
) -> None:
    """The wake of a fork that runs as the controller's body agent is refused first.

    The fork holds the controller's served tools and simulates ``post_journal``;
    its round sleeps with a simulated call pending. Once the controller no longer
    enrolls the fork's agent, the wake is refused before anything of the round
    runs: no simulated answer is produced for a fork that may not run.
    """

    from datetime import timedelta

    from tests.core.test_fork_controller_host_tool_rule import (
        LOOKUP,
        PAYROLL,
        _Clock,
        _sleeper_app,
    )
    from tests.core.test_session_fork_overlays import USAGE, _controller_toolset, _fork_request

    from cayu.providers import ModelStreamEvent
    from cayu.storage import SQLiteTaskStore
    from cayu.tasks import deliver_session_wake
    from cayu.tools import ToolCapabilityCeiling

    sessions_path, tasks_path = tmp_path / "sessions.sqlite", tmp_path / "tasks.sqlite"
    clock = _Clock()
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("sleep_until", "post_journal")),
    )
    sleep = ModelStreamEvent.tool_call(
        id="call-sleep", name="sleep_until", arguments={"duration_seconds": 30}
    )
    lookup = ModelStreamEvent.tool_call(id="call-lookup", name=LOOKUP, arguments={"q": "x"})
    post = ModelStreamEvent.tool_call(id="call-post", name="post_journal", arguments={"amount": 3})
    done = ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE})

    async def first_release() -> str:
        sessions = SQLiteSessionStore(sessions_path)
        toolset, _server = _controller_toolset()
        app, _tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            ScriptedProvider([_completed("closed"), [sleep, lookup, post, done]]),
            controller={
                "host_tools": ("sleep_until",),
                "agents": (HOST_AGENT, PAYROLL),
                "mcp_toolsets": (toolset,),
                "simulate_host_tools": True,
            },
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(request))
        child = await sessions.load("compass-child")
        assert child is not None and "post_journal" in fork_simulated_tools(child.metadata)
        await _resume(controller)
        checkpoint = await sessions.load_checkpoint("compass-child")
        assert checkpoint is not None
        return checkpoint["pending_wake"]["continuation"]["input_id"]

    async def dropped(wake_id: str):
        sessions = SQLiteSessionStore(sessions_path)
        toolset, _server = _controller_toolset()
        provider = ScriptedProvider([])
        app, tools = _sleeper_app(
            sessions,
            SQLiteTaskStore(tasks_path, clock=clock),
            clock,
            provider,
            controller={
                "agents": (PAYROLL,),
                "mcp_toolsets": (toolset,),
                "simulate_host_tools": True,
            },
        )
        clock.now += timedelta(seconds=30)
        with pytest.raises(ForkControllerDenied) as refused:
            await deliver_session_wake(app, session_id="compass-child", wake_id=wake_id)
        return refused.value, tools, provider, await _events(sessions, "compass-child")

    wake_id = asyncio.run(first_release())
    refused, tools, provider, events = asyncio.run(dropped(wake_id))
    assert "enroll the agent for the controller again" in str(refused)
    assert provider.requests == []
    assert tools["post_journal"].calls == []
    # Nothing of the woken round was answered: no simulated (or any) terminal.
    assert not [
        event
        for event in events
        if event.tool_name == "post_journal"
        and event.type in {*TERMINALS, EventType.TOOL_CALL_BLOCKED}
    ]


@pytest.mark.parametrize("simulate", [False, True], ids=["simulation_off", "simulation_on"])
@pytest.mark.parametrize("selection", ["inherit_parent", "current_child"])
@pytest.mark.parametrize("narrowed_to", [("read_ledger",), ("read_ledger", "post_journal")])
def test_an_initial_invocation_narrows_what_the_fork_holds_and_simulates(
    simulate: bool, selection: str, narrowed_to: tuple[str, ...]
) -> None:
    """The fork omits its ceiling and narrows it on its initial invocation.

    Turning simulation on never breaks such a request: the durable ceiling, the
    simulation record and the selected profile come from one ceiling. A tool the
    initial invocation narrows away is neither held nor simulated; with the
    parent's profile, the first invocation and a later resume run under the
    stored record. A ``current_child`` fork narrowed to its allowance needs an
    adoption policy for its narrowed grants, with simulation as without; one
    that keeps a simulated tool is admitted by the built-in overlay adoption.
    """

    from tests.core.test_session_fork_overlays import _fork_request

    from cayu.runtime.execution_profiles import ExecutionProfileAdoptionRejected
    from cayu.sessions._fork_simulation import fork_simulated_tools
    from cayu.tasks import (
        DispatchRequest,
        DispatchStatus,
        InMemoryTaskStore,
        TaskStoreDispatcher,
    )
    from cayu.tools.exposure import tool_capability_ceiling_from_session_metadata

    async def scenario():
        provider = ScriptedProvider([_completed("closed"), _completed("read"), _completed("again")])
        store = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks)
        app, tools = _app(
            store, provider, simulate=simulate, task_store=tasks, dispatcher=dispatcher
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        invocation = ResumeRequest(
            session_id="compass-child",
            messages=[Message.text("user", "Read.")],
            tool_capability_ceiling=ToolCapabilityCeiling(tool_names=narrowed_to),
        )
        options: dict[str, Any] = {
            "tool_capability_ceiling": None,
            "expected_source": await controller.snapshot_source("trunk"),
            "initial_invocation": invocation,
            "initial_dispatch_id": "compass-dispatch-1",
        }
        request = (
            _fork(**options)
            if selection == "inherit_parent"
            else _fork_request(overlay=_overlay(tools=()), **options)
        )
        if not simulate and "post_journal" in narrowed_to:
            # Without simulation the tool is outside the allowance: refused, as before.
            return await _forbidden(controller.fork(request)), None, None, tools
        if selection == "current_child" and "post_journal" not in narrowed_to:
            # As without simulation: refused for its narrowed grants.
            with pytest.raises(ExecutionProfileAdoptionRejected, match="tool_view_grants"):
                await _drain(controller.fork(request))
            return None, None, None, tools
        await _drain(controller.fork(request))
        child = await store.load("compass-child")
        if selection == "current_child":
            return child, None, None, tools
        await app.dispatch(
            DispatchRequest(
                session_id="compass-child",
                dispatch_id="compass-dispatch-1",
                messages=invocation.messages,
                tool_capability_ceiling=invocation.tool_capability_ceiling,
            )
        )
        first = await dispatcher.process_next(app, worker_id="host-worker")
        await _resume(controller)
        return child, first, await store.load("compass-child"), tools

    child, first, resumed, tools = asyncio.run(scenario())
    assert tools["post_journal"].calls == []
    if not simulate and "post_journal" in narrowed_to:
        assert isinstance(child, ForkControllerDenied)
        return
    if selection == "current_child" and child is None:
        return
    assert child is not None
    if selection == "inherit_parent":
        assert first is not None and first.status is DispatchStatus.COMPLETED
        assert resumed is not None and resumed.status is SessionStatus.COMPLETED
    held = set(tool_capability_ceiling_from_session_metadata(child.metadata).tool_names)
    simulated = fork_simulated_tools(child.metadata)
    assert "read_ledger" in held and "read_ledger" not in simulated
    if simulate and "post_journal" in narrowed_to:
        assert "post_journal" in held and "post_journal" in simulated
    else:
        # Narrowed away (or never allowed): neither held nor simulated.
        assert "post_journal" not in held and "post_journal" not in simulated


@pytest.mark.parametrize("selection", ["current_child", "inherit_parent"])
@pytest.mark.parametrize("simulate", [False, True], ids=["simulation_off", "simulation_on"])
def test_a_new_fork_of_a_simulating_fork_follows_the_hosts_simulation(
    simulate: bool, selection: str
) -> None:
    """Read from the source's record: with simulation off no new fork is made of it.

    The allowance is unchanged, so a ``current_child`` fork's ceiling would hold no
    simulated name at all after filtering; the source still simulates, so it is
    revoked, and so is any new fork of it. With simulation on again, the new fork
    keeps every tool its source simulated.
    """

    from tests.core.test_session_fork_overlays import _fork_request

    async def scenario():
        store = InMemorySessionStore()
        app, _tools_by_name = _app(
            store,
            ScriptedProvider([_completed("ok"), _calls("post_journal", {}), _completed("ok")]),
        )
        await _run_trunk(app)
        await _drain(app.fork_controller_access(SUBJECT).fork(_fork()))
        source = await store.load("compass-child")
        restarted, _tools_by_name = _app(store, ScriptedProvider([]), simulate=simulate)
        request = _fork(
            "compass-grandchild",
            source_session_id="compass-child",
            **(
                {
                    "execution_profile_selection": "current_child",
                    "profile_adoption": _fork_request().profile_adoption,
                }
                if selection == "current_child"
                else {}
            ),
        )
        access = restarted.fork_controller_access(SUBJECT)
        refused = None if simulate else await _forbidden(access.fork(request))
        if simulate:
            await _drain(access.fork(request))
        return source, refused, await store.load("compass-grandchild")

    source, refused, grandchild = asyncio.run(scenario())
    assert source is not None and "post_journal" in fork_simulated_tools(source.metadata)
    if not simulate:
        assert isinstance(refused, ForkControllerDenied)
        assert grandchild is None
    else:
        assert grandchild is not None
        assert fork_simulated_tools(source.metadata) <= fork_simulated_tools(grandchild.metadata)


@pytest.mark.parametrize("simulate", [False, True], ids=["simulation_off", "simulation_on"])
@pytest.mark.parametrize("narrowed_by", ["initial_invocation", "ceiling"])
def test_a_fork_of_a_simulating_fork_narrowed_to_real_tools_keeps_its_profile(
    simulate: bool, narrowed_by: str
) -> None:
    """A fork of the controller's own simulating fork, ``inherit_parent``, narrowed to real tools.

    It keeps none of its source's simulated tools. With simulation off it is
    accepted; with simulation on it is accepted too, carrying the effect
    authority its source wrapped (named in its source's record), and it runs
    and resumes under the stored record.
    """

    from cayu.sessions._fork_simulation import fork_simulation_effect_authority
    from cayu.tasks import (
        DispatchRequest,
        DispatchStatus,
        InMemoryTaskStore,
        TaskStoreDispatcher,
    )

    read_only = ToolCapabilityCeiling(tool_names=("read_ledger",))

    async def scenario():
        provider = ScriptedProvider([_completed("closed"), _completed("read"), _completed("again")])
        store = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks)
        app, tools = _app(
            store, provider, simulate=simulate, task_store=tasks, dispatcher=dispatcher
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        first = await store.load("compass-child")
        invocation = ResumeRequest(
            session_id="compass-probe",
            messages=[Message.text("user", "Read.")],
            tool_capability_ceiling=read_only,
        )
        options: dict[str, Any] = (
            {
                "tool_capability_ceiling": None,
                "expected_source": await controller.snapshot_source("compass-child"),
                "initial_invocation": invocation,
                "initial_dispatch_id": "compass-dispatch-2",
            }
            if narrowed_by == "initial_invocation"
            else {"tool_capability_ceiling": read_only}
        )
        await _drain(
            controller.fork(_fork("compass-probe", source_session_id="compass-child", **options))
        )
        probe = await store.load("compass-probe")
        if narrowed_by == "initial_invocation":
            await app.dispatch(
                DispatchRequest(
                    session_id="compass-probe",
                    dispatch_id="compass-dispatch-2",
                    messages=invocation.messages,
                    tool_capability_ceiling=read_only,
                )
            )
            ran = await dispatcher.process_next(app, worker_id="host-worker")
            assert ran is not None and ran.status is DispatchStatus.COMPLETED
        await _resume(controller, "compass-probe")
        return first, probe, await store.load("compass-probe"), tools

    first, probe, resumed, tools = asyncio.run(scenario())
    assert first is not None and probe is not None and resumed is not None
    assert resumed.status is SessionStatus.COMPLETED
    assert fork_simulated_tools(probe.metadata) == frozenset()
    assert tools["post_journal"].calls == []
    if simulate:
        # It names the component its source wrapped, which it now carries.
        assert fork_simulation_effect_authority(probe.metadata) == (
            fork_simulation_effect_authority(first.metadata)
        )


@pytest.mark.parametrize("refused", ["unexposed", "denied"])
def test_a_restarted_wake_keeps_a_refused_siblings_answer_without_a_controller(
    tmp_path: Path, refused: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not about forks: any session's retried wake leaves a plan-refused sibling to its rejection.

    The agent's own session sleeps beside a call its plan refused (one the step
    didn't expose, or one the policy denies), and the process is lost once the
    sleep's terminal is staged. The retried wake continues, and the sibling gets
    the answer an uninterrupted wake gives it.
    """

    from datetime import UTC, datetime

    from tests.core._execution_profile_fixtures import rebind_test_invocation
    from tests.core.test_sleep_until import _Clock

    from cayu.storage import SQLiteTaskStore
    from cayu.tasks import deliver_session_wake
    from cayu.tasks.session_wakes import _cancel_session_wake_attempts
    from cayu.tools import SleepUntilTool
    from cayu.tools.exposure import StaticToolExposurePolicy

    sibling = "post_journal" if refused == "unexposed" else "wire_funds"
    arguments = {"post_journal": {"amount": 6}, "wire_funds": {"usd": 5}}[sibling]

    async def wake(database: Path, *, crash: bool):
        clock = _Clock(datetime.now(UTC))
        store = SQLiteSessionStore(database)
        tasks = SQLiteTaskStore(database.with_name("tasks.db"))
        tools = {
            **_tools(),
            "wire_funds": NeverRun("wire_funds", ToolEffect.EXTERNAL),
            "sleep_until": SleepUntilTool(),
        }

        def build(provider: ScriptedProvider):
            return _app(
                store,
                provider,
                tools=tools,  # type: ignore[arg-type]
                enroll=False,
                policy=StaticToolPolicy(deny={"wire_funds"}),
                task_store=tasks,
                clock=clock,
                **(
                    {
                        "tool_exposure_policy": StaticToolExposurePolicy(
                            profile_id="sleeper", tools=("sleep_until",)
                        )
                    }
                    if refused == "unexposed"
                    else {}
                ),
            )

        app, _tools_by_name = build(
            ScriptedProvider(
                [
                    _two_calls(("sleep_until", {"duration_seconds": 1}), (sibling, arguments)),
                    _completed("done"),
                ]
            )
        )
        await _run_trunk(app)
        checkpoint = await store.load_checkpoint("trunk")
        assert checkpoint is not None
        wake_id = checkpoint["pending_wake"]["continuation"]["input_id"]
        clock.advance(1.1)
        if crash:
            _lose_paused_round_at(sibling, monkeypatch)(app)
            with pytest.raises(ProcessLoss):
                await deliver_session_wake(app, session_id="trunk", wake_id=wake_id)
            monkeypatch.undo()
            app, _tools_by_name = build(ScriptedProvider([_completed("done")]))
            await rebind_test_invocation(store, "trunk")
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="trunk")
            )
            await _cancel_session_wake_attempts(app, wake_id)
        outcome = await deliver_session_wake(app, session_id="trunk", wake_id=wake_id)
        answers = [
            event
            for event in await _events(store, "trunk")
            if event.tool_name == sibling
            and event.type in {*TERMINALS, EventType.TOOL_CALL_BLOCKED}
        ]
        return outcome, answers, tools

    outcome, live, _tools_by_name = asyncio.run(wake(tmp_path / "live.db", crash=False))
    outcome_after, after_crash, tools = asyncio.run(wake(tmp_path / "crash.db", crash=True))
    assert outcome.value == outcome_after.value == "continued"
    assert tools[sibling].calls == []
    assert [event.type for event in after_crash] == [EventType.TOOL_CALL_BLOCKED]
    assert after_crash[0].payload["result"] == live[0].payload["result"]
    assert "simulated" not in after_crash[0].payload


def test_a_crash_before_the_round_commits_leaves_simulated_terminals_one_record(
    tmp_path: Path,
) -> None:
    """A multi-call round with a dynamic secret scope: arguments are finalized at publication.

    Its simulated calls' hooks are already done, yet the finalized projection is
    persisted with each stage before its terminal is appended, so a process lost
    before the round commits leaves stages and appended terminals that agree,
    and recovery completes the round.
    """

    from tests.core.test_tool_start_argument_quarantine import _portable_environment_spec

    from cayu.environments.base import Environment
    from cayu.sessions.records import SessionStatus
    from cayu.vaults.static import StaticVault

    class Lost(Exception):
        pass

    class LosingStore(SQLiteSessionStore):
        invocation_lifecycle_command_version = 1
        lose = True
        lost = False

        async def publish_runtime_publication(self, session_id, *, request, **options):
            if request.kind == "tool-round" and self.lose and session_id == "compass-child":
                self.lost = True
                raise Lost("lost before the round commits")
            return await super().publish_runtime_publication(session_id, request=request, **options)

    async def scenario():
        store = LosingStore(tmp_path / "sessions.db")
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _two_calls(("post_journal", {"amount": 3}), ("reserve_number", {"kind": "x"})),
                _completed("done"),
            ]
        )
        app, tools = _app(store, provider)
        # A vault makes the round's secret scope dynamic.
        app.register_environment(
            Environment(_portable_environment_spec("vaulted"), vault=StaticVault({"s": "v"})),
            default=True,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        with contextlib.suppress(Lost):
            await _resume(controller)
        assert store.lost
        store.lose = False
        await store.release_run_fence("compass-child")
        await store.update_status("compass-child", SessionStatus.INTERRUPTED)
        recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child")
        )
        return recovery, tools, await _events(store, "compass-child")

    recovery, tools, events = asyncio.run(scenario())
    assert IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND in recovery.actions
    assert tools["post_journal"].calls == [] and tools["reserve_number"].calls == []
    answers = [
        event for event in events if event.type in TERMINALS and event.payload.get("simulated")
    ]
    # One terminal per call, its arguments finalized.
    assert sorted(event.tool_name for event in answers) == ["post_journal", "reserve_number"]
    assert {event.payload["arguments_state"] for event in answers} == {"finalized"}
