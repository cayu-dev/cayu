"""A host-set limit on the tool calls each of a controller's forks runs for real."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_fork_controller_host_tool_rule import HostTool
from tests.core.test_session_fork_overlays import (
    CONTROLLER,
    HOST_AGENT,
    SUBJECT,
    USAGE,
    ScriptedProvider,
    _completed,
    _controller_server,
    _drain,
    _fork_request,
    _http,
    _overlay,
    _run_trunk,
    durable_budget_ledger,
    fork_budget_limit,
)

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.events import Event, EventType
from cayu.fork_controllers import ForkController, ForkControllerDenied, ForkHostToolRule
from cayu.observability.hooks import RuntimeHook
from cayu.providers.base import ModelStreamEvent
from cayu.sessions import SessionExecutionProfiles
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryAction, IncompleteSessionRecoveryRequest
from cayu.sessions.requests import ForkSessionRequest
from cayu.storage import SQLiteSessionStore
from cayu.tools.base import ToolContext, ToolEffect, ToolResult
from cayu.tools.policy import (
    StaticToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
)

RULE = ForkHostToolRule.EFFECT_FREE_WITHOUT_APPROVAL
LIMIT_TEXT = "Answer with what you have."
TERMINALS = {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED}


class NeverRun(HostTool):
    """A tool the fork simulates, so it must never run."""

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.calls.append(args)
        raise AssertionError(f"{self.spec.name} ran in a fork that simulates it.")


class Hooks(RuntimeHook):
    """Records every tool hook the runtime runs."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str]] = []

    async def before_tool_call(self, context):
        self.seen.append(("before", context.tool_call_id))

    async def after_tool_call(self, context):
        self.seen.append(("after", context.tool_call_id))


class LookupEntry(HostTool):
    """An effect-free read whose schema requires an integer ``entry``."""

    def __init__(self) -> None:
        super().__init__("lookup_entry", ToolEffect.NONE)
        self.spec = self.spec.model_copy(
            update={
                "input_schema": {
                    "type": "object",
                    "properties": {"entry": {"type": "integer"}},
                    "required": ["entry"],
                    "additionalProperties": False,
                }
            }
        )


def _tools() -> dict[str, HostTool]:
    return {
        # A paid read the rule holds for real: the calls the limit is for.
        "read_ledger": HostTool("read_ledger", ToolEffect.NONE),
        # An external read the host names, held for real too.
        "fetch_rates": HostTool("fetch_rates", ToolEffect.EXTERNAL),
        # A write the fork simulates when simulation is on.
        "post_journal": NeverRun("post_journal", ToolEffect.EXTERNAL),
        # Named by the host, and always denied by the agent's policy.
        "wire_funds": NeverRun("wire_funds", ToolEffect.NONE),
        # Admitted by the rule; a call with invalid arguments is blocked before it starts.
        "lookup_entry": LookupEntry(),
    }


def _app(
    store,
    provider: ScriptedProvider,
    *,
    limit: int | None = 2,
    simulate: bool = False,
    enroll: bool = True,
    hooks: Hooks | None = None,
    extra_tools: tuple[Any, ...] = (),
    tool_policy: ToolPolicy | None = None,
    loop_policies: tuple[Any, ...] = (),
    task_store: Any = None,
    clock: Any = None,
    excluded: tuple[str, ...] = (),
    named: tuple[str, ...] = (),
) -> tuple[CayuApp, dict[str, HostTool]]:
    tools = _tools()
    app = CayuApp(
        session_store=store,
        enable_logging=False,
        budget_ledger=durable_budget_ledger(store),
        runtime_hooks=None if hooks is None else [hooks],
        **({} if task_store is None else {"task_store": task_store}),
        **({} if clock is None else {"clock": clock}),
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name=HOST_AGENT, model="fake-model", system_prompt="Close the books."),
        tools=[*tools.values(), *extra_tools],
        tool_policy=StaticToolPolicy(deny=("wire_funds",)) if tool_policy is None else tool_policy,
        loop_policies=loop_policies or None,
    )
    if enroll:
        app.enroll_fork_controller(
            ForkController(
                name=CONTROLLER,
                subjects=(SUBJECT,),
                agents=(HOST_AGENT,),
                host_tools=("fetch_rates", "wire_funds", *named),
                host_tool_rule=RULE,
                excluded_host_tools=excluded,
                simulate_host_tools=simulate,
                allow_model_runs=True,
                fork_budget_limit=fork_budget_limit(),
                max_tool_calls_per_fork=limit,
            )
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


def _round(*calls: tuple[str, str, dict[str, Any]]) -> list[ModelStreamEvent]:
    """One model step that makes ``calls`` (id, tool, arguments) together."""

    return [
        *(
            ModelStreamEvent.tool_call(id=call_id, name=name, arguments=arguments)
            for call_id, name, arguments in calls
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE}),
    ]


async def _resume(controller, session_id: str = "compass-child") -> list[Event]:
    return await _drain(
        controller.resume(
            ResumeRequest(session_id=session_id, messages=[Message.text("user", "Check it.")])
        )
    )


def _by_call(events: list[Event], types: set[EventType]) -> dict[str, Event]:
    return {
        event.payload["tool_call_id"]: event
        for event in events
        if event.type in types and "tool_call_id" in event.payload
    }


def _started(events: list[Event]) -> set[str]:
    return set(_by_call(events, {EventType.TOOL_CALL_STARTED}))


def _assert_refused(event: Event, limit: int) -> None:
    assert event.type is EventType.TOOL_CALL_BLOCKED
    assert event.payload["denied_by"] == "fork_tool_call_limit"
    assert event.payload["decision"] == "deny"
    assert event.payload["metadata"] == {"fork_tool_call_limit": limit}
    assert LIMIT_TEXT in event.payload["result"]["content"]


def _tool_results(request) -> list[str]:
    return [
        str(part.content)
        for message in request.messages
        for part in message.content
        if getattr(part, "type", None) == "tool_result"
    ]


def test_a_fork_at_its_limit_refuses_further_calls_and_still_answers() -> None:
    """Parallel calls crossing the limit: the earliest ones run, in the model's order."""

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("a", "read_ledger", {"month": "08"})),
                _round(
                    ("b", "read_ledger", {"month": "09"}),
                    ("c", "fetch_rates", {"day": 1}),
                    ("d", "read_ledger", {"month": "10"}),
                ),
                _round(("e", "fetch_rates", {"day": 2})),
                _completed("September is closed, from two reads."),
            ]
        )
        store = InMemorySessionStore()
        hooks = Hooks()
        app, tools = _app(store, provider, hooks=hooks)
        await _run_trunk(app)
        hooks.seen.clear()
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        events = await _resume(controller)
        return provider, tools, hooks, events, await store.load_events("compass-child")

    provider, tools, hooks, events, stored = asyncio.run(scenario())
    assert tools["read_ledger"].calls == [{"month": "08"}, {"month": "09"}]
    assert tools["fetch_rates"].calls == []
    assert _started(stored) == {"a", "b"}
    terminals = _by_call(stored, TERMINALS)
    assert terminals["a"].type is terminals["b"].type is EventType.TOOL_CALL_COMPLETED
    for call_id in ("c", "d", "e"):
        _assert_refused(terminals[call_id], 2)
        # Nothing about a refused call runs before it; observers see its terminal,
        # as they see any policy refusal's.
        assert ("before", call_id) not in hooks.seen
        assert ("after", call_id) in hooks.seen
    # The model reads the refusal and finishes with an answer.
    assert any(LIMIT_TEXT in text for text in _tool_results(provider.requests[-1]))
    assert events[-1].type is EventType.SESSION_COMPLETED


def test_simulated_calls_are_not_counted() -> None:
    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(
                    ("a", "post_journal", {"amount": 1}),
                    ("b", "read_ledger", {"month": "09"}),
                    ("c", "post_journal", {"amount": 2}),
                    ("d", "read_ledger", {"month": "10"}),
                ),
                _completed("Proposed two postings."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=1, simulate=True)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        events = await _resume(controller)
        return tools, events, await store.load_events("compass-child")

    tools, events, stored = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert tools["read_ledger"].calls == [{"month": "09"}]
    assert tools["post_journal"].calls == []
    terminals = _by_call(stored, TERMINALS)
    assert terminals["a"].payload["simulated"] is True
    assert terminals["c"].payload["simulated"] is True
    _assert_refused(terminals["d"], 1)


def test_resume_replay_and_restart_keep_the_count(tmp_path: Path) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")

    async def first():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("a", "read_ledger", {"month": "08"})),
                _completed("one read"),
            ]
        )
        app, tools = _app(store, provider)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        return tools

    async def second():
        provider = ScriptedProvider(
            [
                _round(
                    ("b", "read_ledger", {"month": "09"}), ("c", "read_ledger", {"month": "10"})
                ),
                _completed("two reads"),
                _round(("d", "read_ledger", {"month": "11"})),
                _completed("no more reads"),
            ]
        )
        app, tools = _app(store, provider)
        controller = app.fork_controller_access(SUBJECT)
        # The same fork request again returns the same fork, with its count.
        replay = await _drain(controller.fork(_fork()))
        await _resume(controller)
        await _resume(controller)
        return tools, replay

    async def a_new_fork():
        provider = ScriptedProvider(
            [_round(("x", "read_ledger", {"month": "12"})), _completed("fresh")]
        )
        app, tools = _app(store, provider)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(
            controller.fork(_fork("compass-grandchild", source_session_id="compass-child"))
        )
        await _resume(controller, "compass-grandchild")
        return tools

    assert asyncio.run(first())["read_ledger"].calls == [{"month": "08"}]
    tools, replay = asyncio.run(second())
    assert replay
    assert tools["read_ledger"].calls == [{"month": "09"}]
    stored = asyncio.run(store.load_events("compass-child"))
    terminals = _by_call(stored, TERMINALS)
    for call_id in ("c", "d"):
        _assert_refused(terminals[call_id], 2)
    assert _started(stored) == {"a", "b"}
    # A fork of a fork is a new fork, with a count of its own.
    assert asyncio.run(a_new_fork())["read_ledger"].calls == [{"month": "12"}]


def test_the_live_agent_and_a_fork_keep_their_profiles_with_a_limit() -> None:
    async def run(limit: int | None, *, enroll: bool = True):
        provider = ScriptedProvider(
            [
                # The live agent's own session is never limited.
                _round(
                    ("a", "read_ledger", {"month": "08"}),
                    ("b", "read_ledger", {"month": "09"}),
                    ("c", "read_ledger", {"month": "10"}),
                ),
                _completed("closed"),
                _completed("forked"),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=limit, enroll=enroll)
        own = await app.inspect_run_execution_profile(
            RunRequest(agent_name=HOST_AGENT, messages=[Message.text("user", "Close.")])
        )
        await _run_trunk(app)
        trunk = await app.inspect_session_execution_profiles("trunk")
        assert isinstance(trunk, SessionExecutionProfiles) and trunk.expected is not None
        fork = None
        if enroll:
            controller = app.fork_controller_access(SUBJECT)
            await _drain(controller.fork(_fork()))
            await _resume(controller)
            fork = await app.inspect_session_execution_profiles("compass-child")
            assert fork.expected is not None
            fork = fork.expected.fingerprint
        return own, trunk.expected.fingerprint, fork, len(tools["read_ledger"].calls)

    limited, unlimited = asyncio.run(run(1)), asyncio.run(run(None))
    assert limited == unlimited
    assert limited[3] == 3
    assert limited[:2] == asyncio.run(run(None, enroll=False))[:2]


def test_with_no_limit_nothing_changes() -> None:
    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(
                    ("a", "read_ledger", {"month": "08"}),
                    ("b", "read_ledger", {"month": "09"}),
                    ("c", "fetch_rates", {"day": 1}),
                ),
                _completed("done"),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=None)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        return tools, controller.enrollment(), await store.load_events("compass-child")

    tools, enrollment, stored = asyncio.run(scenario())
    assert len(tools["read_ledger"].calls) == 2 and len(tools["fetch_rates"].calls) == 1
    assert not any(event.type is EventType.TOOL_CALL_BLOCKED for event in stored)
    assert enrollment.max_tool_calls_per_fork is None
    # The answer has the shape it had before the limit existed.
    assert "max_tool_calls_per_fork" not in enrollment.model_dump(mode="json")


def test_the_limit_over_http_is_enforced_reported_and_readable() -> None:
    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("a", "read_ledger", {"month": "08"}), ("b", "fetch_rates", {"day": 1})),
                _completed("one read was enough"),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        server = _controller_server(app)
        answer = await _http(server, "GET", "/fork-controller/enrollment")
        created = await _http(
            server, "POST", "/fork-controller/fork", json=_fork().model_dump(mode="json")
        )
        resumed = await _http(
            server,
            "POST",
            "/fork-controller/resume",
            json=ResumeRequest(
                session_id="compass-child", messages=[Message.text("user", "Check it.")]
            ).model_dump(mode="json"),
        )
        read = await _http(server, "GET", "/fork-controller/sessions/compass-child/events")
        return tools, answer, created, resumed, read

    tools, answer, created, resumed, read = asyncio.run(scenario())
    assert answer.status_code == 200 and answer.json()["max_tool_calls_per_fork"] == 1
    assert created.status_code == 200, created.text
    assert resumed.status_code == 200, resumed.text
    assert tools["read_ledger"].calls == [{"month": "08"}] and tools["fetch_rates"].calls == []
    events = read.json()["events"]
    blocked = [event for event in events if event["type"] == "tool.call.blocked"]
    assert len(blocked) == 1
    assert blocked[0]["tool_name"] == "fetch_rates"
    assert blocked[0]["payload"]["denied_by"] == "fork_tool_call_limit"
    assert blocked[0]["payload"]["metadata"] == {"fork_tool_call_limit": 1}
    assert LIMIT_TEXT in blocked[0]["payload"]["result"]["content"]
    started = [event["tool_name"] for event in events if event["type"] == "tool.call.started"]
    assert started == ["read_ledger"]


class ProcessLoss(BaseException):
    """The process stops right after a durable write."""


def _lose_process_at_call(app: CayuApp, call_id: str, *, started: bool) -> None:
    """Stop before a call is dispatched, or after its start event and before its terminal."""

    invocation = app._tool_round_executor.invocation  # type: ignore[attr-defined]
    if not started:
        execute = invocation.execute

        def stopping_execute(**kwargs):
            if kwargs["tool_call"].id != call_id:
                return execute(**kwargs)

            async def lost():
                raise ProcessLoss()
                yield

            return lost()

        invocation.execute = stopping_execute
        return
    publish_result = invocation.terminals.publish_result

    def stopping_publish(**kwargs):
        if kwargs["event"].payload.get("tool_call_id") != call_id:
            return publish_result(**kwargs)

        async def lost():
            raise ProcessLoss()
            yield

        return lost()

    invocation.terminals.publish_result = stopping_publish


def test_recovery_answers_a_refused_external_call_without_a_person(tmp_path: Path) -> None:
    """A crash after the plan refused an external call, before its refusal was published."""

    store = SQLiteSessionStore(tmp_path / "sessions.db")

    async def crash():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("a", "fetch_rates", {"day": 1})),
                _round(("b", "fetch_rates", {"day": 2})),
            ]
        )
        app, tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at_call(app, "b", started=False)
        with pytest.raises(ProcessLoss):
            await _resume(controller)
        return tools, await store.load_events("compass-child")

    async def recover():
        provider = ScriptedProvider([_completed("Recovered."), _completed("Still one read.")])
        app, tools = _app(store, provider, limit=1)
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        events = await store.load_events("compass-child")
        continued = await _resume(app.fork_controller_access(SUBJECT))
        return tools, result, events, continued

    crashed_tools, before = asyncio.run(crash())
    assert crashed_tools["fetch_rates"].calls == [{"day": 1}]
    assert _started(before) == {"a"}
    assert "b" not in _by_call(before, TERMINALS)
    tools, result, events, continued = asyncio.run(recover())
    assert tools["fetch_rates"].calls == []
    assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions
    assert IncompleteSessionRecoveryAction.PENDING_APPROVAL not in result.actions
    refused = _by_call(events, TERMINALS)["b"]
    _assert_refused(refused, 1)
    assert refused.payload["recovered"] is True
    assert _started(events) == {"a"}
    assert continued[-1].type is EventType.SESSION_COMPLETED


def test_a_deferred_round_lost_after_its_terminals_recovers_one_record(tmp_path: Path) -> None:
    """The process stops after a deferred round appends its terminals, before it commits.

    An external call makes the round stage its terminals, the limit refusal among
    them. Recovery reuses what was appended: one terminal and one transcript result
    per call. (Which hook state the refusal is staged with is not what this pins:
    hooks on a limit refusal are pinned by the live and woken-round hook tests.)
    """

    from cayu.messages import ToolResultPart
    from cayu.runtime._durable_tool_round import DurableToolRound

    store = SQLiteSessionStore(tmp_path / "sessions.db")
    commit = DurableToolRound._commit_snapshot

    async def crash():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("a", "fetch_rates", {"day": 1}), ("b", "read_ledger", {})),
            ]
        )
        app, tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))

        async def lost(self, *args, **kwargs):
            if self._session.id == "compass-child":
                raise ProcessLoss()
            return await commit(self, *args, **kwargs)

        DurableToolRound._commit_snapshot = lost
        try:
            with pytest.raises(ProcessLoss):
                await _resume(controller)
        finally:
            DurableToolRound._commit_snapshot = commit
        return tools, await store.load_events("compass-child")

    async def recover():
        provider = ScriptedProvider([_completed("Recovered."), _completed("One read.")])
        app, tools = _app(store, provider, limit=1)
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        continued = await _resume(app.fork_controller_access(SUBJECT))
        return (
            tools,
            continued,
            await store.load_events("compass-child"),
            await store.load_transcript("compass-child"),
        )

    crashed_tools, before = asyncio.run(crash())
    assert crashed_tools["fetch_rates"].calls == [{"day": 1}]
    # Both terminals were appended before the process stopped.
    assert set(_by_call(before, TERMINALS)) == {"a", "b"}
    tools, continued, events, transcript = asyncio.run(recover())
    assert tools["fetch_rates"].calls == [] and tools["read_ledger"].calls == []
    for call_id in ("a", "b"):
        terminals = [
            event
            for event in events
            if event.type in TERMINALS and event.payload.get("tool_call_id") == call_id
        ]
        assert len(terminals) == 1, call_id
        results = [
            part
            for message in transcript
            for part in message.content
            if isinstance(part, ToolResultPart) and part.tool_call_id == call_id
        ]
        assert len(results) == 1, call_id
    _assert_refused(_by_call(events, TERMINALS)["b"], 1)
    assert _started(events) == {"a"}
    assert continued[-1].type is EventType.SESSION_COMPLETED


def test_a_call_started_before_a_crash_stays_counted(tmp_path: Path) -> None:
    """Started, then the process stopped before its terminal: counted once, never reset."""

    store = SQLiteSessionStore(tmp_path / "sessions.db")

    async def crash():
        provider = ScriptedProvider([_completed("closed"), _round(("a", "read_ledger", {}))])
        app, tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at_call(app, "a", started=True)
        with pytest.raises(ProcessLoss):
            await _resume(controller)
        return tools

    async def recover():
        provider = ScriptedProvider(
            [
                _completed("Recovered."),
                _round(("b", "read_ledger", {"month": "09"})),
                _completed("Answered from the first read."),
            ]
        )
        app, tools = _app(store, provider, limit=1)
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        controller = app.fork_controller_access(SUBJECT)
        await _resume(controller)
        continued = await _resume(controller)
        return tools, continued, await store.load_events("compass-child")

    assert asyncio.run(crash())["read_ledger"].calls == [{}]
    tools, continued, events = asyncio.run(recover())
    # The recovered call is not run again past the limit, and the next is refused.
    assert len(tools["read_ledger"].calls) <= 1
    assert {"month": "09"} not in tools["read_ledger"].calls
    assert _started(events) == {"a"}
    _assert_refused(_by_call(events, TERMINALS)["b"], 1)
    assert continued[-1].type is EventType.SESSION_COMPLETED


BLOCKED_ROUND = _round(
    # Invalid arguments: blocked before it starts, never counted.
    ("x", "lookup_entry", {"entry": "not a number"}),
    # Denied by the agent's policy: blocked before it starts, never counted.
    ("y", "wire_funds", {"amount": 9}),
    ("z", "read_ledger", {"month": "09"}),
    ("w", "read_ledger", {"month": "10"}),
)


def test_calls_blocked_before_they_run_are_never_counted_live() -> None:
    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                BLOCKED_ROUND,
                _completed("One read."),
            ]
        )
        store = InMemorySessionStore()
        hooks = Hooks()
        app, tools = _app(store, provider, limit=1, hooks=hooks)
        await _run_trunk(app)
        hooks.seen.clear()
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        events = await _resume(controller)
        return tools, hooks, events, await store.load_events("compass-child")

    tools, hooks, events, stored = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert tools["read_ledger"].calls == [{"month": "09"}]
    assert tools["wire_funds"].calls == [] and tools["lookup_entry"].calls == []
    # Neither blocked call starts, so neither takes the one call the limit leaves.
    assert _started(stored) == {"z"}
    terminals = _by_call(stored, TERMINALS)
    assert terminals["x"].type is EventType.TOOL_CALL_BLOCKED
    assert terminals["x"].payload["metadata"] == {"reason": "invalid_arguments"}
    assert terminals["y"].type is EventType.TOOL_CALL_BLOCKED
    assert terminals["y"].payload["denied_by"] == "tool_policy"
    # The runtime's own mark that the denial never starts is not published.
    assert not any("fork_tool_call_limit" in key for key in terminals["y"].payload["metadata"])
    _assert_refused(terminals["w"], 1)
    # Both are policy denials in a fork: after-tool hooks see them, before-tool hooks don't.
    for call_id in ("y", "w"):
        assert ("after", call_id) in hooks.seen
        assert ("before", call_id) not in hooks.seen


def test_calls_blocked_before_they_run_are_never_counted_after_a_crash(tmp_path: Path) -> None:
    """The process stops once the round's plan is written, before any call starts."""

    store = SQLiteSessionStore(tmp_path / "sessions.db")

    async def crash():
        provider = ScriptedProvider([_completed("closed"), BLOCKED_ROUND])
        app, tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        admission = app._tool_round_executor.invocation.admission  # type: ignore[attr-defined]
        checkpoint = admission.checkpoint_tool_round_policy_plan

        async def planned_then_lost(**kwargs):
            await checkpoint(**kwargs)
            raise ProcessLoss()

        admission.checkpoint_tool_round_policy_plan = planned_then_lost
        with pytest.raises(ProcessLoss):
            await _resume(controller)
        return tools

    async def recover():
        provider = ScriptedProvider(
            [
                _completed("Recovered."),
                _round(("r1", "read_ledger", {"month": "11"}), ("r2", "read_ledger", {})),
                _completed("One read."),
            ]
        )
        app, tools = _app(store, provider, limit=1)
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        recovered = await store.load_events("compass-child")
        controller = app.fork_controller_access(SUBJECT)
        await _resume(controller)
        continued = await _resume(controller)
        return tools, result, recovered, continued, await store.load_events("compass-child")

    crashed = asyncio.run(crash())
    assert all(tool.calls == [] for tool in crashed.values())
    tools, result, recovered, continued, stored = asyncio.run(recover())
    assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions
    assert IncompleteSessionRecoveryAction.PENDING_APPROVAL not in result.actions
    # Nothing of the crashed round started, so nothing of it counts.
    assert _started(recovered) == set()
    terminals = _by_call(recovered, TERMINALS)
    assert set(terminals) == {"x", "y", "z", "w"}
    # The plan's refusal is recovered as the live one.
    _assert_refused(terminals["w"], 1)
    assert terminals["w"].payload["recovered"] is True
    # The limit leaves one call after recovery, exactly as if the blocked calls never were.
    assert tools["read_ledger"].calls == [{"month": "11"}]
    assert _started(stored) == {"r1"}
    _assert_refused(_by_call(stored, TERMINALS)["r2"], 1)
    assert continued[-1].type is EventType.SESSION_COMPLETED


class MarkShapedDenial(ToolPolicy):
    """A host's own policy whose denial happens to use the runtime's limit keys."""

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name == "wire_funds":
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                reason=f"refused account {request.arguments.get('account')}",
                metadata={"fork_tool_call_limit": 3, "fork_tool_call_limit_not_started": True},
            )
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


class PrivateWire(NeverRun):
    """A tool whose arguments are never published."""

    @property
    def _publish_arguments(self) -> bool:
        return False


def test_a_policy_cannot_take_the_limit_path_without_a_limit() -> None:
    """With no controller, a mark-shaped key in a policy's denial changes nothing."""

    async def scenario():
        provider = ScriptedProvider(
            [_round(("p", "wire_funds", {"account": "ACCT-998877"})), _completed("Refused.")]
        )
        store = InMemorySessionStore()
        wire = PrivateWire("wire_funds", ToolEffect.NONE)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name=HOST_AGENT, model="fake-model", system_prompt="Pay."),
            tools=[wire],
            tool_policy=MarkShapedDenial(),
        )
        await _run_trunk(app)
        return wire, await store.load_events("trunk")

    wire, events = asyncio.run(scenario())
    assert wire.calls == []
    # Production's denial: started, denied by the policy, its private reason withheld.
    assert _started(events) == {"p"}
    blocked = _by_call(events, TERMINALS)["p"]
    assert blocked.payload["denied_by"] == "tool_policy"
    assert "ACCT-998877" not in str(blocked.payload)


def test_a_policy_cannot_forge_the_limit_in_a_limited_fork() -> None:
    """Planning removes the limit's keys from a policy's result before writing its own."""

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("p", "wire_funds", {"account": "ACCT-1"}), ("f", "fetch_rates", {})),
                _completed("One read."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=5, tool_policy=MarkShapedDenial())
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        return tools, await store.load_events("compass-child")

    tools, events = asyncio.run(scenario())
    assert tools["fetch_rates"].calls == [{}]
    blocked = _by_call(events, TERMINALS)["p"]
    # An ordinary policy denial: never started (a limited fork), published as production does.
    assert blocked.payload["denied_by"] == "tool_policy"
    assert "fork_tool_call_limit" not in blocked.payload["metadata"]
    assert "fork_tool_call_limit_not_started" not in blocked.payload["metadata"]
    assert _started(events) == {"f"}


def test_a_woken_round_publishes_the_limit_refusal_as_live() -> None:
    """A fork sleeps mid-round; its wake publishes the planned refusals as live does."""

    from tests.core.test_sleep_until import _Clock

    from cayu.tasks import InMemoryTaskStore
    from cayu.tasks.session_wakes import deliver_session_wake
    from cayu.tools import SleepUntilTool

    async def scenario():
        clock = _Clock()
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(
                    ("s", "sleep_until", {"duration_seconds": 30}),
                    ("c", "wire_funds", {"amount": 1}),
                    ("a", "read_ledger", {"month": "08"}),
                    ("b", "read_ledger", {"month": "09"}),
                ),
                _completed("Woke with one read."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(
            store,
            provider,
            limit=2,
            extra_tools=(SleepUntilTool(),),
            named=("sleep_until",),
            task_store=InMemoryTaskStore(clock=clock),
            clock=clock,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        checkpoint = await store.load_checkpoint("compass-child")
        assert checkpoint is not None
        pending = checkpoint["pending_wake"]["continuation"]
        clock.advance(30)
        await deliver_session_wake(app, session_id="compass-child", wake_id=pending["input_id"])
        return tools, await store.load_events("compass-child")

    tools, events = asyncio.run(scenario())
    assert tools["read_ledger"].calls == [{"month": "08"}]
    assert _started(events) == {"s", "a"}
    terminals = _by_call(events, TERMINALS)
    _assert_refused(terminals["b"], 2)
    assert terminals["c"].payload["denied_by"] == "tool_policy"
    assert "fork_tool_call_limit_not_started" not in terminals["c"].payload["metadata"]


@pytest.mark.parametrize("revoked", ["before_the_plan", "after_the_plan"])
def test_the_plan_decides_between_the_limit_and_the_allowance(revoked: str) -> None:
    """A read the allowance refuses never starts or counts; the plan decides which refusal.

    The allowance is answered at the boundary: from planning on, or only once the
    round's plan is written (the allowance changing between planning and dispatch).
    Planning checks the allowance first; a call the plan refused at the limit keeps
    that refusal, as recovery would give it.
    """

    from cayu.runtime._fork_tool_call_limit import counted_fork_tool_calls

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("a", "read_ledger", {"month": "08"}), ("b", "read_ledger", {})),
                _completed("Nothing read."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        invocation = app._tool_invocation  # type: ignore[attr-defined]
        refused = {"on": revoked == "before_the_plan"}

        async def allowance(session, registered_agent, tool_name):
            return refused["on"] and tool_name == "read_ledger"

        invocation.fork_call_refused = allowance  # ty: ignore[invalid-assignment]
        checkpoint = invocation.admission.checkpoint_tool_round_policy_plan

        async def planned_then_revoked(**kwargs):
            planned = await checkpoint(**kwargs)
            refused["on"] = True
            return planned

        invocation.admission.checkpoint_tool_round_policy_plan = planned_then_revoked
        await _resume(controller)
        events = await store.load_events("compass-child")
        return tools, events, await counted_fork_tool_calls(store, "compass-child")

    tools, events, counted = asyncio.run(scenario())
    assert tools["read_ledger"].calls == []
    assert _started(events) == set()
    assert counted == 0
    terminals = _by_call(events, TERMINALS)
    assert terminals["a"].payload["blocked_by"] == "fork_controller_allowance"
    if revoked == "before_the_plan":
        # Refused by the allowance first, so it takes no room and isn't refused at the limit.
        assert terminals["b"].payload["blocked_by"] == "fork_controller_allowance"
    else:
        # The plan refused it at the limit before the allowance changed: it keeps that.
        _assert_refused(terminals["b"], 1)


def test_a_revoked_forks_wake_keeps_the_plans_limit_refusal() -> None:
    """A limited fork sleeps mid-round; the host takes the read off its allowance.

    The wake is delivered: the read the plan admitted is refused by the allowance
    and the read the plan refused at the limit keeps that refusal. Neither starts.
    """

    from dataclasses import replace

    from tests.core.test_sleep_until import _Clock

    from cayu.tasks import InMemoryTaskStore
    from cayu.tasks.session_wakes import deliver_session_wake
    from cayu.tools import SleepUntilTool

    async def scenario():
        clock = _Clock()
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(
                    ("s", "sleep_until", {"duration_seconds": 30}),
                    ("a", "read_ledger", {"month": "08"}),
                    ("b", "read_ledger", {"month": "09"}),
                ),
                _completed("Stopped."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(
            store,
            provider,
            limit=2,
            extra_tools=(SleepUntilTool(),),
            named=("sleep_until",),
            task_store=InMemoryTaskStore(clock=clock),
            clock=clock,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        checkpoint = await store.load_checkpoint("compass-child")
        assert checkpoint is not None
        wake_id = checkpoint["pending_wake"]["continuation"]["input_id"]
        registry = app._agent_registry  # type: ignore[attr-defined]
        enrolled = registry.fork_controller(CONTROLLER)
        registry._fork_controllers[CONTROLLER] = replace(
            enrolled, excluded_host_tools=("read_ledger",)
        )
        clock.advance(30)
        with suppress(ForkControllerDenied):
            await deliver_session_wake(app, session_id="compass-child", wake_id=wake_id)
        return tools, await store.load_events("compass-child")

    tools, events = asyncio.run(scenario())
    assert tools["read_ledger"].calls == []
    assert _started(events) <= {"s"}
    terminals = _by_call(events, TERMINALS)
    assert terminals["a"].type is EventType.TOOL_CALL_BLOCKED
    assert terminals["a"].payload["blocked_by"] == "fork_controller_allowance"
    _assert_refused(terminals["b"], 2)


def test_an_orphan_closed_by_recovery_does_not_use_up_the_limit() -> None:
    """The gate fails a limited fork after its step; once restored, the orphan is closed.

    The orphaned call never started, so the fork's one real read is still there.
    """

    from dataclasses import replace

    holder: dict[str, Any] = {}

    class RevokingProvider(ScriptedProvider):
        async def stream(self, request):
            if len(self.requests) == 1:
                registry = holder["app"]._agent_registry
                holder["enrolled"] = registry.fork_controller(CONTROLLER)
                registry._fork_controllers[CONTROLLER] = replace(
                    holder["enrolled"], excluded_host_tools=("read_ledger",)
                )
            async for event in super().stream(request):
                yield event

    async def scenario():
        provider = RevokingProvider(
            [
                _completed("closed"),
                _round(("o", "read_ledger", {"month": "08"})),
                _round(("r", "read_ledger", {"month": "09"})),
                _completed("One read."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=1)
        holder["app"] = app
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        with suppress(ForkControllerDenied):
            await _resume(controller)
        failed = await store.load("compass-child")
        app._agent_registry._fork_controllers[CONTROLLER] = holder["enrolled"]  # type: ignore[attr-defined]
        events = await _resume(controller)
        return failed, tools, events, await store.load_events("compass-child")

    failed, tools, events, stored = asyncio.run(scenario())
    assert failed is not None and failed.status is SessionStatus.FAILED
    terminals = _by_call(stored, TERMINALS)
    assert terminals["o"].payload["blocked_by"] == "fork_controller_allowance"
    assert _started(stored) == {"r"}
    assert tools["read_ledger"].calls == [{"month": "09"}]
    assert events[-1].type is EventType.SESSION_COMPLETED


def test_a_dropped_agent_is_refused_before_the_limit_and_nothing_counts() -> None:
    """The host drops the fork's agent once the round's plan is written.

    Every call left in the round is refused for membership, the one the plan
    refused at the limit included: the lineage may run nothing, which comes
    before the limit. None starts, so none counts.
    """

    from dataclasses import replace

    from cayu.runtime._fork_tool_call_limit import counted_fork_tool_calls

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("a", "read_ledger", {"month": "08"}), ("b", "read_ledger", {})),
                _completed("Not reached."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        registry = app._agent_registry  # type: ignore[attr-defined]
        admission = app._tool_invocation.admission  # type: ignore[attr-defined]
        checkpoint = admission.checkpoint_tool_round_policy_plan

        async def planned_then_dropped(**kwargs):
            planned = await checkpoint(**kwargs)
            enrolled = registry.fork_controller(CONTROLLER)
            registry._fork_controllers[CONTROLLER] = replace(enrolled, agents=("someone-else",))
            return planned

        admission.checkpoint_tool_round_policy_plan = planned_then_dropped
        with suppress(ForkControllerDenied):
            await _resume(controller)
        events = await store.load_events("compass-child")
        return tools, events, await counted_fork_tool_calls(store, "compass-child")

    tools, events, counted = asyncio.run(scenario())
    assert tools["read_ledger"].calls == []
    assert _started(events) == set()
    assert counted == 0
    terminals = _by_call(events, TERMINALS)
    for call_id in ("a", "b"):
        assert terminals[call_id].type is EventType.TOOL_CALL_BLOCKED
        assert terminals[call_id].payload["blocked_by"] == "fork_controller_allowance"
        assert terminals[call_id].payload.get("denied_by") is None


def test_calls_that_run_nothing_do_not_use_up_the_limit() -> None:
    from cayu.runtime._fork_tool_call_limit import counted_fork_tool_calls

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("u", "no_such_tool", {})),
                _round(("r", "read_ledger", {"month": "09"})),
                _completed("One real read."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        events = await _resume(controller)
        # A dynamic tool search's start runs no host tool, so it doesn't count either.
        await store.append_event(
            "compass-child",
            Event(
                type=EventType.TOOL_CALL_STARTED,
                session_id="compass-child",
                agent_name=HOST_AGENT,
                tool_name="search_tools",
                payload={"tool_call_id": "q", "tool_round_id": "round-q", "effect": "none"},
            ),
        )
        counted = await counted_fork_tool_calls(
            store, "compass-child", runtime_tools=("search_tools",)
        )
        return tools, events, counted

    tools, events, counted = asyncio.run(scenario())
    assert tools["read_ledger"].calls == [{"month": "09"}]
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert counted == 1


def test_a_required_final_tool_past_the_limit_is_refused_and_the_fork_interrupts() -> None:
    """The final tool is a real tool: past the limit it is refused like any other."""

    from cayu.runtime import RequireFinalTool

    async def scenario():
        provider = ScriptedProvider(
            [
                # The trunk ends its turn through the final tool, as the agent requires.
                _round(("t", "lookup_entry", {"entry": 0})),
                _completed("closed"),
                _round(("a", "read_ledger", {"month": "08"})),
                _round(("f", "lookup_entry", {"entry": 1})),
                _completed("Answer without the final tool."),
                _completed("Still without it."),
                _completed("And again."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(
            store, provider, limit=1, loop_policies=(RequireFinalTool(["lookup_entry"]),)
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        events = await _resume(controller)
        return tools, events, await store.load_events("compass-child")

    tools, events, stored = asyncio.run(scenario())
    assert tools["lookup_entry"].calls == [{"entry": 0}]
    _assert_refused(_by_call(stored, TERMINALS)["f"], 1)
    # No successful final call is possible, so the policy interrupts after its reminders.
    assert events[-1].type is EventType.SESSION_INTERRUPTED


def test_the_limit_is_validated_and_read_from_the_environment() -> None:
    from tests.server.test_fork_controller_environment import _environment

    from cayu.server.fork_controller import (
        FORK_CONTROLLER_ENVIRONMENT_VARIABLES,
        fork_controller_from_environment,
    )

    variable = "CAYU_FORK_CONTROLLER_MAX_TOOL_CALLS_PER_FORK"
    assert variable in FORK_CONTROLLER_ENVIRONMENT_VARIABLES
    unset = fork_controller_from_environment(_environment())
    empty = fork_controller_from_environment(_environment(**{variable: ""}))
    three = fork_controller_from_environment(_environment(**{variable: "3"}))
    assert unset is not None and empty is not None and three is not None
    assert unset.controller.max_tool_calls_per_fork is None
    assert empty.controller.max_tool_calls_per_fork is None
    assert three.controller.max_tool_calls_per_fork == 3
    for bad in ("0", "-1", "2.5", "three", "٣"):
        with pytest.raises(ValueError, match="MAX_TOOL_CALLS_PER_FORK must be a whole number"):
            fork_controller_from_environment(_environment(**{variable: bad}))
    base: dict[str, Any] = {"name": CONTROLLER, "subjects": (SUBJECT,), "agents": (HOST_AGENT,)}
    assert ForkController(**base).max_tool_calls_per_fork is None
    wrong_types: tuple[Any, ...] = (True, 2.0, "2")
    for wrong_type in wrong_types:
        with pytest.raises(TypeError, match="max_tool_calls_per_fork must be a whole number"):
            ForkController(**base, max_tool_calls_per_fork=wrong_type)
    for out_of_range in (0, -3, 2**63):
        with pytest.raises(ValueError, match="max_tool_calls_per_fork must be a whole number"):
            ForkController(**base, max_tool_calls_per_fork=out_of_range)


# A fork that has run one read, then sleeps mid-round with more reads planned; the host
# changes its enrollment while it sleeps, and the wake continues the round.


def _wake_after(
    change,
    *,
    limit: int | None,
    reads: tuple[str, ...] = ("b",),
    others: tuple[tuple[str, str, dict[str, Any]], ...] = (),
    named: tuple[str, ...] = (),
    policy: ToolPolicy | None = None,
    hooks: Hooks | None = None,
) -> tuple[dict[str, HostTool], list[Event]]:
    from dataclasses import replace

    from tests.core.test_sleep_until import _Clock

    from cayu.tasks import InMemoryTaskStore
    from cayu.tasks.session_wakes import deliver_session_wake
    from cayu.tools import SleepUntilTool

    async def scenario():
        clock = _Clock()
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("a", "read_ledger", {"month": "07"})),
                _round(
                    ("s", "sleep_until", {"duration_seconds": 30}),
                    *((call_id, "read_ledger", {"month": call_id}) for call_id in reads),
                    *others,
                ),
                _completed("Answered."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(
            store,
            provider,
            limit=limit,
            extra_tools=(SleepUntilTool(),),
            named=("sleep_until", *named),
            task_store=InMemoryTaskStore(clock=clock),
            clock=clock,
            tool_policy=policy,
            hooks=hooks,
        )
        await _run_trunk(app)
        if hooks is not None:
            hooks.seen.clear()
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        checkpoint = await store.load_checkpoint("compass-child")
        assert checkpoint is not None
        wake_id = checkpoint["pending_wake"]["continuation"]["input_id"]
        registry = app._agent_registry  # type: ignore[attr-defined]
        enrolled = registry.fork_controller(CONTROLLER)
        changed = change(enrolled, replace)
        if changed is None:
            del registry._fork_controllers[CONTROLLER]
        else:
            registry._fork_controllers[CONTROLLER] = changed
        clock.advance(30)
        with suppress(ForkControllerDenied):
            await deliver_session_wake(app, session_id="compass-child", wake_id=wake_id)
        return tools, await store.load_events("compass-child")

    return asyncio.run(scenario())


def _reads(tools: dict[str, HostTool]) -> list[str]:
    return [call["month"] for call in tools["read_ledger"].calls]


def test_a_wake_after_the_limit_is_lowered_refuses_the_overflow() -> None:
    """One read ran; a sleep and a read were planned under a limit of 3; lowered to 1."""

    hooks = Hooks()
    tools, events = _wake_after(
        lambda enrolled, replace: replace(enrolled, max_tool_calls_per_fork=1),
        limit=3,
        hooks=hooks,
    )
    assert _reads(tools) == ["07"]
    assert "b" not in _started(events)
    _assert_refused(_by_call(events, TERMINALS)["b"], 1)
    # Hooks as for any limit refusal: after-tool sees it, before-tool doesn't.
    assert ("after", "b") in hooks.seen and ("before", "b") not in hooks.seen


def test_a_wake_after_the_limit_is_lowered_to_what_ran_refuses_every_read() -> None:
    tools, events = _wake_after(
        lambda enrolled, replace: replace(enrolled, max_tool_calls_per_fork=2),
        limit=5,
        reads=("b", "c"),
    )
    # The read that ran and the sleep use both; neither planned read runs.
    assert _reads(tools) == ["07"]
    terminals = _by_call(events, TERMINALS)
    for call_id in ("b", "c"):
        _assert_refused(terminals[call_id], 2)
    assert _started(events) == {"a", "s"}


def test_a_wake_after_the_limit_is_lowered_between_runs_the_earliest() -> None:
    tools, events = _wake_after(
        lambda enrolled, replace: replace(enrolled, max_tool_calls_per_fork=3),
        limit=4,
        reads=("b", "c"),
    )
    assert _reads(tools) == ["07", "b"]
    _assert_refused(_by_call(events, TERMINALS)["c"], 3)
    assert _started(events) == {"a", "s", "b"}


def test_a_wake_after_the_limit_is_raised_reopens_no_refusal() -> None:
    tools, events = _wake_after(
        lambda enrolled, replace: replace(enrolled, max_tool_calls_per_fork=9),
        limit=2,
        reads=("b", "c"),
    )
    # Planned under 2: the sleep took the last room, so both reads were refused.
    assert _reads(tools) == ["07"]
    terminals = _by_call(events, TERMINALS)
    for call_id in ("b", "c"):
        _assert_refused(terminals[call_id], 2)


def test_a_wake_after_the_limit_is_removed_keeps_the_refusal() -> None:
    tools, events = _wake_after(
        lambda enrolled, replace: replace(enrolled, max_tool_calls_per_fork=None),
        limit=2,
    )
    assert _reads(tools) == ["07"]
    _assert_refused(_by_call(events, TERMINALS)["b"], 2)
    assert "b" not in _started(events)


@pytest.mark.parametrize("revoked", ["unenrolled", "model_runs_off"])
def test_a_wake_in_a_lineage_that_may_run_nothing_refuses_for_the_lineage(revoked: str) -> None:
    """The lineage before the limit: an admitted read and a refused one alike."""

    hooks = Hooks()
    tools, events = _wake_after(
        (lambda enrolled, replace: None)
        if revoked == "unenrolled"
        else (
            lambda enrolled, replace: replace(
                enrolled, allow_model_runs=False, fork_budget_limit=None
            )
        ),
        limit=3,
        reads=("b", "c"),
        hooks=hooks,
    )
    assert _reads(tools) == ["07"]
    terminals = _by_call(events, TERMINALS)
    for call_id in ("b", "c"):
        assert terminals[call_id].type is EventType.TOOL_CALL_BLOCKED
        assert terminals[call_id].payload["blocked_by"] == "fork_controller_allowance"
        assert ("after", call_id) not in hooks.seen
    assert not {"b", "c"} & _started(events)


def test_a_wake_never_takes_a_policys_mark_for_the_limit() -> None:
    """Planned with no limit under a policy whose denial carries the limit's keys.

    The host sets a limit while the fork sleeps. The denial is the policy's own,
    published as production publishes it, never as a refusal at the limit.
    """

    tools, events = _wake_after(
        lambda enrolled, replace: replace(enrolled, max_tool_calls_per_fork=5),
        limit=None,
        reads=(),
        others=(("w", "wire_funds", {"account": "ACCT-998877"}),),
        named=("read_ledger",),
        policy=MarkShapedDenial(),
    )
    assert tools["wire_funds"].calls == []
    denied = _by_call(events, TERMINALS)["w"]
    assert denied.type is EventType.TOOL_CALL_BLOCKED
    assert denied.payload["denied_by"] == "tool_policy"
    assert "fork_tool_call_limit" not in denied.payload["metadata"]
    assert "fork_tool_call_limit_not_started" not in denied.payload["metadata"]
    assert LIMIT_TEXT not in denied.payload["result"]["content"]


def test_a_policys_denial_from_before_a_limit_does_not_count() -> None:
    """In a fork without a limit a denial starts; once a limit is set it still doesn't count."""

    from dataclasses import replace

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("d", "wire_funds", {"amount": 1})),
                _round(("r", "read_ledger", {"month": "09"})),
                _completed("One read."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=None)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        registry = app._agent_registry  # type: ignore[attr-defined]
        original = app._tool_round_executor.policy_plan  # type: ignore[attr-defined]
        rounds = {"n": 0}

        async def plan_then_limit(**kwargs):
            rounds["n"] += 1
            if rounds["n"] == 2:
                enrolled = registry.fork_controller(CONTROLLER)
                registry._fork_controllers[CONTROLLER] = replace(
                    enrolled, max_tool_calls_per_fork=1
                )
            return await original(**kwargs)

        app._tool_round_executor.policy_plan = plan_then_limit  # type: ignore[attr-defined]
        await _resume(controller)
        return tools, await store.load_events("compass-child")

    tools, events = asyncio.run(scenario())
    # The denial ran nothing; it started, as denials do without a limit, and isn't counted.
    assert "d" in _started(events)
    assert _by_call(events, TERMINALS)["d"].payload["denied_by"] == "tool_policy"
    assert tools["read_ledger"].calls == [{"month": "09"}]


def test_recovery_keeps_a_limit_refusal_after_the_limit_is_removed(tmp_path: Path) -> None:
    """Refused at the limit, crash before it was published, host removes the limit."""

    store = SQLiteSessionStore(tmp_path / "sessions.db")

    async def crash():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("a", "fetch_rates", {"day": 1})),
                _round(("b", "fetch_rates", {"day": 2})),
            ]
        )
        app, _tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        _lose_process_at_call(app, "b", started=False)
        with pytest.raises(ProcessLoss):
            await _resume(controller)

    async def recover():
        provider = ScriptedProvider([_completed("Recovered.")])
        app, tools = _app(store, provider, limit=None)
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="compass-child", inactive_for_seconds=0)
        )
        return tools, result, await store.load_events("compass-child")

    asyncio.run(crash())
    tools, result, events = asyncio.run(recover())
    assert tools["fetch_rates"].calls == []
    assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions
    refused = _by_call(events, TERMINALS)["b"]
    _assert_refused(refused, 1)
    assert refused.payload["recovered"] is True


def test_a_reused_call_id_in_a_woken_round_is_rechecked() -> None:
    """A model may reuse a call id in a later round: the recheck keys starts by round."""

    tools, events = _wake_after(
        lambda enrolled, replace: replace(enrolled, max_tool_calls_per_fork=2),
        limit=3,
        reads=("a",),
    )
    # Round one's "a" ran; the sleep takes the last room, so round two's "a" is refused.
    assert _reads(tools) == ["07"]
    refused = [
        event
        for event in events
        if event.type is EventType.TOOL_CALL_BLOCKED and event.payload["tool_call_id"] == "a"
    ]
    assert len(refused) == 1
    _assert_refused(refused[0], 2)


def _check_every_case(cases) -> None:
    """Run each named case and report every failing one, by name, at the end.

    These cases are folded into one test only because the repository's allowance
    of untimed tests is nearly used up; each becomes a parametrized case when the
    timings are refreshed.
    """

    failures: list[str] = []
    for name, check in cases:
        try:
            check()
        except AssertionError as exc:
            failures.append(f"{name}: {exc}")
    assert not failures, "\n".join(failures)


# Every way a blocked terminal can come to sit under the key of a real start. The
# start may have had a dispatch under it, so none of them takes the start back.
_BLOCKED_AFTER_A_START = {
    # A recovery replay of the started call, blocked by a before-tool hook.
    "replay_blocked_by_a_hook": {"blocked_by": "before_tool_call_hook"},
    # A replay refused when policy is asked again before the retry.
    "replay_refused_on_reauthorization": {
        "denied_by": "tool_policy",
        "blocked_by": "tool_policy_reauthorization",
        "decision": "deny",
    },
    # A fork refusal recovery publishes for a call that had started.
    "fork_refusal_for_a_started_call": {"blocked_by": "fork_controller_allowance"},
    # A command tool's own refusal, recorded after its dispatch, before any command.
    "command_policy_denial": {"denied_by": "command_policy", "decision": "deny"},
    # Invalid arguments take the policy-denial branch, but a call with invalid
    # arguments never starts: beside a start, this can only be a retry's.
    "replay_with_invalid_arguments": {
        "denied_by": "tool_policy",
        "decision": "deny",
        "metadata": {"reason": "invalid_arguments"},
    },
}


def test_a_blocked_terminal_never_takes_back_a_start() -> None:
    """With a limit of 1, a read runs; a blocked terminal then lands under its key.

    For every way that can happen, the read stays counted, so the fork's next read
    is refused at the limit.
    """

    async def scenario(way: str):
        provider = ScriptedProvider(
            [
                _completed("closed"),
                _round(("x", "read_ledger", {"month": "08"})),
                _completed("One read."),
                _round(("y", "read_ledger", {"month": "09"})),
                _completed("Answered."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(store, provider, limit=1)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        await _resume(controller)
        events = await store.load_events("compass-child")
        [start] = [
            event
            for event in events
            if event.type is EventType.TOOL_CALL_STARTED and event.payload["tool_call_id"] == "x"
        ]
        await store.append_event(
            "compass-child",
            Event(
                type=EventType.TOOL_CALL_BLOCKED,
                session_id="compass-child",
                agent_name=HOST_AGENT,
                tool_name="read_ledger",
                payload={
                    "tool_call_id": "x",
                    "tool_round_id": start.payload["tool_round_id"],
                    **_BLOCKED_AFTER_A_START[way],
                },
            ),
        )
        await _resume(controller)
        return tools, await store.load_events("compass-child")

    def case(way: str):
        def check() -> None:
            tools, events = asyncio.run(scenario(way))
            assert tools["read_ledger"].calls == [{"month": "08"}], "the next read ran"
            _assert_refused(_by_call(events, TERMINALS)["y"], 1)

        return way, check

    _check_every_case([case(way) for way in sorted(_BLOCKED_AFTER_A_START)])


def _approval_scenario(
    *, limit_after: int | None, decision: str, prior_read: bool = False
) -> tuple[dict[str, HostTool], list[Event]]:
    """A host session under a limited fork pauses for a person on two gated calls.

    The round plans fetch_rates and lookup_entry (both gated) and an allowed read
    under a limit of 3, after one read in an earlier step when ``prior_read``; the
    host changes the limit while the session waits; then a person decides. One
    approval releases both gated calls. Such a session inherits the fork's limit
    and, unlike the controller's own fork, can be approved by a person.
    """

    from dataclasses import replace

    from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
    from cayu.tools.policy import AlwaysRequireApprovalToolPolicy

    async def scenario():
        provider = ScriptedProvider(
            [
                _completed("closed"),
                *([_round(("p", "read_ledger", {"month": "08"}))] if prior_read else []),
                _round(
                    ("g1", "fetch_rates", {"day": 1}),
                    ("g2", "lookup_entry", {"entry": 1}),
                    ("r", "read_ledger", {"month": "09"}),
                ),
                _completed("Done."),
            ]
        )
        store = InMemorySessionStore()
        app, tools = _app(
            store,
            provider,
            limit=3,
            tool_policy=AlwaysRequireApprovalToolPolicy(
                tools=frozenset({"fetch_rates", "lookup_entry"})
            ),
        )
        await _run_trunk(app)
        await _drain(app.fork_controller_access(SUBJECT).fork(_fork()))
        events = await _drain(
            app.run(
                RunRequest(
                    agent_name=HOST_AGENT,
                    session_id="under-the-fork",
                    parent_session_id="compass-child",
                    messages=[Message.text("user", "Read and fetch.")],
                )
            )
        )
        paused = next(e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        registry = app._agent_registry  # type: ignore[attr-defined]
        enrolled = registry.fork_controller(CONTROLLER)
        registry._fork_controllers[CONTROLLER] = replace(
            enrolled, max_tool_calls_per_fork=limit_after
        )
        await _drain(
            app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id="under-the-fork",
                    approval_id=paused.payload["approval_id"],
                    tool_round_id=paused.payload["tool_round_id"],
                    tool_call_id=paused.payload["tool_call_id"],
                    decision=ToolApprovalDecision(decision),
                )
            )
        )
        return tools, await store.load_events("under-the-fork")

    return asyncio.run(scenario())


def test_an_approval_continuation_allocates_every_call_it_releases() -> None:
    """Every call an approval releases takes room in the model's order, the approved one too.

    Through a host session under the fork, which inherits the limit and can be approved.
    """

    def lowered() -> None:
        # The approved call and the other gated call take the room; the read is past it.
        tools, events = _approval_scenario(limit_after=2, decision="approve")
        assert tools["fetch_rates"].calls == [{"day": 1}]
        assert tools["lookup_entry"].calls == [{"entry": 1}]
        assert tools["read_ledger"].calls == []
        _assert_refused(_by_call(events, TERMINALS)["r"], 2)
        assert "r" not in _started(events)

    def lowered_to_what_ran() -> None:
        # The approved call is refused like the rest, with no approval event and no
        # start. The read was refused when the round was planned, under the limit
        # then: a refusal keeps the limit it quoted.
        tools, events = _approval_scenario(limit_after=1, decision="approve", prior_read=True)
        assert tools["read_ledger"].calls == [{"month": "08"}]
        assert tools["fetch_rates"].calls == [] and tools["lookup_entry"].calls == []
        terminals = _by_call(events, TERMINALS)
        for call_id in ("g1", "g2"):
            _assert_refused(terminals[call_id], 1)
        _assert_refused(terminals["r"], 3)
        assert not {"g1", "g2", "r"} & _started(events)
        assert not any(
            event.type is EventType.TOOL_CALL_APPROVED and event.payload.get("tool_call_id") == "g1"
            for event in events
        )

    def room_for_one() -> None:
        # Only the approved call runs.
        tools, events = _approval_scenario(limit_after=2, decision="approve", prior_read=True)
        assert tools["fetch_rates"].calls == [{"day": 1}]
        assert tools["lookup_entry"].calls == []
        _assert_refused(_by_call(events, TERMINALS)["g2"], 2)

    def kept(limit_after: int | None):
        def check() -> None:
            # Every released call runs.
            tools, _events = _approval_scenario(limit_after=limit_after, decision="approve")
            assert tools["fetch_rates"].calls == [{"day": 1}]
            assert tools["lookup_entry"].calls == [{"entry": 1}]
            assert tools["read_ledger"].calls == [{"month": "09"}]

        return check

    def denied() -> None:
        # The whole round is closed, as without a limit; nothing runs or counts.
        tools, events = _approval_scenario(limit_after=1, decision="deny")
        assert not (tools["fetch_rates"].calls or tools["lookup_entry"].calls)
        assert tools["read_ledger"].calls == []
        assert not {"g1", "g2", "r"} & _started(events)

    _check_every_case(
        [
            ("lowered", lowered),
            ("lowered_to_what_ran", lowered_to_what_ran),
            ("room_for_one", room_for_one),
            ("unchanged", kept(3)),
            ("raised", kept(9)),
            ("removed", kept(None)),
            ("denied", denied),
        ]
    )
