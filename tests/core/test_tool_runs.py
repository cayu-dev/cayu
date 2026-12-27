"""A tool runs a tool it declares in another workspace, through ``ToolContext.tools``.

``test_what_a_direct_call_refuses_a_wrapper_refuses_too`` walks the table of checks in
``docs/runtime-contracts.md``: each row is asked once by the model and once through a wrapper.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.artifacts.local import LocalArtifactStore
from cayu.configuration import CayuConfig, ToolExecutionConfig
from cayu.deadlines import ExecutionDeadline
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.events import Event
from cayu.fork_controllers import ForkControllerDenied
from cayu.observability.hooks import (
    AfterToolCallDecision,
    BeforeToolCallDecision,
    RuntimeHook,
)
from cayu.providers import ModelStreamEvent
from cayu.runners.base import ExecCommand, Runner
from cayu.runners.local import LocalRunner
from cayu.runtime._invocation_secrets import InnerSecretTracker, InvocationSecretTracker
from cayu.runtime._runtime_records import RegisteredTool, ToolCallRequest
from cayu.runtime._tool_invocation import place_fields, places
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import tool_failure_owner
from cayu.tools import (
    AlwaysRequireApprovalToolPolicy,
    ApplyPatchTool,
    DeleteFileTool,
    EditFileTool,
    ExecCommandTool,
    GitChangesTool,
    ListFilesTool,
    NamedCheck,
    ProcessCommandPolicy,
    ReadFileTool,
    RunCheckTool,
    SearchTextTool,
    StaticToolPolicy,
    TaintAwareToolPolicy,
    Tool,
    ToolCapabilityCeiling,
    ToolContext,
    ToolEffect,
    ToolPlace,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
    ToolResult,
    ToolSpec,
    WriteFileTool,
)
from cayu.tools._terminal_bounds import tool_result_payload_bytes
from cayu.tools.base import (
    _register_runtime_tool_invocation_authority,
    _runtime_tool_invocation_authority,
    _RuntimeToolInvocationAuthority,
)
from cayu.tools.commands import (
    CommandPolicy,
    CommandPolicyDecision,
    CommandPolicyResult,
    CommandRequest,
)
from cayu.tools.tool_runs import ToolPlaceUnsettledError
from cayu.vaults.base import ResolvedSecret, SecretRef
from cayu.vaults.redaction import SecretRedactor
from cayu.vaults.static import StaticVault
from cayu.workspaces.local import LocalWorkspace
from cayu.workspaces.runner import RunnerWorkspace

COMMAND = {"shell": "echo ran > out.txt"}
# One process and no children, so its end is what the runner waits for.
SLOW = {"shell": "touch started; exec sleep 60"}


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:tool-runs:{name}", behavior_version="1", implementation_version="1"
    )


class Wrap(Tool):
    """The outer tool: runs ``body``, with a place of its own and one on the session's folder."""

    spec = ToolSpec(
        name="candidate",
        input_schema={"type": "object"},
        effect=ToolEffect.EXTERNAL,
        parallel_safe=False,
        execution_profile_identity=_identity("wrap"),
    )

    def __init__(
        self,
        body: Callable[..., Awaitable[ToolResult]],
        runs_tools: Any,
        effect: ToolEffect | None = None,
    ) -> None:
        super().__init__(
            type(self).spec if effect is None else self.spec.model_copy(update={"effect": effect})
        )
        self.body = body
        self.runs_tools = runs_tools
        self.place: Any = None
        self.home: Any = None
        self.seen: list[Any] = []

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return await self.body(self, ctx)


class Probe(Tool):
    """An inner tool whose body is a function; ``contexts`` holds one entry per start."""

    runs_in_place = True

    def __init__(
        self,
        run: Callable[[ToolContext, dict[str, Any]], Awaitable[ToolResult]] | None = None,
        *,
        name: str = "probe",
        effect: ToolEffect = ToolEffect.IDEMPOTENT,
        **spec: Any,
    ) -> None:
        super().__init__(
            ToolSpec(
                name=name,
                input_schema={"type": "object"},
                effect=effect,
                execution_profile_identity=_identity(name),
                **({"parallel_safe": False} | spec),
            )
        )
        self._body = run
        self.contexts: list[ToolContext] = []

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.contexts.append(ctx)
        return ToolResult(content="probed") if self._body is None else await self._body(ctx, args)


class Decide(ToolPolicy):
    """A policy that is a function; it keeps every request."""

    execution_profile_identity = _identity("decide")

    def __init__(self, decide: Callable[[ToolPolicyRequest], Any]) -> None:
        self.decide = decide
        self.requests: list[ToolPolicyRequest] = []

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        self.requests.append(request)
        decision = self.decide(request)
        return ToolPolicyResult(
            decision=await decision if asyncio.iscoroutine(decision) else decision
        )


class Hook(RuntimeHook):
    """A before_tool_call hook that answers for one tool."""

    execution_profile_identity = _identity("hook")

    def __init__(self, tool: str, answer: Any) -> None:
        self.tool = tool
        self.answer = answer
        self.seen: list[str] = []

    async def before_tool_call(self, context: Any) -> BeforeToolCallDecision | None:
        self.seen.append(context.tool_name)
        if context.tool_name != self.tool:
            return None
        return await self.answer() if callable(self.answer) else self.answer


class DenyCommands(CommandPolicy):
    async def evaluate(self, ctx: ToolContext, request: CommandRequest) -> CommandPolicyResult:
        return CommandPolicyResult(decision=CommandPolicyDecision.DENY, reason="No commands.")


class Outcome:
    def __init__(self, root: Path, events: list[Event]) -> None:
        self.root = root
        self.events = events

    def terminal(self, tool: str = "candidate") -> Event:
        ends = {
            EventType.TOOL_CALL_COMPLETED,
            EventType.TOOL_CALL_FAILED,
            EventType.TOOL_CALL_BLOCKED,
        }
        [event] = [e for e in self.events if e.tool_name == tool and e.type in ends]
        return event

    def ran(self) -> bool:
        return any((self.root / name / "out.txt").exists() for name in ("home", "place"))


async def _drive(
    root: Path,
    rounds: list[tuple[str, dict[str, Any]]],
    tools: list[Tool],
    *,
    run: dict[str, Any] | None = None,
    config: CayuConfig | None = None,
    access: Any = None,
    vault: Any = None,
    ends_with: tuple[type[BaseException], ...] = (),
    **agent: Any,
) -> Outcome:
    """Run one agent whose model makes each call of ``rounds`` in a round of its own."""

    for name in ("home", "place"):
        (root / name).mkdir(parents=True)
        (root / name / "a.txt").write_text(f"in {name}")
    home = Environment(
        EnvironmentSpec(name="local"),
        workspace=LocalWorkspace(root / "home"),
        runner=LocalRunner(root / "home"),
        artifact_store=LocalArtifactStore(root / "artifacts"),
        vault=vault,
    )
    for tool in tools:
        if isinstance(tool, Wrap):
            tool.place = ToolPlace(
                "copy", LocalWorkspace(root / "place"), LocalRunner(root / "place")
            )
            tool.home = ToolPlace("home", home.workspace, home.runner)
    turns = [
        [
            ModelStreamEvent.tool_call(id=f"c{number}", name=name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        for number, (name, arguments) in enumerate(rounds)
    ]
    turns.append([ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()])
    app = CayuApp(enable_logging=False, config=config, resource_access_policy=access)
    app.register_provider(ScriptedModelProvider(turns), default=True)
    app.register_environment(home, default=True)
    app.register_agent(AgentSpec(name="a", model="scripted-model"), tools=tools, **agent)
    request = RunRequest(
        agent_name="a", session_id="s", messages=[Message.text("user", "go")], **(run or {})
    )
    entry = app if access is None else await app.access("alice")
    with contextlib.suppress(*ends_with):
        async for _ in entry.run(request):
            pass
    return Outcome(root, await app.session_store.load_events("s"))


def _wrapped(root: Path, body: Any, *inner: Tool, **options: Any) -> tuple[Wrap, Outcome]:
    # As strong as its inner tools: an external call that fails has no terminal event, because
    # its outcome is unknown.
    effect = (
        max((tool.spec.effect for tool in inner), key=list(ToolEffect).index) if inner else None
    )
    wrap = Wrap(body, inner or (ReadFileTool(), ExecCommandTool()), effect)
    return wrap, asyncio.run(_drive(root, [("candidate", {})], [wrap], **options))


async def _run_command(wrap: Wrap, ctx: ToolContext) -> ToolResult:
    return await ctx.tools.run("exec_command", COMMAND, at=wrap.place)


async def _probe(wrap: Wrap, ctx: ToolContext) -> ToolResult:
    return await ctx.tools.run("probe", {}, at=wrap.place)


# -- What a run does -------------------------------------------------------------------


def test_declared_tools_work_in_the_place_and_leave_a_record(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        read = await ctx.tools.run("read_file", {"path": "a.txt"}, at=wrap.place, key="read")
        wrap.seen += [read, await _run_command(wrap, ctx)]
        return ToolResult(content="ok")

    wrap, outcome = _wrapped(tmp_path, body)
    assert "in place" in wrap.seen[0].content
    assert not wrap.seen[1].is_error
    assert (tmp_path / "place/out.txt").exists() and not (tmp_path / "home/out.txt").exists()
    terminal = outcome.terminal()
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    workspace_id = wrap.place.workspace.id
    assert terminal.payload["places"] == [
        {"place": "copy", "workspace_id": workspace_id, "tool": tool, "runs": 1, "refused": 0}
        for tool in ("read_file", "exec_command")
    ]
    # One call in the session: the inner runs are not calls of their own.
    started = [e.tool_name for e in outcome.events if e.type is EventType.TOOL_CALL_STARTED]
    assert started == ["candidate"]
    [command] = [e for e in outcome.events if e.type is EventType.RUNNER_EXEC_COMPLETED]
    assert command.payload["place"] == {
        "name": "copy",
        "workspace_id": workspace_id,
        "tool": "exec_command",
    }


def test_the_tools_cayu_ships_work_in_a_place(tmp_path: Path) -> None:
    check = NamedCheck(
        name="list",
        description="List the files.",
        command=ExecCommand.process("ls"),
        execution_profile_identity=_identity("list-check"),
    )
    policy = ProcessCommandPolicy(
        allowed_executables=("ls",), allowed_cwds=(str(tmp_path / "place"),)
    )
    checks = RunCheckTool(checks=[check], command_policy=policy)
    created = {"type": "create", "path": "c.txt", "content": "three"}
    edits = [{"old_text": "one", "new_text": "two"}]
    # What each run gets, with the revision of the file the run before it named.
    calls: list[tuple[Tool, dict[str, Any], str]] = [
        (WriteFileTool(), {"path": "b.txt", "content": "one", "mode": "create"}, ""),
        (EditFileTool(), {"path": "b.txt", "edits": edits}, ""),
        (ApplyPatchTool(), {"operations": [created]}, "c.txt"),
        (ListFilesTool(), {}, "b.txt"),
        (SearchTextTool(), {"pattern": "two"}, "b.txt"),
        (DeleteFileTool(), {"path": "a.txt"}, ""),
        (checks, {"check": "list"}, ""),
    ]
    tools = [ReadFileTool(), *(tool for tool, _, _ in calls)]

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        for tool, arguments, _ in calls:
            if tool.name in {"edit_file", "delete_file"}:
                path = {"path": arguments["path"]}
                read = await ctx.tools.run("read_file", path, at=wrap.place, key=f"r {tool.name}")
                arguments = {**arguments, "expected_revision": read.structured["revision"]}
            run = ctx.tools.run(tool.name, arguments, at=wrap.place, key=tool.name)
            wrap.seen.append(await run)
        return ToolResult(content="ok")

    wrap = Wrap(body, tuple(tools))
    # The outer tool asks for what its inner tools need, so the agent is refused without it.
    needs = {need.name: need for tool in tools for need in tool.spec.execution_requirements}
    ordered = tuple(needs[name] for name in sorted(needs))
    wrap.spec = wrap.spec.model_copy(update={"execution_requirements": ordered})
    outcome = asyncio.run(_drive(tmp_path, [("candidate", {})], [wrap]))
    assert outcome.terminal().type is EventType.TOOL_CALL_COMPLETED
    for result, (tool, _, expected) in zip(wrap.seen, calls, strict=True):
        assert not result.is_error and expected in str(result), (tool.name, result)
    place = {path.name: path.read_text() for path in (tmp_path / "place").iterdir()}
    assert place == {"b.txt": "two", "c.txt": "three"}
    home = {path.name: path.read_text() for path in (tmp_path / "home").iterdir()}
    assert home == {"a.txt": "in home"}


def test_only_declared_tools_run_and_each_key_once(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        with pytest.raises(PermissionError, match="runs_tools"):
            await ctx.tools.run("write_file", {}, at=wrap.place)
        with pytest.raises(TypeError, match="ToolPlace"):
            await ctx.tools.run("probe", {}, at="copy")
        await _probe(wrap, ctx)
        with pytest.raises(ValueError, match="another key"):
            await _probe(wrap, ctx)
        wrap.seen.append(ctx.tools.tool_names)
        return ToolResult(content="ok")

    probe = Probe()
    wrap, outcome = _wrapped(tmp_path, body, probe)
    assert outcome.terminal().type is EventType.TOOL_CALL_COMPLETED
    assert wrap.seen == [frozenset({"probe"})]
    [inner] = probe.contexts
    assert inner.tools is None  # Only one level.


def test_a_tool_that_declares_nothing_gets_no_handle(tmp_path: Path) -> None:
    probe = Probe()
    asyncio.run(_drive(tmp_path, [("probe", {})], [probe]))
    assert probe.contexts[0].tools is None


class Unnamed(LocalRunner):
    """An application's runner that does not say what it works on."""

    _work_areas = Runner._work_areas


@pytest.mark.parametrize(
    "shared",
    ["workspace", "handle", "runner", "folder", "inside", "runner_folder", "through", "unknown"],
)
def test_a_changing_tool_never_reaches_the_sessions_own_workspace(
    tmp_path: Path, shared: str
) -> None:
    probe = Probe(workspace_mutation=True)
    reader = Probe(name="reader", effect=ToolEffect.NONE)
    home = tmp_path / "home"

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        (home / "sub").mkdir()
        place = {
            "workspace": lambda: ToolPlace("p", wrap.home.workspace),
            # The session's runner, named beside another folder.
            "runner": lambda: ToolPlace("p", wrap.place.workspace, wrap.home.runner),
            "folder": lambda: ToolPlace("p", LocalWorkspace(home)),
            "inside": lambda: ToolPlace("p", LocalWorkspace(home / "sub")),
            "runner_folder": lambda: ToolPlace("p", runner=LocalRunner(home)),
            # What the outer tool was given, and a workspace over the session's runner.
            "handle": lambda: ToolPlace("p", ctx.workspace),
            "through": lambda: ToolPlace("p", RunnerWorkspace(wrap.home.runner)),
            "unknown": lambda: ToolPlace("p", runner=Unnamed(tmp_path / "place")),
        }[shared]()
        message = "can't tell.*define its resource_key" if shared == "unknown" else "session's own"
        with pytest.raises(PermissionError, match=message):
            await ctx.tools.run("probe", {}, at=place)
        return await ctx.tools.run("reader", {}, at=place)

    class Changing(Wrap):
        # The outer tool may change the session's workspace itself; its inner tools may not.
        spec = Wrap.spec.model_copy(update={"workspace_mutation": True})

    wrap = Changing(body, (probe, reader))
    outcome = asyncio.run(_drive(tmp_path, [("candidate", {})], [wrap]))
    assert outcome.terminal().type is EventType.TOOL_CALL_COMPLETED
    assert probe.contexts == [] and len(reader.contexts) == 1


# -- The table of checks ---------------------------------------------------------------


def _hook(decision: BeforeToolCallDecision) -> dict[str, Any]:
    return {"runtime_hooks": [Hook("exec_command", decision)]}


def _changed_then_denied() -> dict[str, Any]:
    changed = BeforeToolCallDecision(
        action="proceed_modified", modified_arguments={"shell": "echo changed > out.txt"}
    )

    def decide(request: ToolPolicyRequest) -> ToolPolicyDecision:
        denied = "changed" in str(request.arguments.get("shell"))
        return ToolPolicyDecision.DENY if denied else ToolPolicyDecision.ALLOW

    return {**_hook(changed), "tool_policy": Decide(decide)}


def _taint() -> dict[str, Any]:
    return {
        "tool_policy": TaintAwareToolPolicy(
            taint_sources={"read_file": ["outside"]},
            protected_tools={"exec_command": ["outside"]},
            decision=ToolPolicyDecision.DENY,
        )
    }


class AsksItself(ExecCommandTool):
    execution_profile_identity = _identity("asks-itself")
    approval_reason = "Commands need a person."


# What each check of a direct call refuses: the agent's options, and what differs in the call.
ROWS: dict[str, dict[str, Any]] = {
    "proposal_only": {"proposal": True},
    "not_in_this_request": {"exposed": False},
    "arguments_do_not_fit": {
        "tool": WriteFileTool,
        "arguments": {"path": "out.txt", "content": "ran", "mode": 3},
    },
    "taint_of_an_earlier_tool": {"agent": _taint, "before": ("read_file", {"path": "a.txt"})},
    "policy_denies": {"agent": lambda: {"tool_policy": StaticToolPolicy(deny=["exec_command"])}},
    "policy_asks_a_person": {
        "agent": lambda: {"tool_policy": AlwaysRequireApprovalToolPolicy(tools={"exec_command"})}
    },
    "tool_asks_a_person": {"tool": AsksItself},
    "hook_blocks": {
        "agent": lambda: _hook(BeforeToolCallDecision(action="block", block_reason="Not today."))
    },
    "hook_changes_the_arguments": {"agent": _changed_then_denied},
    "command_policy_denies": {"tool": lambda: ExecCommandTool(policy=DenyCommands())},
}


@pytest.mark.parametrize("through", [False, True], ids=["direct", "through"])
@pytest.mark.parametrize("row", ROWS)
def test_what_a_direct_call_refuses_a_wrapper_refuses_too(
    tmp_path: Path, row: str, through: bool
) -> None:
    setup = ROWS[row]
    make = setup.get("tool", ExecCommandTool)
    name = make().name
    arguments = setup.get("arguments", COMMAND)
    before = setup.get("before")
    options = setup.get("agent", dict)()
    tools: list[Tool] = [ReadFileTool()]
    if "proposal" in setup:
        options["proposal_tools"] = [make()]
    else:
        tools.append(make())
    if "exposed" in setup:
        ceiling = ToolCapabilityCeiling(tool_names=("candidate", "read_file"))
        options["run"] = {"tool_capability_ceiling": ceiling}

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        if before is not None:
            await ctx.tools.run(before[0], before[1], at=wrap.place, key="before")
        wrap.seen.append(await ctx.tools.run(name, arguments, at=wrap.place))
        return ToolResult(content="went on")

    wrap = Wrap(body, (make(), ReadFileTool()))
    if through:
        rounds = [("candidate", {})]
    else:
        rounds = [*([] if before is None else [before]), (name, arguments)]
    outcome = asyncio.run(_drive(tmp_path, rounds, [wrap, *tools], **options))
    assert not outcome.ran()
    if not through:
        return
    [refused] = wrap.seen
    assert refused.is_error
    # The call stays the outer tool's: it goes on, and its record says what was refused.
    terminal = outcome.terminal()
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    record = terminal.payload["places"][-1]
    assert (record["tool"], record["runs"], record["refused"]) == (name, 0, 1)
    if row != "command_policy_denies":  # The tool's own result, unchanged.
        assert f"{name} was refused in copy" in refused.content


def test_the_walk_can_fail(tmp_path: Path) -> None:
    """With nothing in its way the same call runs, directly and through a wrapper."""

    direct = _drive(tmp_path / "direct", [("exec_command", COMMAND)], [ExecCommandTool()])
    assert asyncio.run(direct).ran()
    assert _wrapped(tmp_path / "through", _run_command)[1].ran()


def test_a_path_outside_the_place_is_refused(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        arguments = {"path": "../home/out.txt", "content": "x", "mode": "create"}
        return await ctx.tools.run("write_file", arguments, at=wrap.place)

    _, outcome = _wrapped(tmp_path, body, WriteFileTool())
    assert not outcome.ran()
    assert outcome.terminal().type is EventType.TOOL_CALL_FAILED


def test_a_refusal_the_outer_tool_returns_is_its_own_failure(tmp_path: Path) -> None:
    policy = StaticToolPolicy(deny=["exec_command"])
    _, outcome = _wrapped(tmp_path, _run_command, tool_policy=policy)
    terminal = outcome.terminal()
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert terminal.payload["places"][0]["refused"] == 1
    assert not {"blocked_by", "denied_by"} & set(terminal.payload)


def test_a_hook_can_answer_an_inner_run(tmp_path: Path) -> None:
    answer = BeforeToolCallDecision(
        action="short_circuit", synthetic_result=ToolResult(content="from the hook")
    )
    options = _hook(answer)
    _, outcome = _wrapped(tmp_path, _run_command, **options)
    assert not outcome.ran()
    assert options["runtime_hooks"][0].seen == ["candidate", "exec_command"]
    assert "from the hook" in str(outcome.terminal().payload["result"])


def test_the_policy_sees_the_place_and_the_inner_tool(tmp_path: Path) -> None:
    policy = Decide(lambda request: ToolPolicyDecision.ALLOW)
    wrap, _ = _wrapped(tmp_path, _run_command, tool_policy=policy)
    outer, inner = policy.requests
    assert outer.place is None and "place" not in outer.model_dump(mode="json")
    assert (inner.tool_name, inner.arguments, inner.place) == ("exec_command", COMMAND, "copy")
    assert inner.environment_name == outer.environment_name == "local"
    assert inner.workspace_id == wrap.place.workspace.id != outer.workspace_id


def test_taint_an_inner_tool_brought_in_stays_with_the_session(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        return await ctx.tools.run("read_file", {"path": "a.txt"}, at=wrap.place)

    tools = [Wrap(body, (ReadFileTool(),)), ExecCommandTool()]
    rounds = [("candidate", {}), ("exec_command", COMMAND)]
    outcome = asyncio.run(_drive(tmp_path, rounds, tools, **_taint()))
    assert not outcome.ran()
    assert outcome.terminal("exec_command").type is EventType.TOOL_CALL_BLOCKED


ENDS: dict[str, bool] = {
    "returns": True,
    "answered_by_a_hook": True,
    "raises": True,
    "cancelled": True,
    "refused": False,
    "refused_by_its_command_policy": False,
}


@pytest.mark.parametrize("end", ENDS)
def test_however_an_admitted_run_ends_it_taints_the_next(tmp_path: Path, end: str) -> None:
    """A run that was admitted may have read the source; one that was refused did not."""

    async def read(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        if end == "raises":
            raise LookupError("after reading")
        if end == "cancelled":
            await asyncio.Event().wait()
        return ToolResult(content="read")

    source: Tool = Probe(read, name="source")
    options: dict[str, Any] = {}
    if end == "answered_by_a_hook":
        answer = BeforeToolCallDecision(
            action="short_circuit", synthetic_result=ToolResult(content="hook")
        )
        options["runtime_hooks"] = [Hook("source", answer)]
    if end == "refused":
        block = BeforeToolCallDecision(action="block", block_reason="Not today.")
        options["runtime_hooks"] = [Hook("source", block)]
    if end == "refused_by_its_command_policy":

        class Denied(ExecCommandTool):
            spec = ExecCommandTool.spec.model_copy(update={"name": "source"})

        source = Denied(policy=DenyCommands())
    policy = TaintAwareToolPolicy(
        taint_sources={"source": ["outside"]},
        protected_tools={"exec_command": ["outside"]},
        decision=ToolPolicyDecision.DENY,
    )
    arguments = COMMAND if isinstance(source, ExecCommandTool) else {}

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        run = asyncio.create_task(ctx.tools.run("source", arguments, at=wrap.place, key="source"))
        if end == "cancelled":
            while not source.contexts:
                await asyncio.sleep(0.01)
            run.cancel()
        await asyncio.wait([run])
        return await _run_command(wrap, ctx)

    _, outcome = _wrapped(tmp_path, body, source, ExecCommandTool(), tool_policy=policy, **options)
    assert outcome.ran() is not ENDS[end]


def test_work_whose_access_was_withdrawn_starts_nothing(tmp_path: Path) -> None:
    from tests.core.test_resource_execution_access import Policy, scope

    access = Policy()
    probe = Probe()

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        access.current = scope("other")
        try:
            return await _probe(wrap, ctx)
        except Exception as exc:
            wrap.seen.append(type(exc).__name__)
            return ToolResult(content="refused")
        finally:
            access.current = scope("acme")

    labels = {"labels": {"organization": "acme"}}
    wrap, _ = _wrapped(tmp_path, body, probe, access=access, run=labels)
    assert wrap.seen == ["ResourceAccessDenied"] and probe.contexts == []


def test_nothing_starts_after_the_deadline(tmp_path: Path) -> None:
    probe = Probe()
    waits = timedelta(seconds=8)
    deadline: list[datetime] = []

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        # Swallows the stop, so the inner run's own check is what is left.
        while datetime.now(UTC) < deadline[0] + timedelta(seconds=0.2):
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0.05)
        try:
            return await _probe(wrap, ctx)
        except BaseException as exc:
            wrap.seen.append(exc)
            raise

    deadline.append(datetime.now(UTC) + waits)
    wrap = Wrap(body, (probe,))
    run = {"execution_deadline": ExecutionDeadline(expires_at=deadline[0])}
    with contextlib.suppress(Exception):
        asyncio.run(_drive(tmp_path, [("candidate", {})], [wrap], run=run))
    assert len(wrap.seen) == 1 and probe.contexts == []


@pytest.mark.parametrize("case", ["simulates", "may not use it", "outside its controller"])
def test_a_fork_is_held_to_its_allowance_for_inner_tools(tmp_path: Path, case: str) -> None:
    from tests.core.test_fork_controller_simulated_calls import _app, _fork, _resume, _tools
    from tests.core.test_session_fork_overlays import (
        SUBJECT,
        ScriptedProvider,
        _calls,
        _completed,
        _drain,
        _run_trunk,
    )

    from cayu.sessions.memory import InMemorySessionStore

    withdrawn = case == "outside its controller"
    posting = Probe(name="unlisted" if withdrawn else "post_journal")
    apps: list[CayuApp] = []

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        if withdrawn:
            # The controller goes while the call runs, as when its host enrolls it no more.
            apps[0]._agent_registry._fork_controllers.clear()
        wrap.seen.append(await ctx.tools.run(posting.name, {}, at=wrap.place))
        return ToolResult(content="ok")

    wrap = Wrap(body, (posting,))
    wrap.place = ToolPlace("copy", LocalWorkspace(tmp_path))

    async def scenario() -> None:
        provider = ScriptedProvider(
            [_completed("closed"), _calls("candidate", {}), _completed("done")]
        )
        app, _ = _app(
            InMemorySessionStore(),
            provider,
            tools={**_tools(), "candidate": wrap},
            host_tools=("candidate",),
            simulate=case == "simulates",
        )
        apps.append(app)
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork()))
        with contextlib.suppress(ForkControllerDenied):
            await _resume(controller)

    asyncio.run(scenario())
    assert posting.contexts == []
    [refused] = wrap.seen
    assert "was refused in copy" in refused.content
    assert withdrawn or case in refused.content


def test_no_remembered_answer_covers_a_place(tmp_path: Path) -> None:
    from tests.core import test_tool_call_preauthorizations as preauthorized
    from tests.runtime.authorization_grant_support import Harness, _command_turn

    from cayu.approvals import (
        InMemoryToolCallPreauthorizationStore,
        ToolAuthorizationGrantRequest,
        ToolAuthorizationGrantScopeKind,
    )

    async def scenario() -> None:
        store = InMemoryToolCallPreauthorizationStore()
        await store.issue(preauthorized._record())
        placed = preauthorized._request().model_copy(update={"place": "copy"})
        decided = await preauthorized._policy(store).authorize(placed)
        assert decided.decision is ToolPolicyDecision.REQUIRE_APPROVAL
        assert (await store.get("pre-1")).use is None

        argv = ["git", "status"]
        harness = Harness(tmp_path, turns=_command_turn("c1", argv))
        await harness.run("s")
        session_scope = ToolAuthorizationGrantScopeKind.SESSION
        await harness.remember("s", ToolAuthorizationGrantRequest(scope=session_scope))
        request = ToolPolicyRequest(
            session=await harness.sessions.load("s"),
            agent=AgentSpec(name="assistant", model="fake-model"),
            tool_name="exec_command",
            tool_call_id="c2",
            tool_round_id="r2",
            arguments={"argv": argv},
            environment_name="local",
            workspace_id="ws-1",
            workspace_id_explicit=True,
        )
        placed = request.model_copy(update={"place": "copy"})
        assert await harness.policy.applicable_grants(request, approval_gate="commands")
        assert not await harness.policy.applicable_grants(placed, approval_gate="commands")
        decided = await harness.policy.authorize(placed)
        assert decided.decision is ToolPolicyDecision.REQUIRE_APPROVAL
        assert (await harness.policy.authorize(request)).decision is ToolPolicyDecision.ALLOW

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("source", "decision"),
    [("cloud", "require_approval"), ("environment", "allow"), ("default", "allow")],
)
def test_a_setting_a_person_may_have_chosen_does_not_allow_another_place(
    source: Any, decision: str
) -> None:
    from tests.core import test_setting_tool_policy as settings

    from cayu.managed_settings import ManagedSettingReading
    from cayu.tools import SettingToolPolicy

    reading = ManagedSettingReading(key="app.merge_modes", value={"o/a": "auto"}, source=source)
    declared = settings._declared(settings._modes_setting(applies="live"))
    reader = settings._Reader(reading, declared=declared)
    policy = SettingToolPolicy(reader, "app.merge_modes", settings.MODES, key_argument="repository")
    request = settings._request({"repository": "o/a"})
    placed = request.model_copy(update={"place": "copy"})
    assert asyncio.run(policy.authorize(request)).decision is ToolPolicyDecision.ALLOW
    assert asyncio.run(policy.authorize(placed)).decision.value == decision


# -- What the inner tool gets ----------------------------------------------------------


FIELDS: dict[Any, place_fields.FieldSources] = {
    ToolCallRequest: place_fields.REQUEST_FIELDS,
    ToolPolicyRequest: place_fields.POLICY_REQUEST_FIELDS,
    _RuntimeToolInvocationAuthority: place_fields.AUTHORITY_FIELDS,
    ToolContext: place_fields.CONTEXT_FIELDS,
    RegisteredTool: place_fields.REGISTRATION_FIELDS,
}


@pytest.mark.parametrize("kind", FIELDS, ids=lambda kind: kind.__name__)
def test_every_field_has_a_source(kind: Any) -> None:
    """A new field of one of these classes fails here until someone decides where it is from."""

    if dataclasses.is_dataclass(kind):
        fields = {field.name for field in dataclasses.fields(kind)}
    else:
        fields = {*kind.model_fields, *kind.__private_attributes__}
    assert set(FIELDS[kind]) == fields


def _named(kind: Any, *sources: str) -> list[str]:
    return [name for name, (source, _) in FIELDS[kind].items() if source in sources]


def test_an_inner_run_follows_the_field_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The outer call holds a marker wherever nothing may pass, so an empty field hides no copy."""

    probe = Probe()
    absent = [name for name in _named(ToolContext, "none") if name != "_runtime_tools"]
    authorities: list[_RuntimeToolInvocationAuthority] = []
    calls: list[ToolCallRequest] = []
    policy = Decide(lambda request: ToolPolicyDecision.ALLOW)
    admit = places.PlaceToolRuns._admit

    async def record(self: Any, inner: Any, call: ToolCallRequest, place: Any) -> Any:
        calls.append(call)
        return await admit(self, inner, call, place)

    monkeypatch.setattr(places.PlaceToolRuns, "_admit", record)

    def store(context: ToolContext, name: str) -> dict[str, Any]:
        return (context.__pydantic_private__ or {}) if name.startswith("_") else context.__dict__

    async def inner_run(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        authorities.append(_runtime_tool_invocation_authority(ctx))
        return ToolResult(content="ok")

    probe._body = inner_run

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        authority = _runtime_tool_invocation_authority(ctx)
        marked = dataclasses.replace(
            authority,
            **{name: f"marker:{name}" for name in _named(_RuntimeToolInvocationAuthority, "none")},
        )
        _register_runtime_tool_invocation_authority(ctx, marked)
        kept = {name: store(ctx, name)[name] for name in absent}
        for name in absent:
            store(ctx, name)[name] = f"marker:{name}"
        try:
            await ctx.tools.run("probe", {"x": 1}, at=wrap.place)
        finally:
            for name in absent:
                store(ctx, name)[name] = kept[name]
            _register_runtime_tool_invocation_authority(ctx, authority)
        authorities.append(authority)
        wrap.seen.append(ctx)
        return ToolResult(content="ok")

    wrap, outcome = _wrapped(tmp_path, body, probe, tool_policy=policy)
    assert outcome.terminal().type is EventType.TOOL_CALL_COMPLETED
    [outer], [inner] = wrap.seen, probe.contexts
    for name in _named(ToolContext, "outer"):
        assert store(inner, name)[name] == store(outer, name)[name], name
    for name in absent:
        assert not store(inner, name)[name], name
    assert inner.workspace_id == wrap.place.workspace.id
    assert inner._runtime_workspace_authority is wrap.place.workspace
    assert inner.metadata["idempotency_key"] == inner.idempotency_key != outer.idempotency_key
    assert outer.metadata["idempotency_key"] == outer.idempotency_key
    assert "approval_id" not in inner.metadata
    assert inner.artifact_store is not outer.artifact_store

    own, theirs = authorities
    for name in _named(_RuntimeToolInvocationAuthority, "outer"):
        assert getattr(own, name) == getattr(theirs, name), name
    for name in _named(_RuntimeToolInvocationAuthority, "own"):
        assert getattr(own, name) != getattr(theirs, name), name
    for name in _named(_RuntimeToolInvocationAuthority, "none"):
        value = getattr(own, name)
        assert not value or callable(value), name
        if callable(value):
            with pytest.raises(RuntimeError):
                made = value({}, "", "") if name == "authorize_shared_artifact" else value({})
                asyncio.run(made)

    [call] = calls
    assert (call.id, call.name, call.arguments) == ("c0", "probe", {"x": 1})
    for name in _named(ToolCallRequest, "none"):
        assert getattr(call, name) is None, name
    asked_outer, asked_inner = policy.requests
    for name in _named(ToolPolicyRequest, "outer"):
        assert getattr(asked_inner, name) == getattr(asked_outer, name), name


def test_a_published_artifact_closes_only_its_own_runs_secrets(tmp_path: Path) -> None:
    """The documented example: a patch whose diff is stored, then the tests."""

    big = {"type": "create", "path": "big.txt", "content": "line\n" * 20_000}

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        for key in ("one", "two"):
            patch = {"operations": [{**big, "path": f"{key}.txt"}]}
            wrap.seen.append(await ctx.tools.run("apply_patch", patch, at=wrap.place, key=key))
        return await ctx.tools.run("exec_command", COMMAND, at=wrap.place)

    wrap, outcome = _wrapped(tmp_path, body, ApplyPatchTool(), ExecCommandTool())
    assert [result.structured["artifact_status"] for result in wrap.seen] == ["stored"] * 2
    assert outcome.terminal().type is EventType.TOOL_CALL_COMPLETED
    assert (tmp_path / "place/out.txt").exists()


def test_a_secret_stays_redacted_after_an_inner_run_published(tmp_path: Path) -> None:
    secret = "obviously-not-a-real-secret"

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        await ctx.vault.resolve(SecretRef(name="token"))
        big = {"type": "create", "path": "big.txt", "content": "line\n" * 20_000}
        wrap.seen.append(
            await ctx.tools.run("apply_patch", {"operations": [big]}, at=wrap.place, key="patch")
        )
        (tmp_path / "place/a.txt").write_text(f"it is {secret}")
        wrap.seen.append(await ctx.tools.run("read_file", {"path": "a.txt"}, at=wrap.place))
        return ToolResult(content=f"it was {secret}")

    vault = StaticVault({"token": secret})
    wrap, outcome = _wrapped(tmp_path, body, ApplyPatchTool(), ReadFileTool(), vault=vault)
    patched, read = wrap.seen
    assert patched.structured["artifact_status"] == "stored"
    assert "it is" in read.content and secret not in str(read)
    assert outcome.terminal().type is EventType.TOOL_CALL_COMPLETED
    assert secret not in "".join(event.model_dump_json() for event in outcome.events)


def test_an_inner_secret_scope_reports_to_the_outer_one() -> None:
    def secret(value: str) -> ResolvedSecret:
        return ResolvedSecret(name="s", value=value)

    outer = InvocationSecretTracker(SecretRedactor())
    first, second = InnerSecretTracker(outer), InnerSecretTracker(outer)
    first.record(secret("made-up-value-one"))
    assert outer.redactor.redact_text("made-up-value-one") != "made-up-value-one"
    assert not first.seal_for_publication().unsafe_output and not outer.sealed

    # A capture made before a secret was known may show it.
    second.record_ambiguous_output_capture(second.snapshot().revision)
    late = second.begin_resolution()
    # A run that ends while a secret is still on its way can't tell what it printed.
    assert InnerSecretTracker(outer).seal_for_publication().secret_scope_incomplete
    assert second.complete_resolution(late, secret("made-up-value-two"))
    assert first.redactor.redact_text("made-up-value-two") == "made-up-value-two"
    assert second.seal_for_publication().unsafe_output
    with pytest.raises(RuntimeError):
        second.record(secret("made-up-value-three"))
    assert outer.seal_for_publication().unsafe_output

    # Asked for before the seal and answered after it: the outer scope still learns it.
    outer = InvocationSecretTracker(SecretRedactor())
    inner = InnerSecretTracker(outer)
    late = inner.begin_resolution()
    assert inner.seal_for_publication().secret_scope_incomplete
    assert not inner.complete_resolution(late, secret("made-up-value-four"))
    assert outer.redactor.redact_text("made-up-value-four") != "made-up-value-four"


# -- Ending a run ----------------------------------------------------------------------


@pytest.mark.parametrize("gate", ["policy", "hook", "changed_arguments"])
@pytest.mark.parametrize("swallow", [False, True], ids=["cancelled", "swallowed"])
@pytest.mark.parametrize("outer", ["returns", "raises"])
def test_nothing_starts_once_the_call_is_ending(
    tmp_path: Path, gate: str, swallow: bool, outer: str
) -> None:
    """The run waits in its policy or its hook while the outer tool ends."""

    waiting = asyncio.Event()
    late: list[BaseException] = []
    probe = Probe()

    async def hold() -> None:
        waiting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if not swallow:
                raise

    async def decide(request: ToolPolicyRequest) -> ToolPolicyDecision:
        changed = bool(request.arguments.get("changed"))
        if request.place is not None and (
            gate == "policy" or (gate == "changed_arguments" and changed)
        ):
            await hold()
        return ToolPolicyDecision.ALLOW

    async def answer() -> BeforeToolCallDecision | None:
        if gate == "hook":
            await hold()
        if gate != "changed_arguments":
            return None
        return BeforeToolCallDecision(
            action="proceed_modified", modified_arguments={"changed": True}
        )

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        async def left_behind() -> None:
            try:
                await _probe(wrap, ctx)
            except BaseException as exc:
                late.append(exc)

        wrap.seen.append(asyncio.create_task(left_behind()))
        await waiting.wait()
        if outer == "raises":
            raise LookupError("the outer tool failed")
        return ToolResult(content="ok")

    wrap, outcome = _wrapped(
        tmp_path, body, probe, tool_policy=Decide(decide), runtime_hooks=[Hook("probe", answer)]
    )
    assert wrap.seen[0].done() and probe.contexts == []
    assert [type(exc) for exc in late] == [RuntimeError if swallow else asyncio.CancelledError]
    terminal = outcome.terminal()
    failed = outer == "raises"
    assert terminal.type is (
        EventType.TOOL_CALL_FAILED if failed else EventType.TOOL_CALL_COMPLETED
    )
    assert "places" not in terminal.payload  # Nothing ran and nothing was refused.


@pytest.mark.parametrize("swallow", [False, True], ids=["cancelled", "swallowed"])
def test_a_gathered_run_does_not_outlive_its_failed_sibling(tmp_path: Path, swallow: bool) -> None:
    waiting = asyncio.Event()

    async def fail(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        await waiting.wait()
        raise LookupError("one failed")

    async def decide(request: ToolPolicyRequest) -> ToolPolicyDecision:
        if request.tool_name == "probe":
            waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if not swallow:
                    raise
        return ToolPolicyDecision.ALLOW

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        try:
            await asyncio.gather(
                ctx.tools.run("broken", {}, at=wrap.place, key="1"),
                ctx.tools.run("probe", {}, at=wrap.place, key="2"),
            )
        except LookupError as exc:
            wrap.seen.append(str(exc))
        return ToolResult(content="went on")

    probe = Probe()
    wrap, outcome = _wrapped(
        tmp_path, body, Probe(fail, name="broken"), probe, tool_policy=Decide(decide)
    )
    assert wrap.seen == ["one failed"] and probe.contexts == []
    terminal = outcome.terminal()
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    assert [record["tool"] for record in terminal.payload["places"]] == ["broken"]


async def _started(root: Path) -> None:
    async with asyncio.timeout(60):
        while not (root / "place/started").exists():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("launched", [True, False])
def test_a_command_left_running_is_stopped_before_the_call_ends(
    tmp_path: Path, launched: bool
) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        if not launched:
            # asyncio runs the command before it has connected its pipes: hold it there
            # until the call stops the run.
            loop = asyncio.get_running_loop()
            connect = loop.connect_write_pipe

            async def connect_late(*args: Any) -> Any:
                while not wrap.seen[0].cancelling():
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                return await connect(*args)

            loop.connect_write_pipe = connect_late  # type: ignore[method-assign]
        run = ctx.tools.run("exec_command", SLOW, at=wrap.place)
        wrap.seen.append(asyncio.create_task(run))
        await _started(tmp_path)
        return ToolResult(content="ok")

    wrap, outcome = _wrapped(tmp_path, body)
    assert wrap.seen[0].cancelled() and not outcome.ran()
    kinds = [event.type for event in outcome.events]
    ended = kinds.index(EventType.TOOL_CALL_COMPLETED)
    assert kinds.index(EventType.RUNNER_EXEC_COMPLETED) < ended


def test_the_handle_ends_with_the_call(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        wrap.seen.append(ctx.tools)
        return ToolResult(content="ok")

    probe = Probe()
    wrap = Wrap(body, (probe,))

    async def scenario() -> None:
        await _drive(tmp_path, [("candidate", {})], [wrap])
        with pytest.raises(RuntimeError, match="only during its own tool call"):
            await wrap.seen[0].run("probe", {}, at=wrap.place)

    asyncio.run(scenario())
    assert probe.contexts == []


def test_the_calls_time_limit_covers_an_inner_run(tmp_path: Path) -> None:
    async def wait(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        await asyncio.Event().wait()
        raise AssertionError("never")

    config = CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=2))
    _, outcome = _wrapped(tmp_path, _probe, Probe(wait), config=config)
    terminal = outcome.terminal()
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert terminal.payload["places"][0]["runs"] == 1


def test_two_runs_of_one_call_overlap_in_their_own_places(tmp_path: Path) -> None:
    both = asyncio.Barrier(2)

    async def write(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        async with asyncio.timeout(60):
            await both.wait()
        await ctx.workspace.write_bytes("out.txt", args["text"].encode())
        return ToolResult(content=ctx.idempotency_key)

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        (tmp_path / "other").mkdir()
        other = ToolPlace("other", LocalWorkspace(tmp_path / "other"))
        wrap.seen += await asyncio.gather(
            ctx.tools.run("probe", {"text": "one"}, at=wrap.place, key="1"),
            ctx.tools.run("probe", {"text": "two"}, at=other, key="2"),
        )
        return ToolResult(content="ok")

    wrap, outcome = _wrapped(tmp_path, body, Probe(write, workspace_mutation=True))
    assert (tmp_path / "place/out.txt").read_text() == "one"
    assert (tmp_path / "other/out.txt").read_text() == "two"
    assert wrap.seen[0].content != wrap.seen[1].content
    records = outcome.terminal().payload["places"]
    assert sorted(record["place"] for record in records) == ["copy", "other"]


def test_two_sessions_run_the_same_tool_at_once(tmp_path: Path) -> None:
    both = asyncio.Barrier(2)

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        async with asyncio.timeout(60):
            await both.wait()
        return await _run_command(wrap, ctx)

    async def scenario() -> list[Outcome]:
        return await asyncio.gather(
            *(
                _drive(tmp_path / name, [("candidate", {})], [Wrap(body, (ExecCommandTool(),))])
                for name in ("one", "two")
            )
        )

    for outcome in asyncio.run(scenario()):
        assert outcome.terminal().type is EventType.TOOL_CALL_COMPLETED
        assert (outcome.root / "place/out.txt").exists()
        assert not (outcome.root / "home/out.txt").exists()


# -- Failures --------------------------------------------------------------------------


def test_an_inner_exception_reaches_the_outer_tool_unchanged(tmp_path: Path) -> None:
    error = LookupError("no such row")

    async def fail(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        raise error

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        try:
            return await _probe(wrap, ctx)
        except LookupError as exc:
            wrap.seen.append(exc)
            return ToolResult(content="handled")

    wrap, outcome = _wrapped(tmp_path, body, Probe(fail, workspace_mutation=True))
    assert wrap.seen[0] is error
    assert outcome.terminal().type is EventType.TOOL_CALL_COMPLETED


def test_a_runner_closed_midway_ends_only_the_work_in_its_place(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        run = asyncio.create_task(ctx.tools.run("exec_command", SLOW, at=wrap.place, key="1"))
        await _started(tmp_path)
        await wrap.place.runner.close()
        wrap.seen += await asyncio.gather(run, return_exceptions=True)
        again = ctx.tools.run("exec_command", COMMAND, at=wrap.place, key="2")
        wrap.seen += await asyncio.gather(again, return_exceptions=True)
        return await ctx.tools.run("read_file", {"path": "a.txt"}, at=wrap.home, key="3")

    wrap, outcome = _wrapped(tmp_path, body)
    assert len(wrap.seen) == 2
    assert all(isinstance(item, Exception) or item.is_error for item in wrap.seen), wrap.seen
    assert not outcome.ran()
    assert outcome.terminal().type is EventType.TOOL_CALL_COMPLETED


class LostRunner(LocalRunner):
    """A runner that loses a command without saying whether it stopped."""

    async def _exec(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the connection was lost")


def test_a_place_that_may_still_change_says_so(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        lost = ToolPlace("lost", wrap.place.workspace, LostRunner(tmp_path / "place"))
        return await ctx.tools.run("probe", {}, at=lost)

    async def command(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        with contextlib.suppress(RuntimeError):
            await ctx.runner.exec(ExecCommand(kind="shell", shell="echo ran > out.txt"))
        return ToolResult(content="ok")

    _, outcome = _wrapped(tmp_path, body, Probe(command, workspace_mutation=True))
    terminal = outcome.terminal()
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert terminal.payload["failure_evidence"]["exception_types"] == ["ToolPlaceUnsettledError"]
    assert tool_failure_owner(terminal) == "platform"
    assert "Discard that workspace" in str(terminal.payload["result"])


@pytest.mark.parametrize(
    ("tool", "arguments"), [(SearchTextTool, {"pattern": "in"}), (GitChangesTool, {})]
)
def test_a_reading_tools_lost_command_is_unsettled_too(
    tmp_path: Path, tool: Any, arguments: dict[str, Any]
) -> None:
    """A place can be discarded or reused only once every command in it has stopped."""

    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        lost = ToolPlace("lost", wrap.place.workspace, LostRunner(tmp_path / "place"))
        try:
            await ctx.tools.run(tool.spec.name, arguments, at=lost)
        except ToolPlaceUnsettledError as exc:
            wrap.seen.append(exc.place_name)
        return ToolResult(content="ok")

    wrap = Wrap(body, (tool(),))
    needs = tool.spec.execution_requirements
    wrap.spec = wrap.spec.model_copy(update={"execution_requirements": needs})
    asyncio.run(_drive(tmp_path, [("candidate", {})], [wrap]))
    assert wrap.seen == ["lost"]


def test_a_record_too_large_to_store_never_costs_the_result(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        for number in range(30):
            place = ToolPlace(f"{number}-" + "p" * 1_000_000, wrap.place.workspace)
            await ctx.tools.run("probe", {}, at=place, key=str(number))
        return ToolResult(content="the answer")

    _, outcome = _wrapped(tmp_path, body, Probe())
    terminal = outcome.terminal()
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    assert terminal.payload["places"] == {"omitted": True}
    assert terminal.payload["result"]["content"] == "the answer"


SMALL = 64 * 1024


@pytest.mark.parametrize("limited", ["candidate", "probe"])
def test_a_result_over_the_bound_becomes_a_clear_error(tmp_path: Path, limited: str) -> None:
    async def ignores_the_bound(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content="x" * 100_000)

    bounds = {limited: {"max_terminal_payload_bytes": SMALL}}
    probe = Probe(ignores_the_bound, **bounds.get("probe", {}))
    wrap = Wrap(_probe, (probe,), probe.spec.effect)
    wrap.spec = wrap.spec.model_copy(update=bounds.get("candidate", {}))
    outcome = asyncio.run(_drive(tmp_path, [("candidate", {})], [wrap]))
    terminal = outcome.terminal()
    assert terminal.type is EventType.TOOL_CALL_FAILED
    result = terminal.payload["result"]
    assert "terminal_outcome" not in terminal.payload
    assert f"raise max_terminal_payload_bytes of {limited}." in result["content"]
    assert result["structured"]["error"] == "tool_result_too_large"
    assert result["structured"]["max_result_bytes"] == SMALL < result["structured"]["result_bytes"]


LONG = "y" * 100_000


async def _says(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    return ToolResult(content=LONG)


async def _raises(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    raise LookupError(LONG)


async def _cancelled(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    raise asyncio.CancelledError(LONG)


async def _waits(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    await asyncio.Event().wait()
    raise AssertionError("never")


class DenyAtLength(Decide):
    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name != "probe":
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        return ToolPolicyResult(decision=ToolPolicyDecision.DENY, reason=LONG)


class Replaces(Hook):
    """An after_tool_call hook that replaces the result of the call the model made."""

    async def before_tool_call(self, context: Any) -> None:
        return None

    async def after_tool_call(self, context: Any) -> AfterToolCallDecision:
        return AfterToolCallDecision(action="modify", modified_result=ToolResult(content=LONG))


def _answers(**decision: Any) -> dict[str, Any]:
    return {"runtime_hooks": [Hook("probe", BeforeToolCallDecision(**decision))]}


# Every way a call's result can come about: the tool's body, the agent's options, and what an
# inner run says about a result over the bound, or None when no result leaves the run or the
# outer call's own bound is what holds it.
RESULTS: dict[str, tuple[Any, dict[str, Any], str | None]] = {
    "the tool": (_says, {}, "probe ran and may have changed something"),
    "a hook before": (
        None,
        _answers(action="short_circuit", synthetic_result=ToolResult(content=LONG)),
        "probe did not run: a before_tool_call hook answered for it",
    ),
    "a hook's refusal": (
        None,
        _answers(action="block", block_reason=LONG),
        "probe did not run: it was refused",
    ),
    "a policy's refusal": (
        None,
        {"tool_policy": DenyAtLength(lambda request: None)},
        "probe did not run: it was refused",
    ),
    "a hook after": (None, {"runtime_hooks": [Replaces("", None)]}, None),
    "an exception": (_raises, {}, None),
    "a cancellation": (_cancelled, {"ends_with": (asyncio.CancelledError,)}, None),
    "a timeout": (
        _waits,
        {"config": CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=2))},
        None,
    ),
}


@pytest.mark.parametrize("way", RESULTS)
def test_no_result_leaves_a_run_over_the_bound(tmp_path: Path, way: str) -> None:
    """The direct tool declares the bound; the outer one allows more and passes on what it got."""

    body, options, says = RESULTS[way]
    size = tool_result_payload_bytes

    def ended(tool: Tool) -> tuple[Event, ToolResult]:
        folder = tmp_path / tool.name
        outcome = asyncio.run(_drive(folder, [(tool.name, {})], [tool], **options))
        event = outcome.terminal(tool.name)
        # What a later request, a resume or a recovery replays is this stored result.
        return event, ToolResult(**event.payload["result"])

    direct, bounded = ended(Probe(body, max_terminal_payload_bytes=SMALL))
    wrap = Wrap(_probe, (Probe(body, max_terminal_payload_bytes=SMALL),), ToolEffect.IDEMPOTENT)
    own = SMALL if way in {"a hook after", "an exception"} else 1024 * 1024
    wrap.spec = wrap.spec.model_copy(update={"max_terminal_payload_bytes": own})
    through, result = ended(wrap)

    assert size(bounded) <= SMALL and size(result) <= SMALL
    assert bounded.is_error and result.is_error
    assert direct.type in {EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED}
    assert through.type is EventType.TOOL_CALL_FAILED
    if says is None:
        assert (result.structured or {}).get("error") != "tool_result_too_large"
        return
    assert result.content.startswith(says)
    assert result.structured is not None
    assert result.structured["error"] == "tool_result_too_large"
    # Counted as run only when the tool's own code gave the result.
    [record] = through.payload.get("places", [{"runs": 0}])
    assert record["runs"] == (1 if way == "the tool" else 0)


# -- Registration ----------------------------------------------------------------------


class NotInPlace(Probe):
    runs_in_place = False


class RunsAgents(Probe):
    runs_agents = ("reader",)


class RunsTools(Probe):
    runs_tools = (Probe(name="deeper"),)


class Quiet(Wrap):
    spec = Wrap.spec.model_copy(update={"effect": ToolEffect.NONE})


class Parallel(Wrap):
    spec = Wrap.spec.model_copy(update={"parallel_safe": True})


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Wrap(_probe, (NotInPlace(),)), "does not declare runs_in_place"),
        (lambda: Wrap(_probe, (RunsAgents(),)), "runs other tools or agents"),
        (lambda: Wrap(_probe, (RunsTools(),)), "runs other tools or agents"),
        (lambda: Quiet(_probe, (DeleteFileTool(),)), "weaker"),
        (lambda: Parallel(_probe, (Probe(parallel_safe=False),)), "parallel_safe"),
        (lambda: Wrap(_probe, (SearchTextTool(),)), "execution requirements"),
        (lambda: Wrap(_probe, (Probe(), Probe())), "repeat"),
        (lambda: Wrap(_probe, [Probe()]), "tuple"),
    ],
)
def test_registration_refuses_what_a_declaration_would_hide(make: Any, message: str) -> None:
    app = CayuApp(enable_logging=False)
    with pytest.raises((TypeError, ValueError), match=message):
        app.register_agent(AgentSpec(name="a", model="m"), tools=[make()])


def test_an_inner_tool_is_part_of_the_agents_execution_profile() -> None:
    def profile(*inner: Tool) -> str:
        app = CayuApp(enable_logging=False)
        app.register_provider(ScriptedModelProvider([[ModelStreamEvent.completed()]]), default=True)
        app.register_agent(AgentSpec(name="a", model="scripted-model"), tools=[Wrap(_probe, inner)])
        request = RunRequest(agent_name="a", messages=[Message.text("user", "go")])
        return asyncio.run(app.inspect_run_execution_profile(request))

    assert profile(Probe()) == profile(Probe())
    assert (
        len({profile(Probe()), profile(Probe(name="other")), profile(Probe(), ReadFileTool())}) == 3
    )
