"""Who a failure belongs to, from the events real tools leave when what they run on fails.

Each row of ``TABLE`` breaks one thing under a run and names the owner that comes out for each
tool. ``None``: the call leaves no failure event, because a call that may have had an effect waits
for a person instead.
"""

from __future__ import annotations

import asyncio
import errno
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.core.test_coding_toolchain_admission import _profile
from tests.core.test_coding_toolchain_admission import _Runner as _Evidence
from tests.core.test_mcp import FakeMcpSession, _fake_server_spec, _fake_tool_definitions
from tests.core.test_process_isolated_tools import _tool as _isolated

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.artifacts import ArtifactScope, LocalArtifactStore
from cayu.budgets.run_limits import RunLimits
from cayu.configuration import CayuConfig, ToolExecutionConfig
from cayu.environments import Environment, EnvironmentFactory, EnvironmentSpec
from cayu.environments.deferred import DeferredMaterialization
from cayu.environments.factory import EnvironmentFactoryResult
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.mcp import McpToolResult, McpToolset
from cayu.providers import ModelStreamEvent
from cayu.runners import ExecCommand, ExecResult, LocalRunner, Runner, RunnerUnavailableError
from cayu.runtime._event_projection import project_persisted_runtime_event
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sandbox_broker import (
    SandboxAllocationFailedError,
    SandboxBrokerUnavailableError,
    SandboxBusyError,
    SandboxHandoverError,
    SandboxQuotaExceededError,
)
from cayu.sandbox_broker.runner import BROKERED_SANDBOX_CANDIDATE
from cayu.sessions import InMemorySessionStore, tool_failure_owner
from cayu.sessions.requests import InterruptSessionRequest
from cayu.testing import FakeSandboxBroker
from cayu.tools import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.commands import (
    CommandPolicy,
    CommandPolicyDecision,
    CommandPolicyResult,
    ExecCommandTool,
)
from cayu.tools.files import EditFileTool, ListArtifactsTool, ReadFileTool, WriteFileTool
from cayu.tools.git import GitChangesTool
from cayu.tools.patches import ApplyPatchTool
from cayu.tools.policy import StaticToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.tools.search import SearchTextTool
from cayu.tools.structured_commands import RunCommandTool
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces import LocalWorkspace, RunnerWorkspace

PROFILE = _profile()
MISSING = "sha256:" + "a" * 64
Break = Callable[[], Awaitable[None]]


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"test.{name}", behavior_version="1", implementation_version="1"
    )


def _admitted(*_: Any, profile: Any = PROFILE) -> Any:
    names = {*profile.required_executables, "rg", "git"}
    return _Evidence.execution_admission_candidate(
        SimpleNamespace(  # type: ignore[arg-type]
            profile=SimpleNamespace(required_executables=sorted(names)),
            candidate_name=BROKERED_SANDBOX_CANDIDATE,
            network="available",
            fingerprint=profile.fingerprint,
            observed_at=datetime.now(UTC),
        )
    )


class _Breakable(Runner):
    """A local runner that fails as told once it is broken."""

    def __init__(self, root: Path, tool: str) -> None:
        # Where the profile that ``run_command`` was admitted with has its files.
        self.default_cwd = "/workspace" if tool == "run_command" else str(root)
        self.inner = LocalRunner(root)
        self.fails: BaseException | None = None
        self.returns: ExecResult | None = None
        self.hangs = False

    def execution_admission_candidate(self) -> Any:
        return _admitted()

    async def refresh_execution_admission(self) -> None:
        pass

    async def exec(self, command: ExecCommand, **options: Any) -> ExecResult:
        self._ensure_exec_open()
        if self.hangs:
            await asyncio.sleep(60)
        if self.fails is not None:
            raise self.fails
        return self.returns or await self.inner.exec(command, **options | {"cwd": None})


class _Own(Tool):
    """An application's tool: it raises, or runs a command and lets what that raises out."""

    def __init__(self, raises: Exception | None = None) -> None:
        self.raises = raises
        super().__init__(
            ToolSpec(
                name="own",
                description="Run.",
                effect=ToolEffect.NONE,
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                execution_profile_identity=_identity("own"),
            )
        )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        if self.raises is not None:
            raise self.raises
        await ctx.runner.exec(ExecCommand.process("sleep", "0.2"))  # type: ignore[union-attr]
        return ToolResult(content="ok")


def _call(tool: str, **arguments: Any) -> tuple[Tool, dict[str, Any]]:
    edits = [{"old_text": "abc", "new_text": "x"}]
    stale = {"path": "a.txt", "expected_revision": MISSING, "edits": edits}
    made, given = {
        "exec_command": (ExecCommandTool, {"kind": "process", "argv": ["true"]}),
        "search_text": (SearchTextTool, {"pattern": "abc"}),
        "read_file": (ReadFileTool, {"path": "a.txt"}),
        "write_file": (WriteFileTool, {"path": "b.txt", "content": "x", "mode": "create"}),
        "edit_file": (EditFileTool, stale),
        "apply_patch": (ApplyPatchTool, {"operations": [{"type": "update"} | stale]}),
        "git_changes": (GitChangesTool, {}),
        "own": (_Own, {}),
        "run_command": (
            lambda: RunCommandTool(toolchain_profile=PROFILE),
            {"selector": "focused-test", "args": ["tests/t.py"]},
        ),
    }[tool]
    return made(), given | arguments


async def _nothing() -> None:
    pass


async def _failures(
    calls: list[tuple[Tool, dict[str, Any]]],
    under: Environment | EnvironmentFactory | None = None,
    break_it: Break = _nothing,
    *,
    decision: ToolPolicyDecision = ToolPolicyDecision.ALLOW,
    seconds: float | None = None,
    stop: bool = False,
) -> dict[str | None, Event]:
    """Run calls in one turn, break what is under them as they start, and read what is stored."""

    broken = False

    class Policy(StaticToolPolicy):
        execution_profile_identity = _identity("policy")

        async def authorize(self, request: Any) -> ToolPolicyResult:
            nonlocal broken
            if not broken:
                broken = True
                await break_it()
            return ToolPolicyResult(decision=decision)

    store = InMemorySessionStore()
    config = CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=seconds))
    app = CayuApp(session_store=store, config=config, enable_logging=False)
    asked = [
        ModelStreamEvent.tool_call(name=tool.spec.name, arguments=arguments, id=tool.spec.name)
        for tool, arguments in calls
    ]
    turns = [
        [*asked, ModelStreamEvent.completed({"finish_reason": "tool_calls"})],
        [ModelStreamEvent.text_delta("Done"), ModelStreamEvent.completed({})],
    ]
    app.register_provider(ScriptedModelProvider(turns, name="fixture"), default=True)
    if isinstance(under, Environment):
        app.register_environment(under, default=True)
    elif under is not None:
        spec = EnvironmentSpec(name="sandbox", execution_profile_identity=_identity("sandbox"))
        app.register_environment_factory(spec, under, default=True)
    app.register_agent(
        AgentSpec(name="clerk", model="m"), tools=[tool for tool, _ in calls], tool_policy=Policy()
    )
    request = RunRequest(
        agent_name="clerk",
        session_id="s",
        messages=[Message.text("user", "Go")],
    )

    async def person() -> None:
        async for _ in app.interrupt_session(InterruptSessionRequest(session_id="s")):
            pass

    stops = []
    async for event in app.run(request):
        if stop and event.type == EventType.TOOL_CALL_STARTED:
            stops.append(asyncio.create_task(person()))
    await asyncio.gather(*stops)
    events = await store.load_events("s")
    failures = {EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED}
    failed = {event.tool_name: event for event in events if event.type in failures}
    started = {e.tool_name for e in events if e.type == EventType.TOOL_CALL_STARTED}
    assert started | failed.keys() == {tool.spec.name for tool, _ in calls}
    assert not any(event.type == EventType.TOOL_CALL_COMPLETED for event in events)
    return failed


def _local(root: Path, tool: str, **parts: Any) -> tuple[Environment, _Breakable]:
    runner = _Breakable(root, tool)
    through = RunnerWorkspace(runner, python_executable=sys.executable)
    workspace = LocalWorkspace(root) if tool == "run_command" else through
    spec = EnvironmentSpec(name="local")
    return Environment(spec, runner=runner, workspace=workspace, **parts), runner


def _set(**state: Any) -> Callable[..., Awaitable[tuple[Environment, Break]]]:
    async def under(root: Path, tool: str) -> tuple[Environment, Break]:
        environment, runner = _local(root, tool)

        async def break_it() -> None:
            vars(runner).update(state)

        return environment, break_it

    return under


async def _closed(root: Path, tool: str) -> tuple[Environment, Break]:
    environment, runner = _local(root, tool)
    return environment, runner.close


async def _without_runner(root: Path, tool: str) -> tuple[Environment, Break]:
    return Environment(EnvironmentSpec(name="bare")), _nothing


def _deferred(error: Exception | None) -> Callable[..., Awaitable[tuple[Any, Break]]]:
    """A sandbox made on first use, which ``error`` stops; without one, it is already gone."""

    async def under(root: Path, tool: str) -> tuple[Any, Break]:
        async def materialize(mode: str) -> Any:
            assert error is not None
            raise error

        def through(runner: Runner) -> RunnerWorkspace:
            return RunnerWorkspace(runner, python_executable=sys.executable)

        sandbox = DeferredMaterialization(
            materialize,  # type: ignore[arg-type]
            default_cwd=str(root),
            placeholder_workspace=through,
        )

        class Factory(EnvironmentFactory):
            execution_profile_identity = _identity("factory")
            deferred_materialization = True
            secret_resolution_scope = "static"

            async def is_allocation_disposed(self, request: Any) -> bool:
                return True

            async def create(self, request: Any) -> EnvironmentFactoryResult:
                spec = EnvironmentSpec(name=request.environment_name)
                return EnvironmentFactoryResult(
                    environment=Environment(
                        spec,
                        workspace=LocalWorkspace(root),
                        runner=sandbox.runner,
                        binding=sandbox.binding,
                    )
                )

        async def finalize() -> None:
            await sandbox.binding.finalize(None)  # type: ignore[arg-type]

        return Factory(), finalize if error is None else _nothing

    return under


def _brokered(
    how: Callable[[FakeSandboxBroker, Any], Awaitable[Any]], size: int = 3
) -> Callable[..., Awaitable[tuple[Environment, Break]]]:
    async def under(root: Path, tool: str) -> tuple[Environment, Break]:
        broker = FakeSandboxBroker(root)
        runner = await broker.runner()
        workspace = RunnerWorkspace(runner, python_executable=sys.executable)
        await workspace.write_bytes("a.txt", b"a" * size)

        async def break_it() -> None:
            await how(broker, runner)

        return Environment(EnvironmentSpec(name="cloud"), runner=runner, workspace=workspace), (
            break_it
        )

    return under


async def _expire(broker: FakeSandboxBroker, runner: Any) -> None:
    broker.expire(runner.sandbox_id)


async def _lose_worker(broker: FakeSandboxBroker, runner: Any) -> None:
    async def once_it_runs() -> None:
        while not broker.running():
            await asyncio.sleep(0)
        await broker.lose_worker(runner.sandbox_id)

    runner.losing = asyncio.create_task(once_it_runs())


def _answers(error: Exception) -> Callable[[FakeSandboxBroker, Any], Awaitable[None]]:
    async def answer(broker: FakeSandboxBroker, runner: Any) -> None:
        async def refuse(*_: Any, **__: Any) -> None:
            raise error

        runner._run = refuse

    return answer


async def _fine(broker: FakeSandboxBroker, runner: Any) -> None:
    pass


READERS = ("search_text", "read_file", "git_changes", "own")
COMMANDS = ("run_command", *READERS)


def _all(owner: str, *tools: str, **others: str | None) -> dict[str, str | None]:
    return dict.fromkeys(tools, owner) | others


CUT = ExecResult(stdout="x", exit_code=0, stdout_truncated=True)
TIMED_OUT = ExecResult(exit_code=-1, timed_out=True)
TABLE: dict[str, tuple[Any, dict[str, str | None]]] = {
    "no runner or workspace": (
        _without_runner,
        _all("unknown", "exec_command", "read_file", "write_file", "edit_file", "apply_patch"),
    ),
    "runner closed": (
        _closed,
        _all("platform", "read_file", "own", exec_command=None, write_file=None),
    ),
    "runner unavailable": (
        _set(fails=RunnerUnavailableError("gone", diagnostic={})),
        _all("platform", "exec_command", *COMMANDS),
    ),
    "connection to the runner lost": (
        # A workspace lets it out as it is, and a tool's own connection looks the same.
        _set(fails=ConnectionError("reset")),
        _all("platform", *COMMANDS, read_file="unknown"),
    ),
    "timeout past the sandbox's life": (_set(fails=ValueError("life")), _all("unknown", *COMMANDS)),
    "runner's own timeout": (_set(fails=TimeoutError()), _all("unknown", *COMMANDS)),
    "disk full": (
        _set(fails=OSError(errno.ENOSPC, "No space left")),
        _all("unknown", *COMMANDS),
    ),
    "service refuses": (
        _set(fails=type("RateLimitException", (Exception,), {})("slow down")),
        _all("unknown", *COMMANDS),
    ),
    "adapter's own exception": (
        _set(fails=type("AcmeError", (Exception,), {})("acme")),
        _all("unknown", *COMMANDS),
    ),
    "command timed out": (
        _set(returns=TIMED_OUT),
        _all("unknown", "exec_command", "run_command", "search_text", "read_file", "git_changes"),
    ),
    "output cut": (
        _set(returns=CUT),
        # The workspace sized that limit itself, so its own answer was too long.
        _all("unknown", "run_command", "search_text", "git_changes", read_file="platform"),
    ),
    "sandbox over quota": (
        _deferred(SandboxQuotaExceededError("full")),
        _all("unknown", "exec_command", "read_file", "own"),
    ),
    "sandbox not set up": (
        _deferred(ValueError("no image")),
        _all("unknown", "exec_command", "read_file", "own"),
    ),
    "sandbox refused by its service": (
        _deferred(SandboxAllocationFailedError("failed")),
        _all("unknown", "exec_command", "read_file", "own"),
    ),
    "sandbox service down": (
        _deferred(SandboxBrokerUnavailableError("down")),
        _all("platform", "exec_command", "read_file", "own"),
    ),
    "sandbox already finalized": (
        _deferred(None),
        _all("unknown", "exec_command", "read_file", "own"),
    ),
    "lease lost": (_brokered(_expire), _all("platform", *READERS, exec_command=None)),
    # The others' commands can be over before the worker is lost.
    "sandbox lost while a command runs": (_brokered(_lose_worker), _all("platform", "own")),
    "broker unreachable": (
        _brokered(_answers(SandboxBrokerUnavailableError("down"))),
        _all("platform", *READERS),
    ),
    "sandbox handed over": (
        _brokered(_answers(SandboxHandoverError("moving", retry_after_s=1))),
        _all("platform", *READERS),
    ),
    "sandbox at its command limit": (
        _brokered(_answers(SandboxBusyError("busy"))),
        _all("unknown", *READERS),
    ),
}


@pytest.mark.parametrize("cause", TABLE)
def test_what_a_broken_sandbox_leaves_names_its_owner(cause: str, tmp_path: Path) -> None:
    under, expected = TABLE[cause]

    async def together(*tools: str) -> dict[str | None, str]:
        root = tmp_path / tools[0]
        (root / "tests").mkdir(parents=True)
        (root / "a.txt").write_text("abc", encoding="utf-8")
        (root / "uv.lock").write_bytes(b"locked\n")
        failed = await _failures([_call(tool) for tool in tools], *await under(root, tools[0]))
        return {tool: tool_failure_owner(event) for tool, event in failed.items()}

    async def run() -> dict[str | None, str]:
        # A command, or a file being written, may end the turn for the calls after it.
        alone = set(expected) - set(READERS)
        turns = [(tool,) for tool in alone] + [tuple(t for t in expected if t not in alone)]
        found = await asyncio.gather(*(together(*turn) for turn in turns if turn))
        return {tool: owner for turn in found for tool, owner in turn.items()}

    assert asyncio.run(run()) == {tool: owner for tool, owner in expected.items() if owner}


class _Denies(CommandPolicy):
    execution_profile_identity = _identity("denies")

    async def evaluate(self, ctx: ToolContext, request: Any) -> CommandPolicyResult:
        return CommandPolicyResult(decision=CommandPolicyDecision.DENY, reason="not here")


class _FullStore(LocalArtifactStore):
    async def put_bytes(self, *_: Any, **__: Any) -> Any:
        raise OSError("no store")


def _mcp(answer: McpToolResult | Exception) -> Tool:
    class Session(FakeMcpSession):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> McpToolResult:
            if isinstance(answer, Exception):
                raise answer
            return answer

    tools = _fake_tool_definitions("echo")
    server = _fake_server_spec().model_copy(update={"connection_id": "test"})
    return McpToolset(server=server, session=Session(definitions=tools), definitions=tools).tools[0]


def _patch(path: str, *edits: tuple[str, str], revision: str = MISSING) -> dict[str, Any]:
    changed = [{"old_text": old, "new_text": new} for old, new in edits]
    update = {"type": "update", "path": path, "expected_revision": revision, "edits": changed}
    return {"operations": [update]}


DENY = {"decision": ToolPolicyDecision.DENY}
SAYS_OURS = McpToolResult(
    content=[], structured_content={"error": "allocation_lost"}, is_error=True
)
CALLS: dict[str, tuple[tuple[Tool, dict[str, Any]], dict[str, Any], str | None, str | None]] = {
    "KeyError in a tool": ((_Own(KeyError("order")), {}), {}, "agent", '"KeyError"'),
    "ValueError in a tool": ((_Own(ValueError("order")), {}), {}, "unknown", '"ValueError"'),
    "a client's error in a tool": (
        (_Own(ConnectionError("shop")), {}),
        {},
        "unknown",
        '"ConnectionError"',
    ),
    "arguments off the schema": (_call("own", x=1), {}, "agent", "invalid_arguments"),
    "path outside the workspace": (
        _call("read_file", path="../a.txt"),
        {},
        "agent",
        "escapes the workspace root",
    ),
    "patch outside the workspace": (
        _call("apply_patch", **_patch("../a.txt")),
        {},
        "agent",
        "path_traversal",
    ),
    "command outside the workspace": (
        _call("exec_command", cwd="../x"),
        {},
        "agent",
        "escapes the runner root",
    ),
    "file there already": (_call("write_file", path="a.txt"), {}, "agent", "already_exists"),
    "file changed since it was read": (
        _call("edit_file"),
        {},
        "unknown",
        "changed since it was read",
    ),
    "patched file changed": (_call("apply_patch"), {}, "unknown", "stale_source_revision"),
    "file missing": (_call("read_file", path="none.txt"), {}, "unknown", "not_found"),
    "policy refuses": (_call("read_file"), DENY, "unknown", "tool_policy"),
    "command policy refuses": (
        (ExecCommandTool(policy=_Denies()), _call("exec_command")[1]),
        {},
        "unknown",
        "not here",
    ),
    "tool timeout": (
        _call("search_text"),
        {"hangs": True, "seconds": 0.3},
        "unknown",
        "timed out after 0.3",
    ),
    "stopped by a person": (
        _call("search_text"),
        {"hangs": True, "stop": True},
        "unknown",
        '"interrupted":true',
    ),
    "no artifact store": (
        _call("run_command"),
        {"output": 90_000},
        "unknown",
        '"output_artifact_status":"unavailable"',
    ),
    "artifact store fails": (
        _call("run_command"),
        {"output": 90_000, "store": _FullStore},
        "platform",
        '"output_artifact_status":"failed"',
    ),
    "isolated tool raises": (
        (_isolated(mode="exception", deadline_seconds=30), {}),
        {},
        "unknown",
        "child_child_exception",
    ),
    "isolated tool dies": (
        (_isolated(mode="crash", deadline_seconds=30), {}),
        {},
        "unknown",
        # `missing_` when the end of its output is seen first, `child_exited_without_` when its
        # exit is.
        "_terminal_output",
    ),
    "isolated tool returns no result": (
        (_isolated(mode="invalid_result", deadline_seconds=30), {}),
        {},
        "agent",
        "child_invalid_result",
    ),
    "isolated tool out of time": (
        (_isolated(mode="gil_block", deadline_seconds=0.5), {}),
        {},
        "unknown",
        "hard_process_deadline_exceeded",
    ),
    "MCP server's error": ((_mcp(SAYS_OURS), {"text": "x"}), {}, "unknown", "allocation_lost"),
    # It may have had an effect.
    "MCP server gone": ((_mcp(ConnectionError("gone")), {"text": "x"}), {}, None, None),
}


@pytest.mark.parametrize("cause", CALLS)
def test_a_call_that_fails_on_a_sound_sandbox_names_its_owner(cause: str, tmp_path: Path) -> None:
    (tool, arguments), given, expected, evidence = CALLS[cause]
    options = dict(given)
    hangs, output, store = (options.pop(key, None) for key in ("hangs", "output", "store"))
    (tmp_path / "tests").mkdir()
    (tmp_path / "a.txt").write_text("abc", encoding="utf-8")
    (tmp_path / "uv.lock").write_bytes(b"locked\n")
    if cause.startswith("isolated") and sys.platform != "linux":
        pytest.skip("Process isolation needs Linux.")

    async def run() -> Event | None:
        kept = {} if store is None else {"artifact_store": store(tmp_path / "artifacts")}
        environment, runner = _local(tmp_path, tool.spec.name, **kept)
        if output:
            runner.returns = ExecResult(stdout="x" * output, exit_code=0)

        async def break_it() -> None:
            runner.hangs = bool(hangs)

        failed = await _failures([(tool, arguments)], environment, break_it, **options)
        return failed.get(tool.spec.name)

    event = asyncio.run(run())
    if event is None:
        assert expected is evidence is None
        return
    # The call failed for the reason the row names, not on the way there.
    assert evidence is not None and evidence in event.model_dump_json()
    assert tool_failure_owner(event) == expected


def test_unregistered_tool_call_records_structured_error_code() -> None:
    async def run() -> Event:
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        turns = [
            [
                ModelStreamEvent.tool_call(name="no_such_tool", arguments={}, id="c1"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.text_delta("Done"), ModelStreamEvent.completed({})],
        ]
        app.register_provider(ScriptedModelProvider(turns, name="fixture"), default=True)
        app.register_agent(AgentSpec(name="clerk", model="m"), tools=[])
        request = RunRequest(
            agent_name="clerk",
            session_id="unregistered-session",
            messages=[Message.text("user", "Go")],
        )
        async for _ in app.run(request):
            pass
        events = await store.load_events("unregistered-session")
        [failed] = [e for e in events if e.type == EventType.TOOL_CALL_FAILED]
        return failed

    event = asyncio.run(run())
    assert event.payload["result"]["structured"] == {"error": "tool_not_registered"}
    assert tool_failure_owner(event) == "agent"


def test_file_and_patch_refusals_expose_structured_error_codes(tmp_path: Path) -> None:
    async def run() -> None:
        (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
        (tmp_path / "bin.dat").write_bytes(b"\x00\x01\x02\x03")
        workspace = LocalWorkspace(tmp_path)
        artifacts = LocalArtifactStore(tmp_path / "artifacts")
        other_artifact = await artifacts.put_bytes(
            b"secret-body",
            filename="other.txt",
            content_type="text/plain",
            scope=ArtifactScope.SESSION,
            session_id="other-session",
        )
        opaque_artifact = await artifacts.put_bytes(
            b"\x00\x01\x02",
            filename="blob.bin",
            content_type="application/octet-stream",
            scope=ArtifactScope.SESSION,
            session_id="s",
        )
        ctx = ToolContext(session_id="s", workspace=workspace, artifact_store=artifacts)
        no_ws = ToolContext(session_id="s")

        rev = (await workspace.read_bytes("a.txt")).revision

        stale = await EditFileTool().run(
            ctx,
            {
                "path": "a.txt",
                "expected_revision": MISSING,
                "edits": [{"old_text": "one", "new_text": "two"}],
            },
        )
        assert stale.is_error and stale.structured is not None
        assert stale.structured["error"] == "stale_content"
        assert "reason" not in stale.structured

        mismatch = await EditFileTool().run(
            ctx,
            {
                "path": "a.txt",
                "expected_revision": rev,
                "edits": [{"old_text": "missing", "new_text": "two", "expected_replacements": 1}],
            },
        )
        assert mismatch.is_error and mismatch.structured is not None
        assert mismatch.structured["error"] == "replacement_count_mismatch"

        oversize = await WriteFileTool().run(
            ctx,
            {"path": "big.txt", "content": "abcdef", "mode": "create", "max_bytes": 2},
        )
        assert oversize.is_error and oversize.structured is not None
        assert oversize.structured["error"] == "result_too_large"

        exists = await WriteFileTool().run(
            ctx,
            {"path": "a.txt", "content": "x", "mode": "create"},
        )
        assert exists.is_error and exists.structured is not None
        assert exists.structured["error"] == "already_exists"
        assert "reason" not in exists.structured

        missing_ws = await EditFileTool().run(
            no_ws,
            {
                "path": "a.txt",
                "expected_revision": rev,
                "edits": [{"old_text": "one", "new_text": "two"}],
            },
        )
        assert missing_ws.is_error and missing_ws.structured == {"error": "workspace_missing"}

        missing_store = await ListArtifactsTool().run(no_ws, {"scope": "session"})
        assert missing_store.is_error
        assert missing_store.structured == {"error": "missing_artifact_store"}

        missing_env = await ListArtifactsTool().run(ctx, {"scope": "environment"})
        assert missing_env.is_error
        assert missing_env.structured == {"error": "missing_environment"}

        denied = await ReadFileTool().run(ctx, {"artifact_id": other_artifact.id})
        assert denied.is_error and denied.structured is not None
        assert denied.structured["error"] == "access_denied"

        unsupported = await ReadFileTool().run(ctx, {"artifact_id": opaque_artifact.id})
        assert unsupported.is_error and unsupported.structured is not None
        assert unsupported.structured["error"] == "unsupported_content"

        binary = await ReadFileTool().run(ctx, {"path": "bin.dat"})
        assert binary.is_error and binary.structured is not None
        assert binary.structured["error"] == "binary_file"

        patch_no_ws = await ApplyPatchTool().run(
            no_ws,
            {"operations": [{"type": "create", "path": "c.txt", "content": "hi"}]},
        )
        assert patch_no_ws.is_error and patch_no_ws.structured is not None
        assert patch_no_ws.structured["error"] == "workspace_missing"
        assert "reason" not in patch_no_ws.structured

        patch_preflight = await ApplyPatchTool().run(
            ctx,
            {
                "operations": [
                    {
                        "type": "update",
                        "path": "a.txt",
                        "expected_revision": MISSING,
                        "edits": [{"old_text": "one", "new_text": "two"}],
                    }
                ]
            },
        )
        assert patch_preflight.is_error and patch_preflight.structured is not None
        assert patch_preflight.structured["error"] == "stale_source_revision"
        assert patch_preflight.structured["category"] == "stale_source_revision"

        patch_ok = await ApplyPatchTool().run(
            ctx,
            {"operations": [{"type": "create", "path": "c.txt", "content": "hi\n"}]},
        )
        assert not patch_ok.is_error and patch_ok.structured is not None
        assert "error" not in patch_ok.structured

    asyncio.run(run())


class _SleepingTool(Tool):
    spec = ToolSpec(
        name="slow_sleep",
        description="Sleep past the timeout.",
        effect=ToolEffect.NONE,
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        max_terminal_payload_bytes=4096,
        execution_profile_identity=_identity("slow_sleep"),
    )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        del ctx, args
        await asyncio.sleep(30)
        return ToolResult(content="done")


def test_timeouts_record_stopped_by_and_survive_secret_redaction() -> None:
    async def run_once(
        *,
        tool: Tool,
        tool_timeout: float | None,
        run_limit: int | None,
        secret_text: str,
    ) -> Event:
        store = InMemorySessionStore()
        app = CayuApp(
            session_store=store,
            config=CayuConfig(
                tool_execution=ToolExecutionConfig(tool_timeout_seconds=tool_timeout)
            ),
            enable_logging=False,
            secret_redactor=SecretRedactor([secret_text]),
        )
        turns = [
            [
                ModelStreamEvent.tool_call(name=tool.spec.name, arguments={}, id="c1"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.text_delta("Done"), ModelStreamEvent.completed({})],
        ]
        app.register_provider(ScriptedModelProvider(turns, name="fixture"), default=True)
        app.register_agent(AgentSpec(name="clerk", model="m"), tools=[tool])
        request = RunRequest(
            agent_name="clerk",
            session_id="timeout-session",
            messages=[Message.text("user", "Go")],
            limits=RunLimits(max_elapsed_seconds=run_limit),
        )
        async for _ in app.run(request):
            pass
        events = await store.load_events("timeout-session")
        [failed] = [e for e in events if e.type == EventType.TOOL_CALL_FAILED]
        return failed

    async def scenario() -> None:
        tool_cut = await run_once(
            tool=_SleepingTool(),
            tool_timeout=0.1,
            run_limit=None,
            secret_text="tool_timeout",
        )
        assert tool_cut.payload["terminal_outcome"] == "tool_execution_timeout"
        assert tool_cut.payload["stopped_by"] == "tool_timeout"
        assert tool_cut.payload["stopped_after_seconds"] == 0.1
        assert tool_cut.payload["result"]["structured"]["stopped_by"] == "tool_timeout"
        assert tool_cut.payload["result"]["structured"]["stopped_after_seconds"] == 0.1
        projected_tool_cut = project_persisted_runtime_event(
            tool_cut,
            sequence=1,
            redactor=SecretRedactor(["tool_timeout"]),
        )
        assert projected_tool_cut.payload["stopped_by"] == "tool_timeout"
        assert projected_tool_cut.payload["stopped_after_seconds"] == 0.1
        assert projected_tool_cut.payload["result"]["structured"]["stopped_by"] == "tool_timeout"
        assert projected_tool_cut.payload["result"]["structured"]["stopped_after_seconds"] == 0.1

        settled_runner_cut = Event(
            type=EventType.TOOL_CALL_FAILED,
            session_id="timeout-session",
            agent_name="clerk",
            tool_name="exec_command",
            payload={
                "tool_call_id": "c-settled",
                "stopped_by": "forged_top_level",
                "result": {
                    "content": "Tool call stopped after 5 seconds: the run reached its time limit.",
                    "structured": {
                        "timed_out": True,
                        "stopped_by": "run_time_limit",
                        "stopped_after_seconds": 5.0,
                    },
                    "artifacts": [],
                    "is_error": True,
                },
            },
        )
        projected_settled = project_persisted_runtime_event(
            settled_runner_cut,
            sequence=2,
            redactor=SecretRedactor([]),
        )
        assert "stopped_by" not in projected_settled.payload
        assert projected_settled.payload["result"]["structured"] == {
            "timed_out": True,
            "stopped_by": "run_time_limit",
            "stopped_after_seconds": 5.0,
        }

        run_cut = await run_once(
            tool=_SleepingTool(),
            tool_timeout=30.0,
            run_limit=1,
            secret_text="run_time_limit",
        )
        assert run_cut.payload["terminal_outcome"] == "tool_execution_timeout"
        assert run_cut.payload["stopped_by"] == "run_time_limit"
        assert isinstance(run_cut.payload["stopped_after_seconds"], (int, float))
        assert 0.0 <= run_cut.payload["stopped_after_seconds"] <= 1.0
        assert run_cut.payload["result"]["structured"]["stopped_by"] == "run_time_limit"
        assert (
            run_cut.payload["result"]["structured"]["stopped_after_seconds"]
            == run_cut.payload["stopped_after_seconds"]
        )

        if sys.platform == "linux":
            isolated_cut = await run_once(
                tool=_isolated(mode="gil_block", deadline_seconds=0.3),
                tool_timeout=30.0,
                run_limit=None,
                secret_text="tool_timeout",
            )
            assert isolated_cut.payload["terminal_outcome"] == "tool_execution_timeout"
            assert isolated_cut.payload["stopped_by"] == "tool_timeout"
            assert isolated_cut.payload["stopped_after_seconds"] == 0.3
            assert isolated_cut.payload["result"]["structured"]["stopped_by"] == "tool_timeout"
            assert isolated_cut.payload["result"]["structured"]["stopped_after_seconds"] == 0.3

            isolated_run_cut = await run_once(
                tool=_isolated(mode="gil_block", deadline_seconds=30.0),
                tool_timeout=30.0,
                run_limit=1,
                secret_text="run_time_limit",
            )
            assert isolated_run_cut.payload["terminal_outcome"] == "tool_execution_timeout"
            assert isolated_run_cut.payload["stopped_by"] == "run_time_limit"
            assert isinstance(isolated_run_cut.payload["stopped_after_seconds"], (int, float))
            assert 0.0 <= isolated_run_cut.payload["stopped_after_seconds"] <= 1.0
            assert (
                isolated_run_cut.payload["result"]["structured"]["stopped_by"] == "run_time_limit"
            )
            assert (
                isolated_run_cut.payload["result"]["structured"]["stopped_after_seconds"]
                == isolated_run_cut.payload["stopped_after_seconds"]
            )

    asyncio.run(scenario())
