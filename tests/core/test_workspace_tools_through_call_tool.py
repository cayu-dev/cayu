"""Each shipped tool that changes a workspace, called by name and through ``call_tool``.

How the model reached the tool (its own name, a search, a grant) must not change how the call
ends, whatever the workspace capture around it can record.
"""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_tool_failure_owner_runs import PROFILE, _Breakable

import cayu
from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu._event_schema import _TARGETED_TOOL_INVOCATION_PUBLIC_AUTHORITY_KEYS
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.artifacts.local import LocalArtifactStore
from cayu.configuration import CayuConfig, ToolExecutionConfig
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.bindings import DeterministicWorkspaceBinding
from cayu.events import Event
from cayu.observability.hooks import BeforeToolCallDecision, RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.providers.base import ModelProvider, ModelRequest
from cayu.runners.base import ExecCommand, ExecResult
from cayu.runners.local import LocalRunner
from cayu.runtime._tool_invocation.context import _TARGETED_TOOL_INVOCATION_PAYLOAD_FIELDS
from cayu.runtime._tool_round_staging import _ToolRoundPublicationCoordinator
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tools import (
    AlwaysRequireApprovalToolPolicy,
    ApplyPatchTool,
    DeleteFileTool,
    EditFileTool,
    ExecCommandTool,
    NamedCheck,
    RunCheckTool,
    StaticToolExposurePolicy,
    TargetedToolGrant,
    Tool,
    ToolContext,
    WriteFileTool,
)
from cayu.tools.commands import (
    CommandPolicy,
    CommandPolicyDecision,
    CommandPolicyResult,
    CommandRequest,
)
from cayu.tools.structured_commands import RunCommandTool
from cayu.workspaces.local import LocalWorkspace

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the commands are POSIX ones")

REVISION = "sha256:9834876dcfb05cb167a5c24953eba58c4ac89b1adf57f28f2f9d09af107ee8f0"
INVOCATION_FIELDS = frozenset(_TARGETED_TOOL_INVOCATION_PAYLOAD_FIELDS)


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:call-tool:{name}", behavior_version="1", implementation_version="1"
    )


class Allow(CommandPolicy):
    async def evaluate(self, ctx: ToolContext, request: CommandRequest) -> CommandPolicyResult:
        return CommandPolicyResult(decision=CommandPolicyDecision.ALLOW)


def _checks() -> RunCheckTool:
    checks = [
        NamedCheck(
            name=name,
            description="Write a file.",
            command=ExecCommand.process("cp", "a.txt", f"{name}.txt"),
            execution_profile_identity=_identity(name),
        )
        for name in ("one", "two")
    ]
    return RunCheckTool(checks=checks, command_policy=Allow())


def _edit(new: str) -> dict[str, Any]:
    edits = [{"old_text": "aaa", "new_text": new}]
    return {"path": "a.txt", "edits": edits, "expected_revision": REVISION}


def _create(content: str) -> dict[str, Any]:
    return {"operations": [{"type": "create", "path": "new.txt", "content": content}]}


# Each tool, what the model asks, and what a hook turns that into.
TOOLS: dict[str, tuple[Callable[[], Tool], dict[str, Any], dict[str, Any]]] = {
    "write_file": (
        WriteFileTool,
        {"path": "new.txt", "content": "new", "mode": "create"},
        {"path": "new.txt", "content": "changed", "mode": "create"},
    ),
    "edit_file": (EditFileTool, _edit("bbb"), _edit("ccc")),
    "delete_file": (
        DeleteFileTool,
        {"path": "a.txt", "expected_revision": REVISION},
        {"path": "b.txt", "expected_revision": REVISION},
    ),
    "apply_patch": (ApplyPatchTool, _create("new\n"), _create("changed\n")),
    "exec_command": (
        ExecCommandTool,
        {"shell": "echo ran > out.txt; exit 3"},
        {"shell": "echo changed > out.txt"},
    ),
    "run_check": (_checks, {"check": "one"}, {"check": "two"}),
    "run_command": (
        lambda: RunCommandTool(toolchain_profile=PROFILE),
        {"selector": "focused-test", "args": ["tests/test_one.py"]},
        {"selector": "focused-test", "args": ["tests/test_two.py"]},
    ),
}


class Disk(LocalWorkspace):
    """Finishes a change and then, when told to, does not come back."""

    done: asyncio.Event | None = None

    async def _done(self, result: Any) -> Any:
        if self.done is not None:
            self.done.set()
            await asyncio.sleep(60)
        return result

    async def create_bytes(self, *args: Any, **options: Any) -> Any:
        return await self._done(await super().create_bytes(*args, **options))

    async def replace_bytes(self, *args: Any, **options: Any) -> Any:
        return await self._done(await super().replace_bytes(*args, **options))

    async def delete_if_revision(self, *args: Any, **options: Any) -> Any:
        return await self._done(await super().delete_if_revision(*args, **options))


class Commands(LocalRunner):
    """Finishes a command and then, when told to, does not come back."""

    done: asyncio.Event | None = None

    async def _exec(self, *args: Any, **options: Any) -> Any:
        result = await super()._exec(*args, **options)
        if self.done is not None:
            self.done.set()
            await asyncio.sleep(60)
        return result


class Admitted(_Breakable):
    """The runner ``run_command`` is admitted to: it changes a file and answers."""

    def __init__(self, root: Path) -> None:
        super().__init__(root, "run_command")
        self.root = root

    async def exec(self, command: ExecCommand, **options: Any) -> ExecResult:
        (self.root / "ran.txt").write_text("ran")
        self.returns = ExecResult(stdout="1 passed\n", exit_code=0)
        return await super().exec(command, **options)


class Unreadable(DeterministicWorkspaceBinding):
    """Sees the workspace before the call and can't read it afterwards."""

    def __init__(self) -> None:
        super().__init__()
        self.seen = 0

    async def observe_revision(self, bound: Any) -> Any:
        self.seen += 1
        if self.seen > 1:
            raise OSError("The workspace can't be read.")
        return await super().observe_revision(bound)


CAPTURES: dict[str, Callable[[], Any]] = {
    "observed": DeterministicWorkspaceBinding,
    "off": lambda: None,
    "failing": Unreadable,
}


class Change(RuntimeHook):
    execution_profile_identity = _identity("change")

    def __init__(self, tool: str, arguments: dict[str, Any]) -> None:
        self.tool, self.arguments = tool, arguments

    async def before_tool_call(self, context: Any) -> BeforeToolCallDecision | None:
        if context.tool_name != self.tool:
            return None
        return BeforeToolCallDecision(action="proceed_modified", modified_arguments=self.arguments)


class Model(ModelProvider):
    """Calls one tool: by its name, or by the reference a search or a grant gave."""

    name = "scripted"
    execution_profile_identity = _identity("model")

    def __init__(self, tool: str, arguments: dict[str, Any], route: str, app: CayuApp) -> None:
        self.tool, self.arguments, self.route, self.app = tool, arguments, route, app
        self.turns = ["search", "call"] if route == "discovery" else ["call"]

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        turn = self.turns.pop(0) if self.turns else None
        if turn is None:
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})
            return
        name, arguments = self.tool, self.arguments
        if turn == "search":
            name, arguments = "search_tools", {"query": self.tool}
        elif self.route != "direct":
            arguments = {"tool_ref": await self._reference(request), "arguments": arguments}
            name = "call_tool"
        yield ModelStreamEvent.tool_call(id=f"c-{turn}", name=name, arguments=arguments)
        yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})

    async def _reference(self, request: ModelRequest) -> str:
        if self.route == "grant":
            [grant] = await self.app.session_store.list_targeted_tool_grants("s")
            return grant.tool_ref
        [reference] = [
            match["tool_ref"]
            for message in request.messages
            if message.role == "tool"
            for part in message.content
            for match in (part.structured or {}).get("matches", ())
            if match["name"] == self.tool
        ]
        return reference


NOTHING_BY_NAME = StaticToolExposurePolicy(profile_id="none", tools=())
ROUTES: dict[str, dict[str, Any]] = {
    "direct": {},
    "discovery": {
        "tool_discovery_mode": "search_tools",
        "tool_exposure_policy": NOTHING_BY_NAME,
    },
    "grant": {"targeted_tool_mode": "call_tool", "tool_exposure_policy": NOTHING_BY_NAME},
}
SITUATIONS = (
    "plain",
    "approved",
    "changed by a hook",
    "timed out",
    "cancelled",
)
GRANT_EVENTS = {
    EventType.TARGETED_TOOL_GRANT_ISSUED,
    EventType.TARGETED_TOOL_GRANT_RECONSTRUCTED,
    EventType.TARGETED_TOOL_REFERENCE_CONSUMED,
    EventType.TARGETED_TOOL_REFERENCE_REJOINED,
}
# Ids, clocks and what is computed from them.
VARYING = {
    "artifact",
    "attempt_id",
    "command_id",
    "docker_tool_requirements_identity",
    "duration_ms",
    "elapsed_ms",
    "ended_at",
    "execution_profile_fingerprint",
    "finished_at",
    "idempotency_key",
    "model_attempt_id",
    "model_step_id",
    "patch_id",
    "runner_operation",
    "runner_terminal_identity",
    "started_at",
    "tool_call_id",
    "tool_call_identity",
    "tool_round_id",
}


def _same(value: Any, root: Path) -> Any:
    if isinstance(value, dict):
        return {key: _same(item, root) for key, item in value.items() if key not in VARYING}
    if isinstance(value, list):
        return [_same(item, root) for item in value]
    return value.replace(str(root), "<root>") if isinstance(value, str) else value


async def _outcome(
    root: Path, tool: str, route: str, situation: str = "plain", capture: str = "observed"
) -> dict[str, Any]:
    make, asked, changed = TOOLS[tool]
    home = root / "home"
    (home / "tests").mkdir(parents=True)
    for name in ("a.txt", "b.txt"):
        (home / name).write_text("aaa")
    (home / "uv.lock").write_bytes(b"locked\n")
    for name in ("one", "two"):
        (home / f"tests/test_{name}.py").write_text("")
    disk = Disk(home, workspace_id="home")
    commands = Admitted(home) if tool == "run_command" else Commands(home)
    done = asyncio.Event()
    if situation in {"timed out", "cancelled"}:
        disk.done = commands.done = done
    config = CayuConfig(
        tool_execution=ToolExecutionConfig(
            tool_timeout_seconds=2 if situation == "timed out" else None
        )
    )
    app = CayuApp(config=config, enable_logging=False)
    app.register_provider(Model(tool, asked, route, app), default=True)
    environment = Environment(
        EnvironmentSpec(name="local", execution_profile_identity=_identity("environment")),
        workspace=disk,
        runner=commands,
        binding=CAPTURES[capture](),
        artifact_store=LocalArtifactStore(root / "artifacts"),
    )
    app.register_environment(environment, default=True)
    options = dict(ROUTES[route])
    if situation == "approved":
        options["tool_policy"] = AlwaysRequireApprovalToolPolicy(tools={tool})
    if situation == "changed by a hook":
        options["runtime_hooks"] = [Change(tool, changed)]
    app.register_agent(AgentSpec(name="a", model="m"), tools=[make()], **options)
    grant = TargetedToolGrant(
        request_id="g", tool_id=f"cayu:{tool}", max_calls=1, lifetime_seconds=600
    )
    request = RunRequest(
        agent_name="a",
        session_id="s",
        messages=[Message.text("user", "go")],
        tool_grants=(grant,) if route == "grant" else (),
    )

    async def interrupt() -> None:
        await done.wait()
        async for _ in app.interrupt_session(InterruptSessionRequest(session_id="s")):
            pass

    stop = None
    async for event in app.run(request):
        if (
            situation == "cancelled"
            and event.type is EventType.TOOL_CALL_STARTED
            and event.tool_name == tool
        ):
            stop = asyncio.create_task(interrupt())
    if stop is not None:
        await stop
        await app.drain_background_interruptions()
    if situation == "approved":
        [pending] = [
            event
            for event in await app.session_store.load_events("s")
            if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
        ]
        decision = ToolApprovalRequest(
            session_id="s",
            approval_id=pending.payload["approval"]["approval_id"],
            tool_round_id=pending.payload["tool_round_id"],
            tool_call_id=pending.payload["tool_call_id"],
            decision=ToolApprovalDecision.APPROVE,
        )
        async for _ in app.resolve_tool_approval(decision):
            pass
    return _seen(await app.session_store.load_events("s"), tool, route, home)


def _seen(events: list[Event], tool: str, route: str, home: Path) -> dict[str, Any]:
    ends = {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
    own = [event for event in events if event.tool_name == tool]
    ended = [event for event in own if event.type in ends]
    expected = frozenset() if route == "direct" else INVOCATION_FIELDS
    for event in own:
        if event.type in {EventType.TOOL_CALL_STARTED, *ends}:
            # Every event of the call names the grant and the use it ran under.
            assert INVOCATION_FIELDS & event.payload.keys() == expected, event.type
    return {
        "events": [event.type for event in own if event.type not in GRANT_EVENTS],
        "capture": [e.payload.get("workspace_mutation_capture_status") for e in ended],
        "evidence": [
            [path["path"] for path in event.payload.get("paths", ())]
            for event in events
            if event.type is EventType.WORKSPACE_MUTATION_RECORDED
        ],
        "result": _same([event.payload["result"] for event in ended], home),
        "session": events[-1].type,
        "error": events[-1].payload.get("error"),
        "files": {
            str(path.relative_to(home)): path.read_text()
            for path in home.rglob("*")
            if path.is_file()
        },
    }


def _ends_alike(root: Path, tool: str, situation: str, capture: str) -> dict[str, Any]:
    """How the call ends, which is the same however the model reached the tool."""

    async def each() -> dict[str, dict[str, Any]]:
        return {
            route: await _outcome(root / route, tool, route, situation, capture) for route in ROUTES
        }

    seen = asyncio.run(each())
    assert seen["discovery"] == seen["direct"]
    assert seen["grant"] == seen["direct"]
    return seen["direct"]


def test_every_shipped_tool_that_changes_a_workspace_is_here() -> None:
    shipped = {
        ast.literal_eval(option.value)
        for path in Path(cayu.__file__).parent.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call)
        and any(
            keyword.arg == "workspace_mutation" and ast.unparse(keyword.value) == "True"
            for keyword in node.keywords
        )
        for option in node.keywords
        if option.arg == "name" and isinstance(option.value, ast.Constant)
    }
    assert shipped == TOOLS.keys()


def test_what_names_a_call_is_what_the_event_schema_publishes() -> None:
    assert INVOCATION_FIELDS == _TARGETED_TOOL_INVOCATION_PUBLIC_AUTHORITY_KEYS


@pytest.mark.parametrize("capture", CAPTURES)
@pytest.mark.parametrize("tool", TOOLS)
def test_a_call_through_call_tool_ends_as_the_direct_one(
    tmp_path: Path, tool: str, capture: str
) -> None:
    direct = _ends_alike(tmp_path, tool, "plain", capture)
    assert direct["session"] is EventType.SESSION_COMPLETED
    assert direct["capture"] == ["recorded"]


@pytest.mark.parametrize("situation", SITUATIONS[1:])
@pytest.mark.parametrize("tool", ["write_file", "exec_command"])
def test_what_happens_to_the_call_in_between_changes_nothing(
    tmp_path: Path, tool: str, situation: str
) -> None:
    direct = _ends_alike(tmp_path, tool, situation, "observed")
    # A tool that is stopped after its change leaves an outcome nobody knows.
    stopped = situation in {"timed out", "cancelled"}
    assert (EventType.TOOL_EFFECT_OUTCOME_UNKNOWN in direct["events"]) is stopped
    ends = EventType.SESSION_INTERRUPTED if stopped else EventType.SESSION_COMPLETED
    assert direct["session"] is ends


@pytest.mark.parametrize("route", ROUTES)
def test_a_capture_that_changes_the_outcome_is_refused(
    tmp_path: Path, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _ToolRoundPublicationCoordinator.record_workspace_capture

    async def rewrites(self: Any, event: Event) -> Event:
        payload = json.loads(json.dumps(event.payload))
        payload["result"]["content"] = "Something else."
        return await record(self, event.model_copy(update={"payload": payload}))

    monkeypatch.setattr(_ToolRoundPublicationCoordinator, "record_workspace_capture", rewrites)
    ended = asyncio.run(_outcome(tmp_path, "write_file", route))
    assert ended["session"] is EventType.SESSION_FAILED
    assert ended["error"] == "Workspace capture changed the authoritative tool outcome."
    assert ended["result"] == []
