"""Each tool Cayu ships for a place, called by the model and run by another tool.

The direct call works in the session's own workspace and the other one in a place with the same
files. Under the same policy, hook, taint and discovery both must end the same way. What may
differ is what ``docs/runtime-contracts.md`` says: a refusal is an error result of the outer
tool's call, and a person can't be asked, so a call that would wait for one is refused.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import re
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_tool_failure_owner_runs import PROFILE as NARROW
from tests.core.test_tool_failure_owner_runs import _admitted, _Breakable

import cayu
from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.artifacts.local import LocalArtifactStore
from cayu.environments import CodingToolchainProfile
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.events import Event
from cayu.observability.hooks import BeforeToolCallDecision, RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.providers.base import ModelProvider, ModelRequest
from cayu.runners.base import ExecCommand, ExecResult, Runner
from cayu.runners.local import LocalRunner
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.tools import (
    AlwaysRequireApprovalToolPolicy,
    ApplyPatchTool,
    DeleteFileTool,
    EditFileTool,
    ExecCommandTool,
    GitChangesTool,
    ListFilesTool,
    NamedCheck,
    ReadFileTool,
    RunCheckTool,
    SearchTextTool,
    StaticToolExposurePolicy,
    StaticToolPolicy,
    TaintAwareToolPolicy,
    TargetedToolGrant,
    Tool,
    ToolContext,
    ToolEffect,
    ToolPlace,
    ToolPolicyDecision,
    ToolResult,
    ToolSpec,
    WriteFileTool,
)
from cayu.tools._terminal_bounds import tool_result_payload_bytes
from cayu.tools.commands import (
    CommandPolicy,
    CommandPolicyDecision,
    CommandPolicyResult,
    CommandRequest,
)
from cayu.tools.structured_commands import RunCommandTool
from cayu.workspaces.local import LocalWorkspace

REVISION = "sha256:9834876dcfb05cb167a5c24953eba58c4ac89b1adf57f28f2f9d09af107ee8f0"


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:match:{name}", behavior_version="1", implementation_version="1"
    )


def _check(*command: str) -> NamedCheck:
    return NamedCheck(
        name="list",
        description="List the files.",
        command=ExecCommand.process(*command),
        execution_profile_identity=_identity("list"),
    )


class Listing(CommandPolicy):
    async def evaluate(self, ctx: ToolContext, request: CommandRequest) -> CommandPolicyResult:
        return CommandPolicyResult(decision=CommandPolicyDecision.ALLOW)


# As much output as a profile may show.
PROFILE = CodingToolchainProfile(
    **{
        **{name: getattr(NARROW, name) for name in NARROW.model_fields_set},
        "command_authorities": tuple(
            authority.model_copy(update={"max_model_output_bytes": 50_000})
            for authority in NARROW.command_authorities
        ),
        "result_publication_max_bytes": 200_000,
    }
)
EDIT = {"old_text": "aaa", "new_text": "bbb"}
# Each tool, what it is asked, and whether it can change the workspace.
TOOLS: dict[str, tuple[Callable[[], Tool], dict[str, Any]]] = {
    "read_file": (ReadFileTool, {"path": "a.txt"}),
    "list_files": (ListFilesTool, {}),
    "search_text": (SearchTextTool, {"pattern": "a+"}),
    "git_changes": (GitChangesTool, {"mode": "summary"}),
    "write_file": (WriteFileTool, {"path": "new.txt", "content": "new", "mode": "create"}),
    "edit_file": (EditFileTool, {"path": "a.txt", "edits": [EDIT], "expected_revision": REVISION}),
    "delete_file": (DeleteFileTool, {"path": "a.txt", "expected_revision": REVISION}),
    "apply_patch": (
        ApplyPatchTool,
        {"operations": [{"type": "create", "path": "big.txt", "content": "line\n" * 20_000}]},
    ),
    "exec_command": (ExecCommandTool, {"shell": "cat a.txt; echo ran > out.txt; exit 3"}),
    "run_check": (
        lambda: RunCheckTool(checks=[_check("ls")], command_policy=Listing()),
        {"check": "list"},
    ),
    "run_command": (
        lambda: RunCommandTool(toolchain_profile=PROFILE),
        {"selector": "focused-test", "args": ["tests/test_one.py"]},
    ),
}


SMALL = 64 * 1024
LARGE = "".join(f"{number:07}\n" for number in range(20_000))  # 160 kB
REVISION_OF_LARGE = f"sha256:{hashlib.sha256(LARGE.encode()).hexdigest()}"
AT_LARGE = {"path": "large.txt", "expected_revision": REVISION_OF_LARGE}
# Each tool again, made with a bound of its own and asked for as much as it can say.
LARGE_CALLS: dict[str, tuple[Callable[..., Tool], dict[str, Any]]] = {
    "read_file": (ReadFileTool, {"path": "large.txt"}),
    "list_files": (ListFilesTool, {"limit": 1000, "max_result_bytes": 200_000}),
    "search_text": (
        partial(SearchTextTool, max_result_bytes=2 * SMALL),
        {"pattern": "wide", "mode": "content", "limit": 500},
    ),
    "git_changes": (GitChangesTool, {"mode": "diff", "max_result_bytes": 200_000}),
    "write_file": (WriteFileTool, {**AT_LARGE, "content": LARGE + "more", "mode": "overwrite"}),
    "edit_file": (
        EditFileTool,
        {
            **AT_LARGE,
            "edits": [
                {"old_text": f"{line:07}\n", "new_text": f"{line:07}!\n"} for line in range(50)
            ],
        },
    ),
    "delete_file": (DeleteFileTool, AT_LARGE),
    "apply_patch": (
        ApplyPatchTool,
        {
            "operations": [
                {"type": "create", "path": f"{number:0200}", "content": LARGE[:40_000]}
                for number in range(3)
            ]
        },
    ),
    "exec_command": (
        ExecCommandTool,
        {"shell": "cat large.txt; cat large.txt >&2", "max_output_bytes": SMALL},
    ),
    "run_check": (
        lambda **bound: RunCheckTool(
            checks=[_check("cat", "large.txt")],
            command_policy=Listing(),
            max_model_output_bytes=SMALL,
            **bound,
        ),
        {"check": "list"},
    ),
    "run_command": (
        lambda **bound: RunCommandTool(toolchain_profile=PROFILE, **bound),
        {"selector": "focused-test", "args": ["tests/test_one.py"]},
    ),
}
# These answer with a short record, whatever they are asked.
SHORT = {"write_file", "edit_file", "delete_file"}


class Admitted(_Breakable):
    """A runner with the evidence ``run_command`` asks for, which answers its command."""

    def __init__(self, root: Path, stdout: str, stderr: str) -> None:
        super().__init__(root, "run_command")
        self.returns = ExecResult(stdout=stdout, stderr=stderr, exit_code=0)
        self.root = root

    def execution_admission_candidate(self) -> Any:
        return _admitted(profile=PROFILE)

    @property
    def resource_key(self) -> tuple[object, ...]:
        return ("local", str(self.root))


def _runner(tool: str, root: Path, said: tuple[str, str]) -> Runner:
    return Admitted(root, *said) if tool == "run_command" else LocalRunner(root)


class Hook(RuntimeHook):
    execution_profile_identity = _identity("hook")

    def __init__(self, tool: str, decision: BeforeToolCallDecision) -> None:
        self.tool = tool
        self.decision = decision

    async def before_tool_call(self, context: Any) -> BeforeToolCallDecision | None:
        return self.decision if context.tool_name == self.tool else None


class After(Tool):
    """The call that follows, which a taint policy may protect."""

    runs_in_place = True

    def __init__(self) -> None:
        self.ran = 0
        super().__init__(
            ToolSpec(
                name="after",
                description="Ends the work.",
                input_schema={"type": "object"},
                effect=ToolEffect.NONE,
                execution_profile_identity=_identity("after"),
            )
        )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.ran += 1
        return ToolResult(content="after")


class Outer(Tool):
    """Runs the tool in the place, then ``after``, and returns the first result as its own."""

    def __init__(
        self,
        inner: Tool,
        after: After,
        arguments: dict[str, Any],
        place: Any,
        bound: int | None = None,
    ) -> None:
        self.runs_tools = (inner, after)
        self.asked = (inner.name, arguments)
        self.place = place
        super().__init__(
            ToolSpec(
                name="outer",
                description="Work on a copy.",
                input_schema={"type": "object"},
                effect=inner.spec.effect,
                parallel_safe=False,
                execution_requirements=inner.spec.execution_requirements,
                max_terminal_payload_bytes=bound,
                execution_profile_identity=_identity("outer"),
            )
        )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        name, arguments = self.asked
        result = await ctx.tools.run(name, arguments, at=self.place, key="first")
        await ctx.tools.run("after", {}, at=self.place, key="after")
        return result


class Model(ModelProvider):
    """Calls each tool in a turn of its own: by name, or by a reference a search or a grant gave."""

    name = "scripted"
    execution_profile_identity = _identity("model")

    def __init__(self, calls: list[tuple[str, dict[str, Any]]], *, search: bool) -> None:
        self.turns = [
            turn
            for call in calls
            for turn in ([("search", call)] if search else []) + [("call", call)]
        ]
        self.search = search
        #: Set when the request granted each call.
        self.app: CayuApp | None = None

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        if not self.turns:
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})
            return
        step, (name, arguments) = self.turns.pop(0)
        if step == "search":
            name, arguments = "search_tools", {"query": name}
        elif self.search:
            found = [
                match
                for message in request.messages
                if message.role == "tool"
                for part in message.content
                if part.type == "tool_result"
                for match in (part.structured or {}).get("matches", ())
                if match.get("name") == name
            ]
            reference = found[-1]["tool_ref"]
            name, arguments = "call_tool", {"tool_ref": reference, "arguments": arguments}
        elif self.app is not None:
            grants = await self.app.session_store.list_targeted_tool_grants("s")
            [reference] = [grant.tool_ref for grant in grants if grant.request_id == name]
            name, arguments = "call_tool", {"tool_ref": reference, "arguments": arguments}
        yield ModelStreamEvent.tool_call(id=f"c{len(self.turns)}", name=name, arguments=arguments)
        yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})


SYNTHETIC = ToolResult(content="from the hook", structured={"by": "hook"})
SETUPS: dict[str, Callable[[str], dict[str, Any]]] = {
    "plain": lambda tool: {},
    "discovered": lambda tool: {
        "tool_discovery_mode": "search_tools",
        "tool_exposure_policy": StaticToolExposurePolicy(profile_id="none", tools=()),
    },
    "granted": lambda tool: {
        "targeted_tool_mode": "call_tool",
        "tool_exposure_policy": StaticToolExposurePolicy(profile_id="none", tools=()),
    },
    "denied": lambda tool: {"tool_policy": StaticToolPolicy(deny=[tool])},
    "needs a person": lambda tool: {"tool_policy": AlwaysRequireApprovalToolPolicy(tools={tool})},
    "blocked by a hook": lambda tool: {
        "runtime_hooks": [
            Hook(tool, BeforeToolCallDecision(action="block", block_reason="Not today."))
        ]
    },
    "answered by a hook": lambda tool: {
        "runtime_hooks": [
            Hook(tool, BeforeToolCallDecision(action="short_circuit", synthetic_result=SYNTHETIC))
        ],
        "tool_policy": _taint(tool),
    },
    "taints the next": lambda tool: {"tool_policy": _taint(tool)},
}


def _taint(tool: str) -> TaintAwareToolPolicy:
    return TaintAwareToolPolicy(
        taint_sources={tool: ["outside"]},
        protected_tools={"after": ["outside"]},
        decision=ToolPolicyDecision.DENY,
    )


def _project(root: Path, large: bool = False) -> Path:
    (root / "tests").mkdir(parents=True)
    (root / "a.txt").write_text("aaa")
    (root / "uv.lock").write_bytes(b"locked\n")
    (root / "tests/test_one.py").write_text("")
    for arguments in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "base"],
    ):
        subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)
    (root / "tests/test_one.py").write_text("changed\n")
    if large:
        (root / "tests/test_one.py").write_text(LARGE)
        (root / "large.txt").write_text(LARGE)
        (root / "wide.txt").write_text(f"{'wide' * 60}\n" * 500)
        (root / "many").mkdir()
        for number in range(600):
            (root / "many" / f"{number:0200}").touch()
    return root


def _files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): path.read_text()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts
    }


# What differs between any two calls of two agents: ids, clocks and what is computed from them.
VARYING = {
    # Which call it was. A run's own key stays out of its result: the outer tool may return it.
    "idempotency_key",
    "model_attempt_id",
    "model_step_id",
    "tool_call_id",
    "tool_call_identity",
    "tool_round_id",
    "artifact",
    "attempt_id",
    "created_at",
    "command_id",
    "duration_ms",
    "elapsed_ms",
    "ended_at",
    "docker_tool_requirements_identity",
    "execution_profile_fingerprint",
    "finished_at",
    "patch_id",
    "started_at",
    "before_manifest_fingerprint",
    "after_manifest_fingerprint",
    "workspace_revision",
    # Only a call of the session keeps a journal its command can be recovered from.
    "runner_operation",
    "runner_terminal_identity",
}


def _same(value: Any, folder: Path) -> Any:
    if isinstance(value, dict):
        return {key: _same(item, folder) for key, item in value.items() if key not in VARYING}
    if isinstance(value, list):
        return [_same(item, folder) for item in value]
    if not isinstance(value, str):
        return value
    return re.sub(r"art_[0-9a-f]+", "<artifact>", value.replace(str(folder), "<folder>"))


def _differences(direct: Any, through: Any, where: str = "") -> list[str]:
    if isinstance(direct, dict) and isinstance(through, dict):
        keys = sorted({*direct, *through})
        return [
            found
            for key in keys
            for found in _differences(direct.get(key), through.get(key), f"{where}.{key}")
        ]
    # Python equality conflates JSON booleans with numbers.
    if type(direct) is type(through) and direct == through:
        return []
    return [f"{where}: {str(direct)[:200]!r} != {str(through)[:200]!r}"]


async def _outcome(
    root: Path, tool: str, setup: str, *, through: bool, bound: int | None = None
) -> dict[str, Any]:
    """``bound`` asks for a large result: a direct tool declares it, else the outer tool does."""

    make, arguments = TOOLS[tool]
    if bound is not None:
        make_large, arguments = LARGE_CALLS[tool]
        make = make_large if through else partial(make_large, max_terminal_payload_bytes=bound)
    options = SETUPS[setup](tool)
    large = bound is not None
    home = _project(root / "home", large)
    worked = _project(root / "place", large) if through else home
    after = After()
    said = (LARGE, LARGE) if large else ("1 passed\n", "")
    place = ToolPlace("copy", LocalWorkspace(worked), _runner(tool, worked, said))
    if through:
        tools: list[Tool] = [Outer(make(), after, arguments, place, bound)]
        calls = [("outer", {})]
    else:
        tools = [make(), after]
        calls = [(tool, arguments), ("after", {})]
    app = CayuApp(enable_logging=False)
    model = Model(calls, search=setup == "discovered")
    grants: tuple[TargetedToolGrant, ...] = ()
    if setup == "granted":
        model.app = app
        grants = tuple(
            TargetedToolGrant(
                request_id=name, tool_id=f"cayu:{name}", max_calls=1, lifetime_seconds=600
            )
            for name, _ in calls
        )
    app.register_provider(model, default=True)
    environment = Environment(
        EnvironmentSpec(name="local", execution_profile_identity=_identity("environment")),
        workspace=LocalWorkspace(home),
        runner=_runner(tool, home, said),
        artifact_store=LocalArtifactStore(root / "artifacts"),
    )
    app.register_environment(environment, default=True)
    app.register_agent(AgentSpec(name="a", model="m"), tools=tools, **options)
    messages = [Message.text("user", "go")]
    request = RunRequest(agent_name="a", session_id="s", messages=messages, tool_grants=grants)
    async for _ in app.run(request):
        pass
    events = await app.session_store.load_events("s")
    ended = _ending(events, tool, through=through)
    if through:
        assert _files(home) == _files(_project(root / "untouched", large))
    return {
        **ended,
        "files": _files(worked),
        "after": after.ran,
        "commands": sum(event.type is EventType.RUNNER_EXEC_COMPLETED for event in events),
        "result": _same(ended["result"], worked),
    }


def _ending(events: list[Event], tool: str, *, through: bool) -> dict[str, Any]:
    """Refused or not, and the result the model got, from the call's own events."""

    refusals = {EventType.TOOL_CALL_BLOCKED, EventType.TOOL_CALL_APPROVAL_REQUESTED}
    ends = {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED, *refusals}
    unknown = EventType.TOOL_EFFECT_OUTCOME_UNKNOWN
    called = "outer" if through else tool
    [end] = [e for e in events if e.tool_name == called and e.type in {*ends, unknown}][:1]
    refused = end.type in refusals
    if through:
        records = end.payload["places"]
        refused = any(record["tool"] == tool and record["refused"] for record in records)
    if refused:
        return {"refused": True, "result": None}
    result = end.payload.get("result")
    return {"refused": False, "result": result, "end": end.type.value}


def test_every_tool_that_runs_in_a_place_is_here() -> None:
    """Read from the source, so a tool this file does not import counts too."""

    shipped = set()
    for path in Path(cayu.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ClassDef) and any(
                isinstance(item, ast.Assign) and ast.unparse(item) == "runs_in_place = True"
                for item in node.body
            ):
                shipped.add(node.name)
    assert shipped == {type(make()).__name__ for make, _ in TOOLS.values()}


@pytest.mark.skipif(sys.platform == "win32", reason="the commands are POSIX ones")
@pytest.mark.parametrize("setup", SETUPS)
@pytest.mark.parametrize("tool", TOOLS)
def test_a_run_in_a_place_ends_as_the_direct_call_does(
    tmp_path: Path, tool: str, setup: str
) -> None:
    async def both() -> list[dict[str, Any]]:
        return [
            await _outcome(tmp_path / "direct", tool, setup, through=False),
            await _outcome(tmp_path / "through", tool, setup, through=True),
        ]

    direct, through = asyncio.run(both())
    refuses = setup in {"denied", "needs a person", "blocked by a hook"}
    assert direct["refused"] is refuses
    if setup == "needs a person":
        # The direct call waits for a person, so the model never got to the next one.
        direct["after"] = through["after"]
    assert _differences(direct, through) == []
    if not refuses and setup != "answered by a hook":
        assert direct["result"], "the tool did nothing, so there was nothing to compare"


@pytest.mark.skipif(sys.platform == "win32", reason="the commands are POSIX ones")
@pytest.mark.parametrize("tool", TOOLS)
def test_a_smaller_bound_of_the_outer_tool_is_the_tools_own(tmp_path: Path, tool: str) -> None:
    """A tool fits and pages its result for the outer tool as if it had declared that bound."""

    async def three() -> list[dict[str, Any]]:
        return [
            await _outcome(tmp_path / "direct", tool, "plain", through=False, bound=SMALL),
            await _outcome(tmp_path / "through", tool, "plain", through=True, bound=SMALL),
            await _outcome(tmp_path / "wide", tool, "plain", through=False, bound=1024 * 1024),
        ]

    direct, through, wide = asyncio.run(three())
    sizes = [tool_result_payload_bytes(ToolResult(**one["result"])) for one in (through, wide)]
    if tool == "run_command":
        # Only the direct call leaves room for the evidence its recovery would add.
        for one in (direct, through):
            for shown in (one["result"], one["result"]["structured"]):
                [shown.pop(name, None) for name in ("content", "stdout", "stderr")]
    assert _differences(direct, through) == []
    assert sizes[0] <= SMALL
    assert (sizes[1] > SMALL) is (tool not in SHORT), "the large result was not large"
