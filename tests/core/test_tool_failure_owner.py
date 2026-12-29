"""Whose fault a tool failure was, and that every failure code in the source has an owner."""

from __future__ import annotations

import ast
import asyncio
import builtins
import copy
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from typing import Any

import pytest

import cayu
from cayu.environments._dependency_install import DEPENDENCY_INSTALL_ERROR_CODES
from cayu.events import Event, EventType
from cayu.runners import ExecResult, _diagnostics
from cayu.runtime._isolated_tool_protocol import IsolatedToolChildErrorCode
from cayu.sessions import tool_failure_owner
from cayu.tools import ToolContext, ToolResult
from cayu.tools import _failure_owners as owners
from cayu.tools._terminal_controls import runtime_terminal_controls
from cayu.tools.browser import _BROWSER_FETCH_ERROR_CODES
from cayu.tools.browser_session import _ERROR_MESSAGES
from cayu.tools.patches import ApplyPatchTool
from cayu.tools.web_access import _SAFE_ACCESS_ERROR_CODES
from cayu.workspaces import LocalWorkspace
from cayu.workspaces._guest_guard import WorkspaceGuardOutputTruncatedError, _guard_status

ROOT = Path(cayu.__file__).parent
CODE = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")


def _failed(payload: dict[str, Any], *, blocked: bool = False) -> str:
    kind = EventType.TOOL_CALL_BLOCKED if blocked else EventType.TOOL_CALL_FAILED
    return tool_failure_owner(Event(type=kind, session_id="s", tool_name="t", payload=payload))


def _raised(*names: str, **evidence: Any) -> dict[str, Any]:
    failure = {"classification": "failure", "exception_types": list(names), "truncated": False}
    return {
        "terminal_outcome": "tool_execution_error",
        "failure_evidence": failure | evidence,
        "result": {"content": "RunnerUnavailableError: text is never read", "is_error": True},
    }


def _returned(**structured: Any) -> dict[str, Any]:
    return {"result": {"content": "failed", "structured": structured, "is_error": True}}


@pytest.mark.parametrize(
    ("payload", "owner"),
    [
        (_raised("ValueError", "SandboxLeaseLostError"), "platform"),
        (_raised("KeyError"), "agent"),
        # The cause, or a type that didn't fit the evidence, may be somebody else's.
        (_raised("KeyError", "ConnectionError"), "unknown"),
        (_raised("KeyError", truncated=True), "unknown"),
        # A runner, workspace or store raises these too, and the event doesn't say who did.
        (_raised("NotImplementedError"), "unknown"),
        (_raised("RuntimeError"), "unknown"),
        (_raised("OrdersApiError"), "unknown"),
        (_raised("TimeoutError", classification="timeout"), "unknown"),
        (_raised("CancelledError", classification="interruption"), "unknown"),
        (_raised("RunnerClosedError") | {"interrupted": True}, "unknown"),
        # What a tool says when no runner was configured.
        (_returned(error="runner_unavailable"), "unknown"),
        (
            _returned(
                error="output_publication_incomplete",
                exit_code_admitted=True,
                output_artifact_status="unavailable",
            ),
            "unknown",
        ),
        (
            _returned(
                error="output_publication_incomplete",
                exit_code_admitted=False,
                output_artifact_status="failed",
            ),
            "unknown",
        ),
        (_returned(error="invalid_arguments"), "agent"),
        (_returned(reason="overlapping_edits"), "agent"),
        (_returned(outcome="failed", failure_category="durable_journal_unavailable"), "platform"),
        (_returned(outcome="failed", failure_category="operation_failed"), "unknown"),
        (_returned(error="http_status"), "unknown"),
        (_returned(error="search_failed"), "unknown"),
        (_returned(error="orders_api_down"), "unknown"),
        (_returned(error="The order was not found."), "unknown"),
        (_returned(error="runner_execution_failed", timed_out=True), "unknown"),
        (
            _returned(
                error="runner_execution_failed",
                diagnostic={"error_type": "SubprocessLaunchRefused"},
            ),
            "agent",
        ),
        # What an MCP server says about itself is nested, so it can't claim one of these codes.
        (_returned(mcp_structured_content={"error": "runner_unavailable"}), "unknown"),
        ({"isolated_tool_failure_code": "spawn_failed"}, "platform"),
        ({"isolated_tool_failure_code": "child_factory_import_failed"}, "agent"),
        ({"isolated_tool_failure_code": "hard_process_deadline_exceeded"}, "unknown"),
        (
            {"terminal_outcome": "invalid_tool_output", "durable_value_error_code": "too_large"},
            "agent",
        ),
        ({"terminal_outcome": "invalid_tool_output"}, "unknown"),
        ({"blocked_by": "targeted_tool_gateway", "reason": "malformed"}, "agent"),
        ({"blocked_by": "targeted_tool_gateway", "reason": "expired"}, "unknown"),
        ({"reason": "limit_reached", "limit": "tool_calls"}, "unknown"),
        ({}, "unknown"),
        (
            {"failure_evidence": "x", "result": [], "blocked_by": 3, "reason": {}},
            "unknown",
        ),
    ],
)
def test_the_owner_comes_from_structured_evidence(payload: dict[str, Any], owner: str) -> None:
    assert _failed(payload) == owner


@pytest.mark.parametrize(
    ("payload", "owner"),
    [
        ({"denied_by": "tool_policy", "metadata": {"reason": "invalid_arguments"}}, "agent"),
        ({"blocked_by": "tool_exposure"}, "agent"),
        ({"denied_by": "tool_policy", "reason": "Not on this branch."}, "unknown"),
        ({"denied_by": "command_policy"}, "unknown"),
        ({"blocked_by": "before_tool_call_hook"}, "unknown"),
        ({"blocked_by": "loop_policy"}, "unknown"),
        ({"blocked_by": "operator_stop"}, "unknown"),
        ({"blocked_by": "a_rule_added_later"}, "unknown"),
    ],
)
def test_a_rule_that_refuses_a_call_is_nobodys_fault(payload: dict[str, Any], owner: str) -> None:
    assert _failed(payload, blocked=True) == owner


def test_a_patch_that_cannot_apply_is_the_agents(tmp_path: Path) -> None:
    edits = [{"old_text": "ab", "new_text": "x"}, {"old_text": "bc", "new_text": "y"}]

    async def run() -> ToolResult:
        workspace = LocalWorkspace(tmp_path)
        revision = (await workspace.read_bytes("a.txt")).revision
        update = {"type": "update", "path": "a.txt", "expected_revision": revision, "edits": edits}
        context = ToolContext(session_id="s", workspace=workspace)
        return await ApplyPatchTool().run(context, {"operations": [update]})

    (tmp_path / "a.txt").write_text("abc", encoding="utf-8")
    result = asyncio.run(run())
    assert (result.structured or {})["error"] == "overlapping_edits"
    assert (result.structured or {})["category"] == "overlapping_edits"
    assert _failed({"result": result.model_dump(mode="json")}) == "agent"


#: Every field the function reads, each in a payload where it decides or comes before what does.
READ = _raised("KeyError") | {
    "blocked_by": "targeted_tool_gateway",
    "denied_by": "tool_policy",
    "reason": "malformed",
    "metadata": {"reason": "invalid_arguments"},
    "interrupted": False,
    "isolated_tool_failure_code": "spawn_failed",
    "registration_state": "unregistered_at_policy_plan",
}
READ["result"]["structured"] = {
    "error": "runner_unavailable",
    "reason": "not_found",
    "failure_category": "operation_failed",
    "category": "overlapping_edits",
    "diagnostic": {"error_type": "OSError"},
    "timed_out": False,
    "cancelled": False,
    "output_artifact_status": "failed",
    "exit_code_admitted": True,
}


def _paths(value: Any, path: tuple[str, ...] = ()):
    for key, item in value.items() if isinstance(value, dict) else ():
        yield (*path, key)
        yield from _paths(item, (*path, key))


@pytest.mark.parametrize("wrong", [None, 1, 1.5, True, "x y", "", [], [1, {}, None], {}, {"a": 1}])
@pytest.mark.parametrize("path", list(_paths(READ)), ids=".".join)
def test_malformed_evidence_is_never_an_error(path: tuple[str, ...], wrong: Any) -> None:
    # Without the fields read first, so that the later ones are reached too.
    for left_out in ((), ("blocked_by",), ("blocked_by", "isolated_tool_failure_code")):
        payload = copy.deepcopy({k: v for k, v in READ.items() if k not in left_out})
        *parents, last = path
        holder = payload
        for key in parents:
            holder = holder[key]
        holder[last] = wrong
        for blocked in (False, True):
            assert _failed(payload, blocked=blocked) in {"platform", "agent", "unknown"}
    alone = wrong
    for key in reversed(path):
        alone = {key: alone}
    assert _failed(alone) == _failed(alone, blocked=True) == "unknown"


def test_a_cut_off_guard_answer_is_a_type_of_its_own() -> None:
    result = ExecResult(stdout="ok", stderr="", exit_code=0, stdout_truncated=True)
    with pytest.raises(WorkspaceGuardOutputTruncatedError) as raised:
        _guard_status(result, mode="read", backend="Runner", original_path="notes.txt")
    assert _failed(_raised(type(raised.value).__name__)) == "platform"


# The guard: what the source can record, read from the source itself.

#: Where a result's ``error`` isn't a literal the walk below can follow, and the codes that
#: can stand there. ``None``: any text, so it is ``unknown`` unless it is a code of ours.
#: A place that is missing here fails the test: name its vocabulary, or say it has none.
_OUTSIDE = None
_TOOLCHAIN = "raised by CodingToolchainError, or returned by the admission checks"
DYNAMIC: dict[str, frozenset[str] | str | None] = {
    # The connection service's own codes.
    "connections/_tools.py:_no_credential": _OUTSIDE,
    "connections/_tools.py:_result": _OUTSIDE,
    "connections/_tools.py:run": _OUTSIDE,
    "connectors/_common.py:call_error_result": _OUTSIDE,
    "connectors/email/toolkit.py:error_result": _OUTSIDE,
    # A message, in a result that isn't a tool's.
    "runtime/_recovery_coordinator.py:_finish_closed_approval_failure": None,
    "tools/browser.py:_browser_failure_result": _BROWSER_FETCH_ERROR_CODES,
    "tools/browser_session.py:_project_response": frozenset(_ERROR_MESSAGES),
    "tools/browser_session.py:_restore_durable_session": "returned by its validators",
    "tools/browser_session.py:_run_locked": "returned by its validators",
    # The error of one file among several, never the call's own code.
    "tools/files.py:_read_workspace_files": None,
    "tools/named_checks.py:_toolchain_dependency_failure_result": _TOOLCHAIN,
    "tools/named_checks.py:run": _TOOLCHAIN,
    "tools/patches.py:_preflight_failure_result": "raised by _PatchPreflightError",
    "tools/patches.py:_recover_patch_journal_result": "read from durable patch journal failure_category",
    "tools/shared_artifacts.py:run": "raised by _SharedArtifactRefusal",
    "tools/structured_commands.py:_project_result": _TOOLCHAIN,
    "tools/structured_commands.py:run": _TOOLCHAIN,
    # A sentence for the model.
    "tools/subagents.py:_finalize_task": None,
    "tools/subagents.py:run": None,
    "tools/web_access.py:attach_access_evidence": _SAFE_ACCESS_ERROR_CODES,
}
#: Exceptions whose first argument is a code, and functions that return one.
RAISED_CODES = ("CodingToolchainError", "_PatchPreflightError", "_SharedArtifactRefusal")
RETURNED_CODES = (
    "coding_toolchain_runner_admission_failure",
    "ensure_coding_toolchain_runner_admission",
    "docker_coding_toolchain_runner_admission_failure",
    "ensure_docker_coding_toolchain_runner_admission",
    "_retained_browser_operation_authority_failure",
    "_validate_durable_browser_parent_record",
    "_validate_durable_browser_session_record",
)
#: These give the code of what they refuse under the names after ``error``.
OTHER_FIELDS = ("tools/files.py", "tools/patches.py")
ISOLATED_MODULES = (
    "runtime/_durable_tool_round.py",
    "runtime/_isolated_tool_process.py",
    "runtime/_isolated_tool_protocol.py",
    "runtime/_tool_execution.py",
)
#: No tool result carries these.
NOT_TOOLS = {
    "budgets", "cli", "data", "evals", "examples", "external_agents", "server", "storage", "testing",
}  # fmt: skip


@cache
def _tree(module: str) -> ast.Module:
    return ast.parse((ROOT / module).read_text(encoding="utf-8"))


@cache
def _modules(*words: str) -> tuple[str, ...]:
    """The modules that name one of these words; the rest needn't be parsed."""

    paths = (path.relative_to(ROOT) for path in sorted(ROOT.rglob("*.py")))
    wanted = [path.as_posix() for path in paths if path.parts[0] not in NOT_TOOLS]
    return tuple(
        path
        for path in wanted
        if any(word in (ROOT / path).read_text(encoding="utf-8") for word in words)
    )


@cache
def _imports(module: str) -> dict[str, str]:
    """The module each imported Cayu name comes from."""

    return {
        alias.asname or alias.name: "/".join((node.module or "").split(".")[1:]) + ".py"
        for node in ast.walk(_tree(module))
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("cayu.")
        for alias in node.names
    }


def _called(call: ast.Call) -> str:
    return getattr(call.func, "id", None) or getattr(call.func, "attr", "")


def _codes_in(node: ast.AST | None) -> set[str]:
    """The code-shaped strings a value can be, not those it is compared with."""

    if isinstance(node, ast.IfExp):
        return _codes_in(node.body) | _codes_in(node.orelse)
    if isinstance(node, ast.Tuple | ast.BoolOp):
        parts = node.elts if isinstance(node, ast.Tuple) else node.values
        return set().union(*map(_codes_in, parts))
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value} if CODE.fullmatch(node.value) else set()
    return set()


class _Codes:
    """Follows every value given to a result's ``error`` key back to its literals."""

    def __init__(self) -> None:
        self.trees = {name: _tree(name) for name in _modules("ToolResult(")}
        self.parents: dict[ast.AST, ast.AST] = {}
        self.calls: dict[str, list[tuple[str, ast.Call]]] = defaultdict(list)
        self.codes: set[str] = set()
        self.dynamic: set[str] = set()
        self._seen: set[ast.AST] = set()
        for name, tree in self.trees.items():
            for node in ast.walk(tree):
                self.parents.update((child, node) for child in ast.iter_child_nodes(node))
                if isinstance(node, ast.Call):
                    self.calls[_called(node)].append((name, node))
        for name, tree in self.trees.items():
            for node in ast.walk(tree):
                for value in _error_values(node):
                    self._follow(name, value)

    def _functions(self, node: ast.AST):
        while (node := self.parents.get(node)) is not None:  # type: ignore[assignment]
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                yield node

    def _follow(self, module: str, value: ast.expr) -> None:
        if value in self._seen:
            return
        self._seen.add(value)
        if isinstance(value, ast.IfExp | ast.BoolOp):
            parts = value.values if isinstance(value, ast.BoolOp) else [value.body, value.orelse]
            for part in parts:
                self._follow(module, part)
            return
        if isinstance(value, ast.Constant):
            self.codes |= _codes_in(value)
            return
        function = next(self._functions(value), None)
        if isinstance(value, ast.Name):
            for scope in self._functions(value):
                sources = list(self._arguments(module, scope, value.id))
                sources = sources or list(_assigned(scope, value.id))
                if sources:
                    for name, source in sources:
                        self._follow(name or module, source)
                    return
            home = _imports(module).get(value.id, module)
            constants = [node for _, node in _assigned(_tree(home), value.id, top=True)]
            if constants:
                self.codes |= set().union(*map(_codes_in, constants))
                return
        self.dynamic.add(f"{module}:{function.name if function else '<module>'}")

    def _arguments(self, module: str, function: Any, name: str):
        """What every caller passes for one parameter, and its default."""

        spec = function.args
        positional = [*spec.posonlyargs, *spec.args]
        names = [argument.arg for argument in positional]
        if name not in names and name not in [argument.arg for argument in spec.kwonlyargs]:
            return
        defaults = dict(zip(reversed(names), reversed(spec.defaults), strict=False))
        defaults |= {a.arg: d for a, d in zip(spec.kwonlyargs, spec.kw_defaults, strict=True) if d}
        if name in defaults:
            yield module, defaults[name]
        bound = bool(names) and names[0] in {"self", "cls"}
        stem = Path(module).stem
        for caller, call in self.calls[function.name]:
            imported = _imports(caller).get(function.name) == module
            through = (
                isinstance(call.func, ast.Attribute)
                and getattr(call.func.value, "id", None) == stem
            )
            if caller != module and not imported and not through:
                continue
            passed = [keyword.value for keyword in call.keywords if keyword.arg == name]
            if not passed and name in names:
                passed = call.args[names.index(name) - bound :][:1]
            for value in passed:
                yield caller, value


def _error_values(node: ast.AST):
    if isinstance(node, ast.Dict):
        pairs = zip(node.keys, node.values, strict=True)
        yield from (v for k, v in pairs if isinstance(k, ast.Constant) and k.value == "error")
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Subscript) and ast.unparse(target.slice) == "'error'":
                yield node.value


def _assigned(scope: ast.AST, name: str, *, top: bool = False):
    for node in scope.body if top else ast.walk(scope):  # type: ignore[attr-defined]
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    yield None, node.value
                elif isinstance(target, ast.Tuple):
                    for index, item in enumerate(target.elts):
                        if isinstance(item, ast.Name) and item.id == name:
                            split = isinstance(node.value, ast.Tuple)
                            yield None, node.value.elts[index] if split else node.value
        elif isinstance(node, ast.AnnAssign | ast.NamedExpr) and node.value is not None:
            yield from [(None, node.value)] if getattr(node.target, "id", None) == name else ()


def _named(node: ast.AST, names: tuple[str, ...]):
    """The values given to one of these names: a dict's key, a variable, an argument."""

    if isinstance(node, ast.Dict):
        pairs = zip(node.keys, node.values, strict=True)
        yield from (v for k, v in pairs if isinstance(k, ast.Constant) and k.value in names)
    elif isinstance(node, ast.Call):
        yield from (keyword.value for keyword in node.keywords if keyword.arg in names)
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            key = target.slice if isinstance(target, ast.Subscript) else target
            if getattr(key, "id", getattr(key, "value", None)) in names:
                yield node.value


def _result_codes() -> tuple[set[str], set[str]]:
    walk = _Codes()
    codes = walk.codes | DEPENDENCY_INSTALL_ERROR_CODES
    for vocabulary in DYNAMIC.values():
        codes |= vocabulary if isinstance(vocabulary, frozenset) else set()
    found = set()
    for name in {*_modules(*RAISED_CODES, *RETURNED_CODES), *OTHER_FIELDS}:
        for node in ast.walk(_tree(name)):
            if isinstance(node, ast.Call) and _called(node) in RAISED_CODES and node.args:
                codes |= _codes_in(node.args[0])
            elif getattr(node, "name", None) in RETURNED_CODES:
                found.add(node.name)
                returns = (item for item in ast.walk(node) if isinstance(item, ast.Return))
                codes |= set().union(*(_codes_in(item.value) for item in returns))
            if name in OTHER_FIELDS:
                codes |= set().union(*map(_codes_in, _named(node, owners.CODE_FIELDS[1:])))
    assert found == set(RETURNED_CODES)
    return codes, walk.dynamic


def _isolated_codes() -> set[str]:
    codes = {f"child_{code.value}" for code in IsolatedToolChildErrorCode}
    codes |= {"stdout_too_large", "stderr_too_large"}  # one f-string names both streams
    for module in ISOLATED_MODULES:
        for node in ast.walk(_tree(module)):
            if isinstance(node, ast.Call):
                name = _called(node)
                if name == "__init__" or re.fullmatch(
                    r"IsolatedTool\w*(Failure|Error|Output)", name
                ):
                    codes |= set().union(*map(_codes_in, node.args))
                for keyword in node.keywords:
                    if keyword.arg in {"failure_code", "empty_code"}:
                        codes |= _codes_in(keyword.value)
            elif isinstance(node, ast.Assign):
                names = {getattr(t, "id", getattr(t, "attr", None)) for t in node.targets}
                if names & {"code", "failure_code", "_failure_code"}:
                    codes |= _codes_in(node.value)
            elif isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values, strict=True):
                    if key is not None and ast.unparse(key) == "'isolated_tool_failure_code'":
                        codes |= _codes_in(value)
    return codes


def _exceptions() -> set[str]:
    """Public exceptions of what runs a call, and those built on them anywhere."""

    home = {"runners", "sandbox_broker", "workspaces", "mcp"}
    roots = ("RunnerUnavailableError", "RunnerExecutionError", "RunnerClosedError")
    at_home = tuple(name for name in _modules("class ") if name.split("/")[0] in home)
    bases = {
        node.name: ({ast.unparse(base) for base in node.bases}, name in at_home)
        for name in {*at_home, *_modules(*roots)}
        for node in _tree(name).body
        if isinstance(node, ast.ClassDef)
    }

    def lineage(name: str) -> set[str]:
        return {name}.union(*(lineage(base) for base in bases.get(name, (set(), False))[0]))

    return {
        name
        for name, (_, own) in bases.items()
        if not name.startswith("_")
        and any(base.endswith(("Error", "Exception")) for base in lineage(name) - {name})
        and (own or lineage(name).intersection(roots))
    }


def _blocks() -> set[str]:
    codes: set[str] = set()
    for name in _modules("blocked_by", "BLOCKED_BY"):
        for node in ast.walk(_tree(name)) if name.startswith("runtime/") else ():
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values, strict=True):
                    if isinstance(key, ast.Constant) and key.value == "blocked_by":
                        codes |= _codes_in(value)
            elif isinstance(node, ast.Assign) and any(
                getattr(target, "id", "").endswith("BLOCKED_BY") for target in node.targets
            ):
                codes |= _codes_in(node.value)
    return codes


def _undecided(table: dict[str, Any], found: set[str]) -> list[str]:
    return sorted(found - table.keys())


def test_every_result_code_in_the_source_has_an_owner() -> None:
    codes, dynamic = _result_codes()
    assert dynamic == DYNAMIC.keys()
    assert len(codes) > 200
    assert _undecided(owners.CODE_OWNERS, codes) == []
    assert sorted(owners.CODE_OWNERS.keys() - codes) == []


def test_every_other_failure_in_the_source_has_an_owner() -> None:
    blocks, isolated, exceptions = _blocks(), _isolated_codes(), _exceptions()
    assert {"tool_exposure", "targeted_tool_native"} <= blocks
    assert _undecided(owners.BLOCK_OWNERS, blocks) == []
    assert _undecided(owners.ISOLATED_OWNERS, isolated) == []
    assert sorted(owners.ISOLATED_OWNERS.keys() - isolated) == []
    assert {"RunnerClosedError", "EnvironmentMaterializationError"} <= exceptions
    assert _undecided(owners.EXCEPTION_OWNERS, exceptions) == []


def test_every_failure_a_runner_can_name_has_an_owner() -> None:
    """An exception of Cayu's that the runner's boundary doesn't name is stored as ``Exception``."""

    named = _diagnostics._TRUSTED_RUNNER_ERROR_TYPE_NAMES
    opaque = {name for name in _exceptions() - named if not name.startswith("Mcp")}
    assert sorted(opaque) == [], "name it in runners/_diagnostics.py"
    assert (
        _undecided(owners.RUNNER_REASON_OWNERS, set(_diagnostics._KNOWN_UNAVAILABLE_REASONS)) == []
    )
    undecided = _undecided(owners.RUNNER_ERROR_OWNERS, set(named))
    # Python's own and asyncio's, which say too little: ``unknown``. The last is Python's from 3.13.
    others = {name for name in undecided if not hasattr(builtins, name)}
    assert others - {"PythonFinalizationError"} == {"CancelledError"}


def test_no_name_is_decided_twice() -> None:
    tree = ast.parse(Path(owners.__file__).read_text(encoding="utf-8"))
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and _called(call) == "_decided":
            names = Counter(n for k in call.keywords for n in ast.literal_eval(k.value).split())
            assert [name for name, count in names.items() if count > 1] == []


def test_unregistered_tool_and_paused_unregistered_are_agent_failures() -> None:
    assert _failed(_returned(error="tool_not_registered")) == "agent"
    assert (
        _failed(
            {
                "registration_state": "unregistered_at_policy_plan",
                "result": {
                    "content": "Tool was not registered when the policy plan was recorded: missing",
                    "structured": {"registration_state": "unregistered_at_policy_plan"},
                    "is_error": True,
                },
            }
        )
        == "agent"
    )


def test_runtime_terminal_controls_validates_timeout_stop_pair() -> None:
    base = {
        "terminal_outcome": "tool_execution_timeout",
        "tool_effect": "none",
        "outcome_unknown": False,
        "manual_reconciliation_required": False,
    }
    # Historical timeout payloads without the new stop pair still validate.
    assert runtime_terminal_controls(base) == base
    for stopped_by in ("tool_timeout", "run_time_limit"):
        for seconds in (0, 0.0, 1, 1.25):
            payload = {**base, "stopped_by": stopped_by, "stopped_after_seconds": seconds}
            controls = runtime_terminal_controls(payload)
            assert controls["stopped_by"] == stopped_by
            assert controls["stopped_after_seconds"] == seconds

    invalid_payloads: list[dict[str, Any]] = [
        {**base, "stopped_by": "tool_timeout"},
        {**base, "stopped_after_seconds": 1.0},
        {**base, "stopped_by": "other", "stopped_after_seconds": 1.0},
        {**base, "stopped_by": 1, "stopped_after_seconds": 1.0},
        {**base, "stopped_by": "tool_timeout", "stopped_after_seconds": True},
        {**base, "stopped_by": "tool_timeout", "stopped_after_seconds": -0.1},
        {**base, "stopped_by": "tool_timeout", "stopped_after_seconds": float("nan")},
        {**base, "stopped_by": "tool_timeout", "stopped_after_seconds": float("inf")},
        {**base, "stopped_by": "tool_timeout", "stopped_after_seconds": "1.0"},
        {
            **base,
            "terminal_outcome": "tool_execution_error",
            "stopped_by": "tool_timeout",
            "stopped_after_seconds": 1.0,
        },
    ]
    for bad in invalid_payloads:
        with pytest.raises((TypeError, ValueError)):
            runtime_terminal_controls(bad)
