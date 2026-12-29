"""Per-operation overhead budgets, pinned as counts rather than wall-clock time.

Each tool call, sandbox setup, model step and tool round costs a number of sandbox
commands, broker requests, bytes sent and session-store calls. Those numbers are
deterministic, so CI can hold them to a budget without timing anything: a change
that adds work to a hot path fails here, and the failure lists what ran.

The brokered measurements use the in-memory fake broker, whose commands run as
real processes, and the real coding factory and binding. The session measurement
runs a scripted provider through three model steps against the in-memory, SQLite
and Postgres stores and counts the store calls the Runtime makes between model and
tool boundaries. On SQLite it also counts the statements and commits they cost.
"""

from __future__ import annotations

import asyncio
import gzip
import inspect
import math
import shutil
from collections import Counter
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.environments import EnvironmentFactoryRequest
from cayu.environments import bindings as bindings_module
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelRequest, ModelStreamEvent
from cayu.providers.base import ModelStreamEventType
from cayu.runtime import _session_control
from cayu.runtime._invocation_secrets import InvocationSecretTracker
from cayu.sandbox_broker import BrokeredSandboxCodingEnvironmentFactory, BrokeredSandboxReuse
from cayu.sandbox_broker import coding as coding_module
from cayu.sessions import InMemorySessionStore, SessionStore
from cayu.storage import SQLiteSessionStore
from cayu.storage._phase_timing import SQLiteTimingConnection, SQLiteTimingCursor
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.tools import (
    EditFileTool,
    ExecCommandTool,
    ListFilesTool,
    ReadFileTool,
    SearchTextTool,
    WriteFileTool,
)
from cayu.tools._resources import invocation_workspace_handle
from cayu.tools.base import ToolContext
from cayu.vaults import SecretRedactor
from cayu.workspaces import LocalWorkspace

if TYPE_CHECKING:
    import httpx

# Budgets -------------------------------------------------------------------
#
# Every number is a measured count and its ceiling. Lowering one is the goal: when
# a change makes an operation cheaper, lower its number here in the same change so
# the gain can't quietly come back. A count below its budget fails too, naming the
# number to lower it to. Raising a number needs a reason in the pull request.
#
# sandbox_commands  commands started in the sandbox
# broker_requests   HTTP requests to the broker (each is a round trip)
# command_kib       bytes of command start requests, argv included, in KiB rounded up
# archive_uploads   tar archives uploaded for the sandbox; upload_kib is their size
#                   uncompressed, which doesn't depend on the zlib that sent them
# target_cleans     passes that clear the target before copy-in
# store_calls       session-store calls the Runtime awaits (not the store's own
#                   nested calls)
# sql_statements    statements a SQLite store executes on its connections, BEGIN
#                   included (not the driver's implicit BEGIN or a trigger's statements)
# sql_commits       transactions a SQLite store commits
# events            events the session stores
BUDGETS: dict[str, dict[str, int]] = {
    # One tool call on a bound brokered coding sandbox.
    "read_file whole": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 29},
    "read_file byte page": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 29},
    "read_file line range": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 34},
    "read_file several files": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 37},
    "write_file create": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 29},
    "edit_file": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 34},
    # The same calls through the invocation workspace handle the Runtime gives tools,
    # with no secret in scope.
    "read_file line range under the Runtime": {
        "sandbox_commands": 1,
        "broker_requests": 2,
        "command_kib": 34,
    },
    "edit_file under the Runtime": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 34},
    "search_text": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 1},
    "search_text with path": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 2},
    "search_text with glob": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 2},
    "list_files": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 56},
    "exec_command": {"sandbox_commands": 1, "broker_requests": 2, "command_kib": 1},
    # Setup of the generated source tree (_SOURCE_FILES files, _SOURCE_BYTES bytes),
    # then copy-back of the two files the tool calls changed. A copy in is two broker
    # requests, its start and its commit, beside the upload to storage; a copy out is one
    # and the download. The fake answers each finished copy at once, so none is polled.
    # Setup writes an in-target bind seal (+1 command); copy-back verifies it before
    # copying and removes it conditionally after settlement (+2 commands).
    "sandbox allocation": {"sandbox_commands": 0, "broker_requests": 2},
    "sandbox setup": {
        "sandbox_commands": 4,
        "broker_requests": 10,
        "command_kib": 120,
        "archive_uploads": 1,
        "upload_kib": 460,
        "target_cleans": 1,
    },
    "sandbox copy-back": {"sandbox_commands": 5, "broker_requests": 12, "command_kib": 180},
    # The next session on the same factory with BrokeredSandboxReuse, after one
    # source file changed: it takes the sandbox the first session left, resets
    # its workspace to the source and copies in only the changed file.
    "reused sandbox allocation": {"sandbox_commands": 0, "broker_requests": 1},
    "reused sandbox setup": {
        "sandbox_commands": 5,
        "broker_requests": 12,
        "command_kib": 127,
        "archive_uploads": 1,
        "upload_kib": 10,
        "target_cleans": 1,
    },
    # A session of three model steps: two tool calls, then one, then a reply. These
    # hold on every store (in-memory, SQLite and Postgres): the Runtime's calls must
    # not depend on which one it runs on.
    "session start to model request 1": {"store_calls": 36},
    "model reply 1 to first tool start": {"store_calls": 21},
    "between tool calls in round 1": {"store_calls": 13},
    "round 1 last tool result to model request 2": {"store_calls": 39},
    "model reply 2 to first tool start": {"store_calls": 21},
    "round 2 last tool result to model request 3": {"store_calls": 36},
    "model reply 3 to session end": {"store_calls": 35},
    "during the model calls": {"store_calls": 2},
    # The same session on a file-backed SQLite store: the statements it sends to
    # SQLite and the transactions it commits. Each event write reads the session's
    # event-chain head once, to chain the new events onto it.
    "session start to model request 1 on SQLite": {"sql_statements": 188, "sql_commits": 18},
    "model reply 1 to first tool start on SQLite": {"sql_statements": 107, "sql_commits": 9},
    "between tool calls in round 1 on SQLite": {"sql_statements": 69, "sql_commits": 6},
    "round 1 last tool result to model request 2 on SQLite": {
        "sql_statements": 187,
        "sql_commits": 18,
    },
    "model reply 2 to first tool start on SQLite": {"sql_statements": 107, "sql_commits": 9},
    "round 2 last tool result to model request 3 on SQLite": {
        "sql_statements": 176,
        "sql_commits": 15,
    },
    "model reply 3 to session end on SQLite": {"sql_statements": 177, "sql_commits": 14},
    "during the model calls on SQLite": {"sql_statements": 15, "sql_commits": 2},
    # One Cloud activity page (GET /cloud/v1/activity) over an in-memory store.
    # Its runs are replies and tool calls, and denied approvals; a page costs
    # the same calls whatever the number of its runs and touches.
    "cloud activity page of 3 runs": {"store_calls": 20},
    "cloud activity page of 12 runs": {"store_calls": 20},
    # Read from a cursor, so one more call checks the cursor's event.
    "cloud activity page of 9 runs and 3 touches": {"store_calls": 21},
    # Events stored, split where each model call starts (its model.started event).
    "events before model call 1": {"events": 4},
    "events from model call 1 to 2": {"events": 8},
    "events from model call 2 to 3": {"events": 6},
    "events from model call 3 to session end": {"events": 6},
}

_SOURCE_FILES = 301
_SOURCE_BYTES = 301_692


def _check_budgets(observed: Mapping[str, Mapping[str, int]], breakdown: Mapping[str, Any]) -> None:
    over: list[str] = []
    under: list[str] = []
    for name, counts in observed.items():
        budget = BUDGETS[name]
        assert set(counts) == set(budget), (name, sorted(counts), sorted(budget))
        for metric, ceiling in budget.items():
            if counts[metric] > ceiling:
                over.append(
                    f"  {name}: {metric} {counts[metric]} > {ceiling}\n"
                    f"    observed {dict(counts)}\n    breakdown {breakdown[name]}"
                )
            elif counts[metric] < ceiling:
                under.append(f"  {name}: {metric} is {counts[metric]}, budget {ceiling}")
    message = ""
    if over:
        message += (
            "Overhead above budget. If the extra work is needed, raise the number in "
            "BUDGETS and give the reason in the pull request:\n" + "\n".join(over) + "\n"
        )
    if under:
        message += (
            "Overhead below budget. Lower these numbers in BUDGETS to keep the gain:\n"
            + "\n".join(under)
        )
    assert not message, message


def _kib(size: int) -> int:
    return math.ceil(size / 1024)


# Brokered sandbox -----------------------------------------------------------


def _source_tree(root: Path) -> Path:
    """A fixed project: one 200-line text file and 300 small modules in three packages."""

    source = root / "source"
    source.mkdir()
    (source / "notes.txt").write_text("".join(f"line {number}\n" for number in range(1, 201)))
    for index in range(300):
        package = source / f"pkg{index % 3}"
        package.mkdir(exist_ok=True)
        (package / f"m{index:03}.py").write_bytes(b"x = %03d\n" % index + b"#" * 991 + b"\n")
    files = [path for path in source.rglob("*") if path.is_file()]
    assert (len(files), sum(path.stat().st_size for path in files)) == (
        _SOURCE_FILES,
        _SOURCE_BYTES,
    )
    return source


def _command_label(argv: list[str]) -> str:
    if len(argv) > 3 and argv[1] == "-c" and len(argv[2]) > 4096:
        # The workspace operations ship a whole Python program as an argument.
        return f"{Path(argv[0]).name} -c <{_kib(len(argv[2].encode()))} KiB program> {argv[3]}"
    return " ".join([Path(argv[0]).name, *(item[:24] for item in argv[1:3])])


def _request_label(request: httpx.Request) -> str:
    parts = request.url.path.split("/sandboxes", 1)[-1].strip("/").split("/")
    # Keep the action, without the sandbox and command ids.
    action = "/".join(part for part in parts[1:] if not part.startswith("cayu-"))
    return f"{request.method} {action or 'sandbox'}"


class _BrokerMeter:
    """What the broker saw between two points: commands, requests and uploads."""

    def __init__(self, broker: FakeBroker) -> None:
        self.broker = broker
        self.commands = 0
        self.requests = 0
        self.stored = 0

    def mark(self) -> None:
        self.commands = len(self.broker.started)
        self.requests = len(self.broker.requests)
        self.stored = len(self.broker.storage_requests)

    def take(self, *, archives: bool = False) -> tuple[dict[str, int], dict[str, Any]]:
        commands = self.broker.started[self.commands :]
        requests = self.broker.requests[self.requests :]
        starts = [
            request
            for request in requests
            if request.method == "POST" and request.url.path.endswith("/commands")
        ]
        counts = {"sandbox_commands": len(commands), "broker_requests": len(requests)}
        if starts:
            counts["command_kib"] = _kib(sum(len(request.content) for request in starts))
        breakdown: dict[str, Any] = {
            "commands": dict(Counter(_command_label(argv) for argv in commands)),
            "requests": dict(Counter(_request_label(request) for request in requests)),
        }
        if archives:
            stored = self.broker.storage_requests[self.stored :]
            uploads = [request for request in stored if request.method == "PUT"]
            counts["archive_uploads"] = len(uploads)
            sizes = [len(gzip.decompress(request.content)) for request in uploads]
            counts["upload_kib"] = _kib(sum(sizes))
            breakdown["upload_bytes"] = sizes
        self.mark()
        return counts, breakdown


_UNDER_THE_RUNTIME = " under the Runtime"


def _tool_calls(*, with_search: bool) -> list[tuple[str, Tool, dict[str, Any]]]:
    calls: list[tuple[str, Tool, dict[str, Any]]] = [
        ("read_file whole", ReadFileTool(), {"path": "notes.txt"}),
        (
            "read_file byte page",
            ReadFileTool(),
            {"path": "notes.txt", "offset": 10, "max_bytes": 100},
        ),
        (
            "read_file line range",
            ReadFileTool(),
            {"path": "notes.txt", "start_line": 5, "end_line": 9},
        ),
        (
            "read_file several files",
            ReadFileTool(),
            {
                "files": [
                    {"path": "notes.txt", "start_line": 20, "end_line": 22},
                    {"path": "pkg0/m000.py"},
                    {"path": "pkg1/m001.py"},
                    {"path": "pkg2/m002.py"},
                ]
            },
        ),
        (
            "write_file create",
            WriteFileTool(),
            {"path": "added.txt", "content": "added\n", "mode": "create"},
        ),
        # The revision comes from the whole read above.
        (
            "edit_file",
            EditFileTool(),
            {"path": "notes.txt", "edits": [{"old_text": "line 7\n", "new_text": "line seven\n"}]},
        ),
        (
            "read_file line range" + _UNDER_THE_RUNTIME,
            ReadFileTool(),
            {"path": "notes.txt", "start_line": 5, "end_line": 9},
        ),
        # The revision comes from the edit above.
        (
            "edit_file" + _UNDER_THE_RUNTIME,
            EditFileTool(),
            {"path": "notes.txt", "edits": [{"old_text": "line 8\n", "new_text": "line eight\n"}]},
        ),
    ]
    if with_search:
        calls += [
            ("search_text", SearchTextTool(), {"pattern": "line 1"}),
            ("search_text with path", SearchTextTool(), {"pattern": "x = 1", "path": "pkg1"}),
            ("search_text with glob", SearchTextTool(), {"pattern": "x = 1", "glob": "*.py"}),
        ]
    calls += [
        ("list_files", ListFilesTool(), {"pattern": "**"}),
        ("exec_command", ExecCommandTool(), {"kind": "process", "argv": ["echo", "ok"]}),
    ]
    return calls


async def _measure_brokered_session(
    root: Path, *, with_search: bool, clean_passes: list[int]
) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    broker = FakeBroker(root / "cloud")
    source = _source_tree(root)
    factory = BrokeredSandboxCodingEnvironmentFactory(
        broker=broker.client(),
        source_workspace=LocalWorkspace(source, workspace_id="project"),
        egress="none",
    )
    observed: dict[str, dict[str, int]] = {}
    breakdown: dict[str, Any] = {}
    meter = _BrokerMeter(broker)

    created = await factory.create(
        EnvironmentFactoryRequest(
            session_id="coding", agent_name="coder", environment_name="sandbox"
        )
    )
    observed["sandbox allocation"], breakdown["sandbox allocation"] = meter.take()
    binding = created.environment.binding
    bound = await binding.bind(
        created.environment.workspace,
        created.environment.runner,
        session_id="coding",
        agent_name="coder",
        environment_name="sandbox",
    )
    setup, breakdown["sandbox setup"] = meter.take(archives=True)
    sync = bound.metadata["sync_binding"]
    assert (sync["copied_files"], sync["copied_bytes"]) == (_SOURCE_FILES, _SOURCE_BYTES)
    setup["target_cleans"] = len(clean_passes)
    breakdown["sandbox setup"]["clean"] = {
        "clean_target": sync["clean_target"],
        "cleaned_target_files": sync["cleaned_target_files"],
    }
    observed["sandbox setup"] = setup

    context = ToolContext(session_id="coding", runner=bound.runner, workspace=bound.workspace)
    # What the Runtime hands a tool: the workspace behind its invocation handle.
    secrets = InvocationSecretTracker(SecretRedactor())
    runtime_context = ToolContext(
        session_id="coding",
        runner=bound.runner,
        workspace=invocation_workspace_handle(
            bound.workspace,
            redactor_snapshot_provider=secrets.snapshot,
            capture_observer=secrets.record_ambiguous_output_capture,
        ),
        invocation_secret_snapshot_provider=secrets.snapshot,
    )
    revision = None
    for name, tool, arguments in _tool_calls(with_search=with_search):
        if name.startswith("edit_file"):
            arguments = {**arguments, "expected_revision": revision}
        under_runtime = name.endswith(_UNDER_THE_RUNTIME)
        result = await tool.run(runtime_context if under_runtime else context, arguments)
        assert not result.is_error, (name, result.content)
        if name == "read_file whole":
            revision = result.structured["revision"]
        elif name.startswith("edit_file"):
            revision = result.structured["after_revision"]
        observed[name], breakdown[name] = meter.take()

    snapshot = await binding.finalize(bound, outcome="completed")
    assert snapshot is not None and snapshot.metadata["copied_files"] == 2
    observed["sandbox copy-back"], breakdown["sandbox copy-back"] = meter.take()
    assert broker.live() == []
    return observed, breakdown


def _count_target_cleans(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record each pass that clears the target: the binding's own, or a reused sandbox's reset."""

    clean_passes: list[int] = []
    clear_workspace = bindings_module._clear_workspace
    reset_workspace = coding_module._reset_sandbox_workspace

    async def counted_clear(*args: Any, **kwargs: Any) -> tuple[str, ...]:
        cleaned = await clear_workspace(*args, **kwargs)
        clean_passes.append(len(cleaned))
        return cleaned

    async def counted_reset(*args: Any, **kwargs: Any) -> Any:
        reset = await reset_workspace(*args, **kwargs)
        clean_passes.append(-1)
        return reset

    monkeypatch.setattr(bindings_module, "_clear_workspace", counted_clear)
    monkeypatch.setattr(coding_module, "_reset_sandbox_workspace", counted_reset)
    return clean_passes


async def _measure_reused_sandbox(
    root: Path, *, clean_passes: list[int]
) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    broker = FakeBroker(root / "cloud")
    source = _source_tree(root)
    factory = BrokeredSandboxCodingEnvironmentFactory(
        broker=broker.client(),
        source_workspace=LocalWorkspace(source, workspace_id="project"),
        egress="none",
        reuse=BrokeredSandboxReuse(),
    )
    observed: dict[str, dict[str, int]] = {}
    breakdown: dict[str, Any] = {}
    meter = _BrokerMeter(broker)

    async def session(session_id: str, *, measured: bool) -> None:
        meter.mark()
        created = await factory.create(
            EnvironmentFactoryRequest(
                session_id=session_id, agent_name="coder", environment_name="sandbox"
            )
        )
        assert created.metadata["sandbox_reused"] is measured
        if measured:
            observed["reused sandbox allocation"], breakdown["reused sandbox allocation"] = (
                meter.take()
            )
            clean_passes.clear()
        binding = created.environment.binding
        bound = await binding.bind(
            created.environment.workspace,
            created.environment.runner,
            session_id=session_id,
            agent_name="coder",
            environment_name="sandbox",
        )
        if measured:
            setup, breakdown["reused sandbox setup"] = meter.take(archives=True)
            sync = bound.metadata["sync_binding"]
            assert (sync["transferred_files"], sync["unchanged_files"]) == (1, _SOURCE_FILES - 1)
            setup["target_cleans"] = len(clean_passes)
            observed["reused sandbox setup"] = setup
        await binding.finalize(bound, outcome="completed")

    await session("first", measured=False)
    (source / "notes.txt").write_text("changed outside the sandbox\n")
    await session("second", measured=True)
    await factory.close_idle_resources()
    assert broker.live() == []
    return observed, breakdown


def test_a_reused_sandbox_setup_stays_within_its_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_passes = _count_target_cleans(monkeypatch)
    observed, breakdown = asyncio.run(_measure_reused_sandbox(tmp_path, clean_passes=clean_passes))
    _check_budgets(observed, breakdown)


_HAS_RIPGREP = shutil.which("rg") is not None


def test_tool_calls_and_sandbox_setup_stay_within_their_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Count the passes that clear the target, not the policy that allows them.
    clean_passes: list[int] = []
    clear_workspace = bindings_module._clear_workspace

    async def counted_clear(*args: Any, **kwargs: Any) -> tuple[str, ...]:
        cleaned = await clear_workspace(*args, **kwargs)
        clean_passes.append(len(cleaned))
        return cleaned

    monkeypatch.setattr(bindings_module, "_clear_workspace", counted_clear)
    observed, breakdown = asyncio.run(
        _measure_brokered_session(tmp_path, with_search=_HAS_RIPGREP, clean_passes=clean_passes)
    )
    _check_budgets(observed, breakdown)
    if not _HAS_RIPGREP:
        pytest.skip("The search_text budgets need ripgrep; every other budget was checked.")


# Session store --------------------------------------------------------------

_MODEL_REQUEST = "model request"
_MODEL_REPLY = "model reply"
_TOOL = "tool"


class _TimedProvider(ScriptedModelProvider):
    """Marks when each model request starts and when its reply is complete."""

    def __init__(self, timeline: list[tuple[str, str]], batches: list[list[ModelStreamEvent]]):
        super().__init__(batches)
        self.timeline = timeline

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.timeline.append(("mark", _MODEL_REQUEST))
        async for event in super().stream(request):
            if event.type == ModelStreamEventType.COMPLETED:
                self.timeline.append(("mark", _MODEL_REPLY))
            yield event


class _MarkedTool(Tool):
    # Sequential, so each round's store calls come in one order.
    spec = ToolSpec(
        name="note",
        parallel_safe=False,
        max_terminal_payload_bytes=1024,
        input_schema={
            "type": "object",
            "properties": {"index": {"type": "integer"}},
            "required": ["index"],
        },
    )

    def __init__(self, timeline: list[tuple[str, str]]) -> None:
        super().__init__()
        self.timeline = timeline

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.timeline.append(("mark", _TOOL))
        return ToolResult(content=f"noted {args['index']}")


@contextmanager
def _record_sql(
    store: SQLiteSessionStore, timeline: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Record each statement the store executes, and each commit, on ``timeline``.

    Counted at the store's connection wrapper, on its writer and readers, rather than
    by a SQLite statement trace, which also reports each statement a trigger runs. A
    commit is one that ends an open transaction, by ``commit()`` or a ``with`` block.
    """

    connections = {store._connection, *(connection for _, connection in store._readers)}

    def statement(method: Any, connection_of: Any) -> Any:
        @wraps(method)
        def call(self: Any, query: str, *args: Any) -> Any:
            if connection_of(self) in connections:
                timeline.append(("sql", query.split(None, 1)[0].upper()))
            return method(self, query, *args)

        return call

    def commit(self: Any) -> Any:
        if self in connections and self.in_transaction:
            timeline.append(("commit", ""))
        return original_commit(self)

    def exit_block(self: Any, *arguments: Any) -> Any:
        if self in connections and self.in_transaction and arguments[0] is None:
            timeline.append(("commit", ""))
        return original_exit(self, *arguments)

    original_commit = SQLiteTimingConnection.commit
    original_exit = SQLiteTimingConnection.__exit__
    with monkeypatch.context() as patch:
        for wrapper, connection_of in (
            (SQLiteTimingConnection, lambda connection: connection),
            (SQLiteTimingCursor, lambda cursor: cursor._connection),
        ):
            for name in ("execute", "executemany"):
                patch.setattr(wrapper, name, statement(getattr(wrapper, name), connection_of))
        patch.setattr(SQLiteTimingConnection, "commit", commit)
        patch.setattr(SQLiteTimingConnection, "__exit__", exit_block)
        yield


@contextmanager
def _record_store_calls(
    store: SessionStore,
    timeline: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Record each public store call the Runtime awaits, in order, on ``timeline``.

    The class is patched, as the store's own instance methods must stay as they are;
    calls the store makes to itself while serving one are not counted.
    """

    depth: ContextVar[int] = ContextVar("store_call_depth", default=0)

    def recorded(name: str, method: Any) -> Any:
        @wraps(method)
        async def call(self: Any, *args: Any, **kwargs: Any) -> Any:
            if self is not store:
                return await method(self, *args, **kwargs)
            if depth.get() == 0:
                timeline.append(("store", name))
            token = depth.set(depth.get() + 1)
            try:
                return await method(self, *args, **kwargs)
            finally:
                depth.reset(token)

        return call

    with monkeypatch.context() as patch:
        store_type = type(store)
        for name in dir(store_type):
            method = getattr(store_type, name)
            if not name.startswith("_") and inspect.iscoroutinefunction(method):
                patch.setattr(store_type, name, recorded(name, method))
        yield


_SEGMENTS = (
    "session start to model request 1",
    "model reply 1 to first tool start",
    "between tool calls in round 1",
    "round 1 last tool result to model request 2",
    "model reply 2 to first tool start",
    "round 2 last tool result to model request 3",
    "model reply 3 to session end",
)


_Work = list[tuple[str, str]]


def _store_segments(timeline: _Work) -> tuple[list[_Work], _Work]:
    """Split the store work at the marks: the spans between steps, and those in model calls."""

    spans: list[tuple[str, str, _Work]] = []
    work: _Work = []
    previous = "start"
    for kind, name in timeline:
        if kind != "mark":
            work.append((kind, name))
        else:
            spans.append((previous, name, work))
            work, previous = [], name
    spans.append((previous, "end", work))
    in_model = [
        item
        for start, end, work in spans
        if (start, end) == (_MODEL_REQUEST, _MODEL_REPLY)
        for item in work
    ]
    between = [work for start, end, work in spans if (start, end) != (_MODEL_REQUEST, _MODEL_REPLY)]
    return between, in_model


def _session_store(backend: str, tmp_path: Path, request: pytest.FixtureRequest) -> SessionStore:
    if backend == "memory":
        return InMemorySessionStore()
    if backend == "sqlite":
        return SQLiteSessionStore(tmp_path / "sessions.sqlite")
    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode

    return PostgresSessionStore(
        request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
    )


# Every store keeps its variant on pull requests: each is a separate implementation
# the Runtime's calls must not drift on.
@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ("memory", "sqlite", "postgres"))
def test_session_store_calls_per_model_step_and_tool_round_stay_within_budget(
    backend: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline: list[tuple[str, str]] = []
    batches = [
        [
            ModelStreamEvent.tool_call(id="call-1", name="note", arguments={"index": 1}),
            ModelStreamEvent.tool_call(id="call-2", name="note", arguments={"index": 2}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ],
        [
            ModelStreamEvent.tool_call(id="call-3", name="note", arguments={"index": 3}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ],
        [
            ModelStreamEvent.text_delta("done"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ],
    ]

    async def scenario() -> list[Any]:
        store = _session_store(backend, tmp_path, request)
        try:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(_TimedProvider(timeline, batches), default=True)
            app.register_agent(
                AgentSpec(name="worker", model="scripted-model"), tools=[_MarkedTool(timeline)]
            )
            run = RunRequest(
                session_id="budget",
                agent_name="worker",
                max_steps=3,
                messages=[Message.text("user", "take three notes")],
            )
            with ExitStack() as recording:
                recording.enter_context(_record_store_calls(store, timeline, monkeypatch))
                if backend == "sqlite":
                    recording.enter_context(_record_sql(store, timeline, monkeypatch))
                last = [event.type async for event in app.run(run)][-1]
            assert last == EventType.SESSION_COMPLETED
            return await store.load_events("budget")
        finally:
            if backend != "memory":
                await store.close()

    # The stream's interrupt poll reloads the session once its real-time interval
    # expires; a descheduled worker would add a load, so the interval never expires here.
    monkeypatch.setattr(_session_control, "STREAM_INTERRUPT_POLL_INTERVAL_S", float("inf"))
    events = asyncio.run(scenario())
    marks = [name for kind, name in timeline if kind == "mark"]
    assert marks == [
        *(_MODEL_REQUEST, _MODEL_REPLY, _TOOL, _TOOL),
        *(_MODEL_REQUEST, _MODEL_REPLY, _TOOL),
        *(_MODEL_REQUEST, _MODEL_REPLY),
    ]
    segments, in_model = _store_segments(timeline)
    observed: dict[str, dict[str, int]] = {}
    breakdown: dict[str, Any] = {}
    for name, work in (
        *zip(_SEGMENTS, segments, strict=True),
        ("during the model calls", in_model),
    ):
        calls = [call for kind, call in work if kind == "store"]
        observed[name] = {"store_calls": len(calls)}
        breakdown[name] = dict(Counter(calls))
        if backend == "sqlite":
            statements = [verb for kind, verb in work if kind == "sql"]
            observed[f"{name} on SQLite"] = {
                "sql_statements": len(statements),
                "sql_commits": sum(kind == "commit" for kind, _ in work),
            }
            breakdown[f"{name} on SQLite"] = dict(Counter(statements))

    steps: list[list[str]] = [[]]
    for event in events:
        if event.type == EventType.MODEL_STARTED:
            steps.append([])
        steps[-1].append(str(event.type))
    step_names = (
        "events before model call 1",
        "events from model call 1 to 2",
        "events from model call 2 to 3",
        "events from model call 3 to session end",
    )
    for name, types in zip(step_names, steps, strict=True):
        observed[name] = {"events": len(types)}
        breakdown[name] = dict(Counter(types))
    _check_budgets(observed, breakdown)


def test_a_cloud_activity_page_costs_the_same_store_calls_whatever_its_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cloud_reporting import read_cloud_activity
    from tests.core.test_cloud_activity_reads import _activity_app, _workload

    async def scenario() -> list[list[str]]:
        store = InMemorySessionStore()
        app = _activity_app(store)

        async def page(runs: int, touches: int, cursor: str | None = None) -> Any:
            timeline: list[tuple[str, str]] = []
            with _record_store_calls(store, timeline, monkeypatch):
                read = await read_cloud_activity(app, cursor=cursor)
            assert (len(read.runs), len(read.touches)) == (runs, touches)
            return read, [name for _, name in timeline]

        await _workload(app, "first")
        _, small = await page(3, 1)
        for index in range(3):
            await _workload(app, f"more-{index}", touch=False)
        large_page, large = await page(12, 1)
        # The touches' evidence is read together, a round of lookups at a time.
        for index in range(3):
            await _workload(app, f"touched-{index}")
        _, touched = await page(9, 3, large_page.next_cursor)
        return [small, large, touched]

    pages = asyncio.run(scenario())
    names = (
        "cloud activity page of 3 runs",
        "cloud activity page of 12 runs",
        "cloud activity page of 9 runs and 3 touches",
    )
    _check_budgets(
        {name: {"store_calls": len(calls)} for name, calls in zip(names, pages, strict=True)},
        {name: dict(Counter(calls)) for name, calls in zip(names, pages, strict=True)},
    )
