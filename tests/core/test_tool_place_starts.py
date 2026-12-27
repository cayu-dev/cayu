"""Where a tool's inner tools had started, stored before they do, for a call cut off there."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_tool_runs import Decide, DenyCommands, Probe, Wrap

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.deadlines import ExecutionDeadline
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType, _validate_custom_event_type
from cayu.messages import Message
from cayu.providers import ModelStreamEvent
from cayu.runners.local import LocalRunner
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import ResumeRequest, RunRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.testing import try_tool_call
from cayu.tools import ExecCommandTool
from cayu.tools.base import ToolContext, ToolEffect, ToolResult
from cayu.tools.policy import ToolPolicyDecision
from cayu.tools.tool_runs import ToolPlace
from cayu.workspaces.local import LocalWorkspace

_ROOT = "CAYU_PLACE_START_TEST_ROOT"


def _starts(events: Any) -> list[Event]:
    return [event for event in events if event.type == EventType.TOOL_PLACE_STARTED]


def _in(folder: Path, *names: str, twice: str | None = None) -> Any:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        place = ToolPlace("copy", LocalWorkspace(folder, workspace_id="copy-1"))
        for name in names:
            await ctx.tools.run(name, {}, at=place, key=name)
        if twice is not None:
            await ctx.tools.run(twice, {}, at=place, key="again")
        return ToolResult(content="ok")

    return body


def test_a_start_is_stored_before_the_tool_runs(tmp_path: Path) -> None:
    writer, reader = Probe(name="writer"), Probe(name="reader", effect=ToolEffect.NONE)
    wrap = Wrap(_in(tmp_path, "reader", "writer"), (writer, reader), ToolEffect.IDEMPOTENT)
    trial = asyncio.run(try_tool_call(wrap))
    # The one that only reads leaves nothing behind, so it isn't recorded.
    [start] = _starts(trial.events)
    assert start.tool_name == "candidate"
    assert start.payload["place"] == {"name": "copy", "workspace_id": "copy-1", "tool": "writer"}
    assert (start.payload["key"], start.payload["effect"]) == ("writer", "idempotent")
    kinds = [event.type for event in trial.events]
    call = trial.events[kinds.index(EventType.TOOL_CALL_STARTED)]
    for name in ("tool_call_id", "tool_round_id", "model_step_id", "idempotency_key"):
        assert start.payload[name] == call.payload[name]
    assert (
        kinds.index(EventType.TOOL_CALL_STARTED)
        < kinds.index(EventType.TOOL_PLACE_STARTED)
        < kinds.index(EventType.TOOL_CALL_COMPLETED)
    )


def test_a_refused_run_records_no_start(tmp_path: Path) -> None:
    writer = Probe(name="writer")
    wrap = Wrap(_in(tmp_path, "writer"), (writer,), ToolEffect.IDEMPOTENT)
    policy = Decide(
        lambda request: (
            ToolPolicyDecision.ALLOW if request.place is None else ToolPolicyDecision.DENY
        )
    )
    trial = asyncio.run(try_tool_call(wrap, tool_policy=policy))
    assert not _starts(trial.events) and not writer.contexts


def test_the_tool_does_not_run_when_its_start_cannot_be_stored(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from cayu.runtime._event_writer import RuntimeEventWriter

    emit = RuntimeEventWriter.emit

    async def failing(self: Any, event: Event, *args: Any, **kwargs: Any) -> Event:
        if event.type == EventType.TOOL_PLACE_STARTED:
            raise OSError("the store is down")
        return await emit(self, event, *args, **kwargs)

    monkeypatch.setattr(RuntimeEventWriter, "emit", failing)
    writer = Probe(name="writer")
    wrap = Wrap(_in(tmp_path, "writer"), (writer,), ToolEffect.IDEMPOTENT)
    trial = asyncio.run(try_tool_call(wrap))
    assert not writer.contexts
    assert trial.result is None or trial.result.is_error
    assert trial.places == ()


@pytest.mark.parametrize("ends", ["grant", "deadline", "write"])
def test_a_start_refused_after_its_event_is_taken_back(
    tmp_path: Path, monkeypatch: Any, ends: str
) -> None:
    from cayu import resource_access
    from cayu.runtime._event_writer import RuntimeEventWriter
    from cayu.runtime._tool_invocation import places

    emit, stored = RuntimeEventWriter.emit, []
    require_dispatch, deadline = resource_access.require_dispatch, places.current_execution_deadline

    async def storing(self: Any, event: Event, *args: Any, **kwargs: Any) -> Event:
        written = await emit(self, event, *args, **kwargs)
        if event.type == EventType.TOOL_PLACE_STARTED and event.payload["key"] == "second":
            stored.append(event)
            if ends == "write":
                raise OSError("a sink failed after the event was stored")
        return written

    async def dispatch(**options: Any) -> None:
        if ends == "grant" and stored:
            raise PermissionError("withdrawn")
        await require_dispatch(**options)

    def current() -> Any:
        if ends == "deadline" and stored:
            return ExecutionDeadline(expires_at=datetime(2020, 1, 1, tzinfo=UTC))
        return deadline()

    monkeypatch.setattr(RuntimeEventWriter, "emit", storing)
    monkeypatch.setattr(resource_access, "require_dispatch", dispatch)
    monkeypatch.setattr(places, "current_execution_deadline", current)
    first, second = Probe(name="first"), Probe(name="second")
    wrap = Wrap(_in(tmp_path, "first", "second"), (first, second), ToolEffect.EXTERNAL)
    trial = asyncio.run(try_tool_call(wrap))
    assert len(first.contexts) == 1 and not second.contexts and len(stored) == 1
    [back] = [e for e in trial.events if e.type == EventType.TOOL_PLACE_NOT_STARTED]
    assert back.payload["key"] == "second"
    # Whoever settles the unknown outcome looks only where something ran.
    assert trial.places == (
        {"place": "copy", "workspace_id": "copy-1", "tool": "first", "runs": 1},
    )


def test_a_command_its_policy_refuses_takes_the_start_back(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        place = ToolPlace("copy", LocalWorkspace(tmp_path), LocalRunner(tmp_path))
        await ctx.tools.run("exec_command", {"argv": ["ls"]}, at=place)
        raise LookupError("after the refusal")

    wrap = Wrap(body, (ExecCommandTool(policy=DenyCommands()),), ToolEffect.EXTERNAL)
    trial = asyncio.run(try_tool_call(wrap))
    assert len(_starts(trial.events)) == 1 and trial.places == ()


def test_an_external_call_that_raises_names_what_had_started(tmp_path: Path) -> None:
    async def body(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        await _in(tmp_path, "writer", twice="writer")(wrap, ctx)
        raise LookupError("after its tools ran")

    wrap = Wrap(body, (Probe(name="writer"),), ToolEffect.EXTERNAL)
    trial = asyncio.run(try_tool_call(wrap))
    [unknown] = [e for e in trial.events if e.type == EventType.TOOL_EFFECT_OUTCOME_UNKNOWN]
    assert unknown.payload["places"] == [
        {"place": "copy", "workspace_id": "copy-1", "tool": "writer", "runs": 2}
    ]
    assert trial.places == tuple(unknown.payload["places"])


def test_an_external_call_without_places_records_none() -> None:
    async def raises(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        raise LookupError("no place")

    trial = asyncio.run(try_tool_call(Probe(raises, effect=ToolEffect.EXTERNAL)))
    [unknown] = [e for e in trial.events if e.type == EventType.TOOL_EFFECT_OUTCOME_UNKNOWN]
    assert "places" not in unknown.payload


def test_an_earlier_release_can_read_the_type() -> None:
    # It refuses a type it doesn't know, except in the ``custom.`` namespace.
    for kind in (EventType.TOOL_PLACE_STARTED, EventType.TOOL_PLACE_NOT_STARTED):
        assert _validate_custom_event_type(kind.value)


# -- A call cut off inside a place ------------------------------------------------------


async def _die(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    os._exit(137)


def _die_after_the_event() -> None:
    from cayu.runtime._event_writer import RuntimeEventWriter

    emit = RuntimeEventWriter.emit

    async def emit_and_die(self: Any, event: Event, *args: Any, **kwargs: Any) -> Event:
        written = await emit(self, event, *args, **kwargs)
        if event.type == EventType.TOOL_PLACE_STARTED and event.payload["key"] == "last":
            os._exit(137)
        return written

    RuntimeEventWriter.emit = emit_and_die


def _application(root: Path, die: bool) -> CayuApp:
    last = Probe(_die if die else None, name="last")
    tool = Wrap(_in(root, "writer", "last"), (Probe(name="writer"), last), ToolEffect.IDEMPOTENT)
    # What the policy, hooks and record name is the same in both processes.
    turns = [
        [
            ModelStreamEvent.tool_call(id="c0", name="candidate", arguments={}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        if die
        else [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
    ]
    app = CayuApp(enable_logging=False, session_store=SQLiteSessionStore(root / "cayu.db"))
    app.register_provider(ScriptedModelProvider(turns), default=True)
    app.register_agent(AgentSpec(name="a", model="scripted-model"), tools=[tool])
    return app


def _run_child(inside: bool) -> None:
    if not inside:
        _die_after_the_event()

    async def run() -> None:
        request = RunRequest(agent_name="a", session_id="s", messages=[Message.text("user", "go")])
        async for _ in _application(Path(os.environ[_ROOT]), die=True).run(request):
            pass

    asyncio.run(run())


@pytest.mark.parametrize("inside", [True, False], ids=["in-the-tool", "right-after-the-event"])
def test_recovery_names_the_places_a_cut_off_call_may_have_started_in(
    tmp_path: Path, inside: bool
) -> None:
    # Nothing stored tells these two apart, so both read as places to check.
    code = f"from tests.core.test_tool_place_starts import _run_child; _run_child({inside})"
    child = subprocess.run([sys.executable, "-c", code], env={**os.environ, _ROOT: str(tmp_path)})
    assert child.returncode == 137

    async def recover() -> list[Event]:
        app = _application(tmp_path, die=False)
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="s", inactive_for_seconds=0)
        )
        async for _ in app.resume(
            ResumeRequest(session_id="s", messages=[Message.text("user", "go on")])
        ):
            pass
        return await app.session_store.load_events("s")

    events = asyncio.run(recover())
    [ended] = [event for event in events if event.type == EventType.TOOL_CALL_FAILED]
    result = ended.payload["result"]
    assert result["structured"]["places"] == [
        {"place": "copy", "workspace_id": "copy-1", "tool": name, "runs": 1}
        for name in ("writer", "last")
    ]
    assert "It may have started writer in copy, last in copy" in result["content"]
    assert len(_starts(events)) == 2  # Nothing ran again.
