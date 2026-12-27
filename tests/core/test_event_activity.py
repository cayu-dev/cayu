"""One outcome class for every event, and a session's events as lines without their payload."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, get_args

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu._event_outcomes import _TYPES, EVENT_OUTCOMES, EventOutcome, event_outcome
from cayu._event_schema import event_payload_policy
from cayu._validation import DURABLE_EVENT_LIMITS
from cayu.cli import main
from cayu.environments import Environment, EnvironmentSpec
from cayu.events import Event
from cayu.providers import ModelStreamEvent
from cayu.providers.base import ModelProvider, ModelRequest
from cayu.runners import LocalRunner
from cayu.sessions import EventActivity, InMemorySessionStore, event_activity, session_activity
from cayu.sessions import _event_activity as activity_module
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import EventRecord
from cayu.sessions.store import SessionStore
from cayu.storage import SQLiteSessionStore
from cayu.tools import ExecCommandTool, ReadFileTool
from cayu.tools._failure_owners import ToolFailureOwner
from cayu.tools.outcomes import _TOOL_CALL_TERMINAL_DISPOSITIONS
from cayu.workflows.commands import CommandResult, _completed_payload
from cayu.workspaces import LocalWorkspace

SECRET = "in-the-payload-only"


def _command_step(exit_code: int = 1, **ended: bool) -> dict[str, Any]:
    return _completed_payload(CommandResult("build", ("make",), exit_code, **ended))


class _Calls(ModelProvider):
    name = "fake"

    def __init__(self) -> None:
        self._turns = iter(
            [
                ModelStreamEvent.tool_call(
                    id="command", name="exec_command", arguments={"shell": f"echo {SECRET}; exit 3"}
                ),
                ModelStreamEvent.tool_call(
                    id="read", name="read_file", arguments={"path": f"{SECRET}.txt"}
                ),
                ModelStreamEvent.text_delta(SECRET),
            ]
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        yield next(self._turns)
        yield ModelStreamEvent.completed()


async def _run(store: SessionStore, root: Path) -> None:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(_Calls(), default=True)
    app.register_agent(
        AgentSpec(name="agent", model="model"), tools=[ExecCommandTool(), ReadFileTool()]
    )
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local"),
            workspace=LocalWorkspace(root, workspace_id="work"),
            runner=LocalRunner(root),
        ),
        default=True,
    )
    request = RunRequest(agent_name="agent", session_id="s", messages=[Message.text("user", "go")])
    async for _ in app.run(request):
        pass


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path) -> SessionStore:
    if request.param == "memory":
        return InMemorySessionStore()
    return SQLiteSessionStore(tmp_path / "cayu.db")


def test_every_event_type_has_one_class() -> None:
    counted = Counter(event_type for event_types in _TYPES.values() for event_type in event_types)
    assert [event_type for event_type in EventType if counted[event_type] != 1] == []


def test_a_tool_calls_ending_has_one_class_everywhere() -> None:
    assert all(
        EVENT_OUTCOMES[kind] == end for kind, end in _TOOL_CALL_TERMINAL_DISPOSITIONS.items()
    )


@pytest.mark.parametrize(
    ("event_type", "payload", "outcome"),
    [
        (EventType.TOOL_CALL_FAILED, {"interrupted": True}, "interrupted"),
        (EventType.TURN_COMPLETED, {"status": "failed"}, "failed"),
        (EventType.TURN_COMPLETED, {}, "unknown"),
        (EventType.WORKFLOW_STEP_COMPLETED, {"passed": False}, "failed"),
        (EventType.WORKFLOW_STEP_COMPLETED, {}, "completed"),
        (EventType.RUNNER_EXEC_COMPLETED, {"exit_code": 0, "timed_out": True}, "failed"),
        (EventType.RUNNER_EXEC_COMPLETED, {"exit_code": 1, "cancelled": True}, "interrupted"),
        (EventType.RUNNER_EXEC_COMPLETED, {}, "unknown"),
        (EventType.WORKFLOW_STEP_COMPLETED, _command_step(cancelled=True), "interrupted"),
        (EventType.WORKFLOW_STEP_COMPLETED, _command_step(timed_out=True), "failed"),
        (EventType.BUDGET_LIMIT_REACHED, {"action": "interrupt"}, "blocked"),
        (EventType.BUDGET_LIMIT_REACHED, {"action": "notify"}, "recorded"),
        (EventType.CREDENTIAL_PROXY_CHECKED, {"allowed": True}, "recorded"),
        (EventType.CREDENTIAL_PROXY_CHECKED, {"allowed": False}, "blocked"),
        (
            EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
            {"auxiliary_outcome": "completed"},
            "completed",
        ),
        (EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED, {"auxiliary_outcome": "timed_out"}, "failed"),
        (
            EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
            {"auxiliary_outcome": "outcome_unknown"},
            "unknown",
        ),
        ("custom.shop.failed", {}, "recorded"),
    ],
)
def test_the_payload_decides_where_the_type_cannot(event_type, payload, outcome) -> None:
    assert event_outcome(Event(type=event_type, session_id="s", payload=payload)) == outcome


@pytest.mark.anyio
async def test_a_run_reads_as_lines_without_its_content(store, tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    await _run(store, root)
    lines = await session_activity(store, "s", limit=1000)
    assert SECRET not in json.dumps([line.model_dump(mode="json") for line in lines])
    calls = {
        line.tool_call_id: (line.outcome, line.exit_code, line.failure_owner)
        for line in lines
        if line.event_type in ("tool.call.completed", "tool.call.failed")
    }
    # The code is the runner's to say, on a line with the same call id.
    assert calls["command"][1] is None
    (ran,) = [line for line in lines if line.event_type == "runner.exec.completed"]
    assert (ran.tool_call_id, ran.outcome, ran.exit_code) == ("command", "failed", 3)
    assert (calls["read"][0], calls["read"][1]) == ("failed", None)
    assert calls["read"][2] is not None
    assert lines[-1].event_type == "session.completed" and lines[-1].outcome == "completed"
    # The deltas are left out unless they are asked for.
    everything = await session_activity(store, "s", limit=1000, include_deltas=True)
    records = await store.query_events(EventQuery(session_id="s", limit=1000))
    assert SECRET in json.dumps([record.event.payload for record in records])
    assert list(everything) == [event_activity(record) for record in records]
    assert {line.event_type for line in everything} - {line.event_type for line in lines} == {
        "model.text.delta"
    }


@pytest.mark.anyio
@pytest.mark.parametrize("newest_first", [False, True])
@pytest.mark.parametrize("page_bytes", [1, 4000])
async def test_pages_hold_every_event_whatever_its_size(
    store, tmp_path, monkeypatch, newest_first, page_bytes
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    await _run(store, root)
    whole = await session_activity(store, "s", limit=1000, newest_first=newest_first)
    monkeypatch.setattr(activity_module, "_PAGE_BYTES", page_bytes)
    paged: list = []
    while True:
        edge = paged[-1].sequence if paged else None
        page = await session_activity(
            store,
            "s",
            limit=7,
            newest_first=newest_first,
            **{"before_sequence" if newest_first else "after_sequence": edge},
        )
        paged.extend(page)
        if len(page) < 7:
            break
    assert tuple(paged) == whole
    assert [line.sequence for line in whole] == sorted(
        (line.sequence for line in whole), reverse=newest_first
    )


@pytest.mark.anyio
async def test_a_session_that_does_not_exist_is_an_error(store) -> None:
    with pytest.raises(KeyError, match="missing"):
        await session_activity(store, "missing")


def _line(event_type: EventType | str, payload: dict[str, Any]) -> EventActivity:
    event = Event(type=event_type, session_id="s", payload=payload)
    return event_activity(EventRecord(sequence=1, event=event))


def test_a_line_never_reads_a_malformed_member() -> None:
    line = _line(EventType.RUNNER_EXEC_COMPLETED, {"tool_call_id": 7, "exit_code": True})
    assert (line.outcome, line.tool_call_id, line.exit_code) == ("unknown", None, None)


def test_a_workflows_command_step_says_its_exit_code() -> None:
    line = _line(EventType.WORKFLOW_STEP_COMPLETED, _command_step(3))
    assert (line.outcome, line.exit_code) == ("failed", 3)
    gate = {"kind": "gated_loop", "passed": False, "exit_code": 3}
    assert _line(EventType.WORKFLOW_STEP_COMPLETED, gate).exit_code is None


@pytest.mark.parametrize("event_type", [*EventType, "custom.shop.failed"])
def test_a_payload_gives_a_line_only_what_cayu_wrote_there(event_type) -> None:
    # Every field a line has, and what decides them, given by somebody else.
    code = 424242
    foreign: dict[str, Any] = {name: SECRET for name in EventActivity.model_fields}
    foreign |= dict.fromkeys(
        ("status", "action", "auxiliary_outcome", "error_type", "blocked_by", "reason"), SECRET
    )
    foreign["exit_code"] = code
    foreign["result"] = {"structured": dict(foreign), "content": SECRET}
    foreign["metadata"] = foreign["failure_evidence"] = dict(foreign["result"]["structured"])
    line = _line(event_type, foreign).model_dump()
    owner = line.pop("failure_owner")
    assert owner in (None, *get_args(ToolFailureOwner))
    assert line.pop("outcome") in get_args(EventOutcome)
    # Cayu's schema has these two on a few types.
    call_id, exit_code = line.pop("tool_call_id"), line.pop("exit_code")
    names = event_payload_policy(event_type).authority_keys if event_type in list(EventType) else ()
    assert call_id == (SECRET if "tool_call_id" in names else None)
    assert exit_code == (code if event_type == EventType.RUNNER_EXEC_COMPLETED else None)
    if event_type == "custom.shop.failed":
        assert (owner, call_id, exit_code) == (None, None, None)
    # The rest is the event's own envelope.
    assert SECRET not in str(line) and str(code) not in str(line)


@pytest.mark.anyio
async def test_a_store_that_cannot_bound_a_read_is_asked_for_small_pages(
    tmp_path, monkeypatch
) -> None:
    store = InMemorySessionStore()
    root = tmp_path / "root"
    root.mkdir()
    await _run(store, root)
    asked: list[int] = []
    query_events = store.query_events

    async def unsupported(query, *, max_bytes):
        raise NotImplementedError

    async def counted(query):
        asked.append(query.limit)
        return await query_events(query)

    monkeypatch.setattr(store, "query_events_bounded", unsupported)
    monkeypatch.setattr(store, "query_events", counted)
    lines = await session_activity(store, "s", limit=1000)
    largest = activity_module._PAGE_BYTES // DURABLE_EVENT_LIMITS.max_bytes
    assert set(asked) == {largest}
    assert lines[-1].event_type == "session.completed" and len(lines) > largest


def test_the_events_command_says_how_each_step_went(tmp_path, capsys) -> None:
    root = tmp_path / "root"
    root.mkdir()
    asyncio.run(_run(SQLiteSessionStore(tmp_path / "cayu.db"), root))
    target = ["session", "events", "s", "--sqlite", str(tmp_path / "cayu.db")]
    assert main([*target, "--type", "tool.call.failed", "--jsonl"]) == 0
    (row,) = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (row["outcome"], row["exit_code"]) == ("failed", None) and row["failure_owner"]
    assert main([*target, "--table"]) == 0
    assert "outcome" in capsys.readouterr().out.splitlines()[0]
