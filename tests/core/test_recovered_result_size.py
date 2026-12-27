"""Recovery commits its round when its own text is long enough to be moved or bounded."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_tool_place_starts import _die, _in
from tests.core.test_tool_runs import Probe, Wrap, _identity

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.artifacts import LocalArtifactStore
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType, copy_event
from cayu.messages import Message
from cayu.observability.hooks import AfterToolCallDecision, RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.runtime import _tool_round_recovery
from cayu.runtime._runtime_records import ToolCallOutcome, ToolCallRequest
from cayu.runtime._tool_invocation.terminal import (
    published_without_a_hook,
    terminal_result_payload_bytes,
)
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.sessions.requests import ResumeRequest, RunRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import ArtifactExternalizingToolResultPolicy
from cayu.tools.base import MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES, ToolEffect, ToolResult
from cayu.workspaces.local import LocalWorkspace

_ROOT = "CAYU_RECOVERED_SIZE_TEST_ROOT"


class _Replaces(RuntimeHook):
    execution_profile_identity = _identity("replaces")

    async def after_tool_call(self, context: Any) -> AfterToolCallDecision:
        return AfterToolCallDecision(
            action="modify", modified_result=ToolResult(content="a hook's text")
        )


class _LosesTheEnd(SQLiteSessionStore):
    """The process is gone after the artifact is written and before the call's end is."""

    invocation_lifecycle_command_version = 1

    async def append_events(self, session_id: str, events: list[Event]) -> None:
        if any(event.type == EventType.TOOL_CALL_FAILED for event in events):
            raise ConnectionError("gone")
        await super().append_events(session_id, events)


def _application(
    root: Path, *, inline: int | None, die: bool = False, store: Any = SQLiteSessionStore
) -> CayuApp:
    last = Probe(_die if die else None, name="last")
    tool = Wrap(_in(root, "writer", "last"), (Probe(name="writer"), last), ToolEffect.IDEMPOTENT)
    tool.spec = tool.spec.model_copy(
        update={"max_terminal_payload_bytes": MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES}
    )
    call = [
        ModelStreamEvent.tool_call(id="c0", name="candidate", arguments={}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]
    done = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
    app = CayuApp(
        enable_logging=False,
        session_store=store(root / "cayu.db"),
        runtime_hooks=[_Replaces()],
        tool_result_projection_policy=None
        if inline is None
        else ArtifactExternalizingToolResultPolicy(
            max_inline_bytes=inline, max_inline_token_estimate=None, preview_bytes=32
        ),
    )
    app.register_provider(ScriptedModelProvider([call if die else done]), default=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local", execution_profile_identity=_identity("local")),
            workspace=LocalWorkspace(root, workspace_id="w"),
            artifact_store=LocalArtifactStore(root / "artifacts", store_id="artifacts"),
        ),
        default=True,
    )
    app.register_agent(AgentSpec(name="a", model="scripted-model"), tools=[tool])
    return app


def _run_child(inline: int | None) -> None:
    async def run() -> None:
        request = RunRequest(agent_name="a", session_id="s", messages=[Message.text("user", "go")])
        async for _ in _application(Path(os.environ[_ROOT]), inline=inline, die=True).run(request):
            pass

    asyncio.run(run())


def _cut_off(root: Path, inline: int | None) -> None:
    code = f"from tests.core.test_recovered_result_size import _run_child; _run_child({inline})"
    child = subprocess.run([sys.executable, "-c", code], env={**os.environ, _ROOT: str(root)})
    assert child.returncode == 137


async def _start_more(store: Any, count: int) -> None:
    """What a tool stores when it opens ``count`` more places."""

    events = await store.load_events("s")
    [first, *_] = [event for event in events if event.type == EventType.TOOL_PLACE_STARTED]
    await store.append_events(
        "s",
        [
            Event(
                **{
                    **first.model_dump(exclude={"id", "timestamp"}),
                    "payload": {
                        **first.payload,
                        "key": f"more-{index}",
                        "place": {**first.payload["place"], "name": f"copy-{index}"},
                    },
                }
            )
            for index in range(count)
        ],
    )


async def _recover(app: CayuApp) -> list[Event]:
    await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id="s", inactive_for_seconds=0)
    )
    async for _ in app.resume(
        ResumeRequest(session_id="s", messages=[Message.text("user", "go on")])
    ):
        pass
    return await app.session_store.load_events("s")


def _ended(events: list[Event]) -> Event:
    assert events[-1].type == EventType.SESSION_COMPLETED
    # The hook ran, and what it offers instead of a recovered result is not taken.
    assert EventType.HOOK_COMPLETED in {event.type for event in events}
    [ended] = [event for event in events if event.type == EventType.TOOL_CALL_FAILED]
    assert "a hook's text" not in ended.payload["result"]["content"]
    return ended


@pytest.mark.parametrize(("inline", "more"), [(200, 0), (512, 6)], ids=["low-limit", "places"])
def test_a_recovery_text_moved_into_an_artifact_commits(
    tmp_path: Path, inline: int, more: int
) -> None:
    _cut_off(tmp_path, inline)

    async def scenario() -> None:
        app = _application(tmp_path, inline=inline)
        await _start_more(app.session_store, more)
        ended = _ended(await _recover(app))
        record = ended.payload["tool_result_projection"]
        assert record["status"] == "externalized"
        places = ended.payload["result"]["structured"]["places"]
        assert len(places) == 2 + more
        artifacts = LocalArtifactStore(tmp_path / "artifacts", store_id="artifacts")
        text = (await artifacts.read_bytes(record["artifact_id"])).content.decode()
        assert all(f"{item['tool']} in {item['place']}" in text for item in places)

    asyncio.run(scenario())


def test_a_recovery_cut_off_after_the_artifact_uses_it_again(tmp_path: Path) -> None:
    _cut_off(tmp_path, 200)
    folder = tmp_path / "artifacts"

    async def scenario() -> None:
        with pytest.raises(ConnectionError):
            await _recover(_application(tmp_path, inline=200, store=_LosesTheEnd))
        [written] = (await LocalArtifactStore(folder, store_id="artifacts").list()).artifacts
        ended = _ended(await _recover(_application(tmp_path, inline=200)))
        [kept] = (await LocalArtifactStore(folder, store_id="artifacts").list()).artifacts
        assert kept == written
        assert ended.payload["tool_result_projection"]["artifact_id"] == written.id

    asyncio.run(scenario())


def test_a_tools_own_limit_never_costs_the_places(tmp_path: Path) -> None:
    # The tool declares how much it returns; the runtime wrote this text, not the tool.
    _cut_off(tmp_path, None)

    async def scenario() -> None:
        app = _application(tmp_path, inline=None)
        await _start_more(app.session_store, 1500)
        ended = _ended(await _recover(app))
        result = ended.payload["result"]
        assert (
            terminal_result_payload_bytes(ToolResult(**result))
            > MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES
        )
        assert len(result["structured"]["places"]) == 1502
        assert "writer in copy-1499" in result["content"]

    asyncio.run(scenario())


def test_a_recovered_result_of_the_tool_over_its_limit_commits_as_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cut_off(tmp_path, None)
    # Read as text the tool wrote, as what a durable tool recovers is.
    monkeypatch.setattr(_tool_round_recovery, "is_unknown_recovered_result", lambda result: False)

    async def scenario() -> None:
        app = _application(tmp_path, inline=None)
        await _start_more(app.session_store, 1500)
        ended = _ended(await _recover(app))
        assert ended.payload["terminal_outcome"] == "invalid_tool_output"
        assert ended.payload["durable_value_error_code"] == "json_value_too_large"

    asyncio.run(scenario())


def test_only_what_publishing_records_may_change_a_planned_result() -> None:
    planned = ToolCallOutcome(
        ToolCallRequest(id="c0", name="t", arguments={}),
        ToolResult(content="planned", structured={"places": ["a"]}),
    )

    def check(result: ToolResult, **payload: Any) -> bool:
        before = Event(
            type=EventType.TOOL_CALL_COMPLETED,
            session_id="s",
            payload={"result": planned.result.model_dump(mode="json")},
        )
        after = copy_event(before)
        after.payload.update(result=result.model_dump(mode="json"), **payload)
        return published_without_a_hook(
            before, planned, after, ToolCallOutcome(planned.call, result)
        )

    moved = planned.result.model_copy(update={"content": "in an artifact"})
    record = {"original_bytes": len("planned")}
    assert check(planned.result)
    assert check(moved, tool_result_projection=record)
    assert not check(moved)
    assert not check(moved, tool_result_projection={"original_bytes": 1})
    emptied = moved.model_copy(update={"structured": {"places": []}})
    assert not check(emptied, tool_result_projection=record)
    size = {"durable_value_error_code": "json_value_too_large"}
    assert check(emptied, terminal_outcome="invalid_tool_output", **size)
    assert not check(emptied, **size)
