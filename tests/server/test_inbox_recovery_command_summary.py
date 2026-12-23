"""A call killed mid-command still says what it ran, and never its arguments.

The worker process runs ``exec_command`` on a ``LocalRunner`` and is killed while
the shell sleeps before ``git push`` with a token in its URL. After the orphaned run
is reconciled, the recovery item and ``session tools`` show the command summary
recorded on ``runner.exec.started``: program names and one effect class.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from tests.core.pending_action_conformance import _pending_call
from tests.server._command_summary_crash_worker import SESSION, build, open_store
from tests.server.test_inbox_failed_session_recovery import (
    _PROVIDER,
    ARGUMENTS,
    CALL,
    ROUND,
    _items,
    _with_client,
)
from tests.server.test_inbox_failed_session_recovery import SESSION as FAILED_SESSION
from tests.server.test_inbox_failed_session_recovery import _app as _failed_app
from tests.server.test_server_inbox import _as, _authenticate

from cayu.cli.inbox import _print_state
from cayu.cli.session import _runner_commands_cell
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.server import ServerConfig, create_server
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.storage import SQLiteSessionStore

_TOKEN = "ghp_FAKETOKEN0123456789abcdef"
_PASSWORD = "hunter2plainpass"
_STATIC = f"sleep 30; git push https://deploy:{_TOKEN}@example.invalid/x.git main"
_DYNAMIC = (
    f"sleep 30; ./deploy-tool --token {_TOKEN}; "
    f"git push https://user:{_PASSWORD}@example.invalid/x.git main"
)


async def _wait_for_command_start(root: Path, worker: subprocess.Popen) -> None:
    store = open_store(root)
    try:
        deadline = time.monotonic() + 60
        while True:
            assert worker.poll() is None, (root / "worker.log").read_text()
            assert time.monotonic() < deadline, "The command never started."
            try:
                events = await store.load_events(SESSION)
            except KeyError:
                events = []
            if any(
                event.type is EventType.RUNNER_EXEC_STARTED
                and event.payload.get("tool_call_id") == "call-crash"
                for event in events
            ):
                return
            await asyncio.sleep(0.1)
    finally:
        await store.close()


def _kill_mid_command(root: Path, scope: str, shell: str) -> None:
    with (root / "worker.log").open("w") as log:
        worker = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tests.server._command_summary_crash_worker",
                str(root),
                scope,
                shell,
            ],
            stdout=log,
            stderr=log,
        )
        try:
            asyncio.run(_wait_for_command_start(root, worker))
        finally:
            # Only this test's own worker, with no graceful Runtime cleanup.
            worker.kill()
            worker.wait(timeout=30)


@pytest.mark.parametrize(
    ("scope", "shell", "withheld"),
    [
        ("static", _STATIC, False),
        # A vault makes the round's secrets dynamic: an unlisted program is withheld.
        ("dynamic", _DYNAMIC, True),
    ],
)
def test_a_call_killed_mid_command_shows_its_summary_and_never_its_arguments(
    tmp_path, capsys, scope, shell, withheld
) -> None:
    _kill_mid_command(tmp_path, scope, shell)

    async def inspect():
        app = build(tmp_path, scope)
        try:
            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            transport = httpx.ASGITransport(
                app=create_server(app, config=ServerConfig.protected(_authenticate))
            )
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                listed = await client.get("/api/inbox", headers=_as("signer"))
                assert listed.status_code == 200, listed.text
                [item] = listed.json()["items"]
                state = await client.get(f"/api/inbox/{item['id']}", headers=_as("signer"))
                assert state.status_code == 200, state.text
                tools = await client.get(
                    f"/api/sessions/{item['session_id']}/tool-calls",
                    params={"limit": 500},
                    headers=_as("signer"),
                )
                assert tools.status_code == 200, tools.text
            events = await app.session_store.load_events(SESSION)
            return item, state.json(), tools.json(), events
        finally:
            await app.session_store.close()

    item, state, tools, events = asyncio.run(inspect())

    summary = {"programs": ["sleep", "git"], "effect_class": "push", "programs_withheld": withheld}
    assert item["kind"] == "recovery"
    # The list reads the store per page, so only the single-item read carries it.
    assert item["command_summary"] is None
    assert state["item"]["command_summary"] == summary
    _print_state(state)
    printed = capsys.readouterr().out
    expected_row = "sleep, git (push)" + (", more withheld" if withheld else "")
    assert f"command    {expected_row}\n" in printed

    [crashed] = [call for call in tools["calls"] if call["status"] == "running"]
    assert crashed["runner_commands"] == []
    assert crashed["unfinished_runner_commands"] == [{"adapter": "local", "summary": summary}]
    assert _runner_commands_cell(crashed) == "local sleep, git (push) unfinished"

    [started] = [
        event
        for event in events
        if event.type is EventType.RUNNER_EXEC_STARTED
        and event.payload["tool_call_id"] == "call-crash"
    ]
    assert started.payload["command"] == {
        "kind": "shell",
        "arguments_state": "unavailable",
        "summary": summary,
    }
    for text in (
        json.dumps([event.payload for event in events]),
        json.dumps(item),
        json.dumps(state),
        json.dumps(tools),
        printed,
    ):
        for secret in (_TOKEN, _PASSWORD, "deploy-tool", "example.invalid"):
            assert secret not in text


def _ran(program: str, effect_class: str) -> dict:
    return {"programs": [program], "effect_class": effect_class, "programs_withheld": False}


@pytest.mark.parametrize(
    ("own", "expected"),
    [
        (
            [_ran("git", "push"), _ran("curl", "network")],
            {"programs": ["git", "curl"], "effect_class": "push", "programs_withheld": False},
        ),
        # A push after the eighth command still sets the class; the names past
        # eight are withheld.
        (
            [*(_ran(f"tool{index}", "read_only") for index in range(9)), _ran("git", "push")],
            {
                "programs": [f"tool{index}" for index in range(8)],
                "effect_class": "push",
                "programs_withheld": True,
            },
        ),
    ],
)
def test_the_summary_is_read_past_more_than_a_page_of_earlier_commands(
    tmp_path, own, expected
) -> None:
    """The item reads back from the newest events to the call's own start, so many
    earlier ``exec_command`` calls don't hide its commands; all of them merge into one."""

    assert _recovery_command_summary(tmp_path, own) == expected


@pytest.mark.parametrize("own", [[], [_ran("ls", "read_only")]])
def test_a_scan_that_never_reaches_the_calls_start_fails_closed(tmp_path, own) -> None:
    """More later commands of the tool than one read holds hide the call's start, and
    maybe its commands: the item can't claim it ran nothing, or only what was read."""

    assert _recovery_command_summary(tmp_path, own, later=250) == {
        "programs": [],
        "effect_class": "unknown",
        "programs_withheld": True,
    }


def _recovery_command_summary(tmp_path, own: list[dict], *, later: int = 0) -> dict | None:
    """A failed session's recovery item after 120 earlier ``exec_command`` calls; its
    call ran ``own``, then ``later`` commands of other calls in its round started."""

    def runner_started(call: str, identity: dict, summary: dict) -> Event:
        return Event(
            type=EventType.RUNNER_EXEC_STARTED,
            session_id=FAILED_SESSION,
            tool_name="exec_command",
            payload={
                **identity,
                "tool_call_id": call,
                "execution_id": f"execution-{call}-{summary['programs'][0]}",
                "command": {"kind": "shell", "arguments_state": "unavailable", "summary": summary},
            },
        )

    async def scenario(store):
        await store.create(
            RunRequest(
                agent_name="verifier",
                session_id=FAILED_SESSION,
                messages=[Message.text("user", "verify")],
            ),
            identity=SessionIdentity(provider_name=_PROVIDER.name, model="fake-model"),
        )
        listed = {"programs": ["ls"], "effect_class": "read_only", "programs_withheld": False}
        for index in range(120):
            identity = {
                "model_step_id": f"mstep_{index:032x}",
                "model_attempt_id": f"matt_{index:032x}",
                "tool_round_id": f"tround_{index:032x}",
            }
            call = f"earlier-{index}"
            await store.append_events(
                FAILED_SESSION,
                [
                    Event(
                        type=EventType.TOOL_CALL_STARTED,
                        session_id=FAILED_SESSION,
                        tool_name="exec_command",
                        payload={**identity, "tool_call_id": call},
                    ),
                    runner_started(call, identity, listed),
                    Event(
                        type=EventType.TOOL_CALL_COMPLETED,
                        session_id=FAILED_SESSION,
                        tool_name="exec_command",
                        payload={
                            **identity,
                            "tool_call_id": call,
                            "result": {"content": "", "is_error": False},
                        },
                    ),
                ],
            )
        await store.append_events(
            FAILED_SESSION,
            [
                Event(
                    type=EventType.TOOL_CALL_STARTED,
                    session_id=FAILED_SESSION,
                    tool_name="exec_command",
                    payload={**ROUND, "tool_call_id": CALL, "arguments": ARGUMENTS},
                ),
                *(runner_started(CALL, ROUND, summary) for summary in own),
                *(
                    runner_started(f"later-{index}", ROUND, _ran("ls", "read_only"))
                    for index in range(later)
                ),
                Event(
                    type=EventType.SESSION_FAILED,
                    session_id=FAILED_SESSION,
                    payload={"error": "The worker died.", "error_type": "WorkerLost"},
                ),
            ],
        )
        await store.checkpoint(
            FAILED_SESSION,
            {
                "pending_tool_round": {
                    **ROUND,
                    "agent_name": "verifier",
                    "tool_calls": [_pending_call(CALL, "exec_command", arguments=ARGUMENTS)],
                }
            },
        )
        await store.update_status(FAILED_SESSION, SessionStatus.FAILED)
        return await _with_client(_failed_app(store), _detail)

    async def run():
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite3")
        try:
            return await scenario(store)
        finally:
            await store.close()

    return asyncio.run(run())["item"]["command_summary"]


async def _detail(client: httpx.AsyncClient) -> dict:
    [item] = await _items(client)
    response = await client.get(f"/api/inbox/{item['id']}", headers=_as("signer"))
    assert response.status_code == 200, response.text
    return response.json()
