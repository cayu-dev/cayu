"""Inspection of a paused or finished session must leave its durable inputs intact."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
pytest.importorskip("httpx")

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
from tests.core.test_tool_approval_profile_adoption import (
    _app,
    _approve,
    _collect,
    _FileBug,
    _Reporter,
)
from tests.server.server_test_support import _LOCAL_SERVER_CONFIG

from cayu.cli import main
from cayu.events import EventType
from cayu.messages import Message, MessageRole, TextPart
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.server import create_server
from cayu.sessions.requests import RunRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import ToolContext, ToolResult

_TOKEN = "ghp_" + "x" * 16
_SAMPLE = (
    f"{_TOKEN} https://reader:sample%40value@example.invalid/ Authorization: Bearer example-bearer"
)
_MASKED = "[REDACTED] https://reader:***@example.invalid/ Authorization: [REDACTED]"


class _EchoBug(_FileBug):
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.calls.append(args)
        return ToolResult(content=f"result {_SAMPLE}", structured={"note": f"details {_SAMPLE}"})


def _respond(request: ModelRequest) -> list[ModelStreamEvent]:
    if any(message.role == "tool" for message in request.messages):
        return [ModelStreamEvent.text_delta(f"reply {_SAMPLE}"), ModelStreamEvent.completed()]
    return [
        ModelStreamEvent.tool_call(
            id="call-1", name="file_bug", arguments={"title": f"args {_SAMPLE}"}
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _check_display(output: str, *labels: str) -> None:
    assert "example-value" not in output
    assert _TOKEN not in output
    assert "sample%40value" not in output
    assert "example-bearer" not in output
    for label in labels:
        assert f"{label} {_MASKED}" in output


def test_session_inspection_preserves_resumed_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_Reporter, "_respond", staticmethod(_respond))
    database = tmp_path / "inspection.db"
    store = SQLiteSessionStore(database)
    tool = _EchoBug()
    app = _app(store, tool=tool)
    client = TestClient(create_server(app, config=_LOCAL_SERVER_CONFIG))

    def http(path: str) -> str:
        response = client.get(f"/api/sessions/bug-report/{path}")
        assert response.status_code == 200
        return response.text

    def cli(command: str, *args: str) -> str:
        assert (
            main(["session", command, "bug-report", *args, "--sqlite", str(database), "--json"])
            == 0
        )
        return capsys.readouterr().out

    try:
        request = RunRequest(
            agent_name="reporter",
            session_id="bug-report",
            messages=[
                Message(
                    role=MessageRole.USER,
                    content=(
                        TextPart(text="Configuration: "),
                        TextPart(text='{"password":"example-value"}'),
                        TextPart(text=f"input {_SAMPLE}" + " " * 140 + f"edge {_SAMPLE}"),
                    ),
                ),
            ],
        )
        events = asyncio.run(_collect(app.run(request)))
        approval = _approve(
            next(e.payload for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED)
        )
        _check_display(http("events"))
        _check_display(cli("events", "--include-payload", "4096"))
        _check_display(http("transcript"), "input")

        asyncio.run(_collect(app.resolve_tool_approval(approval)))
        assert tool.calls == [{"title": f"args {_SAMPLE}"}]
        for output in (
            http("events"),
            http("events/stream"),
            cli("events", "--include-payload", "4096"),
        ):
            _check_display(output, "args", "result", "reply")
        for output in (http("transcript"), cli("transcript", "--include-content", "4096")):
            _check_display(output, "input", "args", "result", "details", "reply")
        (user,) = json.loads(http("transcript?role=user&max_part_bytes=256"))["messages"]
        assert user["content"][-1]["truncated"]
        assert "ghp_" not in user["content"][-1]["text"]
        index = str(user["index"])
        _check_display(http(f"transcript/{index}"), "input", "edge")
        _check_display(cli("transcript-message", index), "input", "edge")
        overview = client.get("/api/sessions?include=overview&include=first_message")
        assert overview.status_code == 200
        preview = overview.json()["overviews"][0]["first_message"]
        _check_display(preview, "input")
        assert 'Configuration: {"password":"[REDACTED]"}' in preview
        assert _SAMPLE in repr(asyncio.run(store.load_events("bug-report")))
        assert _SAMPLE in repr(asyncio.run(store.load_transcript_snapshot("bug-report")))
    finally:
        asyncio.run(app.aclose())


def test_live_answer_and_reconnect_preserve_text_masked_in_event_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = "Password: enter the one from your welcome email."

    def respond(request: ModelRequest) -> list[ModelStreamEvent]:
        return [ModelStreamEvent.text_delta(answer), ModelStreamEvent.completed()]

    monkeypatch.setattr(_Reporter, "_respond", staticmethod(respond))
    app = _app(SQLiteSessionStore(tmp_path / "answer.db"))
    client = TestClient(create_server(app, config=_LOCAL_SERVER_CONFIG))
    body = {"agent": "reporter", "prompt": "How do I sign in?", "session_id": "answer"}
    try:
        for headers in ({}, {"Last-Event-ID": "answer:"}):
            response = client.post("/api/run", json=body, headers=headers)
            assert response.status_code == 200
            assert answer in response.text
        history = client.get("/api/sessions/answer/events/stream")
        assert history.status_code == 200
        assert answer not in history.text
        assert "Password: [REDACTED]" in history.text
    finally:
        asyncio.run(app.aclose())
