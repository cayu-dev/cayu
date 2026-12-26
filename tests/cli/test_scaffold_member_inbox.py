"""A member decides what waits in their own conversations, in a generated organizations app.

The project is one `cayu new` writes, served by `cayu serve` with the auth target it was
generated with: `--identity-proxy` signs people in as a deployment's proxy does, and `--dev`
as a developer runs it. Only its model is scripted, and one agent whose tool needs approval
is added.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from cayu.cli import main

if TYPE_CHECKING:
    import pytest

# The project's app factory in the test: the generated app, a scripted model and one more agent.
_FACTORY = """
import sys

from cayu import AgentSpec
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.tools import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.notices import InMemoryNoticeStore

import app as project

# The command loads this file as a module of its own, so the test and the app share this one.
STATE = sys.modules["served_state"]


class Send(Tool):
    spec = ToolSpec(
        name="send",
        description="Send it.",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.EXTERNAL,
    )

    async def run(self, ctx, args):
        STATE.sent.append(ctx.session_id)
        return ToolResult(content="Sent.")


class Ask(ToolPolicy):
    async def authorize(self, request):
        return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL, reason="Approve it.")


def respond(request):
    if any(message.role == "tool" for message in request.messages):
        return [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]
    return [
        ModelStreamEvent.tool_call(id="call-1", name="send", arguments={}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def build_app(**options):
    options.setdefault("provider", ScriptedModelProvider(response_factory=respond))
    app = project.build_app(**options)
    app._notice_store = InMemoryNoticeStore()
    app.register_agent(AgentSpec(name="sender", model="scripted"), tools=[Send()], tool_policy=Ask())
    STATE.app = app
    return app
"""

_TEST = '''
import sys
import time
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from cayu.cli import main
from cayu.server.development_identity import DEVELOPMENT_PERSON_HEADER
from operations.demo_seed import seed
from test_app_database import migrated_database, requires_postgres  # noqa: F401

LOCAL = "http://127.0.0.1:8000"


@pytest.fixture
def serve(migrated_database, monkeypatch):
    seed()
    launched = {}
    state = ModuleType("served_state")
    state.sent = []
    monkeypatch.setitem(sys.modules, "served_state", state)
    uvicorn = ModuleType("uvicorn")
    uvicorn.run = lambda server, **options: launched.update(server=server)
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)

    def start(*arguments):
        assert main(["serve", *arguments]) == 0
        return TestClient(launched["server"], base_url=LOCAL, headers={"origin": LOCAL})

    start.state = state
    return start


def _person(subject, organization, role="member"):
    return {DEVELOPMENT_PERSON_HEADER: f"sub={subject}&org={organization}&role={role}"}


def _ask(client, headers):
    """Start a conversation the whole organization can read, as the web app starts one."""

    labels = client.post(
        "/app/conversation-labels",
        json={"organization": "acme", "sharing": "organization"},
        headers=headers,
    ).json()
    run = {
        "agent_name": "sender",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Send it"}]}],
        "labels": labels,
    }
    response = client.post("/app/resources/runs", json=run, headers=headers)
    assert response.status_code == 200, response.text


def _items(client, headers, path="/app/resources/inbox"):
    items, cursor = [], None
    while True:
        query = {} if cursor is None else {"cursor": cursor}
        response = client.get(path, params=query, headers=headers)
        assert response.status_code == 200, response.text
        items += response.json()["items"]
        cursor = response.json()["next_cursor"]
        if cursor is None:
            return items


def _notice(client, app):
    client.portal.call(app.raise_notice, "scan", "The scan failed")


@requires_postgres
def test_deployed_a_member_decides_in_their_own_conversations_only(serve) -> None:
    carol = _person("carol", "acme")
    alice = _person("alice", "acme")
    dave = _person("dave", "globex")
    operator = _person("dana", "acme", "developer")
    with serve("--identity-proxy", "--as", "carol", "--org", "acme") as client:
        _ask(client, carol)
        _notice(client, serve.state.app)
        [item] = _items(client, carol)
        assert item["kind"] == "approval" and serve.state.sent == []
        assert client.get("/app/whoami", headers=carol).json()["may_decide"] is True
        counted = client.get("/app/overview", headers=carol).json()["inbox"]
        assert counted["by_kind"] == [
            {"kind": "approval", "label": "Approvals", "count": 1, "to": None}
        ]
        settle = f"/app/resources/inbox/{item['id']}/settle"
        approve = {"decision": "approve"}

        # Alice administers the organization and reads the conversation, but isn't its owner.
        conversation = f"/app/resources/sessions/{item['session_id']}"
        assert client.get(conversation, headers=alice).status_code == 200
        for other in (alice, dave):
            assert _items(client, other) == []
            assert client.post(settle, json=approve, headers=other).status_code == 404
            assert client.get("/app/overview", headers=other).json()["inbox"]["total"] == 0
        # Members never reach the operators' inbox, and operators keep all of it.
        assert client.get("/api/inbox", headers=carol).status_code == 403
        assert client.get("/app/inbox", headers=carol).status_code == 404
        kinds = {found["kind"] for found in _items(client, operator, "/api/inbox")}
        assert kinds == {"approval", "notice"}
        client.cookies.set("cayu-dev-person", "-")
        assert client.get("/app/resources/inbox").status_code == 401
        assert client.post(settle, json=approve).status_code == 401
        client.cookies.clear()
        assert serve.state.sent == []

        settled = client.post(settle, json=approve, headers=carol)
        assert settled.status_code == 200, settled.text
        assert settled.json()["item"]["settlement"]["decided_by"]["subject"] == "carol"
        for _attempt in range(500):
            if client.get(conversation, headers=carol).json()["status"] == "completed":
                break
            time.sleep(0.02)
        assert client.get(conversation, headers=carol).json()["status"] == "completed"
        assert len(serve.state.sent) == 1
        assert _items(client, carol) == []


@requires_postgres
def test_under_dev_the_rest_waits_on_the_developer_dashboard(serve) -> None:
    with serve("--dev") as client:
        assert client.post("/app/dev/sign-in", json={"subject": "carol"}).status_code == 204
        _ask(client, {})
        _notice(client, serve.state.app)
        assert [item["kind"] for item in _items(client, {})] == ["approval"]
        assert {item["kind"] for item in _items(client, {}, "/api/inbox")} == {
            "approval",
            "notice",
        }
        for kind in ("notice", "knowledge", "recovery"):
            assert client.get("/api/inbox", params={"kind": kind}).status_code == 200
        assert client.get("/cayu/inbox").status_code == 200
'''


def test_a_member_decides_in_a_served_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], _postgres_server_dsn: str
) -> None:
    assert main(["new", "acme-desk", "--preset", "b2b", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "acme-desk"
    pyproject = (project / "pyproject.toml").read_text(encoding="utf-8")
    assert 'auth = "cayu.server.environment_auth:OPERATOR_ONLY_AUTH"' in pyproject
    assert pyproject.count('factory = "app:build_app"') == 1
    (project / "pyproject.toml").write_text(
        pyproject.replace('factory = "app:build_app"', 'factory = "served:build_app"'),
        encoding="utf-8",
    )
    (project / "served.py").write_text(_FACTORY, encoding="utf-8")
    (project / "tests/test_served.py").write_text(_TEST, encoding="utf-8")
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("CAYU_", "APP_SIGN_IN"))
    }
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    environment["CAYU_TEST_POSTGRES_DSN"] = _postgres_server_dsn
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_served.py"],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
