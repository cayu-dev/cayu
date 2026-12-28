"""A member decides what waits in their own conversations, in a generated organizations app.

The project is one `cayu new` writes, served by `cayu serve` with the auth target it was
generated with: `--identity-proxy` signs people in as a deployment's proxy does, and `--dev`
as a developer runs it. Only its model is scripted, and one agent whose tool needs approval
is added.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cayu.cli import main

if TYPE_CHECKING:
    import pytest

# The project's app factory in the test: the generated app, a scripted model and one more agent.
_FACTORY = """
import functools
import sys

from cayu import AgentSpec, CayuApp
from cayu.approvals import ToolArgumentReview
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.tools import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.tools.user_input import UserInputTool
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.notices import InMemoryNoticeStore

import app as project

# The command loads this file as a module of its own, so the test and the app share this one.
STATE = sys.modules["served_state"]


class Act(Tool):
    def __init__(self, name):
        self.spec = ToolSpec(
            name=name,
            description="Do it.",
            input_schema={"type": "object", "properties": {name: {"type": "string"} for name in ("body", "note")}},
            effect=ToolEffect.EXTERNAL,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:act", behavior_version=STATE.version, implementation_version="1"
            ),
        )
        super().__init__()

    async def run(self, ctx, args):
        STATE.sent.append(ctx.session_id)
        return ToolResult(content="Done.")


class ByName(ToolPolicy):
    async def authorize(self, request):
        if request.tool_name in ("send", "publish"):
            return ToolPolicyResult(
                decision=ToolPolicyDecision.REQUIRE_APPROVAL, reason="Approve it."
            )
        if request.tool_name == "remove":
            return ToolPolicyResult(decision=ToolPolicyDecision.DENY, reason="Never removed here.")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


MARKUP = '<a href="https://example.com">Click [here](https://example.com)</a> & more. '
QUESTION = {"question": "<b>Which</b> [city](https://example.com)?", "options": ["Oslo", "Rome"]}
# Two of these are more than a review shows at once, so the second is cut and read by itself.
LONG = MARKUP * 8000
# What the model calls in one step, by what the person said.
STEPS = {
    "Send it": [("send", {"body": "<b>Hi</b>"})],
    "Send a long one": [("send", {"body": LONG, "note": LONG}), ("publish", {})],
    "Do several": [("look_up", {}), ("send", {}), ("publish", {}), ("remove", {})],
    "Do what isn't there": [("send", {}), ("made_up", {})],
    "Ask me": [("ask_user", QUESTION)],
    "Ask me first": [("ask_user", QUESTION), ("look_up", {}), ("remove", {})],
}


def respond(request):
    if any(message.role == "tool" for message in request.messages):
        return [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]
    said = next(message for message in reversed(request.messages) if message.role == "user")
    calls = STEPS[said.content[0].text]
    return [
        *(
            ModelStreamEvent.tool_call(id=f"call-{index}", name=name, arguments=arguments)
            for index, (name, arguments) in enumerate(calls, start=1)
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def build_app(**options):
    options.setdefault("provider", ScriptedModelProvider(response_factory=respond))
    if STATE.review:
        policy = ToolArgumentReview({"send": ("body", "note")}, binding_key=b"k" * 32)
        project.CayuApp = functools.partial(CayuApp, human_review_policy=policy)
    app = project.build_app(**options)
    app._notice_store = InMemoryNoticeStore()
    app.register_agent(
        AgentSpec(name="sender", model="scripted"),
        tools=[*(Act(name) for name in ("send", "publish", "look_up", "remove")), UserInputTool()],
        tool_policy=ByName(),
    )
    STATE.app = app
    return app
"""

_TEST = '''
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from cayu.cli import main
from cayu.server.development_identity import DEVELOPMENT_PERSON_HEADER
from cayu.sessions import InterruptSessionRequest
from operations.demo_seed import seed
from test_app_database import migrated_database, requires_postgres  # noqa: F401

LOCAL = "http://127.0.0.1:8000"


@pytest.fixture
def serve(migrated_database, monkeypatch):
    seed()
    launched = {}
    state = ModuleType("served_state")
    state.sent = []
    state.review = False
    state.version = "1"
    monkeypatch.setitem(sys.modules, "served_state", state)
    uvicorn = ModuleType("uvicorn")
    uvicorn.run = lambda server, **options: launched.update(server=server)
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)

    def start(*arguments):
        # What an earlier `--identity-proxy` in this process set.
        for name in [name for name in os.environ if name.startswith("CAYU_PROXY_IDENTITY_")]:
            monkeypatch.delenv(name)
        assert main(["serve", *arguments]) == 0
        return TestClient(launched["server"], base_url=LOCAL, headers={"origin": LOCAL})

    start.state = state
    return start


def _person(subject, organization, role="member"):
    return {DEVELOPMENT_PERSON_HEADER: f"sub={subject}&org={organization}&role={role}"}


def _ask(client, headers, text="Send it"):
    """Start a conversation the whole organization can read, as the web app starts one."""

    labels = client.post(
        "/app/conversation-labels",
        json={"organization": "acme", "sharing": "organization"},
        headers=headers,
    ).json()
    run = {
        "agent_name": "sender",
        "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}],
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
        [approvals] = counted["by_kind"]
        assert (approvals["count"], approvals["to"]) == (1, "/inbox?kind=approval")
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
        # The count the Overview shows agrees with the list.
        assert client.get("/app/overview", headers=carol).json()["inbox"]["total"] == 0
        assert client.get("/app/inbox-review", headers=carol).json() == {
            "required": False,
            "purpose": None,
        }


@requires_postgres
def test_with_a_review_policy_a_member_decides_what_they_read(serve) -> None:
    serve.state.review = True
    carol = _person("carol", "acme")
    alice = _person("alice", "acme")
    with serve("--identity-proxy", "--as", "carol", "--org", "acme") as client:
        needs = client.get("/app/inbox-review", headers=carol).json()
        assert needs == {"required": True, "purpose": "approvals"}
        _ask(client, carol)
        _ask(client, carol)
        items = _items(client, carol)
        assert len(items) == 2

        def review(item, headers):
            path = f"/app/resources/sessions/{item['session_id']}/human-review"
            return client.get(path, params={"purpose": needs["purpose"]}, headers=headers)

        def settle(item, **body):
            path = f"/app/resources/inbox/{item['id']}/settle"
            return client.post(path, json={"decision": "approve", **body}, headers=carol)

        first, second = (review(item, carol).json() for item in items)
        assert first["fields"][0]["text"] == "&lt;b&gt;Hi&lt;/b&gt;"
        assert review(items[0], alice).status_code == 404
        # Neither without the reference of what was read, nor with another item's.
        assert settle(items[0]).status_code == 403
        assert settle(items[0], review_reference=second["reference"]).status_code in (403, 409)
        assert serve.state.sent == [] and len(_items(client, carol)) == 2
        assert settle(items[0], review_reference=first["reference"]).status_code == 200
        assert [item["id"] for item in _items(client, carol)] == [items[1]["id"]]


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


@requires_postgres
def test_what_the_browser_tests_are_answered(serve) -> None:
    """Record what these routes answer, for the web app's own tests to be answered with."""

    recorded = {"items": {}, "settled": {}, "states": {}, "refused": {}, "review": {}}
    carol = _person("carol", "acme")

    def read(path, **options):
        response = client.get(path, headers=carol, **options)
        assert response.status_code == 200, response.text
        return response.json()

    def wait(text):
        _ask(client, carol, text)
        # The newest is the one just asked for.
        return max(_items(client, carol), key=lambda item: item["created_at"])

    def settle(item, **body):
        path = f"/app/resources/inbox/{item['id']}/settle"
        return client.post(path, json=body, headers=carol)

    def refused(name, response, code=None):
        detail = response.json()["detail"]
        assert response.status_code in (403, 409), response.text
        assert code is None or detail["code"] == code, response.text
        recorded["refused"][name] = {"status": response.status_code, "json": response.json()}

    def stop(item):
        request = InterruptSessionRequest(session_id=item["session_id"], reason="Stopped.")

        async def interrupt():
            async for _event in serve.state.app.interrupt_session(request):
                pass

        client.portal.call(interrupt)

    with serve("--identity-proxy", "--as", "carol", "--org", "acme") as client:
        recorded["empty"] = read("/app/resources/inbox")
        recorded["needs"] = read("/app/inbox-review")
        for name, text, decision in (
            ("approval", "Send it", {"decision": "approve"}),
            ("several", "Do several", {"decision": "deny"}),
            ("unknown_tool", "Do what isn't there", {"decision": "deny"}),
            ("question", "Ask me", {"decision": "answer", "answer": "Rome"}),
        ):
            item = recorded["items"][name] = wait(text)
            path = f"/app/resources/inbox/{item['id']}"
            recorded["states"].setdefault("pending", read(path))
            settled = settle(item, **decision)
            assert settled.status_code == 200, settled.text
            recorded["settled"].setdefault(decision["decision"], settled.json())
            if name == "approval":
                refused("already_settled", settle(item, decision="deny"), "already_settled")
        for name, text, decision in (
            ("superseded", "Ask me", {"decision": "answer", "answer": "Rome"}),
            ("unavailable", "Send it", {"decision": "approve"}),
        ):
            item = wait(text)
            path = f"/app/resources/inbox/{item['id']}"
            stop(item)
            if name == "unavailable":
                # Stopping the conversation dismissed it. Only while that can't be read does
                # nothing say what became of it.
                conflict = settle(item, **decision).json()["detail"]
                assert conflict["code"] == "already_settled"
                assert conflict["item"]["settlement"]["decision"] == "dismiss"
                store = serve.state.app.session_store
                query = store.query_events

                async def without_the_stop(asked):
                    records = await query(asked)
                    return [r for r in records if r.event.payload.get("reason") != "Stopped."]

                store.query_events = without_the_stop
            refused(name, settle(item, **decision), name)
            recorded["states"][name] = read(path)
            assert recorded["states"][name]["status"] == name
        store.query_events = query
        updated = wait("Send it")
    serve.state.version = "2"
    with serve("--identity-proxy", "--as", "carol", "--org", "acme") as client:
        refused("profile_changed", settle(updated, decision="approve"), "profile_changed")
        # Only an operator adopts the update, so the page must not try.
        adoption = {"idempotency_key": "k", "reason": "r"}
        assert settle(updated, decision="approve", profile_adoption=adoption).status_code == 422
        assert [item["id"] for item in _items(client, carol)] == [updated["id"]]
        # This conversation has an environment, so a denial can't end it without the update
        # either. One without an environment takes the denial and ends.
        refused("profile_changed", settle(updated, decision="deny"), "profile_changed")
        assert [item["id"] for item in _items(client, carol)] == [updated["id"]]
        stop(updated)
    serve.state.review = True
    with serve("--identity-proxy", "--as", "carol", "--org", "acme") as client:
        needs = recorded["review"]["needs"] = read("/app/inbox-review")
        item = recorded["review"]["item"] = wait("Send a long one")
        refused("unread", settle(item, decision="approve"))
        path = f"/app/resources/sessions/{item['session_id']}/human-review"
        view = recorded["review"]["view"] = read(path, params={"purpose": needs["purpose"]})
        body = {"review_reference": view["reference"], "key": view["long_fields"][0]["key"]}
        whole = client.post(f"{path}/long-field", json=body, headers=carol)
        assert whole.status_code == 200, whole.text
        recorded["review"]["long_field"] = whole.json()
        # Answering a question also continues the other calls of its step.
        question = recorded["review"]["question"] = wait("Ask me first")
        path = f"/app/resources/sessions/{question['session_id']}/human-review"
        view = read(path, params={"purpose": needs["purpose"]})
        recorded["review"]["question_view"] = view
        before = serve.state.sent.count(question["session_id"])
        answer = {"decision": "answer", "answer": "Rome", "review_reference": view["reference"]}
        assert settle(question, **answer).status_code == 200
        for _attempt in range(500):
            if serve.state.sent.count(question["session_id"]) > before:
                break
            time.sleep(0.02)
        assert serve.state.sent.count(question["session_id"]) == before + 1
    Path(os.environ["RECORDED_ANSWERS"]).write_text(json.dumps(recorded), encoding="utf-8")
'''


# What the routes answered, for the generated web app's browser tests.
_ANSWERS = (
    Path(__file__).resolve().parents[2]
    / "src/cayu/cli/templates/app_web_organizations/e2e/inbox-answers.json"
)


def _stable(value: Any, names: dict[str, str] | None = None) -> Any:
    """``value`` with what differs on every run (ids, times, a review's tags) named instead."""

    names = {} if names is None else names
    if isinstance(value, dict):
        return {
            key: {"shown": "what the review returned"}
            if key == "reference" and item is not None
            else names.setdefault(item, f"{key}-{len(names) + 1}")
            if isinstance(item, str) and key in _RUN_IDS
            else "2026-01-05T10:00:00+00:00"
            if isinstance(item, str) and key.endswith("_at")
            # Without the session's id, and the identities that a changed profile lists.
            else re.sub(r"[0-9a-f-]{36}", "session_id", item).partition("\n")[0]
            if isinstance(item, str) and key == "message"
            else _stable(item, names)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_stable(item, names) for item in value]
    if isinstance(value, str) and len(value) > 2000:
        # The start of a long text is enough for a test that shows it.
        return value[: value.rindex(". ", 0, 500) + 1]
    return value


_RUN_IDS = {"id", "session_id", "attention_id", "interaction_id", "tool_round_id"}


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
    environment["RECORDED_ANSWERS"] = str(tmp_path / "answers.json")
    environment["CAYU_TEST_POSTGRES_DSN"] = _postgres_server_dsn
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_served.py"],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        # Four runs of a whole application, each on a database of its own.
        timeout=1200,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 passed" in result.stdout

    answers = _stable(json.loads((tmp_path / "answers.json").read_text(encoding="utf-8")))
    if os.environ.get("CAYU_RECORD_INBOX_ANSWERS"):
        _ANSWERS.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    assert json.loads(_ANSWERS.read_text(encoding="utf-8")) == answers, (
        "The routes no longer answer what the web app's browser tests are answered with. "
        "Run this test with CAYU_RECORD_INBOX_ANSWERS=1, then those tests."
    )
