"""`cayu session start` and `cayu session send` on a deployed Agent, through its own Cayu API."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from cayu import AgentSpec, CayuApp, Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.cli import _session_remote as session_remote
from cayu.cli import main
from cayu.evals import ScriptedModelProvider
from cayu.messages import MessageRole
from cayu.providers import ModelRequest, ModelStreamEvent
from cayu.server import ServerConfig, create_server
from cayu.server.auth import BasicAuth
from cayu.tools import ToolPolicy, ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult
from cayu.tools.user_input import UserInputTool

_APPLICATION = "example-agent"
_CLOUD = ["--application", _APPLICATION]


class _FakeCloud:
    """The Cayu Cloud reads the CLI makes before it talks to the Agent."""

    def __init__(self, *, application: str = _APPLICATION) -> None:
        self.application = application

    def request(self, method: str, path: str, **_: object) -> dict[str, object]:
        if path == "/v1/applications":
            return {"items": [{"id": self.application, "name": "Example Agent"}]}
        if path == f"/v1/applications/{self.application}/service":
            return {"status": "running", "cayu_url": "http://127.0.0.1/"}
        if path == f"/v1/applications/{self.application}/operator-credentials":
            return {
                "username": "operator",
                "password": "s3cret-password",
                "env": {"username": "CAYU_OPERATOR_USERNAME", "password": "CAYU_OPERATOR_PASSWORD"},
            }
        raise AssertionError(f"unexpected Cloud request {method} {path}")


class _Record(Tool):
    spec = ToolSpec(
        name="record",
        description="Record a note.",
        input_schema={"type": "object", "properties": {"note": {"type": "string"}}},
        effect=ToolEffect.IDEMPOTENT,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="Recorded.")


class _ApproveRecords(ToolPolicy):
    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name != "record":
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL, reason="Approve the note."
        )


def _respond(request: ModelRequest) -> list[ModelStreamEvent]:
    if any(message.role is MessageRole.TOOL for message in request.messages):
        return [
            ModelStreamEvent.text_delta("Finished."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]
    if request.model == "ask":
        call = ModelStreamEvent.tool_call(
            id="c1", name="ask_user", arguments={"question": "Which week?"}
        )
        return [call, ModelStreamEvent.completed({"finish_reason": "tool_calls"})]
    if request.model == "approve":
        call = ModelStreamEvent.tool_call(id="c1", name="record", arguments={"note": "x"})
        return [call, ModelStreamEvent.completed({"finish_reason": "tool_calls"})]
    if request.model == "break":
        raise RuntimeError("The provider is down.")
    said = [
        part.text
        for message in request.messages
        if message.role is MessageRole.USER
        for part in message.content
        if hasattr(part, "text")
    ]
    return [
        ModelStreamEvent.text_delta(f"You said: {said[-1]}"),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _app() -> CayuApp:
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider(response_factory=_respond), default=True)
    app.register_agent(AgentSpec(name="assistant", model="reply"))
    app.register_agent(AgentSpec(name="asker", model="ask"), tools=[UserInputTool()])
    app.register_agent(
        AgentSpec(name="approver", model="approve"),
        tools=[_Record()],
        tool_policy=_ApproveRecords(),
    )
    app.register_agent(AgentSpec(name="breaker", model="break"))
    return app


@pytest.fixture
def agent(monkeypatch) -> Iterator[TestClient]:
    """A deployed Agent: a protected Cayu server behind a fake Cayu Cloud."""

    monkeypatch.setattr("cayu.cli.cloud.cloud_client", lambda **_: _FakeCloud())
    server = create_server(
        _app(),
        config=ServerConfig.protected(BasicAuth(username="operator", password="s3cret-password")),
    )
    with TestClient(server, base_url="http://127.0.0.1") as client:
        monkeypatch.setattr(client, "close", lambda: None)
        monkeypatch.setattr("cayu.cli._cloud_agent_api.httpx.Client", lambda **_: client)
        yield client


def _json(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def test_start_on_a_deployed_agent_prints_the_reply_and_send_continues_it(agent, capsys) -> None:
    start = ["session", "start", "--agent", "assistant", "--message", "Hello", *_CLOUD]
    assert main([*start, "--session-id", "session-one", "--label", "team=ops", "--json"]) == 0
    started = _json(capsys)
    assert started["outcome"] == "completed"
    assert started["where"] == "cloud"
    assert started["reply"] == "You said: Hello"
    assert started["session"]["id"] == "session-one"
    assert started["session"]["status"] == "completed"
    assert started["session"]["labels"] == {"team": "ops"}
    assert started["failure"] is None and started["waiting_on"] == []

    send = ["session", "send", "session-one", "--message", "And again", *_CLOUD]
    assert main([*send, "--operation-id", "op-1"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines() == [
        "Sent the message to session session-one; it is completed.",
        "You said: And again",
    ]

    # The same operation ID again finds the message already sent and doesn't send it twice.
    assert main([*send, "--operation-id", "op-1", "--json"]) == 0
    captured = capsys.readouterr()
    again = json.loads(captured.out)
    assert "isn't sent again" in captured.err
    assert (again["outcome"], again["reply"], again["operation_id"]) == (
        "completed",
        "You said: And again",
        "op-1",
    )
    transcript = agent.get(
        "/api/sessions/session-one/transcript",
        params={"role": "user"},
        auth=("operator", "s3cret-password"),
    ).json()
    assert [m["content"][0]["text"] for m in transcript["messages"]] == ["Hello", "And again"]


def test_a_start_again_with_the_same_session_id_starts_nothing(agent, capsys) -> None:
    start = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD]
    assert main([*start, "--session-id", "session-twice"]) == 0
    capsys.readouterr()
    assert main([*start, "--session-id", "session-twice", "--json"]) == 1
    error = _json(capsys)["error"]
    assert error["code"] == "SESSION_START_FAILED"
    assert "already exists, so nothing was started" in error["message"]
    assert "cayu session show session-twice --application example-agent" in error["message"]


def test_a_run_that_waits_for_an_approval_or_a_question_says_what_it_waits_on(
    agent, capsys
) -> None:
    approval = ["session", "start", "--agent", "approver", "--message", "Note it", *_CLOUD]
    assert main([*approval, "--session-id", "session-approval", "--json"]) == 0
    waiting = _json(capsys)
    assert waiting["outcome"] == "waiting"
    # A run stops at an approval or a question; the session waits on its pending action.
    assert waiting["session"]["status"] == "interrupted"
    assert [(item["kind"], item["tool_name"]) for item in waiting["waiting_on"]] == [
        ("tool_approval", "record")
    ]
    assert waiting["next"] == (
        "cayu inbox list --session session-approval --application example-agent"
    )

    # It takes no message until the approval is decided.
    send = ["session", "send", "session-approval", "--message", "More", *_CLOUD, "--json"]
    assert main(send) == 1
    refused = _json(capsys)["error"]
    assert refused["status_code"] == 409
    assert "pending tool approval" in refused["message"]
    assert refused["message"].endswith(
        "`cayu inbox list --session session-approval --application example-agent` shows what "
        "it waits on."
    )

    question = ["session", "start", "--agent", "asker", "--message", "Plan it", *_CLOUD]
    assert main([*question, "--session-id", "session-question"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Started session session-question; it is interrupted."
    assert lines[-1].startswith("It waits for a person (")
    assert lines[-1].endswith(
        "`cayu inbox list --session session-question --application example-agent`."
    )


def test_a_failed_run_exits_1_with_its_failure(agent, capsys) -> None:
    start = ["session", "start", "--agent", "breaker", "--message", "Go", *_CLOUD]
    assert main([*start, "--session-id", "session-broken", "--json"]) == 1
    failed = _json(capsys)
    assert (failed["outcome"], failed["session"]["status"]) == ("failed", "failed")
    assert failed["failure"]

    assert main([*start, "--session-id", "session-broken-2"]) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("Started session session-broken-2; it is failed.")
    assert captured.err.startswith("It failed: ")


def test_sending_to_a_session_the_agent_does_not_have_is_refused(agent, capsys) -> None:
    send = ["session", "send", "missing", "--message", "Hi", *_CLOUD, "--json"]
    assert main(send) == 1
    error = _json(capsys)["error"]
    assert error["code"] == "SESSION_SEND_FAILED"
    assert "not found" in error["message"].lower()


def test_an_unknown_application_is_refused_before_anything_is_sent(monkeypatch, capsys) -> None:
    class _NoSuchAgent(_FakeCloud):
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            if path == "/v1/applications":
                return {"items": []}
            return super().request(method, path, **kwargs)

    monkeypatch.setattr("cayu.cli.cloud.cloud_client", lambda **_: _NoSuchAgent())
    argv = ["session", "start", "--agent", "assistant", "--message", "Hi", "--json"]
    assert main([*argv, "--application", "nobody"]) == 1
    error = _json(capsys)["error"]
    assert error["code"] == "SESSION_START_FAILED"
    assert "nobody" in error["message"]


def _mock_agent(monkeypatch, handler) -> None:
    monkeypatch.setattr("cayu.cli.cloud.cloud_client", lambda **_: _FakeCloud())
    client = httpx.Client
    monkeypatch.setattr(
        "cayu.cli._cloud_agent_api.httpx.Client",
        lambda **_: client(transport=httpx.MockTransport(handler)),
    )


def _sse(*events: dict) -> bytes:
    return b"".join(
        b": ping\n\n" + f"id: x\ndata: {json.dumps(event)}\n\n".encode() for event in events
    )


_STARTED = {
    "type": "session.started",
    "session_id": "session-slow",
    "interaction_id": "interaction-1",
    "payload": {},
}


def test_a_refused_login_is_reported_with_its_category(monkeypatch, capsys) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "Missing or invalid credentials."})

    _mock_agent(monkeypatch, handler)
    argv = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD, "--json"]
    assert main(argv) == 1
    error = _json(capsys)["error"]
    assert (error["category"], error["status_code"]) == ("credentials_rejected", 401)


def test_a_run_that_outlives_the_wait_exits_124_and_says_how_to_read_it(
    monkeypatch, capsys
) -> None:
    reads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        reads.append(f"{request.method} {path}")
        if path == "/api/app":
            return httpx.Response(200, json={"name": "app"})
        if path == "/api/run":
            assert json.loads(request.content)["session_id"] == "session-slow"
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=_sse(_STARTED)
            )
        if path == "/api/sessions/session-slow":
            return httpx.Response(200, json={"id": "session-slow", "status": "running"})
        raise AssertionError(path)

    _mock_agent(monkeypatch, handler)
    monkeypatch.setattr(session_remote, "POLL_SECONDS", 0.001)
    argv = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD]
    argv += ["--session-id", "session-slow", "--wait-seconds", "0.05"]
    assert main(argv) == session_remote.EXIT_WAIT_TIMED_OUT == 124
    out = capsys.readouterr().out
    assert "still running after 0.05s and goes on" in out
    assert "`cayu session show session-slow --application example-agent`" in out
    assert reads.count("POST /api/run") == 1

    assert main([*argv, "--json"]) == 124
    payload = _json(capsys)
    assert (payload["outcome"], payload["reply"], payload["waited_seconds"]) == (
        "timed_out",
        None,
        0.05,
    )


def test_a_lost_answer_says_how_to_retry_without_a_second_session(monkeypatch, capsys) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/app":
            return httpx.Response(200, json={"name": "app"})
        if request.url.path in {"/api/run", "/api/resume"}:
            raise httpx.ReadTimeout("lost", request=request)
        raise AssertionError(request.url.path)

    _mock_agent(monkeypatch, handler)
    argv = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD, "--json"]
    assert main([*argv, "--session-id", "session-lost"]) == 1
    error = _json(capsys)["error"]
    assert (error["category"], error["session_id"]) == ("outcome_unknown", "session-lost")
    assert "--session-id session-lost can't start a second session" in error["message"]

    send = ["session", "send", "session-lost", "--message", "Hi", *_CLOUD, "--json"]
    assert main(send) == 1
    error = _json(capsys)["error"]
    assert error["category"] == "outcome_unknown"
    assert error["operation_id"].startswith("cli-session-send-")
    assert f"--operation-id {error['operation_id']}" in error["message"]


def test_a_sleeping_agent_is_woken_before_the_run_is_sent(monkeypatch, capsys) -> None:
    wakes = iter([True])

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/app":
            if next(wakes, False):
                return httpx.Response(
                    503, headers={"retry-after": "1"}, json={"detail": {"code": "starting"}}
                )
            return httpx.Response(200, json={"name": "app"})
        if path == "/api/run":
            completed = {**_STARTED, "type": "session.completed"}
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse(_STARTED, completed),
            )
        if path == "/api/sessions/session-slow":
            return httpx.Response(200, json={"id": "session-slow", "status": "completed"})
        if path == "/api/sessions/session-slow/transcript":
            assert request.url.params["interaction_id"] == "interaction-1"
            return httpx.Response(
                200,
                json={
                    "total_messages": 1,
                    "messages": [{"index": 1, "content": [{"type": "text", "text": "Hi!"}]}],
                },
            )
        raise AssertionError(path)

    _mock_agent(monkeypatch, handler)
    argv = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD]
    assert main([*argv, "--session-id", "session-slow"]) == 0
    captured = capsys.readouterr()
    assert "is waking up" in captured.err
    assert captured.out.splitlines() == ["Started session session-slow; it is completed.", "Hi!"]


def test_local_only_and_remote_only_options_are_refused_across(agent, capsys) -> None:
    argv = ["session", "start", "--agent", "assistant", "--message", "Hi", "--json"]
    assert main([*argv, *_CLOUD, "--subject", "alice"]) == 1
    assert "--subject applies to a local start" in _json(capsys)["error"]["message"]
    assert main([*argv, *_CLOUD, "--scripted-reply", "Hello"]) == 1
    assert "--scripted-reply" in _json(capsys)["error"]["message"]
    assert main([*argv, "--wait-seconds", "5"]) == 1
    assert "--wait-seconds applies only with" in _json(capsys)["error"]["message"]
    with pytest.raises(SystemExit) as exit_info:
        main([*argv, *_CLOUD, "--target", "module:factory"])
    assert exit_info.value.code == 2
    with pytest.raises(SystemExit) as exit_info:
        main(["session", "send", "session-one", "--message", "Hi"])
    assert exit_info.value.code == 2


def test_start_on_a_running_server_reads_its_authorization_from_the_environment(
    agent, monkeypatch, capsys
) -> None:
    import base64

    login = base64.b64encode(b"operator:s3cret-password").decode()
    monkeypatch.setenv("EXAMPLE_AUTHORIZATION", f"Basic {login}")
    argv = ["session", "start", "--agent", "approver", "--message", "Note it", "--json"]
    argv += ["--server-url", "http://127.0.0.1", "--authorization-env", "EXAMPLE_AUTHORIZATION"]
    assert main([*argv, "--session-id", "session-local-server"]) == 0
    payload = _json(capsys)
    assert (payload["where"], payload["outcome"]) == ("server", "waiting")
    assert payload["next"] == (
        "cayu session show session-local-server --server-url http://127.0.0.1 "
        "--authorization-env EXAMPLE_AUTHORIZATION"
    )
    assert login not in json.dumps(payload)


_COMMANDS = {
    "start": ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD],
    "send": ["session", "send", "session-slow", "--message", "Hi", *_CLOUD],
}


def _ended_run_agent(
    monkeypatch, *, session=None, transcript=None, stream: bytes | None = None
) -> list[str]:
    """An Agent whose run streams its start and end; the reads answer as given."""

    posts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/app":
            return httpx.Response(200, json={"name": "app"})
        if path in {"/api/run", "/api/resume"}:
            posts.append(path)
            body = json.loads(request.content)
            started = {**_STARTED, "session_id": body["session_id"]}
            content = stream or _sse(started, {**started, "type": "session.completed"})
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=content
            )
        if path.endswith("/transcript"):
            return transcript(request)
        if path.startswith("/api/sessions/"):
            return session(request)
        raise AssertionError(path)

    _mock_agent(monkeypatch, handler)
    return posts


def _completed(request: httpx.Request) -> httpx.Response:
    session_id = request.url.path.rsplit("/", 1)[-1]
    return httpx.Response(200, json={"id": session_id, "status": "completed"})


@pytest.mark.parametrize("command", ["start", "send"])
def test_a_reply_that_cant_be_read_after_a_completed_run_still_reports_it(
    monkeypatch, capsys, command
) -> None:
    posts = _ended_run_agent(
        monkeypatch,
        session=_completed,
        transcript=lambda request: httpx.Response(502, json={"detail": "Bad gateway"}),
    )
    assert main([*_COMMANDS[command], "--json"]) == 0
    payload = _json(capsys)
    session_id = payload["session"]["id"]
    assert (payload["outcome"], payload["reply"]) == ("completed", None)
    assert f"`cayu session transcript {session_id} --include-content" in payload["reply_error"]
    if command == "start":
        assert session_id.startswith("session-")
    else:
        assert payload["operation_id"].startswith("cli-session-send-")

    assert main(_COMMANDS[command]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith(f"{'Started session' if command == 'start' else 'Sent'}")
    assert "it is completed." in captured.out
    assert "The reply couldn't be read" in captured.err
    assert len(posts) == 2


@pytest.mark.parametrize("command", ["start", "send"])
def test_a_session_that_cant_be_read_after_admission_names_what_a_retry_needs(
    monkeypatch, capsys, command
) -> None:
    def timing_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    monkeypatch.setattr(session_remote, "POLL_SECONDS", 0.001)
    posts = _ended_run_agent(monkeypatch, session=timing_out)
    assert main([*_COMMANDS[command], "--wait-seconds", "0.05", "--json"]) == 1
    error = _json(capsys)["error"]
    session_id = error["session_id"]
    assert f"cayu session show {session_id} --application example-agent" in error["message"]
    if command == "start":
        assert session_id.startswith("session-")
        assert f"Session {session_id} started" in error["message"]
        assert "Don't start it again" in error["message"]
    else:
        operation = error["operation_id"]
        assert operation.startswith("cli-session-send-")
        assert f"--operation-id {operation} won't send it twice" in error["message"]
    assert len(posts) == 1


def test_a_quiet_stream_ends_at_the_wait_not_at_the_next_frame(monkeypatch, capsys) -> None:
    import time

    def quiet() -> Iterator[bytes]:
        yield f"data: {json.dumps(_STARTED)}\n\n".encode()
        time.sleep(5)
        yield b": ping\n\n"

    monkeypatch.setattr(session_remote, "POLL_SECONDS", 0.001)
    _ended_run_agent(
        monkeypatch,
        session=lambda request: httpx.Response(
            200, json={"id": "session-slow", "status": "running"}
        ),
        stream=quiet(),  # type: ignore[arg-type]
    )
    began = time.monotonic()
    argv = [*_COMMANDS["start"], "--session-id", "session-slow", "--wait-seconds", "0.2"]
    assert main(argv) == 124
    assert time.monotonic() - began < 3
    assert "still running after 0.2s" in capsys.readouterr().out


def test_remote_text_is_escaped_in_table_output(monkeypatch, capsys) -> None:
    # A status no Cayu sends never settles, so the wait runs out and prints it.
    monkeypatch.setattr(session_remote, "POLL_SECONDS", 0.001)
    _ended_run_agent(
        monkeypatch,
        session=lambda request: httpx.Response(
            200, json={"id": "session-slow", "status": "completed\x1b]52;c;eA==\x07"}
        ),
        transcript=lambda request: httpx.Response(200, json={"messages": []}),
    )
    argv = [*_COMMANDS["start"], "--session-id", "session-slow", "--wait-seconds", "0.05"]
    assert main(argv) == 124
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out
    assert "completed\\x1b]52;c;eA==\\x07" in out


def test_an_output_that_is_the_cloud_context_is_refused_before_it_is_opened(
    agent, tmp_path, capsys
) -> None:
    context = tmp_path / "context.json"
    context.write_text('{"kept": true}', encoding="utf-8")
    argv = [*_COMMANDS["start"], "--context", str(context), "--output", str(context)]
    assert main(argv) == 1
    assert "output must not refer to an input file" in capsys.readouterr().err
    assert context.read_text(encoding="utf-8") == '{"kept": true}'
