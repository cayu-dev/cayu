"""`cayu session start` and `cayu session send` on a deployed Agent, through its own Cayu API."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from cayu import AgentSpec, CayuApp, Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.cli import _cloud_agent_call, main
from cayu.cli import _session_remote as session_remote
from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_auth import CloudAuthError
from cayu.evals import ScriptedModelProvider
from cayu.messages import MessageRole
from cayu.providers import ModelRequest, ModelStreamEvent
from cayu.server import ServerConfig, create_server
from cayu.server.auth import BasicAuth
from cayu.server.development_identity import DevelopmentIdentityProxy
from cayu.server.proxy_identity import ProxyIdentityAuth
from cayu.tools import ToolPolicy, ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult
from cayu.tools.user_input import UserInputTool

_APPLICATION = "example-agent"
_CLOUD = ["--application", _APPLICATION]


def _own_sign_in() -> dict[str, object]:
    raise CloudApiError(
        "api_request_rejected",
        "This Agent uses its own sign-in.",
        status_code=409,
        code="agent_sign_in_required",
    )


class _FakeCloud:
    """The Cayu Cloud reads the CLI makes before it talks to the Agent. ``sign_in`` answers
    the person's Agent sign-in; by default the Agent uses its own sign-in."""

    def __init__(
        self, *, application: str = _APPLICATION, sign_in: Callable[[], dict] = _own_sign_in
    ) -> None:
        self.application = application
        self.sign_in = sign_in
        self.requests: list[str] = []

    def request(self, method: str, path: str, **_: object) -> dict[str, object]:
        self.requests.append(f"{method} {path}")
        if path == f"/v1/applications/{self.application}/sign-in/session":
            assert method == "POST"
            return self.sign_in()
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
    assert captured.err.splitlines()[-1].startswith("It failed: ")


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


# The person's path: Cayu Cloud signs them in to the Agent, and its router adds who they are.

_HOST = "example-agent.agents.example"
_IDENTITY = DevelopmentIdentityProxy(audience=f"cayu-agent:{_APPLICATION}")


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _SignIns:
    """Cayu Cloud's sign-ins for one person, and the Agent router in front of the Agent."""

    def __init__(self, agent: TestClient, *, role: str = "developer", clock: _Clock) -> None:
        self.agent = agent
        self.role = role
        self.clock = clock
        self.opened: list[str] = []
        self.ended: list[str] = []
        self.expired: set[str] = set()
        # Each request the Agent got, with the session it carried.
        self.sent: list[tuple[str, str | None]] = []
        # Called on a POST /api/run or /api/resume once it is answered: a long run.
        self.after_run: Callable[[], None] = lambda: None
        # How far Cloud's clock is from this machine's, in seconds.
        self.cloud_clock_offset = 0
        # Raised instead of opening a sign-in once this many are open: the CLI's login gone.
        self.login_lasts: int | None = None
        self.cloud = _FakeCloud(sign_in=self.open)

    def open(self) -> dict[str, object]:
        if self.login_lasts is not None and len(self.opened) >= self.login_lasts:
            raise CloudAuthError("auth_required", "Sign in with `cayu cloud login` again.")
        value = f"session-value-{len(self.opened) + 1:02d}" + "x" * 30
        self.opened.append(value)
        return {
            "url": f"https://{_HOST}",
            "cookie": "__Host-cayu-agent-session",
            "session": value,
            "sign_out_url": f"https://{_HOST}/.cayu/sign-out",
            "expires_at": int(time.time()) + self.cloud_clock_offset + 120,
            "role": self.role,
        }

    def route(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == _HOST and request.url.scheme == "https"
        # The person's sign-in is all the CLI sends: never the operator login.
        assert "authorization" not in request.headers
        cookie = request.headers.get("cookie", "")
        name, _, value = cookie.partition("=")
        assert name == "__Host-cayu-agent-session"
        if request.url.path == "/.cayu/sign-out":
            self.ended.append(value)
            return httpx.Response(200, text="Signed out")
        live = value in self.opened and value not in self.expired and value not in self.ended
        self.sent.append((f"{request.method} {request.url.path}", value if live else None))
        if not live:
            # As the router answers a session that ended.
            return httpx.Response(401, headers={"X-Cayu-Sign-In": "required"}, text="Sign in")
        headers = {
            key: item
            for key, item in request.headers.items()
            if key.lower() not in {"cookie", "host", "content-length"}
        }
        headers.update(_IDENTITY.headers("person-alice", org="org-example", role=self.role))
        answer = self.agent.request(
            request.method,
            request.url.raw_path.decode(),
            headers=headers,
            content=request.content,
        )
        if request.url.path in {"/api/run", "/api/resume"}:
            self.after_run()
        return httpx.Response(
            answer.status_code,
            headers=[
                (key, item)
                for key, item in answer.headers.multi_items()
                if key.lower() not in {"content-length", "content-encoding"}
            ],
            content=answer.content,
        )


@pytest.fixture
def person(monkeypatch) -> Iterator[_SignIns]:
    """A deployed Agent on Cayu Cloud's sign-in, reached as a person with a developer role."""

    auth = ProxyIdentityAuth(
        issuer=_IDENTITY.issuer,
        audience=_IDENTITY.audience,
        signing_keys=_IDENTITY.signing_keys(),
        fallback=BasicAuth(username="operator", password="s3cret-password"),
    )
    server = create_server(_app(), config=ServerConfig.protected(auth))
    clock = _Clock()
    monkeypatch.setattr(_cloud_agent_call, "_monotonic", clock)
    with TestClient(server, base_url=f"https://{_HOST}") as agent:
        sign_ins = _SignIns(agent, clock=clock)
        monkeypatch.setattr("cayu.cli.cloud.cloud_client", lambda **_: sign_ins.cloud)
        client = httpx.Client
        monkeypatch.setattr(
            "cayu.cli._cloud_agent_api.httpx.Client",
            lambda **_: client(transport=httpx.MockTransport(sign_ins.route)),
        )
        yield sign_ins


def _service_reads(cloud: _FakeCloud) -> list[str]:
    return [line for line in cloud.requests if "operator-credentials" in line]


def test_start_and_send_run_as_the_person_and_print_the_subject_the_agent_recorded(
    person, capsys
) -> None:
    start = ["session", "start", "--agent", "assistant", "--message", "Hello", *_CLOUD]
    assert main([*start, "--session-id", "session-person", "--json"]) == 0
    captured = capsys.readouterr()
    started = json.loads(captured.out)
    assert (started["outcome"], started["reply"]) == ("completed", "You said: Hello")
    assert (started["signed_in_as"], started["role"]) == ("person", "developer")
    # What the Agent recorded, not what the CLI was told.
    assert started["subject"] == "person-alice"
    assert "names no person" not in captured.err
    # One sign-in carried every request and was ended at the router afterwards, and the
    # operator login was never asked for.
    assert len(person.opened) == 1 and person.ended == person.opened
    assert {value for _, value in person.sent} == {person.opened[0]}
    assert _service_reads(person.cloud) == []
    for value in person.opened:
        assert value not in captured.out and value not in captured.err

    recorded = person.agent.get(
        "/api/sessions/session-person", auth=("operator", "s3cret-password")
    ).json()
    assert recorded["invocation"]["origin"] == {
        "trust": "server_verified",
        "subject": "person-alice",
        "tenant": "org-example",
    }

    send = ["session", "send", "session-person", "--message", "Again", *_CLOUD, "--json"]
    assert main(send) == 0
    sent = _json(capsys)
    assert (sent["outcome"], sent["reply"]) == ("completed", "You said: Again")
    assert (sent["signed_in_as"], sent["role"]) == ("person", "developer")
    # A message names no subject: the session's stays whoever started it.
    assert "subject" not in sent
    assert len(person.opened) == 2 and person.ended == person.opened


@pytest.mark.parametrize("command", ["start", "send"])
def test_reads_after_a_run_that_outlived_its_sign_in_open_a_fresh_one(
    person, capsys, command
) -> None:
    if command == "send":
        assert main(["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD]) == 0
        session_id = capsys.readouterr().out.split()[2].rstrip(";")
        argv = ["session", "send", session_id, "--message", "Long one", *_CLOUD, "--json"]
        before = len(person.opened)
    else:
        argv = ["session", "start", "--agent", "assistant", "--message", "Long one", *_CLOUD]
        argv += ["--session-id", "session-long", "--json"]
        before = 0

    def long_run() -> None:
        # The run streamed for longer than the sign-in lives: the router let it finish with
        # the identity it began with, and the sign-in has ended since.
        person.clock.now += 300
        person.expired.add(person.opened[-1])

    person.after_run = long_run
    assert main(argv) == 0
    payload = _json(capsys)
    assert (payload["outcome"], payload["signed_in_as"]) == ("completed", "person")
    if command == "start":
        assert payload["subject"] == "person-alice"
    first, second = person.opened[before:]
    run_path = "POST /api/run" if command == "start" else "POST /api/resume"
    requests = [request for request, _ in person.sent]
    ran_at = len(requests) - 1 - requests[::-1].index(run_path)
    # The run itself carried the first sign-in, so the Agent knew who asked.
    assert person.sent[ran_at][1] == first
    # Every read after it carried the fresh sign-in, never the ended one.
    reads = person.sent[ran_at + 1 :]
    assert reads and all(value == second for _, value in reads)
    # The ended one isn't signed out again; the fresh one is, when the command is done.
    assert first not in person.ended and person.ended[-1] == second


def test_a_member_is_told_only_developers_and_admins_may_and_nothing_is_sent(
    person, capsys
) -> None:
    person.role = "member"
    start = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD]
    assert main([*start, "--session-id", "session-member", "--json"]) == 1
    error = _json(capsys)["error"]
    assert error["status_code"] == 403
    assert error["message"] == (
        "The Agent lets only its developers and admins start a session this way, and you are "
        "signed in to it as member. Nothing was started."
    )
    assert person.ended == person.opened

    assert main(["session", "send", "session-member", "--message", "Hi", *_CLOUD]) == 1
    err = capsys.readouterr().err
    assert "lets only its developers and admins continue a session this way" in err
    assert "Nothing was sent." in err


def _refusing(status: int, code: str | None) -> Callable[[], dict]:
    def refuse() -> dict:
        raise CloudApiError(
            "agent_call_unsupported" if status == 404 else "api_request_rejected",
            "Refused.",
            status_code=status,
            code=code,
        )

    return refuse


@pytest.mark.parametrize(
    ("status", "code", "reason"),
    [
        (409, "agent_sign_in_required", "the Agent doesn't take Cayu Cloud's sign-in"),
        (403, "person_required", "an Organization API key signs no person in to an Agent"),
        (404, None, "this Cayu Cloud doesn't open Agent sign-ins for a person's own client"),
        (405, None, "this Cayu Cloud doesn't open Agent sign-ins for a person's own client"),
    ],
    ids=["own-sign-in", "api-key", "older-cloud-404", "older-cloud-405"],
)
@pytest.mark.parametrize("command", ["start", "send"])
def test_without_a_persons_sign_in_it_uses_the_operator_login_and_says_so(
    agent, monkeypatch, capsys, status, code, reason, command
) -> None:
    cloud = _FakeCloud(sign_in=_refusing(status, code))
    monkeypatch.setattr("cayu.cli.cloud.cloud_client", lambda **_: cloud)
    session_id = f"session-operator-{command}"
    start = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD]
    assert main([*start, "--session-id", session_id]) == 0
    captured = capsys.readouterr()
    assert captured.err.splitlines() == [
        f"Signed in with the Agent's operator login, so the session names no person: {reason}."
    ]
    argv = (
        [*start, "--session-id", f"{session_id}-json"]
        if command == "start"
        else ["session", "send", session_id, "--message", "More", *_CLOUD]
    )
    assert main([*argv, "--json"]) == 0
    payload = _json(capsys)
    assert (payload["signed_in_as"], payload["role"]) == ("operator", None)
    if command == "start":
        # The shared login's own name, as the Agent recorded it.
        assert payload["subject"] == "operator"
    assert _service_reads(cloud)


def test_a_refusal_that_is_the_persons_own_stops_before_anything_is_sent(
    agent, monkeypatch, capsys
) -> None:
    cloud = _FakeCloud(sign_in=_refusing(403, "agent_not_yours"))
    monkeypatch.setattr("cayu.cli.cloud.cloud_client", lambda **_: cloud)
    start = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD, "--json"]
    assert main(start) == 1
    error = _json(capsys)["error"]
    assert (error["code"], error["status_code"]) == ("SESSION_START_FAILED", 403)
    assert _service_reads(cloud) == []


def test_a_sign_in_the_router_ended_early_is_replaced_once_for_the_next_read(
    person, capsys
) -> None:
    # Ended before its time (the person signed out of the portal, say): the next read is
    # refused, and the command asks Cloud once for a fresh sign-in and reads again.
    person.after_run = lambda: person.expired.add(person.opened[-1])
    start = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD, "--json"]
    assert main(start) == 0
    payload = _json(capsys)
    assert (payload["outcome"], payload["subject"]) == ("completed", "person-alice")
    first, second = person.opened
    refused = [request for request, value in person.sent if value is None]
    assert len(refused) == 1 and refused[0].startswith("GET /api/sessions/")
    assert person.ended == [first, second]


@pytest.mark.parametrize(
    "offset", [-3600, -100, 100, 3600], ids=["behind-1h", "behind", "ahead", "ahead-1h"]
)
@pytest.mark.parametrize("command", ["start", "send"])
def test_a_cloud_clock_far_from_this_machines_opens_one_sign_in_per_command(
    person, capsys, offset, command
) -> None:
    # Cloud's `expires_at` says nothing this machine's clock can be trusted to compare with:
    # the sign-in's life is counted from when Cloud answered.
    person.cloud_clock_offset = offset
    start = ["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD]
    assert main([*start, "--session-id", "session-skew"]) == 0
    capsys.readouterr()
    if command == "send":
        argv = ["session", "send", "session-skew", "--message", "More", *_CLOUD]
        assert main(argv) == 0
        capsys.readouterr()
    # One sign-in for each command, each signed out when its command was done.
    assert len(person.opened) == (1 if command == "start" else 2)
    assert person.ended == person.opened


@pytest.mark.parametrize("command", ["start", "send"])
def test_a_login_gone_while_a_long_run_streamed_still_names_what_a_retry_needs(
    person, capsys, command
) -> None:
    if command == "send":
        assert main(["session", "start", "--agent", "assistant", "--message", "Hi", *_CLOUD]) == 0
        session_id = capsys.readouterr().out.split()[2].rstrip(";")
        argv = ["session", "send", session_id, "--message", "Long one", *_CLOUD, "--json"]
    else:
        argv = ["session", "start", "--agent", "assistant", "--message", "Long one", *_CLOUD]
        argv += ["--session-id", "session-logged-out", "--json"]
    person.login_lasts = len(person.opened) + 1

    def long_run() -> None:
        person.clock.now += 300
        person.expired.add(person.opened[-1])

    person.after_run = long_run
    assert main(argv) == 1
    error = _json(capsys)["error"]
    assert error["category"] == "auth_required"
    assert "cayu cloud login" in error["message"]
    if command == "start":
        assert error["session_id"] == "session-logged-out"
        assert "Session session-logged-out started" in error["message"]
    else:
        assert error["operation_id"].startswith("cli-session-send-")
        assert "won't send it twice" in error["message"]
