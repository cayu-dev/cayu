"""`cayu cloud agent call` keeps the person's Agent sign-in beside the login and reuses it."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from tests.cli.test_cloud_api_keys import _Cloud

from cayu.cli import _cloud_agent_call, _cloud_agent_sign_ins, _cloud_api, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient, CloudLogin
from cayu.cli._cloud_auth import CloudAuthCredentials, CloudAuthStore

_LIST = ("GET", "/v1/applications?lifecycle=all")
_OPEN = ("POST", "/v1/applications/my-agent/sign-in/session")
_HOST = "my-agent.agents.example"
_FIRST, _SECOND = "a" * 43, "b" * 43


def _opened(session: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "url": f"https://{_HOST}",
            "cookie": "__Host-cayu-agent-session",
            "session": session,
            "sign_out_url": f"https://{_HOST}/.cayu/sign-out",
            "expires_at": 1792000000,
            "role": "developer",
        },
    )


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., _Cloud]:
    """Cloud and the Agent's router, answering for a person signed in with a saved login."""

    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    clock = _Clock()
    monkeypatch.setattr(_cloud_agent_sign_ins, "_clock", clock)
    monkeypatch.setattr(_cloud_agent_call, "_monotonic", clock)
    real_client = httpx.Client

    def install(
        agent_answer: Callable[[httpx.Request], httpx.Response] | None = None,
        *,
        sessions: tuple[str, ...] = (_FIRST, _SECOND),
        person: str = "person-a",
        organization: str = "org-a",
    ) -> _Cloud:
        opened = iter(sessions)

        def at_agent(request: httpx.Request) -> httpx.Response:
            if agent_answer is not None:
                return agent_answer(request)
            return httpx.Response(200, json={"ok": True})

        _save_login(tmp_path, person)
        fake = _Cloud(
            {
                _LIST: httpx.Response(200, json={"items": [{"id": "my-agent", "name": "A"}]}),
                _OPEN: lambda _request: _opened(next(opened)),
                ("GET", "/app/whoami"): at_agent,
                ("POST", "/app/runs"): at_agent,
                ("POST", "/.cayu/sign-out"): lambda _request: httpx.Response(200),
            }
        )
        monkeypatch.setattr(
            _cloud_api.httpx,
            "Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
        )
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_client",
            lambda *_args, **_kwargs: CloudApiClient(
                api_url="https://cloud.example",
                api_key="login-token",
                login=CloudLogin(
                    path=tmp_path / "auth.json", user_id=person, organization_id=organization
                ),
            ),
        )
        fake.clock = clock  # type: ignore[attr-defined]
        return fake

    return install


def _save_login(tmp_path: Path, person: str) -> None:
    CloudAuthStore(tmp_path / "auth.json").save(
        CloudAuthCredentials(
            api_url="https://cloud.example",
            workos_api_hostname="auth.example.test",
            workos_client_id="client-a",
            access_token="login-token",
            refresh_token="refresh-token",
            expires_at=4_000_000_000.0,
            organization_id="org-a",
            user_id=person,
        )
    )


def _call(path: str = "/app/whoami", method: str = "GET") -> int:
    return main(["cloud", "agent", "call", "--application", "my-agent", method, path])


def _paths(fake: _Cloud) -> list[str]:
    return [request.url.path for request in fake.requests if request.url.path != "/v1/applications"]


def _at(fake: _Cloud, path: str) -> list[httpx.Request]:
    return [request for request in fake.requests if request.url.path == path]


def _kept(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "auth-agent-sign-ins.json").read_text())


def test_a_later_call_reuses_the_kept_sign_in_until_it_ends(
    agent, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = agent()

    assert _call() == 0
    assert _call() == 0

    # One sign-in for both calls, and none ended: it is kept for the next.
    assert _paths(fake) == [_OPEN[1], "/app/whoami", "/app/whoami"]
    assert {request.headers["cookie"] for request in _at(fake, "/app/whoami")} == {
        f"__Host-cayu-agent-session={_FIRST}"
    }
    assert _FIRST not in capsys.readouterr().out
    path = tmp_path / "auth-agent-sign-ins.json"
    assert path.stat().st_mode & 0o777 == 0o600
    assert list(_kept(tmp_path)["sign_ins"]) == ["org-a/my-agent"]

    # Once its two minutes are over, the next call opens a new one.
    fake.clock.now += _cloud_agent_call.SESSION_SECONDS
    assert _call() == 0
    assert _paths(fake)[-2:] == [_OPEN[1], "/app/whoami"]
    assert _kept(tmp_path)["sign_ins"]["org-a/my-agent"]["session"] == _SECOND


def test_a_sign_in_the_router_refuses_is_forgotten_and_the_call_sent_again(
    agent, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def router(request: httpx.Request) -> httpx.Response:
        if _FIRST in request.headers["cookie"]:
            return httpx.Response(
                401, headers={"X-Cayu-Sign-In": "required"}, json={"detail": "Sign in again."}
            )
        return httpx.Response(201, json={"run": 7})

    fake = agent(router)

    assert _call("/app/runs", "POST") == 0

    assert json.loads(capsys.readouterr().out) == {"run": 7}
    assert _paths(fake) == [_OPEN[1], "/app/runs", "/.cayu/sign-out", _OPEN[1], "/app/runs"]
    assert _kept(tmp_path)["sign_ins"]["org-a/my-agent"]["session"] == _SECOND


def test_a_form_the_router_refused_is_sent_again_whole(agent, tmp_path: Path) -> None:
    def router(request: httpx.Request) -> httpx.Response:
        if _FIRST in request.headers["cookie"]:
            return httpx.Response(401, headers={"X-Cayu-Sign-In": "required"})
        return httpx.Response(201, json={"run": 7})

    fake = agent(router)
    upload = tmp_path / "upload.txt"
    upload.write_bytes(b"example upload")

    code = main(
        [
            "cloud",
            "agent",
            "call",
            "--application",
            "my-agent",
            "POST",
            "/app/runs",
            "--file",
            f"file={upload}",
        ]
    )

    assert code == 0
    refused, sent = _at(fake, "/app/runs")
    # Each send opens the file again, so the second carries it from its start.
    for request in (refused, sent):
        assert request.content.count(b"\r\n\r\nexample upload\r\n") == 1
        assert int(request.headers["content-length"]) == len(request.content)


def test_a_person_taken_off_the_agent_gets_cloud_s_refusal_and_nothing_stays_kept(
    agent, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    refused = httpx.Response(401, headers={"X-Cayu-Sign-In": "required"})
    fake = agent(lambda _request: refused)
    assert _call() == 1
    capsys.readouterr()
    fake.routes[_OPEN] = httpx.Response(
        403, json={"detail": {"code": "agent_not_yours", "message": "Not one of its people."}}
    )

    assert _call() == 2

    output = json.loads(capsys.readouterr().out)
    assert output["error"]["message"] == _cloud_agent_call._SIGN_IN_REFUSALS["agent_not_yours"]
    assert _kept(tmp_path)["sign_ins"] == {}


def test_the_agents_own_401_keeps_the_sign_in(
    agent, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = agent(lambda _request: httpx.Response(401, json={"detail": "Bearer token required"}))

    assert _call() == 1
    assert _call() == 1

    assert _paths(fake) == [_OPEN[1], "/app/whoami", "/app/whoami"]
    assert _kept(tmp_path)["sign_ins"]["org-a/my-agent"]["session"] == _FIRST


def test_logout_ends_the_kept_sign_ins(
    agent, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = agent()
    assert _call() == 0

    assert main(["cloud", "logout"]) == 0

    ended = fake.requests[-1]
    assert (ended.url.host, ended.url.path) == (_HOST, "/.cayu/sign-out")
    assert ended.headers["cookie"] == f"__Host-cayu-agent-session={_FIRST}"
    assert not (tmp_path / "auth-agent-sign-ins.json").exists()


def test_a_sign_in_kept_for_another_person_is_ended_and_never_used(
    agent, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    agent(person="person-a")
    assert _call() == 0

    fake = agent(sessions=(_SECOND,), person="person-b")
    assert _call() == 0

    assert _paths(fake) == ["/.cayu/sign-out", _OPEN[1], "/app/whoami"]
    (ended,) = _at(fake, "/.cayu/sign-out")
    assert ended.headers["cookie"].endswith(_FIRST)
    assert fake.requests[-1].headers["cookie"].endswith(_SECOND)
    assert _kept(tmp_path)["user_id"] == "person-b"


def test_each_organization_keeps_its_own_sign_in(agent, tmp_path: Path) -> None:
    agent(organization="org-a")
    assert _call() == 0
    agent(sessions=(_SECOND,), organization="org-b")
    assert _call() == 0

    assert sorted(_kept(tmp_path)["sign_ins"]) == ["org-a/my-agent", "org-b/my-agent"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_a_kept_file_others_could_read_is_never_used(agent, tmp_path: Path) -> None:
    fake = agent()
    assert _call() == 0
    (tmp_path / "auth-agent-sign-ins.json").chmod(0o644)

    assert _call() == 0

    assert _paths(fake) == [_OPEN[1], "/app/whoami", _OPEN[1], "/app/whoami"]
    assert (tmp_path / "auth-agent-sign-ins.json").stat().st_mode & 0o777 == 0o600


def test_a_sign_in_another_process_kept_first_wins_and_ours_is_ended(
    agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = agent()
    keep = _cloud_agent_sign_ins.KeptSignIns.keep

    def kept_elsewhere_first(self, application_id, entry):  # type: ignore[no-untyped-def]
        keep(self, application_id, {**entry, "session": _SECOND})
        return keep(self, application_id, entry)

    monkeypatch.setattr(_cloud_agent_sign_ins.KeptSignIns, "keep", kept_elsewhere_first)

    assert _call() == 0

    assert _paths(fake) == [_OPEN[1], "/app/whoami", "/.cayu/sign-out"]
    assert fake.requests[-1].headers["cookie"].endswith(_FIRST)
    assert _kept(tmp_path)["sign_ins"]["org-a/my-agent"]["session"] == _SECOND


def test_a_batch_sends_each_line_with_one_sign_in_and_prints_one_answer_per_line(
    agent, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def router(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(422, json={"got": json.loads(request.content)})
        return httpx.Response(200, json={"ok": True})

    fake = agent(router)
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO('GET /app/whoami\n\n# a note\nPOST /app/runs {"retry": 7}\nGET /.cayu/x\n'),
    )

    assert main(["cloud", "agent", "call", "--application", "my-agent", "--batch"]) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["line"] for line in lines] == [1, 4, 5]
    assert lines[0]["status"] == 200
    assert lines[0]["json"] == {"ok": True}
    assert lines[0]["role"] == "developer"
    assert (lines[1]["status"], lines[1]["json"]) == (422, {"got": {"retry": 7}})
    assert lines[2]["error"]["category"] == "invalid_input"
    assert _paths(fake) == [_OPEN[1], "/app/whoami", "/app/runs"]
    assert all(_FIRST not in json.dumps(line) for line in lines)


def test_a_batch_takes_no_request_of_its_own(agent, capsys: pytest.CaptureFixture[str]) -> None:
    fake = agent()

    code = main(
        ["cloud", "agent", "call", "--application", "my-agent", "--batch", "GET", "/app/whoami"]
    )

    assert code == 2
    assert "--batch" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert _paths(fake) == []


def test_a_batch_stops_once_the_login_is_gone_and_keeps_nothing_after_it(
    agent, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def router(request: httpx.Request) -> httpx.Response:
        # A logout elsewhere while the batch runs: the login goes, then its sign-ins.
        (tmp_path / "auth.json").unlink()
        return httpx.Response(200, json={"ok": True})

    fake = agent(router)
    monkeypatch.setattr("sys.stdin", io.StringIO("GET /app/whoami\nGET /app/whoami\n"))

    assert main(["cloud", "agent", "call", "--application", "my-agent", "--batch"]) == 2

    out = capsys.readouterr().out.splitlines()
    assert json.loads(out[0])["status"] == 200
    assert json.loads(out[-1])["error"]["category"] == "login_required"
    assert len(_at(fake, "/app/whoami")) == 1


def test_a_sign_in_opened_as_the_login_goes_is_ended_rather_than_kept(
    agent, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = agent()
    opened = fake.routes[_OPEN]

    def open_then_logout(request: httpx.Request) -> httpx.Response:
        answer = opened(request)
        (tmp_path / "auth.json").unlink()
        return answer

    fake.routes[_OPEN] = open_then_logout

    assert _call() == 2

    assert json.loads(capsys.readouterr().out)["error"]["category"] == "login_required"
    assert _paths(fake) == [_OPEN[1], "/.cayu/sign-out"]
    assert not (tmp_path / "auth-agent-sign-ins.json").exists()
