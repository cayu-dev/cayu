"""`cayu cloud reach calls` over Cloud's `GET /v1/organization/reach-calls`."""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_api, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient

_CALLS = "/v1/organization/reach-calls"
_AGENTS = [
    {"id": "example-agent", "name": "Example agent", "lifecycle": "active"},
    {"id": "month-end-close", "name": "Month-end close", "lifecycle": "active"},
]
_SINCE = "2026-12-19T09:00:00+00:00"


def _call(**changes: object) -> dict[str, Any]:
    return {
        "id": "req_" + "a" * 32,
        "application_id": "month-end-close",
        "application_name": "Month-end close",
        "caller_application_id": "example-agent",
        "caller_name": "Example agent",
        "grant_kind": "general",
        "grant_id": "grant_1",
        "generation": 1,
        "granted_by": "user:user_dev",
        "method": "GET",
        "path": "/sessions",
        "status": 200,
        "answered_by": "agent",
        "caller_checked": True,
        "duration_ms": 42,
        "at": "2026-12-20T08:00:00+00:00",
        "subject_application_id": None,
        **changes,
    }


def _page(items: list[dict[str, Any]], **changes: object) -> dict[str, Any]:
    return {
        "items": items,
        "next_cursor": None,
        "since": _SINCE,
        "until": None,
        "retention_days": 30,
        **changes,
    }


class _Cloud:
    def __init__(self, answer: httpx.Response | None) -> None:
        self.answer = answer
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/v1/applications":
            return httpx.Response(200, json={"items": _AGENTS})
        if request.url.path == _CALLS and self.answer is not None:
            return self.answer
        return httpx.Response(404, json={"detail": "Not Found"})

    def reads(self) -> list[httpx.Request]:
        return [request for request in self.requests if request.url.path == _CALLS]


@pytest.fixture
def cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[httpx.Response | None], _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    for name in (
        "CAYU_CLOUD_ORGANIZATION",
        "CAYU_CLOUD_API_KEY_FILE",
        "CAYU_CLOUD_API_URL",
        "CAYU_CLOUD_API_KEY",
        "CAYU_CLOUD_AUTH",
        "XDG_CONFIG_HOME",
    ):
        monkeypatch.delenv(name, raising=False)

    def install(answer: httpx.Response | None) -> _Cloud:
        fake = _Cloud(answer)
        real_client = httpx.Client
        monkeypatch.setattr(
            _cloud_api.httpx,
            "Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
        )
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_client",
            lambda *_args, **_kwargs: CloudApiClient(
                api_url="https://cloud.example", api_key="login-token"
            ),
        )
        return fake

    return install


def _json(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "reach", "calls", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(["cloud", "reach", "calls", *arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_calls_print_as_a_table_newest_first(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    calls = [
        _call(),
        _call(
            id="req_" + "b" * 32,
            at="2026-12-20T07:00:00+00:00",
            grant_kind="case_proposals",
            grant_id="grant_2",
            method="WEBSOCKET",
            path="/ws",
            status=None,
            caller_checked=False,
            caller_name=None,
            duration_ms=1500,
        ),
        _call(
            id="req_" + "c" * 32,
            at="2026-12-20T06:00:00+00:00",
            status=101,
            answered_by="router",
            method="WEBSOCKET",
        ),
    ]
    fake = cloud(httpx.Response(200, json=_page(calls)))

    code, out, err = _text([], capsys)

    assert code == 0, err
    assert out.splitlines() == [
        "TIME                       CALLER -> AGENT                   GRANT                     "
        "REQUEST              STATUS        DURATION  CHECKED",
        "2026-12-20T08:00:00+00:00  Example agent -> Month-end close  grant_1 (grant)           "
        "GET /sessions        200           42 ms     yes",
        "2026-12-20T07:00:00+00:00  example-agent -> Month-end close  grant_2 (case proposals)  "
        "WEBSOCKET /ws        left          1500 ms   no",
        "2026-12-20T06:00:00+00:00  Example agent -> Month-end close  grant_1 (grant)           "
        "WEBSOCKET /sessions  101 (router)  42 ms     yes",
        "",
        f"3 calls since {_SINCE}.",
    ]
    (read,) = fake.reads()
    assert dict(read.url.params) == {}
    assert read.headers["authorization"] == "Bearer login-token"


def test_filters_go_to_cloud_with_the_agent_resolved_by_name(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(httpx.Response(200, json=_page([_call()])))

    code, _ = _json(
        [
            "--application",
            "Month-end close",
            "--grant",
            "grant_1",
            "--since",
            "2026-12-19T09:00:00Z",
            "--until",
            "2026-12-20T09:00:00Z",
            "--limit",
            "5",
        ],
        capsys,
    )

    assert code == 0
    (read,) = fake.reads()
    assert dict(read.url.params) == {
        "agent": "month-end-close",
        "grant": "grant_1",
        "since": "2026-12-19T09:00:00+00:00",
        "until": "2026-12-20T09:00:00+00:00",
        "limit": "5",
    }


def test_a_duration_since_is_sent_as_an_instant(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(httpx.Response(200, json=_page([])))
    before = datetime.now(UTC)

    code, _ = _json(["--since", "7d"], capsys)

    assert code == 0
    sent = datetime.fromisoformat(fake.reads()[0].url.params["since"])
    assert before - timedelta(days=7, minutes=1) < sent <= datetime.now(UTC) - timedelta(days=7)


def test_json_is_the_envelope_with_clouds_page(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    page = _page([_call()])
    cloud(httpx.Response(200, json=page))

    code, output = _json([], capsys)

    assert code == 0
    assert output["ok"] is True
    assert output["operation"] == "reach.calls"
    assert output["result"] == {**page, "next_command": None, "next_command_relies_on": []}


def test_a_next_page_names_the_command_that_reads_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(httpx.Response(200, json=_page([_call()], next_cursor="abc_-")))

    code, out, _ = _text(
        ["--application", "month-end-close", "--grant", "grant_1", "--since", "7d", "--limit", "1"],
        capsys,
    )

    assert code == 0
    expected = shlex.join(
        [
            "cayu",
            "cloud",
            "reach",
            "calls",
            "--application",
            "month-end-close",
            "--grant",
            "grant_1",
            "--since",
            _SINCE,
            "--limit",
            "1",
            "--cursor",
            "abc_-",
        ]
    )
    # The test's own CAYU_CLOUD_CONFIG chose no context, and is named on the line after.
    assert out.splitlines()[-2] == f"More calls follow: {expected}"
    # The next page reads the window Cloud read, and goes on after the cursor.
    code = main(shlex.split(expected)[1:])
    assert code == 0
    assert dict(fake.reads()[-1].url.params) == {
        "agent": "month-end-close",
        "grant": "grant_1",
        "since": _SINCE,
        "limit": "1",
        "cursor": "abc_-",
    }


def test_the_next_command_keeps_the_until_cloud_read(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    until = "2026-12-20T09:00:00+00:00"
    cloud(httpx.Response(200, json=_page([_call()], next_cursor="abc", until=until)))

    code, output = _json(["--until", "2026-12-20T09:00:00Z"], capsys)

    assert code == 0
    assert output["result"]["next_command"] == shlex.join(
        [
            "cayu",
            "cloud",
            "reach",
            "calls",
            "--since",
            _SINCE,
            "--until",
            until,
            "--cursor",
            "abc",
        ]
    )


def test_the_next_command_acts_where_the_page_was_read(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(httpx.Response(200, json=_page([_call()], next_cursor="abc")))

    code = main(["cloud", "--organization", "org_test", "reach", "calls", "--json"])
    output = json.loads(capsys.readouterr().out)

    assert code == 0
    assert output["result"]["next_command"].startswith(
        "cayu cloud --organization org_test reach calls "
    )


def _context(path: Path) -> Path:
    key = path.with_suffix(".key")
    key.write_text("cayu_test_key\n")
    path.write_text(
        json.dumps(
            {
                "api_key_file": str(key),
                "api_url": "https://cloud.example",
                "schema_version": 1,
                "status": "ready",
            }
        )
    )
    return path


def test_the_next_command_names_the_context_the_environment_chose(
    cloud,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud(httpx.Response(200, json=_page([_call()], next_cursor="abc")))
    context = _context(tmp_path.resolve() / "staging.json")
    key = tmp_path.resolve() / "staging.key"
    # Selected only by the environment, which a copied command may not have.
    monkeypatch.setenv("CAYU_CLOUD_CONTEXT", str(context))

    code = main(["cloud", "--api-key-file", str(key), "reach", "calls", "--limit", "1", "--json"])
    output = json.loads(capsys.readouterr().out)

    assert code == 0
    command = output["result"]["next_command"]
    assert command.startswith(
        shlex.join(["cayu", "cloud", "--context", str(context), "--api-key-file", str(key)])
        + " reach calls "
    )
    assert "cayu_test_key" not in command
    assert output["result"]["next_command_relies_on"] == []


def test_the_next_command_keeps_an_explicit_context(
    cloud,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud(httpx.Response(200, json=_page([_call()], next_cursor="abc")))
    staging = _context(tmp_path.resolve() / "staging.json")
    # The flag wins over the environment, in this command and in the next.
    monkeypatch.setenv("CAYU_CLOUD_CONTEXT", str(_context(tmp_path / "production.json")))

    code = main(["cloud", "--context", str(staging), "reach", "calls", "--json"])
    output = json.loads(capsys.readouterr().out)

    assert code == 0
    command = output["result"]["next_command"]
    assert command.startswith(
        shlex.join(["cayu", "cloud", "--context", str(staging)]) + " reach calls "
    )
    assert "production" not in command


def test_the_next_command_names_the_variables_it_relies_on(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(httpx.Response(200, json=_page([_call()], next_cursor="abc")))
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://cloud.example")
    monkeypatch.setenv("CAYU_CLOUD_API_KEY", "cayu_secret_value")

    code, out, _err = _text([], capsys)

    assert code == 0
    assert out.splitlines()[-1] == (
        "It relies on CAYU_CLOUD_API_URL and CAYU_CLOUD_API_KEY and CAYU_CLOUD_CONFIG being set "
        "as now."
    )
    assert "cayu_secret_value" not in out


def test_the_next_command_names_the_persisted_context(
    cloud,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud(httpx.Response(200, json=_page([_call()], next_cursor="abc")))
    context = _context(tmp_path.resolve() / "staging.json")
    # CAYU_CLOUD_CONFIG chose it, which a copied command may not have.
    (tmp_path / "cloud-config.json").write_text(
        json.dumps({"schema_version": 1, "active_context": str(context)})
    )

    code = main(["cloud", "reach", "calls", "--json"])
    output = json.loads(capsys.readouterr().out)

    assert code == 0
    assert output["result"]["next_command"].startswith(
        shlex.join(["cayu", "cloud", "--context", str(context)]) + " reach calls "
    )
    assert output["result"]["next_command_relies_on"] == []


def test_a_relative_context_is_named_whole(
    cloud,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud(httpx.Response(200, json=_page([_call()], next_cursor="abc")))
    context = _context(tmp_path.resolve() / "staging.json")
    monkeypatch.chdir(tmp_path)

    code = main(["cloud", "--context", "staging.json", "reach", "calls", "--json"])
    output = json.loads(capsys.readouterr().out)

    assert code == 0
    assert output["result"]["next_command"].startswith(
        shlex.join(["cayu", "cloud", "--context", str(context)]) + " reach calls "
    )


def test_no_calls_reads_plainly(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(httpx.Response(200, json=_page([])))

    code, out, _ = _text([], capsys)

    assert code == 0
    assert out.strip() == f"No calls between Agents since {_SINCE}."


def test_a_cloud_without_the_route_says_so(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(None)

    code, output = _json([], capsys)

    assert code == 2
    assert output["error"]["category"] == "reach_calls_unsupported"
    assert output["error"]["message"].startswith(
        "This Cayu Cloud doesn't record the calls between its Agents: it is older than that"
    )


def test_a_cloud_without_the_route_says_so_in_text_too(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(None)

    code, out, err = _text([], capsys)

    assert code == 2
    assert out == ""
    assert "Traceback" not in err
    assert "doesn't record the calls between its Agents" in err.splitlines()[-1]


def test_a_member_is_told_clouds_refusal(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    message = "Only a developer or an admin can do this."
    cloud(httpx.Response(403, json={"detail": {"code": "developer_required", "message": message}}))

    code, output = _json([], capsys)

    assert code == 2
    assert output["error"]["code"] == "developer_required"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 403: {message}"


def test_a_stale_cursor_is_refused_in_words(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        httpx.Response(
            422,
            json={"detail": {"code": "invalid_cursor", "message": "Start again."}},
        )
    )

    code, output = _json(["--cursor", "nope"], capsys)

    assert code == 2
    assert output["error"]["code"] == "invalid_cursor"
    assert "list again without --cursor" in output["error"]["message"]


def test_a_window_that_ends_before_it_starts_never_reaches_cloud(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(httpx.Response(200, json=_page([])))

    code, output = _json(
        ["--since", "2026-12-20T09:00:00Z", "--until", "2026-12-20T09:00:00+00:00"], capsys
    )

    assert code == 2
    assert fake.reads() == []
    assert output["error"]["message"] == "--until must be after --since."


def test_a_member_is_told_clouds_refusal_in_text_too(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "Only a developer or an admin can do this."
    cloud(httpx.Response(403, json={"detail": {"code": "developer_required", "message": message}}))

    code, out, err = _text([], capsys)

    assert code == 2
    assert out == ""
    assert message in err


def test_a_coded_not_found_keeps_clouds_answer(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        httpx.Response(
            404, json={"detail": {"code": "release_not_found", "message": "No such Release."}}
        )
    )

    code, output = _json([], capsys)

    assert code == 2
    assert output["error"]["category"] != "reach_calls_unsupported"
    assert output["error"]["code"] == "release_not_found"


def test_an_unfamiliar_coded_not_found_keeps_clouds_answer(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        httpx.Response(
            404,
            json={"detail": {"code": "reach_grant_not_found", "message": "No such grant."}},
        )
    )

    code, output = _json([], capsys)

    assert code == 2
    assert output["error"]["category"] != "reach_calls_unsupported"
    assert "reach_grant_not_found" in output["error"]["message"]
    assert "No such grant." in output["error"]["message"]


def test_clouds_bound_on_the_limit_is_named(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        httpx.Response(
            422,
            json={
                "detail": [
                    {
                        "type": "less_than_equal",
                        "loc": ["query", "limit"],
                        "msg": "Input should be less than or equal to 500",
                    }
                ]
            },
        )
    )

    code, output = _json(["--limit", "501"], capsys)

    assert code == 2
    assert "less than or equal to 500" in output["error"]["message"]


def test_a_limit_below_one_never_reaches_cloud(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(httpx.Response(200, json=_page([])))

    code, output = _json(["--limit", "0"], capsys)

    assert code == 2
    assert fake.reads() == []
    assert output["error"]["message"] == "argument --limit: must be at least 1"


def test_an_invalid_page_is_refused(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(httpx.Response(200, json={"items": [1]}))

    code, output = _json([], capsys)

    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"


def test_text_is_made_safe_for_the_terminal(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(httpx.Response(200, json=_page([_call(path="/x\x1b[2J", caller_name="a\x07b")])))

    code, out, _ = _text([], capsys)

    assert code == 0
    assert "\x1b" not in out
    assert "\x07" not in out
    assert "/x?[2J" in out
