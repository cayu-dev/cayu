"""`cayu cloud connections` and `connectors personal` over Cloud's binding approvals: who may
bind a connection, a binding that waits for an admin, and an admin's decision on it."""

from __future__ import annotations

import io
import json
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_connections import _AGENTS, _APPS, _run, cloud

from cayu.cli import _cloud_connections, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient

__all__ = ["cloud"]

_REQUESTS = "/v1/connection-binding-requests"
_REQUEST_ID = "breq_example1"
_SLOT = f"{_APPS}/my-agent/connections/github"
_RESOLVE = ("GET", f"{_APPS}?lifecycle=all")
_REQUEST: dict[str, Any] = {
    "id": _REQUEST_ID,
    "application_id": "my-agent",
    "slot": "github",
    "connection": "my-github-app",
    "connector": None,
    "owner": None,
    "scopes": ["issues:write"],
    "repositories": ["acme/widgets", "acme-labs/*"],
    "requested_by": "user-ada",
    "requested_at": "2026-12-01T09:00:00+00:00",
    "state": "pending",
    "decided_by": None,
    "decided_at": None,
    "reason": None,
    "replaces": None,
    "message": (
        "Not bound yet: this binding of github waits for an admin's approval, since "
        "my-github-app needs an admin's approval for each binding, unless an admin lets "
        "developers bind it freely."
    ),
}
_PENDING = {**_REQUEST, "status": "pending_approval", "bound": False}
_APPROVED: dict[str, Any] = {
    **_REQUEST,
    "state": "approved",
    "decided_by": "user-grace",
    "decided_at": "2026-12-01T10:00:00+00:00",
    "message": None,
    "binding": {
        "application_id": "my-agent",
        "slot": "github",
        "connection": "my-github-app",
        "scopes": ["issues:write"],
        "repositories": ["acme/widgets", "acme-labs/*"],
        "repositories_warning": None,
    },
}
_DECLINED = {**_REQUEST, "state": "declined", "decided_by": "user-grace", "message": None}
#: Cloud's review of the request's resources (`GET .../resources`): its repositories as asked.
_REVIEW = (
    ("GET", f"{_REQUESTS}/{_REQUEST_ID}/resources"),
    httpx.Response(
        200,
        json={
            "resources": {
                "repository": [
                    {"requested": name, "id": name, "name": name, "details": {}}
                    for name in _REQUEST["repositories"]
                ]
            }
        },
    ),
)


def _refusal(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message}})


def _bind_github() -> list[str]:
    return [
        "connections",
        "bind",
        "github",
        "my-github-app",
        "--application",
        "my-agent",
        "--scope",
        "issues:write",
        "--repository",
        "acme/widgets",
    ]


def test_a_binding_that_waits_says_it_isnt_bound_and_exits_pending(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("PUT", _SLOT): httpx.Response(202, json=_PENDING),
        }
    )

    code = main(["cloud", *_bind_github()])

    assert code == _cloud_connections.EXIT_BINDING_PENDING != 0
    out = capsys.readouterr().out
    assert out.startswith(
        "Not bound yet: the binding of github to my-github-app waits for an admin's approval "
        f"(request {_REQUEST_ID})."
    )
    assert f"cayu cloud connections approve {_REQUEST_ID}" in out
    assert f"cayu cloud connections decline {_REQUEST_ID}" in out
    assert out.count("Not bound yet") == 1
    assert "/v1/" not in out


def test_a_binding_that_waits_prints_its_status_in_json(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("PUT", _SLOT): httpx.Response(202, json=_PENDING),
        }
    )

    code, output = _run([*_bind_github(), "--json"], capsys)

    assert code == _cloud_connections.EXIT_BINDING_PENDING
    assert output["operation"] == "connections.bind"
    assert output["result"]["status"] == "pending_approval"
    assert output["result"]["bound"] is False
    assert output["result"]["id"] == _REQUEST_ID
    assert "_exit_status" not in output


def test_a_binding_bound_at_once_still_prints_the_envelope_and_exits_0(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    bound = {**_APPROVED["binding"], "bound_at": "2026-12-01T09:00:00+00:00"}
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("PUT", _SLOT): httpx.Response(200, json=bound),
        }
    )

    code, output = _run(_bind_github(), capsys)

    assert code == 0
    assert output["result"] == bound


def test_requests_lists_the_grant_each_asks_for(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    asker = {
        **_REQUEST,
        "id": "breq_example2",
        "slot": "warehouse",
        "connection": None,
        "connector": "snowflake",
        "owner": "asker",
        "scopes": ["read"],
        "repositories": [],
        "requested_by": None,
        "replaces": "breq_example0",
    }
    fake = cloud({("GET", _REQUESTS): httpx.Response(200, json={"items": [_REQUEST, asker]})})

    assert main(["cloud", "connections", "requests"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "REQUEST        AGENT     SLOT       CONNECTION                   SCOPES        "
        "RESOURCES                              ASKED BY    ASKED AT                   REPLACES",
        "breq_example1  my-agent  github     my-github-app                issues:write  "
        "repository: acme/widgets, acme-labs/*  user-ada    2026-12-01T09:00:00+00:00  -",
        "breq_example2  my-agent  warehouse  each person's own snowflake  read          "
        "-                                      an API key  2026-12-01T09:00:00+00:00  breq_example0",
        "",
        "2 binding requests.",
        "An admin approves one with `cayu cloud connections approve REQUEST` or declines it "
        "with `cayu cloud connections decline REQUEST`.",
    ]
    assert [request.url.raw_path.decode() for request in fake.requests] == [_REQUESTS]


def test_requests_of_one_agent_in_any_state(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", f"{_REQUESTS}?state=all&application_id=my-agent"): httpx.Response(
                200, json={"items": [{**_DECLINED, "reason": None}]}
            ),
        }
    )

    code, output = _run(
        ["connections", "requests", "--application", "My agent", "--state", "all", "--json"],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "connections.requests"
    assert output["result"]["items"][0]["state"] == "declined"
    assert len(fake.requests) == 2


def test_approve_shows_the_grant_and_sends_exactly_what_it_read(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("GET", f"{_REQUESTS}/{_REQUEST_ID}"): httpx.Response(200, json=_REQUEST),
            _REVIEW[0]: _REVIEW[1],
            ("POST", f"{_REQUESTS}/{_REQUEST_ID}/approve"): httpx.Response(200, json=_APPROVED),
        }
    )
    typed = io.StringIO("y\n")
    monkeypatch.setattr(typed, "isatty", lambda: True)
    monkeypatch.setattr(_cloud_connections.sys, "stdin", typed)

    code = main(["cloud", "connections", "approve", _REQUEST_ID])

    assert code == 0
    captured = capsys.readouterr()
    assert (
        "binds github of my-agent to my-github-app, scopes: issues:write; repositories: "
        "acme/widgets, acme-labs/*." in captured.err
    )
    assert "Asked by user-ada" in captured.err
    assert captured.out.strip() == (
        f"Approved {_REQUEST_ID}: github of my-agent is bound to my-github-app, scopes: "
        "issues:write; repositories: acme/widgets, acme-labs/*."
    )
    post = fake.requests[-1]
    assert json.loads(post.content) == {
        "scopes": ["issues:write"],
        "repositories": ["acme/widgets", "acme-labs/*"],
    }


def test_approve_with_yes_still_sends_the_grant_it_read(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    every_repository = {**_REQUEST, "repositories": []}
    fake = cloud(
        {
            ("GET", f"{_REQUESTS}/{_REQUEST_ID}"): httpx.Response(200, json=every_repository),
            ("POST", f"{_REQUESTS}/{_REQUEST_ID}/approve"): httpx.Response(
                200, json={**_APPROVED, "repositories": []}
            ),
        }
    )

    code, output = _run(["connections", "approve", _REQUEST_ID, "--yes", "--json"], capsys)

    assert code == 0
    assert output["operation"] == "connections.approve"
    assert json.loads(fake.requests[-1].content) == {"scopes": ["issues:write"], "repositories": []}


def test_approve_without_a_terminal_or_yes_approves_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_REQUESTS}/{_REQUEST_ID}"): httpx.Response(200, json=_REQUEST),
            _REVIEW[0]: _REVIEW[1],
        }
    )

    code, output = _run(["connections", "approve", _REQUEST_ID], capsys)

    assert code == 2
    assert output["error"]["category"] == "confirmation_required"
    assert all(request.method == "GET" for request in fake.requests)


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (
            "binding_request_changed",
            "This binding request grants issues:write on acme/widgets, not what the approval "
            "names; review it and approve what it asks for.",
        ),
        ("binding_request_decided", "This binding request was declined by user-grace already."),
    ],
)
def test_approve_refused_as_changed_or_decided_fails(
    cloud, capsys: pytest.CaptureFixture[str], code: str, message: str
) -> None:
    cloud(
        {
            ("GET", f"{_REQUESTS}/{_REQUEST_ID}"): httpx.Response(200, json=_REQUEST),
            _REVIEW[0]: _REVIEW[1],
            ("POST", f"{_REQUESTS}/{_REQUEST_ID}/approve"): _refusal(409, code, message),
        }
    )

    exit_code, output = _run(["connections", "approve", _REQUEST_ID, "--yes"], capsys)

    assert exit_code == 2
    assert output["ok"] is False
    assert output["error"]["code"] == code
    assert message in output["error"]["message"]
    assert "Nothing was" in output["error"]["message"]


def test_approve_of_a_request_no_longer_pending_asks_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    replaced = {**_REQUEST, "state": "withdrawn", "reason": "replaced", "message": None}
    fake = cloud({("GET", f"{_REQUESTS}/{_REQUEST_ID}"): httpx.Response(200, json=replaced)})

    code, output = _run(["connections", "approve", _REQUEST_ID, "--yes"], capsys)

    assert code == 2
    assert output["error"]["code"] == "binding_request_decided"
    assert "replaced by a newer request" in output["error"]["message"]
    assert all(request.method == "GET" for request in fake.requests)


def test_decline_leaves_the_slot_as_it_was(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {("POST", f"{_REQUESTS}/{_REQUEST_ID}/decline"): httpx.Response(200, json=_DECLINED)}
    )

    assert main(["cloud", "connections", "decline", _REQUEST_ID]) == 0

    assert capsys.readouterr().out.strip() == (
        f"Declined {_REQUEST_ID}: github of my-agent stays as it was."
    )
    (post,) = fake.requests
    assert post.content == b""


@pytest.mark.parametrize("action", ["approve", "decline"])
def test_a_key_deciding_is_told_to_sign_in_as_a_person(
    cloud, capsys: pytest.CaptureFixture[str], action: str
) -> None:
    cloud(
        {
            ("GET", f"{_REQUESTS}/{_REQUEST_ID}"): httpx.Response(200, json=_REQUEST),
            _REVIEW[0]: _REVIEW[1],
            ("POST", f"{_REQUESTS}/{_REQUEST_ID}/{action}"): _refusal(
                403,
                "person_required",
                "An API key never approves or declines a binding: an admin signs in as a person "
                "to decide it, so the decision names them.",
            ),
        }
    )

    yes = ["--yes"] if action == "approve" else []

    code, output = _run(["connections", action, _REQUEST_ID, *yes], capsys)

    assert code == 2
    assert output["error"]["code"] == "person_required"
    assert "An API key never approves or declines a binding" in output["error"]["message"]
    assert "cayu cloud login" in output["error"]["message"]


def test_a_developer_deciding_is_refused_as_not_an_admin(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("POST", f"{_REQUESTS}/{_REQUEST_ID}/decline"): _refusal(
                403, "admin_required", "Only an admin decides a binding."
            )
        }
    )

    code, output = _run(["connections", "decline", _REQUEST_ID], capsys)

    assert code == 2
    assert output["error"]["code"] == "admin_required"


#: The catalog as `connections add` reads it first: an app, which it adds.
_APP_CATALOG = ("GET", "/v1/connectors")
_APP = httpx.Response(200, json={"items": [{"id": "example-app", "category": "app"}]})


def test_add_sends_who_may_bind_it(cloud, capsys: pytest.CaptureFixture[str], tmp_path) -> None:
    fake = cloud(
        {
            _APP_CATALOG: _APP,
            ("POST", "/v1/connections"): httpx.Response(
                201, json={"name": "team-app", "status": "ready", "binding": "free"}
            ),
        }
    )
    key_file = tmp_path / "app-key"
    key_file.write_text("example-api-key\n")

    code, output = _run(
        [
            "connections",
            "add",
            "example-app",
            "--name",
            "team-app",
            "--key-file",
            str(key_file),
            "--binding",
            "free",
        ],
        capsys,
    )

    assert code == 0
    (post,) = (request for request in fake.requests if request.method == "POST")
    assert json.loads(post.content)["binding"] == "free"
    assert output["result"]["binding"] == "free"


def test_add_with_binding_on_an_older_cloud_says_it_doesnt_take_it(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    cloud(
        {
            _APP_CATALOG: _APP,
            ("POST", "/v1/connections"): httpx.Response(
                422,
                json={
                    "detail": [
                        {"loc": ["body", "binding"], "type": "extra_forbidden", "msg": "Extra"}
                    ]
                },
            ),
        }
    )
    key_file = tmp_path / "app-key"
    key_file.write_text("example-api-key\n")

    code, output = _run(
        [
            "connections",
            "add",
            "example-app",
            "--name",
            "team-app",
            "--key-file",
            str(key_file),
            "--binding",
            "approval",
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "binding_rules_unavailable"
    assert "--binding" in output["error"]["message"]


def test_binding_changes_who_may_bind_a_connection(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("PUT", "/v1/connections/my-github-app/binding"): httpx.Response(
                200, json={"name": "my-github-app", "binding": "approval"}
            )
        }
    )

    code, output = _run(["connections", "binding", "my-github-app", "approval"], capsys)

    assert code == 0
    assert json.loads(fake.requests[0].content) == {"binding": "approval"}
    assert output["operation"] == "connections.binding"


def test_asker_binding_sets_the_connectors_rule(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("PUT", "/v1/organization/connectors/snowflake"): httpx.Response(
                200,
                json={"connector": "snowflake", "personal_allowed": True, "asker_binding": "free"},
            )
        }
    )

    assert main(["cloud", "connectors", "personal", "snowflake", "--asker-binding", "free"]) == 0

    assert json.loads(fake.requests[0].content) == {"asker_binding": "free"}
    assert capsys.readouterr().out.splitlines() == [
        "People in the Organization may connect their own snowflake account.",
        "Developers bind an Agent's slot to them directly.",
    ]


def test_bound_shows_the_slots_that_wait_for_approval(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", f"{_APPS}/my-agent/connections"): httpx.Response(
                200,
                json={
                    "items": [],
                    "pending": [
                        {key: value for key, value in _REQUEST.items() if key != "requested_by"}
                    ],
                    "declared": [
                        {
                            "slot": "github",
                            "description": "Triage issues",
                            "connectors": ["github-app"],
                            "scopes": ["issues:write"],
                            "bound": False,
                        }
                    ],
                    "release_id": "dep_example1",
                },
            ),
        }
    )

    assert main(["cloud", "connections", "bound", "--application", "my-agent"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "No slots bound.",
        "",
        "Waiting for an admin's approval (not bound yet):",
        "SLOT    CONNECTION     SCOPES        RESOURCES                              REQUEST",
        "github  my-github-app  issues:write  repository: acme/widgets, acme-labs/*  breq_example1",
        "An admin approves one with `cayu cloud connections approve REQUEST`.",
    ]


@pytest.mark.parametrize(
    ("arguments", "route"),
    [
        (["connections", "requests"], ("GET", _REQUESTS)),
        (["connections", "decline", _REQUEST_ID], ("POST", f"{_REQUESTS}/{_REQUEST_ID}/decline")),
        (["connections", "approve", _REQUEST_ID, "--yes"], ("GET", f"{_REQUESTS}/{_REQUEST_ID}")),
        (
            ["connections", "binding", "my-github-app", "free"],
            ("PUT", "/v1/connections/my-github-app/binding"),
        ),
    ],
)
def test_an_older_cloud_says_it_doesnt_serve_approvals(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str], route: tuple[str, str]
) -> None:
    cloud(
        {
            route: httpx.Response(404, json={"detail": "Not Found"}),
            ("GET", "/v1/connections-status"): httpx.Response(200, json={"enabled": True}),
        }
    )

    code, output = _run(arguments, capsys)

    assert code == 2
    assert output["error"] == {
        "category": "binding_approvals_unavailable",
        "message": _cloud_connections.APPROVALS_UNAVAILABLE,
    }


@pytest.mark.parametrize("action", ["approve", "decline"])
def test_a_key_is_refused_before_anything_is_read_or_asked(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    fake = cloud({})
    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kwargs: CloudApiClient(
            api_url="https://cloud.example", api_key="cayu_example-organization-key"
        ),
    )

    code, output = _run(["connections", action, _REQUEST_ID], capsys)

    assert code == 2
    assert output["error"]["code"] == "person_required"
    assert "cayu cloud login" in output["error"]["message"]
    assert fake.requests == []


def test_approve_of_an_unknown_request_says_so(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("GET", f"{_REQUESTS}/{_REQUEST_ID}"): _refusal(
                404, "binding_request_not_found", f"There is no binding request {_REQUEST_ID} here."
            )
        }
    )

    code, output = _run(["connections", "approve", _REQUEST_ID, "--yes"], capsys)

    assert code == 2
    assert output["error"]["code"] == "binding_request_not_found"
    assert f"There is no binding request {_REQUEST_ID} here." in output["error"]["message"]


def test_approve_warns_when_the_repositories_werent_checked(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    unchecked = {
        **_APPROVED,
        "binding": {
            **_APPROVED["binding"],
            "repositories_warning": "Bound, but the repositories weren't checked. GitHub was "
            "unreachable.",
        },
    }
    cloud(
        {
            ("GET", f"{_REQUESTS}/{_REQUEST_ID}"): httpx.Response(200, json=_REQUEST),
            _REVIEW[0]: _REVIEW[1],
            ("POST", f"{_REQUESTS}/{_REQUEST_ID}/approve"): httpx.Response(200, json=unchecked),
        }
    )

    assert main(["cloud", "connections", "approve", _REQUEST_ID, "--yes"]) == 0

    captured = capsys.readouterr()
    assert captured.err.splitlines()[-1] == (
        "Warning: Bound, but the repositories weren't checked. GitHub was unreachable."
    )
    assert captured.out.startswith(f"Approved {_REQUEST_ID}:")


def test_asker_binding_on_an_older_cloud_says_it_doesnt_take_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("PUT", "/v1/organization/connectors/snowflake"): httpx.Response(
                422,
                json={
                    "detail": [
                        {"loc": ["body", "personal"], "type": "missing", "msg": "Missing"},
                        {
                            "loc": ["body", "asker_binding"],
                            "type": "extra_forbidden",
                            "msg": "Extra",
                        },
                    ]
                },
            )
        }
    )

    code, output = _run(
        ["connectors", "personal", "snowflake", "--asker-binding", "free", "--json"], capsys
    )

    assert code == 2
    assert output["error"]["category"] == "binding_rules_unavailable"
    assert "--asker-binding" in output["error"]["message"]


def test_personal_without_a_setting_asks_cloud_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(["connectors", "personal", "snowflake", "--json"], capsys)

    assert code == 2
    assert output["error"]["message"] == "Give --on or --off, --asker-binding RULE, or both."
    assert fake.requests == []


def test_approve_of_a_connector_without_repositories_names_none(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    warehouse = {
        **_REQUEST,
        "slot": "warehouse",
        "connection": "warehouse",
        "scopes": ["read"],
        "repositories": [],
    }
    fake = cloud(
        {
            ("GET", f"{_REQUESTS}/{_REQUEST_ID}"): httpx.Response(200, json=warehouse),
            ("POST", f"{_REQUESTS}/{_REQUEST_ID}/approve"): httpx.Response(
                200, json={**warehouse, "state": "approved", "message": None}
            ),
        }
    )
    typed = io.StringIO("y\n")
    monkeypatch.setattr(typed, "isatty", lambda: True)
    monkeypatch.setattr(_cloud_connections.sys, "stdin", typed)

    assert main(["cloud", "connections", "approve", _REQUEST_ID]) == 0

    captured = capsys.readouterr()
    assert "binds warehouse of my-agent to warehouse, scopes: read." in captured.err
    assert captured.out.strip() == (
        f"Approved {_REQUEST_ID}: warehouse of my-agent is bound to warehouse, scopes: read."
    )
    assert "repositories" not in captured.err + captured.out
    assert json.loads(fake.requests[-1].content) == {"scopes": ["read"], "repositories": []}
