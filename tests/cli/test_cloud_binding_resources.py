"""`cayu cloud connections bind --resource KIND=VALUE`: what a binding reaches by kind, how
`bound`, `requests` and `approve` show and send it, and how a Cayu Cloud of any release reads it.

The built-in kinds, `repository` and `channel`, always go as `repositories` and `channels`; any
other kind goes in `resources`, once the connection's catalog is read; Cloud checks the values.
`approve` reviews a request's resources (`.../resources`, or `.../channels` on an older Cloud)
and sends exactly what the review named."""

from __future__ import annotations

import io
import json
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_connections import _AGENTS, _APPS, _bound, _refusal, _run, cloud

from cayu.cli import _cloud_api, _cloud_connections, _cloud_resources, main

__all__ = ["cloud"]

#: The Cloud the test client acts on.
_CLOUD = "https://cloud.example"
_RESOLVE = ("GET", f"{_APPS}?lifecycle=all")
_SLOT = f"{_APPS}/my-agent/connections/slack"
_LINEAR_SLOT = f"{_APPS}/my-agent/connections/linear"
_REQUESTS = "/v1/connection-binding-requests"
_REQUEST_ID = "breq_example1"
_CONNECTORS = ("GET", "/v1/connectors")
_SUPPORT = {"id": "C0SUPPORT1", "name": "support", "private": False}
_OPS = {"id": "C0OPS0001", "name": "ops", "private": False}
_BOUND = {
    "application_id": "my-agent",
    "slot": "slack",
    "connection": "example-slack",
    "scopes": ["chat:write"],
    "repositories": [],
    "channels": [_SUPPORT],
}
_REQUEST_PATH = f"{_REQUESTS}/{_REQUEST_ID}"
_REQUEST: dict[str, Any] = {
    "id": _REQUEST_ID,
    "application_id": "my-agent",
    "slot": "slack",
    "connection": "example-slack",
    "connector": None,
    "owner": None,
    "scopes": ["chat:write"],
    "repositories": [],
    "channels": ["#support", "C0OPS0001"],
    "requested_by": "user-ada",
    "requested_at": "2026-12-01T09:00:00+00:00",
    "state": "pending",
    "decided_by": None,
    "decided_at": None,
    "reason": None,
    "replaces": None,
}
#: A catalog kind (`resource_kinds`) of a connector the CLI doesn't know, which allows "All".
_PROJECT_KIND = {"id": "project", "title": "Linear projects", "allows_all": True}
_CATALOG = {
    "items": [
        {"id": "slack", "resource_kinds": [{"id": "channel", "allows_all": False}]},
        {"id": "linear", "resource_kinds": [_PROJECT_KIND]},
    ]
}
_LINEAR = ("GET", "/v1/connections/team-linear")
_LINEAR_RECORD = {"name": "team-linear", "connector": "linear", "resource_kinds": [_PROJECT_KIND]}


def _bind(*resources: str, slot: str = "slack", connection: str = "example-slack") -> list[str]:
    flags = [part for resource in resources for part in ("--resource", resource)]
    return [
        "connections",
        "bind",
        slot,
        connection,
        "--application",
        "my-agent",
        "--scope",
        "chat:write",
        *flags,
    ]


def _bind_linear(*resources: str) -> list[str]:
    return _bind(*resources, slot="linear", connection="team-linear")


def _sent_put(fake: Any) -> dict[str, Any]:
    (put,) = (request for request in fake.requests if request.method == "PUT")
    return json.loads(put.content)


def _catalog_read(fake: Any) -> bool:
    """Whether the command read a connection or the connectors' catalog."""

    return any(
        request.url.path.startswith(("/v1/connections/", "/v1/connectors"))
        for request in fake.requests
    )


def _no_put(fake: Any) -> bool:
    return all(request.method == "GET" for request in fake.requests)


# bind: the built-in kinds


@pytest.mark.parametrize(
    "channels", [("#support",), ("#support", "C0OPS0001")], ids=["one", "several"]
)
def test_channel_resources_go_as_channels_with_no_catalog_read(
    cloud, capsys: pytest.CaptureFixture[str], channels: tuple[str, ...]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("PUT", _SLOT): httpx.Response(200, json=_BOUND),
        }
    )

    code, output = _run(_bind(*(f"channel={channel}" for channel in channels)), capsys)

    assert code == 0
    assert _sent_put(fake) == {
        "connection": "example-slack",
        "scopes": ["chat:write"],
        "channels": list(channels),
    }
    assert not _catalog_read(fake)
    assert output["result"]["channels"] == [_SUPPORT]


@pytest.mark.parametrize(
    ("resources", "sent"),
    [((), ["acme/widgets"]), (("repository=acme-labs/*",), ["acme/widgets", "acme-labs/*"])],
    ids=["repository-alone", "with-resource"],
)
def test_repositories_go_as_repositories_with_no_catalog_read(
    cloud, capsys: pytest.CaptureFixture[str], resources: tuple[str, ...], sent: list[str]
) -> None:
    slot = f"{_APPS}/my-agent/connections/github"
    fake = cloud(
        {_RESOLVE: httpx.Response(200, json=_AGENTS), ("PUT", slot): httpx.Response(200, json={})}
    )

    code, _ = _run(
        [
            *_bind(*resources, slot="github", connection="my-github-app"),
            "--repository",
            "acme/widgets",
        ],
        capsys,
    )

    assert code == 0
    assert _sent_put(fake) == {
        "connection": "my-github-app",
        "scopes": ["chat:write"],
        "repositories": sent,
    }
    assert not _catalog_read(fake)


def test_a_cloud_before_channel_claims_is_named_as_such(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("PUT", _SLOT): httpx.Response(
                422,
                json={
                    "detail": [
                        {"loc": ["body", "channels"], "type": "extra_forbidden", "msg": "Extra"}
                    ]
                },
            ),
        }
    )

    code, output = _run(_bind("channel=#support"), capsys)

    assert code == 2
    assert output["error"]["category"] == "channel_claims_unavailable"
    assert output["error"]["message"] == _cloud_resources.CHANNEL_CLAIMS_UNAVAILABLE
    assert "predates channel claims" in output["error"]["message"]


@pytest.mark.parametrize(
    ("status", "code"),
    [(409, "channel_claimed"), (422, "resource_kind_unknown"), (422, "resources_conflict")],
)
def test_clouds_resource_refusals_show_its_message(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str
) -> None:
    said = "A slack binding names no resources of the kind team; it names: channel."
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("PUT", _SLOT): _refusal(status, code, said),
        }
    )

    exit_code, output = _run(_bind("channel=#support"), capsys)

    assert exit_code != 0
    assert output["error"]["code"] == code
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP {status}: {said}"


def test_a_held_channel_claim_names_what_an_admin_binds_and_where(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    """The hint names, in words, the Organization and Cloud the command acted in and every
    restriction asked for; it gives no command, since the admin runs one under their own login."""

    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("PUT", _SLOT): _refusal(422, "channel_requests_held", "Held."),
        }
    )
    arguments = [
        *_bind("channel=#support", "channel=C0OPS0001"),
        "--scope",
        "channels:read",
        "--repository",
        "acme/widgets",
    ]

    exit_code, output = _run(arguments, capsys)

    assert exit_code != 0
    assert output["error"]["message"] == (
        "Cayu Cloud API returned HTTP 422: Held. Nothing was asked for. Ask an admin of "
        f"Organization Test Organization (org_test) on {_CLOUD} to bind slot slack of Agent "
        "my-agent to connection example-slack directly, with scopes chat:write, channels:read; "
        "repositories acme/widgets; channels #support, C0OPS0001. `cayu cloud connections bind "
        "--help` and the Cayu Cloud docs give the command."
    )
    assert "`cayu cloud connections bind slack" not in output["error"]["message"]


@pytest.mark.parametrize(
    "target",
    [["--asker", "--connector", "slack"], ["--model", "claude-opus"]],
    ids=["asker", "model"],
)
def test_resources_are_refused_where_no_connection_is_bound(
    cloud, capsys: pytest.CaptureFixture[str], target: list[str]
) -> None:
    fake = cloud({_RESOLVE: httpx.Response(200, json=_AGENTS)})

    code, output = _run(
        [
            *["connections", "bind", "slack", *target, "--application", "my-agent"],
            *["--resource", "channel=#a"],
        ],
        capsys,
    )

    assert code == 2
    assert "--resource" in output["error"]["message"]
    assert _no_put(fake)


@pytest.mark.parametrize("given", ["channel", "channel=", "Channel=#a", "=#a"])
def test_a_resource_that_isnt_kind_equals_value_is_refused(
    cloud, capsys: pytest.CaptureFixture[str], given: str
) -> None:
    fake = cloud({})

    code, output = _run(_bind(given), capsys)

    assert code == 2
    assert "KIND=VALUE" in output["error"]["message"]
    assert fake.requests == []


# bind: kinds from Cloud's catalog


def test_another_kind_goes_in_resources_once_the_catalog_names_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            _LINEAR: httpx.Response(200, json=_LINEAR_RECORD),
            ("PUT", _LINEAR_SLOT): httpx.Response(200, json={}),
        }
    )

    code, _ = _run(_bind_linear("project=ENG", "project=OPS"), capsys)

    assert code == 0
    assert _sent_put(fake) == {
        "connection": "team-linear",
        "scopes": ["chat:write"],
        "resources": {"project": ["ENG", "OPS"]},
    }


def test_a_member_reads_the_kinds_from_the_connectors_catalog(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            # What a member sees of a connection: no catalog.
            _LINEAR: httpx.Response(200, json={"name": "team-linear", "connector": "linear"}),
            _CONNECTORS: httpx.Response(200, json=_CATALOG),
            ("PUT", _LINEAR_SLOT): httpx.Response(200, json={}),
        }
    )

    code, _ = _run(_bind_linear("project=*"), capsys)

    assert code == 0
    assert _sent_put(fake)["resources"] == {"project": ["*"]}


@pytest.mark.parametrize(
    "catalog",
    [{"items": [{"id": "linear"}]}, {"items": []}],
    ids=["without-kinds", "empty"],
)
def test_another_kind_on_a_cloud_without_a_catalog_predates_resources(
    cloud, capsys: pytest.CaptureFixture[str], catalog: dict[str, Any]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            _LINEAR: httpx.Response(200, json={"name": "team-linear", "connector": "linear"}),
            _CONNECTORS: httpx.Response(200, json=catalog),
        }
    )

    code, output = _run(_bind_linear("project=ENG"), capsys)

    assert code == 2
    assert output["error"]["category"] == "resources_unavailable"
    assert "predates resources" in output["error"]["message"]
    assert "project resources" in output["error"]["message"]
    assert _no_put(fake)


def test_a_cloud_refusing_resources_predates_them(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            _LINEAR: httpx.Response(200, json=_LINEAR_RECORD),
            ("PUT", _LINEAR_SLOT): httpx.Response(
                422,
                json={
                    "detail": [
                        {"loc": ["body", "resources"], "type": "extra_forbidden", "msg": "Extra"}
                    ]
                },
            ),
        }
    )

    code, output = _run(_bind_linear("project=ENG"), capsys)

    assert code == 2
    assert output["error"]["category"] == "resources_unavailable"
    assert "predates resources" in output["error"]["message"]


# bind: explicit All


def test_all_of_a_kind_that_allows_it_is_sent_explicitly(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            _LINEAR: httpx.Response(200, json=_LINEAR_RECORD),
            ("PUT", _LINEAR_SLOT): httpx.Response(200, json={}),
        }
    )

    code, _ = _run(_bind_linear("project=*"), capsys)

    assert code == 0
    assert _sent_put(fake)["resources"] == {"project": ["*"]}


@pytest.mark.parametrize(
    ("resources", "allows_all", "said"),
    [
        (("channel=*",), True, "A Slack binding has no channel=*"),
        (("repository= * ",), True, "OWNER/*"),
        (("project=*",), False, "project=* names every one of the kind, alone"),
        (("project=*", "project=ENG"), True, "project=* names every one of the kind, alone"),
    ],
    ids=["channel", "repository", "not-allowed", "not-alone"],
)
def test_all_is_refused_where_the_catalog_doesnt_allow_it(
    cloud,
    capsys: pytest.CaptureFixture[str],
    resources: tuple[str, ...],
    allows_all: bool,
    said: str,
) -> None:
    record = {**_LINEAR_RECORD, "resource_kinds": [{**_PROJECT_KIND, "allows_all": allows_all}]}
    fake = cloud(
        {_RESOLVE: httpx.Response(200, json=_AGENTS), _LINEAR: httpx.Response(200, json=record)}
    )

    code, output = _run(_bind_linear(*resources), capsys)

    assert code == 2
    assert output["error"]["category"] == "resource_all_not_allowed"
    assert said in output["error"]["message"]
    assert _no_put(fake)


# bound and requests


def test_bound_shows_each_bindings_resources_by_kind(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    github = {
        "slot": "github",
        "connection": "my-github-app",
        "scopes": ["issues:write"],
        "repositories": ["acme/widgets"],
        "channels": [],
    }
    _bound(cloud, {"items": [_BOUND, github], "pending": [_REQUEST]})

    assert main(["cloud", "connections", "bound", "--application", "my-agent"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "SLOT    CONNECTION     SCOPES        RESOURCES",
        "slack   example-slack  chat:write    channel: #support",
        "github  my-github-app  issues:write  repository: acme/widgets",
        "",
        "Waiting for an admin's approval (not bound yet):",
        "SLOT   CONNECTION     SCOPES      RESOURCES                     REQUEST",
        "slack  example-slack  chat:write  channel: #support, C0OPS0001  breq_example1",
        "An admin approves one with `cayu cloud connections approve REQUEST`.",
    ]


def test_requests_show_another_kind_and_read_no_catalog(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    linear = {**_REQUEST, "slot": "linear", "channels": [], "resources": {"project": ["ENG"]}}
    fake = cloud({("GET", _REQUESTS): httpx.Response(200, json={"items": [linear]})})

    assert main(["cloud", "connections", "requests"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[5] == "RESOURCES"
    assert "project: ENG" in lines[1]
    assert [request.url.path for request in fake.requests] == [_REQUESTS]


# approve


def _typed_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    typed = io.StringIO("y\n")
    monkeypatch.setattr(typed, "isatty", lambda: True)
    monkeypatch.setattr(_cloud_connections.sys, "stdin", typed)


def _approved() -> httpx.Response:
    binding = {**_BOUND, "channels": [_SUPPORT, _OPS]}
    return httpx.Response(
        200,
        json={**_REQUEST, "state": "approved", "decided_by": "user-grace", "binding": binding},
    )


def _channel_reviewed(requested: str, channel: dict[str, Any]) -> dict[str, Any]:
    return {
        "requested": requested,
        "id": channel["id"],
        "name": channel["name"],
        "details": {"private": channel["private"]},
    }


#: Cloud's review of the request (`GET .../resources`): its channels as Slack names them now.
_REVIEWED = {
    "resources": {
        "channel": [_channel_reviewed("#support", _SUPPORT), _channel_reviewed("C0OPS0001", _OPS)]
    }
}
_MISSING = httpx.Response(404, json={"detail": "Not Found"})


def test_approve_reviews_and_sends_the_channels_as_slack_names_them(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=_REQUEST),
            ("GET", f"{_REQUEST_PATH}/resources"): httpx.Response(200, json=_REVIEWED),
            ("POST", f"{_REQUEST_PATH}/approve"): _approved(),
        }
    )
    _typed_yes(monkeypatch)

    assert main(["cloud", "connections", "approve", _REQUEST_ID]) == 0

    captured = capsys.readouterr()
    grant = "scopes: chat:write; channels: #support (C0SUPPORT1), #ops (C0OPS0001)."
    assert f"binds slack of my-agent to example-slack, {grant}" in captured.err
    assert captured.out.strip().endswith(grant)
    assert [(request.method, request.url.path) for request in fake.requests] == [
        ("GET", _REQUEST_PATH),
        ("GET", f"{_REQUEST_PATH}/resources"),
        ("POST", f"{_REQUEST_PATH}/approve"),
    ]
    assert json.loads(fake.requests[-1].content) == {
        "scopes": ["chat:write"],
        "repositories": [],
        "channels": [_SUPPORT, _OPS],
    }


def test_approve_says_which_channel_slack_names_otherwise_and_which_is_private(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    private = {"id": "G0PRIVATE1", "name": "incidents", "private": True}
    reviewed = {
        "resources": {
            "channel": [
                _channel_reviewed("#help", _SUPPORT),
                _channel_reviewed("G0PRIVATE1", private),
            ]
        }
    }
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(
                200, json={**_REQUEST, "channels": ["#help", "G0PRIVATE1"]}
            ),
            ("GET", f"{_REQUEST_PATH}/resources"): httpx.Response(200, json=reviewed),
            ("POST", f"{_REQUEST_PATH}/approve"): _approved(),
        }
    )
    _typed_yes(monkeypatch)

    assert main(["cloud", "connections", "approve", _REQUEST_ID]) == 0

    err = capsys.readouterr().err
    assert "channels: #support (C0SUPPORT1), #incidents (G0PRIVATE1, private)." in err
    assert "Asked for by another name: #help is #support (C0SUPPORT1)." in err
    assert json.loads(fake.requests[-1].content)["channels"] == [_SUPPORT, private]


_LINEAR_REQUEST = {
    **_REQUEST,
    "slot": "linear",
    "connection": "team-linear",
    "channels": [],
    "resources": {"project": ["engineering"]},
}
_ENG = {"requested": "engineering", "id": "proj_1", "name": "ENG", "details": {"team": "core"}}


def test_approve_sends_another_kind_in_resources_exactly_as_reviewed(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=_LINEAR_REQUEST),
            ("GET", f"{_REQUEST_PATH}/resources"): httpx.Response(
                200, json={"resources": {"project": [_ENG]}}
            ),
            ("POST", f"{_REQUEST_PATH}/approve"): httpx.Response(
                200,
                json={
                    **_LINEAR_REQUEST,
                    "state": "approved",
                    "binding": {"resources": {"project": ["proj_1"]}},
                },
            ),
        }
    )
    _typed_yes(monkeypatch)

    assert main(["cloud", "connections", "approve", _REQUEST_ID]) == 0

    err = capsys.readouterr().err
    assert "scopes: chat:write; project resources: ENG (proj_1)." in err
    assert "Asked for by another name: engineering is ENG (proj_1)." in err
    assert json.loads(fake.requests[-1].content) == {
        "scopes": ["chat:write"],
        "repositories": [],
        "resources": {"project": [_ENG]},
    }


def test_an_older_cloud_reviews_channels_through_channels(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    named = {"items": [{"requested": "#support", **_SUPPORT}, {"requested": "C0OPS0001", **_OPS}]}
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=_REQUEST),
            ("GET", f"{_REQUEST_PATH}/resources"): _MISSING,
            ("GET", f"{_REQUEST_PATH}/channels"): httpx.Response(200, json=named),
            ("POST", f"{_REQUEST_PATH}/approve"): _approved(),
        }
    )

    assert main(["cloud", "connections", "approve", _REQUEST_ID, "--yes"]) == 0

    assert [request.url.path for request in fake.requests] == [
        _REQUEST_PATH,
        f"{_REQUEST_PATH}/resources",
        f"{_REQUEST_PATH}/channels",
        f"{_REQUEST_PATH}/approve",
    ]
    assert json.loads(fake.requests[-1].content) == {
        "scopes": ["chat:write"],
        "repositories": [],
        "channels": [_SUPPORT, _OPS],
    }


def test_approve_without_resources_reviews_nothing_and_approves_as_before(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    older = {key: value for key, value in _REQUEST.items() if key != "channels"}
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=older),
            ("POST", f"{_REQUEST_PATH}/approve"): httpx.Response(
                200, json={**older, "state": "approved"}
            ),
        }
    )

    assert main(["cloud", "connections", "approve", _REQUEST_ID, "--yes"]) == 0

    assert json.loads(fake.requests[-1].content) == {"scopes": ["chat:write"], "repositories": []}
    assert [request.url.path for request in fake.requests] == [
        _REQUEST_PATH,
        f"{_REQUEST_PATH}/approve",
    ]


def test_channels_a_cloud_cant_name_are_not_approved(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=_REQUEST),
            ("GET", f"{_REQUEST_PATH}/resources"): _MISSING,
            ("GET", f"{_REQUEST_PATH}/channels"): _MISSING,
        }
    )

    code, output = _run(["connections", "approve", _REQUEST_ID, "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "channel_review_unavailable"
    assert _no_put(fake)


@pytest.mark.parametrize(
    ("code", "hint"),
    [
        (
            "channel_changed_since_request",
            "Approve it again to review the channels as Slack names them now.",
        ),
        (
            "resource_changed_since_request",
            "Approve it again to review them as the service names them now.",
        ),
    ],
)
def test_a_change_since_the_review_approves_nothing_and_is_not_retried(
    cloud, capsys: pytest.CaptureFixture[str], code: str, hint: str
) -> None:
    said = "Channels whose mentions reach this Agent: the service names them #help (C0S) now."
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=_REQUEST),
            ("GET", f"{_REQUEST_PATH}/resources"): httpx.Response(200, json=_REVIEWED),
            ("POST", f"{_REQUEST_PATH}/approve"): _refusal(409, code, said),
        }
    )

    exit_code, output = _run(["connections", "approve", _REQUEST_ID, "--yes"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert output["error"]["message"] == (
        f"Cayu Cloud API returned HTTP 409: {said} Nothing was bound. {hint}"
    )
    assert sum(request.method == "POST" for request in fake.requests) == 1


_GITHUB_REQUEST = {
    **_REQUEST,
    "slot": "github",
    "connection": "my-github-app",
    "repositories": ["acme/widgets"],
    "channels": [],
}


def test_a_github_request_on_a_cloud_before_resources_is_approved_as_asked(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=_GITHUB_REQUEST),
            ("GET", f"{_REQUEST_PATH}/resources"): _MISSING,
            ("POST", f"{_REQUEST_PATH}/approve"): httpx.Response(
                200, json={**_GITHUB_REQUEST, "state": "approved"}
            ),
        }
    )

    assert main(["cloud", "connections", "approve", _REQUEST_ID, "--yes"]) == 0

    assert [request.url.path for request in fake.requests] == [
        _REQUEST_PATH,
        f"{_REQUEST_PATH}/resources",
        f"{_REQUEST_PATH}/approve",
    ]
    assert json.loads(fake.requests[-1].content) == {
        "scopes": ["chat:write"],
        "repositories": ["acme/widgets"],
    }


def test_a_review_without_a_kind_the_request_asks_for_approves_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=_REQUEST),
            ("GET", f"{_REQUEST_PATH}/resources"): httpx.Response(200, json={"resources": {}}),
        }
    )

    code, output = _run(["connections", "approve", _REQUEST_ID, "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "resource_review_unavailable"
    assert "decline it" in output["error"]["message"]
    assert _no_put(fake)


def test_the_approval_receipt_names_what_was_bound_and_the_json_stays_as_cloud_answered(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    approved = {
        **_LINEAR_REQUEST,
        "state": "approved",
        "binding": {"resources": {"project": ["proj_1"]}},
    }
    cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=_LINEAR_REQUEST),
            ("GET", f"{_REQUEST_PATH}/resources"): httpx.Response(
                200, json={"resources": {"project": [_ENG]}}
            ),
            ("POST", f"{_REQUEST_PATH}/approve"): httpx.Response(200, json=approved),
        }
    )

    assert main(["cloud", "connections", "approve", _REQUEST_ID, "--yes"]) == 0
    out = capsys.readouterr().out
    assert "project resources: ENG (proj_1)." in out
    assert "engineering" not in out

    code, output = _run(["connections", "approve", _REQUEST_ID, "--yes", "--json"], capsys)
    assert code == 0
    assert output["result"] == approved
    assert set(output) == {"ok", "operation", "organization", "result"}
    assert not [key for key in output if key.startswith("_")]


_UNREGISTERED_404 = httpx.Response(
    404, json={"detail": {"code": "resource_not_found", "message": "Missing."}}
)


@pytest.mark.parametrize(
    "answer",
    [
        _refusal(404, "binding_request_not_found", "No such binding request."),
        _UNREGISTERED_404,
    ],
    ids=["registered", "unregistered"],
)
def test_a_coded_404_from_the_review_approves_nothing(
    cloud, capsys: pytest.CaptureFixture[str], answer: httpx.Response
) -> None:
    fake = cloud(
        {
            ("GET", _REQUEST_PATH): httpx.Response(200, json=_GITHUB_REQUEST),
            ("GET", f"{_REQUEST_PATH}/resources"): answer,
        }
    )

    code, output = _run(["connections", "approve", _REQUEST_ID, "--yes"], capsys)

    assert code == 2
    assert "HTTP 404" in output["error"]["message"]
    assert _no_put(fake)
    assert f"{_REQUEST_PATH}/channels" not in [request.url.path for request in fake.requests]


def test_an_unregistered_coded_404_is_passed_on_not_read_as_connections_off(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", "/v1/connections/absent"): _UNREGISTERED_404})

    code, output = _run(["connections", "show", "absent"], capsys)

    assert code != 0
    assert "resource_not_found" in output["error"]["message"]
    assert not any(request.url.path == "/v1/connections-status" for request in fake.requests)


@pytest.mark.parametrize(
    ("answer", "missing"), [(_MISSING, True), (_UNREGISTERED_404, False)], ids=["bare", "coded"]
)
def test_only_a_bare_404_reads_as_a_missing_route(answer: httpx.Response, missing: bool) -> None:
    rejection = _cloud_api._rejection(answer)

    assert rejection.structured is not missing
    assert _cloud_resources.route_missing(rejection) is missing
