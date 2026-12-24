"""`cayu cloud notifications show|groups|destinations|agent-people|administrators`."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_features import _refusal as _refused
from tests.cli.test_cloud_features import cloud as _cloud

from cayu.cli import main

cloud = _cloud

_PATH = "/v1/notifications"
_GROUPS = f"{_PATH}/groups"
_DESTINATIONS = f"{_PATH}/destinations"
_AGENTS = ("GET", "/v1/applications?lifecycle=all")
_LISTED = httpx.Response(200, json={"items": [{"id": "help-desk", "name": "Help desk"}]})
_AT = "2026-12-03T12:00:00+00:00"
_GROUP = {
    "id": "grp_1",
    "name": "On call",
    "kinds": ["approval", "problem"],
    "application_ids": ["help-desk"],
}
_EMAIL = {
    "id": "dst_1",
    "type": "email",
    "address": "oncall@example.com",
    "channel": None,
    "group_ids": ["grp_1"],
    "status": "lapsed",
    "lapsed_reason": "bounced",
}
_SLACK = {
    "id": "dst_2",
    "type": "slack",
    "address": None,
    "channel": {"id": "C1", "name": "alerts"},
    "group_ids": ["grp_1"],
    "status": "confirmed",
    "lapsed_reason": None,
}
_SETUP: dict[str, Any] = {
    "kinds": ["approval", "problem", "a_later_kind"],
    "email_available": True,
    "administrators": {"enabled": True, "kinds": ["connection_request"], "people": []},
    "agent_people": {
        "enabled": False,
        "kinds": ["approval"],
        "people": [{"address": "ana@example.com", "status": "confirmed", "lapsed_reason": None}],
    },
    "groups": [_GROUP, {**_GROUP, "id": "grp_2", "name": "All\x1b[2J", "application_ids": None}],
    "destinations": [_EMAIL, _SLACK],
    "notifications": [
        {
            "id": "ntf_1",
            "created_at": _AT,
            "title": "Approval needed",
            "application_id": "help-desk",
            "status": "failed",
            "last_error": None,
            "email_deliveries": [{"last_error": "address_refused"}],
            "slack_deliveries": [{"last_error": "address_refused"}, {"last_error": None}],
        }
    ],
}


def _json(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "notifications", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = main(["cloud", "notifications", *arguments])
    return code, capsys.readouterr().out


def _writes(fake: Any) -> list[tuple[str, str, object]]:
    return [
        (request.method, request.url.path, json.loads(request.content) if request.content else None)
        for request in fake.requests
        if request.method != "GET"
    ]


def test_show_prints_the_setup_and_how_the_latest_went(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _PATH): httpx.Response(200, json=_SETUP)})

    code, output = _json(["show"], capsys)
    assert (code, output["operation"], output["result"]) == (0, "notifications.show", _SETUP)

    code, out = _text(["show"], capsys)
    lines = [" ".join(line.split()) for line in out.splitlines()]
    assert code == 0 and "\x1b" not in out
    assert lines[:3] == [
        "Kinds: approval, problem, a_later_kind",
        "Emails to administrators: on (connection_request)",
        "Emails to Agents' people: off (approval)",
    ]
    for line in (
        "grp_1 On call approval, problem help-desk",
        "grp_2 All?[2J approval, problem every Agent",
        "dst_1 oncall@example.com lapsed (bounced) grp_1",
        "dst_2 Slack #alerts confirmed grp_1",
        "Agents' people ana@example.com confirmed",
        f"{_AT} Approval needed help-desk failed address_refused",
    ):
        assert line in lines


def test_show_of_an_empty_setup_says_none(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    empty = {**_SETUP, "email_available": False}
    empty.update(groups=[], destinations=[], notifications=[], agent_people={"enabled": False})
    cloud({("GET", _PATH): httpx.Response(200, json=empty)})

    code, out = _text(["show"], capsys)

    assert code == 0
    assert "This Cayu Cloud sends no notification email." in out
    assert "emailed" not in out
    for title in ("Groups", "Destinations", "Latest notifications"):
        assert f"{title}: none" in out


@pytest.mark.parametrize(
    ("flags", "agents"), [([], None), (["--all-agents"], None), (["--agent", "Help desk"], True)]
)
def test_a_group_is_created_with_any_kind_named(
    cloud, capsys: pytest.CaptureFixture[str], flags: list[str], agents: bool | None
) -> None:
    fake = cloud({_AGENTS: _LISTED, ("POST", _GROUPS): httpx.Response(201, json=_GROUP)})
    create = ["groups", "create", "--name", "On call", "--kind", "approval", "a_later_kind", *flags]

    code, output = _json(create, capsys)

    assert (code, output["operation"]) == (0, "notifications.groups.create"), output
    assert output["organization"]["id"] == "org_test"
    body = {
        "name": "On call",
        "kinds": ["approval", "a_later_kind"],
        "application_ids": None if agents is None else ["help-desk"],
    }
    assert _writes(fake) == [("POST", _GROUPS, body)]


@pytest.mark.parametrize(
    ("flags", "changed"),
    [
        (["--name", "Night"], {"name": "Night"}),
        (["--kind", "question"], {"kinds": ["question"]}),
        (["--all-agents"], {"application_ids": None}),
    ],
)
def test_a_group_keeps_what_a_change_does_not_name(
    cloud, capsys: pytest.CaptureFixture[str], flags: list[str], changed: dict[str, object]
) -> None:
    path = f"{_GROUPS}/grp_1"
    fake = cloud(
        {
            ("GET", _PATH): httpx.Response(200, json=_SETUP),
            ("PUT", path): httpx.Response(200, json=_GROUP),
        }
    )

    code, output = _json(["groups", "set", "grp_1", *flags], capsys)

    assert (code, output["operation"]) == (0, "notifications.groups.set"), output
    kept = {name: _GROUP[name] for name in ("name", "kinds", "application_ids")}
    assert _writes(fake) == [("PUT", path, {**kept, **changed})]


def test_a_change_of_nothing_or_of_no_group_is_refused_unsent(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", _PATH): httpx.Response(200, json=_SETUP)})

    code, output = _json(["groups", "set", "grp_1"], capsys)
    assert (code, output["error"]["category"]) == (2, "invalid_input")
    code, output = _json(["groups", "set", "grp_9", "--name", "Night"], capsys)
    assert (code, output["error"]["code"]) == (2, "notification_group_not_found")
    assert _writes(fake) == []


@pytest.mark.parametrize(
    ("where", "sent"),
    [
        (["--email", "oncall@example.com"], {"type": "email", "address": "oncall@example.com"}),
        (
            ["--slack-connection", "team", "--slack-channel", "#alerts"],
            {"type": "slack", "connection": "team", "channel": "#alerts"},
        ),
    ],
)
def test_a_destination_is_an_address_or_a_channel(
    cloud, capsys: pytest.CaptureFixture[str], where: list[str], sent: dict[str, object]
) -> None:
    fake = cloud({("POST", _DESTINATIONS): httpx.Response(201, json=_SLACK)})

    code, output = _json(["destinations", "create", *where, "--group", "grp_1", "grp_2"], capsys)

    assert (code, output["operation"]) == (0, "notifications.destinations.create"), output
    body = {**sent, "group_ids": ["grp_1", "grp_2"]}
    assert _writes(fake) == [("POST", _DESTINATIONS, body)]


@pytest.mark.parametrize(
    "arguments",
    [
        ["destinations", "create", "--group", "grp_1"],
        ["destinations", "create", "--slack-channel", "#alerts", "--group", "grp_1"],
        [
            *("destinations", "create", "--email", "a@example.com"),
            *("--slack-connection", "team", "--group", "grp_1"),
        ],
        ["destinations", "create", "--email", "a@example.com"],
        ["groups", "create", "--name", "On call", "--kind", "approval", "--all"],
        ["groups", "set", "grp_1", "--agent", "help-desk", "--all-agents"],
        ["agent-people"],
        ["administrators", "--on", "--off"],
    ],
)
def test_an_unclear_command_is_refused_unsent(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    fake = cloud({})

    code, output = _json(arguments, capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert _writes(fake) == []


@pytest.mark.parametrize(
    ("arguments", "method", "path", "body", "answer", "said"),
    [
        (["groups", "delete", "grp_1"], "DELETE", f"{_GROUPS}/grp_1", None, None, "Deleted grp_1."),
        (
            ["groups", "test", "grp_1"],
            "POST",
            f"{_GROUPS}/grp_1/test",
            None,
            {"id": "ntf_1", "status": "queued", "group_ids": ["grp_1"]},
            "Test notification ntf_1 is queued for grp_1.",
        ),
        (
            ["destinations", "set", "dst_2", "--group", "grp_1"],
            "PUT",
            f"{_DESTINATIONS}/dst_2",
            {"group_ids": ["grp_1"]},
            _SLACK,
            "Destination dst_2, Slack #alerts: confirmed, in grp_1.",
        ),
        (
            ["destinations", "test", "dst_2"],
            "POST",
            f"{_DESTINATIONS}/dst_2/test",
            None,
            _SLACK,
            "Posted a test message. Destination dst_2, Slack #alerts: confirmed, in grp_1.",
        ),
        (
            ["destinations", "delete", "dst/2"],
            "DELETE",
            f"{_DESTINATIONS}/dst%2F2",
            None,
            None,
            "Deleted dst/2.",
        ),
        (
            ["agent-people", "--on"],
            "PUT",
            f"{_PATH}/agent-people",
            {"enabled": True},
            {"enabled": True},
            "Cayu Cloud emails the people of each Agent about its approvals and questions.",
        ),
        (
            ["administrators", "--off"],
            "PUT",
            f"{_PATH}/administrators",
            {"enabled": False},
            {"enabled": False},
            "Cayu Cloud doesn't email the administrators what only they may decide, such as a "
            "connection request.",
        ),
    ],
)
def test_each_change_is_sent_and_said(
    cloud,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    method: str,
    path: str,
    body: object,
    answer: object,
    said: str,
) -> None:
    response = httpx.Response(204) if answer is None else httpx.Response(200, json=answer)
    fake = cloud({(method, path): response})

    code, out = _text(arguments, capsys)

    assert (code, out) == (0, f"{said}\n")
    request = fake.requests[-1]
    assert (request.method, request.url.raw_path.decode()) == (method, path)
    assert (json.loads(request.content) if request.content else None) == body


@pytest.mark.parametrize(
    ("status", "refusal"),
    [
        (404, "notification_group_not_found"),
        (409, "notification_group_has_destinations"),
        (503, "notifications_unavailable"),
    ],
)
def test_a_refusal_keeps_its_code_and_message(
    cloud, capsys: pytest.CaptureFixture[str], status: int, refusal: str
) -> None:
    cloud({("DELETE", f"{_GROUPS}/grp_1"): _refused(status, refusal, "Not now.")})

    code, output = _json(["groups", "delete", "grp_1"], capsys)

    assert (code, output["error"]["code"]) == (2, refusal)
    assert "Not now." in output["error"]["message"]


def test_an_unknown_kind_points_to_the_list(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    detail = [{"loc": ["body", "kinds", 0], "type": "literal_error", "msg": "Unknown"}]
    cloud({("POST", _GROUPS): httpx.Response(422, json={"detail": detail})})

    code, output = _json(["groups", "create", "--name", "On call", "--kind", "nope"], capsys)

    assert code == 2
    assert "`cayu cloud notifications show`" in output["error"]["message"]


@pytest.mark.parametrize(
    "arguments", [["show"], ["groups", "test", "grp_1"], ["administrators", "--on"]]
)
def test_an_older_cloud_is_said(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    cloud({})

    code, output = _json(arguments, capsys)

    assert (code, output["error"]["category"]) == (2, "notifications_unsupported")
    assert "yet" in output["error"]["message"]
