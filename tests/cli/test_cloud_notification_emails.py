"""`cayu cloud notifications emails show|set` over Cloud's own-notification-email route."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_features import _refusal as _refused
from tests.cli.test_cloud_features import cloud as _cloud

from cayu.cli import main

cloud = _cloud

_PATH = "/v1/me/notification-emails"
_CHOICE = {
    "email_available": True,
    "email_choice": True,
    "kinds": [
        {"kind": "approval", "title": "An approval waits", "email": True},
        {"kind": "question", "title": "A question waits", "email": False},
    ],
}


def _run(
    arguments: list[str], capsys: pytest.CaptureFixture[str], *, as_json: bool = True
) -> tuple[int, Any]:
    code = main(["cloud", "notifications", "emails", *arguments, *(["--json"] * as_json)])
    out = capsys.readouterr().out
    return code, json.loads(out) if as_json else out


def test_show_lists_each_kind(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _PATH): httpx.Response(200, json=_CHOICE)})

    code, output = _run(["show"], capsys)
    assert (code, output["operation"], output["result"]) == (
        0,
        "notifications.emails.show",
        _CHOICE,
    )
    code, out = _run(["show"], capsys, as_json=False)
    assert code == 0
    assert [line.split()[:2] for line in out.splitlines()[1:]] == [
        ["approval", "on"],
        ["question", "off"],
    ]


@pytest.mark.parametrize(
    ("available", "said"), [(True, "can't leave one person out"), (False, "sends no notification")]
)
def test_show_says_when_there_is_nothing_to_choose(
    cloud, capsys: pytest.CaptureFixture[str], available: bool, said: str
) -> None:
    answer = {"email_available": available, "email_choice": False, "kinds": []}
    cloud({("GET", _PATH): httpx.Response(200, json=answer)})

    code, out = _run(["show"], capsys, as_json=False)

    assert code == 0
    assert out.startswith("There is nothing to choose") and said in out


@pytest.mark.parametrize("as_json", [True, False])
@pytest.mark.parametrize("kinds", [None, [None]])
def test_an_answer_without_kinds_is_invalid(
    cloud, capsys: pytest.CaptureFixture[str], kinds: object, as_json: bool
) -> None:
    cloud({("GET", _PATH): httpx.Response(200, json={**_CHOICE, "kinds": kinds})})

    code, output = _run(["show"], capsys, as_json=as_json)

    assert code == 2
    assert not as_json or output["error"]["category"] == "api_response_invalid"


def test_set_sends_only_the_kinds_it_names(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({("PUT", _PATH): httpx.Response(200, json=_CHOICE)})

    code, output = _run(["set", "--on", "a", "b", "--off", "c", "--off", "d"], capsys)

    assert (code, output["operation"]) == (0, "notifications.emails.set"), output
    assert output["organization"]["id"] == "org_test"
    assert json.loads(fake.requests[-1].content) == {
        "kinds": {"a": True, "b": True, "c": False, "d": False}
    }


@pytest.mark.parametrize("flags", [[], ["--on", "a", "--off", "a"]])
def test_set_needs_one_choice_for_a_kind(
    cloud, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    fake = cloud({})

    code, output = _run(["set", *flags], capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert all(request.method == "GET" for request in fake.requests)


@pytest.mark.parametrize(
    ("status", "refusal"),
    [
        (403, "person_required"),
        (403, "organization_membership_required"),
        (409, "notification_email_choice_unavailable"),
        (409, "notification_email_not_configured"),
        (503, "notifications_not_configured"),
    ],
)
def test_a_refusal_keeps_its_code_and_message(
    cloud, capsys: pytest.CaptureFixture[str], status: int, refusal: str
) -> None:
    cloud({("PUT", _PATH): _refused(status, refusal, "Not here.")})

    code, output = _run(["set", "--on", "a"], capsys)

    assert (code, output["error"]["code"]) == (2, refusal)
    assert "Not here." in output["error"]["message"]


def test_an_unread_membership_says_nothing_about_admins(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = _refused(503, "organization_directory_unavailable", "Try again.")
    cloud({("PUT", _PATH): refusal})

    code, output = _run(["set", "--on", "a"], capsys)

    assert (code, output["error"]["code"]) == (2, "organization_directory_unavailable")
    assert "your membership" in output["error"]["message"]


def test_an_unknown_kind_points_to_the_list(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    detail = [{"loc": ["body", "kinds", "a", "[key]"], "type": "literal_error", "msg": "Unknown"}]
    cloud({("PUT", _PATH): httpx.Response(422, json={"detail": detail})})

    code, output = _run(["set", "--on", "a"], capsys)

    assert code == 2
    assert "`cayu cloud notifications emails show`" in output["error"]["message"]


@pytest.mark.parametrize("arguments", [["show"], ["set", "--off", "a"]])
def test_an_older_cloud_is_said(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    cloud({})

    code, output = _run(arguments, capsys)

    assert (code, output["error"]["category"]) == (2, "notification_emails_unsupported")
