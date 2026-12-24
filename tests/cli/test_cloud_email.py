"""`cayu cloud email show|set|senders|sending` over Cloud's email routes."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_features import cloud as _cloud

from cayu.cli import main

cloud = _cloud

_AGENTS = ("GET", "/v1/applications?lifecycle=all")
_LISTED = httpx.Response(200, json={"items": [{"id": "help-desk", "name": "Help desk"}]})
_EMAIL = "/v1/applications/help-desk/email"
_SENDERS = f"{_EMAIL}/senders"
_SENDING = "/v1/organization/email-sending"
_AT = "2026-12-03T12:00:00+00:00"
_AGENT = ["--application", "Help desk"]


def _address(**changes: object) -> dict[str, Any]:
    return {
        "mail": "on",
        "address": "help-desk@agents.example.com",
        "domain": "agents.example.com",
        "display_name": "Help desk",
        "display_name_set": False,
        **changes,
    }


def _senders(**changes: object) -> dict[str, Any]:
    return {
        "managed_in": "cloud",
        "addresses": ["ana@example.com"],
        "proposals": [
            {"id": "snd_1", "address": "ben@example.com", "reason": "Asked for it.", "at": _AT}
        ],
        **changes,
    }


def _usage(**changes: object) -> dict[str, Any]:
    return {
        "mail": "on",
        "daily_cap": 100,
        "daily_cap_set": None,
        "daily_cap_ceiling": 1000,
        "sent_today": 7,
        "resets_at": "2026-12-04T00:00:00+00:00",
        "paused": None,
        "paused_at": None,
        "set_by": None,
        "set_at": None,
        **changes,
    }


def _refused(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message}})


def _json(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "email", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = main(["cloud", "email", *arguments])
    return code, capsys.readouterr().out


def _sent(fake: Any) -> tuple[str, object]:
    request = fake.requests[-1]
    return request.method, json.loads(request.content) if request.content else None


def test_show_prints_the_address(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({_AGENTS: _LISTED, ("GET", _EMAIL): httpx.Response(200, json=_address())})

    code, out = _text(["show", *_AGENT], capsys)
    assert code == 0
    assert out.splitlines() == [
        "Address: help-desk@agents.example.com",
        "Display name: Help desk (the Agent's own name)",
    ]
    code, output = _json(["show", *_AGENT], capsys)
    assert (code, output["operation"], output["result"]) == (0, "email.show", _address())


@pytest.mark.parametrize(
    ("mail", "first"),
    [
        ("off", "Mail is off on this Cayu Cloud."),
        ("on", "This Agent has no email address."),
    ],
)
def test_show_says_why_there_is_no_address(
    cloud, capsys: pytest.CaptureFixture[str], mail: str, first: str
) -> None:
    answer = _address(mail=mail, address=None)
    cloud({_AGENTS: _LISTED, ("GET", _EMAIL): httpx.Response(200, json=answer)})

    code, out = _text(["show", *_AGENT], capsys)

    assert (code, out.splitlines()[0]) == (0, first)
    assert "This Agent has no email address." in out


@pytest.mark.parametrize(
    ("flags", "body"),
    [
        (["--local-part", "help"], {"local_part": "help"}),
        (["--display-name", "Help"], {"display_name": "Help"}),
        (
            ["--local-part", "help", "--reset-display-name"],
            {"local_part": "help", "display_name": None},
        ),
    ],
)
def test_set_sends_only_what_it_names(
    cloud, capsys: pytest.CaptureFixture[str], flags: list[str], body: dict[str, object]
) -> None:
    fake = cloud({_AGENTS: _LISTED, ("PUT", _EMAIL): httpx.Response(200, json=_address())})

    code, output = _json(["set", *_AGENT, *flags], capsys)

    assert (code, output["operation"]) == (0, "email.set"), output
    assert output["organization"]["id"] == "org_test"
    assert _sent(fake) == ("PUT", body)


@pytest.mark.parametrize(
    "arguments",
    [
        ["set", *_AGENT, "--reset-display"],
        ["set", *_AGENT, "--local", "help"],
        ["sending", "set", "--reset-daily"],
        ["sending", "set", "--daily", "5"],
        ["held", "release", "msg_1", *_AGENT, "--confirm"],
        ["held", "release", "msg_1", *_AGENT, "--add"],
        ["messages", "save", "msg_1", "text", *_AGENT, "--forc"],
        ["messages", "delete-all", *_AGENT, "--ye"],
        ["held", "delete", "msg_1", *_AGENT, "--rea", "Spam."],
        ["senders", "add", "ana@example.com", *_AGENT, "--acting", "helper"],
        ["activity", *_AGENT, "--sin", "1h"],
    ],
)
def test_a_shortened_option_changes_nothing(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    fake = cloud({})

    code, output = _json(arguments, capsys)

    assert (code, output["error"]["category"], fake.requests) == (2, "invalid_input", [])


def test_set_without_a_change_is_refused_unsent(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({_AGENTS: _LISTED})

    code, output = _json(["set", *_AGENT], capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert all(request.method == "GET" for request in fake.requests)


@pytest.mark.parametrize(
    ("status", "refusal"),
    [
        (409, "address_taken"),
        (409, "mail_off"),
        (409, "mail_not_declared"),
        (422, "address_invalid"),
        (422, "address_reserved"),
        (422, "display_name_invalid"),
    ],
)
def test_a_refused_address_keeps_its_code_and_message(
    cloud, capsys: pytest.CaptureFixture[str], status: int, refusal: str
) -> None:
    cloud({_AGENTS: _LISTED, ("PUT", _EMAIL): _refused(status, refusal, "Choose another.")})

    code, output = _json(["set", *_AGENT, "--local-part", "help"], capsys)

    assert (code, output["error"]["code"]) == (2, refusal)
    assert "Choose another." in output["error"]["message"]


@pytest.mark.parametrize(
    "arguments",
    [
        ["show", *_AGENT],
        ["senders", "list", *_AGENT],
        ["activity", *_AGENT],
        ["sending", "show"],
    ],
)
def test_a_cloud_without_agent_email_says_so(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    cloud({_AGENTS: _LISTED})

    code, output = _json(arguments, capsys)

    assert (code, output["error"]["category"]) == (2, "agent_email_unsupported")
    assert output["error"]["message"] == "This Cayu Cloud doesn't serve agent email yet."


def test_a_404_with_a_reason_is_not_taken_for_an_older_cloud(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({_AGENTS: _LISTED, ("GET", _EMAIL): _refused(404, "something_new", "It moved.")})

    code, output = _json(["show", *_AGENT], capsys)

    assert (code, output["error"]["category"]) == (2, "api_request_rejected")
    assert "It moved." in output["error"]["message"]


def test_senders_list_shows_the_list_and_what_waits(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # The Agent wrote the reason, so its control characters never reach the terminal.
    proposal = {**_senders()["proposals"][0], "reason": "Asked\x1b[2J for it."}
    answer = _senders(proposals=[proposal])
    cloud({_AGENTS: _LISTED, ("GET", _SENDERS): httpx.Response(200, json=answer)})

    code, out = _text(["senders", "list", *_AGENT], capsys)

    assert code == 0
    assert out.startswith("The senders list is kept in Cayu Cloud.\nAllowed senders:\n  ana@")
    assert "snd_1" in out and "ben@example.com" in out and "\x1b" not in out
    code, output = _json(["senders", "list", *_AGENT], capsys)
    assert (code, output["operation"], output["result"]) == (0, "email.senders.list", answer)


@pytest.mark.parametrize(
    ("kept", "said"), [("code", "the Agent's code"), (None, "nobody is on the list")]
)
def test_senders_list_says_where_the_list_is(
    cloud, capsys: pytest.CaptureFixture[str], kept: str | None, said: str
) -> None:
    answer = _senders(managed_in=kept, addresses=[], proposals=[])
    cloud({_AGENTS: _LISTED, ("GET", _SENDERS): httpx.Response(200, json=answer)})

    code, out = _text(["senders", "list", *_AGENT], capsys)

    assert code == 0 and said in out


@pytest.mark.parametrize("action", ["add", "remove"])
def test_senders_are_added_and_removed(
    cloud, capsys: pytest.CaptureFixture[str], action: str
) -> None:
    fake = cloud({_AGENTS: _LISTED, ("POST", _SENDERS): httpx.Response(200, json=_senders())})

    code, output = _json(["senders", action, "ana@example.com", "ben@example.com", *_AGENT], capsys)

    assert (code, output["operation"]) == (0, f"email.senders.{action}"), output
    assert _sent(fake) == ("POST", {action: ["ana@example.com", "ben@example.com"]})


def test_a_list_in_the_agents_code_is_not_changed_here(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = _refused(409, "senders_in_code", "This list is written in the Agent's code.")
    cloud({_AGENTS: _LISTED, ("POST", _SENDERS): refusal})

    code, output = _json(["senders", "add", "ana@example.com", *_AGENT], capsys)

    assert (code, output["error"]["code"]) == (2, "senders_in_code")


@pytest.mark.parametrize(
    ("action", "state", "status"),
    [("approve", "allowed", 0), ("deny", "denied", 0), ("approve", "denied", 3)],
)
def test_a_proposal_is_answered_as_it_is_decided(
    cloud, capsys: pytest.CaptureFixture[str], action: str, state: str, status: int
) -> None:
    proposal = {
        "id": "snd_1",
        "address": "ben@example.com",
        "state": state,
        "at": _AT,
        "decided_by": "ada",
    }
    path = f"{_EMAIL}/sender-proposals/snd_1/{action}"
    fake = cloud(
        {_AGENTS: _LISTED, ("POST", path): httpx.Response(200, json={"proposal": proposal})}
    )

    code, output = _json(["senders", action, "snd_1", *_AGENT], capsys)
    assert (code, output["ok"]) == (status, True)
    assert output["result"] == {"proposal": proposal}
    assert _sent(fake) == ("POST", None)

    code, out = _text(["senders", action, "snd_1", *_AGENT], capsys)
    assert code == status
    assert f"ben@example.com: {state} by ada" in out
    assert out.startswith("It was decided before") is (status == 3)


def test_an_id_that_would_name_another_route_is_refused(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _json(["senders", "approve", "../senders", *_AGENT], capsys)

    assert (code, output["error"]["category"], fake.requests) == (2, "invalid_input", [])


def test_sending_shows_the_count_the_cap_and_the_pause(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = _usage(
        daily_cap=50,
        daily_cap_set=200,
        daily_cap_ceiling=50,
        paused="bounces",
        paused_at=_AT,
        set_by="user:ada",
        set_at=_AT,
    )
    cloud({("GET", _SENDING): httpx.Response(200, json=answer)})

    code, out = _text(["sending", "show"], capsys)

    assert code == 0
    assert out.splitlines() == [
        "Sent today by all the Organization's Agents: 7 of 50; the count starts again at "
        "2026-12-04T00:00:00+00:00.",
        "Daily cap: 50 (an admin set 200, which the ceiling holds down). At most 50, which only "
        "the install's operator raises.",
        f"Cap last changed: {_AT} by user:ada",
        f"Sending is paused since {_AT}: too many messages bounced.",
    ]


@pytest.mark.parametrize(
    ("flags", "cap"), [(["--daily-cap", "0"], 0), (["--reset-daily-cap"], None)]
)
def test_sending_set_sends_the_cap_or_the_default(
    cloud, capsys: pytest.CaptureFixture[str], flags: list[str], cap: int | None
) -> None:
    fake = cloud({("PUT", _SENDING): httpx.Response(200, json=_usage(daily_cap_set=cap))})

    code, output = _json(["sending", "set", *flags], capsys)

    assert (code, output["operation"]) == (0, "email.sending.set"), output
    assert output["organization"]["id"] == "org_test"
    assert _sent(fake) == ("PUT", {"daily_cap": cap})


def test_a_cap_over_the_ceiling_keeps_clouds_reason(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "This Organization's Agents may send at most 1000 messages a day."
    cloud({("PUT", _SENDING): _refused(409, "daily_cap_over_ceiling", message)})

    code, output = _json(["sending", "set", "--daily-cap", "5000"], capsys)

    assert (code, output["error"]["code"]) == (2, "daily_cap_over_ceiling")
    assert message in output["error"]["message"]


@pytest.mark.parametrize("flags", [[], ["--daily-cap", "-1"], ["--daily-cap", "many"]])
def test_sending_set_needs_a_whole_number_or_the_reset(
    cloud, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    fake = cloud({})

    code, output = _json(["sending", "set", *flags], capsys)

    assert (code, output["error"]["category"], fake.requests) == (2, "invalid_input", [])


@pytest.mark.parametrize(
    ("in_force", "said"),
    [(True, None), (False, "it can't send or read any"), (None, "can't tell just now")],
)
def test_show_says_when_the_release_does_not_declare_email(
    cloud, capsys: pytest.CaptureFixture[str], in_force: bool | None, said: str | None
) -> None:
    answer = httpx.Response(200, json=_address(in_force=in_force))
    cloud({_AGENTS: _LISTED, ("GET", _EMAIL): answer})

    code, out = _text(["show", *_AGENT], capsys)

    assert code == 0
    assert len(out.splitlines()) == (2 if said is None else 3)
    assert said is None or said in out


def _proposal(**changes: object) -> dict[str, Any]:
    return {
        "id": "snd_1",
        "address": "ben@example.com",
        "reason": "Asked for it.",
        "state": "allowed",
        "proposed_at": _AT,
        "at": "2026-12-04T12:00:00+00:00",
        "decided_by": "ada",
        **changes,
    }


def test_senders_show_reads_a_decided_proposal(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    answer = {"proposal": _proposal()}
    path = f"{_EMAIL}/sender-proposals/snd_1"
    cloud({_AGENTS: _LISTED, ("GET", path): httpx.Response(200, json=answer)})

    code, out = _text(["senders", "show", "snd_1", *_AGENT], capsys)
    assert (code, out.splitlines()) == (
        0,
        [
            "ben@example.com: allowed by ada at 2026-12-04T12:00:00+00:00.",
            f"Proposed: {_AT}",
            "Reason: Asked for it.",
        ],
    )
    code, output = _json(["senders", "show", "snd_1", *_AGENT], capsys)
    assert (code, output["operation"], output["result"]) == (0, "email.senders.show", answer)


def test_a_reason_too_long_to_list_is_read_with_the_proposal(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    reason = "Because.\n" + "x" * 500 + "\x1b[2J"
    listed = {**_senders()["proposals"][0], "reason": None, "reason_bytes": 513}
    whole = {"proposal": _proposal(reason=reason, reason_bytes=513, state="pending")}
    cloud(
        {
            _AGENTS: _LISTED,
            ("GET", _SENDERS): httpx.Response(200, json=_senders(proposals=[listed])),
            ("GET", f"{_EMAIL}/sender-proposals/snd_1"): httpx.Response(200, json=whole),
        }
    )

    code, out = _text(["senders", "list", *_AGENT], capsys)
    assert code == 0
    assert "513 bytes, too long to list; read it with `cayu cloud email senders show`" in out
    code, out = _text(["senders", "show", "snd_1", *_AGENT], capsys)
    assert code == 0
    assert out.endswith("Reason: Because.\n" + "x" * 500 + "\\x1b[2J\n")


def test_senders_show_finds_a_waiting_proposal_where_cloud_only_lists_them(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({_AGENTS: _LISTED, ("GET", _SENDERS): httpx.Response(200, json=_senders())})

    code, output = _json(["senders", "show", "snd_1", *_AGENT], capsys)
    assert code == 0
    assert output["result"] == {
        "proposal": _proposal(state="pending", at=_AT, decided_by=None),
    }
    code, out = _text(["senders", "show", "snd_1", *_AGENT], capsys)
    assert (code, out.splitlines()[0]) == (0, "ben@example.com: waiting for an admin.")

    code, output = _json(["senders", "show", "snd_2", *_AGENT], capsys)
    assert (code, output["error"]["code"]) == (2, "sender_proposal_not_found")


@pytest.mark.parametrize(
    ("arguments", "method", "path", "body"),
    [
        (["held", "release", "msg_1"], "POST", "held/msg_1/release", {}),
        (["held", "delete", "msg_1"], "DELETE", "held/msg_1", None),
        (["senders", "approve", "snd_1"], "POST", "sender-proposals/snd_1/approve", None),
        (["senders", "deny", "snd_1"], "POST", "sender-proposals/snd_1/deny", None),
    ],
)
def test_a_decision_says_why_and_who_made_it(
    cloud,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    method: str,
    path: str,
    body: dict[str, object] | None,
) -> None:
    state = "denied" if "deny" in arguments else "allowed"
    answer = {"id": "msg_1", "proposal": _proposal(state=state)}
    fake = cloud({_AGENTS: _LISTED, (method, f"{_EMAIL}/{path}"): httpx.Response(200, json=answer)})

    code, output = _json([*arguments, *_AGENT], capsys)
    assert code == 0, output
    assert _sent(fake) == (method, body)
    assert "X-Cayu-Actor" not in fake.requests[-1].headers

    said = ["--reason", "Known vendor.", "--acting-agent", "helper:run-1"]
    code, output = _json([*arguments, *_AGENT, *said], capsys)
    assert code == 0, output
    assert _sent(fake) == (method, {"reason": "Known vendor."})
    assert fake.requests[-1].headers["X-Cayu-Actor"] == "agent:helper:run-1"


def test_an_edit_of_the_senders_says_who_made_it(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud({_AGENTS: _LISTED, ("POST", _SENDERS): httpx.Response(200, json=_senders())})
    add = ["senders", "add", "ana@example.com", *_AGENT]

    monkeypatch.setenv("CAYU_ACTING_AGENT", "helper")
    code, _ = _json(add, capsys)
    assert (code, fake.requests[-1].headers["X-Cayu-Actor"]) == (0, "agent:helper")

    monkeypatch.setenv("CAYU_ACTING_AGENT", "Not A Name")
    sent = len([request for request in fake.requests if request.method == "POST"])
    code, output = _json(add, capsys)
    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert len([request for request in fake.requests if request.method == "POST"]) == sent


def test_senders_show_says_why_a_proposal_was_decided(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {"proposal": _proposal(decision_reason="Known\x1b[2J vendor.")}
    path = f"{_EMAIL}/sender-proposals/snd_1"
    cloud({_AGENTS: _LISTED, ("GET", path): httpx.Response(200, json=answer)})

    code, out = _text(["senders", "show", "snd_1", *_AGENT], capsys)

    assert (code, out.splitlines()[1]) == (0, "Decided because: Known\\x1b[2J vendor.")


def test_activity_shows_what_happened_and_how_to_go_on(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = {
        "id": "act_1",
        "at": _AT,
        "event": "sent",
        "result": "unknown",
        "message_id": "msg_1",
        "bytes": 900,
        "recipient": None,
        "user_id": None,
    }
    bounce = {**entry, "id": "act_2", "event": "something_new", "bytes": None, "recipient": 1}
    since, until = "2026-12-03T00:00:00+00:00", "2026-12-04T00:00:00+00:00"
    page = {
        "items": [entry, bounce],
        "next_cursor": "next",
        "since": since,
        "until": until,
        "retention_days": 30,
    }
    query = "since=2026-12-03T00%3A00%3A00%2B00%3A00&until=2026-12-04T00%3A00%3A00%2B00%3A00"
    path = f"{_EMAIL}/activity?{query}&limit=2&cursor=first"
    cloud({_AGENTS: _LISTED, ("GET", path): httpx.Response(200, json=page)})
    asked = ["activity", *_AGENT, "--since", since, "--until", "2026-12-04T00:00:00Z"]
    asked += ["--limit", "2", "--cursor", "first"]

    code, out = _text(asked, capsys)
    assert code == 0
    header, first, second, _, count, more = out.splitlines()
    assert header.split() == ["TIME", "EVENT", "RESULT", "MESSAGE", "BYTES", "RECIPIENT", "BY"]
    assert first.split() == [_AT, "sent", "unknown", "msg_1", "900", "-", "-"]
    assert second.split() == [_AT, "something_new", "unknown", "msg_1", "-", "1", "-"]
    assert count == f"2 entries since {since} until {until}."
    assert more == f"More follow: pass --cursor next --since {since} --until {until}."
    code, output = _json(asked, capsys)
    assert (code, output["operation"], output["result"]) == (0, "email.activity", page)


def test_activity_with_nothing_to_show_names_the_window(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    page = {"items": [], "next_cursor": None, "since": _AT, "until": None, "retention_days": 30}
    cloud({_AGENTS: _LISTED, ("GET", f"{_EMAIL}/activity"): httpx.Response(200, json=page)})

    assert _text(["activity", *_AGENT], capsys) == (
        0,
        f"Nothing happened to the Agent's email since {_AT}.\n",
    )
