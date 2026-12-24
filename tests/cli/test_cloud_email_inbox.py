"""An Agent's mail in `cayu cloud inbox` and `cayu cloud service status`."""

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
_BASE = "/v1/applications/help-desk"
_EMAIL = f"{_BASE}/email"
_AT = "2026-12-03T12:00:00+00:00"
_AGENT = ["--application", "help-desk"]


def _refused(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message}})


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", *arguments])
    return code, json.loads(capsys.readouterr().out)


def _writes(fake: Any) -> list[tuple[str, str, object]]:
    return [
        (
            request.method,
            request.url.raw_path.decode(),
            json.loads(request.content) if request.content else None,
        )
        for request in fake.requests
        if request.method != "GET"
    ]


def test_list_keeps_what_cloud_says_of_waiting_mail(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = {
        "items": [
            {
                "source": "cloud",
                "kind": "held_mail",
                "item_id": "msg_1",
                "application_id": "help-desk",
                "mail": {
                    "from": {"address": "ana@example.com"},
                    "sender_proven": False,
                    "reason": "not_proven",
                },
            },
            {
                "source": "cloud",
                "kind": "mail_sender",
                "item_id": "snd_1",
                "application_id": "help-desk",
                "mail": {"address": "ben@example.com"},
            },
        ]
    }
    cloud({("GET", "/v1/inbox/rows"): httpx.Response(200, json=rows)})

    assert _run(["inbox", "list"], capsys) == (
        0,
        {"ok": True, "operation": "inbox.list", "result": rows},
    )


@pytest.mark.parametrize(
    ("flags", "body"),
    [
        ([], {}),
        (
            ["--confirm-unproven", "--add-sender"],
            {"confirm_unproven": True, "add_sender": True},
        ),
    ],
)
def test_approving_held_mail_releases_it(
    cloud, capsys: pytest.CaptureFixture[str], flags: list[str], body: dict[str, object]
) -> None:
    released = {"id": "msg_1", "thread_id": "thr_1", "sender_added": bool(flags)}
    path = f"{_EMAIL}/held/msg_1/release"
    fake = cloud({_AGENTS: _LISTED, ("POST", path): httpx.Response(200, json=released)})

    code, output = _run(["inbox", "approve", "msg_1", *_AGENT, *flags], capsys)

    assert (code, output["operation"], output["kind"]) == (0, "inbox.approve", "held_mail")
    assert output["result"] == released
    assert output["organization"]["id"] == "org_test"
    assert "idempotency_key" not in output
    assert _writes(fake) == [("POST", path, body)]


def test_a_shortened_confirmation_approves_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(["inbox", "approve", "msg_1", *_AGENT, "--confirm"], capsys)

    assert (code, output["error"]["category"], fake.requests) == (2, "invalid_input", [])


def test_approving_mail_nothing_proves_warns_first(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = _refused(409, "sender_not_proven", "Not proven.")
    cloud({_AGENTS: _LISTED, ("POST", f"{_EMAIL}/held/msg_1/release"): refusal})

    code, output = _run(["inbox", "approve", "msg_1", *_AGENT], capsys)

    assert (code, output["error"]["code"]) == (2, "sender_not_proven")
    assert "--confirm-unproven" in output["error"]["message"]


def test_denying_held_mail_deletes_it(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    path = f"{_EMAIL}/held/msg_1"
    fake = cloud({_AGENTS: _LISTED, ("DELETE", path): httpx.Response(204)})

    code, output = _run(["inbox", "deny", "msg_1", *_AGENT], capsys)

    assert (code, output["kind"], output["result"]["deleted"]) == (0, "held_mail", True)
    assert _writes(fake) == [("DELETE", path, None)]


@pytest.mark.parametrize(
    ("action", "state", "status"),
    [("approve", "allowed", 0), ("deny", "denied", 0), ("deny", "allowed", 3)],
)
def test_a_proposed_sender_is_decided_by_the_email_routes(
    cloud, capsys: pytest.CaptureFixture[str], action: str, state: str, status: int
) -> None:
    proposal = {"id": "snd_1", "address": "ben@example.com", "state": state}
    path = f"{_EMAIL}/sender-proposals/snd_1/{action}"
    answer = httpx.Response(200, json={"proposal": proposal})
    fake = cloud({_AGENTS: _LISTED, ("POST", path): answer})

    code, output = _run(["inbox", action, "snd_1", *_AGENT], capsys)

    assert (code, output["kind"]) == (status, "mail_sender")
    assert output["result"] == {"proposal": proposal}
    assert _writes(fake) == [("POST", path, None)]


@pytest.mark.parametrize(
    ("action", "item_id", "method", "path"),
    [
        ("approve", "msg_1", "POST", "held/msg_1/release"),
        ("deny", "msg_1", "DELETE", "held/msg_1"),
        ("approve", "snd_1", "POST", "sender-proposals/snd_1/approve"),
        ("deny", "snd_1", "POST", "sender-proposals/snd_1/deny"),
    ],
)
def test_a_decision_on_mail_says_why_and_who_made_it(
    cloud,
    capsys: pytest.CaptureFixture[str],
    action: str,
    item_id: str,
    method: str,
    path: str,
) -> None:
    state = "allowed" if action == "approve" else "denied"
    answer = httpx.Response(200, json={"id": item_id, "proposal": {"state": state}})
    fake = cloud({_AGENTS: _LISTED, (method, f"{_EMAIL}/{path}"): answer})
    said = ["--reason", "Checked it.", "--acting-agent", "helper"]

    code, output = _run(["inbox", action, item_id, *_AGENT, *said], capsys)

    assert code == 0, output
    assert _writes(fake) == [(method, f"{_EMAIL}/{path}", {"reason": "Checked it."})]
    assert fake.requests[-1].headers["X-Cayu-Actor"] == "agent:helper"


def test_show_reads_mail_that_waits_and_a_decided_proposal(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    held = {"id": "msg_1", "subject": "Hello", "text": "Hi."}
    waiting = {"id": "snd_1", "address": "ben@example.com", "state": "pending"}
    decided = {"id": "snd_2", "address": "cam@example.com", "state": "denied"}
    cloud(
        {
            _AGENTS: _LISTED,
            ("GET", f"{_EMAIL}/held/msg_1"): httpx.Response(200, json=held),
            ("GET", f"{_EMAIL}/sender-proposals/snd_1"): httpx.Response(
                200, json={"proposal": waiting}
            ),
            ("GET", f"{_EMAIL}/sender-proposals/snd_2"): httpx.Response(
                200, json={"proposal": decided}
            ),
        }
    )

    for item_id, kind, status, item in (
        ("msg_1", "held_mail", "pending", held),
        ("snd_1", "mail_sender", "pending", waiting),
        ("snd_2", "mail_sender", "settled", decided),
    ):
        code, output = _run(["inbox", "show", item_id, *_AGENT], capsys)
        assert (code, output["operation"], output["kind"]) == (0, "inbox.show", kind)
        assert output["result"] == {"id": item_id, "status": status, "item": item}


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        (["approve", "msg_1", "--idempotency-key", "once"], "--idempotency-key"),
        (["deny", "msg_1", "--idempotency-key", ""], "--idempotency-key"),
        (["deny", "snd_1", "--idempotency-key", "once"], "--idempotency-key"),
        (["approve", "snd_1", "--add-sender"], "--add-sender"),
        (["approve", "inbox_1", "--confirm-unproven"], "--confirm-unproven"),
        (["keep", "msg_1"], "inbox deny"),
    ],
)
def test_what_a_decision_cannot_carry_is_refused_unsent(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str], said: str
) -> None:
    fake = cloud({_AGENTS: _LISTED})

    code, output = _run(["inbox", *arguments, *_AGENT], capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input"), output
    assert said in output["error"]["message"]
    assert _writes(fake) == []


def _sending(**changes: object) -> dict[str, Any]:
    return {
        "sent_today": 7,
        "daily_cap": 100,
        "resets_at": "2026-12-04T00:00:00+00:00",
        "paused": None,
        **changes,
    }


def _status(
    cloud, capsys: pytest.CaptureFixture[str], service: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    answer = {"deployment_id": "dep_1", "status": "running", **service}
    cloud({_AGENTS: _LISTED, ("GET", f"{_BASE}/service"): httpx.Response(200, json=answer)})
    code, output = _run(["service", "status", *_AGENT], capsys)
    assert code == 0, output
    return output["result"], output.get("warnings", [])


def test_service_status_says_where_the_agents_email_stands(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    email = {
        "mail": "on",
        "address": "help-desk@agents.example.com",
        "received": {
            "waiting": 2,
            "held": 1,
            "proposed_senders": 0,
            "dropped": {"spam": 3, "dmarc": 1},
            "last_dropped_at": _AT,
        },
        "sending": _sending(paused="complaints", paused_at=_AT),
    }

    result, warnings = _status(cloud, capsys, {"email": email})

    message = result["email"].pop("message")
    assert result["email"] == email
    assert message == (
        "Address: help-desk@agents.example.com. Waiting for the Agent: 2. Held for an admin: 1. "
        f"Proposed senders: 0. Dropped: spam 3, dmarc 1, last at {_AT}. Sent today by all the "
        "Organization's Agents: 7 of 100; the count starts again at 2026-12-04T00:00:00+00:00. "
        f"Sending is paused since {_AT}: too many recipients complained."
    )
    assert warnings == [f"Sending is paused since {_AT}: too many recipients complained."]


def test_service_status_says_when_the_release_does_not_declare_email(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    address = "help-desk@agents.example.com"
    email = {"mail": "on", "address": address, "in_force": False, "sending": None}

    result, warnings = _status(cloud, capsys, {"email": email})

    assert result["email"]["message"] == (
        f"Address: {address}. The Release the Agent runs doesn't declare email: it keeps its "
        "address, and mail to it arrives and waits, but it can't send or read any."
    )
    assert warnings == []


@pytest.mark.parametrize(
    ("mail", "message"),
    [
        ("off", "Mail is off on this Cayu Cloud. This Agent has no email."),
        ("on", "This Agent has no email."),
    ],
)
def test_service_status_says_when_there_is_no_email(
    cloud, capsys: pytest.CaptureFixture[str], mail: str, message: str
) -> None:
    email = {"mail": mail, "address": None, "received": None, "sending": None}

    result, warnings = _status(cloud, capsys, {"email": email})

    assert (result["email"]["message"], warnings) == (message, [])


def test_service_status_warns_of_an_email_cloud_could_not_read(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    result, warnings = _status(cloud, capsys, {"email": None})

    assert result["email"] is None
    assert warnings == [
        "Cayu Cloud couldn't read the Agent's email just now; run the command again."
    ]


def test_service_status_says_nothing_of_email_against_an_older_cloud(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    result, warnings = _status(cloud, capsys, {})

    assert "email" not in result and warnings == []
