"""`cayu cloud email held` and `messages` over Cloud's email routes."""

from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_features import cloud as _cloud

from cayu.cli import main
from cayu.cli._cloud_api import CloudApiClient, CloudApiError

cloud = _cloud

_AGENTS = ("GET", "/v1/applications?lifecycle=all")
_LISTED = httpx.Response(200, json={"items": [{"id": "help-desk", "name": "Help desk"}]})
_HELD = "/v1/applications/help-desk/email/held"
_MESSAGES = "/v1/applications/help-desk/email/messages"
_AT = "2026-12-03T12:00:00+00:00"
_AGENT = ["--application", "help-desk"]
_CHECKED = {"dmarc": "none", "spf": "fail", "dkim": "none"}
_ANA = {"address": "ana@example.com", "name": "Ana"}


def _held(**changes: object) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "application_id": "help-desk",
        "application_name": "Help desk",
        "at": _AT,
        "reason": "not_proven",
        "from": _ANA,
        "sender_proven": False,
        "authentication": _CHECKED,
        "bytes": 900,
        **changes,
    }


def _held_whole(**changes: object) -> dict[str, Any]:
    return {
        **_held(),
        "subject": "Invoice\x1b]0;owned\x07",
        "to": [{"address": "help-desk@agents.example.com", "name": None}],
        "cc": [],
        "reply_to": ["ben@example.com"],
        "text": "Hello,\r\nplease pay.\x1b[2J",
        "automatic": False,
        "attachments": [{"filename": "a.pdf", "content_type": "application/pdf", "bytes": 12}],
        **changes,
    }


def _message(**changes: object) -> dict[str, Any]:
    return {
        "id": "msg_2",
        "thread_id": "thr_1",
        "direction": "received",
        "at": _AT,
        "from": _ANA,
        "to": [{"address": "help-desk@agents.example.com", "name": None}],
        "cc": [],
        "subject": "Tuesday",
        "attachments": [
            {"id": "att_1", "filename": "a.pdf", "content_type": "application/pdf", "bytes": 12}
        ],
        "in_reply_to": None,
        "state": "picked_up",
        "picked_up": {"session": {"id": "session-1", "store_id": "store-1"}, "at": _AT},
        "reply_to": [],
        "sender_proven": True,
        "authentication": {"dmarc": "pass", "spf": "pass", "dkim": "pass"},
        "automatic": False,
        "new_text": "Is Tuesday good?",
        **changes,
    }


def _listed(**changes: object) -> dict[str, Any]:
    return {
        "id": "msg_2",
        "thread_id": "thr_1",
        "direction": "sent",
        "at": _AT,
        "state": "sent",
        "picked_up": None,
        "session": {"id": "session-1", "store_id": "store-1"},
        "attachment_count": 1,
        "recipient_count": 2,
        "failed_recipient_count": 1,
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


def _bodies(fake: Any, method: str) -> list[object]:
    return [
        json.loads(request.content) if request.content else None
        for request in fake.requests
        if request.method == method
    ]


def test_held_list_reads_the_organization_or_one_agent_a_page_at_a_time(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    page = {"items": [_held()], "next_cursor": "-next"}
    cloud(
        {
            _AGENTS: _LISTED,
            ("GET", "/v1/organization/held-mail"): httpx.Response(200, json=page),
            ("GET", f"{_HELD}?limit=1&cursor=-next"): httpx.Response(
                200, json={"items": [], "next_cursor": None}
            ),
        }
    )

    code, out = _text(["held", "list"], capsys)
    assert code == 0
    assert 'ana@example.com ("Ana")' in out and "sender not proven" in out
    assert out.endswith("More follow: pass --cursor -next with the same options.\n")
    code, output = _json(["held", "list"], capsys)
    assert (code, output["operation"], output["result"]) == (0, "email.held.list", page)

    code, out = _text(["held", "list", *_AGENT, "--limit", "1", "--cursor", "-next"], capsys)
    assert (code, out) == (0, "No mail is held.\n")


def test_held_show_prints_what_it_says_without_its_control_characters(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({_AGENTS: _LISTED, ("GET", f"{_HELD}/msg_1"): httpx.Response(200, json=_held_whole())})

    code, out = _text(["held", "show", "msg_1", *_AGENT], capsys)

    assert code == 0
    assert "\x1b" not in out and "\x07" not in out and "\r" not in out
    assert "not proven: someone else may have written it" in out
    assert "Checks: DMARC none, SPF fail, DKIM none." in out
    assert "Reply to: ben@example.com" in out
    assert "a.pdf (application/pdf, 12 bytes)" in out
    assert "Hello,\nplease pay.\\x1b[2J" in out
    code, output = _json(["held", "show", "msg_1", *_AGENT], capsys)
    assert (code, output["result"]) == (0, _held_whole())


@pytest.mark.parametrize(
    ("flags", "body"),
    [
        ([], {}),
        (["--add-sender"], {"add_sender": True}),
        (
            ["--add-sender", "--confirm-unproven"],
            {"add_sender": True, "confirm_unproven": True},
        ),
    ],
)
def test_release_sends_what_was_asked_for(
    cloud, capsys: pytest.CaptureFixture[str], flags: list[str], body: dict[str, object]
) -> None:
    released = {"id": "msg_1", "thread_id": "thr_1", "sender_added": "--add-sender" in flags}
    path = f"{_HELD}/msg_1/release"
    fake = cloud({_AGENTS: _LISTED, ("POST", path): httpx.Response(200, json=released)})

    code, output = _json(["held", "release", "msg_1", *_AGENT, *flags], capsys)

    assert (code, output["operation"], output["result"]) == (0, "email.held.release", released)
    assert output["organization"]["id"] == "org_test"
    assert _bodies(fake, "POST") == [body]


def test_an_unproven_sender_is_a_warning_before_it_is_released(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = _refused(409, "sender_not_proven", "Release it with confirm_unproven.")
    fake = cloud({_AGENTS: _LISTED, ("POST", f"{_HELD}/msg_1/release"): refusal})

    release = ["held", "release", "msg_1", *_AGENT, "--organization", "org_test"]
    code, output = _json(release, capsys)

    assert (code, output["error"]["code"]) == (2, "sender_not_proven")
    # The command it suggests reads the message where this one acted.
    assert (
        "`cayu cloud --organization org_test email held show msg_1 --application help-desk`"
        in output["error"]["message"]
    )
    assert "someone else may have written it" in output["error"]["message"]
    assert "--confirm-unproven" in output["error"]["message"]
    # It is never sent again as confirmed on its own.
    assert _bodies(fake, "POST") == [{}]


def test_held_delete_answers_what_it_deleted(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({_AGENTS: _LISTED, ("DELETE", f"{_HELD}/msg_1"): httpx.Response(204)})

    code, output = _json(["held", "delete", "msg_1", *_AGENT], capsys)

    assert (code, output["operation"]) == (0, "email.held.delete")
    assert output["result"] == {"application_id": "help-desk", "id": "msg_1", "deleted": True}


def test_mail_decided_before_keeps_clouds_code(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    refusal = _refused(404, "held_mail_not_found", "This message isn't held here.")
    cloud({_AGENTS: _LISTED, ("DELETE", f"{_HELD}/msg_1"): refusal})

    code, output = _json(["held", "delete", "msg_1", *_AGENT], capsys)

    assert (code, output["error"]["code"]) == (2, "held_mail_not_found")


def test_messages_list_filters_in_the_query(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    page = {"items": [_listed()], "next_cursor": None}
    query = "?direction=sent&state=waiting&thread_id=thr_1&limit=5"
    cloud({_AGENTS: _LISTED, ("GET", f"{_MESSAGES}{query}"): httpx.Response(200, json=page)})
    filters = ["--direction", "sent", "--state", "waiting", "--thread", "thr_1", "--limit", "5"]

    code, out = _text(["messages", "list", *_AGENT, *filters], capsys)

    assert code == 0
    assert "session-1" in out and "2 (1 failed)" in out and "More follow" not in out
    code, output = _json(["messages", "list", *_AGENT, *filters], capsys)
    assert (code, output["operation"], output["result"]) == (0, "email.messages.list", page)


@pytest.mark.parametrize("arguments", [["held", "list"], ["messages", "search"]])
@pytest.mark.parametrize("cursor", ["abc", None])
def test_only_a_missing_cursor_ends_a_list(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str], cursor: str | None
) -> None:
    page = httpx.Response(200, json={"items": [], "next_cursor": cursor})
    cloud({_AGENTS: _LISTED, ("GET", _HELD): page, ("POST", f"{_MESSAGES}/search"): page})

    code, out = _text([*arguments, *_AGENT], capsys)

    assert code == 0
    assert ("More follow: pass --cursor abc" in out) is (cursor is not None)
    assert out.startswith("None on this page." if cursor else "No m")


def test_messages_search_keeps_its_words_out_of_the_address(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    item = _listed(**{"from": _ANA, "to": [_ANA], "cc": [], "subject": "Tue\x1b[31msday"})
    path = f"{_MESSAGES}/search"
    answer = httpx.Response(200, json={"items": [item], "next_cursor": None})
    fake = cloud({_AGENTS: _LISTED, ("POST", path): answer})

    code, out = _text(
        ["messages", "search", "ana@", *_AGENT, "--limit", "5", "--cursor", "abc"], capsys
    )
    assert code == 0
    assert "Tue?[31msday" in out and "ana@example.com" in out
    code, output = _json(["messages", "search", *_AGENT], capsys)
    assert (code, output["operation"]) == (0, "email.messages.search")

    assert _bodies(fake, "POST") == [{"search": "ana@", "limit": 5, "cursor": "abc"}, {}]


@pytest.mark.parametrize(
    ("flags", "query", "said"),
    [
        ([], "", "New text:\n\nIs Tuesday good?"),
        (["--text"], "?include=text", "Whole text:\n\nIs Tuesday good?\n> Monday"),
    ],
)
def test_messages_show_prints_the_new_text_or_all_of_it(
    cloud, capsys: pytest.CaptureFixture[str], flags: list[str], query: str, said: str
) -> None:
    message = _message(**({"text": "Is Tuesday good?\n> Monday"} if flags else {}))
    answer = httpx.Response(200, json={"message": message})
    cloud({_AGENTS: _LISTED, ("GET", f"{_MESSAGES}/msg_2{query}"): answer})

    code, out = _text(["messages", "show", "msg_2", *_AGENT, *flags], capsys)

    assert code == 0
    assert said in out
    assert "State: picked_up, session session-1" in out
    assert "att_1: a.pdf (application/pdf, 12 bytes)" in out
    code, output = _json(["messages", "show", "msg_2", *_AGENT, *flags], capsys)
    assert (code, output["result"]) == (0, {"message": message})


def test_messages_show_says_how_each_recipient_of_a_sent_one_stands(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _message(
        direction="sent",
        state="sent",
        session={"id": "session-1", "store_id": "store-1"},
        recipients=[{"address": "ana@example.com", "state": "bounced", "at": _AT}],
    )
    for name in ("picked_up", "sender_proven", "authentication", "reply_to", "automatic"):
        del sent[name]
    answer = httpx.Response(200, json={"message": sent})
    cloud({_AGENTS: _LISTED, ("GET", f"{_MESSAGES}/msg_2"): answer})

    code, out = _text(["messages", "show", "msg_2", *_AGENT], capsys)

    assert code == 0
    assert f"ana@example.com: bounced at {_AT}" in out
    assert "session session-1" in out and "Sender proven" not in out


def test_save_writes_the_part_and_replaces_only_with_force(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    fake = cloud(
        {
            _AGENTS: _LISTED,
            ("GET", f"{_MESSAGES}/msg_2/content/html"): lambda _: httpx.Response(
                200, content=b"<p>"
            ),
            ("GET", f"{_MESSAGES}/msg_2/content/att_1"): lambda _: httpx.Response(
                200, content=b"%P"
            ),
        }
    )

    code, output = _json(["messages", "save", "msg_2", "html", *_AGENT], capsys)
    assert (code, output["operation"]) == (0, "email.messages.save"), output
    assert output["result"]["output"] == "msg_2-html.html"
    assert (output["result"]["bytes"], output["result"]["part"]) == (3, "html")
    assert (tmp_path / "msg_2-html.html").read_bytes() == b"<p>"

    save = ["messages", "save", "msg_2", "att_1", *_AGENT, "--output", "msg_2-html.html"]
    sent = len(fake.requests)
    code, output = _json(save, capsys)
    assert (code, output["error"]["category"]) == (2, "output_exists")
    assert all("content" not in request.url.path for request in fake.requests[sent:])
    code, output = _json([*save, "--force"], capsys)
    assert code == 0, output
    assert (tmp_path / "msg_2-html.html").read_bytes() == b"%P"
    assert [path.name for path in tmp_path.glob(".cayu-mail-*")] == []


@pytest.mark.parametrize("length", ["10", None])
def test_a_part_that_ends_short_is_never_written(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    length: str | None,
) -> None:
    def short(_: httpx.Request) -> httpx.Response:
        headers = {} if length is None else {"Content-Length": length}
        return httpx.Response(200, headers=headers, stream=httpx.ByteStream(b"abc"))

    cloud({_AGENTS: _LISTED, ("GET", f"{_MESSAGES}/msg_2/content/text"): short})
    target = tmp_path / "mail.txt"

    code, output = _json(
        ["messages", "save", "msg_2", "text", *_AGENT, "--output", str(target)], capsys
    )

    assert (code, output["error"]["category"]) == (2, "api_response_incomplete")
    assert list(tmp_path.glob("**/*mail*")) == []


@pytest.mark.parametrize("sent", [b"whole", b"who"])
def test_a_download_of_any_size_must_be_whole_over_a_real_connection(sent: bytes) -> None:
    seen: list[str | None] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(self.headers.get("Accept-Encoding"))
            self.send_response(200)
            self.send_header("Content-Length", "5")
            self.end_headers()
            self.wfile.write(sent)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = CloudApiClient(api_url=f"http://127.0.0.1:{server.server_port}", api_key="key")
        kept = io.BytesIO()
        if sent == b"whole":
            assert client.download("/part", kept, max_bytes=None).size == 5
            assert kept.getvalue() == b"whole"
        else:
            with pytest.raises(CloudApiError) as raised:
                client.download("/part", kept, max_bytes=None)
            assert raised.value.transport_error == "connection_closed"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    assert seen == ["identity"]


@pytest.mark.parametrize("command", ["show", "delete"])
def test_a_message_that_is_not_there_keeps_clouds_code(
    cloud, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    refusal = _refused(404, "mail_message_not_found", "The Agent has no such message.")
    path = f"{_MESSAGES}/msg_2"
    cloud({_AGENTS: _LISTED, ("GET", path): refusal, ("DELETE", path): refusal})

    code, output = _json(["messages", command, "msg_2", *_AGENT], capsys)

    assert (code, output["error"]["code"]) == (2, "mail_message_not_found")


def test_save_from_a_cloud_without_agent_email_says_so(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cloud({_AGENTS: _LISTED})
    target = str(tmp_path / "mail.txt")

    code, output = _json(["messages", "save", "msg_2", "text", *_AGENT, "-o", target], capsys)

    assert (code, output["error"]["category"]) == (2, "agent_email_unsupported")


def test_delete_says_when_the_message_is_being_sent(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "It can be deleted 25 seconds after it was sent, or as soon as it is `sent`."
    refusal = _refused(409, "mail_message_sending", message)
    cloud({_AGENTS: _LISTED, ("DELETE", f"{_MESSAGES}/msg_2"): refusal})

    code, output = _json(["messages", "delete", "msg_2", *_AGENT], capsys)

    assert (code, output["error"]["code"]) == (2, "mail_message_sending")
    assert message in output["error"]["message"]


@pytest.mark.parametrize(("sending", "status"), [(0, 0), (2, 3)])
def test_delete_all_with_yes_deletes_and_says_what_was_left(
    cloud, capsys: pytest.CaptureFixture[str], sending: int, status: int
) -> None:
    answer = httpx.Response(200, json={"deleted": 4, "sending": sending})
    cloud({_AGENTS: _LISTED, ("DELETE", f"{_MESSAGES}?all=true"): answer})

    code, output = _json(["messages", "delete-all", *_AGENT, "--yes"], capsys)
    assert (code, output["operation"]) == (status, "email.messages.delete_all")
    assert output["result"] == {"application_id": "help-desk", "deleted": 4, "sending": sending}
    code, out = _text(["messages", "delete-all", *_AGENT, "--yes"], capsys)
    assert code == status
    assert ("being sent: 2" in out) is (sending == 2)


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize(
    ("typed", "status", "category"),
    [
        (_Terminal("help-desk\n"), 0, None),
        (_Terminal("yes\n"), 2, "confirmation_refused"),
        (io.StringIO("help-desk\n"), 2, "confirmation_required"),
    ],
)
def test_delete_all_asks_for_the_agents_id(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    typed: io.StringIO,
    status: int,
    category: str | None,
) -> None:
    answer = httpx.Response(200, json={"deleted": 4, "sending": 0})
    fake = cloud({_AGENTS: _LISTED, ("DELETE", f"{_MESSAGES}?all=true"): answer})
    monkeypatch.setattr("sys.stdin", typed)

    code, output = _json(["messages", "delete-all", *_AGENT], capsys)

    assert (code, output.get("error", {}).get("category")) == (status, category)
    assert len(_bodies(fake, "DELETE")) == (1 if status == 0 else 0)


@pytest.mark.parametrize(
    ("reason", "said"),
    [
        ("not_on_list", "not on the senders list"),
        ("not_scanned", "not checked for spam and viruses"),
        ("something_new", "something_new"),
    ],
)
def test_why_mail_was_held_is_said_or_shown_as_it_comes(
    cloud, capsys: pytest.CaptureFixture[str], reason: str, said: str
) -> None:
    released = {"id": "msg_1", "thread_id": "thr_1", "reason": reason, "sender_added": False}
    held = _held_whole(reason=reason, sender_proven=True)
    fake = cloud(
        {
            _AGENTS: _LISTED,
            ("GET", f"{_HELD}/msg_1"): httpx.Response(200, json=held),
            ("POST", f"{_HELD}/msg_1/release"): httpx.Response(200, json=released),
        }
    )

    code, out = _text(["held", "show", "msg_1", *_AGENT], capsys)
    assert code == 0 and f": {said}." in out and "not proven" not in out
    code, out = _text(["held", "release", "msg_1", *_AGENT], capsys)
    assert code == 0 and f"It was held because: {said}." in out
    assert _bodies(fake, "POST") == [{}]
