"""A person acknowledges exactly the change shown by this command."""

import io
import json
import sys
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import cloud as cloud_cli
from cayu.cli import main
from cayu.cli._cloud_api import CloudLogin

cloud = _cloud
_PATH = "/v1/compound/missions/run/changes/draft"
_APPROVE = ["cloud", "compound", "changes", "approve", "run", "draft", "--acknowledge-unverified"]
_SHOW = ["cloud", "compound", "changes", "show", "run", "draft"]
_FINGERPRINT = "a" * 64


@pytest.fixture
def review():
    return {
        "mission_id": "run",
        "change_id": "draft",
        "state": "pending",
        "stageable": True,
        "stage_refusal": None,
        "unverified_controls": {
            "status": "unverified",
            "fingerprint": _FINGERPRINT,
            "controls": [{"tool_name": "send", "approval_gate": None}],
            "warnings": [
                {
                    "candidate_id": "first",
                    "reason": "opaque_approval",
                    "after_opaque_reason": "human_reviewer",
                }
            ],
            "changes": [
                {
                    "tool": "send",
                    "gate": None,
                    "before": "asks",
                    "after": "allows",
                    "reason": "Changed",
                }
            ],
        },
        "recorded_unverified_controls": {"fingerprint": "b" * 64},
        "diff": {
            "files": [
                {"path": "one\x1b[2J", "status": "modified", "diff": "-old\n+new\x1b[2J\r\u202e"},
                {"path": "two", "status": "added", "diff": "+last file"},
            ],
            "error": None,
            "base_mismatch": [],
        },
    }


def _install(cloud, monkeypatch, review, *, identity="login", reply=None):
    ordinary = {
        "state": "pending",
        "control_review": review.get("unverified_controls"),
        "diff": {"files": None},
    }
    fake = cloud(
        {
            ("GET", "/v1/me"): httpx.Response(200, json={"organization_id": "example"}),
            ("GET", "/v1/me/organizations"): httpx.Response(
                200, json={"items": [{"id": "example", "name": "Example"}]}
            ),
            ("GET", _PATH): httpx.Response(200, json=ordinary),
            ("GET", _PATH + "/review"): httpx.Response(200, json=review),
            ("POST", _PATH + "/approve"): reply
            if reply is not None
            else httpx.Response(200, json={"state": "approved"}),
        }
    )
    client = cloud_cli._cloud_client
    if identity != "key":
        login = CloudLogin(Path("login"), "person", "example") if identity == "login" else None
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_client",
            lambda *a, **kw: replace(
                client(*a, **kw), login=login, portal_session=identity == "portal"
            ),
        )
    return fake


def _terminal(monkeypatch, answer="approve\n", *, stdin=True, stderr=True):
    stream = io.StringIO(answer)
    monkeypatch.setattr(stream, "isatty", lambda: stdin)
    monkeypatch.setattr(sys, "stdin", stream)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: stderr)
    return stream


def _assert_review(text):
    assert "one\\x1b[2J" in text and "| -old\n| +new\\x1b[2J\\x0d\\u202e" in text
    assert not any(c in text for c in ("\x1b", "\r", "\u202e"))
    assert "+last file" in text
    assert "Mandatory review: send" in text and "Before: asks" in text and "After: allows" in text
    assert "We couldn't verify who must review" in text
    assert "Compound cannot prove this change preserved it" in text
    assert "does not approve any action" in text


@pytest.mark.parametrize("identity", ["login", "portal"])
def test_review_then_confirm_then_sign_only_the_live_fingerprint(
    cloud, monkeypatch, capsys, review, identity
):
    fake = _install(cloud, monkeypatch, review, identity=identity)
    stream = _terminal(monkeypatch)

    def consent():
        assert not any(request.method == "POST" for request in fake.requests)
        text = capsys.readouterr().err
        _assert_review(text)
        assert text.index("+last file") < text.index("Type approve")
        assert "accept that mandatory review may change or be bypassed" in text
        return "approve\n"

    monkeypatch.setattr(stream, "readline", consent)
    assert main([*_APPROVE, "--expires-in-seconds", "3600", "--idempotency-key", "decision"]) == 0
    assert [r.url.path for r in fake.requests if r.url.path.startswith(_PATH)] == [
        _PATH + "/review",
        _PATH + "/approve",
    ]
    post = fake.requests[-1]
    assert post.headers["Idempotency-Key"] == "decision"
    assert json.loads(post.content) == {
        "control_approval": _FINGERPRINT,
        "acknowledge_unverified": True,
        "expires_in_seconds": 3600,
    }
    assert json.loads(capsys.readouterr().out)["result"]["state"] == "approved"


def test_show_displays_the_review_without_consent_or_exporting_a_patch(
    cloud, monkeypatch, capsys, review
):
    fake = _install(cloud, monkeypatch, review)
    assert main(_SHOW) == 0
    output = capsys.readouterr()
    _assert_review(output.err)
    assert "not consent" in output.err and "--acknowledge-unverified" in output.err
    assert json.loads(output.out)["result"]["diff"]["files"] is None
    assert all(r.method == "GET" for r in fake.requests)


@pytest.mark.parametrize(
    ("identity", "stdin", "stderr", "category", "guidance"),
    [
        ("key", True, True, "person_required", "A person must sign in"),
        ("login", False, True, "confirmation_required", "terminal or in the portal"),
        ("portal", True, False, "confirmation_required", "terminal or in the portal"),
    ],
)
def test_consent_needs_a_person_and_a_terminal(
    cloud, monkeypatch, capsys, review, identity, stdin, stderr, category, guidance
):
    fake = _install(cloud, monkeypatch, review, identity=identity)
    _terminal(monkeypatch, stdin=stdin, stderr=stderr)
    assert main(_APPROVE) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == category and guidance in error["message"]
    assert not any(r.url.path.startswith(_PATH) for r in fake.requests)


@pytest.mark.parametrize("answer", ["", "\n", "yes\n", "approve", "approve something else\n"])
def test_no_implicit_consent(cloud, monkeypatch, capsys, review, answer):
    fake = _install(cloud, monkeypatch, review)
    _terminal(monkeypatch, answer)
    assert main(_APPROVE) == 2
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "approval_cancelled"
    assert all(r.method == "GET" for r in fake.requests)


@pytest.mark.parametrize(
    "missing",
    [
        "mission_id",
        "change_id",
        "unverified_controls",
        "fingerprint",
        "controls",
        "warnings",
        "diff",
        "file",
        "stageable",
        "state",
    ],
)
def test_never_offer_consent_on_an_incomplete_review(cloud, monkeypatch, capsys, review, missing):
    if missing == "file":
        review["diff"]["files"][-1]["diff"] = None
    elif missing in review:
        del review[missing]
    else:
        del review["unverified_controls"][missing]
    fake = _install(cloud, monkeypatch, review)
    _terminal(monkeypatch)
    assert main(_APPROVE) == 2
    assert "Type approve" not in capsys.readouterr().err
    assert all(r.method == "GET" for r in fake.requests)


@pytest.mark.parametrize(
    ("code", "guidance"),
    [
        ("change_stale", "new mission"),
        ("control_approval_stale", "fresh candidate"),
        ("control_approval_required", "changes show"),
        ("change_diff_binary", "binary"),
        ("full_validation_pending", "Wait for it"),
        ("full_validation_refused", "Reject it"),
        ("unverified_repository_change", "verifiable rules"),
    ],
)
@pytest.mark.parametrize("late", [False, True])
def test_refusals_before_and_after_confirmation(
    cloud, monkeypatch, capsys, review, code, guidance, late
):
    if not late:
        review.update(stageable=False, stage_refusal=code)
    reply = httpx.Response(409, json={"detail": {"code": code, "message": "Start a new mission."}})
    fake = _install(cloud, monkeypatch, review, reply=reply)
    _terminal(monkeypatch)
    assert main([*_APPROVE, "--idempotency-key", "decision"]) == 2
    output = capsys.readouterr()
    error = json.loads(output.out)["error"]
    assert error.get("code", error["category"]) == code and guidance in error["message"]
    assert ("Type approve" in output.err) == late
    assert sum(r.method == "POST" for r in fake.requests) == int(late)
    if late:
        assert error["idempotency_key"] == "decision"


def test_acknowledgement_does_not_accept_a_supplied_fingerprint(capsys):
    assert main([*_APPROVE, "--approve-controls", _FINGERPRINT]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "invalid_input"


def test_show_refuses_to_mix_two_different_reviews(cloud, monkeypatch, capsys, review):
    fake = _install(cloud, monkeypatch, review)
    review["unverified_controls"]["fingerprint"] = "c" * 64
    fake.routes["GET", _PATH + "/review"] = httpx.Response(200, json=review)
    assert main(_SHOW) == 0
    output = capsys.readouterr()
    assert "The review changed" in output.err
    assert "+last file" not in output.err
    assert "--acknowledge-unverified" not in output.err
    assert all(r.method == "GET" for r in fake.requests)


@pytest.mark.parametrize("status", ["added", "deleted", "modified"])
def test_empty_file_is_reviewable_only_when_added_or_deleted(
    cloud, monkeypatch, capsys, review, status
):
    review["diff"]["files"].append({"status": status, "path": "pkg/__init__.py", "diff": ""})
    fake = _install(cloud, monkeypatch, review)
    _terminal(monkeypatch)
    assert main(_SHOW) == 0
    shown = capsys.readouterr()
    if status == "modified":
        assert main(_APPROVE) == 2
        assert "Type approve" not in capsys.readouterr().err
        assert all(r.method == "GET" for r in fake.requests)
    else:
        assert main(_APPROVE) == 0
        for text in (shown.err, capsys.readouterr().err):
            assert f"{status} pkg/__init__.py (empty file)" in text
            assert "+last file" in text


@pytest.mark.parametrize(
    ("code", "guidance"),
    [
        ("change_diff_binary", "binary"),
        ("change_diff_encoding", "UTF-8"),
        ("change_diff_python_encoding", "coding line"),
        ("change_diff_rendered_file_limit", "file is too large"),
        ("change_diff_rendered_change_limit", "change is too large"),
        ("change_diff_too_large", "Split"),
        ("change_base_mismatch", "new mission"),
        ("full_validation_pending", "Wait for it"),
        ("change_rejected", "was rejected"),
        ("change_approved", "recorded decision"),
    ],
)
def test_known_refusal_survives_an_unavailable_diff(
    cloud, monkeypatch, capsys, review, code, guidance
):
    review.update(stageable=False, stage_refusal=code)
    review["diff"]["files"] = None
    fake = _install(cloud, monkeypatch, review)
    _terminal(monkeypatch)
    assert main(_SHOW) == 0
    shown = capsys.readouterr().err
    assert guidance in shown and "Reload the change" not in shown
    assert main(_APPROVE) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == code and guidance in error["message"]
    assert all(r.method == "GET" for r in fake.requests)


def test_interrupt_at_confirmation_cancels_without_a_write(cloud, monkeypatch, capsys, review):
    fake = _install(cloud, monkeypatch, review)
    stream = _terminal(monkeypatch)

    def interrupt():
        raise KeyboardInterrupt

    monkeypatch.setattr(stream, "readline", interrupt)
    assert main(_APPROVE) == 2
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "approval_cancelled"
    assert all(r.method == "GET" for r in fake.requests)


def test_distinguish_escaped_text_from_controls_and_preserve_tab_padding(
    cloud, monkeypatch, capsys, review
):
    review["diff"]["files"][0]["diff"] = "-a\\x09b\n+a\tb\n+→\xa0\xa0\xa0indented"
    _install(cloud, monkeypatch, review)
    _terminal(monkeypatch)
    assert main(_APPROVE) == 0
    text = capsys.readouterr().err
    assert "| -a\\\\x09b\n| +a\\x09b\n| +→\xa0\xa0\xa0indented" in text
