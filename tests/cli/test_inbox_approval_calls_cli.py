"""``cayu inbox show`` names every call one approval settles."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from tests.server.test_inbox_approval_calls import (
    TAINT_REASON,
    ByName,
    calls_app,
    pause,
    reading_waits,
)

from cayu.cli import inbox as inbox_cli
from cayu.cli import main
from cayu.cli._inbox_client import LocalInbox
from cayu.sessions import _pending_approval_reader
from cayu.storage import SQLiteSessionStore
from cayu.tools import ToolPolicyRequest, ToolPolicyResult


@pytest.fixture
def shown(monkeypatch, tmp_path, capsys):
    """What ``show`` prints for the one item of a step that calls the names given."""

    path = tmp_path / "sessions.sqlite"

    def show(*names: str, **options) -> str:
        async def paused() -> None:
            store = SQLiteSessionStore(path)
            app = calls_app(names, [], **options, session_store=store)
            await pause(app)
            await app.aclose()
            await store.close()

        asyncio.run(paused())
        monkeypatch.setattr(
            inbox_cli,
            "resolve_project",
            lambda target, **_kwargs: SimpleNamespace(
                root=tmp_path, target=target or "app:build", service_target=None
            ),
        )
        monkeypatch.setattr(inbox_cli, "project_context", lambda _root: nullcontext())
        monkeypatch.setattr(
            inbox_cli,
            "build_project_app",
            lambda target, **_kwargs: calls_app(
                names, [], **options, session_store=SQLiteSessionStore(path)
            ),
        )
        assert main(["inbox", "list", "--json"]) == 0
        [item] = json.loads(capsys.readouterr().out)["items"]
        assert main(["inbox", "show", item["id"]]) == 0
        return capsys.readouterr().out

    return show


def _decides(out: str) -> list[str]:
    """The lines under ``decides``, without the column they stand in."""

    lines = out.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("decides"))
    column = len(lines[start]) - len(lines[start].removeprefix("decides").lstrip())
    listed = []
    for line in lines[start + 1 :]:
        if line[:column].strip():
            break
        listed.append(line[column:])
    return listed


def test_a_call_that_plans_runs_lists_them_even_when_it_is_the_only_one(shown) -> None:
    lines = _decides(shown("ask_send", planning=True))
    assert [line.strip() for line in lines] == [
        "1. ask_send: runs if approved",
        "| It runs run_in_copy in copy: Runs a command.",
        "runs run_in_copy in copy",
        "| Runs a command.",
    ]


class _Quoting(ByName):
    """Asks with a reason that quotes what the model wrote."""

    def __init__(self, quoted: str) -> None:
        self.quoted = quoted

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        result = await super().authorize(request)
        return result.model_copy(update={"reason": self.quoted})


_FORGED = "2. refuse_delete: runs if approved"
_CONTROLS = ("\r", "\x85", "\u2028", "\u202e", "\x1b")


@pytest.mark.parametrize("terminal", [True, False], ids=["terminal", "piped"])
@pytest.mark.parametrize(
    "quoted",
    [
        f"Sending to x\n{_FORGED}",
        *(f"Sending to x{control}{_FORGED}" for control in _CONTROLS),
        # Long enough that a terminal would start the rest at its left edge.
        "x" * 80 + _FORGED + " " * 80 + _FORGED + "\u00a0" * 200 + _FORGED,
    ],
    ids=["newline", "return", "next-line", "separator", "bidi", "escape", "long"],
)
def test_a_reason_cannot_pass_for_a_call_or_a_row(shown, monkeypatch, quoted, terminal) -> None:
    monkeypatch.setenv("COLUMNS", "120")
    monkeypatch.setattr(inbox_cli.sys.stdout, "isatty", lambda: terminal, raising=False)
    out = shown("ask_send", "allow_read", policy=_Quoting(quoted))
    if terminal:
        written = [line for line in out.splitlines() if "| " in line or line.startswith("detail")]
        assert max(map(len, written)) <= 120
    # Two calls, whatever a reason says; every other line there is marked as a reason's.
    calls = [line for line in _decides(out) if not line.startswith("   | ")]
    assert calls == ["1. ask_send: runs if approved", "2. allow_read: runs if approved"]
    # The item's own detail quotes it too, and can't start a line of its own either.
    assert not any(line.lstrip().startswith(_FORGED) for line in out.splitlines())
    assert not any(control in out for control in _CONTROLS)


def test_show_lists_every_call_and_what_approving_does(shown) -> None:
    out = shown("ask_send", "ask_publish", "refuse_delete")
    assert "3 calls with one decision" in out
    assert _decides(out) == [
        "1. ask_send: runs if approved",
        "   | ask_send needs a person.",
        "2. ask_publish: runs if approved",
        "   | ask_publish needs a person.",
        "3. refuse_delete: denied by the policy, doesn't run",
        "   | Not on this desk.",
    ]


def test_show_says_why_a_call_after_a_waiting_read_waits_too(shown) -> None:
    out = shown("ask_send", "allow_read", policy=reading_waits())
    assert "2 calls with one decision" in out
    assert _decides(out) == [
        "1. ask_send: runs if approved",
        "   | A person decides.",
        "2. allow_read: runs if approved",
        f"   | {TAINT_REASON}",
    ]


def test_show_does_not_repeat_a_name_the_model_made_up(shown) -> None:
    out = shown("ask_send", "made_up_by_the_model")
    assert "2. an unnamed call: can't run, since nothing allows it" in out
    assert "made_up_by_the_model" not in out


def test_show_says_when_the_other_calls_are_not_known(shown, monkeypatch) -> None:
    monkeypatch.setattr(_pending_approval_reader, "approval_calls", lambda _pending: None)
    out = shown("ask_send")
    assert "which other calls this decides isn't known" in out


def test_show_adds_nothing_for_a_single_call(shown) -> None:
    assert "decides" not in shown("ask_send")


def test_list_marks_an_approval_that_decides_several_calls(shown, capsys) -> None:
    shown("ask_send", "allow_read")
    assert main(["inbox", "list"]) == 0
    assert "1 of 2 calls: ask_send [external]:" in capsys.readouterr().out


_ONE = [{"tool_name": "send", "on_grant": "eligible", "reason": None}]
_THREE = [*_ONE, *({"tool_name": f"other_{n}", "on_grant": "denied"} for n in (2, 3))]
_UNREAD, _KNOWN_ONE, _KNOWN_THREE = (
    {"status": status, "text": "Dear all, " * 20 if calls else None, "calls": calls}
    for status, calls in (("unavailable", 0), ("permitted", 1), ("permitted", 3))
)
_ABSENT = object()


@pytest.mark.parametrize(
    ("calls", "review", "count"),
    [
        # One call only where a source says so and none disagrees.
        (_ONE, None, 1),
        (_ONE, _UNREAD, 1),
        (_ONE, _KNOWN_ONE, 1),
        (_ONE, _KNOWN_THREE, 0),
        (_THREE, None, 3),
        (_THREE, _UNREAD, 3),
        (_THREE, _KNOWN_THREE, 3),
        (_THREE, _KNOWN_ONE, 0),
        *(
            (unlisted, review, count)
            # No context at all, a context without the list, a null list and an empty one.
            for unlisted in (_ABSENT, "no list", None, [])
            for review, count in (
                (None, 0),
                (_UNREAD, 0),
                (_KNOWN_ONE, 1),
                (_KNOWN_THREE, 3),
            )
        ),
    ],
)
def test_one_call_is_said_only_when_a_source_says_so(calls, review, count) -> None:
    approval = {"tool_effect": "external", "matched_taint_labels": ["untrusted_web"] * 9}
    if calls != "no list":
        approval["calls"] = calls
    item = {
        "kind": "approval",
        "tool_name": "send",
        "approval": None if calls is _ABSENT else approval,
        "review": review,
    }
    # The list's row: said once, before the labels or a review line that can fill the cell.
    start = {0: "1 of ? calls: ", 1: "", 3: "1 of 3 calls: "}[count]
    row = inbox_cli._summary(item)
    assert row.startswith(f"{start}send") and row.count(" calls: ") == (count != 1)
    unnamed = {**item, "tool_name": None, "title": "Tool approval required"}
    assert inbox_cli._summary(unnamed) == f"{start}Tool approval required"
    # `show` and the answer to a decision read the whole review, which names what it counts.
    named = review and {**review, "calls": _THREE[: review["calls"]]}
    shown = inbox_cli._decided_calls({**item, "review": None}, named)
    settled = inbox_cli._settled_calls({**item, "review": None}, named)
    if count == 1:
        assert shown is None and settled is None
    elif count == 0:
        assert "isn't known" in shown and "isn't known" in settled
    else:
        assert shown.startswith("3 calls with one decision")
        assert settled.startswith("This settled 3 calls:\n1. send: ")
        assert "3. other_3: denied by the policy" in shown and "3. other_3: " in settled


def test_an_outcome_this_cli_does_not_know_cannot_add_a_line() -> None:
    call = {"tool_name": "send", "on_grant": "later\n2. other\x1b[2K"}
    assert inbox_cli._decided_calls({"approval": {"calls": [call]}}) == (
        "1 call\n1. send: later 2. other [2K"
    )


def test_a_single_call_that_cannot_run_says_so() -> None:
    call = {"tool_name": None, "on_grant": "withheld", "reason": None}
    assert inbox_cli._decided_calls({"approval": {"calls": [call]}}) == (
        "1 call\n1. an unnamed call: can't run, since nothing allows it"
    )


def test_calls_only_a_review_lists_are_given_as_the_inbox_gives_them() -> None:
    review = {
        "calls": [
            {"tool_call_id": "call-1", "tool_name": "send", "on_grant": "eligible"},
            {"tool_call_id": "call-2", "tool_name": "made_up", "on_grant": "withheld"},
        ]
    }
    item = {"kind": "approval", "tool_name": "send", "approval": None}
    assert inbox_cli._known_calls(item, review) == (
        [
            {"tool_name": "send", "on_grant": "eligible", "reason": None},
            {"tool_name": None, "on_grant": "withheld", "reason": None},
        ],
        2,
    )
    for said in (
        inbox_cli._decided_calls(item, review),
        inbox_cli._settled_calls(item, review),
    ):
        assert "2. an unnamed call: can't run" in said
        assert "made_up" not in said and "call-" not in said


@pytest.mark.parametrize("listed", [True, False], ids=["the-item-lists-them", "only-the-review"])
def test_no_output_has_more_of_a_review_than_its_own_fields(
    shown, monkeypatch, capsys, listed
) -> None:
    review = {
        "status": "permitted",
        "guidance": "Review all calls before deciding.",
        "kind": "tool_approval",
        "extra": "unknown-field",
        "calls": [
            {"tool_call_id": "raw-1", "tool_name": "ask_send", "on_grant": "eligible"},
            {
                "tool_call_id": "raw-2",
                "tool_name": "made_up",
                "on_grant": "withheld",
                "extra": "unknown-field",
            },
        ],
        "fields": [{"label": "To", "text": "Ada", "extra": "unknown-field"}],
        "long_fields": [
            {"key": "body", "label": "Body", "characters": 9, "extra": "unknown-field"}
        ],
        "summary": {"label": "To", "text": "Ada", "extra": "unknown-field"},
        "reference": {"token": "opaque-reference"},
    }
    whole = {"status": "permitted", "key": "body", "text": "Dear Ada.", "extra": "unknown-field"}

    async def read(*_args, **_kwargs):
        return review

    async def read_whole(*_args, **_kwargs):
        return whole

    if not listed:
        monkeypatch.setattr(_pending_approval_reader, "approval_calls", lambda _pending: None)
    shown("ask_send", "made_up")
    assert main(["inbox", "list", "--json"]) == 0
    [item] = json.loads(capsys.readouterr().out)["items"]
    monkeypatch.setattr(inbox_cli, "_has_review", lambda _item, _inbox: True)
    monkeypatch.setattr(LocalInbox, "review", read)
    monkeypatch.setattr(LocalInbox, "long_field", read_whole)
    settle = LocalInbox.settle

    async def settled(self, item_id, body):
        # This application has no review policy, so it takes no reference.
        assert body.pop("review_reference") == review["reference"]
        return await settle(self, item_id, body)

    monkeypatch.setattr(LocalInbox, "settle", settled)
    outputs = []
    for command in (["show", "--full"], ["show", "--full", "--json"], ["deny", "--json"]):
        assert main(["inbox", command[0], item["id"], *command[1:]]) == 0
        outputs.append(capsys.readouterr().out)
    for out in outputs:
        for private in ("unknown-field", "made_up", "opaque-reference"):
            assert private not in out
    text, printed, receipt = outputs[0], json.loads(outputs[1]), json.loads(outputs[2])
    assert "To: Ada" in text and "Dear Ada." in text and "an unnamed call" in text
    calls = [
        {"tool_name": "ask_send", "on_grant": "eligible", "reason": None},
        {"tool_name": None, "on_grant": "withheld", "reason": None},
    ]
    assert receipt["calls"] == calls
    assert "raw-" not in outputs[0] + outputs[2]
    # The review's own JSON keeps the shape it had: an id, and a name that is always text.
    assert printed["review"]["calls"] == [
        {"tool_call_id": "raw-1", "tool_name": "ask_send", "on_grant": "eligible"},
        {"tool_call_id": "raw-2", "tool_name": "an unnamed call", "on_grant": "withheld"},
    ]


@pytest.mark.parametrize(
    ("decision", "expected"),
    [("approve", "approved"), ("deny", "denied, doesn't run")],
)
def test_a_decision_says_every_call_it_settled(shown, capsys, decision, expected) -> None:
    shown("ask_send", "refuse_delete")
    assert main(["inbox", "list", "--json"]) == 0
    [item] = json.loads(capsys.readouterr().out)["items"]
    assert main(["inbox", decision, item["id"], "--reason", "Read both."]) == 0
    out = capsys.readouterr().out
    assert f"This settled 2 calls:\n1. ask_send: {expected}\n" in out
    assert "\n2. refuse_delete: denied by the policy, doesn't run\n" in out
    assert "runs if approved" not in out


def test_a_decision_says_when_the_calls_it_settled_are_not_known(
    shown, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(_pending_approval_reader, "approval_calls", lambda _pending: None)
    shown("ask_send", "allow_read")
    assert main(["inbox", "list", "--json"]) == 0
    [item] = json.loads(capsys.readouterr().out)["items"]
    assert main(["inbox", "approve", item["id"], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["calls"] is None


def test_a_question_names_the_calls_that_go_on_with_the_answer(shown, capsys) -> None:
    out = shown("ask_user", "allow_read", "refuse_delete")
    assert "3 calls with one answer" in out
    calls = [
        "1. ask_user: goes on when answered",
        "2. allow_read: goes on when answered",
        "3. refuse_delete: denied by the policy, doesn't run",
    ]
    assert _decides(out) == calls
    assert main(["inbox", "list"]) == 0
    assert "1 of 3 calls: Which city?" in capsys.readouterr().out
    assert main(["inbox", "list", "--json"]) == 0
    [item] = json.loads(capsys.readouterr().out)["items"]
    assert main(["inbox", "answer", item["id"], "Oslo"]) == 0
    settled_out = capsys.readouterr().out
    assert (
        "This settled 3 calls:\n"
        "1. ask_user: answered\n"
        "2. allow_read: answered\n"
        "3. refuse_delete: denied by the policy, doesn't run"
    ) in settled_out
    assert "goes on when answered" not in settled_out


def test_a_question_alone_in_its_step_says_nothing_more(shown, capsys) -> None:
    assert "decides" not in shown("ask_user")
    assert main(["inbox", "list"]) == 0
    assert "calls" not in capsys.readouterr().out


def test_a_question_says_when_its_calls_are_not_known(shown, monkeypatch, capsys) -> None:
    monkeypatch.setattr(_pending_approval_reader, "question_calls", lambda _pending: None)
    assert "which other calls go on isn't known; answering may run some" in shown("ask_user")
    assert main(["inbox", "list"]) == 0
    assert "1 of ? calls: Which city?" in capsys.readouterr().out
