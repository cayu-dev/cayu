"""`cayu inbox` lists an application's notices and acknowledges one."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

import cayu.cli.inbox as inbox_cli
from cayu import CayuApp
from cayu.cli import main
from cayu.cli._inbox_client import InboxClientError, notice_detail
from cayu.notices import NoticeQuestion
from cayu.storage.notices_sqlite import SQLiteNoticeStore

TEXT = "disk full\n" + "".join(f"frame {n}: scan step failed\n" for n in range(400)) + "end"


def _project(monkeypatch, tmp_path, path) -> None:
    monkeypatch.setattr(
        inbox_cli,
        "resolve_project",
        lambda target, **_kwargs: SimpleNamespace(
            root=tmp_path, target="app:build", service_target=None
        ),
    )
    monkeypatch.setattr(inbox_cli, "project_context", lambda _root: nullcontext())
    monkeypatch.setattr(
        inbox_cli,
        "build_project_app",
        lambda _target, **_kwargs: CayuApp(
            enable_logging=False, notice_store=SQLiteNoticeStore(path)
        ),
    )


def test_a_local_notice_is_listed_shown_and_acknowledged(monkeypatch, tmp_path, capsys) -> None:
    path = tmp_path / "notices.sqlite"

    async def raised() -> None:
        store = SQLiteNoticeStore(path)
        await store.raise_notice("scan", "Scans are failing", text=TEXT, severity="error")
        await store.close()

    asyncio.run(raised())
    _project(monkeypatch, tmp_path, path)

    assert main(["inbox", "list", "--kind", "notice", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    [item] = listing["items"]
    assert (item["kind"], item["title"]) == ("notice", "Scans are failing")
    assert listing["counts"] == {"notice": 1}

    assert main(["inbox", "show", item["id"]]) == 0
    shown = capsys.readouterr().out
    assert "severity" in shown and "error" in shown and "acknowledge" in shown
    # `show` prints the whole text, its last line included and marked as the text's own.
    assert "frame 399: scan step failed\n           | end\n" in shown

    assert main(["inbox", "approve", item["id"]]) == 1
    assert "this item is a notice" in capsys.readouterr().err

    assert main(["inbox", "acknowledge", item["id"], "--reason", "Looking into it."]) == 0
    assert capsys.readouterr().out.startswith(f"Acknowledged {item['id']}")
    assert main(["inbox", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == []


def test_an_earlier_notice_is_shown_with_its_text_and_its_end(
    monkeypatch, tmp_path, capsys
) -> None:
    path = tmp_path / "notices.sqlite"

    async def raised() -> None:
        store = SQLiteNoticeStore(path)
        await store.raise_notice("scan", "Scans are failing", text="disk full", severity="error")
        await store.acknowledge_notice("scan", 1, by="ada", reason="Cleaning up.")
        await store.resolve_notice("scan")
        await store.raise_notice("scan", "Scans are failing", text="no network")
        await store.close()

    asyncio.run(raised())
    _project(monkeypatch, tmp_path, path)
    assert main(["inbox", "list", "--kind", "notice", "--json"]) == 0
    [item] = json.loads(capsys.readouterr().out)["items"]
    assert main(["inbox", "show", item["id"], "--json"]) == 0
    previous = json.loads(capsys.readouterr().out)["item"]["previous_id"]
    assert main(["inbox", "show", item["id"]]) == 0
    assert previous in capsys.readouterr().out
    assert main(["inbox", "show", previous]) == 0
    shown = capsys.readouterr().out
    assert "disk full" in shown and "no network" not in shown
    assert "ada" in shown and "Cleaning up." in shown and "settled" in shown


def test_notices_are_listed_by_role_and_sorted_by_a_field(monkeypatch, tmp_path, capsys) -> None:
    path = tmp_path / "notices.sqlite"

    async def raised() -> None:
        store = SQLiteNoticeStore(path)
        for key, amount in (("a", 5), ("b", 40), ("c", 7)):
            await store.raise_notice(
                key, f"Claim {key}", role="analyst", link=f"/claims/{key}", fields={"days": amount}
            )
        await store.raise_notice("d", "Other", role="trader")
        await store.close()

    asyncio.run(raised())
    _project(monkeypatch, tmp_path, path)
    command = ["inbox", "list", "--role", "analyst", "--sort", "days"]
    assert main([*command, "--descending", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert [item["title"] for item in listing["items"]] == ["Claim b", "Claim c", "Claim a"]
    assert main(command) == 0
    assert "[for analyst, days: 5] Claim a" in capsys.readouterr().out
    assert main(["inbox", "show", listing["items"][0]["id"]]) == 0
    shown = capsys.readouterr().out
    # A bare path has no host in a terminal, so it says whose path it is.
    assert "/claims/b (a path on the application's own site)" in shown and "days: 40" in shown
    # A field no notice has sorts nothing, and says so instead of looking sorted.
    assert main(["inbox", "list", "--sort", "dyas", "--json"]) == 0
    unsorted = json.loads(capsys.readouterr().out)
    assert unsorted["complete"] is True and len(unsorted["items"]) == 4
    assert unsorted["notes"] == ["No listed item has the field 'dyas', so nothing was sorted."]
    assert main(["inbox", "list", "--role", " analyst"]) == 1
    assert "role" in capsys.readouterr().err
    assert main([*command, "--limit", "1"]) != 0
    assert "--sort orders the whole listing" in capsys.readouterr().err


def test_a_cloud_that_does_not_pass_roles_on_is_not_read_as_having_none() -> None:
    notice = {"id": "n", "kind": "notice", "notice": {"key": "k", "occurrence": 1}}
    with pytest.raises(InboxClientError) as refused:
        notice_detail(notice, "role")
    assert refused.value.code == "notice_details_unsupported"
    assert notice_detail({"id": "a", "kind": "approval"}, "role") is None


def test_the_inbox_shows_a_question_until_its_deadline(monkeypatch, tmp_path, capsys) -> None:
    path = tmp_path / "notices.sqlite"
    clock = [datetime(2030, 1, 5, tzinfo=UTC)]
    monkeypatch.setattr("cayu.notices._now", lambda: clock[0])
    question = NoticeQuestion(choices=("Yes", "No"), answer_by=clock[0] + timedelta(hours=1))

    async def raised() -> None:
        store = SQLiteNoticeStore(path)
        await store.raise_notice("limit", "Raise the limit?", question=question)
        await store.close()

    asyncio.run(raised())
    _project(monkeypatch, tmp_path, path)

    def listing() -> dict:
        assert main(["inbox", "list", "--kind", "notice", "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    [item] = listing()["items"]
    assert main(["inbox", "acknowledge", item["id"]]) == 1
    assert "answer it with `cayu inbox answer`" in capsys.readouterr().err
    clock[0] = question.answer_by
    after = listing()
    assert after["items"] == [] and not after["counts"].get("notice")
    assert main(["inbox", "show", item["id"], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["item"]["settlement"]["decision"] == "expire"
    assert main(["inbox", "acknowledge", item["id"]]) == 1
    refused = capsys.readouterr().err
    assert "It expired at" in refused and "by someone" not in refused


def test_a_notices_question_is_answered_from_the_command_line(
    monkeypatch, tmp_path, capsys
) -> None:
    path = tmp_path / "notices.sqlite"

    async def raised() -> None:
        store = SQLiteNoticeStore(path)
        question = NoticeQuestion(choices=("Raise it", "Stop"))
        await store.raise_notice("limit", "Raise the limit?", question=question)
        await store.raise_notice("plain", "Look")
        await store.close()

    asyncio.run(raised())
    _project(monkeypatch, tmp_path, path)
    assert main(["inbox", "list", "--kind", "notice", "--json"]) == 0
    limit, plain = (item["id"] for item in json.loads(capsys.readouterr().out)["items"])
    assert main(["inbox", "show", limit]) == 0
    shown = capsys.readouterr().out
    assert "Raise it" in shown and "answer" in shown and "acknowledge" not in shown

    assert main(["inbox", "approve", limit]) == 1
    assert "settles tool approvals; this item is a notice" in capsys.readouterr().err
    assert main(["inbox", "answer", plain, "Yes"]) == 1
    assert "this item is a notice" in capsys.readouterr().err
    assert main(["inbox", "answer", limit, "Maybe"]) == 1
    assert "one of the question's choices" in capsys.readouterr().err
    assert main(["inbox", "answer", limit, "--option", "2"]) == 0
    printed = capsys.readouterr()
    assert printed.out.startswith(f"Answered {limit}") and "Session" not in printed.out
    assert "continues" not in printed.err

    async def recorded():
        store = SQLiteNoticeStore(path)
        notice = await store.get_notice("limit")
        await store.close()
        return notice

    answer = asyncio.run(recorded()).answer
    assert answer.text == "Stop" and answer.by

    # Whoever comes too late, or looks later, reads which answer counts.
    assert main(["inbox", "answer", limit, "--option", "1"]) == 1
    capsys.readouterr()
    assert main(["inbox", "show", limit]) == 0
    assert any(line.split() == ["answer", "Stop"] for line in capsys.readouterr().out.splitlines())


_FAKE = "decided by  ana"
_FAKE_ROW = "approval  desk  session-1  Pay the invoice"


def _written(text: str) -> dict:
    """An answered item whose every written value holds ``text``."""

    fields = [{"name": text, "value": text, "currency": text}]
    calls = [{"tool_name": text, "on_grant": text, "reason": text}] * 2
    return {
        "id": "bm90aWNlOmFuLWl0ZW0taWQ",
        "kind": text,
        "status": "settled",
        "agent_name": text,
        "session_id": text,
        "item": {
            "kind": "approval",
            "title": text,
            "tool_name": text,
            "command_summary": {"programs": [text], "effect_class": text},
            "detail": text,
            "question": text,
            "options": [text, text],
            "created_at": text,
            "decisions": [text],
            "execution_deadline": {"expires_at": text},
            "notice": {
                "severity": text,
                "role": text,
                "agent": text,
                "link": text,
                "answer_by": text,
                "fields": fields,
            },
            "approval": {
                "tool_effect": text,
                "policy": text,
                "matched_taint_labels": [text],
                "taint_sources": [{"tool_name": text, "event_id": text, "taint_labels": [text]}],
                "calls": calls,
            },
        },
        "knowledge_relied_on": {
            "digest": text,
            "complete": False,
            "incomplete_because": [text],
            "revisions": [{"entry_id": text, "revision": text, "flags": [text]}],
        },
        "settlement": {
            "decision": "answer",
            "answer": text,
            # Nobody is on record: the only "decided by" there could be is a forged one.
            "decided_by": None,
            "decided_at": text,
            "reason": text,
            "evidence": {"receipt_id": text, "outcome": text},
        },
    }


@pytest.mark.parametrize("columns", [30, 80])
@pytest.mark.parametrize("terminal", [True, False], ids=["terminal", "piped"])
@pytest.mark.parametrize("blank", [" ", "\u00a0", "\u2800"], ids=["space", "no-break", "braille"])
@pytest.mark.parametrize("how", ["wrapped", "line break", "both"])
def test_no_written_text_can_pass_for_a_row(
    monkeypatch, capsys, how, blank, terminal, columns
) -> None:
    # However far the text before it reaches, one of these copies starts a wrapped line.
    wrapped = "".join(("x" * n) + blank * 40 + _FAKE + blank * 40 for n in range(1, columns, 3))
    text = {"wrapped": wrapped, "line break": f"Yes\n{_FAKE}", "both": f"{wrapped}\n{_FAKE}"}[how]
    monkeypatch.setenv("COLUMNS", str(columns))
    monkeypatch.setattr(inbox_cli.sys.stdout, "isatty", lambda: terminal, raising=False)
    inbox_cli._print_state(_written(text))
    out = capsys.readouterr().out
    rows = {"kind", "title", "answer", "reason", "settled", "options", "taint from", "relies on"}
    assert rows <= {line[:17].strip() for line in out.splitlines()}
    if terminal:
        for line in out.splitlines():
            # Only a word that is longer than the terminal goes past it, alone on its line.
            alone = len(line[18:].removeprefix("| ").split(" ")) == 1
            assert len(line) <= max(columns, 18 + 22 + 5) or alone, line
    for line in _as_a_terminal_shows(out, columns) if terminal else out.splitlines():
        assert not line.strip(" \u00a0\u2800").startswith(_FAKE), line


def _as_a_terminal_shows(out: str, columns: int) -> list[str]:
    # A window narrower than a row's name and 20 columns of text can't be helped.
    columns = max(columns, 18 + 22 + 5)
    return [
        line[start : start + columns]
        for line in out.splitlines()
        for start in range(0, max(1, len(line)), columns)
    ]


@pytest.mark.parametrize("text", ["Yes. " * 30 + _FAKE + " " * 9 + _FAKE, f"Yes\n{_FAKE}"])
def test_a_recorded_answer_cannot_name_who_decided(monkeypatch, tmp_path, capsys, text) -> None:
    path = tmp_path / "notices.sqlite"
    _project(monkeypatch, tmp_path, path)

    async def with_store(action):
        store = SQLiteNoticeStore(path)
        try:
            return await action(store)
        finally:
            await store.close()

    notice = asyncio.run(
        with_store(lambda store: store.raise_notice("pay", "Pay?", question=NoticeQuestion()))
    )
    assert main(["inbox", "list", "--json"]) == 0
    [item] = json.loads(capsys.readouterr().out)["items"]
    asyncio.run(
        with_store(lambda store: store.answer_notice("pay", notice.occurrence, text, by=None))
    )
    monkeypatch.setenv("COLUMNS", "40")
    for stream in (inbox_cli.sys.stdout, inbox_cli.sys.stderr):
        monkeypatch.setattr(stream, "isatty", lambda: True, raising=False)
    assert main(["inbox", "show", item["id"]]) == 0
    out = capsys.readouterr().out
    assert "decided by" in " ".join(out.replace("|", " ").split())
    for line in out.splitlines():
        assert len(line) <= 40 and not line.strip().startswith("decided by")

    # A refusal quotes the recorded answer.
    args = SimpleNamespace(output_format="table")
    inbox_cli._render_error(args, "already_settled", f'This was already answered: "{text}"')
    first, *rest = capsys.readouterr().err.splitlines()
    assert first.startswith("error: ")
    assert rest and all(line.startswith("    | ") and len(line) <= 40 for line in rest)


@pytest.mark.parametrize("columns", [40, 80, 100])
def test_no_title_can_pass_for_another_row_of_the_list(monkeypatch, capsys, columns) -> None:
    monkeypatch.setenv("COLUMNS", str(columns))
    monkeypatch.setattr(inbox_cli.sys.stdout, "isatty", lambda: True, raising=False)
    long_id = "bm90aWNl" * 14
    items = [
        {"kind": "notice", "id": long_id, "title": "x" * n + " " * 9 + _FAKE_ROW}
        for n in range(1, 40)
    ]
    inbox_cli._print_items(items)
    out = capsys.readouterr().out.splitlines()
    # Each item starts one line, every other one is marked, and its id can be copied whole.
    assert sum(line.startswith("notice") for line in out) == len(items)
    assert all(line.startswith(("notice", "KIND", "| ")) for line in out)
    assert sum(long_id in line.split() for line in out) == len(items)
    # Only a word longer than the terminal goes past it, alone on its line.
    assert all(len(line) <= columns or len(line.split()) == 2 for line in out)


def test_a_table_that_fits_or_is_piped_keeps_one_line_a_row(monkeypatch, capsys) -> None:
    items = [{"kind": "notice", "id": "an-item", "title": "Pay the invoice"}]
    monkeypatch.setenv("COLUMNS", "200")
    inbox_cli._print_items(items)
    piped = capsys.readouterr().out
    monkeypatch.setattr(inbox_cli.sys.stdout, "isatty", lambda: True, raising=False)
    inbox_cli._print_items(items)
    assert capsys.readouterr().out == piped and len(piped.splitlines()) == 2
