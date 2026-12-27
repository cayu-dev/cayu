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
    assert "takes an answer" in capsys.readouterr().err
    clock[0] = question.answer_by
    after = listing()
    assert after["items"] == [] and not after["counts"].get("notice")
    assert main(["inbox", "show", item["id"], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["item"]["settlement"]["decision"] == "expire"
    assert main(["inbox", "acknowledge", item["id"]]) == 1
    refused = capsys.readouterr().err
    assert "It expired at" in refused and "by someone" not in refused
