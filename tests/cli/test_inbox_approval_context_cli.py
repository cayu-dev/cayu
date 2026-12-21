"""`cayu inbox` marks an approval's external effect and the taint labels that asked for it."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from tests.server.test_inbox_approval_context import approval_context_app

import cayu.cli.inbox as inbox_cli
from cayu import Message, RunRequest
from cayu.cli import main
from cayu.runtime._event_projection import public_event_id
from cayu.sessions.event_queries import EventQuery
from cayu.storage import SQLiteSessionStore


def test_list_and_show_mark_the_external_effect_and_the_matched_label(
    monkeypatch, tmp_path, capsys
) -> None:
    path = tmp_path / "sessions.sqlite"

    async def paused() -> int:
        store = SQLiteSessionStore(path)
        app = approval_context_app(session_store=store)
        for agent in ("reader", "sender"):
            async for _event in app.run(
                RunRequest(
                    agent_name=agent, session_id=agent, messages=[Message.text("user", "go")]
                )
            ):
                pass
        (source,) = await store.query_events(
            EventQuery(session_id="reader", event_type="tool.call.completed", limit=2)
        )
        await app.aclose()
        await store.close()
        return source.sequence

    source_sequence = asyncio.run(paused())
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
        lambda target, **_kwargs: approval_context_app(session_store=SQLiteSessionStore(path)),
    )

    assert main(["inbox", "list"]) == 0
    listing = capsys.readouterr().out
    rows = {line.split()[1]: line for line in listing.splitlines()[1:] if line.strip()}
    assert "send_email [external] [taint: untrusted_web]:" in rows["reader"]
    assert "send_email [external]:" in rows["sender"]

    assert main(["inbox", "list", "--json"]) == 0
    items = {item["agent_name"]: item for item in json.loads(capsys.readouterr().out)["items"]}
    assert items["sender"]["approval"]["matched_taint_labels"] == []

    assert main(["inbox", "show", items["reader"]["id"]]) == 0
    shown = capsys.readouterr().out
    assert "effect      external" in shown
    assert "asked by    taint_aware" in shown
    assert "taint       untrusted_web" in shown
    assert f"taint from  read_page ({public_event_id(source_sequence)}): untrusted_web" in shown

    assert main(["inbox", "show", items["sender"]["id"]]) == 0
    shown = capsys.readouterr().out
    assert "asked by    approval_floor" in shown
    assert "taint " not in shown


def test_show_says_what_an_approval_rests_on_and_when_it_may_be_incomplete() -> None:
    from cayu.cli.inbox import _relied_on_text

    text = _relied_on_text(
        {
            "revisions": [
                {"entry_id": "guidance", "revision": 1, "state": "current", "flags": ["wrong"]},
                {"entry_id": "rounding", "revision": 2, "state": "replaced", "current_revision": 3},
                {"entry_id": "fees", "revision": 1, "state": "current", "flags": []},
            ],
            "complete": False,
            "incomplete_because": ["unreported_read"],
        }
    )
    assert text == (
        "guidance@1  (flagged: wrong)\n"
        "rounding@2  (replaced by revision 3)\n"
        "fees@1\n"
        "may be incomplete: unreported_read"
    )
    assert _relied_on_text(None) is None
    assert _relied_on_text({"revisions": [], "complete": True}) == "no kept knowledge"
    # A tool that read the store without recording it leaves an empty list that proves
    # nothing: it must not read as "no kept knowledge".
    assert _relied_on_text(
        {"revisions": [], "complete": False, "incomplete_because": ["unreported_read"]}
    ) == ("no revisions recorded\nmay be incomplete: unreported_read")


def test_show_says_when_knowledge_is_held_back_and_never_that_there_is_none() -> None:
    from cayu.cli.inbox import _relied_on_text

    held_back = "some knowledge isn't shown to you, and may be in doubt"
    withheld = {"complete": False, "incomplete_because": ["withheld"], "withheld": True}
    assert _relied_on_text({"revisions": [], **withheld}) == held_back
    shown = {"entry_id": "fees", "revision": 1, "state": "current", "flags": []}
    assert _relied_on_text({"revisions": [shown], **withheld}) == f"fees@1\n{held_back}"
    unread = {**withheld, "incomplete_because": ["withheld", "flags_unavailable"]}
    assert _relied_on_text({"revisions": [shown], **unread}) == (
        f"fees@1\n{held_back}\nmay be incomplete: flags_unavailable"
    )
