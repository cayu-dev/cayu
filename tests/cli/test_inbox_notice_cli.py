"""`cayu inbox` lists an application's notices and acknowledges one."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

import cayu.cli.inbox as inbox_cli
from cayu import CayuApp
from cayu.cli import main
from cayu.storage.notices_sqlite import SQLiteNoticeStore

TEXT = "disk full\n" + "".join(f"frame {n}: scan step failed\n" for n in range(400)) + "end"


def test_a_local_notice_is_listed_shown_and_acknowledged(monkeypatch, tmp_path, capsys) -> None:
    path = tmp_path / "notices.sqlite"

    async def raised() -> None:
        store = SQLiteNoticeStore(path)
        await store.raise_notice("scan", "Scans are failing", text=TEXT, severity="error")
        await store.close()

    asyncio.run(raised())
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

    assert main(["inbox", "list", "--kind", "notice", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    [item] = listing["items"]
    assert (item["kind"], item["title"]) == ("notice", "Scans are failing")
    assert listing["counts"] == {"notice": 1}

    assert main(["inbox", "show", item["id"]]) == 0
    shown = capsys.readouterr().out
    assert "severity" in shown and "error" in shown and "acknowledge" in shown
    # `show` prints the whole text, its last line included.
    assert "frame 399: scan step failed\n           end\n" in shown

    assert main(["inbox", "approve", item["id"]]) == 1
    assert "this item is a notice" in capsys.readouterr().err

    assert main(["inbox", "acknowledge", item["id"], "--reason", "Looking into it."]) == 0
    assert capsys.readouterr().out.startswith(f"Acknowledged {item['id']}")
    assert main(["inbox", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == []
