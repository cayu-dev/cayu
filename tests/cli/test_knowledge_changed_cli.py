"""`cayu knowledge changed`, on a local store and through a running agent."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
)
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import KnowledgeBasisItem, KnowledgeEntry
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage import SQLiteKnowledgeStore
from cayu.storage.notices_sqlite import SQLiteNoticeStore

SCOPE = KnowledgeAccessScope.privileged()
SOURCE = ("file", "docs/returns.md")


async def _still_listed(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
    if "retired" in subject.entry.text:
        return KnowledgeCheckVerdict.wrong(
            "file_changed",
            KnowledgeContradictionEvidence(source="repository", summary="The section is gone."),
        )
    return KnowledgeCheckVerdict.still_correct()


def file_checks() -> KnowledgeChecks:
    """What `--checks tests.cli.test_knowledge_changed_cli:file_checks` loads."""

    return KnowledgeChecks(
        [
            KnowledgeCheck(
                id="repository-files", reasons=frozenset({"file_changed"}), run=_still_listed
            )
        ]
    )


def _entries() -> list[KnowledgeEntry]:
    observed = datetime(2026, 1, 1, tzinfo=UTC)

    def entry(entry_id: str, text: str, reference: str) -> KnowledgeEntry:
        return KnowledgeEntry(
            id=entry_id,
            text=text,
            basis=[
                KnowledgeBasisItem(
                    kind="file", reference=reference, fingerprint="a1", observed_at=observed
                )
            ],
        )

    return [
        entry("returns", "Returns within 30 days.", SOURCE[1]),
        entry("exchanges", "Exchanges are retired.", SOURCE[1]),
        entry("shipping", "Ships in two days.", "docs/shipping.md"),
    ]


def _json(capsys, *args: str) -> tuple[int, dict]:
    code = main(["knowledge", "changed", *args, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_changed_rechecks_what_rests_on_a_file_in_a_local_store(tmp_path: Path, capsys) -> None:
    path = tmp_path / "app.db"

    async def seed() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        notices = SQLiteNoticeStore(path)
        for item in _entries():
            await store.create_entry(item)
        await notices.close()
        await store.close()

    asyncio.run(seed())
    target = ("--sqlite", str(path), "--checks", f"{__name__}:file_checks")
    code, out = _json(capsys, *SOURCE, "--fingerprint", "b2", "--deadline-seconds", "10", *target)
    assert code == 0, out
    result = out["result"]
    assert (result["resting"], result["confirmed"], result["flagged"]) == (2, 1, 1)
    assert result["complete"] is True

    async def read() -> tuple[list, object, object]:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        notices = SQLiteNoticeStore(path)
        try:
            return (
                await list_knowledge_flags(notices),
                await store.read_confirmation("returns"),
                await store.read_confirmation("shipping"),
            )
        finally:
            await notices.close()
            await store.close()

    flags, confirmed, untouched = asyncio.run(read())
    assert [flag.ref.entry_id for flag in flags] == ["exchanges"]
    assert [item.fingerprint for item in confirmed.basis] == ["b2"]
    assert untouched is None

    assert main(["knowledge", "changed", *SOURCE, "--deadline-seconds", "10", *target]) == 0
    assert "flagged" in capsys.readouterr().out
    code, refused = _json(capsys, *SOURCE, "--deadline-seconds", "10", "--sqlite", str(path))
    assert code == 1 and "--checks" in refused["error"]["message"]


@pytest.fixture
def agent(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu import CayuApp
    from cayu.cli import _control_plane_actions
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.notices import InMemoryNoticeStore
    from cayu.server import ServerConfig, create_server
    from cayu.storage.memory import InMemoryKnowledgeStore

    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    notices = InMemoryNoticeStore()
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=SCOPE,
        notice_store=notices,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        monkeypatch.setattr(
            _control_plane_actions,
            "open_action_api",
            lambda args: CayuApi("http://testserver", http=client),
        )
        yield app, store, notices


def test_changed_rechecks_through_a_running_agent(agent, capsys) -> None:
    app, store, notices = agent
    for item in _entries():
        asyncio.run(store.create_entry(item))
    server = ("--server-url", "http://localhost", "--deadline-seconds", "10")

    code, out = _json(capsys, *SOURCE, *server)
    assert code == 0, out
    assert out["result"]["checks_registered"] is False and out["result"]["resting"] is None
    assert main(["knowledge", "changed", *SOURCE, *server]) == 0
    assert "No knowledge checks are registered" in capsys.readouterr().out

    app.knowledge_checks.register(file_checks().checks[0])
    code, out = _json(capsys, *SOURCE, *server, "--fingerprint", "b2")
    assert code == 0, out
    result = out["result"]
    assert out["source"] == {"kind": "server", "url": "http://localhost"}
    assert (result["resting"], result["checked"], result["confirmed"], result["flagged"]) == (
        2,
        2,
        1,
        1,
    )
    flags = asyncio.run(list_knowledge_flags(notices))
    assert [flag.ref.entry_id for flag in flags] == ["exchanges"]
    assert asyncio.run(store.read_confirmation("shipping")) is None

    code, out = _json(capsys, *SOURCE, *server, "--namespace", "elsewhere")
    assert code == 0 and (out["result"]["resting"], out["result"]["checked"]) == (0, 0)


def test_changed_writes_its_answer_to_the_output_file(tmp_path: Path, agent, capsys) -> None:
    app, store, _ = agent
    for item in _entries():
        asyncio.run(store.create_entry(item))
    app.knowledge_checks.register(file_checks().checks[0])
    command = ["knowledge", "changed", *SOURCE, "--fingerprint", "b2", "--deadline-seconds", "10"]
    command += ["--server-url", "http://localhost", "--output"]

    # A file that can't be written is told before anything is rechecked.
    assert main([*command, str(tmp_path / "missing" / "out.json")]) == 1
    refused = capsys.readouterr()
    assert refused.out == "" and "could not write output" in refused.err
    assert asyncio.run(store.read_confirmation("returns")) is None

    report = tmp_path / "out.json"
    assert main([*command, str(report), "--json"]) == 0
    assert capsys.readouterr().out == ""
    assert json.loads(report.read_text(encoding="utf-8"))["result"]["confirmed"] == 1
    assert main([*command, str(report), "--table"]) == 0
    assert capsys.readouterr().out == ""
    assert "confirmed" in report.read_text(encoding="utf-8")


def test_changed_never_writes_its_answer_over_the_store(tmp_path: Path, capsys) -> None:
    path = tmp_path / "app.db"

    async def seed() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        await store.create_entry(_entries()[0])
        await store.close()

    asyncio.run(seed())
    before = path.read_bytes()
    command = ["knowledge", "changed", *SOURCE, "--deadline-seconds", "10", "--sqlite", str(path)]
    command += ["--checks", f"{__name__}:file_checks", "--output", str(path)]
    assert main(command) == 1
    assert "could not write output" in capsys.readouterr().err
    assert path.read_bytes() == before
