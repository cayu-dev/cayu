"""`cayu knowledge show` and `cayu inbox show` print the notes a proposed merge was made from."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from tests.core.test_knowledge_maintenance_persistence import (
    _decision,
    rejections_leave_the_replacement_pending,
)
from tests.core.test_knowledge_merge_review import _change, _merge

from cayu.cli import main
from cayu.cli._knowledge_merges import merged_note_rows
from cayu.cli._knowledge_readers import StoreKnowledgeReader
from cayu.cli.inbox import _print_state
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceDecisionKind
from cayu.knowledge.records import KnowledgeStatus, KnowledgeVisibility
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage import SQLiteKnowledgeStore
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow


def _made(path: Path, *, changed: bool = False, rejected: bool = False):
    async def made():
        store = SQLiteKnowledgeStore(path)
        try:
            merge = await _merge(store)
            if changed:
                await _change(store, merge)
            if rejected:
                with rejections_leave_the_replacement_pending(store):
                    await KnowledgeReviewWorkflow(
                        store, access_scope=KnowledgeAccessScope.privileged()
                    ).decide_maintenance(
                        merge.proposal,
                        _decision(
                            merge.proposal,
                            kind=KnowledgeMaintenanceDecisionKind.REJECT,
                            suffix="old",
                        ),
                    )
            return merge
        finally:
            await store.close()

    return asyncio.run(made())


@pytest.mark.parametrize("changed", [False, True])
def test_show_prints_every_merged_note(tmp_path, capsys, changed) -> None:
    path = tmp_path / "cayu.db"
    merge = _made(path, changed=changed)
    target = (merge.replacement.id, "--sqlite", str(path))
    assert main(["knowledge", "show", *target]) == 0
    out = capsys.readouterr().out
    assert merge.replacement.text in out
    first, second = (ref.entry_id for ref in merge.proposal.sources)
    # A merge that can't be kept doesn't say what a keep would do.
    state = "unchanged" if changed else "a keep archives it"
    assert f"Merges {second} revision 1: {state}\n" in out
    assert ("a keep archives it" in out) is not changed
    assert f"Exact reviewed source content for {second}." in out
    if changed:
        assert f"Merges {first} revision 1: now revision 2, active, so the merge can't" in out
        assert "It says more now." in out
    assert main(["knowledge", "show", *target, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)["entry"]["merges"]
    assert [note["entry_id"] for note in shown] == [first, second]
    assert {name for note in shown for name in note} == {
        "entry_id",
        "revision",
        "kept",
        "changed",
        "withheld",
        "current_revision",
        "status",
        "kind",
        "title",
        "text",
    }


def test_a_merge_rejected_before_is_not_listed(tmp_path, capsys) -> None:
    path = tmp_path / "cayu.db"
    merge = _made(path, rejected=True)
    listing = ["knowledge", "list", "--status", "pending", "--sqlite", str(path), "--json"]
    assert main(listing) == 0
    assert merge.replacement.id not in capsys.readouterr().out


def test_a_notes_text_can_not_pass_for_a_row(capsys) -> None:
    note = {
        "entry_id": "a",
        "revision": 1,
        "kept": "leaves",
        "changed": False,
        "current_revision": 1,
        "title": "Window",
        "text": "One line.\ndecisions  keep",
    }
    _print_state(
        {
            "id": "item",
            "kind": "knowledge",
            "status": "pending",
            "item": {"title": "Merged", "decisions": ["keep"], "knowledge": {"merges": [note]}},
        }
    )
    out = capsys.readouterr().out
    assert "Merges a revision 1 (Window): a keep leaves it as it is" in out
    assert "| decisions  keep" in out


def test_a_note_that_can_not_be_read_any_more_is_named() -> None:
    [row] = merged_note_rows([{"entry_id": "a", "revision": 1, "current_revision": None}])
    assert row == ("Merges a revision 1: it can't be read any more, so the merge can't be kept", "")


async def _become(store: SQLiteKnowledgeStore, merge, status: KnowledgeStatus) -> None:
    ref = merge.proposal.sources[0]
    if status is KnowledgeStatus.ACTIVE:
        await _change(store, merge)
        return
    await store.transition_entry_status(
        ref.entry_id,
        expected_revision=ref.revision,
        access_scope=KnowledgeAccessScope.privileged(),
        from_status=KnowledgeStatus.ACTIVE,
        to_status=status,
    )


#: What a recall scope, with active and pending entries only, is told of a note of this status.
#: A deleted one is out of a reviewer's sight too, so it is gone like an erased one.
_RECALL_IS_TOLD = {
    KnowledgeStatus.ACTIVE: "read",
    KnowledgeStatus.PENDING: "read",
    KnowledgeStatus.ARCHIVED: "withheld",
    KnowledgeStatus.DELETED: "gone",
}


@pytest.mark.parametrize("status", list(KnowledgeStatus))
def test_a_merged_note_is_withheld_from_a_scope_without_its_status(tmp_path, status) -> None:
    # A new status needs a line of its own here.
    recall_is_told = _RECALL_IS_TOLD[status]
    path = tmp_path / "cayu.db"
    merge = _made(path)
    first, second = (ref.entry_id for ref in merge.proposal.sources)

    async def read(statuses: list[KnowledgeStatus]) -> list[dict]:
        store = SQLiteKnowledgeStore(path)
        try:
            scope = KnowledgeAccessScope.for_namespace(
                "project:cayu",
                required_labels={"project": "cayu"},
                allowed_visibilities=list(KnowledgeVisibility),
                allowed_statuses=statuses,
                include_expired=True,
            )
            shown = await StoreKnowledgeReader(store, access_scope=scope, source={}).load_entry(
                merge.replacement.id
            )
            return shown["merges"]
        finally:
            await store.close()

    async def become() -> None:
        store = SQLiteKnowledgeStore(path)
        try:
            await _become(store, merge, status)
        finally:
            await store.close()

    asyncio.run(become())
    recall = [KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING]
    for statuses, told in ((recall, recall_is_told), (list(KnowledgeStatus), "read")):
        [note, same] = asyncio.run(read(statuses))
        assert (note["entry_id"], note["changed"], note["withheld"]) == (
            first,
            True,
            told == "withheld",
        )
        assert (same["entry_id"], same["withheld"]) == (second, False)
        if told == "read":
            assert note["status"] == status.value and note["text"]
            continue
        assert {note[name] for name in ("current_revision", "status", "kind", "title", "text")} == {
            None
        }
        [(heading, text), _] = merged_note_rows([note, same])
        why = "you may not read it as it is now" if told == "withheld" else "can't be read any more"
        assert why in heading and text == ""
