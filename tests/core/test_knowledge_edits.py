"""Application code proposes an edit of a kept entry, and a person keeps or drops it."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from cayu._validation import DURABLE_METADATA_LIMITS
from cayu.cli.knowledge import _correction_rows
from cayu.knowledge.checks import KnowledgeBasisRefresh
from cayu.knowledge.corrections import knowledge_correction_target
from cayu.knowledge.edits import propose_knowledge_edit
from cayu.knowledge.records import (
    KnowledgeBasisItem,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.search import KnowledgeListQuery
from cayu.server._inbox_routes import _knowledge_item
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    PostgresKnowledgeStore,
    SQLiteKnowledgeStore,
)
from cayu.storage import migrations as schema
from cayu.storage.knowledge_indexer import (
    KnowledgeIndexer,
    KnowledgeIndexRequest,
    knowledge_source_hash,
)
from cayu.storage.knowledge_review import KnowledgeCorrectionKept, KnowledgeReviewWorkflow

pytestmark = pytest.mark.anyio

ALL = KnowledgeAccessScope.privileged()
# As an application's agent holds it: no archived entries, so a dropped edit is out of sight.
KEPT_AND_PENDING = KnowledgeAccessScope(
    allowed_namespaces=["default"],
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
)
REF = KnowledgeRevisionRef(entry_id="refund-window", revision=1)
NEW = "Refunds are accepted for ten days."
EDIT: dict[str, Any] = {
    "text": NEW,
    "proposer": "facts-file",
    "reason": "facts.md now says ten days.",
    "metadata": {"facts_sha256": "new", "draft": None},
}


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def store(request, tmp_path):
    made: Any
    if request.param == "memory":
        made = InMemoryKnowledgeStore()
    elif request.param == "sqlite":
        made = SQLiteKnowledgeStore(tmp_path / "cayu.sqlite")
    else:
        # A database of its own: every test keeps the same entry.
        dsn = request.getfixturevalue("postgres_test_dsn")
        name = f"edits_{uuid4().hex}"
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(f'CREATE DATABASE "{name}"')
        made = PostgresKnowledgeStore(
            make_conninfo(dsn, dbname=name),
            min_size=1,
            max_size=2,
            schema_mode=schema.SchemaMode.CREATE,
        )
    await KnowledgeIndexer(made, access_scope=ALL).index_text(
        KnowledgeIndexRequest(
            entry_id=REF.entry_id,
            text="Refunds are accepted for thirty days.",
            title="Refund window",
            labels={"team": "billing"},
            metadata={"facts_sha256": "old", "draft": True, "owner": "billing"},
            basis=[
                KnowledgeBasisItem(
                    kind="file",
                    reference="facts.md",
                    fingerprint="old",
                    observed_at=datetime(2026, 3, 1, tzinfo=UTC),
                )
            ],
        )
    )
    yield made
    close = getattr(made, "close", None)
    if close is not None:
        await close()


async def _entry(store: Any) -> Any:
    return await store.get_entry(REF.entry_id, access_scope=ALL)


def _workflow(store: Any) -> KnowledgeReviewWorkflow:
    return KnowledgeReviewWorkflow(store, access_scope=ALL)


async def _keep(store: Any, proposal_id: str) -> Any:
    return await _workflow(store).keep(
        proposal_id, operation_id="keep-1", reviewer_identity="reviewer", reviewer_version="1"
    )


async def test_a_kept_edit_carries_its_reason_and_metadata_onto_the_revision(store) -> None:
    basis = [KnowledgeBasisRefresh(kind="file", reference="facts.md", fingerprint="new")]
    proposed = await propose_knowledge_edit(
        store, await _entry(store), basis=basis, access_scope=KEPT_AND_PENDING, **EDIT
    )
    assert proposed.outcome == "proposed" and proposed.proposal_id is not None
    # Nothing counts until a person keeps it.
    waiting = await _entry(store)
    assert waiting.revision == 1 and waiting.metadata["facts_sha256"] == "old"
    proposal = await store.get_entry(proposed.proposal_id, access_scope=ALL)
    assert proposal.status is KnowledgeStatus.PENDING
    assert proposal.created_by == "facts-file"
    assert proposal.labels == {"team": "billing"}
    assert knowledge_correction_target(proposal) == (REF, EDIT["reason"])

    kept = await _keep(store, proposed.proposal_id)
    assert isinstance(kept, KnowledgeCorrectionKept)
    entry = await _entry(store)
    assert (entry.revision, entry.text, entry.title) == (2, NEW, "Refund window")
    assert [(item.reference, item.fingerprint) for item in entry.basis] == [("facts.md", "new")]
    # The metadata it named is set or removed; the rest of the entry's stays.
    assert entry.metadata["facts_sha256"] == "new"
    assert entry.metadata["owner"] == "billing"
    assert "draft" not in entry.metadata
    edit = entry.metadata["cayu:revision_edit"]
    assert edit["edited_by"] == "reviewer"
    assert edit["correction"]["proposer"] == "facts-file"
    assert edit["correction"]["proposed_reason"] == EDIT["reason"]
    assert edit["correction"]["entry_id"] == proposed.proposal_id
    # The same keep again answers the same and writes no further revision.
    assert (await _keep(store, proposed.proposal_id)).replayed
    assert (await _entry(store)).revision == 2


async def test_the_same_edit_is_proposed_once_whatever_became_of_it(store) -> None:
    entry = await _entry(store)

    async def propose(**changes: Any) -> Any:
        return await propose_knowledge_edit(
            store, entry, access_scope=KEPT_AND_PENDING, **{**EDIT, **changes}
        )

    first = await propose()
    again = await propose()
    assert (again.outcome, again.proposal_id) == ("already_proposed", first.proposal_id)
    await _workflow(store).reject(
        first.proposal_id,
        expected_revision=1,
        operation_id="drop-1",
        reviewer_identity="reviewer",
        reviewer_version="1",
        reason="Not decided yet.",
    )
    dropped = await propose()
    assert (dropped.outcome, dropped.proposal_id) == ("already_proposed", first.proposal_id)
    # Another wording is another edit.
    other = await propose(text="Refunds are accepted for twelve days.")
    assert other.outcome == "proposed" and other.proposal_id != first.proposal_id


async def test_an_edit_of_a_revision_replaced_meanwhile_cannot_be_kept(store) -> None:
    entry = await _entry(store)
    first = await propose_knowledge_edit(store, entry, access_scope=ALL, **EDIT)
    second = await propose_knowledge_edit(
        store, entry, access_scope=ALL, **{**EDIT, "text": "Refunds are never accepted."}
    )
    assert first.proposal_id and second.proposal_id
    await _keep(store, first.proposal_id)
    with pytest.raises(ValueError, match="no longer its current"):
        await _workflow(store).keep(
            second.proposal_id,
            operation_id="keep-2",
            reviewer_identity="reviewer",
            reviewer_version="1",
        )
    assert (await _entry(store)).text == NEW


async def test_the_proposer_cannot_keep_its_own_edit(store) -> None:
    proposed = await propose_knowledge_edit(store, await _entry(store), access_scope=ALL, **EDIT)
    with pytest.raises(ValueError):
        await _workflow(store).keep(
            proposed.proposal_id or "",
            operation_id="keep-1",
            reviewer_identity="facts-file",
            reviewer_version="1",
        )
    assert (await _entry(store)).revision == 1


async def test_an_edit_that_cannot_be_kept_is_not_proposed(store) -> None:
    entry = await _entry(store)
    with pytest.raises(ValueError, match="written by Cayu"):
        await propose_knowledge_edit(
            store, entry, access_scope=ALL, **{**EDIT, "metadata": {"cayu:correction": {}}}
        )
    with pytest.raises(ValueError, match="too long"):
        await propose_knowledge_edit(
            store, entry, access_scope=ALL, **{**EDIT, "text": "word " * 2_000_000}
        )
    proposed = await propose_knowledge_edit(store, entry, access_scope=ALL, **EDIT)
    proposal = await store.get_entry(proposed.proposal_id or "", access_scope=ALL)
    with pytest.raises(ValueError, match="only a kept entry"):
        await propose_knowledge_edit(store, proposal, access_scope=ALL, **EDIT)
    active_only = KnowledgeAccessScope(
        allow_all_namespaces=True, allowed_statuses=[KnowledgeStatus.ACTIVE]
    )
    with pytest.raises(PermissionError):
        await propose_knowledge_edit(store, entry, access_scope=active_only, **EDIT)


async def test_another_reason_or_proposer_makes_another_edit(store) -> None:
    entry = await _entry(store)
    proposed = [
        await propose_knowledge_edit(store, entry, access_scope=ALL, **{**EDIT, **changed})
        for changed in ({}, {"reason": "The owner approved it."}, {"proposer": "price-table"})
    ]
    assert [item.outcome for item in proposed] == ["proposed"] * 3
    assert len({item.proposal_id for item in proposed}) == 3
    kept = await _keep(store, proposed[1].proposal_id or "")
    record = kept.entry.metadata["cayu:revision_edit"]["correction"]
    assert record["proposed_reason"] == "The owner approved it."


async def test_a_change_of_anything_but_the_text_is_not_proposed(store) -> None:
    entry = await _entry(store)
    basis = [KnowledgeBasisRefresh(kind="file", reference="facts.md", fingerprint="new")]
    same = await propose_knowledge_edit(
        store, entry, access_scope=ALL, **{**EDIT, "text": entry.text}, title="New", basis=basis
    )
    assert (same.outcome, same.proposal_id) == ("unchanged", None)
    assert await _entry(store) == entry


async def test_an_edit_that_cuts_what_lies_past_the_stored_text_is_proposed(store) -> None:
    first = "Refunds are accepted for ten days."
    await KnowledgeIndexer(store, access_scope=ALL).index_text(
        KnowledgeIndexRequest(
            entry_id="policy",
            text=f"{first}\n\nExchanges are accepted for a year.",
            entry_text_max_bytes=len(first.encode()),
        )
    )
    entry = await store.get_entry("policy", access_scope=ALL)
    assert entry.text == first
    # The stored text is only the first paragraph; the source the edit gives drops the rest.
    cut = await propose_knowledge_edit(store, entry, access_scope=ALL, **{**EDIT, "text": first})
    assert cut.outcome == "proposed"
    kept = await _keep(store, cut.proposal_id or "")
    assert kept.entry.source_hash == knowledge_source_hash(first)
    chunks = await store.read_chunks("policy", revision=2, access_scope=ALL)
    assert all("Exchanges" not in chunk.text for chunk in chunks)


async def test_nobody_is_asked_about_a_revision_that_is_gone(store) -> None:
    entry = await _entry(store)
    waiting = await propose_knowledge_edit(store, entry, access_scope=ALL, **EDIT)
    await _workflow(store).archive_reviewed(
        entry.id,
        expected_revision=1,
        operation_id="retire",
        reviewer_identity="reviewer",
        reviewer_version="1",
    )
    with pytest.raises(ValueError, match="no longer its current"):
        await _keep(store, waiting.proposal_id or "")
    other = {**EDIT, "text": "Refunds are accepted for twelve days."}
    with pytest.raises(KnowledgeRevisionConflict):
        await propose_knowledge_edit(store, entry, access_scope=ALL, **other)
    with pytest.raises(ValueError, match="isn't there in this scope"):
        await propose_knowledge_edit(store, entry, access_scope=KEPT_AND_PENDING, **other)
    listed = await store.list_entries(
        KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING], limit=10), access_scope=ALL
    )
    assert [item.entry.id for item in listed.entries] == [waiting.proposal_id]


async def test_an_edit_nobody_could_keep_or_drop_is_refused_before_it_waits(store) -> None:
    entry = await _entry(store)
    # Within one entry's bounds, but its review would carry the text and every chunk.
    with pytest.raises(ValueError):
        await propose_knowledge_edit(
            store, entry, access_scope=ALL, **{**EDIT, "text": "word " * 100_000}
        )
    # Within the metadata bound, but with no room to record the reason for a drop.
    full = {"source": "x" * (DURABLE_METADATA_LIMITS.max_bytes - 4_000)}
    with pytest.raises(ValueError):
        await propose_knowledge_edit(store, entry, access_scope=ALL, **{**EDIT, "metadata": full})
    listed = await store.list_entries(
        KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING], limit=10), access_scope=ALL
    )
    assert listed.entries == []


async def test_a_keep_that_could_not_be_published_decides_nothing(store) -> None:
    # The entry's own metadata leaves room for the keep, but not for long notes on it.
    entry = await _entry(store)
    filled = await store.append_entry_revision(
        entry.model_copy(
            update={
                "revision": 2,
                "metadata": {"own": "x" * (DURABLE_METADATA_LIMITS.max_bytes - 4_000)},
            }
        ),
        expected_revision=1,
        access_scope=ALL,
    )
    proposed = await propose_knowledge_edit(store, filled, access_scope=ALL, **EDIT)
    decision: dict[str, Any] = {"reviewer_identity": "reviewer", "reviewer_version": "1"}
    with pytest.raises(ValueError, match="can't be kept"):
        await _workflow(store).keep(
            proposed.proposal_id or "",
            operation_id="keep-1",
            annotations={"reason": "n" * 5_000},
            **decision,
        )
    proposal = await store.get_entry(proposed.proposal_id or "", access_scope=ALL)
    assert proposal.status is KnowledgeStatus.PENDING
    # Still the reviewer's to decide: with fewer notes it is kept.
    await _workflow(store).keep(proposed.proposal_id or "", operation_id="keep-2", **decision)
    assert (await _entry(store)).revision == 3


async def test_an_edit_needs_the_revision_as_it_was_read(store) -> None:
    entry = await _entry(store)
    for changed in ({"labels": {"team": "other"}}, {"text": "Cut short."}):
        with pytest.raises(KnowledgeRevisionConflict, match="isn't the one that was read"):
            await propose_knowledge_edit(
                store, entry.model_copy(update=changed), access_scope=ALL, **EDIT
            )
    proposed = await propose_knowledge_edit(store, entry, access_scope=ALL, **EDIT)
    assert proposed.outcome == "proposed"


async def test_a_keep_cut_off_before_it_published_is_finished_by_its_retry(store) -> None:
    class CutOff(KnowledgeReviewWorkflow):
        async def _apply_correction(self, *args: Any) -> None:
            raise ConnectionError("lost")

    entry = await _entry(store)
    proposed = await propose_knowledge_edit(store, entry, access_scope=ALL, **EDIT)
    with pytest.raises(ConnectionError):
        await CutOff(store, access_scope=ALL).keep(
            proposed.proposal_id or "",
            operation_id="keep-1",
            reviewer_identity="reviewer",
            reviewer_version="1",
        )
    assert (await _entry(store)).revision == 1
    # The application's next pass asks nobody again while the keep is unfinished.
    again = await propose_knowledge_edit(store, entry, access_scope=ALL, **EDIT)
    assert (again.outcome, again.proposal_id) == ("already_proposed", proposed.proposal_id)
    kept = await _keep(store, proposed.proposal_id or "")
    assert isinstance(kept, KnowledgeCorrectionKept)
    assert (kept.entry.revision, kept.entry.metadata["facts_sha256"]) == (2, "new")


async def test_the_inbox_and_the_command_line_show_it_as_the_applications_edit(store) -> None:
    proposed = await propose_knowledge_edit(store, await _entry(store), access_scope=ALL, **EDIT)
    proposal = await store.get_entry(proposed.proposal_id or "", access_scope=ALL)

    class Plain:
        @staticmethod
        def redact_json(value: Any) -> Any:
            return value

    item = _knowledge_item(proposal, Plain())
    assert item.detail is not None
    assert item.detail.startswith(
        "Edit of refund-window proposed by facts-file: facts.md now says ten days."
    )
    assert NEW in item.detail
    # A record written some other way, without these fields, is shown as any proposal is.
    recorded = {**proposal.metadata["cayu:correction"]}
    del recorded["proposer"]
    partial = proposal.model_copy(update={"metadata": {"cayu:correction": recorded}})
    assert _knowledge_item(partial, Plain()).detail == NEW
    rows = {row["field"]: row["value"] for row in _correction_rows(proposal.metadata)}
    assert rows == {
        "corrects": "refund-window revision 1",
        "correction_reason": EDIT["reason"],
        "proposed_by": "application (facts-file)",
    }
