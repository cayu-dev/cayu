"""Knowledge with a basis stays readable by the binary before it, and replays exactly."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, create_model

from cayu.knowledge.activation_contracts import KnowledgeActivationReceipt
from cayu.knowledge.records import KNOWLEDGE_VALIDITY_FIELDS, KnowledgeEntry
from cayu.storage import KnowledgeReviewWorkflow
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import RememberKnowledgePolicy, RememberKnowledgeTool

_SCOPE = KnowledgeAccessScope.privileged()
_NOTE = {
    "text": "Invoices are finalized once, by finalize_invoice.",
    "basis": [
        {
            "kind": "file",
            "reference": "src/billing/invoice.py",
            "fingerprint": "3f2a9c1d",
        },
        {"kind": "symbol", "reference": "src/billing/invoice.py::finalize_invoice"},
    ],
    "valid_until": "2026-12-31T00:00:00+00:00",
}

# `KnowledgeEntry` as a binary before the validity fields validates it: the same fields
# without them, refusing any other.
_PreviousKnowledgeEntry: type[BaseModel] = create_model(  # type: ignore[call-overload]
    "PreviousKnowledgeEntry",
    __config__=ConfigDict(extra="forbid"),
    **{
        name: (field.annotation, field)
        for name, field in KnowledgeEntry.model_fields.items()
        if name not in KNOWLEDGE_VALIDITY_FIELDS
    },
)


def _context(store: Any, *, idempotency_key: str | None = None) -> ToolContext:
    return ToolContext(
        session_id="session_1",
        agent_name="assistant",
        environment_name="local",
        workspace_id="workspace_1",
        knowledge_store=store,
        idempotency_key=idempotency_key,
    )


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_keys(item) for item in value))
    return set()


def test_activation_receipts_keep_the_shape_the_previous_binary_validates(
    tmp_path: Path,
) -> None:
    path = tmp_path / "knowledge.db"

    async def run():
        store = SQLiteKnowledgeStore(path, access_scope=_SCOPE)
        try:
            remembered = await RememberKnowledgeTool().run(_context(store), dict(_NOTE))
            assert not remembered.is_error, remembered.content
            entry_id = remembered.structured["entry"]["entry_id"]
            workflow = KnowledgeReviewWorkflow(store)
            approved = await workflow.approve(
                entry_id,
                operation_id="review-invoice-rule",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )
            replayed = await workflow.approve(
                entry_id,
                operation_id="review-invoice-rule",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )
            return approved, replayed, await store.get_entry(entry_id)
        finally:
            await store.close()

    approved, replayed, stored = asyncio.run(run())
    # The validity is kept with the revisions, and an approval carries it forward.
    for entry in (approved.entry, replayed.entry, stored):
        assert entry is not None
        assert [item.reference for item in entry.basis] == [
            "src/billing/invoice.py",
            "src/billing/invoice.py::finalize_invoice",
        ]
        assert entry.valid_until == datetime(2026, 12, 31, tzinfo=UTC)

    with sqlite3.connect(path) as connection:
        rows = connection.execute(
            "SELECT receipt_json FROM cayu_knowledge_activation_receipts"
        ).fetchall()
    # One receipt routed the note to review, one approved it.
    assert len(rows) == 2
    for (receipt_json,) in rows:
        document = json.loads(receipt_json)
        assert not _keys(document) & KNOWLEDGE_VALIDITY_FIELDS
        _PreviousKnowledgeEntry.model_validate(document["authority"]["request"]["candidate_entry"])
        # The decision binds the request as stored, as the previous binary checks it.
        KnowledgeActivationReceipt.model_validate_json(receipt_json)


def test_remember_knowledge_replays_the_same_basis_and_refuses_another(tmp_path: Path) -> None:
    async def run():
        store = SQLiteKnowledgeStore(tmp_path / "knowledge.db", access_scope=_SCOPE)
        try:
            first = await RememberKnowledgeTool().run(
                _context(store, idempotency_key="call-1"), dict(_NOTE)
            )
            # A fresh tool reads the durable receipt, as a retried run does.
            again = await RememberKnowledgeTool().run(
                _context(store, idempotency_key="call-1"), dict(_NOTE)
            )
            other_fingerprint = {
                **_NOTE,
                "basis": [{**_NOTE["basis"][0], "fingerprint": "9e8d7c6b"}, _NOTE["basis"][1]],
            }
            fingerprint = await RememberKnowledgeTool().run(
                _context(store, idempotency_key="call-1"), other_fingerprint
            )
            end_date = await RememberKnowledgeTool().run(
                _context(store, idempotency_key="call-1"),
                {**_NOTE, "valid_until": "2027-06-30T00:00:00+00:00"},
            )
            return first, again, fingerprint, end_date
        finally:
            await store.close()

    first, again, fingerprint, end_date = asyncio.run(run())
    assert not first.is_error, first.content
    assert again.structured["publication_replayed"] is True
    assert again.structured["entry"]["entry_id"] == first.structured["entry"]["entry_id"]
    for conflicting in (fingerprint, end_date):
        assert conflicting.is_error
        assert conflicting.structured["error"] == "knowledge_write_failed"


async def _remember(store: Any, tool: RememberKnowledgeTool, note: dict[str, Any]):
    result = await tool.run(_context(store), note)
    assert not result.is_error, result.content
    return result


def test_remembering_known_text_over_the_same_sources_confirms_it() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        tool = RememberKnowledgeTool()
        first = await _remember(store, tool, dict(_NOTE))
        entry_id = first.structured["entry"]["entry_id"]
        refreshed = {
            **_NOTE,
            "basis": [{**_NOTE["basis"][0], "fingerprint": "4b5c6d7e"}, _NOTE["basis"][1]],
        }
        again = await _remember(store, tool, refreshed)
        entry = await store.get_entry(entry_id)
        return again, entry, await store.read_confirmation(entry_id)

    again, entry, confirmation = asyncio.run(run())
    assert again.structured["already_known"] is True
    assert again.structured["confirmed"] is True
    assert "recorded as a confirmation" in again.content
    # No revision: the confirmation carries the refreshed fingerprint.
    assert entry.revision == 1
    assert confirmation is not None
    assert confirmation.basis[0].fingerprint == "4b5c6d7e"
    assert entry.basis[0].fingerprint == "3f2a9c1d"


def test_a_different_basis_for_known_text_is_never_dropped_silently() -> None:
    other_sources = {
        "text": _NOTE["text"],
        "basis": [{"kind": "document", "reference": "https://example.com/billing"}],
    }

    async def run():
        # Kept knowledge: the tool doesn't revise it, and says so.
        kept_store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        tool = RememberKnowledgeTool()
        kept = await _remember(kept_store, tool, {"text": _NOTE["text"]})
        kept_id = kept.structured["entry"]["entry_id"]
        await KnowledgeReviewWorkflow(kept_store).approve(
            kept_id, operation_id="keep-it", reviewer_identity="reviewer", reviewer_version="1"
        )
        kept_again = await _remember(kept_store, tool, other_sources)
        kept_entry = await kept_store.get_entry(kept_id)
        # A pending note takes the basis in its next revision, still waiting for review.
        pending_store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        reviewed = RememberKnowledgeTool(policy=RememberKnowledgePolicy(require_basis=True))
        pending = await _remember(pending_store, reviewed, dict(_NOTE))
        pending_id = pending.structured["entry"]["entry_id"]
        pending_again = await _remember(pending_store, reviewed, other_sources)
        pending_entry = await pending_store.get_entry(pending_id)
        return kept_again, kept_entry, pending_again, pending_entry

    kept_again, kept_entry, pending_again, pending_entry = asyncio.run(run())
    assert kept_again.structured["basis_recorded"] is False
    assert "NOT recorded" in kept_again.content
    assert kept_entry.revision == 2 and kept_entry.basis == []
    assert kept_entry.status.value == "active"

    assert pending_again.structured["written"] is True
    assert pending_entry.revision == 2
    assert pending_entry.status.value == "pending"
    assert [item.reference for item in pending_entry.basis] == ["https://example.com/billing"]
    # The revision rests on what the call gave: nothing is carried over from the last one.
    assert pending_entry.valid_until is None


def test_a_retried_revision_of_a_pending_note_replays(tmp_path: Path) -> None:
    """A retry of a call that revised a pending note replays instead of conflicting."""

    revision = {
        "text": _NOTE["text"],
        "basis": [{"kind": "document", "reference": "https://example.com/billing"}],
    }

    async def run():
        store = SQLiteKnowledgeStore(tmp_path / "knowledge.db", access_scope=_SCOPE)
        try:
            await _remember(store, RememberKnowledgeTool(), dict(_NOTE))
            revised = await RememberKnowledgeTool().run(
                _context(store, idempotency_key="revise"), dict(revision)
            )
            stored = await store.get_entry(revised.structured["entry"]["entry_id"])
            # The first attempt committed; a fresh tool retries it from the receipt.
            retried = await RememberKnowledgeTool().run(
                _context(store, idempotency_key="revise"), dict(revision)
            )
            return revised, stored, retried
        finally:
            await store.close()

    revised, stored, retried = asyncio.run(run())
    assert revised.structured["written"] is True, revised.content
    assert stored is not None and stored.revision == 2
    assert retried.structured.get("publication_replayed") is True, retried.content
    assert retried.structured["entry"]["revision"] == 2


def test_a_retried_confirmation_confirms_again_without_a_revision(tmp_path: Path) -> None:
    async def run():
        store = SQLiteKnowledgeStore(tmp_path / "knowledge.db", access_scope=_SCOPE)
        try:
            first = await _remember(store, RememberKnowledgeTool(), dict(_NOTE))
            entry_id = first.structured["entry"]["entry_id"]
            results = [
                await RememberKnowledgeTool().run(
                    _context(store, idempotency_key="confirm"), dict(_NOTE)
                )
                for _ in range(2)
            ]
            return results, await store.get_entry(entry_id), await store.read_confirmation(entry_id)
        finally:
            await store.close()

    results, entry, confirmation = asyncio.run(run())
    for result in results:
        assert result.structured["confirmed"] is True, result.content
    assert entry is not None and entry.revision == 1
    assert confirmation is not None


def test_a_kept_entry_is_confirmed_only_where_notes_may_corroborate_kept_knowledge() -> None:
    async def run(corroborate_kept: bool):
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        tool = RememberKnowledgeTool(
            policy=RememberKnowledgePolicy(corroborate_kept=corroborate_kept)
        )
        first = await _remember(store, tool, dict(_NOTE))
        entry_id = first.structured["entry"]["entry_id"]
        await KnowledgeReviewWorkflow(store).approve(
            entry_id, operation_id="keep-it", reviewer_identity="reviewer", reviewer_version="1"
        )
        again = await _remember(store, tool, dict(_NOTE))
        return again, await store.get_entry(entry_id), await store.read_confirmation(entry_id)

    refused, entry, confirmation = asyncio.run(run(False))
    assert refused.structured["confirmed"] is False
    assert refused.structured["basis_recorded"] is False
    assert "NOT recorded" in refused.content
    assert entry.status.value == "active" and confirmation is None

    allowed, entry, confirmation = asyncio.run(run(True))
    assert allowed.structured["confirmed"] is True, allowed.content
    assert entry.revision == 2 and confirmation is not None


def test_where_the_applications_checks_judge_an_entry_the_model_cannot_confirm_it() -> None:
    from cayu.knowledge.checks import (
        KnowledgeCheck,
        KnowledgeChecks,
        KnowledgeCheckVerdict,
        knowledge_checks_scope,
    )

    async def still_correct(_subject):
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="files",
                reasons=frozenset({"file_changed"}),
                run=still_correct,
                basis_kinds=frozenset({"file"}),
            )
        ]
    )

    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        tool = RememberKnowledgeTool(policy=RememberKnowledgePolicy(corroborate_kept=True))
        first = await _remember(store, tool, dict(_NOTE))
        entry_id = first.structured["entry"]["entry_id"]
        await KnowledgeReviewWorkflow(store).approve(
            entry_id, operation_id="keep-it", reviewer_identity="reviewer", reviewer_version="1"
        )
        with knowledge_checks_scope(checks):
            again = await _remember(store, tool, dict(_NOTE))
        entry = await store.get_entry(entry_id)
        return again, await store.read_confirmation(entry_id, revision=entry.revision)

    refused, confirmation = asyncio.run(run())
    assert refused.structured["confirmed"] is False
    assert "knowledge checks decide" in refused.content
    assert confirmation is None


def test_a_retry_under_checks_reports_the_confirmation_its_first_attempt_recorded() -> None:
    from cayu.knowledge.checks import (
        KnowledgeCheck,
        KnowledgeChecks,
        KnowledgeCheckVerdict,
        knowledge_checks_scope,
    )

    async def still_correct(_subject):
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="files",
                reasons=frozenset({"file_changed"}),
                run=still_correct,
                basis_kinds=frozenset({"file"}),
            )
        ]
    )

    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        tool = RememberKnowledgeTool(policy=RememberKnowledgePolicy(corroborate_kept=True))
        first = await _remember(store, tool, dict(_NOTE))
        entry_id = first.structured["entry"]["entry_id"]
        await KnowledgeReviewWorkflow(store).approve(
            entry_id, operation_id="keep-it", reviewer_identity="reviewer", reviewer_version="1"
        )
        # The first attempt lands with no checks bound; the retry runs under them.
        landed = await _remember(store, tool, dict(_NOTE))
        with knowledge_checks_scope(checks):
            retried = await _remember(store, tool, dict(_NOTE))
        return landed, retried

    landed, retried = asyncio.run(run())
    assert landed.structured["confirmed"] is True
    assert retried.structured["confirmed"] is True, retried.content
    assert retried.structured["confirmation_recorded"] is False
    assert "nothing new was recorded" in retried.content
    assert "was recorded as a confirmation" not in retried.content
