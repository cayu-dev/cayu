"""A merged note carries what is cited for and against the notes it replaces, as far as its
readers may see it, and is no surer than the least sure of them."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import timedelta
from typing import Any

import pytest
from tests.core.test_knowledge_maintenance_basis import (
    _EARLY,
    _LABELS,
    _PRIVILEGED,
    _REVIEW_SCOPE,
    _approve,
    _close,
    _open,
    _publish,
    _source,
)

from cayu.knowledge._evidence_view import ALL_EVIDENCE
from cayu.knowledge.evidence_confidence import (
    KNOWLEDGE_CONFIDENCE_METADATA_KEY,
    EvidenceConfidence,
)
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceStale
from cayu.knowledge.maintenance_persistence import (
    KnowledgeMaintenanceProposalPublicationConflict,
    KnowledgeMaintenanceProposalPublisher,
    prepare_knowledge_maintenance_proposal_publication,
)
from cayu.knowledge.records import (
    KnowledgeEvidence,
    KnowledgeEvidenceRole,
    KnowledgeVisibility,
)
from cayu.knowledge.relations import KnowledgeRelationKind
from cayu.knowledge.scopes import KnowledgeAccessDenied
from cayu.storage import KnowledgeStatus

BACKENDS = pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
FOR, AGAINST = KnowledgeEvidenceRole.SUPPORTING, KnowledgeEvidenceRole.CONTRADICTING
DIGEST, NOT_CARRIED = "contradicting_evidence_sha256", "evidence_not_carried"
RULE = EvidenceConfidence(levels=(0.5, 0.7, 0.9), contradicted=0.2)


async def _note(store: Any, name: str, *cited: tuple, confidence: float | None = 0.8) -> str:
    """A kept note that cites ``(role, source type, id or uri)``, entries at revision 1."""

    evidence = [
        KnowledgeEvidence(
            id=f"{name}-evidence-{number}",
            entry_id=name,
            role=role,
            source_type=kind,
            source_id=reference if kind == "knowledge_revision" else None,
            source_uri=None if kind == "knowledge_revision" else reference,
            source_revision="1",
            created_at=_EARLY,
            metadata={"quote": "what the source says"},
        )
        for number, (role, kind, reference) in enumerate(cited)
    ]
    await store.create_entry(
        _source(name, confidence=confidence), evidence=evidence, access_scope=_PRIVILEGED
    )
    return name


async def _episode(store: Any, name: str, **changes: Any) -> tuple[str, str]:
    await store.create_entry(_source(name).model_copy(update=changes), access_scope=_PRIVILEGED)
    return "knowledge_revision", name


async def _change(store: Any, name: str, change: str) -> None:
    if change == "deleted":
        await store.delete_entry(name, expected_revision=1, access_scope=_PRIVILEGED, hard=True)
    elif change == "archived":
        await store.transition_entry_status(
            name,
            expected_revision=1,
            access_scope=_PRIVILEGED,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
        )
    else:
        await store.append_entry_revision(
            _source(name).model_copy(update={"revision": 2}),
            expected_revision=1,
            access_scope=_PRIVILEGED,
        )


async def _carried(store: Any, entry: Any) -> list[tuple[str, str]]:
    result = await store.read_evidence(
        entry.id, revision=entry.revision, access_scope=_REVIEW_SCOPE, **ALL_EVIDENCE
    )
    return sorted(
        (item.role.value, item.source_id or item.source_uri)
        for item in result.evidence
        if item.role is not KnowledgeEvidenceRole.ORIGIN
    )


def _run(backend: str, tmp_path, request, body) -> None:
    async def run():
        store = _open(backend, tmp_path, request, None)
        try:
            await body(store)
        finally:
            await _close(store)

    asyncio.run(run())


@BACKENDS
def test_evidence_goes_with_the_merged_note_through_its_decision(
    backend, tmp_path, request
) -> None:
    async def body(store) -> None:
        one, other = await _episode(store, "episode-1"), await _episode(store, "episode-2")
        page = ("document", "https://example.com/rates")
        kept = (
            await _note(store, "free", (FOR, *one), (AGAINST, *other), confidence=0.9),
            await _note(store, "days", (FOR, *one), (FOR, *page), confidence=0.6),
        )
        publication = await _publish(store, [], kept=kept)
        expected = [
            ("contradicting", "episode-2"),
            ("supporting", "episode-1"),
            ("supporting", "https://example.com/rates"),
        ]
        pending = publication.replacement
        assert pending.confidence == 0.6
        assert await _carried(store, pending) == expected
        assert len(publication.proposal.metadata[DIGEST]) == 64
        assert NOT_CARRIED not in publication.proposal.metadata
        assert DIGEST not in json.dumps(pending.model_dump(mode="json"))

        merged = await _approve(store, publication)
        assert merged.status is KnowledgeStatus.ACTIVE and merged.confidence == 0.6
        assert await _carried(store, merged) == expected
        # Revised later, the note has none of it, and nothing on it says that it had.
        revised = merged.model_copy(update={"revision": 3, "text": "Shipping takes two days."})
        stored = await store.append_entry_revision(
            revised, expected_revision=2, access_scope=_PRIVILEGED
        )
        assert await _carried(store, stored) == []
        assert DIGEST not in json.dumps(stored.model_dump(mode="json"))
        # The proposal still loads, and still binds the revision that was proposed.
        loaded = await store.load_maintenance_proposal_publication(
            publication.proposal.id, access_scope=_PRIVILEGED
        )
        assert loaded.proposal == publication.proposal

    _run(backend, tmp_path, request, body)


@BACKENDS
def test_what_not_every_reader_may_see_is_counted_and_not_carried(
    backend, tmp_path, request
) -> None:
    async def body(store) -> None:
        hidden = [
            await _episode(store, "elsewhere", namespace="another"),
            await _episode(store, "unlabelled", labels={}),
            # A reader's scope can ask that a label is absent.
            await _episode(store, "restricted", labels={**_LABELS, "restricted": "yes"}),
            await _episode(store, "archived", status=KnowledgeStatus.ARCHIVED),
            await _episode(store, "past-its-date", expires_at=_EARLY + timedelta(days=1)),
        ]
        gone = ("knowledge_revision", "never-kept")
        kept = (
            await _note(store, "free", *((AGAINST, *cited) for cited in hidden)),
            await _note(store, "days", (FOR, *gone)),
        )
        publication = await _publish(store, [], kept=kept, evidence_confidence=RULE)

        assert await _carried(store, publication.replacement) == []
        assert publication.proposal.metadata[NOT_CARRIED] == 6
        assert DIGEST not in publication.proposal.metadata
        # It counts against the note all the same.
        assert publication.replacement.confidence == 0.2
        shown = json.dumps(publication.model_dump(mode="json"))
        assert not any(
            name in shown
            for name in ("elsewhere", "unlabelled", "restricted", "past-its-date", "never-kept")
        )

    _run(backend, tmp_path, request, body)


@BACKENDS
@pytest.mark.parametrize("narrow", ["cited", "current"])
def test_both_the_cited_and_the_current_revision_must_be_open_to_every_reader(
    backend, narrow, tmp_path, request
) -> None:
    async def body(store) -> None:
        user, project = KnowledgeVisibility.USER, KnowledgeVisibility.PROJECT
        first, second = (user, project) if narrow == "cited" else (project, user)
        await _episode(store, "changed", visibility=first)
        await store.append_entry_revision(
            _source("changed").model_copy(update={"revision": 2, "visibility": second}),
            expected_revision=1,
            access_scope=_PRIVILEGED,
        )
        kept = (
            await _note(store, "free", (FOR, "knowledge_revision", "changed")),
            await _note(store, "days"),
        )
        publication = await _publish(store, [], kept=kept, scope=_PRIVILEGED)
        assert await _carried(store, publication.replacement) == []
        assert publication.proposal.metadata[NOT_CARRIED] == 1

    _run(backend, tmp_path, request, body)


_KINDS = KnowledgeRelationKind


@BACKENDS
@pytest.mark.parametrize(
    ("relation", "role", "carried", "confidence"),
    [
        (_KINDS.SUPERSEDES, FOR, "supporting", 0.7),
        (_KINDS.SUPERSEDES, AGAINST, "contradicting", 0.2),
        (_KINDS.DERIVED_FROM, FOR, "supporting", 0.7),
        (_KINDS.DERIVED_FROM, AGAINST, "contradicting", 0.2),
        # The other note says the opposite: what is for it is against the new one, and what
        # is against it is no reason to believe the new one.
        (_KINDS.CONTRADICTS, FOR, "contradicting", 0.2),
        (_KINDS.CONTRADICTS, AGAINST, None, 0.2),
    ],
)
def test_what_evidence_says_about_the_new_note_follows_its_relation_to_the_source(
    backend, relation, role, carried, confidence, tmp_path, request
) -> None:
    async def body(store) -> None:
        cited = await _episode(store, "episode-1")
        kept = (
            await _note(store, "other", (role, *cited), confidence=0.9),
            await _note(store, "days", confidence=0.9),
        )
        publication = await _publish(
            store, [], kept=kept, relations={"other": relation}, evidence_confidence=RULE
        )
        replacement, metadata = publication.replacement, publication.proposal.metadata
        expected = [] if carried is None else [(carried, "episode-1")]
        assert await _carried(store, replacement) == expected
        assert replacement.confidence == confidence
        assert (DIGEST in metadata) == (carried == "contradicting")
        assert NOT_CARRIED not in metadata
        merged = await _approve(store, publication)
        assert await _carried(store, merged) == expected

    _run(backend, tmp_path, request, body)


def _on_memory(request, tmp_path, body) -> None:
    _run("memory", tmp_path, request, body)


@pytest.mark.parametrize(
    ("confidences", "merged"), [((0.9, 0.4), 0.4), ((0.9, None), None), ((None, None), None)]
)
def test_the_merged_note_is_as_sure_as_the_least_sure(
    confidences, merged, tmp_path, request
) -> None:
    async def body(store) -> None:
        kept = tuple(
            [
                await _note(store, f"note-{number}", confidence=confidence)
                for number, confidence in enumerate(confidences)
            ]
        )
        publication = await _publish(store, [], kept=kept)
        assert publication.replacement.confidence == merged

    _on_memory(request, tmp_path, body)


def test_how_sure_a_contradicted_source_was_does_not_count(tmp_path, request) -> None:
    async def body(store) -> None:
        kept = (
            await _note(store, "opposite", confidence=None),
            await _note(store, "same", confidence=0.8),
        )
        opposite = {"opposite": _KINDS.CONTRADICTS}
        publication = await _publish(store, [], kept=kept, relations=opposite)
        assert publication.replacement.confidence == 0.8

    _on_memory(request, tmp_path, body)


def test_evidence_that_stands_on_both_sides_is_carried_on_both(tmp_path, request) -> None:
    async def body(store) -> None:
        cited = await _episode(store, "episode-1")
        kept = (
            await _note(store, "opposite", (FOR, *cited)),
            await _note(store, "same", (FOR, *cited)),
        )
        publication = await _publish(
            store,
            [],
            kept=kept,
            relations={"opposite": _KINDS.CONTRADICTS},
            evidence_confidence=RULE,
        )
        assert await _carried(store, publication.replacement) == [
            ("contradicting", "episode-1"),
            ("supporting", "episode-1"),
        ]
        assert publication.replacement.confidence == 0.2

    _on_memory(request, tmp_path, body)


def test_supporting_entries_that_count_set_the_highest_confidence(tmp_path, request) -> None:
    async def body(store) -> None:
        one, other = await _episode(store, "episode-1"), await _episode(store, "episode-2")
        revised = await _episode(store, "revised")
        await store.append_entry_revision(
            _source("revised").model_copy(update={"revision": 2}),
            expected_revision=1,
            access_scope=_PRIVILEGED,
        )
        # Both cite the first episode, and one cites the other note that is merged.
        kept = (
            await _note(store, "free", (FOR, *one), (FOR, *other), (FOR, *revised), confidence=1.0),
            await _note(
                store, "days", (FOR, *one), (FOR, "knowledge_revision", "free"), confidence=1.0
            ),
        )

        async def not_the_other(entry) -> bool:
            return entry.id != "episode-2"

        publication = await _publish(
            store, [], kept=kept, evidence_confidence=RULE, counts_as_evidence=not_the_other
        )
        replacement = publication.replacement
        assert replacement.confidence == 0.7
        assert replacement.metadata[KNOWLEDGE_CONFIDENCE_METADATA_KEY] == {
            "requested": 1.0,
            "highest": 0.7,
            "supporting": 1,
            "contradicting": 0,
        }
        assert ("supporting", "free") not in await _carried(store, replacement)

    _on_memory(request, tmp_path, body)


@pytest.mark.parametrize("change", ["revised", "archived"])
def test_an_entry_that_changes_while_another_is_weighed_does_not_count(
    change, tmp_path, request
) -> None:
    async def body(store) -> None:
        cited = [await _episode(store, name) for name in ("episode-1", "episode-2")]
        kept = (
            await _note(store, "free", *((FOR, *one) for one in cited), confidence=1.0),
            await _note(store, "days", confidence=1.0),
        )
        asked: list[str] = []

        async def weigh(entry) -> bool:
            asked.append(entry.id)
            if len(asked) == 2:
                await _change(store, asked[0], change)
            return True

        publication = await _publish(
            store, [], kept=kept, evidence_confidence=RULE, counts_as_evidence=weigh
        )
        assert sorted(asked) == ["episode-1", "episode-2"]
        assert publication.replacement.confidence == 0.7
        # The revision that is cited can still be read, unless the entry was archived.
        hidden = 1 if change == "archived" else 0
        assert len(await _carried(store, publication.replacement)) == 2 - hidden
        assert publication.proposal.metadata.get(NOT_CARRIED, 0) == hidden

    _on_memory(request, tmp_path, body)


def test_one_revision_of_an_entry_counts_once(tmp_path, request) -> None:
    async def body(store) -> None:
        await _episode(store, "episode-1")
        records = [
            KnowledgeEvidence(
                id=f"record-{number}",
                entry_id="free",
                role=FOR,
                source_type="knowledge_revision",
                source_id="episode-1",
                source_uri=uri,
                source_revision="1",
                created_at=_EARLY,
            )
            for number, uri in enumerate((None, "https://example.com/episode"))
        ]
        await store.create_entry(
            _source("free", confidence=1.0), evidence=records, access_scope=_PRIVILEGED
        )
        kept = ("free", await _note(store, "days", confidence=1.0))
        publication = await _publish(store, [], kept=kept, evidence_confidence=RULE)
        assert publication.replacement.confidence == 0.7
        assert await _carried(store, publication.replacement) == [("supporting", "episode-1")]

    _on_memory(request, tmp_path, body)


@BACKENDS
@pytest.mark.parametrize(
    ("change", "scope", "error", "reason"),
    [
        ("deleted", _REVIEW_SCOPE, KnowledgeMaintenanceStale, "source_missing"),
        ("archived", _REVIEW_SCOPE, KnowledgeAccessDenied, None),
        ("archived", _PRIVILEGED, KnowledgeMaintenanceStale, "source_revision"),
        ("revised", _REVIEW_SCOPE, KnowledgeMaintenanceStale, "source_revision"),
    ],
)
def test_a_source_that_changed_since_the_plan_is_refused_as_such(
    backend, change, scope, error, reason, tmp_path, request
) -> None:
    async def body(store) -> None:
        cited = await _episode(store, "episode-1")
        kept = (await _note(store, "free", (AGAINST, *cited)), await _note(store, "days"))
        publish = KnowledgeMaintenanceProposalPublisher.publish

        async def after_a_change(self, *arguments):
            await _change(store, "free", change)
            return await publish(self, *arguments)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(KnowledgeMaintenanceProposalPublisher, "publish", after_a_change)
            with pytest.raises(error) as refused:
                await _publish(store, [], kept=kept, scope=scope)
        assert getattr(refused.value, "reason", None) == reason

    _run(backend, tmp_path, request, body)


def test_publishing_again_answers_with_what_was_stored(tmp_path, request) -> None:
    from cayu.knowledge import maintenance_persistence

    calls: list[tuple] = []
    publish = maintenance_persistence.KnowledgeMaintenanceProposalPublisher.publish

    async def body(store) -> None:
        cited = await _episode(store, "episode-1")
        kept = (await _note(store, "free", (AGAINST, *cited)), await _note(store, "days"))

        async def recorded(self, *arguments):
            calls.append((self, arguments))
            return await publish(self, *arguments)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                maintenance_persistence.KnowledgeMaintenanceProposalPublisher, "publish", recorded
            )
            first = await _publish(store, [], kept=kept)
        # The cited entry is archived meanwhile, so it wouldn't be carried over now.
        await store.transition_entry_status(
            "episode-1",
            expected_revision=1,
            access_scope=_PRIVILEGED,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
        )
        [(publisher, arguments)] = calls
        again = await publish(publisher, *arguments)
        assert again.replacement == first.replacement and again.receipt.replayed

    _on_memory(request, tmp_path, body)


def test_contradicting_evidence_and_its_digest_come_together(tmp_path, request) -> None:
    async def body(store) -> None:
        cited = await _episode(store, "episode-1")
        kept = (await _note(store, "free", (AGAINST, *cited)), await _note(store, "days"))
        publication = await _publish(store, [], kept=kept)
        entry, proposal = publication.replacement, publication.proposal
        evidence = (
            await store.read_evidence(entry.id, access_scope=_REVIEW_SCOPE, **ALL_EVIDENCE)
        ).evidence
        chunks = await store.read_chunks(
            entry.id, access_scope=_REVIEW_SCOPE, max_chunks=100, max_bytes=100_000
        )

        def prepare(evidence, metadata) -> None:
            prepare_knowledge_maintenance_proposal_publication(
                entry,
                list(chunks),
                evidence=list(evidence),
                proposal=proposal.model_copy(update={"metadata": metadata}),
                accepted_plan=publication.accepted_plan,
                operation_id="operation",
            )

        metadata = dict(proposal.metadata)
        without = {key: value for key, value in metadata.items() if key != DIGEST}
        sources = [item for item in evidence if item.role is KnowledgeEvidenceRole.ORIGIN]
        prepare(evidence, metadata)
        prepare(sources, without)
        for wrong in (
            (evidence, without),
            (sources, metadata),
            (sources, {**without, DIGEST: None}),
            (evidence, {**metadata, DIGEST: "0" * 64}),
        ):
            with pytest.raises(ValueError, match="does not bind its contradicting evidence"):
                prepare(*wrong)

    _on_memory(request, tmp_path, body)


def test_a_store_refuses_a_proposal_whose_contradicting_evidence_is_gone(tmp_path, request) -> None:
    async def body(store) -> None:
        cited = await _episode(store, "episode-1")
        kept = (await _note(store, "free", (AGAINST, *cited)), await _note(store, "days"))
        publication = await _publish(store, [], kept=kept)
        with sqlite3.connect(tmp_path / "knowledge.db") as database:
            changed = 0
            for (table,) in database.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE '%evidence%'"
            ).fetchall():
                columns = {row[1] for row in database.execute(f"PRAGMA table_info({table})")}
                if {"entry_id", "role"} <= columns:
                    changed += database.execute(
                        f"DELETE FROM {table} WHERE entry_id = ? AND role = 'contradicting'",
                        (publication.replacement.id,),
                    ).rowcount
            assert changed == 1
        with pytest.raises(KnowledgeMaintenanceProposalPublicationConflict):
            await store.load_maintenance_proposal_publication(
                publication.proposal.id, access_scope=_PRIVILEGED
            )

    _run("sqlite", tmp_path, request, body)
