"""What erasing a knowledge entry would remove and leave, said before anything goes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.core.knowledge_maintenance_conformance import (
    maintenance_decision,
    maintenance_entry,
    maintenance_proposal,
)
from tests.core.test_knowledge_contradicting_evidence import with_store  # noqa: F401 - fixture
from tests.core.test_knowledge_maintenance_persistence import _accepted, _publisher
from tests.core.test_knowledge_store_shared_conformance import (
    knowledge_store_case,  # noqa: F401 - the memory, SQLite and PostgreSQL stores fixture
)

from cayu.knowledge.erasure import erase_knowledge_entry, preview_knowledge_erasure
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceDecisionKind
from cayu.knowledge.records import (
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.relations import KnowledgeRelation, KnowledgeRelationKind
from cayu.knowledge.scopes import KnowledgeAccessDenied, KnowledgeAccessScope
from cayu.notices import InMemoryNoticeStore

_ALL = KnowledgeAccessScope.privileged()
#: What an application's Agents recall with: kept entries only.
_KEPT = KnowledgeAccessScope(allowed_namespaces=["mine"])


def _note(entry_id: str, namespace: str = "mine", **fields: Any) -> Any:
    entry = KnowledgeEntry(id=entry_id, text="A fact.", namespace=namespace, **fields)
    return entry, [
        KnowledgeChunk(id=f"{entry_id}-1", entry_id=entry_id, text="A fact.", chunk_index=0)
    ]


def _relation(subject: str, object_: str) -> KnowledgeRelation:
    return KnowledgeRelation(
        id=f"{subject}-{object_}",
        subject=KnowledgeRevisionRef(entry_id=subject, revision=1),
        object=KnowledgeRevisionRef(entry_id=object_, revision=1),
        kind=KnowledgeRelationKind.DERIVED_FROM,
        created_by="ana",
    )


def test_it_counts_what_goes_and_names_what_stays(with_store) -> None:  # noqa: F811
    async def scenario(store: Any) -> None:
        notices = InMemoryNoticeStore()
        entry, chunks = _note("note", source_type="tool", source_id="session-1")
        await store.create_entry(
            entry,
            chunks=chunks,
            evidence=[
                KnowledgeEvidence(
                    id="note-origin",
                    entry_id="note",
                    source_type="web",
                    source_id="page",
                    source_revision="7",
                )
            ],
            access_scope=_ALL,
        )
        await store.create_entry(*_note("linked"), access_scope=_ALL)
        await store.create_entry(*_note("hidden", "theirs"), access_scope=_ALL)
        await store.publish_relations(
            [_relation("note", "linked"), _relation("hidden", "note")],
            operation_id="link",
            access_scope=_ALL,
        )
        await store.transition_entry_status(
            "note",
            expected_revision=1,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
            access_scope=_ALL,
        )
        await raise_knowledge_flag(
            notices,
            KnowledgeRevisionRef(entry_id="note", revision=1),
            "open",
            "Look",
            store_id=await store.read_store_identity(),
        )

        # Agents don't read an archived entry, but it holds the text, so a host can erase it.
        with pytest.raises(KeyError):
            await preview_knowledge_erasure(store, "note", notices=notices, access_scope=_KEPT)
        shown = await preview_knowledge_erasure(
            store, "note", notices=notices, access_scope=_KEPT, every_status=True
        )
        held = shown.footprint
        assert held.entry is not None and held.entry.status is KnowledgeStatus.ARCHIVED
        assert (shown.revision, shown.flags, shown.removals) == (2, 1, [])
        assert (held.revisions, held.evidence, held.relations) == (2, 2, 2)
        assert held.chunks >= 1
        assert held.linked_entry_ids == ["linked"]
        assert held.source_session_ids == ["session-1"]
        assert (shown.proposals, held.source_of) == ((), [])
        outside = KnowledgeAccessScope(allowed_namespaces=["theirs"])
        with pytest.raises(KeyError):
            await preview_knowledge_erasure(
                store, "note", notices=notices, access_scope=outside, every_status=True
            )
        for wrong in ({"access_scope": outside, "every_status": True}, {"access_scope": _KEPT}):
            with pytest.raises(KnowledgeAccessDenied):
                await erase_knowledge_entry(
                    store, "note", expected_revision=2, notices=notices, **wrong
                )
        assert await store.get_entry("note", access_scope=_ALL) is not None

        async def erase() -> Any:
            return await erase_knowledge_entry(
                store,
                "note",
                expected_revision=shown.revision,
                notices=notices,
                access_scope=_KEPT,
                every_status=True,
                erased_by="ana",
            )

        assert (await erase()).flags_erased == 1
        after = await preview_knowledge_erasure(
            store, "note", notices=notices, access_scope=_KEPT, every_status=True
        )
        assert after.footprint.entry is None and (after.revision, after.flags) == (2, 0)
        assert after.sha256 == f"gone-{after.footprint.removal_sequence}"
        assert after.footprint.revisions == 0
        assert [removal.erased_by for removal in after.removals] == ["ana"]
        assert not (await erase()).entry_erased

    with_store(scenario, None)


def test_a_plainly_deleted_or_expired_entry_can_still_be_erased(with_store) -> None:  # noqa: F811
    async def scenario(store: Any) -> None:
        past = datetime.now(UTC) - timedelta(days=1)
        await store.create_entry(*_note("deleted"), access_scope=_KEPT)
        await store.delete_entry("deleted", expected_revision=1, access_scope=_KEPT)
        await store.create_entry(*_note("expired", expires_at=past), access_scope=_ALL)
        for entry_id, revision in (("deleted", 2), ("expired", 1)):
            erased = await erase_knowledge_entry(
                store,
                entry_id,
                expected_revision=revision,
                notices=None,
                access_scope=_KEPT,
                every_status=True,
            )
            assert erased.entry_erased
        with pytest.raises(ValueError, match="hard=True"):
            await store.delete_entry(
                "deleted", expected_revision=2, access_scope=_KEPT, every_status=True
            )

    with_store(scenario, None)


def test_maintenance_proposals_that_name_the_entry_are_listed(with_store) -> None:  # noqa: F811
    async def scenario(store: Any) -> None:
        request, routing, planning = await _accepted(store, "erase")
        published = await _publisher(store).publish(request, routing, planning)
        proposal = published.proposal
        entry_id = proposal.replacement.entry_id

        async def preview() -> Any:
            return await preview_knowledge_erasure(store, entry_id, notices=None, access_scope=_ALL)

        replacement = await preview()
        assert replacement.footprint.entry is not None and replacement.erased_proposals == ()
        (goes,) = replacement.proposals
        assert (goes.proposal_id, list(goes.sources)) == (proposal.id, proposal.sources)
        # It sees the entry and not the sources, so it isn't told of the proposal.
        pending = _ALL.model_copy(update={"allowed_statuses": [KnowledgeStatus.PENDING]})
        hidden = await preview_knowledge_erasure(
            store, entry_id, notices=None, access_scope=pending
        )
        assert hidden.footprint.entry is not None and hidden.proposals == ()
        source = await preview_knowledge_erasure(
            store, "erase-source-00", notices=None, access_scope=_ALL
        )
        assert source.footprint.derived_entry_ids == [entry_id]
        assert source.footprint.source_of == [proposal.id]
        assert source.proposals == ()

        result = await erase_knowledge_entry(
            store, entry_id, expected_revision=1, notices=None, access_scope=_ALL
        )
        assert [one.proposal_id for one in result.proposals] == [proposal.id]
        erased = await preview()
        assert (erased.footprint.entry, erased.proposals) == (None, ())
        assert erased.erased_proposals == result.proposals

    with_store(scenario, None)


def test_a_proposal_left_by_a_pruned_replacement_is_listed(with_store) -> None:  # noqa: F811
    """``every_status`` reaches it, and nothing outside the scope's namespace does."""

    expiry = datetime.now(UTC) + timedelta(days=1)

    async def scenario(store: Any) -> None:
        proposal = maintenance_proposal("left")
        entry_id = proposal.replacement.entry_id
        for reference in (proposal.replacement, *proposal.sources):
            replaces = reference == proposal.replacement
            await store.create_entry(
                maintenance_entry(
                    reference.entry_id,
                    status=KnowledgeStatus.PENDING if replaces else KnowledgeStatus.ACTIVE,
                ).model_copy(update={"expires_at": expiry if replaces else None}),
                access_scope=_ALL,
            )
        decision = maintenance_decision(
            proposal, operation_id="left", kind=KnowledgeMaintenanceDecisionKind.REJECT
        )
        await store.apply_maintenance_decision(proposal, decision, access_scope=_ALL)
        assert await store.prune_expired(now=expiry, access_scope=_ALL) == 1

        active = KnowledgeAccessScope.for_namespace("project:cayu")
        elsewhere = KnowledgeAccessScope.for_namespace("project:elsewhere")
        with pytest.raises(KnowledgeAccessDenied):
            await store.read_proposals_to_erase(entry_id, access_scope=active)
        with pytest.raises(KeyError):
            await preview_knowledge_erasure(
                store, entry_id, notices=None, access_scope=elsewhere, every_status=True
            )
        left = await preview_knowledge_erasure(
            store, entry_id, notices=None, access_scope=active, every_status=True
        )
        assert left.footprint.entry is None
        assert [one.proposal_id for one in left.proposals] == [proposal.id]
        assert await store.load_maintenance_decision("left", access_scope=_ALL) == decision

        result = await erase_knowledge_entry(
            store,
            entry_id,
            expected_revision=left.revision,
            notices=None,
            access_scope=active,
            every_status=True,
        )
        assert (result.entry_erased, len(result.proposals)) == (False, 1)
        assert await store.load_maintenance_decision("left", access_scope=_ALL) is None
        assert (
            await store.read_proposals_to_erase(entry_id, access_scope=active, every_status=True)
            == []
        )

    with_store(scenario, None)
