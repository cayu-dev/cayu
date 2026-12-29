"""Erasing a maintenance proposal's replacement for good, with every copy of its text."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.core.knowledge_maintenance_conformance import (
    _create_proposal_entries,
    maintenance_decision,
    maintenance_entry,
    maintenance_proposal,
)
from tests.core.test_knowledge_contradicting_evidence import with_store  # noqa: F401 - fixture
from tests.core.test_knowledge_maintenance_persistence import (
    _REVIEW_SCOPE,
    _accepted,
    _decision,
    _publisher,
)
from tests.core.test_knowledge_store_shared_conformance import (
    knowledge_store_case,  # noqa: F401 - the memory, SQLite and PostgreSQL stores fixture
)

from cayu.knowledge.erasure import erase_knowledge_entry
from cayu.knowledge.maintenance_contracts import (
    KnowledgeMaintenanceConflict,
    KnowledgeMaintenanceDecisionKind,
)
from cayu.knowledge.maintenance_governance import (
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
    KnowledgeMaintenanceGovernor,
)
from cayu.knowledge.maintenance_persistence import KnowledgeMaintenanceProposalPublicationConflict
from cayu.knowledge.records import KnowledgeRevisionConflict, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessDenied,
    KnowledgeReviewWorkflow,
    PostgresKnowledgeStore,
    SQLiteKnowledgeStore,
)
from cayu.storage._knowledge_maintenance_erasure_schema import PROPOSAL_TABLES

_SCOPE = KnowledgeAccessScope.privileged()
# What the replacement, the plan about it and the decision say, here and in the conformance
# module's proposals.
_TEXTS = (
    "retained in one reviewed replacement",
    "Reviewed consolidated fact",
    "Replacement claim supported by source",
    "retains every reviewed source claim",
    "relation maps to an exact source revision",
    "exact pending proposal and source evidence were reviewed",
)
_DIRECT_TEXTS = (
    "retains the reviewed source meaning",
    "references bounded external evidence identities",
    "proposal and its bounded evidence were reviewed",
)


def _direct_texts(proposal: Any) -> tuple[str, ...]:
    return (f"reviewed content for {proposal.replacement.entry_id}", *_DIRECT_TEXTS)


async def _held(store: Any) -> list[str]:
    """Every row of every table of the database, or every field of a memory store."""

    if isinstance(store, InMemoryKnowledgeStore):
        held = [repr(vars(store))]
    elif isinstance(store, SQLiteKnowledgeStore):
        rows = store._connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'cayu_%'"
        ).fetchall()
        held = [
            repr([tuple(row) for row in store._connection.execute(f"SELECT * FROM {name}")])
            for (name,) in rows
        ]
    else:
        held = []
        async with store._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT tablename FROM pg_tables "
                "WHERE schemaname = current_schema() AND tablename LIKE 'cayu_%' "
                "ORDER BY tablename"
            )
            for (name,) in await cur.fetchall():
                await cur.execute(f"SELECT to_jsonb(t)::text FROM {name} AS t")
                held.extend(sorted(f"{name} {row[0]}" for row in await cur.fetchall()))
            await conn.commit()
    return held


async def _texts_left(store: Any, texts: tuple[str, ...]) -> set[str]:
    held = await _held(store)
    return {text for text in texts if any(text in value for value in held)}


async def _drop_triggers(store: Any) -> None:
    if isinstance(store, SQLiteKnowledgeStore):
        for table in PROPOSAL_TABLES:
            store._connection.execute(f"DROP TRIGGER {table}_not_erased")
        return
    async with store._connection() as conn, conn.cursor() as cur:
        for table in PROPOSAL_TABLES:
            await cur.execute(f"DROP TRIGGER {table}_not_erased ON {table}")
        await conn.commit()


async def _erase(store: Any, entry_id: str, **options: Any) -> None:
    current = await store.get_entry(entry_id, access_scope=_SCOPE)
    await store.delete_entry(
        entry_id, expected_revision=current.revision, hard=True, access_scope=_SCOPE, **options
    )


async def _routed(store: Any, proposal_id: str) -> Any:
    return await KnowledgeMaintenanceGovernor(
        store, config=KnowledgeGovernanceConfig(mode=KnowledgeGovernanceMode.REVIEWED)
    ).govern(operation_id="route", proposal_id=proposal_id, access_scope=_REVIEW_SCOPE)


@pytest.mark.parametrize("decided", [None, "approve", "reject"])
def test_the_proposal_goes_with_its_replacement(with_store, decided) -> None:  # noqa: F811
    async def scenario(store: Any) -> None:
        planned = await _accepted(store, "erased")
        published = await _publisher(store).publish(*planned)
        kept = await _publisher(store).publish(*await _accepted(store, "kept"))
        proposal = published.proposal
        route = await _routed(store, proposal.id)
        kind = None if decided is None else KnowledgeMaintenanceDecisionKind(decided)
        decision = _decision(
            proposal, kind=kind or KnowledgeMaintenanceDecisionKind.REJECT, suffix="erased"
        )
        archived = []
        if kind is not None:
            receipt = await store.apply_maintenance_decision(
                proposal, decision, access_scope=_REVIEW_SCOPE
            )
            archived = receipt.archived_revisions
        assert await _texts_left(store, _TEXTS) == set(_TEXTS[: 5 if kind is None else 6])

        await _erase(store, published.replacement.id, erased_by="ana")

        assert await store.get_entry(published.replacement.id, access_scope=_SCOPE) is None
        assert await store.load_maintenance_proposal(proposal.id, access_scope=_SCOPE) is None
        assert (
            await store.load_maintenance_proposal_publication(proposal.id, access_scope=_SCOPE)
            is None
        )
        assert (
            await store.load_maintenance_governance_route(route.operation_id, access_scope=_SCOPE)
            is None
        )
        assert (
            await store.load_maintenance_decision(decision.operation_id, access_scope=_SCOPE)
            is None
        )
        assert (
            await store.load_maintenance_decision_receipt(
                decision.operation_id, access_scope=_SCOPE
            )
            is None
        )

        (erasure,) = await store.read_maintenance_erasures(
            entry_id=published.replacement.id, access_scope=_SCOPE
        )
        assert [erasure] == await store.read_maintenance_erasures(
            proposal_id=proposal.id, access_scope=_SCOPE
        )
        assert erasure.replacement == proposal.replacement
        assert list(erasure.sources) == proposal.sources
        assert (erasure.proposed_by, erasure.proposed_at) == (
            proposal.proposed_by,
            proposal.created_at,
        )
        assert erasure.decision is kind
        assert erasure.reviewer == (None if kind is None else "reviewer-1")
        assert erasure.decided_at == (None if kind is None else decision.decided_at)
        assert list(erasure.archived_sources) == archived
        assert bool(archived) is (decided == "approve")
        record = erasure.model_dump_json()
        assert proposal.fingerprint not in record
        assert decision.reason not in record

        # A retry of any step says that it was erased, and brings nothing back.
        with pytest.raises(KnowledgeMaintenanceProposalPublicationConflict) as publishing:
            await _publisher(store).publish(*planned)
        with pytest.raises(KnowledgeMaintenanceConflict) as deciding:
            await store.apply_maintenance_decision(proposal, decision, access_scope=_REVIEW_SCOPE)
        with pytest.raises(KnowledgeMaintenanceConflict) as routing:
            await store.record_maintenance_governance_route(
                route.authority, access_scope=_REVIEW_SCOPE
            )
        with pytest.raises(KnowledgeMaintenanceConflict) as reviewing:
            await KnowledgeReviewWorkflow(store, access_scope=_REVIEW_SCOPE).decide_maintenance(
                proposal, decision
            )
        with pytest.raises(KnowledgeMaintenanceConflict) as governing:
            await _routed(store, proposal.id)
        refusals = (publishing, deciding, routing, reviewing, governing)
        assert {refused.value.reason for refused in refusals} == {"proposal_erased"}
        assert await store.get_entry(published.replacement.id, access_scope=_SCOPE) is None

        # What the approval did to the sources stays, and so does the other proposal.
        for source in proposal.sources:
            expected = KnowledgeStatus.ARCHIVED if archived else KnowledgeStatus.ACTIVE
            assert (await store.get_entry(source.entry_id, access_scope=_SCOPE)).status is expected
        loaded = await store.load_maintenance_proposal_publication(
            kept.proposal.id, access_scope=_SCOPE
        )
        assert loaded.proposal == kept.proposal
        assert (
            await store.read_maintenance_erasures(proposal_id=kept.proposal.id, access_scope=_SCOPE)
            == []
        )
        await _erase(store, kept.replacement.id)
        assert await _texts_left(store, _TEXTS) == set()

    with_store(scenario, None)


def test_the_erasure_says_which_sources_may_hold_the_text(with_store) -> None:  # noqa: F811
    async def scenario(store: Any) -> None:
        published = await _publisher(store).publish(*await _accepted(store, "told"))
        proposal = published.proposal
        receipt = await store.apply_maintenance_decision(
            proposal,
            _decision(proposal, kind=KnowledgeMaintenanceDecisionKind.APPROVE, suffix="told"),
            access_scope=_REVIEW_SCOPE,
        )
        entry_id = published.replacement.id
        revision = (await store.get_entry(entry_id, access_scope=_SCOPE)).revision
        for entry_erased in (True, False):
            result = await erase_knowledge_entry(
                store, entry_id, expected_revision=revision, notices=None, access_scope=_SCOPE
            )
            assert result.entry_erased is entry_erased
            (erased,) = result.proposals
            assert erased.proposal_id == proposal.id
            assert list(erased.archived_sources) == receipt.archived_revisions
            assert await _texts_left(store, _TEXTS) == set()
        source = await store.get_entry(proposal.sources[0].entry_id, access_scope=_SCOPE)
        result = await erase_knowledge_entry(
            store, source.id, expected_revision=source.revision, notices=None, access_scope=_SCOPE
        )
        assert result.entry_erased and result.proposals == ()

    with_store(scenario, None)


@pytest.mark.parametrize("decided", ["approve", "reject"])
def test_a_proposal_decided_without_being_published_goes_too(with_store, decided) -> None:  # noqa: F811
    async def scenario(store: Any) -> None:
        proposal = maintenance_proposal("direct")
        await _create_proposal_entries(store, proposal)
        decision = maintenance_decision(
            proposal, operation_id="direct", kind=KnowledgeMaintenanceDecisionKind(decided)
        )
        await store.apply_maintenance_decision(proposal, decision)
        texts = _direct_texts(proposal)
        assert await _texts_left(store, texts) == set(texts)

        await _erase(store, proposal.replacement.entry_id)

        assert await store.load_maintenance_proposal(proposal.id) is None
        assert await store.load_maintenance_decision("direct") is None
        (erasure,) = await store.read_maintenance_erasures(proposal_id=proposal.id)
        assert erasure.decision_operation_id == "direct"
        with pytest.raises(KnowledgeMaintenanceConflict) as refused:
            await store.apply_maintenance_decision(proposal, decision)
        assert refused.value.reason == "proposal_erased"
        assert await _texts_left(store, texts) == set()

    with_store(scenario)


@pytest.mark.parametrize(
    ("decided", "archived"), [("approve", False), ("reject", False), ("reject", True)]
)
def test_a_proposal_that_outlived_its_replacement_is_erased(
    with_store,  # noqa: F811
    decided: str,
    archived: bool,
) -> None:
    """Pruning takes an expired replacement that was decided without being published."""

    elsewhere = KnowledgeAccessScope.for_namespace("project:elsewhere", include_expired=True)
    expiry = datetime.now(UTC) + timedelta(days=1)

    async def scenario(store: Any) -> None:
        proposal = maintenance_proposal("pruned")
        entry_id = proposal.replacement.entry_id
        await store.create_entry(
            maintenance_entry(entry_id, status=KnowledgeStatus.PENDING).model_copy(
                update={"expires_at": expiry}
            ),
            access_scope=_SCOPE,
        )
        for source in proposal.sources:
            await store.create_entry(
                maintenance_entry(source.entry_id, status=KnowledgeStatus.ACTIVE),
                access_scope=_SCOPE,
            )
        decision = maintenance_decision(
            proposal, operation_id="pruned", kind=KnowledgeMaintenanceDecisionKind(decided)
        )
        await store.apply_maintenance_decision(proposal, decision, access_scope=_SCOPE)
        replacement = await store.get_entry(entry_id, access_scope=_SCOPE)
        if archived:
            replacement = await store.transition_entry_status(
                entry_id,
                expected_revision=replacement.revision,
                from_status=replacement.status,
                to_status=KnowledgeStatus.ARCHIVED,
                access_scope=_SCOPE,
            )
        pruned = replacement.revision
        texts = _direct_texts(proposal)
        assert await _texts_left(store, texts) == set(texts)
        assert await store.prune_expired(now=expiry + timedelta(days=1), access_scope=_SCOPE) == 1

        async def erase(revision: int, scope: KnowledgeAccessScope) -> Any:
            return await erase_knowledge_entry(
                store,
                entry_id,
                expected_revision=revision,
                notices=None,
                erased_by="ana",
                access_scope=scope,
            )

        with pytest.raises(KnowledgeRevisionConflict):
            await erase(pruned + 1, _SCOPE)
        with pytest.raises(KnowledgeAccessDenied):
            await erase(pruned, elsewhere)
        assert await store.load_maintenance_decision("pruned", access_scope=_SCOPE) == decision

        for _ in range(2):
            result = await erase(pruned, _SCOPE)
            assert result.entry_erased is False
            assert [erased.proposal_id for erased in result.proposals] == [proposal.id]
            assert await _texts_left(store, texts) == set()
        assert await store.load_maintenance_decision("pruned", access_scope=_SCOPE) is None
        (removal,) = await store.read_removals(entry_id, access_scope=_SCOPE)
        assert removal.erased_by == "ana"
        with pytest.raises(KnowledgeMaintenanceConflict) as refused:
            await store.apply_maintenance_decision(proposal, decision, access_scope=_SCOPE)
        assert refused.value.reason == "proposal_erased"

    with_store(scenario, None)


def _seeing(*statuses: KnowledgeStatus) -> KnowledgeAccessScope:
    return _SCOPE.model_copy(update={"allowed_statuses": list(statuses)})


async def _damage_the_decision(store: Any) -> None:
    if isinstance(store, InMemoryKnowledgeStore):
        store._maintenance_receipts.clear()
    elif isinstance(store, SQLiteKnowledgeStore):
        store._connection.execute(
            "UPDATE cayu_knowledge_maintenance_decisions SET receipt_json = '{}'"
        )
        store._connection.commit()
    else:
        async with store._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "UPDATE cayu_knowledge_maintenance_decisions SET receipt = '{}'::jsonb"
            )
            await conn.commit()


@pytest.mark.parametrize("state", ["there", "pruned", "archived and pruned", "approved and pruned"])
def test_a_refused_erasure_changes_nothing(with_store, state) -> None:  # noqa: F811
    expiry = datetime.now(UTC) + timedelta(days=1)
    pending, active, archived = (
        KnowledgeStatus.PENDING,
        KnowledgeStatus.ACTIVE,
        KnowledgeStatus.ARCHIVED,
    )

    async def scenario(store: Any) -> None:
        proposal = maintenance_proposal("refused")
        entry_id = proposal.replacement.entry_id
        for reference in (proposal.replacement, *proposal.sources):
            replaces = reference == proposal.replacement
            await store.create_entry(
                maintenance_entry(
                    reference.entry_id, status=pending if replaces else active
                ).model_copy(update={"expires_at": expiry if replaces else None}),
                access_scope=_SCOPE,
            )
        decision = maintenance_decision(
            proposal, operation_id="refused", kind=KnowledgeMaintenanceDecisionKind.REJECT
        )
        await store.apply_maintenance_decision(proposal, decision, access_scope=_SCOPE)
        # The rejection leaves the entry pending, so it can still be archived or approved.
        if state == "archived and pruned":
            await store.transition_entry_status(
                entry_id,
                expected_revision=1,
                from_status=pending,
                to_status=archived,
                access_scope=_SCOPE,
            )
        elif state == "approved and pruned":
            await KnowledgeReviewWorkflow(store, access_scope=_SCOPE).approve(
                entry_id,
                operation_id="approved",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )
        current = await store.get_entry(entry_id, access_scope=_SCOPE)
        if state != "there":
            pruned = await store.prune_expired(now=expiry, access_scope=_SCOPE)
            assert pruned == 1

        async def refused(error: type[Exception], revision: int, scope: Any = _SCOPE) -> None:
            before = await _held(store)
            with pytest.raises(error):
                await erase_knowledge_entry(
                    store,
                    entry_id,
                    expected_revision=revision,
                    notices=None,
                    erased_by="ana",
                    access_scope=scope,
                )
            assert await _held(store) == before

        elsewhere = KnowledgeAccessScope.for_namespace("project:elsewhere", include_expired=True)
        hidden_from = {
            "there": [_seeing(active)],
            "pruned": [_seeing(active)],
            # The first sees the proposal and not the removal, the second the reverse.
            "archived and pruned": [_seeing(pending, active), _seeing(archived)],
            "approved and pruned": [_seeing(pending)],
        }[state]
        for scope in (elsewhere, *hidden_from):
            await refused(KnowledgeAccessDenied, current.revision, scope)
            # Not even that the revision is another one.
            await refused(KnowledgeAccessDenied, current.revision + 1, scope)
        await refused(KnowledgeRevisionConflict, current.revision + 1)
        if current.revision > 1:
            await refused(KnowledgeRevisionConflict, 1)

        undamaged = await store.load_maintenance_decision("refused", access_scope=_SCOPE)
        assert undamaged == decision
        await _damage_the_decision(store)
        await refused(KnowledgeMaintenanceConflict, current.revision)

    with_store(scenario, None)


def test_an_erasure_of_what_the_scope_cannot_know_changes_nothing(with_store) -> None:  # noqa: F811
    async def scenario(store: Any) -> None:
        await store.create_entry(
            maintenance_entry("gone", status=KnowledgeStatus.ARCHIVED), access_scope=_SCOPE
        )
        await _erase(store, "gone")
        for entry_id, scope, refusal in (
            ("never", _SCOPE, KeyError),
            ("gone", _seeing(KnowledgeStatus.ACTIVE), KnowledgeAccessDenied),
        ):
            before = await _held(store)
            with pytest.raises(refusal):
                await erase_knowledge_entry(
                    store,
                    entry_id,
                    expected_revision=1,
                    notices=None,
                    erased_by="ana",
                    access_scope=scope,
                )
            assert await _held(store) == before

    with_store(scenario, None)


def test_the_database_refuses_an_older_binary_too(
    with_store,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One that is compatible, but knows nothing of the table of erased proposals."""

    async def scenario(store: Any) -> None:
        if isinstance(store, InMemoryKnowledgeStore):
            pytest.skip("No other process shares the memory store.")
        planned = await _accepted(store, "older")
        published = await _publisher(store).publish(*planned)
        await _erase(store, published.replacement.id)
        direct = maintenance_proposal("older-direct")
        for reference in (direct.replacement, *direct.sources):
            status = (
                KnowledgeStatus.PENDING
                if reference == direct.replacement
                else KnowledgeStatus.ACTIVE
            )
            await store.create_entry(
                maintenance_entry(reference.entry_id, status=status), access_scope=_SCOPE
            )
        decision = maintenance_decision(
            direct, operation_id="older", kind=KnowledgeMaintenanceDecisionKind.REJECT
        )
        await store.apply_maintenance_decision(direct, decision, access_scope=_SCOPE)
        await _erase(store, direct.replacement.entry_id)

        monkeypatch.setattr(
            SQLiteKnowledgeStore,
            "_maintenance_proposal_was_erased_unlocked",
            lambda *_args, **_options: False,
        )

        async def unknown(*_args: Any, **_options: Any) -> bool:
            return False

        monkeypatch.setattr(PostgresKnowledgeStore, "_maintenance_proposal_was_erased", unknown)
        with pytest.raises(Exception, match="proposal_erased"):
            await _publisher(store).publish(*planned)
        assert await store.get_entry(published.replacement.id, access_scope=_SCOPE) is None
        await store.create_entry(
            maintenance_entry(direct.replacement.entry_id, status=KnowledgeStatus.PENDING),
            access_scope=_SCOPE,
        )
        with pytest.raises(Exception, match="proposal_erased"):
            await store.apply_maintenance_decision(direct, decision, access_scope=_SCOPE)
        assert await store.load_maintenance_decision("older", access_scope=_SCOPE) is None
        await _erase(store, direct.replacement.entry_id)
        assert await _texts_left(store, _TEXTS + _direct_texts(direct)) == set()

        # Even if the text comes back, it can be erased again.
        await _drop_triggers(store)
        again = await _publisher(store).publish(*planned)
        assert again.proposal.id == published.proposal.id
        assert await _texts_left(store, _TEXTS) == set(_TEXTS[:5])
        await _erase(store, again.replacement.id)
        assert await _texts_left(store, _TEXTS) == set()
        (erasure,) = await store.read_maintenance_erasures(
            entry_id=again.replacement.id, access_scope=_SCOPE
        )
        assert erasure.proposal_id == again.proposal.id

    with_store(scenario, None)


def test_only_who_could_see_the_proposal_sees_that_it_was_erased(with_store) -> None:  # noqa: F811
    elsewhere = KnowledgeAccessScope.for_namespace("project:elsewhere")

    async def scenario(store: Any) -> None:
        published = await _publisher(store).publish(*await _accepted(store, "hidden"))
        proposal = published.proposal
        entry_id = published.replacement.id
        with pytest.raises(KnowledgeAccessDenied):
            await store.delete_entry(
                entry_id, expected_revision=1, hard=True, access_scope=elsewhere
            )
        assert await store.load_maintenance_proposal(proposal.id, access_scope=_SCOPE) is not None
        await _erase(store, entry_id)
        assert (
            await store.read_maintenance_erasures(entry_id=entry_id, access_scope=elsewhere) == []
        )
        assert await store.read_maintenance_erasures(entry_id=entry_id, access_scope=_REVIEW_SCOPE)
        with pytest.raises(KnowledgeAccessDenied):
            await store.apply_maintenance_decision(
                proposal,
                _decision(proposal, kind=KnowledgeMaintenanceDecisionKind.REJECT, suffix="hidden"),
                access_scope=elsewhere,
            )
        for keys in ({}, {"entry_id": entry_id, "proposal_id": proposal.id}):
            with pytest.raises(ValueError, match="either"):
                await store.read_maintenance_erasures(**keys, access_scope=_SCOPE)

    with_store(scenario, None)


def test_no_text_of_the_proposal_is_left_in_a_sqlite_file(tmp_path: Path) -> None:
    path = tmp_path / "cayu.db"

    def left() -> list[str]:
        with sqlite3.connect(path) as connection:
            assert connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        connection.close()
        data = path.read_bytes()
        return [text for text in _TEXTS if text.encode() in data]

    async def scenario() -> None:
        store = SQLiteKnowledgeStore(path)
        published = await _publisher(store).publish(*await _accepted(store, "bytes"))
        await store.apply_maintenance_decision(
            published.proposal,
            _decision(
                published.proposal, kind=KnowledgeMaintenanceDecisionKind.APPROVE, suffix="bytes"
            ),
            access_scope=_REVIEW_SCOPE,
        )
        assert left() == list(_TEXTS)
        await _erase(store, published.replacement.id)
        assert left() == []
        await store.close()

    asyncio.run(scenario())
