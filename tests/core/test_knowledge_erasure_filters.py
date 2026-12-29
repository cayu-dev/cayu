"""An erasure looks at less than its store sees: one namespace, or some labels.

Whoever reviews one part of a store must neither be told of nor erase what is in another, also
when an entry under the same id was there before or after. The filter is asked where the entry
is deleted, for every state the id can be in.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.core.knowledge_maintenance_conformance import (
    maintenance_decision,
    maintenance_entry,
    maintenance_proposal,
)
from tests.core.test_knowledge_erasure_places import (
    _ALL,
    _WORD,
    _Stores,
    stores,  # noqa: F401 - the three stores
)

from cayu.knowledge._erasure_view import knowledge_erasure_view
from cayu.knowledge.erasure import erase_knowledge_entry
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceDecisionKind
from cayu.knowledge.records import (
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.relations import KnowledgeRelation, KnowledgeRelationKind
from cayu.knowledge.scopes import KnowledgeAccessDenied
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

_NOTE = "note"
_EXPIRY = datetime.now(UTC) + timedelta(days=30)
_OURS: dict[str, Any] = {"namespace": "project:cayu", "labels": {"project": "cayu"}}
_FILTERS: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    # What limits the review, and where an entry is that it must not reach.
    "namespace": ({"namespace": "project:cayu"}, {**_OURS, "namespace": "project:other"}),
    "labels": ({"labels": {"project": "cayu"}}, {**_OURS, "labels": {"project": "other"}}),
}
_Step = Callable[[_Stores, dict[str, Any]], Awaitable[None]]


async def _keep(stores: _Stores, where: dict[str, Any]) -> None:  # noqa: F811
    """An entry that a person kept, at revision 2, with a receipt that repeats it and a flag."""

    knowledge = stores.knowledge
    await knowledge.create_entry(
        KnowledgeEntry(
            id=_NOTE,
            text=f"The {_WORD} flew in {where['namespace']}.",
            status=KnowledgeStatus.PENDING,
            expires_at=_EXPIRY,
            **where,
        )
    )
    stores.kept = getattr(stores, "kept", 0) + 1
    await KnowledgeReviewWorkflow(knowledge, access_scope=_ALL).approve(
        _NOTE,
        operation_id=f"keep-{stores.kept}",
        reviewer_identity="ana",
        reviewer_version="1",
    )
    await raise_knowledge_flag(
        stores.notices,
        KnowledgeRevisionRef(entry_id=_NOTE, revision=2),
        "disputed",
        f"No {_WORD} here",
        store_id=await knowledge.read_store_identity(),
    )


async def _prune(stores: _Stores, where: dict[str, Any]) -> None:  # noqa: F811
    await _keep(stores, where)
    assert await stores.knowledge.prune_expired(now=_EXPIRY, access_scope=_ALL) == 1


async def _delete(stores: _Stores, where: dict[str, Any]) -> None:  # noqa: F811
    """As a call that was cut short leaves it: the entry is gone and its flag isn't."""

    await _keep(stores, where)
    await stores.knowledge.delete_entry(_NOTE, expected_revision=2, hard=True)


async def _erase(stores: _Stores, limits: dict[str, Any], sha256: str | None) -> Any:  # noqa: F811
    return await erase_knowledge_entry(
        stores.knowledge,
        _NOTE,
        expected_revision=2,
        expected_sha256=sha256,
        notices=stores.notices,
        access_scope=_ALL,
        every_status=True,
        **limits,
    )


async def _view(stores: _Stores, limits: dict[str, Any], entry_id: str = _NOTE) -> dict[str, Any]:  # noqa: F811
    return await knowledge_erasure_view(
        stores.knowledge,
        entry_id,
        notices=stores.notices,
        sessions=stores.sessions,
        work_contexts=None,
        access_scope=_ALL,
        redact=lambda value: value,
        **limits,
    )


def _run(stores: _Stores, scenario: Callable[[], Awaitable[None]]) -> None:  # noqa: F811
    async def run() -> None:
        await stores.open()
        try:
            await scenario()
        finally:
            await stores.close()

    asyncio.run(run())


@pytest.mark.parametrize("limit", _FILTERS)
@pytest.mark.parametrize("last", [_keep, _prune, _delete])
@pytest.mark.parametrize("first", [None, _prune, _delete])
def test_only_the_latest_entry_under_an_id_counts(
    stores: _Stores,  # noqa: F811
    first: _Step | None,
    last: _Step,
    limit: str,
) -> None:
    """One that was elsewhere before doesn't keep ours from being erased, and one of ours that
    was there before doesn't let anybody erase what is elsewhere now."""

    limits, theirs = _FILTERS[limit]

    async def scenario() -> None:
        async def before(where: dict[str, Any], other: dict[str, Any]) -> None:
            if first is not None:
                await first(stores, where)
                # The id is free again only when nothing of the pruned one is left.
                await erase_knowledge_entry(
                    stores.knowledge,
                    _NOTE,
                    expected_revision=2,
                    notices=stores.notices,
                    access_scope=_ALL,
                    every_status=True,
                )
            await last(stores, other)

        await before(_OURS, theirs)
        held = await stores.holders()
        assert held
        with pytest.raises((KeyError, KnowledgeAccessDenied)):
            await _view(stores, limits)
        shown = await _view(stores, {})
        for sha256 in (None, shown["sha256"], "0" * 64):
            with pytest.raises(KnowledgeAccessDenied):
                await _erase(stores, limits, sha256)
        assert await stores.holders() == held

        # Without the limit it can go, and then ours can come under the same id.
        await _erase(stores, {}, shown["sha256"])
        assert await stores.holders() == {}
        await before(theirs, _OURS)
        view = await _view(stores, limits)
        assert view["erased"] is (last is not _keep) and view["removes"]["flags"] == 1
        assert view["removes"]["activation_receipts"] == (0 if last is _delete else 1)
        await _erase(stores, limits, view["sha256"])
        assert await stores.holders() == {}
        assert not any((await _view(stores, limits))["removes"].values())

    _run(stores, scenario)


@pytest.mark.parametrize("shown_live", [False, True])
def test_a_later_pruned_entry_isnt_the_one_that_was_shown(
    stores: _Stores,  # noqa: F811
    shown_live: bool,
) -> None:
    """Both are gone, at the same revision and in the same place."""

    async def scenario() -> None:
        await (_keep if shown_live else _prune)(stores, _OURS)
        shown = await _view(stores, {})
        assert shown["erased"] is not shown_live
        await _erase(stores, {}, shown["sha256"])
        # A repeated call finishes, and finds nothing left.
        assert (await _erase(stores, {}, shown["sha256"])).flags_erased == 0
        await _prune(stores, _OURS)
        held = await stores.holders()
        with pytest.raises(KnowledgeRevisionConflict) as refused:
            await _erase(stores, {}, shown["sha256"])
        assert refused.value.recreated and await stores.holders() == held

    _run(stores, scenario)


async def _add(stores: _Stores, text: str) -> None:  # noqa: F811
    """Added directly, so it has no receipt or proposal that a prune would leave."""

    await stores.knowledge.create_entry(
        KnowledgeEntry(id=_NOTE, text=text, expires_at=_EXPIRY, **_OURS)
    )
    await raise_knowledge_flag(
        stores.notices,
        KnowledgeRevisionRef(entry_id=_NOTE, revision=1),
        "disputed",
        f"No {_WORD} here",
        store_id=await stores.knowledge.read_store_identity(),
    )


async def _erase_added(stores: _Stores, sha256: str) -> Any:  # noqa: F811
    return await erase_knowledge_entry(
        stores.knowledge,
        _NOTE,
        expected_revision=1,
        expected_sha256=sha256,
        notices=stores.notices,
        access_scope=_ALL,
        every_status=True,
    )


def test_a_digest_finishes_its_own_erasure_and_no_later_entrys(
    stores: _Stores,  # noqa: F811
) -> None:
    async def refused(*digests: str) -> None:
        for sha256 in digests:
            with pytest.raises(KnowledgeRevisionConflict) as raised:
                await _erase_added(stores, sha256)
            assert raised.value.recreated
        assert (await _view(stores, {}))["removes"]["flags"] == 1

    async def prune() -> None:
        assert await stores.knowledge.prune_expired(now=_EXPIRY, access_scope=_ALL) == 1

    async def scenario() -> None:
        await _add(stores, "The first.")
        first = (await _view(stores, {}))["sha256"]
        await stores.knowledge.delete_entry(_NOTE, expected_revision=1, hard=True)
        # The erasure that was cut short is finished with the digest it began with.
        assert (await _erase_added(stores, first)).flags_erased == 1

        await _add(stores, "The second.")
        await refused(first)
        await prune()
        await refused(first)
        second = (await _view(stores, {}))["sha256"]
        await _add(stores, "The third.")
        await refused(first, second)
        await prune()
        await refused(first, second)

        # What a new preview shows goes, and then nothing is left for anybody.
        third = (await _view(stores, {}))["sha256"]
        assert (await _erase_added(stores, third)).flags_erased == 1
        assert (await _erase_added(stores, third)).flags_erased == 0

    _run(stores, scenario)


@pytest.mark.parametrize("again", ["digest", "preview"])
def test_an_unfinished_erasure_is_finished_by_either_caller(
    stores: _Stores,  # noqa: F811
    again: str,
) -> None:
    async def scenario() -> None:
        await _add(stores, "The first.")
        first = (await _view(stores, {}))["sha256"]
        await stores.knowledge.delete_entry(_NOTE, expected_revision=1, hard=True)
        # Somebody else looks before the first caller comes back.
        second = (await _view(stores, {}))["sha256"]
        order = (first, second) if again == "digest" else (second, first)
        assert [(await _erase_added(stores, one)).flags_erased for one in order] == [1, 0]

    _run(stores, scenario)


def test_what_a_prune_left_of_a_proposal_stays_for_another_review(stores: _Stores) -> None:  # noqa: F811
    proposal = maintenance_proposal("left")
    entry_id = proposal.replacement.entry_id

    async def scenario() -> None:
        knowledge = stores.knowledge
        replacement = maintenance_entry(entry_id, status=KnowledgeStatus.PENDING)
        await knowledge.create_entry(replacement.model_copy(update={"expires_at": _EXPIRY}))
        source = maintenance_entry(proposal.sources[0].entry_id, status=KnowledgeStatus.ACTIVE)
        await knowledge.create_entry(source)
        decision = maintenance_decision(
            proposal, operation_id="drop", kind=KnowledgeMaintenanceDecisionKind.REJECT
        )
        await knowledge.apply_maintenance_decision(proposal, decision)
        await knowledge.prune_expired(now=_EXPIRY, access_scope=_ALL)
        shown = await _view(stores, _OURS, entry_id)
        assert shown["removes"]["maintenance_proposals"] == [proposal.id]

        async def erase(limits: dict[str, Any], sha256: str) -> None:
            await knowledge.delete_entry(
                entry_id,
                expected_revision=shown["revision"],
                expected_sha256=sha256,
                hard=True,
                every_status=True,
                **limits,
            )

        for limits in ({"namespace": "project:other"}, {"labels": {"project": "other"}}):
            with pytest.raises((KeyError, KnowledgeAccessDenied)):
                await _view(stores, limits, entry_id)
            with pytest.raises(KnowledgeAccessDenied):
                await erase(limits, shown["sha256"])
        for other in ("0" * 64, "gone-999999"):
            with pytest.raises(KnowledgeRevisionConflict):
                await erase(_OURS, other)
        assert await _view(stores, _OURS, entry_id) == shown
        await erase(_OURS, shown["sha256"])
        assert (await _view(stores, _OURS, entry_id))["removes"]["maintenance_proposals"] == []

    _run(stores, scenario)


@pytest.mark.parametrize("limit", _FILTERS)
def test_what_is_elsewhere_is_not_named(stores: _Stores, limit: str) -> None:  # noqa: F811
    limits, theirs = _FILTERS[limit]

    async def scenario() -> None:
        knowledge = stores.knowledge
        await knowledge.create_entry(KnowledgeEntry(id=_NOTE, text="A fact.", **_OURS))
        ref = KnowledgeRevisionRef(entry_id=_NOTE, revision=1)
        for name, where in (("ours", _OURS), ("theirs", theirs)):
            cited = KnowledgeEvidence(
                id=f"{name}-for",
                entry_id=name,
                source_type="knowledge_revision",
                source_id=_NOTE,
                source_revision="1",
            )
            await knowledge.create_entry(
                KnowledgeEntry(id=name, text="It says a fact.", **where), evidence=[cited]
            )
            relation = KnowledgeRelation(
                id=f"{name}-link",
                subject=KnowledgeRevisionRef(entry_id=name, revision=1),
                object=ref,
                kind=KnowledgeRelationKind.DERIVED_FROM,
                created_by="ana",
            )
            await knowledge.publish_relations([relation], operation_id=f"{name}-link")
            proposal = maintenance_proposal(name)
            proposal = type(proposal).model_validate(
                {
                    **proposal.model_dump(mode="python"),
                    "access_scope": _ALL,
                    "sources": [ref],
                    "relations": [
                        one.model_copy(update={"object": ref}) for one in proposal.relations
                    ],
                }
            )
            await knowledge.create_entry(
                KnowledgeEntry(
                    id=proposal.replacement.entry_id,
                    text="Both say a fact.",
                    status=KnowledgeStatus.PENDING,
                    **where,
                )
            )
            decision = maintenance_decision(
                proposal, operation_id=f"{name}-drop", kind=KnowledgeMaintenanceDecisionKind.REJECT
            )
            await knowledge.apply_maintenance_decision(proposal, decision)
        leaves = (await _view(stores, limits))["leaves"]
        assert leaves["linked_entries"] == ["ours"]
        assert leaves["derived_entries"] == ["ours", "ours-replacement"]
        assert leaves["maintenance_proposals"] == ["ours-proposal"]
        everything = (await _view(stores, {}))["leaves"]
        assert everything["linked_entries"] == ["ours", "theirs"]
        assert everything["maintenance_proposals"] == ["ours-proposal", "theirs-proposal"]

    _run(stores, scenario)


def test_a_limit_is_only_for_erasing(stores: _Stores) -> None:  # noqa: F811
    async def scenario() -> None:
        await _keep(stores, _OURS)
        for limits in ({"namespace": "project:cayu"}, {"labels": {"project": "cayu"}}):
            with pytest.raises(ValueError, match="only with `hard=True`"):
                await stores.knowledge.delete_entry(_NOTE, expected_revision=2, **limits)

    _run(stores, scenario)
