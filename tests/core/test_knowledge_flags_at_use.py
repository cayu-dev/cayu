"""Flags reach the model wherever it meets an entry, and a check can cite outside evidence."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from cayu import CayuApp
from cayu.knowledge.at_use import (
    KNOWLEDGE_FLAG_NOTE,
    KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE,
    MAX_SHOWN_FLAGS_PER_REVISION,
    knowledge_flag_lines,
    knowledge_flags_scope,
    knowledge_use_notes,
)
from cayu.knowledge.flag_maintenance import (
    KnowledgeFlagFinding,
    KnowledgeFlagMaintenance,
    KnowledgeFlagProducer,
    KnowledgeFlagScan,
    run_knowledge_flag_maintenance_worker,
)
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.maintenance import (
    KnowledgeContradictionEvidence,
    KnowledgeMaintenanceCandidateSignal,
    KnowledgeMaintenanceRouter,
    KnowledgeMaintenanceRoutingRequest,
    KnowledgeMaintenanceSignalKind,
)
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.notices import InMemoryNoticeStore
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ListKnowledgeTool, ReadKnowledgeTool, SearchKnowledgeTool
from cayu.tools.knowledge_lookup import FindKnowledgeTool

_SCOPE = KnowledgeAccessScope.privileged()
NOW = datetime(2026, 8, 25, 12, 0, tzinfo=UTC)
RETURNS = KnowledgeRevisionRef(entry_id="returns", revision=1)


class _FailingNoticeStore(InMemoryNoticeStore):
    async def _list_prefixed(self, *args, **kwargs):
        raise RuntimeError("notice store is down")


class _SlowNoticeStore(InMemoryNoticeStore):
    async def _list_prefixed(self, *args, **kwargs):
        await asyncio.sleep(10)
        return []


async def _store() -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    indexer = KnowledgeIndexer(store)
    await indexer.index_text(
        KnowledgeIndexRequest(entry_id="returns", text="Returns of SKU 4411 take 30 days.")
    )
    await indexer.index_text(
        KnowledgeIndexRequest(entry_id="shipping", text="Returns ship back free.")
    )
    return store


async def _flagged() -> InMemoryNoticeStore:
    notices = InMemoryNoticeStore()
    await raise_knowledge_flag(
        notices,
        RETURNS,
        "sku_discontinued",
        "Names a discontinued product",
        text="SKU 4411 is no longer sold.",
    )
    return notices


async def _run_tools(notices, **tool_flags):
    store = await _store()
    ctx = ToolContext(session_id="session_1", knowledge_store=store)
    with knowledge_flags_scope(notices):
        return (
            await SearchKnowledgeTool(**tool_flags).run(ctx, {"query": "returns"}),
            await ReadKnowledgeTool(**tool_flags).run(ctx, {"entry_id": "returns"}),
            await ListKnowledgeTool(**tool_flags).run(ctx, {}),
            await FindKnowledgeTool(**tool_flags).run(ctx, {"text": "Returns of SKU 4411"}),
        )


def test_tools_output_is_unchanged_when_no_flags_are_raised() -> None:
    plain = asyncio.run(_run_tools(None))
    with_store = asyncio.run(_run_tools(InMemoryNoticeStore()))
    for before, after in zip(plain, with_store, strict=True):
        assert after.content == before.content
        assert after.structured == before.structured


def test_every_knowledge_tool_marks_a_flagged_revision_from_the_bound_store() -> None:
    notices = asyncio.run(_flagged())
    search, read, listed, found = asyncio.run(_run_tools(notices))
    line = "May be out of date: Names a discontinued product SKU 4411 is no longer sold."
    for result in (search, read, listed, found):
        assert line in result.content
        assert result.content.endswith(KNOWLEDGE_FLAG_NOTE)
    # Only flagged items gain `flags`; unflagged ones are shown as before.
    hits = {hit["entry_id"]: hit.get("flags") for hit in search.structured["hits"]}
    assert hits["shipping"] is None
    assert [flag["reason"] for flag in hits["returns"]] == ["sku_discontinued"]
    entries = {item["entry_id"]: item.get("flags") for item in listed.structured["entries"]}
    assert entries["shipping"] is None and entries["returns"][0]["title"] == (
        "Names a discontinued product"
    )
    [match] = [row for row in found.structured["matches"] if row["entry_id"] == "returns"]
    assert match["flags"][0]["reason"] == "sku_discontinued"


def test_a_tool_can_turn_flags_off() -> None:
    notices = asyncio.run(_flagged())
    for result in asyncio.run(_run_tools(notices, flags=False)):
        assert "May be out of date" not in result.content


def test_the_app_binds_its_notice_store_unless_turned_off() -> None:
    notices = InMemoryNoticeStore()

    async def bound(app: CayuApp):
        try:
            return app._tool_invocation._knowledge_flags, app._model_step_executor._knowledge_flags
        finally:
            await app.aclose()

    assert asyncio.run(bound(CayuApp(enable_logging=False, notice_store=notices))) == (
        notices,
        notices,
    )
    assert asyncio.run(
        bound(CayuApp(enable_logging=False, notice_store=notices, show_knowledge_flags=False))
    ) == (None, None)
    with pytest.raises(TypeError, match="show_knowledge_flags"):
        CayuApp(enable_logging=False, show_knowledge_flags="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize("notices", [_FailingNoticeStore(), _SlowNoticeStore()])
def test_a_failing_or_slow_flag_lookup_still_shows_the_knowledge(notices) -> None:
    async def run():
        store = await _store()
        ctx = ToolContext(session_id="session_1", knowledge_store=store)
        notes = await knowledge_use_notes([RETURNS], flags=notices, timeout_seconds=0.05)
        with knowledge_flags_scope(notices):
            search = await SearchKnowledgeTool().run(ctx, {"query": "returns"})
        return notes, search

    notes, search = asyncio.run(run())
    assert notes.flags_unavailable and not notes.flagged
    assert notes.note == KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE
    assert "30 days" in search.content
    assert search.content.endswith(KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE)
    assert search.structured["flags_unavailable"] is True


def test_many_flags_on_one_revision_are_bounded() -> None:
    lines = knowledge_flag_lines((f"Flag {index}", "x" * 5000) for index in range(5))
    assert len(lines) == MAX_SHOWN_FLAGS_PER_REVISION + 1
    assert lines[-1] == "May be out of date: 2 more flags."
    assert all(len(line.encode()) < 1000 for line in lines)


def _signal(**overrides) -> KnowledgeMaintenanceCandidateSignal:
    fields = {
        "id": "catalog-says-otherwise",
        "kind": KnowledgeMaintenanceSignalKind.CONTRADICTION,
        "references": (RETURNS,),
        "producer_id": "catalog-check",
        "producer_version": "1",
        "reason_code": "catalog_disagrees",
        "observed_at": NOW,
        "evidence": KnowledgeContradictionEvidence(
            source="product-catalog", summary="SKU 4411 is listed as discontinued."
        ),
    }
    fields.update(overrides)
    return KnowledgeMaintenanceCandidateSignal(**fields)


def test_a_contradiction_can_cite_outside_evidence_for_one_entry() -> None:
    signal = _signal()
    assert signal.evidence is not None and signal.relation_id is None
    with pytest.raises(ValueError, match="evidence"):
        _signal(evidence=None)
    with pytest.raises(ValueError, match="evidence"):
        _signal(relation_id="rel-1")
    with pytest.raises(ValueError, match="evidence"):
        _signal(kind=KnowledgeMaintenanceSignalKind.EXACT_REFERENCE)
    with pytest.raises(ValueError, match="relation"):
        _signal(references=(RETURNS, KnowledgeRevisionRef(entry_id="shipping", revision=1)))
    # The two-entry form is unchanged and never carries evidence.
    paired = _signal(
        references=(RETURNS, KnowledgeRevisionRef(entry_id="shipping", revision=1)),
        relation_id="rel-1",
        evidence=None,
    )
    assert "evidence" not in paired.model_dump(mode="json")
    exact = _signal(kind=KnowledgeMaintenanceSignalKind.EXACT_REFERENCE, evidence=None)
    assert "evidence" not in exact.model_dump(mode="json")


def test_the_router_confirms_a_single_entry_contradiction_on_the_current_revision() -> None:
    async def run():
        store = await _store()
        request = KnowledgeMaintenanceRoutingRequest(
            id="route-1",
            policy_id="test",
            namespace="default",
            access_scope=_SCOPE,
            signals=(
                _signal(),
                _signal(
                    id="stale", references=(KnowledgeRevisionRef(entry_id="shipping", revision=9),)
                ),
            ),
            created_at=NOW,
        )
        return await KnowledgeMaintenanceRouter(store).route(request)

    result = asyncio.run(run())
    assert [signal.id for signal in result.routed_signals] == ["catalog-says-otherwise"]
    assert result.routed_signals[0].evidence is not None
    assert [(o.signal_id, o.reason.value) for o in result.omissions] == [
        ("stale", "stale_revision")
    ]


def test_a_contradiction_finding_raises_a_flag_whose_text_carries_the_evidence() -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        finding = KnowledgeFlagFinding(
            ref=RETURNS,
            reason="catalog_disagrees",
            title="The catalog contradicts this entry",
            text="Check the returns window.",
            kind="contradiction",
            evidence=KnowledgeContradictionEvidence(
                source="product-catalog", summary="SKU 4411 is listed as discontinued."
            ),
        )

        async def scan() -> KnowledgeFlagScan:
            return KnowledgeFlagScan(findings=(finding,))

        maintenance = KnowledgeFlagMaintenance(
            store,
            notices,
            namespace="default",
            access_scope=_SCOPE,
            producers=[
                KnowledgeFlagProducer(
                    id="catalog-check",
                    version="1",
                    reasons=frozenset({"catalog_disagrees"}),
                    scan=scan,
                )
            ],
        )
        result = await maintenance.run(now=NOW)
        return result, await list_knowledge_flags(notices)

    result, [flag] = asyncio.run(run())
    assert len(result.raised) == 1
    assert flag.text == (
        "Check the returns window.\n"
        "Contradicted by product-catalog: SKU 4411 is listed as discontinued."
    )
    with pytest.raises(ValueError, match="evidence"):
        KnowledgeFlagFinding(ref=RETURNS, reason="x", title="t", kind="contradiction")


def test_the_worker_runs_the_pass_until_stopped_and_not_without_producers() -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        idle = KnowledgeFlagMaintenance(
            store, notices, namespace="default", access_scope=_SCOPE, producers=[]
        )
        # No producers: returns at once instead of looping.
        await asyncio.wait_for(
            run_knowledge_flag_maintenance_worker(idle, asyncio.Event(), interval_seconds=60),
            timeout=1,
        )

        async def scan() -> KnowledgeFlagScan:
            return KnowledgeFlagScan(
                findings=(KnowledgeFlagFinding(ref=RETURNS, reason="old", title="Old policy"),)
            )

        maintenance = KnowledgeFlagMaintenance(
            store,
            notices,
            namespace="default",
            access_scope=_SCOPE,
            producers=[
                KnowledgeFlagProducer(id="age", version="1", reasons=frozenset({"old"}), scan=scan)
            ],
        )
        stop = asyncio.Event()
        results = []

        def received(result) -> None:
            results.append(result)
            stop.set()

        await asyncio.wait_for(
            run_knowledge_flag_maintenance_worker(
                maintenance, stop, interval_seconds=60, on_result=received
            ),
            timeout=5,
        )
        return results, await list_knowledge_flags(notices)

    results, flags = asyncio.run(run())
    assert len(results) == 1 and [flag.reason for flag in flags] == ["old"]
    with pytest.raises(ValueError, match="interval_seconds"):
        asyncio.run(
            run_knowledge_flag_maintenance_worker(
                KnowledgeFlagMaintenance(
                    InMemoryKnowledgeStore(),
                    InMemoryNoticeStore(),
                    namespace="default",
                    access_scope=_SCOPE,
                    producers=[],
                ),
                asyncio.Event(),
                interval_seconds=timedelta(seconds=0).total_seconds(),
            )
        )
