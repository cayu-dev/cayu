"""Entries an application keeps out of its checks: by kind, by its own rule, or at use only."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

import pytest
from tests.core.test_automatic_recall_context import (
    _direct_context_memory_evidence_key,  # noqa: F401 - recall's autouse key fixture
    _manifest,
)
from tests.core.test_knowledge_check_maintenance import Catalog as ScheduledCatalog
from tests.core.test_knowledge_check_maintenance import _entry as _scheduled_entry
from tests.core.test_knowledge_check_maintenance import _pass
from tests.core.test_knowledge_checks import RETURNS, SHIPPING, Catalog, _checks, _store, _tools
from tests.core.test_knowledge_checks_recall import Plan, _j, _recall

from cayu.knowledge.at_use import (
    KNOWLEDGE_UNCHECKED_LINE,
    KNOWLEDGE_UNRECHECKABLE_NOTE,
    KNOWLEDGE_WITHHELD_LINE,
    knowledge_flags_scope,
    knowledge_use_notes,
)
from cayu.knowledge.checks import (
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    knowledge_check_producer,
    knowledge_checks_scope,
    scoped_knowledge_reader,
)
from cayu.knowledge.flag_maintenance import _active_entries
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.on_change import recheck_knowledge_on_change
from cayu.knowledge.records import KnowledgeBasisRequirement, KnowledgeEntry
from cayu.notices import InMemoryNoticeStore
from cayu.storage import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ListKnowledgeTool, ReadKnowledgeTool

_SCOPE = KnowledgeAccessScope.privileged()
_GONE = KnowledgeCheckVerdict.wrong(
    "catalog_row_removed",
    KnowledgeContradictionEvidence(source="product-catalog", summary="The row is gone."),
)


def _returns(entry: KnowledgeEntry) -> bool:
    return entry.id == "returns"


def _broken(entry: KnowledgeEntry) -> bool:
    raise RuntimeError("the rule can't read this entry")


def _content(results) -> str:
    return "\n".join(result.content for result in results)


# --- What exempts an entry, and on which trigger -----------------------------------------


def test_kinds_are_named_as_a_basis_requirement_names_them() -> None:
    requirement = KnowledgeBasisRequirement(exempt_kinds=("preference",))
    checks = KnowledgeChecks(exempt_kinds=requirement.exempt_kinds)
    assert checks.exempt_kinds == {"preference"}
    assert KnowledgeChecks().exempt_kinds is None
    assert KnowledgeChecks(exempt_kinds={"a", "b"}).exempt_kinds == {"a", "b"}
    with pytest.raises(TypeError, match="not one string"):
        KnowledgeChecks(exempt_kinds="preference")
    with pytest.raises(ValueError):
        KnowledgeChecks(exempt_kinds=[" "])
    with pytest.raises(TypeError, match="exempt_at_use"):
        KnowledgeChecks(exempt_at_use="yes")  # type: ignore[arg-type]


def test_each_rule_holds_on_its_triggers_and_a_rule_that_raises_exempts_nothing(
    caplog,
) -> None:
    now = datetime.now(UTC)
    preference = KnowledgeEntry(id="tone", kind="preference", text="Short answers.", created_at=now)
    returns = KnowledgeEntry(id="returns", text="Returns take 30 days.", created_at=now)
    by_kind = KnowledgeChecks(exempt_kinds=["preference"])
    by_rule = KnowledgeChecks(exempt=_returns)
    at_use = KnowledgeChecks(exempt_at_use=_returns)
    for trigger in (None, "at_use", "scheduled", "on_change"):
        assert by_kind.is_exempt(preference, trigger) is True
        assert by_kind.is_exempt(returns, trigger) is False
        assert by_rule.is_exempt(returns, trigger) is True
        assert at_use.is_exempt(returns, trigger) is (trigger == "at_use")
    with caplog.at_level(logging.ERROR, logger="cayu.knowledge.checks"):
        assert (
            KnowledgeChecks(exempt=_broken, exempt_at_use=_broken).is_exempt(returns, "at_use")
            is False
        )
    assert "checking it" in caplog.text


# --- At use: tools and automatic recall --------------------------------------------------


def test_tools_neither_check_nor_mark_nor_withhold_an_exempt_entry() -> None:
    async def run():
        results = {}
        for name, options in (
            ("kind", {"exempt_kinds": ["fact"]}),
            ("rule", {"exempt": _returns}),
            ("at_use", {"exempt_at_use": _returns}),
        ):
            catalog = Catalog(KnowledgeCheckVerdict.cannot_tell())
            checks = _checks(catalog, unchecked="withhold", **options)
            results[name] = (await _tools(await _store(), checks, None), len(catalog.calls))
        broken = Catalog(KnowledgeCheckVerdict.cannot_tell())
        checks = _checks(broken, unchecked="withhold", exempt=_broken)
        results["broken"] = (await _tools(await _store(), checks, None), len(broken.calls))
        return results

    results = asyncio.run(run())
    for name in ("kind", "rule", "at_use"):
        shown, calls = results[name]
        assert calls == 0, name
        assert KNOWLEDGE_WITHHELD_LINE not in _content(shown), name
        assert "Not checked" not in _content(shown), name
        assert "Returns of SKU 4411 take 30 days." in _content(shown), name
    # A rule that raises exempts nothing: the entry is checked, and withheld as unchecked.
    shown, calls = results["broken"]
    assert calls > 0
    assert KNOWLEDGE_WITHHELD_LINE in _content(shown)


def test_an_exempt_entry_still_shows_its_open_flag_and_stays_withheld_for_it() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(notices, RETURNS, "catalog_row_removed", "Row is gone")
        await raise_knowledge_flag(notices, SHIPPING, "set_by_app", "The carrier changed")
        catalog = Catalog()
        shown = await _tools(store, _checks(catalog, exempt_kinds=["fact"]), notices)
        withheld = await _tools(
            store, _checks(catalog, exempt_kinds=["fact"], wrong="withhold"), notices
        )
        return shown, withheld, len(catalog.calls)

    shown, withheld, calls = asyncio.run(run())
    assert calls == 0
    assert "May be out of date: Row is gone" in _content(shown)
    assert "May be out of date: The carrier changed" in _content(shown)
    # A finding a check made before the exemption still decides what is withheld.
    [search, read, *_] = withheld
    assert "Withheld, found out of date: Row is gone" in read.content
    assert "Returns of SKU 4411 take 30 days." not in read.content
    assert "Returns of SKU 4411 take 30 days." not in search.content


def test_an_entry_exempt_everywhere_is_not_marked_as_resting_on_nothing() -> None:
    async def run():
        store = await _store()
        ctx = ToolContext(session_id="s", knowledge_store=store)
        shown = {}
        for name, options in (
            ("none", None),
            ("everywhere", {"exempt": lambda entry: entry.id == "shipping"}),
            ("at_use", {"exempt_at_use": lambda entry: entry.id == "shipping"}),
        ):
            binding = (
                None if options is None else KnowledgeCheckBinding(_checks(Catalog(), **options))
            )
            with knowledge_checks_scope(binding):
                shown[name] = (
                    await ListKnowledgeTool(mark_unrecheckable=True).run(ctx, {}),
                    await ReadKnowledgeTool(mark_unrecheckable=True).run(
                        ctx, {"entry_id": "shipping"}
                    ),
                )
        return shown

    shown = asyncio.run(run())
    for name in ("none", "at_use"):
        listed, read = shown[name]
        assert KNOWLEDGE_UNRECHECKABLE_NOTE in listed.content, name
        assert KNOWLEDGE_UNRECHECKABLE_NOTE in read.content, name
    listed, read = shown["everywhere"]
    assert KNOWLEDGE_UNRECHECKABLE_NOTE not in listed.content
    assert KNOWLEDGE_UNRECHECKABLE_NOTE not in read.content


def test_recall_neither_checks_nor_marks_an_exempt_entry() -> None:
    async def run():
        manifests = {}
        for name, options in (
            ("kind", {"exempt_kinds": ["fact"]}),
            ("at_use", {"exempt_at_use": lambda entry: True}),
        ):
            plan = Plan(KnowledgeCheckVerdict.cannot_tell())
            binding = KnowledgeCheckBinding(plan.checks(unchecked="withhold", **options))
            [result] = await _recall(binding, None)
            manifests[name] = (_manifest(result), plan.calls)
        return manifests

    for name, (manifest, calls) in asyncio.run(run()).items():
        assert calls == 0, name
        assert _j(KNOWLEDGE_UNCHECKED_LINE) not in manifest, name
        assert _j(KNOWLEDGE_WITHHELD_LINE) not in manifest, name
        assert "release evidence says Friday." in manifest, name


def test_knowledge_use_notes_reads_flags_but_runs_nothing_on_an_exempt_entry() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(notices, RETURNS, "catalog_row_removed", "Row is gone")
        catalog = Catalog(_GONE)
        binding = KnowledgeCheckBinding(
            _checks(catalog, exempt_at_use=_returns, unchecked="withhold"), notices=notices
        )
        with knowledge_flags_scope(notices):
            notes = await knowledge_use_notes(
                [RETURNS],
                flags=notices,
                knowledge=scoped_knowledge_reader(store, _SCOPE),
                session_id="s",
                checks=binding,
            )
        return notes, len(catalog.calls)

    notes, calls = asyncio.run(run())
    assert calls == 0
    assert [flag.title for flag in notes.flags_for(RETURNS)] == ["Row is gone"]
    assert RETURNS not in notes.unchecked


# --- On a schedule ------------------------------------------------------------------------


async def _seed_schedule(knowledge, *, exempt: int) -> None:
    await knowledge.create_entry(_scheduled_entry("checked", "4411"), access_scope=_SCOPE)
    for index in range(exempt):
        entry = _scheduled_entry(f"tone-{index}", "5000").model_copy(update={"kind": "preference"})
        await knowledge.create_entry(entry, access_scope=_SCOPE)


@pytest.mark.anyio
async def test_the_scheduled_pass_skips_exempt_entries_without_counting_them() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    await _seed_schedule(knowledge, exempt=5)
    catalog = ScheduledCatalog({"products/4411", "products/5000"})
    producer = knowledge_check_producer(
        catalog.checks(exempt_kinds=["preference"]),
        knowledge,
        notices,
        namespace="catalog",
        access_scope=_SCOPE,
        max_entries=1,
    )
    scan = await producer.scan()
    # Five exempt entries don't take the one place the pass has: it reaches the entry a
    # check judges, and the scan is complete.
    assert catalog.calls == 1
    assert scan.complete is True
    assert scan.covered == {"checked"}


@pytest.mark.anyio
async def test_the_scheduled_pass_checks_an_entry_exempt_only_at_use() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    await _seed_schedule(knowledge, exempt=0)
    catalog = ScheduledCatalog(set())
    exempt = lambda entry: entry.id == "checked"  # noqa: E731
    await _pass(knowledge, notices, catalog.checks(exempt_at_use=exempt)).run()
    assert catalog.calls == 1
    [flag] = await list_knowledge_flags(notices)
    assert flag.ref.entry_id == "checked"
    # Exempt everywhere: not checked, and the flag already raised stays open.
    skipped = ScheduledCatalog({"products/4411"})
    result = await _pass(knowledge, notices, skipped.checks(exempt=exempt)).run()
    assert skipped.calls == 0 and result.resolved == ()
    assert [flag.ref.entry_id for flag in await list_knowledge_flags(notices)] == ["checked"]
    # A rule that raises exempts nothing: the check runs and resolves the flag.
    broken = ScheduledCatalog({"products/4411"})
    result = await _pass(knowledge, notices, broken.checks(exempt=_broken)).run()
    assert broken.calls == 1
    assert [flag.ref.entry_id for flag in result.resolved] == ["checked"]


@pytest.mark.anyio
async def test_listing_past_exempt_entries_stops_at_the_callers_deadline() -> None:
    knowledge = InMemoryKnowledgeStore()
    # More than one page of exempt entries (a page is 100).
    await _seed_schedule(knowledge, exempt=150)
    loop = asyncio.get_running_loop()

    def skip(entry: KnowledgeEntry) -> bool:
        return entry.kind == "preference"

    options = {
        "namespace": "catalog",
        "labels": {},
        "access_scope": _SCOPE,
        "max_entries": 10,
        "skip": skip,
    }
    entries, complete = await _active_entries(knowledge, **options)
    assert [entry.id for entry in entries] == ["checked"] and complete is True
    _, complete = await _active_entries(knowledge, **options, ends=loop.time())
    assert complete is False


# --- On change ----------------------------------------------------------------------------


@pytest.mark.anyio
async def test_on_change_rechecks_an_entry_exempt_only_at_use_and_skips_an_exempt_kind() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    await _seed_schedule(knowledge, exempt=1)
    catalog = ScheduledCatalog(set())

    async def changed(checks: KnowledgeChecks, reference: str):
        return await recheck_knowledge_on_change(
            checks,
            knowledge,
            notices,
            kind="catalog_row",
            reference=reference,
            access_scope=_SCOPE,
            namespace="catalog",
            deadline_seconds=30,
        )

    at_use = catalog.checks(exempt_at_use=lambda entry: True)
    report = await changed(at_use, "products/4411")
    assert (report.flagged, report.skipped, catalog.calls) == (1, 0, 1)
    report = await changed(catalog.checks(exempt_kinds=["preference"]), "products/5000")
    assert (report.skipped, catalog.calls) == (1, 1)
