"""Checks the application registers compare kept knowledge with what it rests on."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from cayu import CayuApp
from cayu.knowledge.at_use import (
    KNOWLEDGE_FLAG_NOTE,
    KNOWLEDGE_UNCHECKED_LINE,
    KNOWLEDGE_UNCHECKED_NOTE,
    KNOWLEDGE_WITHHELD_LINE,
    knowledge_flags_scope,
    knowledge_use_notes,
)
from cayu.knowledge.checks import (
    EVERY_USE,
    KnowledgeBasisRefresh,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
    check_knowledge_at_use,
    knowledge_checks_scope,
    scoped_knowledge_reader,
    valid_until_check,
)
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import (
    KNOWLEDGE_CHECKS_CONFIRMER,
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeConfirmer,
    KnowledgeRevisionRef,
)
from cayu.notices import InMemoryNoticeStore
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ListKnowledgeTool, ReadKnowledgeTool, SearchKnowledgeTool
from cayu.tools.knowledge_lookup import FindKnowledgeTool

_SCOPE = KnowledgeAccessScope.privileged()
RETURNS = KnowledgeRevisionRef(entry_id="returns", revision=1)
SHIPPING = KnowledgeRevisionRef(entry_id="shipping", revision=1)
_OBSERVED = datetime.now(UTC) - timedelta(days=30)
_EVIDENCE = KnowledgeContradictionEvidence(
    source="product-catalog", summary="SKU 4411 is no longer listed."
)


class Catalog:
    """A check over catalog rows that counts its calls and answers as told."""

    def __init__(self, verdict: KnowledgeCheckVerdict | None = None, *, delay: float = 0) -> None:
        self.verdict = verdict or KnowledgeCheckVerdict.still_correct()
        self.delay = delay
        self.calls: list[KnowledgeCheckSubject] = []

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        self.calls.append(subject)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.verdict

    def check(self, **fields) -> KnowledgeCheck:
        return KnowledgeCheck(
            id="catalog-rows",
            reasons=frozenset({"catalog_row_removed"}),
            run=self,
            basis_kinds=frozenset({"catalog_row"}),
            **fields,
        )


class CountingStore(InMemoryKnowledgeStore):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.reads = 0

    async def get_entry(self, *args, **kwargs):
        self.reads += 1
        return await super().get_entry(*args, **kwargs)

    async def read_confirmation(self, *args, **kwargs):
        self.reads += 1
        return await super().read_confirmation(*args, **kwargs)


async def _store() -> CountingStore:
    store = CountingStore(access_scope=_SCOPE)
    indexer = KnowledgeIndexer(store)
    await indexer.index_text(
        KnowledgeIndexRequest(
            entry_id="returns",
            text="Returns of SKU 4411 take 30 days.",
            title="Returns window",
            basis=[
                KnowledgeBasisItem(
                    kind="catalog_row",
                    reference="products/4411",
                    fingerprint="v1",
                    observed_at=_OBSERVED,
                )
            ],
        )
    )
    await indexer.index_text(
        KnowledgeIndexRequest(entry_id="shipping", text="Returns ship back free.")
    )
    store.reads = 0
    return store


def _checks(catalog: Catalog, **options) -> KnowledgeChecks:
    return KnowledgeChecks([catalog.check()], **options)


async def _tools(
    store,
    checks: KnowledgeChecks | None,
    notices: InMemoryNoticeStore | None,
    *,
    session_id: str = "session_1",
):
    ctx = ToolContext(session_id=session_id, knowledge_store=store)
    binding = None if checks is None else KnowledgeCheckBinding(checks, notices=notices)
    with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
        return (
            await SearchKnowledgeTool().run(ctx, {"query": "returns"}),
            await ReadKnowledgeTool().run(ctx, {"entry_id": "returns"}),
            await ListKnowledgeTool().run(ctx, {}),
            await FindKnowledgeTool().run(ctx, {"text": "Returns of SKU 4411"}),
        )


# ---------------------------------------------------------------------------
# Registry and verdicts
# ---------------------------------------------------------------------------


def test_a_verdict_carries_only_what_its_outcome_needs() -> None:
    assert KnowledgeCheckVerdict.still_correct().outcome == "still_correct"
    wrong = KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE, title="Gone")
    assert (wrong.reason, wrong.title) == ("catalog_row_removed", "Gone")
    with pytest.raises(ValueError, match="reason and evidence"):
        KnowledgeCheckVerdict(outcome="wrong", reason="x")
    # Can't tell may say why; still correct carries no evidence, and only evidence an audience.
    assert KnowledgeCheckVerdict.cannot_tell(_EVIDENCE).evidence == _EVIDENCE
    with pytest.raises(ValueError, match="no evidence"):
        KnowledgeCheckVerdict(outcome="still_correct", evidence=_EVIDENCE)
    with pytest.raises(ValueError, match="Only a verdict with evidence"):
        KnowledgeCheckVerdict(outcome="cannot_tell", audience="{}")
    with pytest.raises(ValueError, match="refreshes"):
        KnowledgeCheckVerdict(
            outcome="cannot_tell",
            refreshed=(KnowledgeBasisRefresh(kind="catalog_row", reference="p/1"),),
        )
    with pytest.raises(ValueError, match="reason"):
        KnowledgeCheckVerdict.wrong("Not A Code", _EVIDENCE)


def test_the_registry_keeps_ids_and_reasons_unique() -> None:
    catalog = Catalog()
    checks = KnowledgeChecks([catalog.check()])
    assert checks.reasons == {"catalog_row_removed"}
    assert checks.check_for_reason("catalog_row_removed").id == "catalog-rows"
    assert checks.check_for_reason("other") is None
    with pytest.raises(ValueError, match="already registered"):
        checks.register(catalog.check())
    with pytest.raises(ValueError, match="belongs to both"):
        checks.register(
            KnowledgeCheck(id="other", reasons=frozenset({"catalog_row_removed"}), run=catalog)
        )
    with pytest.raises(ValueError, match="at least one"):
        KnowledgeCheck(id="none", reasons=frozenset(), run=catalog)
    with pytest.raises(ValueError, match="id"):
        KnowledgeCheck(id="has space", reasons=frozenset({"r"}), run=catalog)
    with pytest.raises(ValueError, match="unchecked"):
        KnowledgeChecks(unchecked="hide")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fresh_for"):
        KnowledgeChecks(fresh_for=timedelta(seconds=-1))


def test_a_check_runs_only_on_entries_it_can_judge() -> None:
    async def run():
        store = await _store()
        returns = await store.get_entry("returns", access_scope=_SCOPE)
        shipping = await store.get_entry("shipping", access_scope=_SCOPE)
        return returns, shipping

    returns, shipping = asyncio.run(run())

    def subject(entry):
        from cayu.knowledge.records import current_knowledge_validity

        return KnowledgeCheckSubject(
            entry=entry,
            validity=current_knowledge_validity(entry),
            trigger="at_use",
            checked_at=datetime.now(UTC),
        )

    catalog = Catalog()
    assert catalog.check().applies_to(subject(returns))
    # No basis: skipped unless the check opts in.
    assert not catalog.check().applies_to(subject(shipping))
    assert KnowledgeCheck(
        id="any", reasons=frozenset({"r"}), run=catalog, without_basis=True
    ).applies_to(subject(shipping))
    assert not catalog.check(entry_kinds=frozenset({"procedure"})).applies_to(subject(returns))
    assert not catalog.check(namespaces=frozenset({"support"})).applies_to(subject(returns))
    assert not KnowledgeCheck(
        id="files", reasons=frozenset({"r"}), run=catalog, basis_kinds=frozenset({"file"})
    ).applies_to(subject(returns))

    def broken(_subject):
        raise RuntimeError("predicate failed")

    assert not catalog.check(applies=broken).applies_to(subject(returns))


# ---------------------------------------------------------------------------
# At use
# ---------------------------------------------------------------------------


def test_with_no_checks_registered_output_is_byte_identical_and_nothing_more_is_read() -> None:
    async def run():
        plain_store, empty_store = await _store(), await _store()
        notices = InMemoryNoticeStore()
        plain = await _tools(plain_store, None, notices)
        empty = await _tools(empty_store, KnowledgeChecks(), notices)
        idle = await _tools(
            await _store(), KnowledgeChecks([Catalog().check()], at_use=False), notices
        )
        return plain, empty, idle, plain_store.reads, empty_store.reads

    plain, empty, idle, plain_reads, empty_reads = asyncio.run(run())
    for before, after, off in zip(plain, empty, idle, strict=True):
        assert after.content == before.content and off.content == before.content
        assert after.structured == before.structured and off.structured == before.structured
    assert empty_reads == plain_reads


def test_still_correct_records_a_confirmation_at_the_runners_time() -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        catalog = Catalog(
            KnowledgeCheckVerdict.still_correct(
                [
                    KnowledgeBasisRefresh(
                        kind="catalog_row", reference="products/4411", fingerprint="v2"
                    ),
                    # Not something the revision rests on: ignored, never added.
                    KnowledgeBasisRefresh(kind="catalog_row", reference="products/9999"),
                ]
            )
        )
        before = datetime.now(UTC)
        results = await _tools(store, _checks(catalog), notices)
        confirmation = await store.read_confirmation("returns", access_scope=_SCOPE)
        return results, len(catalog.calls), confirmation, before

    results, calls, confirmation, before = asyncio.run(run())
    assert calls == 1  # the confirmation spares it for a minute (plain_floor)
    assert confirmation is not None and confirmation.confirmed_at >= before
    assert [(item.reference, item.fingerprint) for item in confirmation.basis] == [
        ("products/4411", "v2")
    ]
    assert confirmation.basis[0].observed_at == confirmation.confirmed_at
    # Recorded as the checks, naming the one that ran at use.
    assert confirmation.confirmed_by == KnowledgeConfirmer(
        type=KnowledgeActorType.SYSTEM, identity=KNOWLEDGE_CHECKS_CONFIRMER, checks=["catalog-rows"]
    )
    for result in results:
        assert "Not checked" not in result.content
        assert "May be out of date" not in result.content
        # The model is told when, never who or what, confirmed it.
        assert KNOWLEDGE_CHECKS_CONFIRMER not in result.content
        assert "last_confirmed_by" not in str(result.structured)


class NoConfirmations(CountingStore):
    async def confirm_entry(self, *args, **kwargs):
        raise NotImplementedError("no confirmations here")


class Clock:
    """A runner clock in the past, so confirmations at it are never in the future."""

    def __init__(self) -> None:
        self.now = datetime.now(UTC) - timedelta(hours=6)

    def __call__(self) -> datetime:
        return self.now


def test_a_verdict_stands_for_the_session_until_the_window_passes() -> None:
    async def run():
        store = NoConfirmations(access_scope=_SCOPE)
        await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(
                entry_id="returns",
                text="Returns of SKU 4411 take 30 days.",
                basis=[
                    KnowledgeBasisItem(
                        kind="catalog_row", reference="products/4411", observed_at=_OBSERVED
                    )
                ],
            )
        )
        clock, catalog = Clock(), Catalog()
        binding = KnowledgeCheckBinding(
            _checks(catalog, fresh_for=timedelta(minutes=30), clock=clock)
        )
        reader = scoped_knowledge_reader(store, _SCOPE)

        async def use(session_id: str) -> None:
            await knowledge_use_notes(
                [RETURNS], flags=None, knowledge=reader, session_id=session_id, checks=binding
            )

        calls = []
        await use("s1")
        clock.now += timedelta(minutes=10)
        await use("s1")  # remembered in this session
        calls.append(len(catalog.calls))
        await use("s2")  # another session: no confirmation was recorded, so it runs
        calls.append(len(catalog.calls))
        clock.now += timedelta(minutes=25)
        await use("s1")  # the session's verdict is older than the window now
        calls.append(len(catalog.calls))
        return calls

    assert asyncio.run(run()) == [1, 2, 3]


def test_a_recent_confirmation_spares_the_check_in_another_session() -> None:
    async def run():
        store = await _store()
        catalog = Catalog()
        hour = timedelta(hours=1)
        await _tools(store, _checks(catalog, fresh_for=hour), None)
        await _tools(store, _checks(catalog, fresh_for=hour), None, session_id="session_2")
        spared = len(catalog.calls)
        await _tools(store, _checks(catalog, fresh_for=EVERY_USE), None, session_id="session_3")
        return spared, len(catalog.calls)

    spared, every_use = asyncio.run(run())
    assert spared == 1
    assert every_use > spared


def test_wrong_raises_a_flag_every_tool_shows_with_the_evidence() -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        catalog = Catalog(KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE))
        checks = _checks(catalog)
        results = await _tools(store, checks, notices)
        calls = len(catalog.calls)
        # A retry, in this session or another, finds the open flag and doesn't rerun.
        again = await _tools(store, checks, notices)
        other = await _tools(store, checks, notices, session_id="session_2")
        flags = await list_knowledge_flags(notices)
        confirmation = await store.read_confirmation("returns", access_scope=_SCOPE)
        return results, again, other, calls, len(catalog.calls), flags, confirmation

    results, again, other, calls, later_calls, flags, confirmation = asyncio.run(run())
    assert calls == 1 and later_calls == 1
    [flag] = flags
    assert (flag.ref, flag.reason, flag.notice.occurrence) == (RETURNS, "catalog_row_removed", 1)
    assert flag.text == "Contradicted by product-catalog: SKU 4411 is no longer listed."
    line = (
        "May be out of date: No longer matches what it rests on "
        "Contradicted by product-catalog: SKU 4411 is no longer listed."
    )
    for result in results:
        assert line in result.content
        assert KNOWLEDGE_FLAG_NOTE in result.content
    for first, retried, elsewhere in zip(results, again, other, strict=True):
        assert retried.content == first.content and retried.structured == first.structured
        assert elsewhere.content == first.content
    assert confirmation is None


def test_a_persons_still_correct_stands_and_the_check_is_not_rerun() -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        catalog = Catalog(KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE))
        await _tools(store, _checks(catalog), notices)
        [flag] = await list_knowledge_flags(notices)
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="reviewer")
        # A new session: no memory of the verdict, and the person's answer is read.
        results = await _tools(store, _checks(catalog), notices, session_id="session_2")
        settled = await list_knowledge_flags(notices, statuses=("open", "acknowledged"))
        return results, len(catalog.calls), settled

    results, calls, settled = asyncio.run(run())
    assert calls == 1
    assert [flag.status for flag in settled] == ["acknowledged"]
    for result in results:
        assert "May be out of date" not in result.content


@pytest.mark.parametrize("failure", ["cannot_tell", "raises", "times_out", "not_a_verdict"])
def test_a_check_that_cannot_tell_marks_the_entry_not_checked(failure: str) -> None:
    async def run():
        store = await _store()
        if failure == "cannot_tell":
            run_check = Catalog(KnowledgeCheckVerdict.cannot_tell())
        elif failure == "times_out":
            run_check = Catalog(delay=30)
        else:

            async def run_check(_subject):
                if failure == "raises":
                    raise RuntimeError("catalog is down")
                return "yes"

        check = KnowledgeCheck(
            id="catalog-rows",
            reasons=frozenset({"catalog_row_removed"}),
            run=run_check,
            timeout_seconds=0.05,
        )
        started = time.monotonic()
        results = await _tools(store, KnowledgeChecks([check]), InMemoryNoticeStore())
        return results, time.monotonic() - started, store

    results, elapsed, store = asyncio.run(run())
    assert elapsed < 10  # cut off well before the 30 s check
    search, read, _listed, _found = results
    for result in results:
        assert KNOWLEDGE_UNCHECKED_LINE in result.content
        assert KNOWLEDGE_UNCHECKED_NOTE in result.content
    hits = {hit["entry_id"]: hit for hit in search.structured["hits"]}
    assert hits["returns"]["check"] == "not_checked" and "check" not in hits["shipping"]
    assert "30 days" in search.content and "30 days" in read.content
    assert read.structured["check"] == "not_checked"
    assert asyncio.run(store.read_confirmation("returns", access_scope=_SCOPE)) is None


def test_the_application_can_say_nothing_or_withhold_what_it_could_not_check() -> None:
    async def run(display):
        store = await _store()
        catalog = Catalog(KnowledgeCheckVerdict.cannot_tell())
        return await _tools(store, _checks(catalog, unchecked=display), None)

    silent = asyncio.run(run("silent"))
    plain = asyncio.run(_tools(asyncio.run(_store()), None, None))
    for quiet, before in zip(silent, plain, strict=True):
        assert quiet.content == before.content and quiet.structured == before.structured

    search, read, listed, found = asyncio.run(run("withhold"))
    for result in (search, read, listed, found):
        assert KNOWLEDGE_WITHHELD_LINE in result.content
        assert "30 days" not in result.content
        assert KNOWLEDGE_UNCHECKED_NOTE not in result.content
    hits = {hit["entry_id"]: hit for hit in search.structured["hits"]}
    assert hits["returns"]["text_preview"] is None and hits["returns"]["check"] == "withheld"
    # The other entry isn't checked by anything, so it's shown as always.
    assert "ship back free" in search.content
    assert read.structured["chunks"] == [] and read.structured["check"] == "withheld"
    [match] = [row for row in found.structured["matches"] if row["entry_id"] == "returns"]
    assert match["title"] is None and match["check"] == "withheld"


def test_one_deadline_bounds_the_wait_for_a_whole_result() -> None:
    async def run():
        store = await _store()
        catalog = Catalog(delay=30)
        checks = _checks(catalog, deadline_seconds=0.1, check_timeout_seconds=10)
        started = time.monotonic()
        notes = await knowledge_use_notes(
            [RETURNS, SHIPPING],
            flags=None,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
            checks=KnowledgeCheckBinding(checks),
        )
        return notes, time.monotonic() - started

    notes, elapsed = asyncio.run(run())
    assert elapsed < 10  # the deadline, not the 30 s check
    assert RETURNS in notes.unchecked


def test_an_exempt_entry_or_kind_is_never_checked() -> None:
    async def run():
        catalog = Catalog(KnowledgeCheckVerdict.cannot_tell())
        by_kind = await _tools(await _store(), _checks(catalog, exempt_kinds=["fact"]), None)
        by_rule = await _tools(
            await _store(), _checks(catalog, exempt=lambda entry: entry.id == "returns"), None
        )
        return by_kind, by_rule, len(catalog.calls)

    by_kind, by_rule, calls = asyncio.run(run())
    assert calls == 0
    for result in (*by_kind, *by_rule):
        assert "Not checked" not in result.content


def test_a_caller_cannot_check_or_confirm_what_its_scope_does_not_read() -> None:
    async def run():
        # A store bound to no scope, so each caller's scope decides what it reads.
        store = CountingStore()
        await KnowledgeIndexer(store, access_scope=_SCOPE).index_text(
            KnowledgeIndexRequest(
                entry_id="returns",
                text="Returns of SKU 4411 take 30 days.",
                basis=[
                    KnowledgeBasisItem(
                        kind="catalog_row", reference="products/4411", observed_at=_OBSERVED
                    )
                ],
            )
        )
        catalog = Catalog()
        hidden = KnowledgeAccessScope.for_namespace("elsewhere")
        notes = await knowledge_use_notes(
            [RETURNS],
            flags=None,
            knowledge=scoped_knowledge_reader(store, hidden),
            session_id="s",
            checks=KnowledgeCheckBinding(_checks(catalog), notices=InMemoryNoticeStore()),
        )
        # Through a tool: the model names an entry its scope can't read.
        ctx = ToolContext(session_id="s", knowledge_store=store, knowledge_access_scope=hidden)
        with knowledge_checks_scope(_checks(catalog)):
            read = await ReadKnowledgeTool().run(ctx, {"entry_id": "returns"})
        confirmation = await store.read_confirmation("returns", access_scope=_SCOPE)
        return notes, read, len(catalog.calls), confirmation

    notes, read, calls, confirmation = asyncio.run(run())
    assert calls == 0 and confirmation is None
    assert not notes.unchecked and not notes.flagged
    assert "30 days" not in read.content


def test_concurrent_uses_of_one_revision_raise_one_flag() -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        catalog = Catalog(KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE), delay=0.05)
        binding = KnowledgeCheckBinding(_checks(catalog), notices=notices)
        reader = scoped_knowledge_reader(store, _SCOPE)
        results = await asyncio.gather(
            *(
                knowledge_use_notes(
                    [RETURNS], flags=notices, knowledge=reader, session_id=f"s{i}", checks=binding
                )
                for i in range(5)
            )
        )
        return results, await list_knowledge_flags(notices, statuses=("open", "acknowledged"))

    results, flags = asyncio.run(run())
    assert len(flags) == 1 and flags[0].notice.occurrence == 1
    assert all(notes.flagged for notes in results)


def test_without_a_notice_store_a_wrong_verdict_is_still_shown() -> None:
    async def run():
        store = await _store()
        catalog = Catalog(KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE))
        reader = scoped_knowledge_reader(store, _SCOPE)
        # A window, so the session remembers the wrong verdict.
        binding = KnowledgeCheckBinding(_checks(catalog, fresh_for=timedelta(hours=1)))
        notices = InMemoryNoticeStore()  # only shown, never written: no writer bound
        first = await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="s", checks=binding
        )
        second = await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="s", checks=binding
        )
        return first, second, len(catalog.calls), await list_knowledge_flags(notices)

    first, second, calls, kept = asyncio.run(run())
    assert first.flagged and second.flagged and calls == 1 and kept == []


def test_the_shipped_valid_until_check_flags_a_passed_date_without_a_basis() -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        indexer = KnowledgeIndexer(store)
        await indexer.index_text(
            KnowledgeIndexRequest(
                entry_id="promo",
                text="The spring promotion gives 10% off returns shipping.",
                valid_until=datetime.now(UTC) - timedelta(days=1),
            )
        )
        await indexer.index_text(
            KnowledgeIndexRequest(
                entry_id="summer",
                text="The summer promotion gives free returns shipping.",
                valid_until=datetime.now(UTC) + timedelta(days=30),
            )
        )
        checks = KnowledgeChecks([valid_until_check()])
        ctx = ToolContext(session_id="s", knowledge_store=store)
        with knowledge_flags_scope(notices), knowledge_checks_scope(checks, notices=notices):
            search = await SearchKnowledgeTool().run(ctx, {"query": "promotion"})
        return search, await list_knowledge_flags(notices)

    search, flags = asyncio.run(run())
    assert [(flag.ref.entry_id, flag.reason) for flag in flags] == [("promo", "valid_until_passed")]
    assert "May be out of date: Its valid-until date has passed" in search.content
    assert "Not checked" not in search.content


def test_the_app_registers_checks_and_binds_them_for_tools_and_recall() -> None:
    async def run():
        notices = InMemoryNoticeStore()
        app = CayuApp(enable_logging=False, notice_store=notices)
        try:
            app.knowledge_checks.register(valid_until_check())
            tools = app._tool_invocation._knowledge_checks
            recall = app._model_step_executor._knowledge_checks
            return app, tools, recall, notices
        finally:
            await app.aclose()

    app, tools, recall, notices = asyncio.run(run())
    assert tools is recall and tools.checks is app.knowledge_checks
    assert tools.notices is notices and tools.writer is app and tools.active
    with pytest.raises(TypeError, match="knowledge_checks"):
        CayuApp(enable_logging=False, knowledge_checks=[valid_until_check()])  # type: ignore[arg-type]
    assert not KnowledgeCheckBinding(KnowledgeChecks()).active


def test_an_older_revision_the_model_asks_for_is_not_checked() -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(
                entry_id="returns",
                text="Returns of SKU 4411 take 45 days.",
                basis=[
                    KnowledgeBasisItem(
                        kind="catalog_row", reference="products/4411", observed_at=_OBSERVED
                    )
                ],
            )
        )
        catalog = Catalog(KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE))
        ctx = ToolContext(session_id="s", knowledge_store=store)
        with (
            knowledge_flags_scope(notices),
            knowledge_checks_scope(_checks(catalog), notices=notices),
        ):
            old = await ReadKnowledgeTool().run(ctx, {"entry_id": "returns", "revision": 1})
        return old, len(catalog.calls), await list_knowledge_flags(notices)

    old, calls, flags = asyncio.run(run())
    assert "30 days" in old.content
    assert calls == 0 and flags == []
    # Checks would judge it but only a current revision is ever checked.
    assert "May be out of date" not in old.content
    assert KNOWLEDGE_UNCHECKED_LINE in old.content and old.structured["check"] == "not_checked"


class _SlowNoticeStore(InMemoryNoticeStore):
    async def _list_prefixed(self, *args, **kwargs):
        await asyncio.sleep(10)
        return []


def test_a_slow_notice_store_does_not_stall_the_result_or_the_checks() -> None:
    async def run():
        store, notices = await _store(), _SlowNoticeStore()
        catalog = Catalog()
        binding = KnowledgeCheckBinding(_checks(catalog, deadline_seconds=0.4), notices=notices)
        started = time.monotonic()
        notes = await knowledge_use_notes(
            [RETURNS],
            flags=notices,
            timeout_seconds=0.3,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
            checks=binding,
        )
        return notes, time.monotonic() - started, len(catalog.calls)

    notes, elapsed, calls = asyncio.run(run())
    # The flag read keeps its own budget; the checks' deadline starts after it.
    assert elapsed < 6  # not the 10 s the notice store takes
    assert calls == 1 and not notes.unchecked
    assert notes.flags_unavailable and not notes.flagged


class _CountingWriter:
    """Raises flags in ``notices``, counting how many raises are in flight at once."""

    def __init__(self, notices, *, delay: float = 0.01) -> None:
        self.notices = notices
        self.delay = delay
        self.now = 0
        self.most = 0
        self.raised = 0

    async def raise_notice(self, key, title, **fields):
        self.now += 1
        self.most = max(self.most, self.now)
        try:
            await asyncio.sleep(self.delay)
            return await self.notices.raise_notice(key, title, **fields)
        finally:
            self.now -= 1
            self.raised += 1

    async def resolve_notice(self, key, *, seen=None):
        return await self.notices.resolve_notice(key, seen=seen)


def _open_stores(backend, tmp_path, request):
    if backend == "memory":
        return InMemoryKnowledgeStore(access_scope=_SCOPE), InMemoryNoticeStore()
    from cayu.storage import migrations as schema

    if backend == "sqlite":
        from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
        from cayu.storage.notices_sqlite import SQLiteNoticeStore

        path = tmp_path / "cayu.sqlite"
        return SQLiteKnowledgeStore(path, access_scope=_SCOPE), SQLiteNoticeStore(str(path))
    from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
    from cayu.storage.notices_postgres import PostgresNoticeStore

    dsn = request.getfixturevalue("postgres_test_dsn")
    return (
        PostgresKnowledgeStore(
            dsn, min_size=1, max_size=4, schema_mode=schema.SchemaMode.CREATE, access_scope=_SCOPE
        ),
        PostgresNoticeStore(dsn, schema_mode=schema.SchemaMode.CREATE),
    )


async def _index_rows(store, ids) -> list[KnowledgeRevisionRef]:
    for entry_id in ids:
        await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(
                entry_id=entry_id,
                text=f"Returns of SKU 4411 take 30 days ({entry_id}).",
                basis=[
                    KnowledgeBasisItem(
                        kind="catalog_row", reference=f"products/{entry_id}", observed_at=_OBSERVED
                    )
                ],
            )
        )
    return [KnowledgeRevisionRef(entry_id=entry_id, revision=1) for entry_id in ids]


_GONE = KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE, title="Gone")


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_one_result_raises_its_flags_a_few_at_a_time(backend, tmp_path, request) -> None:
    async def run():
        store, notices = _open_stores(backend, tmp_path, request)
        try:
            refs = await _index_rows(store, [f"row-{index}" for index in range(30)])
            writer = _CountingWriter(notices)
            checks = _checks(Catalog(_GONE), max_concurrency=3, deadline_seconds=30)
            found = await check_knowledge_at_use(
                KnowledgeCheckBinding(checks, notices=notices, writer=writer),
                refs,
                knowledge=scoped_knowledge_reader(store, _SCOPE),
                session_id="s",
            )
            raised = await list_knowledge_flags(notices)
            return writer, found, raised, refs
        finally:
            if backend != "memory":
                await notices.close()
                await store.close()

    writer, found, raised, refs = asyncio.run(run())
    # No more raises at once than the result's store calls, and every flag raised and
    # shown before the result returns.
    assert writer.most == 3
    assert writer.raised == 30
    assert sorted(flag.ref.entry_id for flag in raised) == sorted(ref.entry_id for ref in refs)
    assert set(found.flags) == set(refs) and not found.unchecked


def test_a_flag_is_raised_while_another_revisions_check_still_runs() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        refs = await _index_rows(store, ["slow", "gone"])
        opened = asyncio.Event()

        async def catalog(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
            if subject.entry.id == "gone":
                return _GONE
            await opened.wait()
            return KnowledgeCheckVerdict.still_correct()

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="catalog-rows",
                    reasons=frozenset({"catalog_row_removed"}),
                    run=catalog,
                    basis_kinds=frozenset({"catalog_row"}),
                )
            ],
            max_concurrency=2,
            deadline_seconds=30,
        )
        notices = InMemoryNoticeStore()
        writer = _CountingWriter(notices)
        use = asyncio.ensure_future(
            check_knowledge_at_use(
                KnowledgeCheckBinding(checks, notices=notices, writer=writer),
                refs,
                knowledge=scoped_knowledge_reader(store, _SCOPE),
                session_id="s",
            )
        )
        async with asyncio.timeout(10):
            while writer.raised < 1:
                await asyncio.sleep(0.01)
        # The flag landed while the slow check still holds its own turn.
        assert not opened.is_set() and not use.done()
        opened.set()
        return await use, refs

    found, refs = asyncio.run(run())
    assert list(found.flags) == [refs[1]] and not found.unchecked


def test_flag_raises_cut_off_by_the_deadline_leave_their_revisions_unchecked() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        refs = await _index_rows(store, [f"row-{index}" for index in range(6)])
        notices = InMemoryNoticeStore()
        # A notice store far slower than the deadline: raises wait their turn or hang.
        writer = _CountingWriter(notices, delay=10)
        checks = _checks(Catalog(_GONE), max_concurrency=2, deadline_seconds=0.5)
        started = time.monotonic()
        found = await check_knowledge_at_use(
            KnowledgeCheckBinding(checks, notices=notices, writer=writer),
            refs,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
        )
        return found, time.monotonic() - started, writer.most, refs

    found, elapsed, most, refs = asyncio.run(run())
    assert elapsed < 5  # the deadline, not the 10 s a raise takes
    assert most == 2
    assert not found.flags and found.unchecked == set(refs)


def test_a_slow_notice_store_leaves_the_results_correct_revisions_checked() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        refs = await _index_rows(store, ["gone-1", "gone-2", "kept"])

        async def catalog(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
            if subject.entry.id == "kept":
                # Judged after both raises hold every one of their turns.
                await asyncio.sleep(0.05)
                return KnowledgeCheckVerdict.still_correct()
            return _GONE

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="catalog-rows",
                    reasons=frozenset({"catalog_row_removed"}),
                    run=catalog,
                    basis_kinds=frozenset({"catalog_row"}),
                )
            ],
            max_concurrency=2,
            deadline_seconds=1,
        )
        notices = InMemoryNoticeStore()
        writer = _CountingWriter(notices, delay=10)
        found = await check_knowledge_at_use(
            KnowledgeCheckBinding(checks, notices=notices, writer=writer),
            refs,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
        )
        return found, refs

    found, refs = asyncio.run(run())
    # The raises hang past the deadline; the knowledge-store calls of the revision found
    # still correct never waited behind them.
    assert found.unchecked == set(refs[:2]) and not found.flags


def _subject_store_entry():
    return KnowledgeIndexRequest(
        entry_id="returns",
        text="Returns of SKU 4411 take 30 days.",
        basis=[
            KnowledgeBasisItem(kind="catalog_row", reference="products/4411", observed_at=_OBSERVED)
        ],
    )


def test_max_concurrency_bounds_checks_across_concurrent_results() -> None:
    running = {"now": 0, "most": 0}

    async def slow(_subject):
        running["now"] += 1
        running["most"] = max(running["most"], running["now"])
        await asyncio.sleep(0.05)
        running["now"] -= 1
        return KnowledgeCheckVerdict.still_correct()

    async def run():
        store = CountingStore(access_scope=_SCOPE)
        refs = []
        for index in range(6):
            await KnowledgeIndexer(store).index_text(
                KnowledgeIndexRequest(
                    entry_id=f"e{index}",
                    text=f"Entry {index}",
                    basis=[
                        KnowledgeBasisItem(
                            kind="catalog_row", reference=f"p/{index}", observed_at=_OBSERVED
                        )
                    ],
                )
            )
            refs.append(KnowledgeRevisionRef(entry_id=f"e{index}", revision=1))
        checks = KnowledgeChecks(
            [
                KnowledgeCheck(id="a", reasons=frozenset({"a_bad"}), run=slow, fresh_for=EVERY_USE),
                KnowledgeCheck(id="b", reasons=frozenset({"b_bad"}), run=slow, fresh_for=EVERY_USE),
            ],
            max_concurrency=2,
            deadline_seconds=5,
        )
        binding = KnowledgeCheckBinding(checks)
        reader = scoped_knowledge_reader(store, _SCOPE)
        results = await asyncio.gather(
            *(
                knowledge_use_notes(
                    refs, flags=None, knowledge=reader, session_id=f"s{i}", checks=binding
                )
                for i in range(3)
            )
        )
        return results

    results = asyncio.run(run())
    assert running["most"] == 2
    assert all(not notes.unchecked for notes in results)


def test_a_check_that_keeps_passing_never_hides_one_that_now_fails() -> None:
    state = {"a_wrong": False, "a_calls": 0}

    async def check_a(_subject):
        state["a_calls"] += 1
        if state["a_wrong"]:
            return KnowledgeCheckVerdict.wrong("a_bad", _EVIDENCE)
        return KnowledgeCheckVerdict.still_correct()

    async def check_b(_subject):
        return KnowledgeCheckVerdict.still_correct()

    async def run():
        store = await _store()
        clock = Clock()
        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="A", reasons=frozenset({"a_bad"}), run=check_a, fresh_for=timedelta(hours=1)
                ),
                KnowledgeCheck(
                    id="B",
                    reasons=frozenset({"b_bad"}),
                    run=check_b,
                    fresh_for=timedelta(minutes=5),
                ),
            ],
            clock=clock,
        )
        notices = InMemoryNoticeStore()
        binding = KnowledgeCheckBinding(checks, notices=notices)
        reader = scoped_knowledge_reader(store, _SCOPE)
        await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="s0", checks=binding
        )
        state["a_wrong"] = True
        flagged = []
        for index in range(1, 4):
            clock.now += timedelta(minutes=10)
            notes = await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id=f"s{index}", checks=binding
            )
            flagged.append(notes.flagged)
        return flagged

    # The revision is fresh only within the shortest window, and then every check runs.
    assert asyncio.run(run())[0] is True
    assert state["a_calls"] >= 2


def test_withholding_covers_older_revisions_and_every_content_field() -> None:
    async def run():
        store = CountingStore(access_scope=_SCOPE)
        for text in ("Discount code ALPHA-30 for returns.", "Discount code ALPHA-31 for returns."):
            await KnowledgeIndexer(store).index_text(
                KnowledgeIndexRequest(
                    entry_id="promo",
                    text=text,
                    title="Discount ALPHA-31 for returns",
                    labels={"campaign": "ALPHA"},
                    source_uri="https://example.com/ALPHA",
                    basis=[
                        KnowledgeBasisItem(
                            kind="catalog_row", reference="promos/ALPHA", observed_at=_OBSERVED
                        )
                    ],
                )
            )
        checks = _checks(Catalog(KnowledgeCheckVerdict.cannot_tell()), unchecked="withhold")
        ctx = ToolContext(session_id="s", knowledge_store=store)
        # flags=False hides flags only; the checks still run and withhold.
        with knowledge_checks_scope(checks):
            current = await ReadKnowledgeTool(flags=False).run(ctx, {"entry_id": "promo"})
            older = await ReadKnowledgeTool().run(ctx, {"entry_id": "promo", "revision": 1})
            search = await SearchKnowledgeTool(flags=False).run(ctx, {"query": "discount"})
            listed = await ListKnowledgeTool().run(ctx, {})
            found = await FindKnowledgeTool().run(ctx, {"text": "Discount code ALPHA-31"})
            unchecked = await SearchKnowledgeTool(checks=False).run(ctx, {"query": "discount"})
        return current, older, search, listed, found, unchecked

    current, older, search, listed, found, unchecked = asyncio.run(run())
    for result in (current, older, search, listed, found):
        assert "ALPHA" not in result.content
        assert "ALPHA" not in repr(result.structured)
        assert KNOWLEDGE_WITHHELD_LINE in result.content
    [hit] = search.structured["hits"]
    assert (hit["entry_id"], hit["revision"], hit["check"]) == ("promo", 2, "withheld")
    assert hit["labels"] == {} and hit["source_uri"] is None and hit["title"] is None
    # A tool can turn checks off on its own.
    assert "ALPHA-31" in unchecked.content and "check" not in unchecked.structured["hits"][0]


def test_a_failing_applies_predicate_counts_as_cannot_tell() -> None:
    def broken(_subject):
        raise RuntimeError("predicate failed")

    async def run():
        store = await _store()
        catalog = Catalog()
        checks = KnowledgeChecks([catalog.check(applies=broken)])
        notes = await knowledge_use_notes(
            [RETURNS],
            flags=None,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
            checks=KnowledgeCheckBinding(checks),
        )
        return notes, len(catalog.calls)

    notes, calls = asyncio.run(run())
    assert calls == 0 and RETURNS in notes.unchecked


def test_flags_keep_their_own_budget_when_checks_have_a_short_deadline() -> None:
    class SlowishNotices(InMemoryNoticeStore):
        async def _list_prefixed(self, *args, **kwargs):
            await asyncio.sleep(0.3)
            return await super()._list_prefixed(*args, **kwargs)

    async def run():
        store, notices = await _store(), SlowishNotices()
        await raise_knowledge_flag(notices, RETURNS, "other_reason", "Flagged by a person")
        binding = KnowledgeCheckBinding(_checks(Catalog(), deadline_seconds=0.1), notices=notices)
        return await knowledge_use_notes(
            [RETURNS],
            flags=notices,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
            checks=binding,
        )

    notes = asyncio.run(run())
    assert notes.flagged and not notes.flags_unavailable


def test_a_wrong_verdict_shows_without_any_notice_store_unless_flags_are_off() -> None:
    async def run(show_flags: bool, binding_shows: bool):
        store = await _store()
        catalog = Catalog(KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE))
        return await knowledge_use_notes(
            [RETURNS],
            flags=None,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
            checks=KnowledgeCheckBinding(_checks(catalog), show_flags=binding_shows),
            show_flags=show_flags,
        )

    assert asyncio.run(run(True, True)).flagged
    assert not asyncio.run(run(False, True)).flagged
    assert not asyncio.run(run(True, False)).flagged


def _windowed_and_every_use(state):
    async def windowed(_subject):
        state["windowed"] += 1
        return KnowledgeCheckVerdict.still_correct()

    async def every_use(_subject):
        state["every_use"] += 1
        return KnowledgeCheckVerdict.wrong("passed", _EVIDENCE)

    return [
        KnowledgeCheck(
            id="windowed",
            reasons=frozenset({"windowed_bad"}),
            run=windowed,
            fresh_for=timedelta(hours=1),
        ),
        KnowledgeCheck(
            id="every-use",
            reasons=frozenset({"passed"}),
            run=every_use,
            fresh_for=EVERY_USE,
            applies=lambda _subject: state["expired"],
        ),
    ]


def test_an_every_use_check_runs_alone_and_never_drags_the_others_along() -> None:
    state = {"windowed": 0, "every_use": 0, "expired": False}

    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        clock = Clock()
        checks = KnowledgeChecks(_windowed_and_every_use(state), clock=clock)
        binding = KnowledgeCheckBinding(checks, notices=notices)
        reader = scoped_knowledge_reader(store, _SCOPE)

        async def use(session: str):
            return await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id=session, checks=binding
            )

        await use("s0")  # confirmed by the windowed check
        state["expired"] = True
        results = []
        for index in range(1, 5):
            clock.now += timedelta(minutes=5)
            results.append(await use(f"s{index}"))
        return results

    results = asyncio.run(run())
    assert state["windowed"] == 1
    assert state["every_use"] == 1  # then its open flag stands for it
    assert all(notes.flagged for notes in results)


def test_a_persons_still_correct_lets_the_other_checks_go_fresh() -> None:
    calls = {"a": 0, "b": 0}

    async def check_a(_subject):
        calls["a"] += 1
        return KnowledgeCheckVerdict.wrong("a_bad", _EVIDENCE)

    async def check_b(_subject):
        calls["b"] += 1
        return KnowledgeCheckVerdict.still_correct()

    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        clock = Clock()
        checks = KnowledgeChecks(
            [
                KnowledgeCheck(id="a", reasons=frozenset({"a_bad"}), run=check_a),
                KnowledgeCheck(id="b", reasons=frozenset({"b_bad"}), run=check_b),
            ],
            fresh_for=timedelta(hours=1),
            clock=clock,
        )
        binding = KnowledgeCheckBinding(checks, notices=notices)
        reader = scoped_knowledge_reader(store, _SCOPE)

        async def use(session: str):
            return await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id=session, checks=binding
            )

        await use("s0")
        [flag] = await list_knowledge_flags(notices)
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="person")
        for index in range(1, 5):
            clock.now += timedelta(minutes=5)
            await use(f"s{index}")
        return await store.read_confirmation("returns", access_scope=_SCOPE)

    confirmation = asyncio.run(run())
    # Both windowed checks ran once more together to confirm the revision (a's same
    # finding stayed acknowledged and counted as still correct); after that it is fresh.
    assert calls == {"a": 2, "b": 2}
    assert confirmation is not None


def test_one_result_reads_a_tools_own_flag_store_once_alongside_the_checks() -> None:
    class CountingNotices(InMemoryNoticeStore):
        def __init__(self) -> None:
            super().__init__()
            self.reads = 0
            self.read_ended: float | None = None

        async def _list_prefixed(self, *args, **kwargs):
            self.reads += 1
            await asyncio.sleep(0.5)
            self.read_ended = time.monotonic()
            return await super()._list_prefixed(*args, **kwargs)

    check_started: list[float] = []

    async def timed(_subject):
        check_started.append(time.monotonic())
        await asyncio.sleep(0.5)
        return KnowledgeCheckVerdict.still_correct()

    async def run():
        store = await _store()
        own, app = CountingNotices(), InMemoryNoticeStore()
        checks = KnowledgeChecks(
            [KnowledgeCheck(id="timed", reasons=frozenset({"t"}), run=timed)],
            fresh_for=EVERY_USE,
            deadline_seconds=5,
            check_timeout_seconds=5,
        )
        await knowledge_use_notes(
            [RETURNS],
            flags=own,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
            checks=KnowledgeCheckBinding(checks, notices=app),
        )
        return own.reads, own.read_ended

    reads, read_ended = asyncio.run(run())
    assert reads == 1
    # The check started while the tool's own flag read was still under way.
    assert len(check_started) == 1 and read_ended is not None
    assert check_started[0] < read_ended


def test_withheld_rows_carry_no_score_a_model_could_climb() -> None:
    async def run():
        store = await _store()
        ctx = ToolContext(session_id="s", knowledge_store=store)
        checks = _checks(Catalog(KnowledgeCheckVerdict.cannot_tell()), unchecked="withhold")
        with knowledge_checks_scope(checks):
            found = await FindKnowledgeTool().run(ctx, {"text": "Returns of SKU 4411 take 30"})
            search = await SearchKnowledgeTool().run(ctx, {"query": "returns 4411"})
        return found, search

    found, search = asyncio.run(run())
    [row] = [row for row in found.structured["matches"] if row["entry_id"] == "returns"]
    assert row["score"] is None and "score" not in found.content.split("returns (")[1].split(")")[0]
    [hit] = [hit for hit in search.structured["hits"] if hit["entry_id"] == "returns"]
    assert all(hit[key] is None for key in ("score", "rank", "score_kind", "reason"))


def test_an_app_closes_only_the_checks_it_created() -> None:
    async def run():
        given = KnowledgeChecks([valid_until_check()])
        app = CayuApp(enable_logging=False, knowledge_checks=given)
        await app.aclose()
        own = CayuApp(enable_logging=False)
        await own.aclose()
        reused = CayuApp(enable_logging=False, knowledge_checks=given)
        await reused.aclose()
        return given, own.knowledge_checks

    given, own = asyncio.run(run())
    assert not given.health().closed and own.health().closed


@pytest.mark.parametrize("show_flags", [True, False])
@pytest.mark.parametrize("binding_store", [True, False])
@pytest.mark.parametrize("display", ["none", "binding", "own"])
def test_a_revision_a_check_found_wrong_stays_marked_on_every_later_use(
    display: str, binding_store: bool, show_flags: bool
) -> None:
    async def run():
        store = await _store()
        checks_store = InMemoryNoticeStore() if binding_store else None
        own = InMemoryNoticeStore()
        flags = {"none": None, "binding": checks_store, "own": own}[display]
        catalog = Catalog(KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE))
        binding = KnowledgeCheckBinding(_checks(catalog), notices=checks_store)
        reader = scoped_knowledge_reader(store, _SCOPE)
        marked = []
        for session in ("s1", "s1", "s2"):
            notes = await knowledge_use_notes(
                [RETURNS],
                flags=flags,
                knowledge=reader,
                session_id=session,
                checks=binding,
                show_flags=show_flags,
            )
            marked.append(notes.flagged)
        return marked, len(catalog.calls)

    marked, calls = asyncio.run(run())
    assert marked == [show_flags] * 3
    if binding_store:
        # The later uses show the stored flag; the check isn't run again.
        assert calls == 1


def test_a_tool_under_the_checks_scope_alone_keeps_showing_the_flag() -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        catalog = Catalog(KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE))
        ctx = ToolContext(session_id="s", knowledge_store=store)
        results = []
        with knowledge_checks_scope(_checks(catalog), notices=notices, writer=notices):
            for _ in range(2):
                results.append(await ReadKnowledgeTool().run(ctx, {"entry_id": "returns"}))
        other = ToolContext(session_id="s2", knowledge_store=store)
        with knowledge_checks_scope(_checks(catalog), notices=notices, writer=notices):
            results.append(await SearchKnowledgeTool().run(other, {"query": "returns"}))
        return results, len(catalog.calls)

    results, calls = asyncio.run(run())
    assert calls == 1
    for result in results:
        assert "May be out of date" in result.content


def test_a_check_must_be_async() -> None:
    async def async_check(_subject):
        return KnowledgeCheckVerdict.still_correct()

    class AsyncCallable:
        async def __call__(self, _subject):
            return KnowledgeCheckVerdict.still_correct()

    def blocking(_subject):
        return KnowledgeCheckVerdict.still_correct()

    for run in (async_check, functools.partial(async_check), AsyncCallable()):
        KnowledgeCheck(id="ok", reasons=frozenset({"r"}), run=run)
    for run in (blocking, lambda subject: async_check(subject)):
        with pytest.raises(TypeError, match="async function.*asyncio.to_thread"):
            KnowledgeCheck(id="sync", reasons=frozenset({"r"}), run=run)


def _entries_store(count: int):
    async def build():
        store = CountingStore(access_scope=_SCOPE)
        refs = []
        for index in range(count):
            await KnowledgeIndexer(store).index_text(
                KnowledgeIndexRequest(
                    entry_id=f"e{index}",
                    text=f"Entry {index}",
                    basis=[
                        KnowledgeBasisItem(
                            kind="catalog_row", reference=f"p/{index}", observed_at=_OBSERVED
                        )
                    ],
                )
            )
            refs.append(KnowledgeRevisionRef(entry_id=f"e{index}", revision=1))
        return store, refs

    return build()


def test_a_check_that_ignores_cancellation_keeps_its_slot_visibly_but_not_the_result() -> None:
    release = asyncio.Event

    async def run():
        store, refs = await _entries_store(2)
        stop = release()

        async def stubborn(_subject):
            while not stop.is_set():
                try:
                    await asyncio.sleep(0.01)
                except asyncio.CancelledError:
                    continue  # ignores cancellation
            return KnowledgeCheckVerdict.still_correct()

        checks = KnowledgeChecks(
            [KnowledgeCheck(id="stubborn", reasons=frozenset({"s"}), run=stubborn)],
            fresh_for=EVERY_USE,
            deadline_seconds=0.2,
            max_concurrency=1,
        )
        binding = KnowledgeCheckBinding(checks)
        reader = scoped_knowledge_reader(store, _SCOPE)
        started = time.monotonic()
        first = await knowledge_use_notes(
            [refs[0]], flags=None, knowledge=reader, session_id="s", checks=binding
        )
        elapsed = time.monotonic() - started
        holding = checks.health()
        # Its slot is still taken, so the next check can't start within its deadline.
        second = await knowledge_use_notes(
            [refs[1]], flags=None, knowledge=reader, session_id="t", checks=binding
        )
        stop.set()
        for _ in range(100):
            if not checks.health().running:
                break
            await asyncio.sleep(0.01)
        return first, elapsed, holding, second, checks.health()

    first, elapsed, holding, second, after = asyncio.run(run())
    assert elapsed < 5 and refs_unchecked(first)  # it never ends by itself
    assert holding.running == 1 and refs_unchecked(second)
    assert after.running == 0 and after.waiting == 0


def refs_unchecked(notes) -> bool:
    return bool(notes.unchecked)


def test_a_check_with_no_time_left_is_not_started() -> None:
    calls = []

    async def check(_subject):
        calls.append(1)
        return KnowledgeCheckVerdict.still_correct()

    async def run():
        from cayu.knowledge.checks import _run_group

        store, _refs = await _entries_store(1)
        entry = await store.get_entry("e0", access_scope=_SCOPE)
        from cayu.knowledge.records import current_knowledge_validity

        subject = KnowledgeCheckSubject(
            entry=entry,
            validity=current_knowledge_validity(entry),
            trigger="at_use",
            checked_at=datetime.now(UTC),
        )
        checks = KnowledgeChecks([KnowledgeCheck(id="c", reasons=frozenset({"c"}), run=check)])
        loop = asyncio.get_running_loop()
        [verdict] = await _run_group(
            checks, checks.checks, subject, reader=None, deadline=loop.time()
        )
        return verdict, checks.health()

    verdict, health = asyncio.run(run())
    assert verdict.outcome == "cannot_tell" and calls == [] and health.running == 0


def test_a_cancelled_result_leaves_no_check_running() -> None:
    async def run():
        store, refs = await _entries_store(3)
        entered = asyncio.Event()

        async def slow(_subject):
            entered.set()
            await asyncio.sleep(5)
            return KnowledgeCheckVerdict.still_correct()

        checks = KnowledgeChecks(
            [KnowledgeCheck(id="slow", reasons=frozenset({"s"}), run=slow)],
            fresh_for=EVERY_USE,
            deadline_seconds=10,
            check_timeout_seconds=10,
        )
        task = asyncio.ensure_future(
            knowledge_use_notes(
                refs,
                flags=None,
                knowledge=scoped_knowledge_reader(store, _SCOPE),
                session_id="s",
                checks=KnowledgeCheckBinding(checks),
            )
        )
        await entered.wait()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        for _ in range(100):
            if not checks.health().running:
                break
            await asyncio.sleep(0.01)
        return checks.health(), [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    health, left = asyncio.run(run())
    assert health.running == 0 and health.waiting == 0
    assert left == []


def test_the_slot_counter_holds_its_bound_across_loops() -> None:
    import random

    from cayu.knowledge._check_slots import CheckSlots

    limit = 3
    slots = CheckSlots(limit)
    seen = {"most": 0, "acquired": 0}
    seen_lock = threading.Lock()

    async def caller(rng: random.Random) -> None:
        await asyncio.sleep(rng.random() * 0.3)
        kind = rng.choice(["plain", "timeout", "cancel"])
        if kind == "cancel":
            task = asyncio.ensure_future(slots.acquire(1.0))
            await asyncio.sleep(rng.random() * 0.01)
            task.cancel()
            try:
                if await task:
                    slots.release()
            except asyncio.CancelledError:
                pass
            return
        if not await slots.acquire(0.0 if kind == "timeout" else 2.0):
            return
        with seen_lock:
            seen["most"] = max(seen["most"], slots.held)
            seen["acquired"] += 1
        try:
            await asyncio.sleep(rng.random() * 0.01)
        finally:
            slots.release()

    def loop_in_thread(seed: int) -> None:
        rng = random.Random(seed)

        async def main() -> None:
            await asyncio.gather(*(caller(rng) for _ in range(100)))

        asyncio.run(main())

    runners = [threading.Thread(target=loop_in_thread, args=(seed,)) for seed in (1, 2, 3)]
    for runner in runners:
        runner.start()
    for runner in runners:
        runner.join(30)
    assert not any(runner.is_alive() for runner in runners)
    assert slots.held == 0 and slots.waiting == 0
    assert seen["most"] <= limit and seen["acquired"] > 50
    slots.close()

    async def after_close() -> bool:
        return await slots.acquire(1.0)

    assert asyncio.run(after_close()) is False


def test_check_slots_wakes_only_eligible_waiters_in_o1(monkeypatch: pytest.MonkeyPatch) -> None:
    from cayu.knowledge import _check_slots as slots_module
    from cayu.knowledge._check_slots import CheckSlots

    async def run() -> None:
        slots = CheckSlots(limit=2)
        assert slots.try_acquire(2) is True

        # Enqueue 100 waiters needing 2 slots and 100 waiters needing 1 slot.
        waiters_2 = [asyncio.create_task(slots.acquire(5.0, count=2)) for _ in range(100)]
        waiters_1 = [asyncio.create_task(slots.acquire(5.0, count=1)) for _ in range(100)]
        while slots.waiting < 200:
            await asyncio.sleep(0.005)

        loop = asyncio.get_running_loop()
        woken_calls = 0
        original_call = loop.call_soon_threadsafe

        def count_wakes(callback, *args, **kwargs):
            nonlocal woken_calls
            if callback is slots_module._notify:
                woken_calls += 1
            return original_call(callback, *args, **kwargs)

        try:
            with monkeypatch.context() as patched:
                patched.setattr(loop, "call_soon_threadsafe", count_wakes)
                # Releasing 1 slot (free=1) must wake only 1 count=1 waiter, never count=2 or all 200.
                slots.release(1)
                assert woken_calls == 1
                # Let that 1 waiter acquire its slot and confirm it is from waiters_1.
                done, _ = await asyncio.wait(
                    waiters_1, return_when=asyncio.FIRST_COMPLETED, timeout=1.0
                )
                assert len(done) == 1 and next(iter(done)).result() is True
                assert all(not task.done() for task in waiters_2)

                # Release both slots (free=2): must wake at most 2 waiters (here 1 count=2 waiter).
                woken_calls = 0
                slots.release(2)
                assert woken_calls <= 2
                done2, _ = await asyncio.wait(
                    waiters_2, return_when=asyncio.FIRST_COMPLETED, timeout=1.0
                )
                assert len(done2) == 1 and next(iter(done2)).result() is True
                slots.release(2)
        finally:
            slots.close()
            await asyncio.gather(*waiters_2, *waiters_1)
        assert slots.held == 0 and slots.waiting == 0

    asyncio.run(run())


def test_check_slots_cascades_wakeup_on_cancel_closed_loop_and_stolen_slot() -> None:
    from cayu.knowledge._check_slots import CheckSlots

    async def run() -> None:
        # 1. Cancelled woken waiter cascades its wakeup to the next waiter.
        slots = CheckSlots(limit=1)
        assert slots.try_acquire(1) is True
        first = asyncio.create_task(slots.acquire(5.0, count=1))
        second = asyncio.create_task(slots.acquire(5.0, count=1))
        while slots.waiting < 2:
            await asyncio.sleep(0.005)
        # Release pops `first` and schedules `_notify`; cancelling `first` before it runs
        # must still wake `second`.
        slots.release(1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await asyncio.wait_for(second, timeout=1.0) is True
        slots.release(1)
        assert slots.held == 0 and slots.waiting == 0

        # 2. A woken count=2 waiter that finds only 1 slot free re-enqueues and cascades
        #    to a waiting count=1 waiter instead of stranding the free slot.
        slots3 = CheckSlots(limit=2)
        assert slots3.try_acquire(2) is True
        big = asyncio.create_task(slots3.acquire(5.0, count=2))
        while slots3.waiting < 1:
            await asyncio.sleep(0.005)
        small = asyncio.create_task(slots3.acquire(5.0, count=1))
        while slots3.waiting < 2:
            await asyncio.sleep(0.005)
        # Release 2 slots (wakes `big` first because it arrived first), then steal 1 slot
        # before `big` resumes: `big` cannot take 2 slots and must cascade to `small`.
        slots3.release(2)
        assert slots3.try_acquire(1) is True
        assert await asyncio.wait_for(small, timeout=1.0) is True
        assert not big.done()
        slots3.release(2)
        assert await asyncio.wait_for(big, timeout=1.0) is True
        slots3.release(2)
        assert slots3.held == 0 and slots3.waiting == 0

    asyncio.run(run())

    # 3. Closed event loop on earlier waiters is dropped and never blocks a live loop.
    slots2 = CheckSlots(limit=1)
    assert slots2.try_acquire(1) is True
    dead_loop = asyncio.new_event_loop()

    dead_tasks: list[asyncio.Task[bool]] = []

    async def queue_dead() -> None:
        dead_tasks.append(dead_loop.create_task(slots2.acquire(5.0, count=1)))
        dead_tasks.append(dead_loop.create_task(slots2.acquire(5.0, count=1)))
        while slots2.waiting < 2:
            await asyncio.sleep(0)

    dead_loop.run_until_complete(queue_dead())
    dead_loop.close()
    assert len(dead_tasks) == 2

    async def run_with_live() -> None:
        live = asyncio.create_task(slots2.acquire(5.0, count=1))
        while slots2.waiting < 3:
            await asyncio.sleep(0.005)
        slots2.release(1)
        assert await asyncio.wait_for(live, timeout=1.0) is True
        slots2.release(1)

    asyncio.run(run_with_live())
    assert slots2.held == 0 and slots2.waiting == 0


def test_check_slots_stalled_loop_does_not_strand_waiter_on_another_loop() -> None:
    """An event loop that stops running callbacks (without being closed) must never
    consume the only wakeup and strand eligible waiters on another live loop."""
    from cayu.knowledge._check_slots import CheckSlots

    def queue_on_stalled_loop(
        slots: CheckSlots, count: int
    ) -> tuple[asyncio.AbstractEventLoop, asyncio.Task[bool]]:
        stalled_loop = asyncio.new_event_loop()

        async def start() -> asyncio.Task[bool]:
            task = asyncio.create_task(slots.acquire(5.0, count=count))
            before = slots.waiting
            while slots.waiting == before:
                await asyncio.sleep(0)
            return task

        task = stalled_loop.run_until_complete(start())
        assert not stalled_loop.is_closed()
        return stalled_loop, task

    def drain_and_close(loop: asyncio.AbstractEventLoop, task: asyncio.Task[bool]) -> None:
        async def finish() -> None:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        try:
            loop.run_until_complete(finish())
        finally:
            loop.close()

    # 1. Single slot: waiter on stalled loop A queues before waiter on live loop B.
    slots = CheckSlots(limit=1)
    assert slots.try_acquire(1) is True
    stalled_a, task_a = queue_on_stalled_loop(slots, count=1)
    try:

        async def run_live() -> None:
            live_b = asyncio.create_task(slots.acquire(1.0, count=1))
            while slots.waiting < 2:
                await asyncio.sleep(0.005)
            # Releasing the slot must wake loop B even though loop A is stalled (unclosed).
            slots.release(1)
            assert await asyncio.wait_for(live_b, timeout=0.5) is True
            slots.release(1)

        asyncio.run(run_live())
    finally:
        drain_and_close(stalled_a, task_a)
    assert slots.held == 0 and slots.waiting == 0

    # 2. Mixed count=1 and count=2 across stalled loop A and live loop B: both free slots
    #    are usable by loop B even when loop A queued count=2 first and stalled.
    slots2 = CheckSlots(limit=2)
    assert slots2.try_acquire(2) is True
    stalled_2, task_2 = queue_on_stalled_loop(slots2, count=2)
    try:

        async def run_live_mixed() -> None:
            live_1a = asyncio.create_task(slots2.acquire(1.0, count=1))
            live_1b = asyncio.create_task(slots2.acquire(1.0, count=1))
            while slots2.waiting < 3:
                await asyncio.sleep(0.005)
            slots2.release(2)
            got_a, got_b = await asyncio.wait_for(asyncio.gather(live_1a, live_1b), timeout=0.5)
            assert got_a is True and got_b is True
            slots2.release(2)

        asyncio.run(run_live_mixed())
    finally:
        drain_and_close(stalled_2, task_2)
    assert slots2.held == 0 and slots2.waiting == 0


def test_timeouts_below_the_floor_are_refused() -> None:
    from cayu.knowledge.checks import MIN_KNOWLEDGE_CHECK_SECONDS

    too_short = MIN_KNOWLEDGE_CHECK_SECONDS / 2
    with pytest.raises(ValueError, match="timeout_seconds must be at least"):
        Catalog().check(timeout_seconds=too_short)
    with pytest.raises(ValueError, match="check_timeout_seconds must be at least"):
        KnowledgeChecks(check_timeout_seconds=too_short)
    with pytest.raises(ValueError, match="deadline_seconds must be at least"):
        KnowledgeChecks(deadline_seconds=too_short)
    KnowledgeChecks(check_timeout_seconds=MIN_KNOWLEDGE_CHECK_SECONDS)


def test_a_check_that_fails_after_its_result_stopped_waiting_is_logged(caplog) -> None:
    async def run():
        store, refs = await _entries_store(1)
        release = asyncio.Event()

        async def late_failure(_subject):
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                await release.wait()  # ignores the cancellation, then fails
                raise RuntimeError("source went away") from None
            return KnowledgeCheckVerdict.still_correct()

        checks = KnowledgeChecks(
            [KnowledgeCheck(id="late-failure", reasons=frozenset({"l"}), run=late_failure)],
            fresh_for=EVERY_USE,
            deadline_seconds=0.2,
        )
        await knowledge_use_notes(
            refs,
            flags=None,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
            checks=KnowledgeCheckBinding(checks),
        )
        release.set()
        for _ in range(100):
            if not checks.health().running:
                break
            await asyncio.sleep(0.01)
        return checks.health()

    with caplog.at_level(logging.WARNING, logger="cayu.knowledge.checks"):
        health = asyncio.run(run())
    assert health.running == 0
    [record] = [r for r in caplog.records if "after its result stopped waiting" in r.getMessage()]
    assert "late-failure" in record.getMessage() and "RuntimeError" in record.getMessage()
    assert "Entry 0" not in record.getMessage()


def test_a_check_that_queues_for_a_slot_still_gets_its_whole_timeout() -> None:
    async def run():
        store, refs = await _entries_store(2)
        calls = []

        async def slow(subject):
            calls.append(subject.entry.id)
            await asyncio.sleep(0.8)
            return KnowledgeCheckVerdict.still_correct()

        checks = KnowledgeChecks(
            [KnowledgeCheck(id="slow", reasons=frozenset({"s"}), run=slow)],
            fresh_for=EVERY_USE,
            max_concurrency=1,
            deadline_seconds=3,
            check_timeout_seconds=1,
        )
        binding = KnowledgeCheckBinding(checks)
        reader = scoped_knowledge_reader(store, _SCOPE)
        # The second waits about 0.8 s for the slot, then has its full second to run.
        results = await asyncio.gather(
            *(
                knowledge_use_notes(
                    [ref], flags=None, knowledge=reader, session_id=f"s{i}", checks=binding
                )
                for i, ref in enumerate(refs)
            )
        )
        return results, calls

    results, calls = asyncio.run(run())
    assert sorted(calls) == ["e0", "e1"]
    assert not any(notes.unchecked for notes in results)


def test_a_check_left_with_too_little_time_after_waiting_is_not_started(caplog) -> None:
    async def run():
        store, refs = await _entries_store(2)
        calls = []

        async def nearly_the_deadline(subject):
            calls.append(subject.entry.id)
            await asyncio.sleep(0.98)
            return KnowledgeCheckVerdict.still_correct()

        checks = KnowledgeChecks(
            [KnowledgeCheck(id="long", reasons=frozenset({"l"}), run=nearly_the_deadline)],
            fresh_for=EVERY_USE,
            max_concurrency=1,
            deadline_seconds=1.0,
            check_timeout_seconds=1.0,
        )
        binding = KnowledgeCheckBinding(checks)
        reader = scoped_knowledge_reader(store, _SCOPE)
        results = await asyncio.gather(
            *(
                knowledge_use_notes(
                    [ref], flags=None, knowledge=reader, session_id=f"s{i}", checks=binding
                )
                for i, ref in enumerate(refs)
            )
        )
        return results, calls

    with caplog.at_level(logging.WARNING, logger="cayu.knowledge.checks"):
        results, calls = asyncio.run(run())
    # One ran; the other got the slot (or none) too late and was never called.
    assert len(calls) == 1
    assert sum(bool(notes.unchecked) for notes in results) == 1
    assert any(
        "too late to run" in record.getMessage() or "no slot before" in record.getMessage()
        for record in caplog.records
    )


def test_entries_no_check_applies_to_never_wait_behind_checks() -> None:
    async def run():
        store, refs = await _entries_store(30)

        def make(index: int) -> KnowledgeCheck:
            async def run_check(_subject):
                await asyncio.sleep(0.1)
                return KnowledgeCheckVerdict.still_correct()

            return KnowledgeCheck(
                id=f"c{index}",
                reasons=frozenset({f"r{index}"}),
                run=run_check,
                # Only the first applies to these entries.
                basis_kinds=frozenset({"catalog_row" if index == 0 else "other"}),
                fresh_for=EVERY_USE,
            )

        checks = KnowledgeChecks([make(index) for index in range(20)])
        return await knowledge_use_notes(
            refs,
            flags=None,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
            checks=KnowledgeCheckBinding(checks),
        )

    notes = asyncio.run(run())
    assert not notes.unchecked  # all 30 checked within the 2 s deadline


def test_a_scheduled_pass_leaves_room_for_checks_at_use() -> None:
    async def run():
        store, refs = await _entries_store(40)
        notices = InMemoryNoticeStore()
        most = {"scheduled": 0}

        def make(name: str) -> KnowledgeCheck:
            async def run_check(_subject):
                await asyncio.sleep(0.3)
                return KnowledgeCheckVerdict.still_correct()

            return KnowledgeCheck(id=name, reasons=frozenset({f"{name}_bad"}), run=run_check)

        checks = KnowledgeChecks([make("a"), make("b")], fresh_for=EVERY_USE)
        from cayu.knowledge.checks import knowledge_check_producer
        from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance

        maintenance = KnowledgeFlagMaintenance(
            store,
            notices,
            namespace="default",
            access_scope=_SCOPE,
            producers=[
                knowledge_check_producer(
                    checks, store, notices, namespace="default", access_scope=_SCOPE
                )
            ],
        )
        running = asyncio.ensure_future(maintenance.run())
        await asyncio.sleep(0.2)
        binding = KnowledgeCheckBinding(checks)
        reader = scoped_knowledge_reader(store, _SCOPE)
        results = []
        for index in range(5):
            most["scheduled"] = max(most["scheduled"], checks.health().scheduled_running)
            results.append(
                await knowledge_use_notes(
                    refs[index * 4 : index * 4 + 4],
                    flags=None,
                    knowledge=reader,
                    session_id=f"u{index}",
                    checks=binding,
                )
            )
        outcome = await running
        return results, outcome, most, checks.health()

    results, outcome, most, health = asyncio.run(run())
    assert not any(notes.unchecked for notes in results)
    assert outcome.incomplete == ()
    assert 0 < most["scheduled"] <= 4
    assert health.running == 0 and health.scheduled_running == 0 and health.waiting == 0


def test_a_scheduled_slot_comes_back_if_the_shared_wait_is_cancelled() -> None:
    from cayu.knowledge.checks import _take_slots

    async def run():
        checks = KnowledgeChecks(max_concurrency=2)
        loop = asyncio.get_running_loop()
        # Fill the shared slots so the scheduled acquire waits on them.
        assert await checks._slots.acquire(0) and await checks._slots.acquire(0)
        waiting = asyncio.ensure_future(_take_slots(checks, True, loop.time() + 5))
        await asyncio.sleep(0.05)
        held_while_waiting = checks._scheduled_slots.held
        waiting.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await waiting
        after_cancel = checks._scheduled_slots.held
        # And when the shared wait simply runs out.
        gave_up = await _take_slots(checks, True, loop.time() + 0.1)
        checks._slots.release()
        checks._slots.release()
        return held_while_waiting, after_cancel, gave_up, checks.health()

    held_while_waiting, after_cancel, gave_up, health = asyncio.run(run())
    assert held_while_waiting == 1 and after_cancel == 0
    assert gave_up is False
    assert health.running == 0 and health.scheduled_running == 0 and health.waiting == 0


def _case_checks(case: str, calls: dict, seen: list):
    """The checks of one row of the confirmation table: W has a window, E is EVERY_USE."""

    async def windowed(subject):
        calls["W"] += 1
        return KnowledgeCheckVerdict.still_correct()

    def every_use(verdict):
        async def run(subject):
            calls["E"] += 1
            seen.append(subject.validity.basis[0].fingerprint)
            return verdict

        return run

    refresh = KnowledgeCheckVerdict.still_correct(
        [KnowledgeBasisRefresh(kind="catalog_row", reference="products/4411", fingerprint="v2")]
    )
    w = KnowledgeCheck(
        id="W", reasons=frozenset({"w_bad"}), run=windowed, fresh_for=timedelta(hours=1)
    )

    def e(verdict):
        return KnowledgeCheck(
            id="E", reasons=frozenset({"e_bad"}), run=every_use(verdict), fresh_for=EVERY_USE
        )

    wrong = KnowledgeCheckVerdict.wrong("e_bad", _EVIDENCE)
    return {
        "all_windowed": [w],
        "all_every_use": [e(refresh)],
        "mixed_passing": [w, e(refresh)],
        "mixed_wrong": [w, e(wrong)],
        "mixed_cannot_tell": [w, e(KnowledgeCheckVerdict.cannot_tell())],
        "acknowledged": [w, e(wrong)],
        "not_applying": [
            w,
            KnowledgeCheck(
                id="N",
                reasons=frozenset({"n_bad"}),
                run=every_use(refresh),
                basis_kinds=frozenset({"other"}),
            ),
        ],
    }[case]


# case: confirmed after the first use, (W, E) calls after a second use in a new session
_CONFIRMATION_TABLE = {
    "all_windowed": (True, (1, 0)),
    "all_every_use": (True, (0, 2)),
    "mixed_passing": (True, (1, 2)),  # fresh: only E runs again
    "mixed_wrong": (False, (2, 1)),  # E's open flag stands for it; W reruns
    "mixed_cannot_tell": (False, (2, 2)),
    "acknowledged": (True, (1, 2)),  # E is EVERY_USE; its same finding stays quiet so W goes fresh
    "not_applying": (True, (1, 0)),
}


@pytest.mark.parametrize("case", sorted(_CONFIRMATION_TABLE))
def test_when_a_revision_is_confirmed_at_use(case: str) -> None:
    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        calls, seen = {"W": 0, "E": 0}, []
        clock = Clock()
        checks = KnowledgeChecks(_case_checks(case, calls, seen), clock=clock)
        binding = KnowledgeCheckBinding(checks, notices=notices)
        reader = scoped_knowledge_reader(store, _SCOPE)
        if case == "acknowledged":
            flag = await raise_knowledge_flag(
                notices,
                RETURNS,
                "e_bad",
                "Earlier",
                text=f"Contradicted by {_EVIDENCE.source}: {_EVIDENCE.summary}",
            )
            await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="p")
        first = await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="s1", checks=binding
        )
        confirmation = await store.read_confirmation("returns", access_scope=_SCOPE)
        clock.now += timedelta(minutes=5)
        await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="s2", checks=binding
        )
        return first, confirmation, calls, seen

    first, confirmation, calls, seen = asyncio.run(run())
    confirmed, (w_calls, e_calls) = _CONFIRMATION_TABLE[case]
    assert (confirmation is not None) == confirmed
    assert (calls["W"], calls["E"]) == (w_calls, e_calls)
    if case in ("all_every_use", "mixed_passing"):
        # The refreshed fingerprint was recorded, and the next run sees it.
        assert confirmation.basis[0].fingerprint == "v2"
        assert seen == ["v1", "v2"]
    if case == "mixed_cannot_tell":
        assert RETURNS in first.unchecked


def test_a_check_finding_it_wrong_doesnt_make_an_undecided_entry_look_clean() -> None:
    async def run():
        store = CountingStore(access_scope=_SCOPE)
        await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(
                entry_id="promo",
                text="The discount is 30 percent.",
                valid_until=datetime.now(UTC) - timedelta(days=1),
                basis=[
                    KnowledgeBasisItem(
                        kind="catalog_row", reference="promos/spring", observed_at=_OBSERVED
                    )
                ],
            )
        )
        checks = KnowledgeChecks(
            [valid_until_check(), Catalog(KnowledgeCheckVerdict.cannot_tell()).check()],
            unchecked="withhold",
        )
        ctx = ToolContext(session_id="s", knowledge_store=store)
        with knowledge_checks_scope(checks, notices=InMemoryNoticeStore()):
            return await ReadKnowledgeTool(flags=False).run(ctx, {"entry_id": "promo"})

    read = asyncio.run(run())
    assert "30 percent" not in read.content
    assert read.structured["check"] == "withheld" and read.structured["chunks"] == []


def test_an_older_revision_counts_as_unchecked_only_where_a_check_would_judge_it() -> None:
    async def run(checks: KnowledgeChecks, valid_until: datetime | None):
        store = CountingStore(access_scope=_SCOPE)
        for text in ("Old text one.", "New text two."):
            await KnowledgeIndexer(store).index_text(
                KnowledgeIndexRequest(entry_id="e", text=text, valid_until=valid_until)
            )
        ctx = ToolContext(session_id="s", knowledge_store=store)
        with knowledge_checks_scope(checks):
            return await ReadKnowledgeTool().run(ctx, {"entry_id": "e", "revision": 1})

    # valid_until_check applies to neither revision: shown as it is.
    plain = asyncio.run(run(KnowledgeChecks([valid_until_check()], unchecked="withhold"), None))
    assert "Old text one." in plain.content and "check" not in plain.structured
    # It does apply to an older revision whose date has passed: withheld.
    passed = datetime.now(UTC) - timedelta(days=1)
    judged = asyncio.run(run(KnowledgeChecks([valid_until_check()], unchecked="withhold"), passed))
    assert "Old text one." not in judged.content and judged.structured["check"] == "withheld"

    # An applies predicate that raises can't say, so the older revision counts as unchecked.
    def broken(_subject):
        raise RuntimeError("predicate failed")

    async def never(_subject):
        return KnowledgeCheckVerdict.still_correct()

    flaky = KnowledgeCheck(
        id="flaky", reasons=frozenset({"f"}), run=never, applies=broken, without_basis=True
    )
    unsure = asyncio.run(run(KnowledgeChecks([flaky], unchecked="withhold"), None))
    assert "Old text one." not in unsure.content and unsure.structured["check"] == "withheld"
    # The same check with a predicate that says no: shown, so it was the raise that counted.
    declined = KnowledgeCheck(
        id="flaky",
        reasons=frozenset({"f"}),
        run=never,
        applies=lambda _subject: False,
        without_basis=True,
    )
    shown = asyncio.run(run(KnowledgeChecks([declined], unchecked="withhold"), None))
    assert "Old text one." in shown.content and "check" not in shown.structured


class ConfirmCounting(CountingStore):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.confirms = 0

    async def confirm_entry(self, *args, **kwargs):
        self.confirms += 1
        return await super().confirm_entry(*args, **kwargs)


def test_every_use_checks_rewrite_a_confirmation_only_when_it_matters() -> None:
    fingerprint = {"value": "v2"}

    async def refreshing(_subject):
        return KnowledgeCheckVerdict.still_correct(
            [
                KnowledgeBasisRefresh(
                    kind="catalog_row", reference="products/4411", fingerprint=fingerprint["value"]
                )
            ]
        )

    async def run():
        store = ConfirmCounting(access_scope=_SCOPE)
        await KnowledgeIndexer(store).index_text(_subject_store_entry())
        clock = Clock()
        checks = KnowledgeChecks(
            [KnowledgeCheck(id="e", reasons=frozenset({"e"}), run=refreshing, fresh_for=EVERY_USE)],
            clock=clock,
        )
        binding = KnowledgeCheckBinding(checks)
        reader = scoped_knowledge_reader(store, _SCOPE)

        async def use(session: str) -> None:
            await knowledge_use_notes(
                [RETURNS], flags=None, knowledge=reader, session_id=session, checks=binding
            )

        for index in range(10):
            clock.now += timedelta(seconds=2)
            await use(f"s{index}")
        within = store.confirms
        fingerprint["value"] = "v3"
        clock.now += timedelta(seconds=2)
        await use("changed")
        changed = store.confirms
        clock.now += timedelta(seconds=61)
        await use("later")
        stored = await store.read_confirmation("returns", access_scope=_SCOPE)
        return within, changed, store.confirms, stored

    within, changed, later, stored = asyncio.run(run())
    assert within == 1  # ten passing uses within the interval: one write
    assert changed == 2  # a new fingerprint is written at once
    assert later == 3  # and after the interval it is written again
    assert stored.basis[0].fingerprint == "v3"


def test_checks_that_refresh_one_item_differently_dont_confirm_it(caplog) -> None:
    def refreshing(name: str, value: str) -> KnowledgeCheck:
        async def run(_subject):
            return KnowledgeCheckVerdict.still_correct(
                [
                    KnowledgeBasisRefresh(
                        kind="catalog_row", reference="products/4411", fingerprint=value
                    )
                ]
            )

        return KnowledgeCheck(id=name, reasons=frozenset({f"{name}_bad"}), run=run)

    async def run():
        store = await _store()
        checks = KnowledgeChecks([refreshing("first", "v2"), refreshing("second", "v3")])
        notes = await knowledge_use_notes(
            [RETURNS],
            flags=None,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
            checks=KnowledgeCheckBinding(checks),
        )
        return notes, await store.read_confirmation("returns", access_scope=_SCOPE)

    with caplog.at_level(logging.WARNING, logger="cayu.knowledge.checks"):
        notes, confirmation = asyncio.run(run())
    assert confirmation is None and RETURNS in notes.unchecked
    [record] = [r for r in caplog.records if "refreshed the same" in r.getMessage()]
    message = record.getMessage()
    assert "'first'" in message and "'second'" in message and "catalog_row" in message
    assert "products/4411" not in message and "v2" not in message and "v3" not in message


def _wrong_and_undecided(**options) -> KnowledgeChecks:
    async def wrong(_subject):
        return KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE)

    async def undecided(_subject):
        return KnowledgeCheckVerdict.cannot_tell()

    return KnowledgeChecks(
        [
            KnowledgeCheck(id="wrong", reasons=frozenset({"catalog_row_removed"}), run=wrong),
            KnowledgeCheck(id="undecided", reasons=frozenset({"undecided"}), run=undecided),
        ],
        **options,
    )


def test_wrong_and_undecided_together_on_every_tool() -> None:
    async def run(mode: str):
        store, notices = await _store(), InMemoryNoticeStore()
        ctx = ToolContext(session_id="s", knowledge_store=store)
        flags_off = mode == "withhold"
        tool_flags = {"flags": False} if flags_off else {}
        with (
            knowledge_flags_scope(None if flags_off else notices),
            knowledge_checks_scope(_wrong_and_undecided(unchecked=mode), notices=notices),
        ):
            return (
                await SearchKnowledgeTool(**tool_flags).run(ctx, {"query": "returns"}),
                await ReadKnowledgeTool(**tool_flags).run(ctx, {"entry_id": "returns"}),
                await ListKnowledgeTool(**tool_flags).run(ctx, {}),
                await FindKnowledgeTool(**tool_flags).run(ctx, {"text": "Returns of SKU 4411"}),
            )

    for result in asyncio.run(run("mark")):
        assert "May be out of date" in result.content
        assert KNOWLEDGE_UNCHECKED_LINE in result.content
    for result in asyncio.run(run("withhold")):
        assert "May be out of date" not in result.content  # flags are off
        assert KNOWLEDGE_WITHHELD_LINE in result.content
        assert "30 days" not in result.content


def test_a_wrong_verdict_stands_when_the_stores_identity_fails_after_the_check() -> None:
    class FlakyIdentity(InMemoryKnowledgeStore):
        """Gives its identity once, then fails as a store briefly unreachable does."""

        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self.identity_reads = 0

        async def read_store_identity(self) -> str:
            self.identity_reads += 1
            if self.identity_reads > 1:
                raise ConnectionError("unreachable for a moment")
            return "c" * 32

    async def run():
        store = FlakyIdentity(access_scope=_SCOPE)
        refs = await _index_rows(store, ["gone"])
        notices = InMemoryNoticeStore()
        catalog = Catalog(_GONE)
        found = await check_knowledge_at_use(
            KnowledgeCheckBinding(_checks(catalog), notices=notices),
            refs,
            knowledge=scoped_knowledge_reader(store, _SCOPE),
            session_id="s",
        )
        return found, refs, catalog

    found, refs, catalog = asyncio.run(run())
    # The check ran and found the entry wrong: the use still shows that, unrecorded,
    # rather than dropping the verdict and marking the revision unchecked.
    assert len(catalog.calls) == 1
    assert [flag.reason for flag in found.flags[refs[0]]] == ["catalog_row_removed"]
    assert refs[0] not in found.unchecked


@pytest.mark.parametrize("trigger", ["at_use", "scheduled", "on_change"])
def test_acknowledged_finding_stays_quiet_and_different_finding_reopens(
    trigger: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cayu.notices as notices_module
    from cayu.knowledge.checks import KnowledgeCorrection, knowledge_check_producer
    from cayu.knowledge.corrections import find_knowledge_correction
    from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
    from cayu.knowledge.on_change import recheck_knowledge_on_change

    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        clock = Clock()
        clock.now = datetime.now(UTC) - timedelta(days=2)
        monkeypatch.setattr(notices_module, "_now", clock)
        source = {"version": "2.5.0", "reason": "version_changed"}
        calls = 0

        async def check(_subject):
            nonlocal calls
            calls += 1
            return KnowledgeCheckVerdict.wrong(
                source["reason"],
                KnowledgeContradictionEvidence(
                    source="VERSION", summary=f"It says {source['version']}."
                ),
                title="Version changed",
                correction=KnowledgeCorrection(text=f"The current version is {source['version']}."),
            )

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="version",
                    reasons=frozenset({"version_changed", "file_removed"}),
                    run=check,
                    fresh_for=timedelta(hours=1),
                )
            ],
            clock=clock,
        )
        binding = KnowledgeCheckBinding(checks, notices=notices)
        reader = scoped_knowledge_reader(store, _SCOPE)

        async def run_trigger(session: str):
            if trigger == "at_use":
                return await knowledge_use_notes(
                    [RETURNS], flags=notices, knowledge=reader, session_id=session, checks=binding
                )
            if trigger == "scheduled":
                maintenance = KnowledgeFlagMaintenance(
                    store,
                    notices,
                    namespace="default",
                    access_scope=_SCOPE,
                    producers=[
                        knowledge_check_producer(
                            checks, store, notices, namespace="default", access_scope=_SCOPE
                        )
                    ],
                )
                await maintenance.run(now=clock.now)
                return await knowledge_use_notes(
                    [RETURNS], flags=notices, knowledge=reader, reader_scope=_SCOPE
                )
            await recheck_knowledge_on_change(
                checks,
                store,
                notices,
                kind="catalog_row",
                reference="products/4411",
                access_scope=_SCOPE,
                deadline_seconds=10,
            )
            return await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, reader_scope=_SCOPE
            )

        # First finding opens occurrence 1 and marks the entry.
        first_notes = await run_trigger("s1")
        assert first_notes.flagged
        [flag] = await list_knowledge_flags(notices)
        assert (flag.reason, flag.status, flag.notice.occurrence) == ("version_changed", "open", 1)
        assert flag.text == "Contradicted by VERSION: It says 2.5.0."

        acked = await notices.acknowledge_notice(
            flag.notice.key, flag.notice.occurrence, by="person", reason="still holds"
        )
        # Advance past freshness so at_use runs the check again.
        clock.now += timedelta(hours=2)

        # Same finding after acknowledgement stays quiet and allows confirmation.
        same_notes = await run_trigger("s2")
        assert not same_notes.flagged
        assert await list_knowledge_flags(notices) == []
        current_same = await notices.get_notice(flag.notice.key)
        assert current_same == acked
        assert await store.read_confirmation("returns", access_scope=_SCOPE) is not None

        # Different evidence under the same reason opens occurrence 2 and keeps occurrence 1's text.
        source["version"] = "3.0.0"
        clock.now += timedelta(hours=2)
        changed_notes = await run_trigger("s3")
        assert changed_notes.flagged
        [reopened] = await list_knowledge_flags(notices)
        assert (reopened.reason, reopened.status, reopened.notice.occurrence) == (
            "version_changed",
            "open",
            2,
        )
        assert reopened.text == "Contradicted by VERSION: It says 3.0.0."
        earlier = await notices.get_notice_occurrence(flag.notice.key, 1)
        assert earlier is not None
        assert (earlier.status, earlier.text, earlier.acknowledged_by) == (
            "acknowledged",
            "Contradicted by VERSION: It says 2.5.0.",
            "person",
        )
        entry = await store.get_entry("returns", access_scope=_SCOPE)
        assert entry is not None
        _, proposal = await find_knowledge_correction(
            lambda entry_id: store.get_entry(entry_id, access_scope=_SCOPE),
            entry,
            "version_changed",
        )
        assert proposal is not None and proposal.text == "The current version is 3.0.0."

        # Acknowledge occurrence 2, then raise another reason owned by the same check.
        await notices.acknowledge_notice(
            reopened.notice.key, reopened.notice.occurrence, by="person"
        )
        source["reason"] = "file_removed"
        source["version"] = "4.0.0"
        clock.now += timedelta(hours=2)
        other_notes = await run_trigger("s4")
        assert other_notes.flagged
        open_flags = await list_knowledge_flags(notices)
        assert [(f.reason, f.status, f.text) for f in open_flags] == [
            ("file_removed", "open", "Contradicted by VERSION: It says 4.0.0.")
        ]
        kept_v2 = await notices.get_notice(reopened.notice.key)
        assert kept_v2 is not None and kept_v2.text == "Contradicted by VERSION: It says 3.0.0."

    asyncio.run(run())


def test_at_use_acknowledged_flag_respects_freshness_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cayu.notices as notices_module
    from cayu.knowledge.checks import UNTIL_CHANGED

    async def run() -> None:
        # 1. Plain default check (plain_floor) and windowed check (fresh_for):
        #    skipped inside freshness, run after it.
        for fresh_for, inside, outside in (
            (None, timedelta(seconds=30), timedelta(seconds=90)),
            (timedelta(hours=1), timedelta(minutes=30), timedelta(hours=2)),
        ):
            store, notices = await _store(), InMemoryNoticeStore()
            clock = Clock()
            clock.now = datetime.now(UTC) - timedelta(days=2)
            monkeypatch.setattr(notices_module, "_now", clock)
            calls = 0
            version = {"v": "2.5.0"}

            async def check(_subject, *, _v=version):
                nonlocal calls
                calls += 1
                return KnowledgeCheckVerdict.wrong(
                    "version_changed",
                    KnowledgeContradictionEvidence(source="VERSION", summary=f"It says {_v['v']}."),
                )

            checks = KnowledgeChecks(
                [
                    KnowledgeCheck(
                        id="version",
                        reasons=frozenset({"version_changed"}),
                        run=check,
                        fresh_for=fresh_for,
                    )
                ],
                clock=clock,
            )
            binding = KnowledgeCheckBinding(checks, notices=notices)
            reader = scoped_knowledge_reader(store, _SCOPE)

            await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id="s1", checks=binding
            )
            assert calls == 1
            [flag] = await list_knowledge_flags(notices)
            # While the flag is open, advancing past freshness still skips the check.
            clock.now += outside
            await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id="s2", checks=binding
            )
            assert calls == 1

            acked = await notices.acknowledge_notice(
                flag.notice.key, flag.notice.occurrence, by="person"
            )
            ack_at = acked.acknowledged_at
            assert ack_at is not None

            # Inside freshness from acknowledgement: check is not run.
            clock.now = ack_at + inside
            notes_inside = await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id="s3", checks=binding
            )
            assert calls == 1
            assert not notes_inside.flagged

            # Past freshness: check runs, finds same text -> stays quiet and confirms.
            clock.now = ack_at + outside
            notes_after = await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id="s4", checks=binding
            )
            assert calls == 2
            assert not notes_after.flagged
            assert await store.read_confirmation("returns", access_scope=_SCOPE) is not None

            # Inside freshness from that confirmation: check rests again.
            clock.now += inside
            await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id="s5", checks=binding
            )
            assert calls == 2

            # Past freshness with new evidence: check runs and reopens.
            version["v"] = "3.0.0"
            clock.now += outside
            notes_new = await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id="s6", checks=binding
            )
            assert calls == 3
            assert notes_new.flagged

        # 2. EVERY_USE check runs on every use after acknowledgement.
        store, notices = await _store(), InMemoryNoticeStore()
        clock = Clock()
        clock.now = datetime.now(UTC) - timedelta(days=2)
        monkeypatch.setattr(notices_module, "_now", clock)
        every_calls = 0
        every_v = {"v": "1.0"}

        async def every_check(_subject):
            nonlocal every_calls
            every_calls += 1
            return KnowledgeCheckVerdict.wrong(
                "version_changed",
                KnowledgeContradictionEvidence(
                    source="VERSION", summary=f"It says {every_v['v']}."
                ),
            )

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="every",
                    reasons=frozenset({"version_changed"}),
                    run=every_check,
                    fresh_for=EVERY_USE,
                )
            ],
            clock=clock,
        )
        binding = KnowledgeCheckBinding(checks, notices=notices)
        reader = scoped_knowledge_reader(store, _SCOPE)
        await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="e1", checks=binding
        )
        [eflag] = await list_knowledge_flags(notices)
        await notices.acknowledge_notice(eflag.notice.key, eflag.notice.occurrence, by="person")
        notes_same = await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="e2", checks=binding
        )
        assert every_calls == 2 and not notes_same.flagged
        every_v["v"] = "2.0"
        notes_diff = await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="e3", checks=binding
        )
        assert every_calls == 3 and notes_diff.flagged

        # 3. UNTIL_CHANGED check uses acknowledgement time for recheck_floor and fingerprints.
        store, notices = await _store(), InMemoryNoticeStore()
        clock = Clock()
        clock.now = datetime.now(UTC) - timedelta(days=2)
        monkeypatch.setattr(notices_module, "_now", clock)
        fp = {"v": "v1"}
        recheck_v = {"v": "old"}
        recheck_calls = 0

        async def plain_fp(_subject):
            return KnowledgeCheckVerdict.still_correct(
                [
                    KnowledgeBasisRefresh(
                        kind="catalog_row", reference="products/4411", fingerprint=fp["v"]
                    )
                ]
            )

        async def recheck_fn(_subject):
            nonlocal recheck_calls
            recheck_calls += 1
            return KnowledgeCheckVerdict.wrong(
                "recheck_bad",
                KnowledgeContradictionEvidence(
                    source="VERSION", summary=f"It says {recheck_v['v']}."
                ),
            )

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="plain",
                    reasons=frozenset({"plain_bad"}),
                    run=plain_fp,
                    basis_kinds=frozenset({"catalog_row"}),
                    fresh_for=EVERY_USE,
                ),
                KnowledgeCheck(
                    id="recheck",
                    reasons=frozenset({"recheck_bad"}),
                    run=recheck_fn,
                    basis_kinds=frozenset({"catalog_row"}),
                    fresh_for=UNTIL_CHANGED,
                ),
            ],
            clock=clock,
        )
        binding = KnowledgeCheckBinding(checks, notices=notices)
        reader = scoped_knowledge_reader(store, _SCOPE)
        await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="u1", checks=binding
        )
        assert recheck_calls == 1
        [rflag] = await list_knowledge_flags(notices)
        racked = await notices.acknowledge_notice(
            rflag.notice.key, rflag.notice.occurrence, by="person"
        )
        assert racked.acknowledged_at is not None

        # Fingerprint unchanged -> recheck stands, not rerun.
        clock.now = racked.acknowledged_at + timedelta(minutes=20)
        notes_unchanged = await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="u2", checks=binding
        )
        assert recheck_calls == 1 and not notes_unchanged.flagged and not notes_unchanged.unchecked

        # Fingerprint changed inside recheck_floor -> held (not rerun, marked unchecked).
        fp["v"] = "v2"
        clock.now = racked.acknowledged_at + timedelta(minutes=2)
        notes_held = await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="u3", checks=binding
        )
        assert recheck_calls == 1 and RETURNS in notes_held.unchecked

        # Fingerprint changed past recheck_floor with new evidence -> runs and reopens!
        recheck_v["v"] = "new"
        clock.now = racked.acknowledged_at + timedelta(minutes=20)
        notes_reopened = await knowledge_use_notes(
            [RETURNS], flags=notices, knowledge=reader, session_id="u4", checks=binding
        )
        assert recheck_calls == 2 and notes_reopened.flagged
        [rflag2] = await list_knowledge_flags(notices)
        assert (rflag2.notice.occurrence, rflag2.text) == (
            2,
            "Contradicted by VERSION: It says new.",
        )

    asyncio.run(run())


def test_acknowledged_flag_with_writer_only_binding_clears_kept_blocker() -> None:
    from cayu import CayuApp

    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        app = CayuApp(enable_logging=False, notice_store=notices)
        try:

            async def check(_subject):
                return KnowledgeCheckVerdict.wrong(
                    "version_changed",
                    KnowledgeContradictionEvidence(source="VERSION", summary="It says 2.5.0."),
                )

            checks = KnowledgeChecks(
                [
                    KnowledgeCheck(
                        id="version",
                        reasons=frozenset({"version_changed"}),
                        run=check,
                        fresh_for=EVERY_USE,
                    )
                ]
            )
            binding = KnowledgeCheckBinding(checks, notices=None, writer=app)
            reader = scoped_knowledge_reader(store, _SCOPE)

            first = await knowledge_use_notes(
                [RETURNS], flags=None, knowledge=reader, session_id="s1", checks=binding
            )
            assert first.flagged
            [flag] = await list_knowledge_flags(notices)
            await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="person")

            # On the next use, keep_shown sees the prior kept wrong verdict, then the check
            # reruns and _raise returns the acknowledged flag: it clears the blocker and
            # allows confirmation.
            second = await knowledge_use_notes(
                [RETURNS], flags=None, knowledge=reader, session_id="s2", checks=binding
            )
            assert not second.flagged
            assert await store.read_confirmation("returns", access_scope=_SCOPE) is not None
        finally:
            await app.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["wait", "proceed", "on_change"])
def test_stale_check_repeating_acknowledged_finding_does_not_overwrite_concurrent_reopen(
    mode: str,
) -> None:
    from cayu.knowledge.checks import KnowledgeCorrection
    from cayu.knowledge.corrections import find_knowledge_correction
    from cayu.knowledge.on_change import recheck_knowledge_on_change

    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        store_id = await store.read_store_identity()
        first = await raise_knowledge_flag(
            notices,
            RETURNS,
            "version_changed",
            "Version changed",
            text="Contradicted by VERSION: It says 2.5.0.",
            store_id=store_id,
        )
        await notices.acknowledge_notice(
            first.notice.key, first.notice.occurrence, by="person", reason="accepted 2.5.0"
        )

        started = asyncio.Event()
        release = asyncio.Event()

        async def stale_check(_subject):
            started.set()
            await release.wait()
            return KnowledgeCheckVerdict.wrong(
                "version_changed",
                KnowledgeContradictionEvidence(source="VERSION", summary="It says 2.5.0."),
                title="Version changed",
                correction=KnowledgeCorrection(text="The current version is 2.5.0."),
            )

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="version",
                    reasons=frozenset({"version_changed"}),
                    run=stale_check,
                    fresh_for=EVERY_USE,
                )
            ],
            while_rechecking="proceed" if mode == "proceed" else "wait",
            deadline_seconds=5,
            check_timeout_seconds=5,
        )
        binding = KnowledgeCheckBinding(checks, notices=notices)
        reader = scoped_knowledge_reader(store, _SCOPE)

        if mode == "wait":
            task = asyncio.create_task(
                knowledge_use_notes(
                    [RETURNS], flags=notices, knowledge=reader, session_id="s1", checks=binding
                )
            )
            await asyncio.wait_for(started.wait(), timeout=5)
        elif mode == "proceed":
            proceed_notes = await knowledge_use_notes(
                [RETURNS], flags=notices, knowledge=reader, session_id="s1", checks=binding
            )
            assert RETURNS in proceed_notes.rechecking
            await asyncio.wait_for(started.wait(), timeout=5)
            task = None
        else:
            task = asyncio.create_task(
                recheck_knowledge_on_change(
                    checks,
                    store,
                    notices,
                    kind="catalog_row",
                    reference="products/4411",
                    fingerprint="v3",
                    access_scope=_SCOPE,
                    deadline_seconds=5,
                )
            )
            await asyncio.wait_for(started.wait(), timeout=5)

        # While the stale check is waiting with 2.5.0, a concurrent on-change check sees 3.0.0
        # and reopens occurrence 2 with new evidence and a correction for 3.0.0.
        async def fresh_check(_subject):
            return KnowledgeCheckVerdict.wrong(
                "version_changed",
                KnowledgeContradictionEvidence(source="VERSION", summary="It says 3.0.0."),
                title="Version changed",
                correction=KnowledgeCorrection(text="The current version is 3.0.0."),
            )

        fresh_checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="version",
                    reasons=frozenset({"version_changed"}),
                    run=fresh_check,
                )
            ]
        )
        await recheck_knowledge_on_change(
            fresh_checks,
            store,
            notices,
            kind="catalog_row",
            reference="products/4411",
            access_scope=_SCOPE,
            deadline_seconds=5,
        )

        # Now let the stale check finish with its 2.5.0 finding.
        release.set()
        if task is not None:
            result = await asyncio.wait_for(task, timeout=5)
            if mode == "wait":
                assert result.flagged
                assert [f.text for f in result.flags_for(RETURNS)] == [
                    "Contradicted by VERSION: It says 3.0.0."
                ]
            else:
                assert result.confirmed == 0 and result.flagged == 1
        else:
            for _ in range(500):
                if checks.health().rechecking == 0:
                    break
                await asyncio.sleep(0.01)
            assert checks.health().rechecking == 0

        # The stale run must NOT have confirmed the revision or recorded fingerprint "v3".
        assert await store.read_confirmation("returns", access_scope=_SCOPE) is None
        if mode == "on_change":
            retry = await recheck_knowledge_on_change(
                fresh_checks,
                store,
                notices,
                kind="catalog_row",
                reference="products/4411",
                fingerprint="v3",
                access_scope=_SCOPE,
                deadline_seconds=5,
            )
            assert retry.already_current == 0 and retry.flagged == 1

        # Occurrence 2 with 3.0.0 must stay open and intact, occurrence 1 keeps 2.5.0,
        # and the proposed correction remains 3.0.0 (not overwritten with 2.5.0).
        [current] = await list_knowledge_flags(notices)
        assert (current.notice.occurrence, current.status, current.text) == (
            2,
            "open",
            "Contradicted by VERSION: It says 3.0.0.",
        )
        earlier = await notices.get_notice_occurrence(first.notice.key, 1)
        assert earlier is not None
        assert (earlier.status, earlier.text) == (
            "acknowledged",
            "Contradicted by VERSION: It says 2.5.0.",
        )
        entry = await store.get_entry("returns", access_scope=_SCOPE)
        assert entry is not None
        _, proposal = await find_knowledge_correction(
            lambda entry_id: store.get_entry(entry_id, access_scope=_SCOPE),
            entry,
            "version_changed",
        )
        assert proposal is not None and proposal.text == "The current version is 3.0.0."

    asyncio.run(run())
