"""An application can let the model proceed while a recheck at use finishes."""

from __future__ import annotations

import asyncio
import gc
import json
import weakref
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_automatic_recall_context import (
    _direct_context_memory_evidence_key,  # noqa: F401 - the module's autouse key fixture
    _fixture,
    _manifest,
    _policy,
    _request,
)

from cayu import CayuApp
from cayu.knowledge.at_use import (
    KNOWLEDGE_FLAG_NOTE,
    KNOWLEDGE_RECHECKING_LINE,
    KNOWLEDGE_RECHECKING_NOTE,
    KNOWLEDGE_UNCHECKED_LINE,
    KNOWLEDGE_USE_NOTE_TEXTS,
    knowledge_flags_scope,
    knowledge_use_notes,
)
from cayu.knowledge.checks import (
    EVERY_USE,
    MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
    KnowledgeCorrection,
    knowledge_check_producer,
    knowledge_checks_scope,
    scoped_knowledge_reader,
    valid_until_check,
)
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import (
    KNOWLEDGE_CHECKS_CONFIRMER,
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeConfirmer,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.search import KnowledgeListQuery
from cayu.messages import Message, TextPart
from cayu.notices import InMemoryNoticeStore
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ListKnowledgeTool, ReadKnowledgeTool, SearchKnowledgeTool
from cayu.tools.knowledge_lookup import FindKnowledgeTool

_SCOPE = KnowledgeAccessScope.privileged()
RETURNS = KnowledgeRevisionRef(entry_id="returns", revision=1)
_OBSERVED = datetime.now(UTC) - timedelta(days=30)
_EVIDENCE = KnowledgeContradictionEvidence(
    source="product-catalog", summary="SKU 4411 is no longer listed."
)
_WRONG = KnowledgeCheckVerdict.wrong("catalog_row_removed", _EVIDENCE, title="Product delisted")


class Gate:
    """A check the test holds open until it releases it."""

    def __init__(self, verdict: KnowledgeCheckVerdict | None = None) -> None:
        self.verdict = verdict or KnowledgeCheckVerdict.still_correct()
        self.calls: list[KnowledgeCheckSubject] = []
        self.opened = asyncio.Event()
        self.started = asyncio.Event()
        self.ended = 0

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        self.calls.append(subject)
        self.started.set()
        try:
            await self.opened.wait()
        finally:
            self.ended += 1
        return self.verdict

    def check(self, id: str = "catalog-rows", reason: str = "catalog_row_removed", **fields):
        return KnowledgeCheck(
            id=id,
            reasons=frozenset({reason}),
            run=self,
            basis_kinds=frozenset({"catalog_row"}),
            timeout_seconds=MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS,
            **fields,
        )


async def _store(*ids: str) -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    for entry_id in ids or ("returns",):
        await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(
                entry_id=entry_id,
                text=f"Returns of SKU 4411 take 30 days ({entry_id}).",
                title="Returns window",
                basis=[
                    KnowledgeBasisItem(
                        kind="catalog_row",
                        reference=f"products/{entry_id}",
                        fingerprint="v1",
                        observed_at=_OBSERVED,
                    )
                ],
            )
        )
    return store


def _checks_confirmer_for(*ids: str) -> KnowledgeConfirmer:
    return KnowledgeConfirmer(
        type=KnowledgeActorType.SYSTEM, identity=KNOWLEDGE_CHECKS_CONFIRMER, checks=list(ids)
    )


async def _settled(checks: KnowledgeChecks) -> None:
    """Let the rechecks left running finish recording."""

    for _ in range(500):
        if checks.health().rechecking == 0:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("A background recheck never ended.")


async def _tools(store, binding: KnowledgeCheckBinding, notices, *, session_id="session_1"):
    ctx = ToolContext(session_id=session_id, knowledge_store=store)
    with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
        return (
            await SearchKnowledgeTool().run(ctx, {"query": "returns"}),
            await ReadKnowledgeTool().run(ctx, {"entry_id": "returns"}),
            await ListKnowledgeTool().run(ctx, {}),
            await FindKnowledgeTool().run(ctx, {"text": "Returns of SKU 4411"}),
        )


async def _notes(store, binding: KnowledgeCheckBinding, refs, *, session_id="session_1"):
    return await knowledge_use_notes(
        refs,
        flags=binding.notices,
        knowledge=scoped_knowledge_reader(store, _SCOPE),
        session_id=session_id,
        checks=binding,
    )


# ---------------------------------------------------------------------------
# The setting
# ---------------------------------------------------------------------------


def test_waiting_is_the_default_and_proceeding_is_refused_with_withholding() -> None:
    gate = Gate()
    assert KnowledgeChecks().while_rechecking == "wait"
    with pytest.raises(ValueError, match="while_rechecking"):
        KnowledgeChecks(while_rechecking="later")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="while_rechecking"):
        gate.check(while_rechecking="later")
    with pytest.raises(ValueError, match="unchecked='withhold'"):
        KnowledgeChecks(unchecked="withhold", while_rechecking="proceed")
    withholding = KnowledgeChecks(unchecked="withhold")
    with pytest.raises(ValueError, match="unchecked='withhold'"):
        withholding.register(gate.check(while_rechecking="proceed"))
    withholding.register(gate.check(while_rechecking="wait"))

    checks = KnowledgeChecks(while_rechecking="proceed")
    assert checks._proceeds(gate.check())
    assert not checks._proceeds(gate.check(while_rechecking="wait"))
    assert checks.health().rechecking == 0


def test_every_note_a_result_can_end_with_is_known_to_recall() -> None:
    assert KNOWLEDGE_RECHECKING_NOTE in KNOWLEDGE_USE_NOTE_TEXTS
    assert f"{KNOWLEDGE_FLAG_NOTE} {KNOWLEDGE_RECHECKING_NOTE}" in KNOWLEDGE_USE_NOTE_TEXTS


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def test_the_model_sees_the_entry_at_once_and_a_later_use_sees_the_verdict() -> None:
    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        gate = Gate(_WRONG)
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed", wrong="withhold")
        binding = KnowledgeCheckBinding(checks, notices=notices)

        results = await asyncio.wait_for(_tools(store, binding, notices), timeout=10)
        # Four uses, one run: the first started it and the others found it in flight.
        assert len(gate.calls) == 1 and gate.calls[0].trigger == "at_use"
        assert checks.health().rechecking == 1 and checks.health().running == 1
        search, read, _listed, found = results
        for result in results:
            assert KNOWLEDGE_RECHECKING_LINE in result.content
            assert KNOWLEDGE_RECHECKING_NOTE in result.content
            assert KNOWLEDGE_UNCHECKED_LINE not in result.content
            assert "May be out of date:" not in result.content
        assert "30 days" in search.content and "30 days" in read.content
        [hit] = [hit for hit in search.structured["hits"] if hit["entry_id"] == "returns"]
        assert hit["check"] == "rechecking" and hit["text_preview"]
        assert read.structured["check"] == "rechecking" and read.structured["chunks"]
        [match] = [row for row in found.structured["matches"] if row["entry_id"] == "returns"]
        assert match["check"] == "rechecking"
        assert await list_knowledge_flags(notices) == []

        gate.opened.set()
        await _settled(checks)
        [flag] = await list_knowledge_flags(notices)
        assert flag.ref == RETURNS and flag.reason == "catalog_row_removed"
        assert checks.health().running == 0

        # The session that was shown it, and any other, now sees it found out of date.
        for session_id in ("session_1", "session_2"):
            later = await _tools(store, binding, notices, session_id=session_id)
            for result in later:
                assert "Product delisted" in result.content
                assert KNOWLEDGE_RECHECKING_LINE not in result.content
        assert len(gate.calls) == 1

    asyncio.run(run())


def test_a_still_correct_verdict_is_confirmed_at_the_runners_time() -> None:
    async def run() -> None:
        store = await _store()
        clock = datetime(2026, 3, 1, 12, tzinfo=UTC)
        gate = Gate()
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed", clock=lambda: clock)
        binding = KnowledgeCheckBinding(checks)
        notes = await _notes(store, binding, [RETURNS])
        assert notes.check_lines(RETURNS) == [KNOWLEDGE_RECHECKING_LINE]
        assert await store.read_confirmation("returns", access_scope=_SCOPE) is None
        gate.opened.set()
        await _settled(checks)
        confirmation = await store.read_confirmation("returns", access_scope=_SCOPE)
        assert confirmation is not None and confirmation.confirmed_at == clock
        # The confirmation names the check that ran on in the background.
        assert confirmation.confirmed_by == _checks_confirmer_for(gate.check().id)
        # Fresh now: the next use shows it plainly and runs nothing.
        again = await _notes(store, binding, [RETURNS], session_id="session_2")
        assert again.check_lines(RETURNS) == [] and again.note is None
        assert len(gate.calls) == 1

    asyncio.run(run())


def test_a_cheap_check_waits_while_a_slow_one_proceeds() -> None:
    async def run() -> None:
        store = await _store()
        cheap = Gate()
        cheap.opened.set()
        slow = Gate()
        checks = KnowledgeChecks(
            [
                cheap.check("cheap", "cheap_reason", while_rechecking="wait"),
                slow.check("slow", "slow_reason"),
            ],
            while_rechecking="proceed",
        )
        notes = await _notes(store, KnowledgeCheckBinding(checks), [RETURNS])
        assert len(cheap.calls) == 1 and len(slow.calls) == 1
        assert notes.check_state(RETURNS) == "rechecking"
        # Confirmed only once the slow check too found it still correct.
        assert await store.read_confirmation("returns", access_scope=_SCOPE) is None
        slow.opened.set()
        await _settled(checks)
        both = await store.read_confirmation("returns", access_scope=_SCOPE)
        # Both the check the use waited for and the one that ran on are named.
        assert both is not None and both.confirmed_by == _checks_confirmer_for("cheap", "slow")

    asyncio.run(run())


def test_an_every_use_check_reruns_on_each_use_but_never_beside_itself() -> None:
    async def run() -> None:
        store = await _store()
        gate = Gate()
        checks = KnowledgeChecks([gate.check(fresh_for=EVERY_USE)], while_rechecking="proceed")
        binding = KnowledgeCheckBinding(checks)
        for session_id in ("one", "two"):
            notes = await _notes(store, binding, [RETURNS], session_id=session_id)
            assert notes.check_state(RETURNS) == "rechecking"
        assert len(gate.calls) == 1
        gate.opened.set()
        await _settled(checks)
        await _notes(store, binding, [RETURNS], session_id="three")
        assert len(gate.calls) == 2
        await _settled(checks)

    asyncio.run(run())


def test_silent_says_nothing_about_a_recheck_still_running() -> None:
    async def run() -> None:
        store = await _store()
        gate = Gate()
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed", unchecked="silent")
        notes = await _notes(store, KnowledgeCheckBinding(checks), [RETURNS])
        assert notes.check_lines(RETURNS) == [] and notes.note is None
        assert checks.health().rechecking == 1
        gate.opened.set()
        await _settled(checks)

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Interleavings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("change", ["edited", "archived"])
def test_a_verdict_on_a_revision_replaced_meanwhile_is_not_recorded(change: str) -> None:
    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        gate = Gate(_WRONG)
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed")
        binding = KnowledgeCheckBinding(checks, notices=notices)
        await _notes(store, binding, [RETURNS])
        if change == "edited":
            await KnowledgeIndexer(store).index_text(
                KnowledgeIndexRequest(
                    entry_id="returns",
                    text="Returns of SKU 4411 take 45 days.",
                    basis=[
                        KnowledgeBasisItem(
                            kind="catalog_row",
                            reference="products/returns",
                            fingerprint="v2",
                            observed_at=_OBSERVED,
                        )
                    ],
                )
            )
        else:
            await store.transition_entry_status(
                "returns",
                expected_revision=1,
                access_scope=_SCOPE,
                from_status=KnowledgeStatus.ACTIVE,
                to_status=KnowledgeStatus.ARCHIVED,
            )
        gate.opened.set()
        await _settled(checks)
        assert await list_knowledge_flags(notices) == []
        assert await store.read_confirmation("returns", revision=1, access_scope=_SCOPE) is None

    asyncio.run(run())


def test_a_burst_with_every_slot_held_marks_the_rest_not_checked() -> None:
    async def run() -> None:
        ids = ("a", "b", "c")
        store = await _store(*ids)
        gate = Gate()
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed", max_concurrency=2)
        refs = [KnowledgeRevisionRef(entry_id=entry_id, revision=1) for entry_id in ids]
        notes = await asyncio.wait_for(
            _notes(store, KnowledgeCheckBinding(checks), refs), timeout=10
        )
        states = [notes.check_state(ref) for ref in refs]
        assert sorted(states) == ["not_checked", "rechecking", "rechecking"]
        assert checks.health().running == 2 and checks.health().waiting == 0
        gate.opened.set()
        await _settled(checks)
        assert checks.health().running == 0

    asyncio.run(run())


def test_a_check_with_its_own_wait_left_running_holds_only_the_scheduled_share() -> None:
    async def run() -> None:
        ids = ("a", "b", "c")
        store = await _store(*ids)
        long, plain = Gate(), Gate()
        # Four slots, two of them the scheduled share.
        checks = KnowledgeChecks(
            [
                long.check("long", "long_reason", at_use_wait_seconds=5),
                plain.check("plain", "plain_reason"),
            ],
            while_rechecking="proceed",
            max_concurrency=4,
        )
        refs = [KnowledgeRevisionRef(entry_id=entry_id, revision=1) for entry_id in ids]
        notes = await asyncio.wait_for(
            _notes(store, KnowledgeCheckBinding(checks), refs), timeout=10
        )
        # The long check runs on two revisions, the scheduled share, and finds no slot
        # for the third; the plain check still found the two slots left.
        assert len(long.calls) == 2 and len(plain.calls) == 2
        assert checks.health().running == 4 and checks.health().waiting == 0
        assert sorted(notes.check_state(ref) for ref in refs).count("not_checked") >= 1
        long.opened.set()
        plain.opened.set()
        await _settled(checks)
        assert checks.health().running == 0

    asyncio.run(run())


def test_the_scheduled_pass_and_a_use_share_one_run_of_a_check() -> None:
    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        gate = Gate(_WRONG)
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed")
        producer = knowledge_check_producer(
            checks, store, notices, namespace="default", access_scope=_SCOPE
        )
        scan = asyncio.ensure_future(producer.scan())
        await gate.started.wait()
        notes = await _notes(store, KnowledgeCheckBinding(checks, notices=notices), [RETURNS])
        # The pass's run is in flight, so the use starts none and says it is rechecked.
        assert notes.check_state(RETURNS) == "rechecking"
        assert len(gate.calls) == 1 and checks.health().rechecking == 0
        gate.opened.set()
        found = await scan
        assert [finding.ref for finding in found.findings] == [RETURNS]

    asyncio.run(run())


def test_a_drained_recheck_records_nothing_and_the_next_use_starts_again() -> None:
    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        gate = Gate(_WRONG)
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed")
        binding = KnowledgeCheckBinding(checks, notices=notices)
        await _notes(store, binding, [RETURNS])
        await gate.started.wait()
        assert await binding.rechecks.drain(5) is True
        assert gate.ended == 1 and checks.health().running == 0
        assert checks.health().rechecking == 0
        assert await list_knowledge_flags(notices) == []
        # The drained binding starts nothing more: what it shows is not checked.
        after = await _notes(store, binding, [RETURNS])
        assert after.check_state(RETURNS) == "not_checked" and len(gate.calls) == 1
        # Another binding on the same registry starts again.
        again = await _notes(store, KnowledgeCheckBinding(checks, notices=notices), [RETURNS])
        assert again.check_state(RETURNS) == "rechecking" and len(gate.calls) == 2
        checks.close()
        await _settled(checks)
        assert gate.ended == 2 and await list_knowledge_flags(notices) == []

    asyncio.run(run())


def test_app_shutdown_cancels_the_rechecks_it_started() -> None:
    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        app = CayuApp(enable_logging=False, notice_store=notices)
        gate = Gate(_WRONG)
        app.knowledge_checks.register(gate.check(while_rechecking="proceed"))
        binding = app._knowledge_check_binding
        notes = await _notes(store, binding, [RETURNS])
        assert notes.check_state(RETURNS) == "rechecking"
        outcome = await app.aclose(timeout_s=5)
        assert outcome.settled
        [step] = [step for step in outcome.steps if step.subsystem == "knowledge_rechecks"]
        assert step.status == "settled"
        assert app.knowledge_checks.health().rechecking == 0 and gate.ended == 1
        assert await list_knowledge_flags(notices) == []

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Automatic recall
# ---------------------------------------------------------------------------


def test_recall_shows_the_entry_being_rechecked_and_the_next_recall_shows_the_verdict() -> None:
    def encoded(text: str) -> str:
        return json.dumps(text)[1:-1]

    async def run() -> None:
        sessions, knowledge, session, messages = await _fixture()
        [listed] = (await knowledge.list_entries(KnowledgeListQuery(limit=10))).entries
        entry = listed.entry
        notices = InMemoryNoticeStore()
        gate = Gate(
            KnowledgeCheckVerdict.wrong(
                "plan_changed",
                KnowledgeContradictionEvidence(source="release-plan", summary="Now Monday."),
                title="Release day moved",
            )
        )
        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="release-plan",
                    reasons=frozenset({"plan_changed"}),
                    run=gate,
                    without_basis=True,
                    timeout_seconds=MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS,
                )
            ],
            while_rechecking="proceed",
        )
        binding = KnowledgeCheckBinding(checks, notices=notices)
        policy = _policy()
        with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
            first = await policy.build_with_checkpoint(
                _request(
                    sessions=sessions, knowledge=knowledge, session=session, messages=messages
                ),
                checkpoint=None,
            )
            manifest = _manifest(first)
            assert encoded(KNOWLEDGE_RECHECKING_LINE) in manifest
            assert encoded(KNOWLEDGE_RECHECKING_NOTE) in manifest
            # Its text is shown (up to the tag recall escapes).
            assert encoded(entry.text.split(" </")[0]) in manifest
            gate.opened.set()
            await _settled(checks)
            assert len(await list_knowledge_flags(notices)) == 1

            # The rest of the interaction renders what was frozen: the verdict doesn't reach
            # it, since recall's deltas follow knowledge changes and a flag is not one.
            tool_round = [*messages, Message.text("assistant", "tool round")]
            second = await policy.build_with_checkpoint(
                _request(
                    sessions=sessions,
                    knowledge=knowledge,
                    session=session,
                    messages=tool_round,
                    step=2,
                ),
                checkpoint=first.checkpoint,
            )
            assert _manifest(second) == manifest

            # The next interaction recalls it again and shows it found out of date.
            asked = Message.text("user", "Which release day did planning pick?")
            await sessions.append_transcript_messages(
                session.id, [asked], interaction_id="interaction-two"
            )
            third = await policy.build_with_checkpoint(
                _request(
                    sessions=sessions,
                    knowledge=knowledge,
                    session=session,
                    messages=[*tool_round, asked],
                    step=3,
                    interaction_id="interaction-two",
                ),
                checkpoint=second.checkpoint,
            )
            later = "".join(
                part.text
                for message in third.messages
                for part in message.content
                if isinstance(part, TextPart) and "<cayu_automatic_memory" in part.text
            )
            assert encoded("May be out of date: Release day moved") in later
            assert encoded(KNOWLEDGE_RECHECKING_LINE) not in later
            assert len(gate.calls) == 1

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_durable_stores_keep_what_a_background_recheck_found(backend, tmp_path, request) -> None:
    from cayu.storage import migrations as schema

    def open_stores():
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
                dsn,
                min_size=1,
                max_size=4,
                schema_mode=schema.SchemaMode.CREATE,
                access_scope=_SCOPE,
            ),
            PostgresNoticeStore(dsn, schema_mode=schema.SchemaMode.CREATE),
        )

    async def run() -> None:
        store, notices = open_stores()
        try:
            for entry_id in ("kept", "delisted"):
                await KnowledgeIndexer(store).index_text(
                    KnowledgeIndexRequest(
                        entry_id=entry_id,
                        text=f"Returns of SKU 4411 take 30 days ({entry_id}).",
                        basis=[
                            KnowledgeBasisItem(
                                kind="catalog_row",
                                reference=f"products/{entry_id}",
                                observed_at=_OBSERVED,
                            )
                        ],
                    )
                )
            opened = asyncio.Event()

            async def catalog(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
                await opened.wait()
                if subject.entry.id == "delisted":
                    return _WRONG
                return KnowledgeCheckVerdict.still_correct()

            checks = KnowledgeChecks(
                [
                    KnowledgeCheck(
                        id="catalog-rows",
                        reasons=frozenset({"catalog_row_removed"}),
                        run=catalog,
                        timeout_seconds=MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS,
                    )
                ],
                while_rechecking="proceed",
            )
            binding = KnowledgeCheckBinding(checks, notices=notices)
            refs = [
                KnowledgeRevisionRef(entry_id=entry_id, revision=1)
                for entry_id in ("kept", "delisted")
            ]
            notes = await _notes(store, binding, refs)
            assert {notes.check_state(ref) for ref in refs} == {"rechecking"}
            opened.set()
            await _settled(checks)
            assert await store.read_confirmation("kept", access_scope=_SCOPE) is not None
            assert await store.read_confirmation("delisted", access_scope=_SCOPE) is None
            [flag] = await list_knowledge_flags(notices)
            assert flag.ref == refs[1]
            later = await _notes(store, binding, refs, session_id="session_2")
            assert later.check_state(refs[0]) is None
            assert [found.reason for found in later.flags_for(refs[1])] == ["catalog_row_removed"]
        finally:
            await notices.close()
            await store.close()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Cancellation never interrupts a check's own cleanup
# ---------------------------------------------------------------------------


class SlowToStop:
    """A check that, once cancelled, finishes its own cleanup only when released."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cleaned = False
        self.interrupted = False

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.interrupted = True
                raise
            self.cleaned = True
            raise
        raise AssertionError("never released")


def test_a_drain_waits_for_a_cancelled_check_to_clean_up_and_never_interrupts_it() -> None:
    async def run() -> None:
        store = await _store()
        slow = SlowToStop()
        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="catalog-rows",
                    reasons=frozenset({"catalog_row_removed"}),
                    run=slow,
                    timeout_seconds=MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS,
                )
            ],
            while_rechecking="proceed",
        )
        binding = KnowledgeCheckBinding(checks)
        await _notes(store, binding, [RETURNS])
        await slow.started.wait()
        # The check is still cleaning up: the drain says so instead of reporting done.
        assert await binding.rechecks.drain(0.2) is False
        assert checks.health().running == 1 and binding.rechecks.busy
        # A second drain (a retried shutdown) and closing the registry cancel nothing again.
        assert await binding.rechecks.drain(0.1) is False
        checks.close()
        await asyncio.sleep(0.05)
        slow.release.set()
        assert await binding.rechecks.drain(5) is True
        assert slow.cleaned and not slow.interrupted
        assert checks.health().running == 0 and checks.health().rechecking == 0

    asyncio.run(run())


def test_a_check_past_its_timeout_cleans_up_before_its_recheck_ends() -> None:
    async def run() -> None:
        store = await _store()
        slow = SlowToStop()
        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="catalog-rows",
                    reasons=frozenset({"catalog_row_removed"}),
                    run=slow,
                    timeout_seconds=0.05,
                )
            ],
            while_rechecking="proceed",
        )
        binding = KnowledgeCheckBinding(checks)
        await _notes(store, binding, [RETURNS])
        await slow.started.wait()
        await asyncio.sleep(0.3)
        # Timed out and cancelled once; its recheck waits for its cleanup.
        assert checks.health().rechecking == 1 and not slow.interrupted
        slow.release.set()
        await _settled(checks)
        assert slow.cleaned and not slow.interrupted
        assert await binding.rechecks.drain(1) is True

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Without a notice store
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wrong", ["withhold", "propose"])
def test_without_a_notice_store_a_background_wrong_verdict_still_reaches_later_uses(
    wrong: str,
) -> None:
    async def run() -> None:
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(
                entry_id="returns",
                text="Returns of SKU 4411 take 30 days.",
                valid_until=datetime.now(UTC) - timedelta(days=1),
            )
        )
        checks = KnowledgeChecks([valid_until_check()], while_rechecking="proceed", wrong=wrong)
        binding = KnowledgeCheckBinding(checks)
        first = await _notes(store, binding, [RETURNS])
        assert first.check_state(RETURNS) == "rechecking" and not first.flags_for(RETURNS)
        await _settled(checks)
        for session_id in ("session_1", "session_2", "session_3"):
            later = await _notes(store, binding, [RETURNS], session_id=session_id)
            assert [flag.reason for flag in later.flags_for(RETURNS)] == ["valid_until_passed"]
            if wrong == "withhold":
                assert later.check_state(RETURNS) == "withheld"
                assert RETURNS in later.wrong
            else:
                # No correction to propose: shown with its flag, and rechecked each use.
                assert later.check_state(RETURNS) == "rechecking"
            await _settled(checks)

    asyncio.run(run())


def test_without_a_notice_store_a_proposed_correction_shows_until_found_still_correct() -> None:
    async def run() -> None:
        store = await _store()
        gate = Gate(
            KnowledgeCheckVerdict.wrong(
                "catalog_row_removed",
                _EVIDENCE,
                title="Product delisted",
                correction=KnowledgeCorrection(text="SKU 4411 is no longer sold."),
            )
        )
        gate.opened.set()
        checks = KnowledgeChecks([gate.check(fresh_for=EVERY_USE)], while_rechecking="proceed")
        binding = KnowledgeCheckBinding(checks)
        await _notes(store, binding, [RETURNS])
        await _settled(checks)
        gate.verdict = KnowledgeCheckVerdict.still_correct()
        later = await _notes(store, binding, [RETURNS], session_id="session_2")
        assert later.wrong[RETURNS].correction == "SKU 4411 is no longer sold."
        await _settled(checks)
        # That rerun found it still correct, which clears what the registry kept.
        cleared = await _notes(store, binding, [RETURNS], session_id="session_3")
        assert not cleared.flags_for(RETURNS) and RETURNS not in cleared.wrong
        assert cleared.check_state(RETURNS) == "rechecking"
        await _settled(checks)

    asyncio.run(run())


def test_a_check_left_running_publishes_its_correction_when_set_to_correct() -> None:
    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        gate = Gate(
            KnowledgeCheckVerdict.wrong(
                "catalog_row_removed",
                _EVIDENCE,
                title="Product delisted",
                correction=KnowledgeCorrection(text="SKU 4411 is no longer sold."),
            )
        )
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed", wrong="correct")
        binding = KnowledgeCheckBinding(checks, notices=notices)
        notes = await _notes(store, binding, [RETURNS])
        # Shown as it was, marked: the check is still running.
        assert notes.check_state(RETURNS) == "rechecking"
        gate.opened.set()
        await _settled(checks)
        # The background run raised the flag on the revision it judged, then published
        # the correction as the next revision, as a waited use does.
        assert [flag.reason for flag in await list_knowledge_flags(notices)] == [
            "catalog_row_removed"
        ]
        current = await store.get_entry("returns", access_scope=_SCOPE)
        assert (current.revision, current.text) == (2, "SKU 4411 is no longer sold.")
        later = await _notes(store, binding, [RETURNS], session_id="session_2")
        assert later.wrong[RETURNS].correction == "SKU 4411 is no longer sold."

    asyncio.run(run())


def test_with_flags_hidden_the_note_promises_no_later_mark() -> None:
    async def run() -> None:
        store, notices = await _store(), InMemoryNoticeStore()
        gate = Gate(_WRONG)
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed")
        binding = KnowledgeCheckBinding(checks, notices=notices, show_flags=False)
        notes = await _notes(store, binding, [RETURNS])
        assert notes.check_lines(RETURNS) == [KNOWLEDGE_RECHECKING_LINE]
        assert notes.note == KNOWLEDGE_RECHECKING_NOTE
        assert "May be out of date" not in KNOWLEDGE_RECHECKING_NOTE
        gate.opened.set()
        await _settled(checks)

    asyncio.run(run())


def test_the_same_id_in_two_stores_is_two_runs_and_each_verdict_stays_in_its_store() -> None:
    async def run() -> None:
        first, second = await _store(), await _store()
        gate = Gate(_WRONG)
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed")
        first_notices, second_notices = InMemoryNoticeStore(), InMemoryNoticeStore()
        uses = await asyncio.gather(
            _notes(first, KnowledgeCheckBinding(checks, notices=first_notices), [RETURNS]),
            _notes(second, KnowledgeCheckBinding(checks, notices=second_notices), [RETURNS]),
        )
        assert [notes.check_state(RETURNS) for notes in uses] == ["rechecking", "rechecking"]
        assert len(gate.calls) == 2 and checks.health().rechecking == 2
        gate.opened.set()
        await _settled(checks)
        for notices in (first_notices, second_notices):
            [flag] = await list_knowledge_flags(notices)
            assert flag.ref == RETURNS

        # Without notice stores, what the registry keeps for one store never shows in the
        # other: that one is checked on its own.
        quiet = KnowledgeChecks([gate.check()], while_rechecking="proceed")
        await _notes(first, KnowledgeCheckBinding(quiet), [RETURNS])
        await _settled(quiet)
        flagged = await _notes(first, KnowledgeCheckBinding(quiet), [RETURNS])
        assert [flag.reason for flag in flagged.flags_for(RETURNS)] == ["catalog_row_removed"]
        other = await _notes(second, KnowledgeCheckBinding(quiet), [RETURNS])
        assert not other.flags_for(RETURNS) and other.check_state(RETURNS) == "rechecking"
        assert len(gate.calls) == 4
        await _settled(quiet)

    asyncio.run(run())


# ---------------------------------------------------------------------------
# What is remembered for a store dies with it
# ---------------------------------------------------------------------------


def test_what_was_kept_for_a_freed_store_is_never_found_through_another() -> None:
    from cayu.knowledge._store_tokens import STORE_TOKENS

    async def run() -> None:
        gate = Gate(_WRONG)
        gate.opened.set()
        checks = KnowledgeChecks([gate.check()], while_rechecking="proceed")
        freed: list[int] = []
        for turn in range(20):
            store = await _store()
            token = STORE_TOKENS.token(store)
            assert token is not None and token not in freed
            # A new store, possibly at a freed one's address, sees nothing of the old one
            # and runs its own check.
            first = await _notes(store, KnowledgeCheckBinding(checks), [RETURNS], session_id="s")
            assert first.check_state(RETURNS) == "rechecking" and not first.flags_for(RETURNS)
            assert len(gate.calls) == turn + 1
            await _settled(checks)
            kept = await _notes(store, KnowledgeCheckBinding(checks), [RETURNS], session_id="s")
            assert [flag.reason for flag in kept.flags_for(RETURNS)] == ["catalog_row_removed"]
            # Inside the window it is shown without rerunning, to another session too.
            other = await _notes(store, KnowledgeCheckBinding(checks), [RETURNS], session_id="t")
            assert [flag.reason for flag in other.flags_for(RETURNS)] == ["catalog_row_removed"]
            assert len(gate.calls) == turn + 1
            alive = weakref.ref(store)
            del store, first, kept, other
            gc.collect()
            assert alive() is None and not STORE_TOKENS.live(token)
            freed.append(token)
            checks._purge_freed()
            assert len(checks._background_wrong) == 0 and len(checks._session_verdicts) == 0

    asyncio.run(run())


def test_a_session_verdict_for_a_freed_store_never_spares_another_stores_check() -> None:
    async def run() -> None:
        gate = Gate()
        gate.opened.set()
        # A window, so the session remembers its verdict (a plain check left to the
        # default freshness keeps no session memory).
        checks = KnowledgeChecks(
            [gate.check(fresh_for=timedelta(hours=1))], while_rechecking="proceed"
        )
        for turn in range(20):
            store = await _store()
            notes = await _notes(store, KnowledgeCheckBinding(checks), [RETURNS], session_id="s")
            # The same session id each time: the store decides, so each one is checked.
            assert notes.check_state(RETURNS) == "rechecking"
            assert len(gate.calls) == turn + 1
            await _settled(checks)
            assert len(checks._session_verdicts) == 1
            alive = weakref.ref(store)
            del store, notes
            gc.collect()
            assert alive() is None

    asyncio.run(run())


def test_a_reader_is_identified_by_its_store_and_its_whole_scope() -> None:
    from cayu.knowledge.checks import _reader_identity

    class Unreferenceable:
        __slots__ = ()

        def bound_access_scope(self):
            return None

    async def run() -> None:
        store = await _store()
        one = KnowledgeAccessScope.for_namespace("default")
        other = KnowledgeAccessScope.for_namespace("other")
        same = KnowledgeAccessScope.for_namespace("default")
        assert _reader_identity(scoped_knowledge_reader(store, one)) == _reader_identity(
            scoped_knowledge_reader(store, same)
        )
        assert _reader_identity(scoped_knowledge_reader(store, one)) != _reader_identity(
            scoped_knowledge_reader(store, other)
        )
        assert _reader_identity(scoped_knowledge_reader(store, one)) != _reader_identity(
            scoped_knowledge_reader(store, _SCOPE)
        )
        assert _reader_identity(scoped_knowledge_reader(await _store(), one)) != (
            _reader_identity(scoped_knowledge_reader(store, one))
        )
        # Nothing that can't be told apart gets an identity, so nothing is shared for it.
        assert _reader_identity(Unreferenceable()) is None
        assert _reader_identity(scoped_knowledge_reader(store, object())) is None

    asyncio.run(run())
