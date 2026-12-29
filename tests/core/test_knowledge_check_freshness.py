"""How long "still correct" lasts: until what an entry rests on changes, by default."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.budgets import BudgetLimit, BudgetReservation
from cayu.context.structured_output import STRUCTURED_OUTPUT_TOOL_NAME
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge.agent_checks import AgentRecheck, agent_knowledge_check
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    CANNOT_TELL,
    DEFAULT_PLAIN_FLOOR,
    DEFAULT_RECHECK_FLOOR,
    DEFAULT_UNWATCHED_FLOOR,
    EVERY_USE,
    UNTIL_CHANGED,
    KnowledgeBasisRefresh,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
    KnowledgeCorrection,
    _model_run_marker,
    _reader_identity,
    knowledge_check_producer,
    knowledge_checks_scope,
    scoped_knowledge_reader,
)
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import (
    KNOWLEDGE_CHECKS_CONFIRMER,
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    current_knowledge_validity,
)
from cayu.notices import InMemoryNoticeStore, NoticeStore
from cayu.providers import ModelStreamEvent, UsageDialect
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    PostgresKnowledgeStore,
    SQLiteKnowledgeStore,
)
from cayu.storage import migrations as schema
from cayu.storage.notices_sqlite import SQLiteNoticeStore
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ReadKnowledgeTool

pytestmark = pytest.mark.anyio

SCOPE = KnowledgeAccessScope.privileged()
NAMESPACE = "repository"
NOTE = KnowledgeRevisionRef(entry_id="parse-note", revision=1)
_EVIDENCE = KnowledgeContradictionEvidence(source="repository", summary="The file is gone.")
#: For the tests about something else: no floor spares a check.
NO_FLOORS: dict[str, Any] = {
    "plain_floor": timedelta(0),
    "recheck_floor": timedelta(0),
    "unwatched_floor": timedelta(0),
}


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def stores(request, tmp_path):
    backend = request.param
    if backend == "memory":
        knowledge: Any = InMemoryKnowledgeStore()
        notices: NoticeStore = InMemoryNoticeStore()
    elif backend == "sqlite":
        path = tmp_path / "cayu.sqlite"
        knowledge = SQLiteKnowledgeStore(path)
        notices = SQLiteNoticeStore(str(path))
    else:
        dsn = request.getfixturevalue("postgres_test_dsn")
        knowledge = PostgresKnowledgeStore(
            dsn, min_size=1, max_size=4, schema_mode=schema.SchemaMode.CREATE
        )
        from cayu.storage.notices_postgres import PostgresNoticeStore

        notices = PostgresNoticeStore(dsn, schema_mode=schema.SchemaMode.CREATE)
    yield knowledge, notices
    await notices.close()
    close = getattr(knowledge, "close", None)
    if close is not None:
        await close()


async def _seed(knowledge, *, fingerprint: str | None = "v1", row: bool = False) -> None:
    now = datetime.now(UTC)
    rows = (
        [
            KnowledgeBasisItem(
                kind="row",
                reference="orders/1",
                fingerprint="r1",
                observed_at=now - timedelta(days=10),
            )
        ]
        if row
        else []
    )
    await knowledge.create_entry(
        KnowledgeEntry(
            id=NOTE.entry_id,
            text="parse_order() in example/orders.py rejects an order without a customer id.",
            namespace=NAMESPACE,
            created_at=now,
            updated_at=now,
            basis=[
                KnowledgeBasisItem(
                    kind="file",
                    reference="example/orders.py",
                    fingerprint=fingerprint,
                    observed_at=now - timedelta(days=10),
                ),
                *rows,
            ],
        ),
        access_scope=SCOPE,
    )


class Clock:
    """A runner clock days in the past, so confirmations at it are never in the future."""

    def __init__(self) -> None:
        self.now = datetime.now(UTC) - timedelta(days=5)

    def __call__(self) -> datetime:
        return self.now


class Source:
    """A cheap check: it reads the file's current digest and compares nothing itself,
    reporting the digest it found (``None`` reports none, as a check that can't
    fingerprint the source would)."""

    def __init__(self, digest: str | None = "v1", *, kind: str = "file") -> None:
        self.digest = digest
        self.kind = kind
        self.verdict: KnowledgeCheckVerdict | None = None
        self.delay = 0.0
        self.calls = 0

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.verdict is not None:
            return self.verdict
        if self.digest is None:
            return KnowledgeCheckVerdict.still_correct()
        return KnowledgeCheckVerdict.still_correct(
            [
                KnowledgeBasisRefresh(
                    kind=item.kind, reference=item.reference, fingerprint=self.digest
                )
                for item in subject.validity.basis
                if item.kind == self.kind
            ]
        )

    def check(self, check_id: str = "digest", **fields: Any) -> KnowledgeCheck:
        return KnowledgeCheck(
            id=check_id,
            reasons=frozenset({f"{check_id}_gone"}),
            run=self,
            basis_kinds=frozenset({self.kind}),
            **fields,
        )


class Recheck(AgentRecheck):
    """An agent's recheck that answers as told instead of starting a run. Like the real
    one, it counts as can't tell at use when it isn't turned on there."""

    def __init__(self, *, at_use: Any = "budget") -> None:
        super().__init__(
            check_id="recheck",
            reason="recheck_wrong",
            app=None,  # type: ignore[arg-type]
            agent_name="rechecker",
            budget="knowledge-rechecks",
            cap=None,  # type: ignore[arg-type]
            instructions="Check it.",
            read_fingerprints=None,
            pinned_label_keys=(),
            at_use=at_use,
        )
        self.verdict = KnowledgeCheckVerdict.still_correct()
        self.runs: list[str] = []

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        if subject.trigger == "at_use" and self.at_use is None:
            return CANNOT_TELL
        self.runs.append(subject.trigger)
        return self.verdict

    def check(self, **fields: Any) -> KnowledgeCheck:
        return KnowledgeCheck(
            id="recheck",
            reasons=frozenset({"recheck_wrong"}),
            run=self,
            basis_kinds=frozenset({"file"}),
            **fields,
        )


class Uses:
    """Shows the note, as a tool would, in the session given."""

    def __init__(self, knowledge, notices, checks: KnowledgeChecks) -> None:
        self.ref = NOTE
        self.reader = scoped_knowledge_reader(knowledge, SCOPE)
        self.notices = notices
        self.binding = KnowledgeCheckBinding(checks, notices=notices)

    async def __call__(self, session_id: str):
        return await knowledge_use_notes(
            [self.ref],
            flags=self.notices,
            knowledge=self.reader,
            session_id=session_id,
            checks=self.binding,
        )


def _pass(knowledge, notices, checks: KnowledgeChecks) -> KnowledgeFlagMaintenance:
    return KnowledgeFlagMaintenance(
        knowledge,
        notices,
        namespace=NAMESPACE,
        access_scope=SCOPE,
        producers=[
            knowledge_check_producer(
                checks, knowledge, notices, namespace=NAMESPACE, access_scope=SCOPE
            )
        ],
    )


async def _fingerprint(knowledge) -> str | None:
    confirmation = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    return None if confirmation is None else confirmation.basis[0].fingerprint


# ---------------------------------------------------------------------------
# The default, by check
# ---------------------------------------------------------------------------


def test_a_plain_check_runs_every_use_and_a_recheck_until_changed_by_default() -> None:
    plain, recheck = Source().check(), Recheck().check()
    checks = KnowledgeChecks([plain, recheck])
    assert checks.fresh_for is None
    assert (checks.plain_floor, checks.recheck_floor, checks.unwatched_floor) == (
        DEFAULT_PLAIN_FLOOR,
        DEFAULT_RECHECK_FLOOR,
        DEFAULT_UNWATCHED_FLOOR,
    )
    assert (
        timedelta(seconds=60),
        timedelta(minutes=10),
        timedelta(hours=1),
    ) == (DEFAULT_PLAIN_FLOOR, DEFAULT_RECHECK_FLOOR, DEFAULT_UNWATCHED_FLOOR)
    assert (checks._fresh_for(plain), checks._fresh_for(recheck)) == (EVERY_USE, UNTIL_CHANGED)
    # A registry window applies to every check that sets none, as before.
    hour = KnowledgeChecks([plain, recheck], fresh_for=timedelta(hours=1))
    assert {hour._fresh_for(plain), hour._fresh_for(recheck)} == {timedelta(hours=1)}
    # A check's own setting wins; a costly plain check can be a recheck.
    costly = Source().check("costly", fresh_for=UNTIL_CHANGED)
    assert KnowledgeChecks([costly])._fresh_for(costly) == UNTIL_CHANGED
    assert KnowledgeChecks(fresh_for="until_changed").fresh_for == UNTIL_CHANGED
    # A registry's every_use is for plain checks; an agent's recheck keeps until_changed,
    # and the plain check is then truly every use, with no floor.
    every = KnowledgeChecks([plain, recheck], fresh_for=EVERY_USE)
    assert (every._fresh_for(plain), every._fresh_for(recheck)) == (EVERY_USE, UNTIL_CHANGED)
    assert checks._plain_default(plain) and not every._plain_default(plain)
    assert not checks._plain_default(recheck)
    with pytest.raises(ValueError, match="until_changed"):
        KnowledgeChecks(fresh_for="sometimes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unwatched_floor"):
        KnowledgeChecks(unwatched_floor=EVERY_USE)  # type: ignore[arg-type]


async def test_an_agent_check_takes_until_changed_but_not_every_use() -> None:
    app = CayuApp(enable_logging=False)
    settings: dict[str, Any] = {
        "id": "file-notes",
        "reason": "function_changed",
        "app": app,
        "agent_name": "rechecker",
        "budget": "knowledge-rechecks",
        "cap": BudgetLimit.usd(
            1, reservation=BudgetReservation(max_input_tokens=10, max_output_tokens=10)
        ),
        "timeout_seconds": 30,
    }
    default = agent_knowledge_check(**settings)
    assert default.fresh_for is None
    assert KnowledgeChecks([default])._fresh_for(default) == UNTIL_CHANGED
    assert agent_knowledge_check(**settings, fresh_for=UNTIL_CHANGED).fresh_for == UNTIL_CHANGED
    with pytest.raises(ValueError, match="every_use"):
        agent_knowledge_check(**settings, fresh_for=EVERY_USE)
    await app.aclose()


# ---------------------------------------------------------------------------
# At use
# ---------------------------------------------------------------------------


async def test_an_unchanged_fingerprint_spares_the_recheck_across_uses_and_sessions(
    stores,
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    source, recheck = Source(), Recheck()
    use = Uses(knowledge, notices, KnowledgeChecks([source.check(), recheck.check()], **NO_FLOORS))

    first = await use("s1")  # nothing confirmed it yet: both run, and it is confirmed
    assert recheck.runs == ["at_use"] and source.calls == 1
    assert not first.unchecked and await _fingerprint(knowledge) == "v1"
    for session in ("s1", "s2", "s3"):
        notes = await use(session)
        assert not notes.unchecked and not notes.flagged
    # The cheap check ran on every use; the recheck only the first time.
    assert source.calls == 4 and recheck.runs == ["at_use"]


@pytest.mark.parametrize("found", ["changed", "cannot_tell", "wrong"])
async def test_a_change_the_cheap_check_sees_brings_the_recheck_back(stores, found: str) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    source, recheck = Source(), Recheck()
    use = Uses(knowledge, notices, KnowledgeChecks([source.check(), recheck.check()], **NO_FLOORS))
    await use("s1")
    if found == "changed":
        source.digest = "v2"
    elif found == "cannot_tell":
        source.verdict = KnowledgeCheckVerdict.cannot_tell()
    else:
        source.verdict = KnowledgeCheckVerdict.wrong("digest_gone", _EVIDENCE)
    notes = await use("s2")
    assert recheck.runs == ["at_use", "at_use"]
    if found == "changed":
        # Both found it still correct: confirmed with the new fingerprint, which the
        # cheap check then finds unchanged, so the recheck isn't run again.
        assert not notes.unchecked and await _fingerprint(knowledge) == "v2"
        await use("s3")
        await use("s4")
        assert recheck.runs == ["at_use", "at_use"]
    elif found == "cannot_tell":
        assert NOTE in notes.unchecked
    else:
        assert notes.flagged


async def test_a_finding_already_flagged_brings_no_recheck_back(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    source, recheck = Source(), Recheck()
    checks = KnowledgeChecks([source.check(), recheck.check()], **NO_FLOORS)
    use = Uses(knowledge, notices, checks)
    await use("s1")
    source.verdict = KnowledgeCheckVerdict.wrong("digest_gone", _EVIDENCE)
    await use("s2")  # a new finding: rechecked once
    assert recheck.runs == ["at_use", "at_use"]
    for session in ("s3", "s4"):
        assert (await use(session)).flagged
    await _pass(knowledge, notices, checks).run()
    await _pass(knowledge, notices, checks).run()
    # The flag stands for the cheap check, which the passes rerun; the recheck isn't paid
    # for again while it finds the same.
    assert recheck.runs == ["at_use", "at_use"]
    source.verdict = None  # the cause is gone: the pass resolves the flag
    await _pass(knowledge, notices, checks).run()
    assert not (await use("s5")).flagged


async def test_a_recheck_in_a_session_stands_only_for_the_fingerprints_it_saw(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    # One cheap check sees the file change; another can't tell, so nothing is confirmed
    # and only the session's memory of the recheck's verdict can spare it.
    digest, unsure, recheck = Source("v2"), Source(), Recheck()
    unsure.verdict = KnowledgeCheckVerdict.cannot_tell()
    checks = KnowledgeChecks([digest.check(), unsure.check("other"), recheck.check()], **NO_FLOORS)
    use = Uses(knowledge, notices, checks)
    await use("s1")
    await use("s1")
    assert recheck.runs == ["at_use"]
    digest.digest = "v3"  # changed again within the session
    await use("s1")
    assert recheck.runs == ["at_use", "at_use"]
    await use("s2")  # another session has no memory of it
    assert recheck.runs == ["at_use", "at_use", "at_use"]
    assert await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE) is None


@pytest.mark.parametrize("unwatched", ["no_fingerprint", "no_cheap_check"])
async def test_an_entry_whose_changes_cant_be_seen_is_rechecked_once_a_session(
    stores, unwatched: str
) -> None:
    knowledge, notices = stores
    await _seed(knowledge, fingerprint=None if unwatched == "no_fingerprint" else "v1")
    source, recheck = Source(None), Recheck()
    registered = [recheck.check()]
    if unwatched == "no_fingerprint":
        registered.append(source.check())
    use = Uses(knowledge, notices, KnowledgeChecks(registered, **NO_FLOORS))
    for session in ("s1", "s1", "s1", "s2", "s2", "s3"):
        notes = await use(session)
        assert not notes.unchecked
    # Once per session: the first use runs it, later in that session it stands.
    assert recheck.runs == ["at_use"] * 3
    # Each first use was confirmed; the confirmation alone never spares the next session.
    assert await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE) is not None


@pytest.mark.parametrize("confirmer", ["person", "checks"])
async def test_a_persons_confirmation_counts_the_same_as_the_checks(stores, confirmer: str) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock = Clock()
    if confirmer == "person":
        # A person confirms without re-reading the source: no fingerprint is refreshed.
        await knowledge.confirm_entry(
            NOTE.entry_id,
            expected_revision=1,
            confirmed_at=clock.now,
            confirmed_by=KnowledgeConfirmer(type=KnowledgeActorType.USER, identity="reviewer"),
            access_scope=SCOPE,
        )
    else:
        await knowledge.confirm_entry(
            NOTE.entry_id,
            expected_revision=1,
            confirmed_at=clock.now,
            confirmed_by=KnowledgeConfirmer(
                type=KnowledgeActorType.MODEL,
                identity=KNOWLEDGE_CHECKS_CONFIRMER,
                checks=["recheck"],
            ),
            access_scope=SCOPE,
        )
    source, recheck = Source(), Recheck()
    use = Uses(
        knowledge,
        notices,
        KnowledgeChecks([source.check(), recheck.check()], clock=clock, **NO_FLOORS),
    )
    clock.now += timedelta(minutes=5)
    await use("s1")
    await use("s2")
    assert recheck.runs == []  # the confirmation stands while the file is unchanged
    source.digest = "v2"
    clock.now += timedelta(minutes=5)
    await use("s3")
    assert recheck.runs == ["at_use"]  # the file changed since, whoever confirmed it


async def test_a_recheck_off_at_use_follows_the_scheduled_pass_where_nothing_watches(
    stores,
) -> None:
    knowledge, notices = stores
    await _seed(knowledge, fingerprint=None)
    clock, recheck = Clock(), Recheck(at_use=None)
    checks = KnowledgeChecks([recheck.check()], clock=clock)
    use = Uses(knowledge, notices, checks)
    assert NOTE in (await use("s1")).unchecked  # nothing has confirmed it
    await _pass(knowledge, notices, checks).run()
    assert recheck.runs == ["scheduled"]
    clock.now += timedelta(hours=23)
    # Confirmed by the pass a day ago at most: not marked, in any session.
    assert not (await use("s2")).unchecked
    clock.now += timedelta(hours=2)
    assert NOTE in (await use("s3")).unchecked


async def test_a_recheck_off_at_use_marks_a_change_it_couldnt_recheck(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    source, recheck = Source(), Recheck(at_use=None)
    checks = KnowledgeChecks([source.check(), recheck.check()], **NO_FLOORS)
    await _pass(knowledge, notices, checks).run()
    use = Uses(knowledge, notices, checks)
    assert not (await use("s1")).unchecked
    source.digest = "v2"
    assert NOTE in (await use("s1")).unchecked
    assert recheck.runs == ["scheduled"]


async def test_an_explicit_window_keeps_the_time_based_behaviour(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks(
        [source.check(), recheck.check()], fresh_for=timedelta(hours=1), clock=clock
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    assert (source.calls, recheck.runs) == (1, ["at_use"])
    # Within the hour nothing runs, even though the file changed.
    source.digest = "v2"
    clock.now += timedelta(minutes=30)
    await use("s2")
    assert (source.calls, recheck.runs) == (1, ["at_use"])
    # Past it, both run, whether or not anything changed.
    clock.now += timedelta(minutes=31)
    await use("s3")
    assert (source.calls, recheck.runs) == (2, ["at_use", "at_use"])
    clock.now += timedelta(minutes=61)
    await use("s4")
    assert (source.calls, recheck.runs) == (3, ["at_use", "at_use", "at_use"])


# ---------------------------------------------------------------------------
# On a schedule
# ---------------------------------------------------------------------------


async def test_a_scheduled_pass_rechecks_only_after_a_change(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks([source.check(), recheck.check()], clock=clock)

    async def hourly() -> None:  # passes two hours apart, past the scheduled plain floor
        clock.now += timedelta(hours=2)
        await _pass(knowledge, notices, checks).run()

    for _ in range(3):
        await hourly()
    # The cheap check every pass; the recheck once, with nothing confirmed yet.
    assert source.calls == 3 and recheck.runs == ["scheduled"]
    source.digest = "v2"
    await hourly()
    await hourly()
    assert source.calls == 5 and recheck.runs == ["scheduled", "scheduled"]
    assert await _fingerprint(knowledge) == "v2"


async def test_a_scheduled_pass_rechecks_an_unwatched_entry_after_a_set_time(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge, fingerprint=None)
    clock, source, recheck = Clock(), Source(None), Recheck()
    checks = KnowledgeChecks([source.check(), recheck.check()], clock=clock)
    # A day on a scheduled pass.
    await _pass(knowledge, notices, checks).run()
    clock.now += timedelta(hours=20)
    await _pass(knowledge, notices, checks).run()
    assert source.calls == 2 and recheck.runs == ["scheduled"]
    clock.now += timedelta(hours=5)
    await _pass(knowledge, notices, checks).run()
    assert source.calls == 3 and recheck.runs == ["scheduled", "scheduled"]
    # Only the recheck resets that time: the cheap checks' passes in between didn't.
    clock.now += timedelta(hours=20)
    await _pass(knowledge, notices, checks).run()
    clock.now += timedelta(hours=5)
    await _pass(knowledge, notices, checks).run()
    assert recheck.runs == ["scheduled"] * 3


async def test_a_real_agent_recheck_is_paid_for_only_after_the_source_changes(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)

    def answer() -> list:
        return [
            ModelStreamEvent.tool_call(
                id="verdict",
                name=STRUCTURED_OUTPUT_TOOL_NAME,
                arguments={
                    "output": {
                        "outcome": "still_correct",
                        "reason": "Read the file.",
                        "evidence": "It still rejects it.",
                    }
                },
            ),
            ModelStreamEvent.completed(
                {"usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}}
            ),
        ]

    provider = ScriptedModelProvider(
        [answer(), answer()], billing_provider_name="openai", usage_dialect=UsageDialect.OPENAI
    )
    app = CayuApp(enable_logging=False)
    try:
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="rechecker", model="gpt-5.6-luna"), tools=[])
        source = Source()

        async def read_digest(subject: KnowledgeCheckSubject):
            return [
                KnowledgeBasisRefresh(
                    kind="file", reference="example/orders.py", fingerprint=source.digest
                )
            ]

        agent = agent_knowledge_check(
            id="file-notes",
            reason="function_changed",
            app=app,
            agent_name="rechecker",
            budget="knowledge-rechecks",
            cap=BudgetLimit.usd(
                1, reservation=BudgetReservation(max_input_tokens=20_000, max_output_tokens=2_000)
            ),
            timeout_seconds=30,
            basis_kinds={"file"},
            read_fingerprints=read_digest,
        )
        clock = Clock()
        checks = KnowledgeChecks([source.check(), agent], clock=clock)

        async def hourly() -> None:  # passes two hours apart, past every floor
            clock.now += timedelta(hours=2)
            await _pass(knowledge, notices, checks).run()

        await hourly()
        await hourly()
        assert len(provider.requests) == 1
        source.digest = "v2"
        await hourly()
        await hourly()
        assert len(provider.requests) == 2
        assert await _fingerprint(knowledge) == "v2"
    finally:
        await app.aclose()


# ---------------------------------------------------------------------------
# Only positive evidence spares a recheck
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("plain", ["no_refresh", "other_kind", "acknowledged"])
async def test_a_plain_check_that_shows_nothing_about_the_items_spares_no_recheck(
    stores, plain: str
) -> None:
    knowledge, notices = stores
    await _seed(knowledge, row=plain == "other_kind")
    clock, recheck = Clock(), Recheck()
    if plain == "no_refresh":
        source = Source(None)  # passes without saying what it read
    elif plain == "other_kind":
        source = Source("r1", kind="row")  # refreshes the row, not the file
    else:
        source = Source()
        source.verdict = KnowledgeCheckVerdict.wrong("digest_gone", _EVIDENCE)
        flag = await raise_knowledge_flag(
            notices,
            NOTE,
            "digest_gone",
            "Earlier",
            text=f"Contradicted by {_EVIDENCE.source}: {_EVIDENCE.summary}",
        )
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="person")
    checks = KnowledgeChecks([source.check(), recheck.check()], clock=clock)
    await _pass(knowledge, notices, checks).run()
    assert recheck.runs == ["scheduled"]
    # What ran is recorded: a confirmation when every check ran, else each one's renewal.
    confirmation = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    renewals = await knowledge.read_check_renewals(NOTE.entry_id, access_scope=SCOPE)
    assert confirmation is not None or "recheck" in renewals
    # What the entry says no longer holds. Nothing showed the file unchanged, so the
    # recheck runs again once the unwatched floor has passed, and finds it.
    recheck.verdict = KnowledgeCheckVerdict.wrong("recheck_wrong", _EVIDENCE)
    clock.now += timedelta(days=2)
    await _pass(knowledge, notices, checks).run()
    assert recheck.runs == ["scheduled", "scheduled"]
    flags = await list_knowledge_flags(notices)
    assert [flag.reason for flag in flags] == ["recheck_wrong"]


# ---------------------------------------------------------------------------
# The floors
# ---------------------------------------------------------------------------


async def test_a_default_plain_check_rests_within_the_floor_but_every_use_does_not(
    stores,
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, rests, explicit = Clock(), Source(), Source(kind="file")
    checks = KnowledgeChecks(
        [rests.check(), explicit.check("explicit", fresh_for=EVERY_USE)], clock=clock
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    for _ in range(3):
        clock.now += timedelta(seconds=15)
        assert not (await use("s2")).unchecked
    assert (rests.calls, explicit.calls) == (1, 4)
    clock.now += timedelta(seconds=20)  # past a minute since the confirmation
    await use("s3")
    assert (rests.calls, explicit.calls) == (2, 5)
    # A scheduled pass rests an hour after a confirmation: use covers what people use.
    clock.now += timedelta(minutes=30)
    await _pass(knowledge, notices, checks).run()
    assert (rests.calls, explicit.calls) == (2, 6)
    clock.now += timedelta(minutes=31)
    await _pass(knowledge, notices, checks).run()
    assert (rests.calls, explicit.calls) == (3, 7)


async def test_a_check_with_no_slot_on_a_recent_confirmation_isnt_marked(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source = Clock(), Source()
    source.delay = 1.0  # past its timeout: it never finishes
    checks = KnowledgeChecks(
        [source.check()], clock=clock, check_timeout_seconds=0.1, deadline_seconds=0.5
    )
    await knowledge.confirm_entry(
        NOTE.entry_id, expected_revision=1, confirmed_at=clock.now, access_scope=SCOPE
    )
    use = Uses(knowledge, notices, checks)
    clock.now += timedelta(minutes=30)
    assert not (await use("s1")).unchecked
    confirmation = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    assert confirmation.confirmed_at == clock.now - timedelta(minutes=30)  # not confirmed
    clock.now += timedelta(minutes=31)
    assert NOTE in (await use("s2")).unchecked
    # An explicit every-use check has no such grace.
    strict = KnowledgeChecks(
        [source.check(fresh_for=EVERY_USE)],
        clock=clock,
        check_timeout_seconds=0.1,
        deadline_seconds=0.5,
    )
    await knowledge.confirm_entry(
        NOTE.entry_id, expected_revision=1, confirmed_at=clock.now, access_scope=SCOPE
    )
    clock.now += timedelta(minutes=5)
    assert NOTE in (await Uses(knowledge, notices, strict)("s3")).unchecked


async def test_a_plain_check_that_couldnt_run_starts_no_recheck(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks(
        [source.check(), recheck.check()],
        clock=clock,
        check_timeout_seconds=0.1,
        deadline_seconds=0.5,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    assert recheck.runs == ["at_use"]
    source.delay = 1.0  # the plain check times out: it says nothing about the file
    for session in ("s2", "s3", "s4"):
        clock.now += timedelta(minutes=12)
        assert not (await use(session)).unchecked
    assert recheck.runs == ["at_use"]


async def test_a_recheck_waits_its_floor_after_a_real_cant_tell(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    use = Uses(knowledge, notices, KnowledgeChecks([source.check(), recheck.check()], clock=clock))
    await use("s1")
    source.verdict = KnowledgeCheckVerdict.cannot_tell()
    clock.now += timedelta(minutes=2)
    await use("s2")
    clock.now += timedelta(minutes=2)
    await use("s3")  # another session, still within ten minutes of the confirmation
    assert recheck.runs == ["at_use"]
    clock.now += timedelta(minutes=7)
    await use("s4")
    assert recheck.runs == ["at_use", "at_use"]


async def test_a_fingerprint_that_changes_on_every_read_is_bounded_and_logged(
    stores, caplog
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    use = Uses(knowledge, notices, KnowledgeChecks([source.check(), recheck.check()], clock=clock))
    with caplog.at_level(logging.WARNING, logger="cayu.knowledge.checks"):
        for index in range(15):  # a use every two minutes for half an hour
            source.digest = f"t{index}"
            clock.now += timedelta(minutes=2)
            await use(f"s{index}")
    # At most one recheck per ten minutes, not one per use.
    assert 2 <= len(recheck.runs) <= 4
    assert len([r for r in caplog.records if "changed again" in r.getMessage()]) == 1


async def test_an_unwatched_recheck_rests_an_hour_across_sessions(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge, fingerprint=None)
    clock, recheck = Clock(), Recheck()
    use = Uses(knowledge, notices, KnowledgeChecks([recheck.check()], clock=clock))
    for index in range(6):  # a new session every ten minutes
        clock.now += timedelta(minutes=10)
        assert not (await use(f"s{index}")).unchecked
    assert recheck.runs == ["at_use"]
    clock.now += timedelta(minutes=10)  # past an hour since the confirmation
    await use("s6")
    await use("s6")
    assert recheck.runs == ["at_use", "at_use"]


async def test_a_recheck_that_stands_keeps_its_confirmation(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    use = Uses(knowledge, notices, KnowledgeChecks([source.check(), recheck.check()], clock=clock))
    await use("s1")
    before = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    assert before.confirmed_by.type is KnowledgeActorType.MODEL
    for session in ("s2", "s3"):
        clock.now += timedelta(minutes=20)
        await use(session)
    assert recheck.runs == ["at_use"] and source.calls == 3
    after = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    assert (after.confirmed_at, after.confirmed_by) == (before.confirmed_at, before.confirmed_by)


async def test_a_change_within_the_recheck_floor_is_marked_not_trusted(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    use = Uses(knowledge, notices, KnowledgeChecks([source.check(), recheck.check()], clock=clock))
    await use("s1")
    source.digest = "v2"  # the file changed two minutes after the recheck
    clock.now += timedelta(minutes=2)
    notes = await use("s2")
    assert NOTE in notes.unchecked and recheck.runs == ["at_use"]
    clock.now += timedelta(minutes=9)  # the floor has passed: rechecked, and trusted again
    notes = await use("s3")
    assert not notes.unchecked and recheck.runs == ["at_use", "at_use"]
    assert await _fingerprint(knowledge) == "v2"


async def test_a_source_that_always_times_out_pays_for_no_recheck(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    source.delay = 1.0
    checks = KnowledgeChecks(
        [source.check(), recheck.check()],
        clock=clock,
        check_timeout_seconds=0.1,
        deadline_seconds=0.5,
    )
    await knowledge.confirm_entry(
        NOTE.entry_id, expected_revision=1, confirmed_at=clock.now, access_scope=SCOPE
    )
    use = Uses(knowledge, notices, checks)
    for session in ("s1", "s2", "s3"):
        clock.now += timedelta(hours=2)  # past every floor
        assert NOTE in (await use(session)).unchecked  # the plain check never answered
    assert recheck.runs == []


async def test_a_change_outside_the_rechecks_kinds_keeps_its_time_and_confirmer(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge, row=True)
    clock, files, rows, recheck = Clock(), Source(), Source("r1", kind="row"), Recheck()
    checks = KnowledgeChecks([files.check(), rows.check("rows"), recheck.check()], clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("s1")
    before = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    rows.digest = "r2"  # only the row changed; the recheck looks at the file
    clock.now += timedelta(minutes=20)
    assert not (await use("s2")).unchecked
    after = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    assert recheck.runs == ["at_use"]
    assert (after.confirmed_at, after.confirmed_by) == (before.confirmed_at, before.confirmed_by)
    assert {item.kind: item.fingerprint for item in after.basis} == {"file": "v1", "row": "r2"}


async def test_plain_checks_alone_rewrite_an_unchanged_confirmation_hourly(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source = Clock(), Source()
    use = Uses(knowledge, notices, KnowledgeChecks([source.check()], clock=clock))
    await use("s1")
    first = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    for _ in range(3):
        clock.now += timedelta(minutes=5)
        await use("s2")
    assert source.calls == 4
    kept = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    assert kept.confirmed_at == first.confirmed_at
    clock.now += timedelta(minutes=50)
    await use("s3")
    later = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    assert later.confirmed_at == clock.now


async def test_what_one_stores_checks_found_never_spares_another() -> None:
    first, second = InMemoryKnowledgeStore(), InMemoryKnowledgeStore()
    await _seed(first)
    await _seed(second)
    clock, source = Clock(), Source()
    checks = KnowledgeChecks([source.check()], clock=clock)
    notices = InMemoryNoticeStore()
    await Uses(first, notices, checks)("s1")
    await Uses(second, notices, checks)("s1")
    assert source.calls == 2


async def test_a_session_that_runs_for_days_rechecks_an_unwatched_entry_daily(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge, fingerprint=None)
    clock, recheck = Clock(), Recheck()
    # No store-backed floor: only the session's memory spares the recheck here.
    checks = KnowledgeChecks([recheck.check()], unwatched_floor=timedelta(0), clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("long")
    for _ in range(5):
        clock.now += timedelta(hours=4)
        await use("long")
    assert recheck.runs == ["at_use"]  # twenty hours in one session: it stands
    clock.now += timedelta(hours=5)  # past a day since the session's recheck
    await use("long")
    await use("long")
    assert recheck.runs == ["at_use", "at_use"]


# ---------------------------------------------------------------------------
# With rechecks left running (while_rechecking="proceed") and published corrections
# ---------------------------------------------------------------------------


async def _settled(checks: KnowledgeChecks) -> None:
    """Let the rechecks left running finish recording."""

    for _ in range(500):
        if checks.health().rechecking == 0:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("A background recheck never ended.")


async def test_a_proceeding_recheck_waits_for_its_plain_evidence_and_stands_on_it(
    stores,
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks(
        [source.check(), recheck.check()], while_rechecking="proceed", clock=clock
    )
    use = Uses(knowledge, notices, checks)
    first = await use("s1")  # unconfirmed: the recheck runs on in the background
    assert NOTE in first.rechecking
    await _settled(checks)
    assert recheck.runs == ["at_use"]
    confirmation = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    assert confirmation.confirmed_by.type is KnowledgeActorType.MODEL
    for session in ("s2", "s3"):
        clock.now += timedelta(minutes=20)
        notes = await use(session)  # the plain check is waited for, and shows no change
        assert not notes.unchecked and NOTE not in notes.rechecking
    await _settled(checks)
    assert source.calls == 3 and recheck.runs == ["at_use"]


async def test_a_held_recheck_is_not_left_running_and_is_marked_not_checked(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks(
        [source.check(), recheck.check(while_rechecking="proceed")], clock=clock
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    await _settled(checks)
    source.digest = "v2"
    clock.now += timedelta(minutes=2)
    notes = await use("s2")
    assert NOTE in notes.unchecked and NOTE not in notes.rechecking
    assert checks.health().rechecking == 0 and recheck.runs == ["at_use"]
    clock.now += timedelta(minutes=9)
    notes = await use("s3")  # past the floor: left running now
    assert NOTE in notes.rechecking
    await _settled(checks)
    assert recheck.runs == ["at_use", "at_use"]
    assert await _fingerprint(knowledge) == "v2"


async def test_a_proceeding_recheck_keeps_the_day_ceiling_in_a_long_session(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge, fingerprint=None)
    clock, recheck = Clock(), Recheck()
    checks = KnowledgeChecks(
        [recheck.check(while_rechecking="proceed")], unwatched_floor=timedelta(0), clock=clock
    )
    use = Uses(knowledge, notices, checks)
    await use("long")
    await _settled(checks)
    for _ in range(5):
        clock.now += timedelta(hours=4)
        assert not (await use("long")).unchecked
    assert recheck.runs == ["at_use"]  # its verdict, recorded in the background, stands
    clock.now += timedelta(hours=5)
    assert NOTE in (await use("long")).rechecking
    await _settled(checks)
    assert recheck.runs == ["at_use", "at_use"]


async def test_a_proceeding_recheck_that_never_finishes_records_nothing(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source = Clock(), Source()

    class Slow(Recheck):
        async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
            _model_run_marker()()  # the model began answering, then the run hangs past the timeout
            self.runs.append(subject.trigger)
            await asyncio.sleep(5)
            return self.verdict

    recheck = Slow()
    checks = KnowledgeChecks(
        [source.check(), recheck.check(while_rechecking="proceed", timeout_seconds=0.1)],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    await _settled(checks)
    assert await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE) is None
    clock.now += timedelta(minutes=2)
    # Still unconfirmed; the run that timed out holds the recheck for its floor.
    assert NOTE in (await use("s2")).unchecked
    await _settled(checks)
    assert recheck.runs == ["at_use"]
    clock.now += timedelta(minutes=9)
    await use("s3")  # past it, the next use decides again
    await _settled(checks)
    assert recheck.runs == ["at_use", "at_use"]


async def test_a_published_correction_is_rechecked_once_then_stands(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks([source.check(), recheck.check()], wrong="correct", clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("s1")
    assert recheck.runs == ["at_use"]
    source.verdict = KnowledgeCheckVerdict.wrong(
        "digest_gone",
        _EVIDENCE,
        correction=KnowledgeCorrection(
            text="parse_order() in example/orders.py accepts a guest order.",
            basis=[
                KnowledgeBasisRefresh(kind="file", reference="example/orders.py", fingerprint="v2")
            ],
        ),
    )
    clock.now += timedelta(minutes=20)
    await use("s2")
    entry = await knowledge.get_entry(NOTE.entry_id, access_scope=SCOPE)
    assert entry.revision == 2
    source.verdict, source.digest = None, "v2"
    corrected = Uses(knowledge, notices, checks)
    corrected.ref = KnowledgeRevisionRef(entry_id=NOTE.entry_id, revision=2)
    for session in ("s3", "s4"):
        clock.now += timedelta(minutes=20)
        await corrected(session)
    # The new revision starts unconfirmed: rechecked on its first use, then it stands.
    assert recheck.runs == ["at_use", "at_use", "at_use"]


# ---------------------------------------------------------------------------
# Without a notice store, and the plain floor kept by what the plain checks found
# ---------------------------------------------------------------------------


class QuietUses:
    """Shows the note with checks bound but no notice store: what a background recheck
    found wrong is kept by the registry instead of as a flag."""

    def __init__(self, knowledge, checks: KnowledgeChecks) -> None:
        self.reader = scoped_knowledge_reader(knowledge, SCOPE)
        self.binding = KnowledgeCheckBinding(checks)

    async def __call__(self, session_id: str):
        return await knowledge_use_notes(
            [NOTE], flags=None, knowledge=self.reader, session_id=session_id, checks=self.binding
        )


def _reasons(notes) -> list[str]:
    return [flag.reason for flag in notes.flags_for(NOTE)]


async def test_a_kept_wrong_recheck_is_spared_only_by_its_floor(stores) -> None:
    knowledge, _ = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks(
        [source.check(), recheck.check(while_rechecking="proceed")], clock=clock
    )
    use = QuietUses(knowledge, checks)  # no notice store
    await use("s1")
    await _settled(checks)
    source.digest = "v2"
    recheck.verdict = KnowledgeCheckVerdict.wrong("recheck_wrong", _EVIDENCE)
    clock.now += timedelta(minutes=20)
    await use("s2")
    await _settled(checks)
    assert len(recheck.runs) == 2
    clock.now += timedelta(minutes=5)
    assert _reasons(await use("s3")) == ["recheck_wrong"]  # kept, shown, within its floor
    assert len(recheck.runs) == 2
    clock.now += timedelta(minutes=6)
    notes = await use("s4")  # past its floor the change runs it again
    await _settled(checks)
    assert len(recheck.runs) == 3
    assert _reasons(notes) == ["recheck_wrong"]
    recheck.verdict = KnowledgeCheckVerdict.still_correct()  # the file is fine after all
    clock.now += timedelta(hours=2)
    await use("s5")
    await _settled(checks)
    clock.now += timedelta(minutes=20)
    notes = await use("s6")
    await _settled(checks)
    assert len(recheck.runs) == 4  # reran once, found it still correct, and it settled
    assert _reasons(notes) == []
    assert await _fingerprint(knowledge) == "v2"


async def test_an_expired_kept_verdict_on_an_unwatched_entry_makes_its_recheck_due(
    stores,
) -> None:
    knowledge, _ = stores
    await _seed(knowledge, fingerprint=None)
    clock, recheck = Clock(), Recheck()
    checks = KnowledgeChecks([recheck.check(while_rechecking="proceed")], clock=clock)
    use = QuietUses(knowledge, checks)
    await use("s1")
    await _settled(checks)
    recheck.verdict = KnowledgeCheckVerdict.wrong("recheck_wrong", _EVIDENCE)
    clock.now += timedelta(hours=2)  # past the unwatched floor: rechecked, found wrong
    await use("s2")
    await _settled(checks)
    assert recheck.runs == ["at_use", "at_use"]
    recheck.verdict = KnowledgeCheckVerdict.still_correct()
    clock.now += timedelta(hours=2)  # the kept verdict has expired: its owner is due
    await use("s3")
    await _settled(checks)
    clock.now += timedelta(minutes=1)
    notes = await use("s4")
    assert recheck.runs == ["at_use", "at_use", "at_use"]
    assert _reasons(notes) == []


async def test_plain_checks_that_found_nothing_changed_keep_their_floor_in_a_session(
    stores,
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    use = Uses(knowledge, notices, KnowledgeChecks([source.check(), recheck.check()], clock=clock))
    await use("s1")
    clock.now += timedelta(seconds=90)
    for _ in range(7):  # the same session: the recheck's verdict is remembered
        await use("s1")
        clock.now += timedelta(seconds=5)
    assert source.calls == 2 and recheck.runs == ["at_use"]


async def test_a_change_an_explicit_every_use_check_sees_within_the_floor_is_marked(
    stores,
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks([source.check(fresh_for=EVERY_USE), recheck.check()], clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("s1")
    source.digest = "v2"
    clock.now += timedelta(seconds=30)  # within the plain floor, which every_use ignores
    notes = await use("s2")
    assert NOTE in notes.unchecked and recheck.runs == ["at_use"]


async def test_a_recheck_that_couldnt_tell_leaves_no_floor_that_trusts_the_entry(
    stores,
) -> None:
    knowledge, notices = stores
    await _seed(knowledge, fingerprint=None)
    clock, source, recheck = Clock(), Source(None), Paid()
    use = Uses(knowledge, notices, KnowledgeChecks([source.check(), recheck.check()], clock=clock))
    await use("first")
    clock.now += timedelta(hours=2)  # past the unwatched floor: the recheck is due
    recheck.verdict = CANNOT_TELL
    assert NOTE in (await use("second")).unchecked
    clock.now += timedelta(seconds=5)
    # The plain check passed, but the use as a whole was never settled: nothing trusts it.
    assert NOTE in (await use("third")).unchecked
    # The run that couldn't tell holds the recheck for its floor.
    assert len(recheck.runs) == 2


async def test_a_flag_another_plain_check_shows_keeps_sparing_the_recheck(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge, row=True)
    clock, files, rows, recheck = Clock(), Source(), Source("r1", kind="row"), Recheck()
    checks = KnowledgeChecks([files.check(), rows.check("rows"), recheck.check()], clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("s1")
    rows.verdict = KnowledgeCheckVerdict.wrong("rows_gone", _EVIDENCE)
    clock.now += timedelta(minutes=20)
    await use("s2")  # a new finding: rechecked once
    assert recheck.runs == ["at_use", "at_use"]
    files.digest = "v2"  # the file changes while the row's flag stays open
    for index in range(5):
        clock.now += timedelta(minutes=20)
        notes = await use(f"new{index}")
        assert [flag.reason for flag in notes.flags_for(NOTE)] == ["rows_gone"]
    # The flag is shown; a paid recheck could neither clear it nor confirm the revision.
    assert recheck.runs == ["at_use", "at_use"]


async def test_an_expired_kept_flag_shows_while_its_rerun_runs_in_the_background(
    stores,
) -> None:
    knowledge, _ = stores
    await _seed(knowledge)
    clock, source = Clock(), Source()
    source.verdict = KnowledgeCheckVerdict.wrong("digest_gone", _EVIDENCE)
    source.delay = 0.3
    checks = KnowledgeChecks([source.check(while_rechecking="proceed")], clock=clock)
    use = QuietUses(knowledge, checks)
    await use("s0")
    await _settled(checks)
    clock.now += timedelta(minutes=5)
    assert _reasons(await use("s1")) == ["digest_gone"]  # kept, within its hour
    clock.now += timedelta(minutes=61)
    for session in ("t0", "t1"):
        # Due again and rerun in the background: the old flag still shows meanwhile.
        notes = await use(session)
        assert _reasons(notes) == ["digest_gone"]
    await _settled(checks)
    assert _reasons(await use("z")) == ["digest_gone"]


@pytest.mark.parametrize("beside", ["windowed", "flagged"])
async def test_the_plain_floor_holds_beside_a_windowed_or_flagged_check(
    stores, beside: str
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, plain, other = Clock(), Source(), Source(None)
    fields = {"fresh_for": timedelta(hours=6)} if beside == "windowed" else {}
    checks = KnowledgeChecks([plain.check(), other.check("other", **fields)], clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("s")
    if beside == "flagged":
        other.verdict = KnowledgeCheckVerdict.wrong("other_gone", _EVIDENCE)
        clock.now += timedelta(minutes=2)
        await use("s")
    clock.now += timedelta(minutes=2)
    start = plain.calls
    for index in range(12):  # within a minute of the first of them
        clock.now += timedelta(seconds=5)
        await use(f"s{index}")
    assert plain.calls - start == 1


async def test_a_repeated_plain_flag_spares_the_recheck_on_scheduled_passes(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge, row=True)
    clock, files, rows, recheck = Clock(), Source(), Source("r1", kind="row"), Recheck()
    checks = KnowledgeChecks([files.check(), rows.check("rows"), recheck.check()], clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("s1")
    rows.verdict = KnowledgeCheckVerdict.wrong("rows_gone", _EVIDENCE)
    clock.now += timedelta(minutes=20)
    await use("s2")  # a new finding: rechecked once
    files.digest = "v2"
    before = list(recheck.runs)
    for _ in range(5):
        clock.now += timedelta(hours=2)
        await _pass(knowledge, notices, checks).run()
    # Each pass finds the row's flag again and nothing new: no paid recheck.
    assert recheck.runs == before


async def test_a_waited_wrong_recheck_verdict_lapses_after_an_hour_in_a_session(
    stores,
) -> None:
    knowledge, _ = stores
    await _seed(knowledge, fingerprint=None)
    clock, recheck = Clock(), Recheck()
    use = QuietUses(knowledge, KnowledgeChecks([recheck.check()], clock=clock))
    await use("earlier")
    clock.now += timedelta(hours=2)  # past the unwatched floor: a new session rechecks
    recheck.verdict = KnowledgeCheckVerdict.wrong("recheck_wrong", _EVIDENCE)
    assert _reasons(await use("long")) == ["recheck_wrong"]
    clock.now += timedelta(minutes=30)
    await use("long")  # remembered within the hour
    assert len(recheck.runs) == 2
    recheck.verdict = KnowledgeCheckVerdict.still_correct()
    clock.now += timedelta(minutes=40)
    notes = await use("long")  # an hour on: rechecked, as a kept verdict would be
    assert len(recheck.runs) == 3 and _reasons(notes) == []


async def test_a_flagged_plain_check_with_no_verdict_still_spares_the_scheduled_recheck(
    stores,
) -> None:
    knowledge, notices = stores
    await _seed(knowledge, row=True)
    clock, files, rows, recheck = Clock(), Source(), Source("r1", kind="row"), Recheck()
    checks = KnowledgeChecks(
        [files.check(), rows.check("rows"), recheck.check()],
        clock=clock,
        check_timeout_seconds=0.1,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    rows.verdict = KnowledgeCheckVerdict.wrong("rows_gone", _EVIDENCE)
    clock.now += timedelta(minutes=20)
    await use("s2")  # the row's flag is raised and stays open
    files.digest = "v2"
    rows.delay = 1.0  # on the pass, the flagged check times out: no verdict either way
    before = list(recheck.runs)
    for _ in range(3):
        clock.now += timedelta(hours=2)
        await _pass(knowledge, notices, checks).run()
    assert recheck.runs == before


@pytest.mark.parametrize("found_by", ["recheck", "plain"])
async def test_a_use_that_found_the_entry_wrong_leaves_no_floor_for_other_sessions(
    stores, found_by: str
) -> None:
    knowledge, _ = stores
    await _seed(knowledge, fingerprint=None)
    clock, source, recheck = Clock(), Source(None), Recheck()
    checks = KnowledgeChecks(
        [source.check(), source.check("other", fresh_for=EVERY_USE), recheck.check()]
        if found_by == "plain"
        else [source.check(), recheck.check()],
        clock=clock,
    )
    use = QuietUses(knowledge, checks)  # no notice store
    await use("first")
    clock.now += timedelta(hours=2)  # past the unwatched floor: the recheck is due
    if found_by == "recheck":
        recheck.verdict = KnowledgeCheckVerdict.wrong("recheck_wrong", _EVIDENCE)
        expected = ["recheck_wrong"]
    else:
        wrong = KnowledgeCheckVerdict.wrong("other_gone", _EVIDENCE)
        checks._checks["other"] = KnowledgeCheck(
            id="other",
            reasons=frozenset({"other_gone"}),
            run=_Always(wrong),
            basis_kinds=frozenset({"file"}),
            fresh_for=EVERY_USE,
        )
        expected = ["other_gone"]
    assert _reasons(await use("second")) == expected
    clock.now += timedelta(seconds=10)
    # Another session within the plain floor: still told it is wrong, never trusted.
    third = await use("third")
    assert _reasons(third) == expected


class _Always:
    def __init__(self, verdict: KnowledgeCheckVerdict) -> None:
        self.verdict = verdict

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        return self.verdict


# ---------------------------------------------------------------------------
# Each check renews its own freshness
# ---------------------------------------------------------------------------


async def test_a_windowed_check_renews_its_window_while_the_recheck_stands(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, digest, windowed, recheck = Clock(), Source(), Source(None), Recheck()
    checks = KnowledgeChecks(
        [digest.check(), windowed.check("win", fresh_for=timedelta(hours=1)), recheck.check()],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    await use("s0")
    clock.now += timedelta(hours=2)  # the window has passed; the file is unchanged
    for index in range(5):
        await use(f"s{index + 1}")
        clock.now += timedelta(minutes=2)
    # The windowed check ran once and renewed its window; the recheck stood throughout.
    assert windowed.calls == 2
    assert recheck.runs == ["at_use"]
    for _ in range(3):  # scheduled passes within that renewed hour run it no more
        clock.now += timedelta(minutes=5)
        await _pass(knowledge, notices, checks).run()
    assert windowed.calls == 2


async def test_one_changed_use_settles_a_recheck_beside_a_windowed_check(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, digest, windowed, recheck = Clock(), Source(), Source(None), Recheck()
    checks = KnowledgeChecks(
        [
            digest.check(fresh_for=EVERY_USE),
            windowed.check("win", fresh_for=timedelta(days=1)),
            recheck.check(),
        ],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    await use("s0")
    digest.digest = "v2"  # the file changes; the one-day window is still fresh
    clock.now += timedelta(minutes=11)
    await use("s1")  # the change runs every check watching the file, the windowed one too
    assert recheck.runs == ["at_use", "at_use"]
    assert windowed.calls == 2
    assert await _fingerprint(knowledge) == "v2"
    for index in range(3):
        clock.now += timedelta(seconds=30)
        notes = await use(f"new{index}")
        assert NOTE not in notes.unchecked
    # One changed use settled it: no paid reruns, and the window holds again.
    assert recheck.runs == ["at_use", "at_use"]
    assert windowed.calls == 2


# ---------------------------------------------------------------------------
# A stored fingerprint moves only once every recheck watching it judged the change
# ---------------------------------------------------------------------------


async def test_a_held_recheck_on_a_pass_leaves_the_fingerprint_unjudged(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks([source.check(fresh_for=EVERY_USE), recheck.check()], clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("s1")
    clock.now += timedelta(minutes=5)
    source.digest = "v2"  # a change inside the recheck floor: held, not judged
    await _pass(knowledge, notices, checks).run()
    assert recheck.runs == ["at_use"]
    assert await _fingerprint(knowledge) == "v1"
    clock.now += timedelta(minutes=20)
    await use("s2")  # past the floor: the recheck judges the change, and then it moves
    assert recheck.runs == ["at_use", "at_use"]
    assert await _fingerprint(knowledge) == "v2"


async def test_an_acknowledged_windowed_check_leaves_the_others_window_renewed(
    stores,
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, plain, first, second, recheck = Clock(), Source(), Source(None), Source(None), Recheck()
    first.verdict = KnowledgeCheckVerdict.wrong("w1_gone", _EVIDENCE)
    flag = await raise_knowledge_flag(
        notices,
        NOTE,
        "w1_gone",
        "Earlier",
        text=f"Contradicted by {_EVIDENCE.source}: {_EVIDENCE.summary}",
    )
    await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="person")
    hour = timedelta(hours=1)
    checks = KnowledgeChecks(
        [
            plain.check(),
            first.check("w1", fresh_for=hour),
            second.check("w2", fresh_for=hour),
            recheck.check(),
        ],
        clock=clock,
    )
    writes = 0
    confirm, renew = knowledge.confirm_entry, knowledge.record_check_renewals

    async def counting(*args, **kwargs):
        nonlocal writes
        writes += 1
        return await confirm(*args, **kwargs)

    async def counting_renewals(*args, **kwargs):
        nonlocal writes
        writes += 1
        return await renew(*args, **kwargs)

    knowledge.confirm_entry = counting
    knowledge.record_check_renewals = counting_renewals
    use = Uses(knowledge, notices, checks)
    await use("s1")
    clock.now += timedelta(hours=2)
    before = (first.calls, second.calls, writes)
    for index in range(5):
        await use(f"n{index}")
        clock.now += timedelta(minutes=2)
    # Both windowed checks ran once after the window expired (first repeated its
    # acknowledged finding and renewed alongside second) and neither holds the window open.
    assert first.calls - before[0] == 1
    assert second.calls - before[1] == 1
    assert writes - before[2] == 1


async def test_more_renewals_than_the_cap_keep_the_newest_instead_of_refusing() -> None:
    from cayu.knowledge.records import MAX_CONFIRMATION_RENEWALS

    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    await _seed(store)
    now = datetime.now(UTC) - timedelta(hours=1)
    renewed = {
        f"check{index}": now - timedelta(seconds=index)
        for index in range(MAX_CONFIRMATION_RENEWALS + 1)
    }
    kept = await store.record_check_renewals(NOTE.entry_id, expected_revision=1, renewed=renewed)
    assert len(kept) == MAX_CONFIRMATION_RENEWALS
    assert f"check{MAX_CONFIRMATION_RENEWALS}" not in kept  # the oldest went


async def test_a_recheck_that_stood_keeps_its_own_time_when_another_ran(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge, row=True)
    clock, files, rows = Clock(), Source(), Source("r1", kind="row")
    file_recheck, row_recheck = Recheck(), Recheck()
    checks = KnowledgeChecks(
        [
            files.check(),
            rows.check("rows"),
            file_recheck.check(),
            KnowledgeCheck(
                id="row-recheck",
                reasons=frozenset({"row_recheck_wrong"}),
                run=row_recheck,
                basis_kinds=frozenset({"row"}),
            ),
        ],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    first = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    rows.digest = "r2"  # only the row changes: its recheck runs, the file's stands
    clock.now += timedelta(minutes=20)
    await use("s2")
    assert (len(file_recheck.runs), len(row_recheck.runs)) == (1, 2)
    kept = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    # Not every check ran: no new confirmation, so the time and confirmer stay.
    assert (kept.confirmed_at, kept.confirmed_by) == (first.confirmed_at, first.confirmed_by)
    files.digest = "v2"  # the file changes 25 minutes after its recheck last ran
    clock.now += timedelta(minutes=5)
    notes = await use("s3")
    assert len(file_recheck.runs) == 2  # never held by a floor it didn't earn
    assert NOTE not in notes.unchecked


# ---------------------------------------------------------------------------
# Rechecks on one revision run as a group, and a flag never spares them without a store
# ---------------------------------------------------------------------------


def _second(recheck: Recheck, **fields: Any) -> KnowledgeCheck:
    return KnowledgeCheck(
        id="recheck2",
        reasons=frozenset({"recheck2_wrong"}),
        run=recheck,
        basis_kinds=frozenset({"file"}),
        **fields,
    )


async def test_a_recheck_runs_on_a_change_once_a_kept_plain_verdict_is_superseded(stores) -> None:
    knowledge, _ = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks([source.check(fresh_for=EVERY_USE), recheck.check()], clock=clock)
    use = QuietUses(knowledge, checks)  # no notice store
    await use("s1")
    clock.now += timedelta(minutes=20)
    source.verdict = KnowledgeCheckVerdict.wrong("digest_gone", _EVIDENCE)
    assert _reasons(await use("s2")) == ["digest_gone"]
    runs = len(recheck.runs)
    clock.now += timedelta(minutes=20)
    source.verdict, source.digest = None, "v2"  # the plain check recovers on a changed file
    notes = await use("s3")
    # Its kept verdict no longer stands, and nothing spares the recheck from the change.
    assert len(recheck.runs) == runs + 1
    assert _reasons(notes) == []


def test_more_rechecks_that_share_every_revision_than_slots_is_refused() -> None:
    first, second = Recheck(), Recheck()
    with pytest.raises(ValueError, match="max_concurrency"):
        KnowledgeChecks([first.check(), _second(second)], max_concurrency=1)
    checks = KnowledgeChecks([first.check()], max_concurrency=1)
    with pytest.raises(ValueError, match="max_concurrency"):
        checks.register(_second(second))
    # Rechecks that may not share a revision (an applies rule) are left to run.
    KnowledgeChecks([first.check(), _second(second, applies=lambda _: True)], max_concurrency=1)


async def test_proceeding_rechecks_start_together_or_not_at_all(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, first, second = Clock(), Source(), Recheck(), Recheck()
    checks = KnowledgeChecks(
        [
            source.check(),
            first.check(while_rechecking="proceed"),
            _second(second, while_rechecking="proceed"),
        ],
        clock=clock,
        max_concurrency=2,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    await _settled(checks)
    assert (len(first.runs), len(second.runs)) == (1, 1)
    source.digest = "v2"
    clock.now += timedelta(minutes=20)
    assert checks._slots.try_acquire()  # another check holds one of the two slots
    notes = await use("s2")
    await _settled(checks)
    # Not both could start, so neither did: the entry shows as not checked.
    assert (len(first.runs), len(second.runs)) == (1, 1)
    assert NOTE in notes.unchecked
    assert await _fingerprint(knowledge) == "v1"
    checks._slots.release()
    clock.now += timedelta(minutes=1)
    await use("s3")  # both start together and judge the change in one record
    await _settled(checks)
    assert (len(first.runs), len(second.runs)) == (2, 2)
    assert await _fingerprint(knowledge) == "v2"
    clock.now += timedelta(minutes=20)
    notes = await use("s4")
    await _settled(checks)
    assert (len(first.runs), len(second.runs)) == (2, 2)
    assert NOTE not in notes.unchecked and NOTE not in notes.rechecking


async def test_a_group_larger_than_the_slots_runs_in_the_slots_there_are(stores, caplog) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, first, second = Clock(), Source(), Recheck(), Recheck()
    checks = KnowledgeChecks(
        [
            source.check(),
            first.check(while_rechecking="proceed"),
            _second(second, while_rechecking="proceed", applies=lambda _: True),
        ],
        clock=clock,
        max_concurrency=1,
    )
    use = Uses(knowledge, notices, checks)
    source.digest = "v2"
    with caplog.at_level(logging.WARNING, logger="cayu.knowledge.checks"):
        for session in ("s1", "s2", "s3"):
            notes = await use(session)
            await _settled(checks)
            clock.now += timedelta(minutes=20)
    # The first use ran both in the one slot, in one record: the change settled.
    assert (len(first.runs), len(second.runs)) == (1, 1)
    assert await _fingerprint(knowledge) == "v2"
    assert NOTE not in notes.unchecked
    warned = [r for r in caplog.records if "max_concurrency" in r.getMessage()]
    assert len(warned) == 1


async def test_a_group_in_flight_counts_for_every_recheck_in_it(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    gate = asyncio.Event()

    class Slow(Recheck):
        async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
            if subject.trigger == "at_use":
                await gate.wait()
            return await super().__call__(subject)

    clock, source, first, second = Clock(), Source(), Slow(), Slow()
    checks = KnowledgeChecks(
        [
            source.check(),
            first.check(while_rechecking="proceed"),
            _second(second, while_rechecking="proceed"),
        ],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    first_use = await use("s1")
    assert NOTE in first_use.rechecking
    clock.now += timedelta(minutes=1)
    again = await use("s2")  # the group is still running: nothing more starts
    assert NOTE in again.rechecking and NOTE not in again.unchecked
    assert checks.health().rechecking == 1
    gate.set()
    await _settled(checks)
    assert (len(first.runs), len(second.runs)) == (1, 1)
    assert await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE) is not None


async def test_an_unconfirmed_entry_never_lets_a_recheck_that_never_ran_stand(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, first, second = Clock(), Source(), Recheck(), Recheck()
    checks = KnowledgeChecks(
        [
            source.check(),
            first.check(while_rechecking="proceed"),
            _second(second, while_rechecking="proceed"),
        ],
        clock=clock,
        max_concurrency=2,
    )
    use = Uses(knowledge, notices, checks)
    assert checks._slots.try_acquire()  # one slot is busy: the group can't start
    notes = await use("s1")
    await _settled(checks)
    assert (first.runs, second.runs) == ([], [])
    assert NOTE in notes.unchecked  # neither stands on anything
    assert await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE) is None
    checks._slots.release()
    clock.now += timedelta(minutes=1)
    await use("s2")
    await _settled(checks)
    assert (len(first.runs), len(second.runs)) == (1, 1)
    assert await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE) is not None


async def test_renewals_alone_never_make_a_confirmation(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, first, second = Clock(), Source(), Recheck(), Recheck()
    checks = KnowledgeChecks(
        [source.check(), first.check(), _second(second)], clock=clock, max_concurrency=2
    )
    # What the checks that judged it record when not every check did: renewals only.
    await knowledge.record_check_renewals(
        NOTE.entry_id,
        expected_revision=1,
        renewed={"digest": clock.now, "recheck": clock.now},
        access_scope=SCOPE,
    )
    assert await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE) is None
    entry = await knowledge.get_entry(NOTE.entry_id, access_scope=SCOPE)
    renewals = await knowledge.read_check_renewals(NOTE.entry_id, access_scope=SCOPE)
    assert current_knowledge_validity(entry, None, renewals).last_confirmed_at is None
    # The model is never told it was confirmed.
    ctx = ToolContext(session_id="s1", knowledge_store=knowledge, knowledge_access_scope=SCOPE)
    with knowledge_checks_scope(None):
        shown = await ReadKnowledgeTool().run(ctx, {"entry_id": NOTE.entry_id})
    assert "Last confirmed" not in shown.content
    # The recheck with no renewal of its own counts as never run, and runs.
    clock.now += timedelta(minutes=1)
    await Uses(knowledge, notices, checks)("s1")
    assert (len(first.runs), len(second.runs)) == (0, 1)


async def test_a_grouped_check_gets_its_whole_timeout_once_its_turn_comes(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    slow, fast = Source(), Source()
    slow.delay = 0.4
    checks = KnowledgeChecks(
        [
            slow.check("slow", fresh_for=UNTIL_CHANGED, timeout_seconds=5),
            fast.check("fast", fresh_for=UNTIL_CHANGED, timeout_seconds=0.1),
        ],
        max_concurrency=2,  # a scheduled pass has one slot: the two take turns in it
    )
    await _pass(knowledge, notices, checks).run()
    # The fast one waited its turn behind the slow one, then ran within its own timeout.
    assert (slow.calls, fast.calls) == (1, 1)
    assert await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE) is not None


async def test_a_partial_background_run_never_records_the_plain_floor(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, first, second = Clock(), Source(), Source()
    checks = KnowledgeChecks(
        [first.check("a"), second.check("b")],
        clock=clock,
        while_rechecking="proceed",
        max_concurrency=1,
    )
    use = Uses(knowledge, notices, checks)
    notes = await use("s1")  # one plain check gets the slot, the other none
    await _settled(checks)
    assert NOTE in notes.unchecked
    assert (first.calls, second.calls) == (1, 0)
    clock.now += timedelta(seconds=10)
    notes = await use("s2")  # within the plain floor: it was never earned
    await _settled(checks)
    assert first.calls == 2
    assert NOTE in notes.unchecked


async def test_a_change_runs_a_windowed_check_that_watches_it(stores) -> None:
    from cayu.knowledge.on_change import recheck_knowledge_on_change

    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck, timed = Clock(), Source(), Recheck(), Source(None)
    checks = KnowledgeChecks(
        [
            source.check(),
            recheck.check(fresh_for=timedelta(hours=1)),
            # No basis kinds: it watches nothing, and keeps its pure time window.
            KnowledgeCheck(
                id="timed",
                reasons=frozenset({"timed_gone"}),
                run=timed,
                fresh_for=timedelta(hours=1),
            ),
        ],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    assert (len(recheck.runs), timed.calls) == (1, 1)
    source.digest = "v2"
    clock.now += timedelta(minutes=5)
    await use("s2")  # inside the window, but the file it watches changed: it runs
    assert (len(recheck.runs), timed.calls) == (2, 1)
    assert await _fingerprint(knowledge) == "v2"
    report = await recheck_knowledge_on_change(
        checks,
        knowledge,
        notices,
        kind="file",
        reference="example/orders.py",
        fingerprint="v2",
        access_scope=SCOPE,
        deadline_seconds=5,
    )
    # v2 is stored only because every check watching the file judged it.
    assert report.already_current == 1


async def test_a_windowed_watcher_that_cant_tell_keeps_the_change_visible(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, windowed = Clock(), Source(), Source(None)
    windowed.verdict = CANNOT_TELL
    checks = KnowledgeChecks(
        [source.check(fresh_for=EVERY_USE), windowed.check("win", fresh_for=timedelta(hours=1))],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    await knowledge.record_check_renewals(
        NOTE.entry_id, expected_revision=1, renewed={"win": clock.now}, access_scope=SCOPE
    )
    source.digest = "v2"
    clock.now += timedelta(minutes=5)
    notes = await use("s2")  # the windowed check runs on the change, and can't tell
    assert windowed.calls == 2
    assert NOTE in notes.unchecked
    assert await _fingerprint(knowledge) in (None, "v1")


async def test_a_change_a_later_batch_finds_wakes_the_windowed_watchers(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, windowed, recheck = Clock(), Source(None), Recheck()
    checks = KnowledgeChecks(
        [windowed.check("win", fresh_for=timedelta(hours=6)), recheck.check()], clock=clock
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    assert (windowed.calls, len(recheck.runs)) == (1, 1)
    # The recheck reads the file itself and finds it changed.
    recheck.verdict = KnowledgeCheckVerdict.still_correct(
        [KnowledgeBasisRefresh(kind="file", reference="example/orders.py", fingerprint="v2")]
    )
    clock.now += timedelta(minutes=65)  # past the unwatched floor: the recheck runs
    notes = await use("s2")
    assert len(recheck.runs) == 2
    # The change it found woke the windowed check, inside its window, in the same use.
    assert windowed.calls == 2
    assert await _fingerprint(knowledge) == "v2"
    assert NOTE not in notes.unchecked


async def test_a_change_found_in_the_background_makes_its_watchers_due(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, windowed = Clock(), Source(), Source(None)
    checks = KnowledgeChecks(
        [
            source.check(fresh_for=EVERY_USE, while_rechecking="proceed"),
            windowed.check("win", fresh_for=timedelta(hours=6)),
        ],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    await _settled(checks)
    assert (source.calls, windowed.calls) == (1, 1)
    assert await _fingerprint(knowledge) == "v1"
    source.digest = "v2"
    clock.now += timedelta(minutes=5)
    notes = await use("s2")  # the plain check runs on in the background and sees v2
    await _settled(checks)
    assert NOTE in notes.rechecking or NOTE in notes.unchecked
    assert await _fingerprint(knowledge) == "v1"  # the windowed check hasn't judged v2
    clock.now += timedelta(minutes=5)
    notes = await use("s3")  # a new session: the withheld change made it due
    await _settled(checks)
    assert windowed.calls == 2
    assert await _fingerprint(knowledge) == "v2"


async def test_a_watcher_the_deadline_cuts_short_is_marked_and_due_next_time(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, windowed = Clock(), Source(), Source(None)
    checks = KnowledgeChecks(
        [source.check(fresh_for=EVERY_USE), windowed.check("win", fresh_for=timedelta(hours=6))],
        clock=clock,
        deadline_seconds=0.3,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    source.digest = "v2"
    windowed.delay = 1.0  # woken by the change, but it can't finish before the deadline
    clock.now += timedelta(minutes=5)
    notes = await use("s2")
    assert NOTE in notes.unchecked
    assert await _fingerprint(knowledge) == "v1"
    await asyncio.sleep(1.0)
    windowed.delay = 0.0
    clock.now += timedelta(minutes=5)
    notes = await use("s3")
    assert NOTE not in notes.unchecked
    assert await _fingerprint(knowledge) == "v2"


async def test_a_check_with_an_open_flag_of_its_own_is_never_owed_a_change(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, windowed = Clock(), Source(), Source(None)
    checks = KnowledgeChecks(
        [source.check(fresh_for=EVERY_USE), windowed.check("win", fresh_for=timedelta(hours=6))],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    await raise_knowledge_flag(notices, NOTE, "win_gone", "Out of date")
    source.digest = "v2"
    for index in range(4):
        clock.now += timedelta(minutes=1)
        notes = await use(f"n{index}")
        # Its flag shows; it isn't rerun for the change, and nothing alternates.
        assert _reasons(notes) == ["win_gone"]
        assert NOTE not in notes.unchecked
    assert windowed.calls == 1


async def test_an_owed_check_that_gets_a_flag_of_its_own_is_owed_nothing(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, windowed = Clock(), Source(), Source(None)
    checks = KnowledgeChecks(
        [
            source.check(fresh_for=EVERY_USE, while_rechecking="proceed"),
            windowed.check("win", fresh_for=timedelta(hours=6)),
        ],
        clock=clock,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    await _settled(checks)
    source.digest = "v2"
    clock.now += timedelta(minutes=5)
    await use("s2")  # seen in the background: the windowed check is owed the change
    await _settled(checks)
    reader = scoped_knowledge_reader(knowledge, SCOPE)
    from cayu.knowledge.checks import _reader_identity

    assert checks._owed_checks(_reader_identity(reader), NOTE) == {"win"}
    await raise_knowledge_flag(notices, NOTE, "win_gone", "Out of date")
    for index in range(3):
        clock.now += timedelta(minutes=1)
        notes = await use(f"n{index}")
        await _settled(checks)
        assert _reasons(notes) == ["win_gone"]
    # Its flag shows, so it isn't rerun, and it's owed nothing any more.
    assert windowed.calls == 1
    assert checks._owed_checks(_reader_identity(reader), NOTE) == frozenset()


@pytest.mark.parametrize("mode", ["wait", "proceed"])
async def test_a_flagged_windowed_check_is_never_woken_and_blocks_a_confirmation(
    stores, mode
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, flagged_one, other = Clock(), Source(), Source(None), Source(None)
    hours = timedelta(hours=6)
    checks = KnowledgeChecks(
        [
            source.check(fresh_for=EVERY_USE),
            flagged_one.check("win1", fresh_for=hours),
            other.check("win2", fresh_for=hours),
        ],
        clock=clock,
        while_rechecking=mode,
    )
    use = Uses(knowledge, notices, checks)
    await use("s1")
    await _settled(checks)
    first = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    await raise_knowledge_flag(notices, NOTE, "win1_gone", "Out of date")
    source.digest = "v2"
    for index in range(3):
        clock.now += timedelta(minutes=2)
        notes = await use(f"n{index}")
        await _settled(checks)
        assert "win1_gone" in _reasons(notes)
    # Its own open flag keeps it from running, a change or not, and blocks a confirmation.
    assert flagged_one.calls == 1
    kept = await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE)
    assert kept.confirmed_at == first.confirmed_at
    assert await _fingerprint(knowledge) == "v1"


@pytest.mark.parametrize("mode", ["wait", "proceed"])
async def test_a_superseded_kept_verdict_never_blocks_the_record(stores, mode) -> None:
    knowledge, _ = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Recheck()
    checks = KnowledgeChecks([source.check(), recheck.check(while_rechecking=mode)], clock=clock)
    use = QuietUses(knowledge, checks)  # no notice store
    await use("s1")
    await _settled(checks)
    source.digest = "v2"
    recheck.verdict = KnowledgeCheckVerdict.wrong("recheck_wrong", _EVIDENCE)
    clock.now += timedelta(minutes=20)
    await use("s2")
    await _settled(checks)
    recheck.verdict = KnowledgeCheckVerdict.still_correct()
    clock.now += timedelta(minutes=15)
    await use("s3")  # past its floor the change runs it, and it finds v2 still correct
    await _settled(checks)
    assert len(recheck.runs) == 3
    assert await _fingerprint(knowledge) == "v2"
    for index in range(3):
        clock.now += timedelta(minutes=2)
        notes = await use(f"n{index}")
        await _settled(checks)
        assert _reasons(notes) == [] and NOTE not in notes.unchecked
    assert len(recheck.runs) == 3  # no paid recheck after the change settled


# ---------------------------------------------------------------------------
# A recheck whose run couldn't tell waits out recheck_floor, in every session
# ---------------------------------------------------------------------------


class Paid(Recheck):
    """A recheck whose answer comes from a model run, as the real one's does: it says the
    model answered its run before answering (``Recheck`` answers without one)."""

    def __init__(self, check_id: str = "recheck", **options: Any) -> None:
        super().__init__(**options)
        self.check_id = check_id

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        if subject.trigger == "at_use" and self.at_use is None:
            return CANNOT_TELL
        _model_run_marker()()
        self.runs.append(subject.trigger)
        return self.verdict

    def check(self, **fields: Any) -> KnowledgeCheck:
        return KnowledgeCheck(
            id=self.check_id,
            reasons=frozenset({f"{self.check_id}_wrong"}),
            run=self,
            basis_kinds=frozenset({"file"}),
            **fields,
        )


@pytest.mark.parametrize("mode", ["wait", "proceed"])
@pytest.mark.parametrize("confirmed", [False, True])
async def test_a_recheck_that_couldnt_tell_is_not_paid_for_again_within_its_floor(
    stores, mode: str, confirmed: bool
) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Paid()
    checks = KnowledgeChecks([source.check(), recheck.check(while_rechecking=mode)], clock=clock)
    use = Uses(knowledge, notices, checks)
    if confirmed:
        await use("s0")
        await _settled(checks)
        assert recheck.runs == ["at_use"] and await _fingerprint(knowledge) == "v1"
        clock.now += timedelta(hours=2)
        source.digest = "v2"  # a change brings the recheck back
    recheck.verdict = CANNOT_TELL
    before = len(recheck.runs)
    ran_at: list[int] = []
    for minute in range(2, 22, 2):
        clock.now += timedelta(minutes=2)
        runs = len(recheck.runs)
        notes = await use(f"s{minute}")  # a new session each time
        await _settled(checks)
        if len(recheck.runs) > runs:
            ran_at.append(minute)
        else:
            # Held: not checked, as a change the floor holds is, and not being rechecked.
            assert NOTE in notes.unchecked
    # Once, then once more when the floor from that run has passed.
    assert ran_at == [2, 12] and len(recheck.runs) == before + 2
    assert await _fingerprint(knowledge) == ("v1" if confirmed else None)


async def test_a_recheck_that_couldnt_tell_is_held_in_its_own_session_too(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, recheck = Clock(), Paid()
    recheck.verdict = CANNOT_TELL
    use = Uses(knowledge, notices, KnowledgeChecks([recheck.check()], clock=clock))
    for _ in range(3):
        clock.now += timedelta(minutes=2)
        assert NOTE in (await use("s1")).unchecked
    assert recheck.runs == ["at_use"]


@pytest.mark.parametrize("clear", ["still_correct", "wrong"])
async def test_a_clear_verdict_forgets_the_hold(stores, clear: str) -> None:
    from cayu.knowledge.on_change import recheck_knowledge_on_change

    knowledge, notices = stores
    await _seed(knowledge)
    clock, recheck = Clock(), Paid()
    check = recheck.check()
    checks = KnowledgeChecks([check], clock=clock)
    use = Uses(knowledge, notices, checks)
    recheck.verdict = CANNOT_TELL
    await use("s1")
    assert checks._recheck_held(check, NOTE, use.reader, clock.now)

    async def reported() -> None:  # a reported change runs it, held or not
        await recheck_knowledge_on_change(
            checks,
            knowledge,
            notices,
            kind="file",
            reference="example/orders.py",
            access_scope=SCOPE,
            deadline_seconds=5,
        )

    # A run that can't tell there holds too; one that says clearly forgets it.
    clock.now += timedelta(minutes=1)
    await reported()
    assert recheck.runs == ["at_use", "on_change"]
    assert checks._recheck_held(check, NOTE, use.reader, clock.now + timedelta(minutes=9))
    recheck.verdict = (
        KnowledgeCheckVerdict.still_correct()
        if clear == "still_correct"
        else KnowledgeCheckVerdict.wrong("recheck_wrong", _EVIDENCE)
    )
    await reported()
    assert not checks._inconclusive
    assert not checks._recheck_held(check, NOTE, use.reader, clock.now)


@pytest.mark.parametrize("why", ["no_model_run", "no_slot", "off_at_use"])
async def test_a_recheck_that_never_began_a_run_holds_nothing(stores, why: str) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock = Clock()
    # Recheck answers without saying the model answered, as the real one does when it
    # refuses before starting a run (a missing label, no session to charge, nested).
    recheck = (
        Recheck()
        if why == "no_model_run"
        else Paid(at_use=None if why == "off_at_use" else "budget")
    )
    recheck.verdict = CANNOT_TELL
    checks = KnowledgeChecks(
        [recheck.check()], clock=clock, max_concurrency=1, deadline_seconds=0.2
    )
    use = Uses(knowledge, notices, checks)
    if why == "no_slot":
        assert await checks._slots.acquire(1.0, 1)
        try:
            assert NOTE in (await use("s1")).unchecked
        finally:
            checks._slots.release(1)
    else:
        assert NOTE in (await use("s1")).unchecked
    assert not checks._inconclusive
    clock.now += timedelta(minutes=2)
    await use("s2")
    assert (
        recheck.runs
        == {
            "no_model_run": ["at_use", "at_use"],
            "no_slot": ["at_use"],
            "off_at_use": [],
        }[why]
    )
    # A run that did begin then holds the next session.
    if why == "no_slot":
        clock.now += timedelta(minutes=2)
        await use("s3")
        assert recheck.runs == ["at_use"]


async def test_a_scheduled_pass_honours_the_hold_and_keeps_the_rechecks_flag(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, recheck = Clock(), Paid()
    checks = KnowledgeChecks([recheck.check()], clock=clock)
    recheck.verdict = KnowledgeCheckVerdict.wrong("recheck_wrong", _EVIDENCE)
    await _pass(knowledge, notices, checks).run()
    [flag] = await list_knowledge_flags(notices)
    assert flag.status == "open"
    # A pass reruns a check with a flag of its own; this time it can't tell.
    recheck.verdict = CANNOT_TELL
    clock.now += timedelta(hours=2)
    await _pass(knowledge, notices, checks).run()
    assert recheck.runs == ["scheduled", "scheduled"]
    clock.now += timedelta(minutes=2)
    await _pass(knowledge, notices, checks).run()
    # Held: not run, and its flag is kept as when it can't tell, not resolved.
    assert recheck.runs == ["scheduled", "scheduled"]
    assert [flag.status for flag in await list_knowledge_flags(notices)] == ["open"]
    clock.now += timedelta(minutes=9)
    await _pass(knowledge, notices, checks).run()
    assert recheck.runs == ["scheduled"] * 3


async def test_a_scheduled_run_that_couldnt_tell_holds_the_next_use(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, recheck = Clock(), Paid()
    recheck.verdict = CANNOT_TELL
    checks = KnowledgeChecks([recheck.check()], clock=clock)
    await _pass(knowledge, notices, checks).run()
    clock.now += timedelta(minutes=2)
    assert NOTE in (await Uses(knowledge, notices, checks)("s1")).unchecked
    assert recheck.runs == ["scheduled"]


async def test_a_change_owed_to_a_held_recheck_waits_for_its_floor(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, source, recheck = Clock(), Source(), Paid()
    # A recheck with a window of its own: spared by it, woken by a change it watches, and
    # owed a change it didn't judge.
    check = recheck.check(fresh_for=timedelta(hours=1))
    checks = KnowledgeChecks([source.check(), check], clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("s1")
    assert recheck.runs == ["at_use"] and await _fingerprint(knowledge) == "v1"
    source.digest = "v2"
    recheck.verdict = CANNOT_TELL
    clock.now += timedelta(minutes=5)
    assert NOTE in (await use("s2")).unchecked  # woken by the change; can't tell
    assert len(recheck.runs) == 2
    owed = checks._owed_checks(_reader_identity(use.reader), NOTE)
    assert owed == {"recheck"}
    clock.now += timedelta(minutes=2)
    # Owed, but held: not run, still not checked, and still owed.
    assert NOTE in (await use("s3")).unchecked
    assert len(recheck.runs) == 2
    assert checks._owed_checks(_reader_identity(use.reader), NOTE) == owed
    recheck.verdict = KnowledgeCheckVerdict.still_correct()
    clock.now += timedelta(minutes=9)
    notes = await use("s4")  # past the floor the owed change runs it
    assert len(recheck.runs) == 3 and NOTE not in notes.unchecked
    assert not checks._owed_checks(_reader_identity(use.reader), NOTE)
    assert await _fingerprint(knowledge) == "v2"


async def test_a_held_recheck_leaves_its_group_and_the_rest_run(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, first, second = Clock(), Paid(), Paid("recheck2")
    first.verdict = CANNOT_TELL
    checks = KnowledgeChecks([first.check(), second.check()], clock=clock)
    use = Uses(knowledge, notices, checks)
    await use("s1")  # nothing confirmed it: both run, as one group
    assert first.runs == second.runs == ["at_use"]
    clock.now += timedelta(minutes=2)
    notes = await use("s2")
    # As beside a recheck its floor holds: the held one doesn't run, the other does, and
    # nothing is confirmed while one hasn't judged it.
    assert first.runs == ["at_use"] and second.runs == ["at_use", "at_use"]
    assert NOTE in notes.unchecked
    assert await knowledge.read_confirmation(NOTE.entry_id, access_scope=SCOPE) is None


async def test_a_hold_is_kept_by_store_and_scope() -> None:
    clock, recheck = Clock(), Paid()
    recheck.verdict = CANNOT_TELL
    checks = KnowledgeChecks([recheck.check()], clock=clock)
    one, other = InMemoryKnowledgeStore(), InMemoryKnowledgeStore()
    await _seed(one)
    await _seed(other)
    await QuietUses(one, checks)("s1")
    clock.now += timedelta(minutes=2)
    # The same entry id in another store, or read under another scope, is its own.
    await QuietUses(other, checks)("s2")
    narrower = QuietUses(one, checks)
    narrower.reader = scoped_knowledge_reader(one, KnowledgeAccessScope.for_namespace(NAMESPACE))
    await narrower("s3")
    assert recheck.runs == ["at_use"] * 3
    await QuietUses(one, checks)("s4")
    assert recheck.runs == ["at_use"] * 3


async def test_a_hold_for_a_freed_store_is_forgotten() -> None:
    import gc
    import weakref

    from cayu.knowledge._store_tokens import STORE_TOKENS

    clock, recheck = Clock(), Paid()
    recheck.verdict = CANNOT_TELL
    checks = KnowledgeChecks([recheck.check()], clock=clock)
    store = InMemoryKnowledgeStore()
    await _seed(store)
    token = STORE_TOKENS.token(store)
    await QuietUses(store, checks)("s1")
    assert len(checks._inconclusive) == 1
    alive = weakref.ref(store)
    del store
    gc.collect()
    assert alive() is None and token is not None and not STORE_TOKENS.live(token)
    checks._purge_freed()
    assert not checks._inconclusive


async def test_an_explicit_every_use_recheck_is_never_held(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock, recheck = Clock(), Paid()
    recheck.verdict = CANNOT_TELL
    checks = KnowledgeChecks([recheck.check(fresh_for=EVERY_USE)], clock=clock)
    use = Uses(knowledge, notices, checks)
    for session in ("s1", "s2", "s3"):
        clock.now += timedelta(minutes=1)
        assert NOTE in (await use(session)).unchecked
    # The application asked for every use: each one runs it, with nothing held.
    assert recheck.runs == ["at_use"] * 3 and not checks._inconclusive


async def test_a_hold_counts_from_when_the_run_ended_not_when_the_pass_began(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    clock = Clock()

    class Late(Paid):
        """Reached late in a pass, whose time is fixed at its start."""

        async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
            if subject.trigger == "scheduled":
                clock.now += timedelta(minutes=11)
            return await super().__call__(subject)

    recheck = Late()
    recheck.verdict = CANNOT_TELL
    checks = KnowledgeChecks([recheck.check()], clock=clock)
    await _pass(knowledge, notices, checks).run()
    clock.now += timedelta(seconds=30)
    assert NOTE in (await Uses(knowledge, notices, checks)("s1")).unchecked
    assert recheck.runs == ["scheduled"]
