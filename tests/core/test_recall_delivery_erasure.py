"""Staged recall deliveries that repeat a knowledge entry are found, and erased with it."""

from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import Any, LiteralString, cast

import pytest
from tests.core.test_agent_work_context_store import _ManualClock, _subscription_policy
from tests.core.test_knowledge_reader_sessions import _Database
from tests.core.work_context_store_conformance import (
    _create_delivery_knowledge,
    _delivery_processor,
    _process_delivery,
    _stageable_delivery,
    checkpoint,
    context,
    recall_delivery,
)

from cayu.knowledge.erasure import (
    KnowledgeErasureDeliveries,
    erase_knowledge_entry,
    preview_knowledge_erasure,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage import InMemoryKnowledgeStore, SQLiteAgentWorkContextStore
from cayu.storage._recall_delivery_entry_schema import (
    DELIVERY_ENTRIES_INDEX,
    POSTGRES_DELIVERIES_WITH_ENTRY,
    POSTGRES_ERASE_DELIVERY,
    RECALL_DELIVERY_ENTRY_REVISION,
    RECALL_DELIVERY_REFERENCES,
    SQLITE_DELIVERY_REFERENCES,
    SQLITE_ERASE_DELIVERY,
)
from cayu.storage.migrations import SchemaMode, SchemaTooOld
from cayu.work_context import (
    AgentRecallCheckpointMode,
    AgentRecallDeliveryConflict,
    AgentRecallDeliveryEvidenceKind,
    AgentRecallDeliveryState,
    AgentRecallSubscription,
    AgentRecallSubscriptionConflict,
    InMemoryAgentWorkContextStore,
)

pytestmark = pytest.mark.store_semantics

_NOW = datetime(2026, 8, 28, 9, 0, tzinfo=UTC)
_ALL = KnowledgeAccessScope.privileged()


class _Case:
    def __init__(self, name: str, tmp_path, request) -> None:
        self.name = name
        self.clock = _ManualClock(_NOW)
        self.database = None if name == "memory" else _Database(name, tmp_path, request)

    def open(self, mode: SchemaMode = SchemaMode.CREATE) -> Any:
        if self.database is None:
            return InMemoryAgentWorkContextStore(clock=self.clock)
        if self.name == "sqlite":
            return SQLiteAgentWorkContextStore(
                self.database.path, schema_mode=mode, clock=self.clock
            )
        from cayu.storage import PostgresAgentWorkContextStore

        return PostgresAgentWorkContextStore(self.database.dsn, schema_mode=mode, clock=self.clock)

    def run(self, scenario: Any) -> Any:
        async def with_store() -> Any:
            store = self.open()
            try:
                return await scenario(store)
            finally:
                await store.close()

        return asyncio.run(with_store())


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def case(request, tmp_path) -> _Case:
    return _Case(request.param, tmp_path, request)


@pytest.fixture(params=["sqlite", "postgres"])
def database_case(request, tmp_path) -> _Case:
    return _Case(request.param, tmp_path, request)


async def _stage(store: Any, name: str, *entry_ids: str) -> Any:
    """Stage one delivery that carries these entries, in a task of its own."""

    work = context(revision=1, operation_id=f"{name}:context", task_id=f"task:{name}")
    await store.publish_work_context(work, expected_revision=None)
    delivery = await recall_delivery(
        work, delivery_id=name, operation_id=f"{name}:stage", entry_ids=entry_ids
    )
    await store.stage_recall_delivery(delivery)
    return delivery


async def _claim(store: Any, delivery: Any, claim_id: str) -> Any:
    return await store.claim_recall_delivery(
        delivery.key(), claim_id=claim_id, worker_id="worker", lease_seconds=300
    )


async def _acknowledge(store: Any, delivery: Any) -> None:
    claimed = await _claim(store, delivery, f"{delivery.delivery_id}:claim")
    await store.acknowledge_recall_delivery(
        claimed.claim,
        acknowledgement_id=f"{delivery.delivery_id}:accepted",
        evidence_kind=AgentRecallDeliveryEvidenceKind.APPLICATION_HANDOFF,
        evidence_ref="handoff",
        acknowledged_at=_NOW,
    )


def test_an_erased_delivery_is_refused_to_the_worker_that_claimed_it(case) -> None:
    async def scenario(store: Any) -> None:
        held = await _stage(store, "held", "note", "other")
        released = await _stage(store, "released", "note")
        accepted = await _stage(store, "accepted", "note")
        kept = await _stage(store, "kept", "other")
        claimed = await _claim(store, held, "held:claim")
        early = await _claim(store, released, "released:claim")
        await store.release_recall_delivery(
            early.claim, release_id="released:release", reason="later", released_at=_NOW
        )
        await _acknowledge(store, accepted)

        found = await store.read_recall_deliveries_with_entry("note")
        assert [(one.delivery_id, one.state, one.entry_ids) for one in found] == [
            ("accepted", AgentRecallDeliveryState.ACKNOWLEDGED, ("note",)),
            ("held", AgentRecallDeliveryState.CLAIMED, ("note", "other")),
            ("released", AgentRecallDeliveryState.PENDING, ("note",)),
        ]
        assert [one.key for one in found] == [accepted.key(), held.key(), released.key()]
        assert await store.read_recall_deliveries_with_entry("not") == []
        assert await store.erase_recall_deliveries_with_entry("note") == found
        assert await store.erase_recall_deliveries_with_entry("note") == []
        assert await store.read_recall_deliveries_with_entry("note") == []

        for refused in (
            store.renew_recall_delivery(claimed.claim, lease_seconds=300),
            store.release_recall_delivery(
                claimed.claim, release_id="r", reason="later", released_at=_NOW
            ),
            store.acknowledge_recall_delivery(
                claimed.claim,
                acknowledgement_id="a",
                evidence_kind=AgentRecallDeliveryEvidenceKind.APPLICATION_HANDOFF,
                evidence_ref="handoff",
                acknowledged_at=_NOW,
            ),
        ):
            with pytest.raises(AgentRecallDeliveryConflict, match="unknown_delivery"):
                await refused
        for one in (held, released, accepted):
            assert await store.load_recall_delivery(one.delivery_id) is None
            # Also under the claim that it was given out on.
            assert await _claim(store, one, f"{one.delivery_id}:claim") is None
            with pytest.raises(AgentRecallDeliveryConflict):
                await store.stage_recall_delivery(one)
        assert (await _claim(store, kept, "kept:claim")).delivery == kept

    case.run(scenario)


def test_a_worker_goes_on_to_the_next_delivery_and_the_host_can_recall_again(case) -> None:
    async def scenario(store: Any) -> None:
        knowledge = InMemoryKnowledgeStore()
        for entry_id in ("note", "other"):
            await _create_delivery_knowledge(knowledge, entry_id)
        processor = _delivery_processor(knowledge)

        async def recall(work: Any, name: str, after: Any = None) -> Any:
            return await _process_delivery(
                processor, work, operation_id=name, checkpoint_value=after
            )

        async def stage(result: Any, name: str, after: int | None) -> Any:
            delivery = _stageable_delivery(
                result, delivery_id=name, expected_checkpoint_revision=after, staged_at=_NOW
            )
            await store.stage_recall_delivery(delivery)
            return delivery

        work = context(revision=1, operation_id="context-1")
        await store.publish_work_context(work, expected_revision=None)
        first = await recall(work, "first")
        both = await stage(first, "both", None)
        await _create_delivery_knowledge(knowledge, "newer")
        second = await recall(work, "second", first.proposed_checkpoint)
        await stage(second, "next", 1)

        claimed = await _claim(store, both, "claim")
        assert claimed.delivery.delivery_id == "both"
        await knowledge.delete_entry("note", expected_revision=1, hard=True, access_scope=_ALL)
        await store.erase_recall_deliveries_with_entry("note")
        # The claim's id is free again, and what follows isn't held up.
        after = await _claim(store, both, "claim")
        assert after.delivery.delivery_id == "next"
        assert "other" not in str(after.delivery.processing_result["recall"])

        # What else the erased delivery carried comes again once the work context changes.
        again = await recall(work, "again", second.proposed_checkpoint)
        assert again.recall is None or not again.recall.candidates
        changed = context(revision=2, operation_id="context-2", goal="Recall it again")
        await store.publish_work_context(changed, expected_revision=1)
        full = await recall(changed, "full", second.proposed_checkpoint)
        assert full.proposed_checkpoint.processing_mode is AgentRecallCheckpointMode.FULL_INDEX
        await stage(full, "recalled-again", 2)
        (found,) = await store.read_recall_deliveries_with_entry("other")
        assert found.delivery_id == "recalled-again" and found.entry_ids == ("newer", "other")

    case.run(scenario)


async def _subscription(store: Any, knowledge: Any, clock: Any) -> Any:
    """A subscription that isn't published yet, and what recalls for it."""

    processor = _delivery_processor(knowledge)
    work = context(revision=1, operation_id="wake:context", task_id="task:wake")
    await store.publish_work_context(work, expected_revision=None)
    sample = await _process_delivery(
        processor, work, operation_id="wake:policy", checkpoint_value=None
    )
    subscription = AgentRecallSubscription.create(
        subscription_id="subscription",
        agent_id="agent:delivery",
        work_context=work,
        knowledge_namespace="project:delivery",
        access_policy_sha256=sample.access_policy_sha256,
        query="checkpoint-aware delivery evidence",
        admission_policy=_subscription_policy(sample, threshold=0.0),
        minimum_interval_seconds=60,
        expires_at=clock.value + timedelta(days=1),
        revision=1,
        operation_id="wake:publish",
        published_by="application:test",
        published_at=clock.value - timedelta(minutes=1),
    )

    async def recall(name: str) -> Any:
        return await _process_delivery(
            processor,
            work,
            operation_id=f"{name}:processing",
            checkpoint_value=await store.load_recall_checkpoint(subscription.checkpoint_key()),
            checkpoint_stream_id=subscription.checkpoint_stream_id(),
        )

    return subscription, recall


async def _subscribed(store: Any, knowledge: Any, clock: Any) -> Any:
    """What evaluates a published subscription, a wake with a delivery, and claims the wake."""

    subscription, recall = await _subscription(store, knowledge, clock)
    await store.publish_recall_subscription(subscription, expected_revision=None)

    async def evaluate(name: str) -> Any:
        result = await recall(name)
        due = await store.claim_due_recall_subscription(
            subscription.checkpoint_key(),
            claim_id=f"{name}:due",
            runner_id="runner",
            lease_seconds=300,
        )
        assert due is not None
        return await store.commit_recall_subscription_evaluation(
            due.claim,
            result,
            evaluation_id=name,
            delivery_id=f"{name}:delivery",
            staged_by="runner",
            evaluated_at=clock.value,
        )

    async def claim(name: str) -> Any:
        return await store.claim_recall_subscription_wake(
            subscription.checkpoint_key(), claim_id=name, runner_id="runner", lease_seconds=300
        )

    return evaluate, claim


@pytest.mark.parametrize("state", ["pending", "claimed", "released", "acknowledged"])
def test_a_subscriptions_wake_goes_with_its_delivery(case, state) -> None:
    async def scenario(store: Any) -> None:
        knowledge = InMemoryKnowledgeStore()
        await _create_delivery_knowledge(knowledge, "note")
        evaluate, claim = await _subscribed(store, knowledge, case.clock)
        await evaluate("first")
        held = None if state == "pending" else await claim("wake")
        if state == "released":
            await store.release_recall_subscription_wake(
                held.claim, release_id="release", reason="later", released_at=_NOW
            )
        if state == "acknowledged":
            await store.acknowledge_recall_subscription_wake(
                held.claim, acknowledgement_id="woken", acknowledged_at=_NOW
            )
            await _claim(store, held.delivery, "delivery")
        (erased,) = await store.erase_recall_deliveries_with_entry("note")
        assert erased.delivery_id == "first:delivery"
        assert await store.load_recall_subscription_wake("first") is None
        assert await store.load_recall_subscription_evaluation("first") is None
        assert await claim("wake") is None
        if held is not None:
            for refused in (
                store.renew_recall_subscription_wake(held.claim, lease_seconds=300),
                store.release_recall_subscription_wake(
                    held.claim, release_id="r", reason="later", released_at=_NOW
                ),
                store.acknowledge_recall_subscription_wake(
                    held.claim, acknowledgement_id="a", acknowledged_at=_NOW
                ),
            ):
                with pytest.raises(AgentRecallSubscriptionConflict, match="unknown_wake"):
                    await refused

        # The subscription goes on: newer knowledge wakes it, nothing waits for the lost wake.
        await _create_delivery_knowledge(knowledge, "newer")
        case.clock.advance(timedelta(seconds=61))
        await evaluate("second")
        woken = await claim("wake")
        assert woken.wake_id == "second"
        done = await store.acknowledge_recall_subscription_wake(
            woken.claim, acknowledgement_id="woken", acknowledged_at=case.clock.value
        )
        assert (await _claim(store, done.delivery, "delivery")).delivery == done.delivery

    case.run(scenario)


def test_an_erasure_takes_the_deliveries_and_its_preview_counts_them(case) -> None:
    async def scenario(store: Any) -> None:
        knowledge = InMemoryKnowledgeStore()
        await _create_delivery_knowledge(knowledge, "note")
        for name, entry_ids in (("a", ("note", "x")), ("b", ("note",)), ("c", ("note", "x"))):
            staged = await _stage(store, name, *entry_ids)
        await _acknowledge(store, staged)

        async def preview() -> Any:
            view = await preview_knowledge_erasure(
                knowledge, "note", notices=None, work_contexts=store, access_scope=_ALL
            )
            assert view.old_copies_may_remain is store.leaves_erased_bytes
            return view.deliveries

        async def erase(**more: Any) -> Any:
            return await erase_knowledge_entry(
                knowledge, "note", expected_revision=1, notices=None, access_scope=_ALL, **more
            )

        assert await preview() == KnowledgeErasureDeliveries(
            acknowledged=1, waiting=2, waiting_with_other_entries=1
        )
        unnamed = await preview_knowledge_erasure(
            knowledge, "note", notices=None, access_scope=_ALL
        )
        assert unnamed.deliveries is None
        first = await erase()
        assert first.entry_erased and first.deliveries_erased is None
        # What a call without the store, or one that was cut short, left behind.
        second = await erase(work_contexts=store)
        assert not second.entry_erased and second.deliveries_erased == 3
        assert second.old_copies_may_remain is store.leaves_erased_bytes
        assert (await erase(work_contexts=store)).deliveries_erased == 0
        assert not any((await preview()).model_dump().values())

    case.run(scenario)


def test_nothing_is_erased_when_the_store_cannot_find_deliveries() -> None:
    class Older(InMemoryAgentWorkContextStore):
        async def read_recall_deliveries_with_entry(self, entry_id: str) -> Any:
            raise NotImplementedError

    async def scenario() -> None:
        knowledge = InMemoryKnowledgeStore()
        await _create_delivery_knowledge(knowledge, "note")
        with pytest.raises(NotImplementedError):
            await erase_knowledge_entry(
                knowledge,
                "note",
                expected_revision=1,
                notices=None,
                access_scope=_ALL,
                work_contexts=Older(),
            )
        assert await knowledge.get_entry("note", access_scope=_ALL) is not None

    asyncio.run(scenario())


def test_deliveries_from_before_the_revision_are_found(database_case) -> None:
    case = database_case

    async def prepare(store: Any) -> None:
        await _stage(store, "old", "note", "other")

    case.run(prepare)

    async def scenario() -> None:
        dropped = (
            ["TABLE cayu_agent_recall_delivery_entries"]
            + [f"TRIGGER cayu_agent_recall_delivery_entries_{on}" for on in ("insert", "delete")]
            if case.name == "sqlite"
            else [f"INDEX {DELIVERY_ENTRIES_INDEX}"]
        )
        for what in reversed(dropped):
            await case.database.execute(f"DROP {what}")
        for index in RECALL_DELIVERY_REFERENCES:
            await case.database.execute(f"DROP INDEX {index}")
        await case.database.execute(
            f"DELETE FROM cayu_schema_migrations WHERE revision >= {RECALL_DELIVERY_ENTRY_REVISION}"
        )
        # Until then nothing is told that there are none.
        with pytest.raises(SchemaTooOld):
            store = case.open(SchemaMode.VALIDATE)
            try:
                await store.read_recall_deliveries_with_entry("note")
            finally:
                await store.close()
        store = case.open(SchemaMode.MIGRATE)
        try:
            (erased,) = await store.erase_recall_deliveries_with_entry("note")
            assert erased.delivery_id == "old"
            await _stage(store, "new", "note")
            assert len(await store.read_recall_deliveries_with_entry("note")) == 1
        finally:
            await store.close()

    asyncio.run(scenario())


def test_deliveries_are_found_while_postgres_has_no_valid_index(postgres_test_dsn) -> None:
    import psycopg

    from cayu.storage import PostgresAgentWorkContextStore

    async def scenario() -> None:
        store = PostgresAgentWorkContextStore(postgres_test_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await _stage(store, "staged", "note")
            async with await psycopg.AsyncConnection.connect(
                postgres_test_dsn, autocommit=True
            ) as connection:
                # What a build that was stopped leaves.
                await connection.execute(
                    "UPDATE pg_index SET indisvalid = false WHERE indexrelid = %s::regclass",
                    (DELIVERY_ENTRIES_INDEX,),
                )
                assert len(await store.read_recall_deliveries_with_entry("note")) == 1
                await connection.execute(f"DROP INDEX {DELIVERY_ENTRIES_INDEX}")
            assert len(await store.erase_recall_deliveries_with_entry("note")) == 1
        finally:
            await store.close()

    asyncio.run(scenario())


def test_an_erasure_does_not_read_every_delivery(database_case) -> None:
    case = database_case
    tables = {
        "cayu_agent_recall_deliveries",
        "cayu_agent_recall_delivery_states",
        "cayu_agent_recall_delivery_claims",
        "cayu_agent_recall_delivery_releases",
        "cayu_agent_recall_delivery_entries",
        "cayu_agent_recall_subscription_evaluations",
        "cayu_agent_recall_subscription_wake_states",
        "cayu_agent_recall_subscription_wake_claims",
        "cayu_agent_recall_subscription_wake_releases",
    }

    async def scenario(store: Any) -> None:
        await _stage(store, "one", "note")
        if case.name == "sqlite":
            for sql in (SQLITE_DELIVERY_REFERENCES, *SQLITE_ERASE_DELIVERY):
                plan = await case.database.execute(f"EXPLAIN QUERY PLAN {sql}", ("note",))
                assert not [row for row in plan if str(row[3]).startswith("SCAN")], (sql, plan)
            for table in sorted(tables):
                # What the foreign keys look up for each row that goes.
                columns: dict[int, list[str]] = {}
                for key in await case.database.execute(f"PRAGMA foreign_key_list({table})"):
                    if key[2] in tables:
                        columns.setdefault(key[0], []).append(key[3])
                for names in columns.values():
                    sql = f"SELECT 1 FROM {table} WHERE " + " AND ".join(f"{n} = 1" for n in names)
                    plan = await case.database.execute(f"EXPLAIN QUERY PLAN {sql}")
                    assert not str(plan[0][3]).startswith("SCAN"), sql
            return
        import psycopg

        async with await psycopg.AsyncConnection.connect(case.database.dsn) as connection:
            await connection.execute("SET enable_seqscan = off")

            async def plan(sql: str, value: str) -> str:
                rows = await connection.execute(
                    cast("LiteralString", f"EXPLAIN (FORMAT JSON) {sql}"),
                    (value,) * sql.count("%s"),
                )
                return json.dumps(await rows.fetchall())

            assert DELIVERY_ENTRIES_INDEX in await plan(
                POSTGRES_DELIVERIES_WITH_ENTRY, json.dumps(["note"])
            )
            for sql in POSTGRES_ERASE_DELIVERY:
                assert "Seq Scan" not in await plan(sql, "one"), sql
            # What the foreign keys look up for each row that goes.
            keys = await connection.execute(
                "SELECT conrelid::regclass::text, array_agg(a.attname::text) FROM pg_constraint c "
                "JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey) "
                "WHERE contype = 'f' AND confrelid::regclass::text = ANY(%s) "
                "GROUP BY c.oid, conrelid",
                (sorted(tables),),
            )
            for table, columns in await keys.fetchall():
                same = " AND ".join(f"{column} = %s" for column in columns)
                sql = f"SELECT 1 FROM {table} WHERE {same}"
                assert "Seq Scan" not in await plan(sql, "1"), sql

    case.run(scenario)


def test_an_erasure_waits_for_a_claim_that_is_being_made(postgres_test_dsn) -> None:
    import psycopg

    from cayu.storage import PostgresAgentWorkContextStore

    async def scenario() -> None:
        store = PostgresAgentWorkContextStore(postgres_test_dsn, schema_mode=SchemaMode.CREATE)
        try:
            staged = await _stage(store, "staged", "note")
            async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as claiming:
                await claiming.execute("SELECT 1 FROM cayu_agent_recall_delivery_states FOR UPDATE")
                erasing = asyncio.create_task(store.erase_recall_deliveries_with_entry("note"))
                done, _ = await asyncio.wait([erasing], timeout=1)
                assert not done
                # As a claim does next: its row refers to the delivery.
                await claiming.execute("SELECT 1 FROM cayu_agent_recall_deliveries FOR KEY SHARE")
                await claiming.commit()
            assert len(await erasing) == 1
            assert await _claim(store, staged, "late") is None
        finally:
            await store.close()

    asyncio.run(scenario())


def test_an_erasure_does_not_count_what_another_took(postgres_test_dsn) -> None:
    import psycopg

    from cayu.storage import PostgresAgentWorkContextStore

    async def scenario() -> None:
        store = PostgresAgentWorkContextStore(postgres_test_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await _stage(store, "staged", "note")
            async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as other:
                for sql in POSTGRES_ERASE_DELIVERY:
                    await other.execute(cast("LiteralString", sql), ("staged",))
                erasing = asyncio.create_task(store.erase_recall_deliveries_with_entry("note"))
                done, _ = await asyncio.wait([erasing], timeout=1)
                assert not done
                await other.commit()
            assert await erasing == []
        finally:
            await store.close()

    asyncio.run(scenario())


def test_sqlite_overwrites_what_it_erases(tmp_path) -> None:
    path = tmp_path / "cayu.db"

    async def scenario() -> tuple[bytes, bytes]:
        store = SQLiteAgentWorkContextStore(path)
        try:
            await _stage(store, "staged", "zebra")
        finally:
            await store.close()
        before = path.read_bytes()
        store = SQLiteAgentWorkContextStore(path)
        try:
            await store.erase_recall_deliveries_with_entry("zebra")
        finally:
            await store.close()
        return before, path.read_bytes()

    before, after = asyncio.run(scenario())
    assert b"evidence zebra" in before and b"evidence zebra" not in after
    with closing(sqlite3.connect(path)) as connection:
        left = connection.execute("SELECT count(*) FROM cayu_agent_recall_delivery_entries")
        assert left.fetchone() == (0,)


def test_a_sqlite_store_opened_for_reading_changes_nothing(tmp_path) -> None:
    path = tmp_path / "cayu.db"

    async def scenario() -> None:
        store = SQLiteAgentWorkContextStore(path)
        try:
            await _stage(store, "staged", "note")
        finally:
            await store.close()
        with pytest.raises(ValueError, match="schema_mode=validate"):
            SQLiteAgentWorkContextStore(path, read_only=True)
        store = SQLiteAgentWorkContextStore(path, schema_mode=SchemaMode.VALIDATE, read_only=True)
        try:
            assert len(await store.read_recall_deliveries_with_entry("note")) == 1
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                await store.erase_recall_deliveries_with_entry("note")
        finally:
            await store.close()

    asyncio.run(scenario())


def test_a_postgres_store_opened_for_reading_refuses_every_mutation(postgres_test_dsn) -> None:
    from psycopg.errors import ReadOnlySqlTransaction

    from cayu.storage import PostgresAgentWorkContextStore

    clock = _ManualClock(_NOW)

    def opened(mode: SchemaMode, **more: Any) -> Any:
        return PostgresAgentWorkContextStore(
            postgres_test_dsn, schema_mode=mode, clock=clock, **more
        )

    async def scenario() -> None:
        knowledge = InMemoryKnowledgeStore()
        await _create_delivery_knowledge(knowledge, "note")
        store = opened(SchemaMode.CREATE)
        reader = opened(SchemaMode.VALIDATE, read_only=True)
        read_only: set[str] = set()

        async def refused(name: str, *args: Any, **kwargs: Any) -> Any:
            """Refused where it is opened for reading, and done where it isn't."""

            with pytest.raises(ReadOnlySqlTransaction):
                await getattr(reader, name)(*args, **kwargs)
            read_only.add(name)
            return await getattr(store, name)(*args, **kwargs)

        try:
            await store.ensure_schema()
            work = context(revision=1, operation_id="c", task_id="task:a")
            await refused("publish_work_context", work, expected_revision=None)
            delivery = await recall_delivery(
                work, delivery_id="d", operation_id="s", entry_ids=("note",)
            )
            await refused("stage_recall_delivery", delivery)
            claimed = await refused(
                "claim_recall_delivery",
                delivery.key(),
                claim_id="1",
                worker_id="w",
                lease_seconds=300,
            )
            claimed = await refused("renew_recall_delivery", claimed.claim, lease_seconds=300)
            await refused(
                "release_recall_delivery",
                claimed.claim,
                release_id="r",
                reason="later",
                released_at=_NOW,
            )
            claimed = await _claim(store, delivery, "2")
            await refused(
                "acknowledge_recall_delivery",
                claimed.claim,
                acknowledgement_id="a",
                evidence_kind=AgentRecallDeliveryEvidenceKind.APPLICATION_HANDOFF,
                evidence_ref="handoff",
                acknowledged_at=_NOW,
            )
            loaded = context(revision=1, operation_id="b", task_id="task:b")
            await store.publish_work_context(loaded, expected_revision=None)
            await refused(
                "advance_recall_checkpoint",
                checkpoint(loaded, revision=1, operation_id="b"),
                expected_revision=None,
            )
            assert len(await reader.read_recall_deliveries_with_entry("note")) == 1
            await refused("erase_recall_deliveries_with_entry", "note")

            subscription, recall = await _subscription(store, knowledge, clock)
            await refused("publish_recall_subscription", subscription, expected_revision=None)
            due = await refused(
                "claim_due_recall_subscription",
                subscription.checkpoint_key(),
                claim_id="1",
                runner_id="r",
                lease_seconds=300,
            )
            due = await refused("renew_recall_subscription", due.claim, lease_seconds=300)
            await refused(
                "release_recall_subscription",
                due.claim,
                release_id="r",
                reason="later",
                released_at=_NOW,
            )
            due = await store.claim_due_recall_subscription(
                subscription.checkpoint_key(), claim_id="2", runner_id="r", lease_seconds=300
            )
            await refused(
                "commit_recall_subscription_evaluation",
                due.claim,
                await recall("woken"),
                evaluation_id="e",
                delivery_id="woken",
                staged_by="r",
                evaluated_at=_NOW,
            )
            key = {"runner_id": "r", "lease_seconds": 300}
            woken = await refused(
                "claim_recall_subscription_wake",
                subscription.checkpoint_key(),
                claim_id="w1",
                **key,
            )
            woken = await refused("renew_recall_subscription_wake", woken.claim, lease_seconds=300)
            await refused(
                "release_recall_subscription_wake",
                woken.claim,
                release_id="wr",
                reason="later",
                released_at=_NOW,
            )
            woken = await store.claim_recall_subscription_wake(
                subscription.checkpoint_key(), claim_id="w2", **key
            )
            await refused(
                "acknowledge_recall_subscription_wake",
                woken.claim,
                acknowledgement_id="wa",
                acknowledged_at=_NOW,
            )
        finally:
            await store.close()
            await reader.close()
        mutations = {
            name
            for name, method in vars(PostgresAgentWorkContextStore).items()
            if not name.startswith("_") and "_mutation_cursor" in inspect.getsource(method)
        }
        assert read_only == mutations

    asyncio.run(scenario())
