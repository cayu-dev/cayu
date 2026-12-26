"""Every ledger gives the same totals and lists for a budget key."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from tests.core._execution_unit_fixtures import model_attempt_identity

from cayu.budgets import (
    BudgetLedger,
    BudgetLimit,
    BudgetReservationCursor,
    BudgetWindow,
    InMemoryBudgetLedger,
    default_price_book,
)
from cayu.storage._sqlite_records import format_datetime
from cayu.storage.budget_ledger import SQLiteBudgetLedger
from cayu.storage.budget_postgres import PostgresBudgetLedger
from cayu.storage.migrations import SchemaMode, SchemaTooOld, SchemaUninitialized

BACKENDS = ("memory", "sqlite", "postgres")
HOUR = BudgetWindow.rolling(seconds=3600)
TINY = Decimal("0.0000000000000000000000000000000001")


@pytest.fixture(params=BACKENDS)
def open_ledger(request, tmp_path):
    dsn = request.getfixturevalue("postgres_dsn") if request.param == "postgres" else None

    @asynccontextmanager
    async def open_one() -> AsyncIterator[BudgetLedger]:
        if request.param == "memory":
            yield InMemoryBudgetLedger()
            return
        ledger = (
            SQLiteBudgetLedger(tmp_path / "ledger.sqlite")
            if request.param == "sqlite"
            else PostgresBudgetLedger(dsn, schema_mode=SchemaMode.CREATE)
        )
        try:
            yield ledger
        finally:
            await ledger.close()

    return open_one


def _limit(key: str | None, **changes) -> BudgetLimit:
    values = {
        "scope": "app" if key is None else "causal",
        "key": key,
        "max_estimated_cost": Decimal("100"),
        "pricing": default_price_book(),
    }
    return BudgetLimit(**(values | changes))


async def _reserve(ledger, limit, amount, *, agent="worker", dispatch=False, id=None) -> str:
    result = await ledger.reserve(
        reservation_id=id,
        limit=limit,
        session_id="session",
        agent_name=agent,
        provider_name="provider",
        model="model",
        model_attempt_identity=model_attempt_identity(),
        requested_amount=Decimal(amount),
    )
    assert result.accepted and result.record is not None
    if dispatch:
        await ledger.mark_dispatched(
            reservation_ids=(result.record.reservation_id,),
            dispatch_id=f"dispatch-{result.record.reservation_id}",
        )
    return result.record.reservation_id


async def _age(ledger, reservation_id: str) -> None:
    """Move a reservation's last change two hours back, past the lease and ``HOUR``."""

    record = await ledger.load_reservation(reservation_id)
    past = record.updated_at - timedelta(hours=2)
    if isinstance(ledger, InMemoryBudgetLedger):
        ledger._records[reservation_id] = record.model_copy(update={"updated_at": past})
        return
    update = "UPDATE cayu_budget_reservations SET updated_at = {0} WHERE reservation_id = {0}"
    if isinstance(ledger, SQLiteBudgetLedger):
        ledger._connection.execute(update.format("?"), (format_datetime(past), reservation_id))
        ledger._connection.commit()
        return
    async with ledger._pool.connection() as connection:
        await connection.execute(update.format("%s"), (past, reservation_id))


async def _apply(ledger, limit: BudgetLimit, step: str, amount: str) -> str:
    dispatched = step in ("dispatched", "dispatched_lost", "completed", "conservative", "aged_out")
    reservation_id = await _reserve(ledger, limit, "2", dispatch=dispatched)
    if step in ("completed", "aged_out"):
        await ledger.reconcile(reservation_id=reservation_id, actual_amount=Decimal(amount))
    elif step == "conservative":
        await ledger.reconcile(
            reservation_id=reservation_id,
            actual_amount=Decimal(amount),
            settlement_kind="conservative",
            reason="provider outcome unknown",
        )
    elif step == "released":
        await ledger.release(reservation_id=reservation_id, reason="not sent")
    if step in ("expired", "dispatched_lost", "aged_out"):
        await _age(ledger, reservation_id)
    return reservation_id


# step, what it settled at; then status, settlement kind, counted amount and expired as listed,
# and the settled, reserved and expired amounts it adds to the limit's total.
CASES = [
    ("active", "0", "active", None, "2", False, ("0", "2", "0")),
    ("dispatched", "0", "active", None, "2", False, ("0", "2", "0")),
    ("dispatched_lost", "0", "active", None, "2", False, ("0", "2", "0")),
    ("expired", "0", "active", None, "0", True, ("0", "0", "2")),
    ("released", "0", "released", "released", "0", False, ("0", "0", "0")),
    ("completed", "0.5", "reconciled", "completed", "0.5", False, ("0.5", "0", "0")),
    ("completed", "3", "reconciled", "completed", "3", False, ("3", "0", "0")),
    ("completed", "0", "reconciled", "completed", "0", False, ("0", "0", "0")),
    ("conservative", "2", "reconciled", "conservative", "2", False, ("2", "0", "0")),
    ("aged_out", "1", "reconciled", "completed", "0", False, ("0", "0", "0")),
]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("step", "amount", "status", "kind", "counted", "expired", "total"),
    CASES,
    ids=[f"{case[0]}-{case[1]}" for case in CASES],
)
async def test_each_reservation_state_reads_the_same(
    open_ledger, step, amount, status, kind, counted, expired, total
):
    async with open_ledger() as ledger:
        limit = _limit(uuid4().hex, window=HOUR)
        reservation_id = await _apply(ledger, limit, step, amount)
        before = await ledger.load_reservation(reservation_id)
        await asyncio.sleep(0.001)  # A rolling window ends just before the read's instant.

        [line] = (await ledger.total_reservations(scope="causal", key=limit.key)).limits
        page = await ledger.list_reservations(scope="causal", key=limit.key)

        assert line.budget_limit_id == before.budget_limit_id
        assert (line.window, line.currency) == (HOUR, "USD")
        assert (line.settled, line.reserved, line.expired) == tuple(map(Decimal, total))
        [entry] = page.entries
        assert page.next_cursor is None
        assert entry.record == before
        assert (entry.record.status, entry.settlement_kind) == (status, kind)
        assert (entry.counted, entry.expired) == (Decimal(counted), expired)
        # Neither read reaped or settled anything.
        assert await ledger.load_reservation(reservation_id) == before


@pytest.mark.anyio
async def test_total_agrees_with_the_list_and_with_what_admission_still_allows(open_ledger):
    async with open_ledger() as ledger:
        limit = _limit(uuid4().hex, window=HOUR)
        for step, amount, *_ in CASES:
            if step != "expired":  # An admission releases expired holds, so add that one last.
                await _apply(ledger, limit, step, amount)
        await _apply(ledger, limit, "expired", "0")
        await asyncio.sleep(0.001)
        [line] = (await ledger.total_reservations(scope="causal", key=limit.key)).limits
        assert (line.settled, line.reserved, line.expired) == (Decimal("5.5"), 6, 2)
        entries = (await ledger.list_reservations(scope="causal", key=limit.key)).entries
        assert sum(entry.counted for entry in entries) == line.counted == Decimal("11.5")

        left = limit.max_estimated_cost - line.counted
        request = {
            "limit": limit,
            "session_id": "session",
            "agent_name": "worker",
            "provider_name": "provider",
            "model": "model",
        }
        refused = await ledger.reserve(
            **request,
            model_attempt_identity=model_attempt_identity(),
            requested_amount=left + Decimal("0.000001"),
        )
        assert not refused.accepted
        accepted = await ledger.reserve(
            **request, model_attempt_identity=model_attempt_identity(), requested_amount=left
        )
        assert accepted.accepted and accepted.actual == limit.max_estimated_cost
        [after] = (await ledger.total_reservations(scope="causal", key=limit.key)).limits
        assert (after.counted, after.expired) == (limit.max_estimated_cost, 0)


@pytest.mark.anyio
async def test_limits_currencies_and_windows_stay_apart_and_sums_are_exact(open_ledger):
    async with open_ledger() as ledger:
        key = uuid4().hex
        usd, eur = _limit(key), _limit(key, currency="EUR")
        daily = _limit(key, window=BudgetWindow.calendar(period="day", timezone="UTC"))
        for amount in (Decimal("11.1"), TINY, TINY):
            await _reserve(ledger, usd, amount)
        settled = await _reserve(ledger, usd, "1", dispatch=True)
        await ledger.reconcile(reservation_id=settled, actual_amount=TINY * 3)
        await _reserve(ledger, eur, "7")
        await _reserve(ledger, daily, "5")
        other = await _reserve(ledger, _limit(uuid4().hex), "9")

        total = await ledger.total_reservations(scope="causal", key=key)
        assert (total.scope, total.key) == ("causal", key)
        ids = [line.budget_limit_id for line in total.limits]
        assert ids == sorted(ids) and len(set(ids)) == 3
        found = {(line.currency, line.window.kind): line for line in total.limits}
        exact = found["USD", "all_time"]
        assert exact.reserved == Decimal("11.1000000000000000000000000000000002")
        assert exact.settled == TINY * 3
        assert exact.counted == Decimal("11.1000000000000000000000000000000005")
        assert found["EUR", "all_time"].counted == 7
        assert found["USD", "calendar"].counted == 5
        listed = (await ledger.list_reservations(scope="causal", key=key)).entries
        assert len(listed) == 6
        assert other not in {entry.record.reservation_id for entry in listed}


@pytest.mark.anyio
async def test_nothing_recorded_is_empty_and_impossible_reads_are_refused(open_ledger):
    async with open_ledger() as ledger:
        key = uuid4().hex
        total = await ledger.total_reservations(scope="causal", key=key)
        assert (total.scope, total.key, total.limits) == ("causal", key, ())
        page = await ledger.list_reservations(scope="causal", key=key)
        assert (page.entries, page.next_cursor) == ((), None)
        for scope, bad_key in (("causal", None), ("agent", " "), ("app", key), ("tenant", key)):
            with pytest.raises(ValueError):
                await ledger.total_reservations(scope=scope, key=bad_key)
            with pytest.raises(ValueError):
                await ledger.list_reservations(scope=scope, key=bad_key)
        for bad in ({"status": "settled"}, {"limit": 0}, {"limit": 1001}, {"agent_name": ""}):
            with pytest.raises(ValueError):
                await ledger.list_reservations(scope="causal", key=key, **bad)
        with pytest.raises(TypeError):
            await ledger.list_reservations(scope="causal", key=key, after="cursor")


@pytest.mark.anyio
async def test_a_scope_without_a_key_reads_only_its_own_reservations(open_ledger):
    async with open_ledger() as ledger:
        mine = await _reserve(ledger, _limit(None), "4")
        await _reserve(ledger, _limit(uuid4().hex), "4")
        page = await ledger.list_reservations(scope="app", key=None)
        assert [entry.record.reservation_id for entry in page.entries] == [mine]
        [line] = (await ledger.total_reservations(scope="app", key=None)).limits
        assert line.reserved == 4
        await ledger.release(reservation_id=mine, reason="done")


@pytest.mark.anyio
async def test_list_filters_by_agent_and_status(open_ledger):
    async with open_ledger() as ledger:
        limit = _limit(uuid4().hex)
        held = await _reserve(ledger, limit, "1")
        checker = await _reserve(ledger, limit, "1", agent="checker")
        released = await _reserve(ledger, limit, "1", agent="checker")
        await ledger.release(reservation_id=released, reason="not sent")

        async def ids(**filters):
            page = await ledger.list_reservations(scope="causal", key=limit.key, **filters)
            return [entry.record.reservation_id for entry in page.entries]

        assert await ids() == [held, checker, released]
        assert await ids(agent_name="checker") == [checker, released]
        assert await ids(status="active") == [held, checker]
        assert await ids(agent_name="checker", status="released") == [released]
        assert await ids(status="reconciled") == []


@pytest.mark.anyio
async def test_a_walk_neither_skips_nor_repeats_while_the_key_changes(open_ledger):
    async with open_ledger() as ledger:
        key = uuid4().hex
        limits = (_limit(key), _limit(key, currency="EUR"))
        # Mixed case: every ledger orders equal times by the bytes of the id.
        existing = [
            await _reserve(ledger, limits[number % 2], "1", id=f"{'aB'[number % 2]}{number}-{key}")
            for number in range(7)
        ]
        seen: list[str] = []
        added: list[str] = []
        after: BudgetReservationCursor | None = None
        while True:
            page = await ledger.list_reservations(scope="causal", key=key, after=after, limit=2)
            seen.extend(entry.record.reservation_id for entry in page.entries)
            after = page.next_cursor
            if after is None:
                break
            if len(added) < 3:
                added.append(await _reserve(ledger, limits[0], "1"))
                # One already returned and one still to come both settle.
                await ledger.release(reservation_id=existing[len(added) - 1], reason="done")
                await ledger.reconcile(
                    reservation_id=existing[-len(added)], actual_amount=Decimal("1")
                )
        assert seen == [*existing, *added]


@pytest.mark.anyio
async def test_equal_times_are_paged_by_id(open_ledger):
    async with open_ledger() as ledger:
        limit = _limit(uuid4().hex)
        ids = [f"{name}-{limit.key}" for name in ("b", "B", "a", "_", "\u00e9")]
        for reservation_id in ids:
            await _reserve(ledger, limit, "1", id=reservation_id)
        instant = (await ledger.load_reservation(ids[0])).created_at
        if isinstance(ledger, InMemoryBudgetLedger):
            for reservation_id in ids:
                record = ledger._records[reservation_id]
                ledger._records[reservation_id] = record.model_copy(update={"created_at": instant})
        elif isinstance(ledger, SQLiteBudgetLedger):
            ledger._connection.execute(
                "UPDATE cayu_budget_reservations SET created_at = ?", (format_datetime(instant),)
            )
            ledger._connection.commit()
        else:
            async with ledger._pool.connection() as connection:
                await connection.execute(
                    "UPDATE cayu_budget_reservations SET created_at = %s WHERE budget_key = %s",
                    (instant, limit.key),
                )
        seen, after = [], None
        for _ in ids:
            page = await ledger.list_reservations(
                scope="causal", key=limit.key, after=after, limit=1
            )
            seen.extend(entry.record.reservation_id for entry in page.entries)
            after = page.next_cursor
        assert after is None
        assert seen == sorted(ids)


@pytest.mark.anyio
async def test_a_ledger_without_the_reads_says_so():
    class CustomLedger(BudgetLedger):
        pass

    CustomLedger.__abstractmethods__ = frozenset()
    ledger = CustomLedger()
    with pytest.raises(NotImplementedError, match="does not total reservations by key"):
        await ledger.total_reservations(scope="causal", key="key")
    with pytest.raises(NotImplementedError, match="does not list reservations by key"):
        await ledger.list_reservations(scope="causal", key="key")


def _reader(path) -> SQLiteBudgetLedger:
    return SQLiteBudgetLedger(path, schema_mode=SchemaMode.VALIDATE, read_only=True)


@pytest.mark.anyio
async def test_sqlite_reader_follows_a_file_from_before_its_tables_exist(tmp_path):
    path = tmp_path / "application.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        _reader(path)
    assert not path.exists()
    with pytest.raises(ValueError, match="schema_mode=validate"):
        SQLiteBudgetLedger(path, read_only=True)

    path.touch()
    reader = _reader(path)
    try:
        assert (await reader.total_reservations(scope="causal", key="key")).limits == ()
        assert (await reader.list_reservations(scope="causal", key="key")).entries == ()
        assert await reader.load_reservation("missing") is None
        assert await reader.load_settlement("missing") is None
        assert await reader.list_pending_settlements() == []
        assert path.read_bytes() == b""

        writer = SQLiteBudgetLedger(path)
        try:
            held = await _reserve(writer, _limit("key"), "2")
            [line] = (await reader.total_reservations(scope="causal", key="key")).limits
            assert line.reserved == 2
            # A write in progress neither blocks a read nor shows in it.
            writer._connection.execute("BEGIN IMMEDIATE")
            writer._connection.execute("UPDATE cayu_budget_reservations SET status = 'released'")
            [entry] = (await reader.list_reservations(scope="causal", key="key")).entries
            assert entry.record.status == "active"
            writer._connection.rollback()
            with pytest.raises(sqlite3.OperationalError):
                await reader.release(reservation_id=held, reason="a reader can't")
            assert (await writer.load_reservation(held)).status == "active"
        finally:
            await writer.close()
    finally:
        await reader.close()


LEDGER_READS = (
    lambda ledger: ledger.total_reservations(scope="causal", key="key"),
    lambda ledger: ledger.list_reservations(scope="causal", key="key"),
    lambda ledger: ledger.load_reservation("missing"),
    lambda ledger: ledger.load_settlement("missing"),
    lambda ledger: ledger.list_pending_settlements(),
)


def _change(path, *statements: str) -> None:
    connection = sqlite3.connect(path)
    for statement in statements:
        connection.execute(statement)
    connection.commit()
    connection.close()


@pytest.mark.anyio
@pytest.mark.parametrize("ledger_table", ["current", "legacy", "settlements"])
async def test_sqlite_reader_never_reads_unrecorded_ledger_tables_as_empty(tmp_path, ledger_table):
    path = tmp_path / "ledger.sqlite"
    path.touch()
    reader = _reader(path)  # Opened while the file was still empty.
    try:
        if ledger_table == "current":
            writer = SQLiteBudgetLedger(path)
            await _reserve(writer, _limit("key"), "2")
            await writer.close()
            _change(path, "DELETE FROM cayu_schema_migrations")
        elif ledger_table == "legacy":
            _change(path, "CREATE TABLE budget_reservations (reservation_id TEXT PRIMARY KEY)")
        else:
            _change(path, "CREATE TABLE cayu_budget_settlements (settlement_id TEXT PRIMARY KEY)")
        for read in LEDGER_READS:
            with pytest.raises(SchemaUninitialized, match="run `cayu storage migrate`"):
                await read(reader)
        with pytest.raises(SchemaUninitialized, match="cayu_schema_migrations rows"):
            _reader(path)
    finally:
        await reader.close()


@pytest.mark.anyio
async def test_sqlite_reader_through_a_writer_that_creates_tables_step_by_step(tmp_path):
    path = tmp_path / "application.sqlite"
    # Other tables, Cayu's included, and an empty revision record prove no reservation.
    _change(
        path,
        "CREATE TABLE cayu_sessions (id TEXT PRIMARY KEY)",
        "CREATE TABLE orders (id TEXT PRIMARY KEY)",
        "CREATE TABLE cayu_schema_migrations (revision INTEGER, compatible_from INTEGER)",
    )
    reader = _reader(path)
    try:
        total, page, *others = [await read(reader) for read in LEDGER_READS]
        assert (total.limits, page.entries, others) == ((), (), [None, None, []])
        # A migrating writer commits one revision at a time.
        _change(path, "INSERT INTO cayu_schema_migrations VALUES (5, 1)")
        for read in LEDGER_READS:
            with pytest.raises(SchemaTooOld):
                await read(reader)
    finally:
        await reader.close()


@pytest.mark.anyio
async def test_reads_judge_time_when_the_snapshot_is_taken(open_ledger, monkeypatch):
    """A settlement leaves the window, and a hold arrives, while the read scans."""

    class Clock:
        value = datetime.now(UTC)

        def __call__(self) -> datetime:
            return self.value

    async with open_ledger() as opened:
        if isinstance(opened, InMemoryBudgetLedger):
            pytest.skip("The in-memory ledger reads under its lock, with no scan to interleave.")
        clock = Clock()
        opened._clock = clock
        opened._clock_is_injected = True
        limit = _limit(uuid4().hex, window=HOUR)
        settled = await _reserve(opened, limit, "5", dispatch=True)
        await opened.reconcile(reservation_id=settled, actual_amount=Decimal("5"))
        clock.value += timedelta(minutes=1)
        interleaved: list[str] = []

        def scans(query: object) -> bool:
            return type(query) is str and (
                "SELECT DISTINCT budget_limit_id" in query or "ORDER BY created_at" in query
            )

        if isinstance(opened, SQLiteBudgetLedger):

            async def add_hold() -> None:
                writer = SQLiteBudgetLedger(opened.path)
                interleaved.append(await _reserve(writer, limit, "5"))
                await writer.close()

            def before_statement(query: str) -> None:
                if scans(query):
                    asyncio.run(add_hold())  # The read runs in a worker thread.
                    clock.value += timedelta(hours=2)

            opened._connection.set_trace_callback(before_statement)
        else:
            import psycopg

            execute = psycopg.AsyncCursor.execute

            async def before_execute(self, query, params=None, **options):
                if scans(query):
                    interleaved.append(await _reserve(opened, limit, "5"))
                    clock.value += timedelta(hours=2)
                return await execute(self, query, params, **options)

            monkeypatch.setattr(psycopg.AsyncCursor, "execute", before_execute)

        [line] = (await opened.total_reservations(scope="causal", key=limit.key)).limits
        assert (line.settled, line.reserved) == (5, 0)
        assert len(interleaved) == 1
        clock.value -= timedelta(hours=2)
        page = await opened.list_reservations(scope="causal", key=limit.key)
        assert len(interleaved) == 2
        counted = {entry.record.reservation_id: entry.counted for entry in page.entries}
        assert counted == {settled: 5, interleaved[0]: 5}


@pytest.mark.anyio
async def test_sqlite_reader_refuses_an_older_schema(tmp_path):
    path = tmp_path / "old.sqlite"
    await SQLiteBudgetLedger(path).close()
    connection = sqlite3.connect(path)
    connection.execute("DELETE FROM cayu_schema_migrations WHERE revision > 100")
    connection.commit()
    connection.close()
    with pytest.raises(SchemaTooOld):
        _reader(path)


@pytest.mark.anyio
async def test_a_reservation_without_a_limit_identity_is_never_left_out(tmp_path):
    ledger = SQLiteBudgetLedger(tmp_path / "ledger.sqlite")
    try:
        await _reserve(ledger, _limit("key"), "2")
        ledger._connection.execute("UPDATE cayu_budget_reservations SET budget_limit_id = NULL")
        ledger._connection.commit()
        with pytest.raises(RuntimeError, match="pre-identity"):
            await ledger.total_reservations(scope="causal", key="key")
        with pytest.raises(RuntimeError, match="predates"):
            await ledger.list_reservations(scope="causal", key="key")
    finally:
        await ledger.close()


@pytest.mark.anyio
async def test_sqlite_reads_use_the_key_and_limit_indexes(tmp_path):
    ledger = SQLiteBudgetLedger(tmp_path / "ledger.sqlite")
    try:
        await _reserve(ledger, _limit("key"), "2")
        statements: list[str] = []
        ledger._connection.set_trace_callback(statements.append)
        await ledger.total_reservations(scope="causal", key="key")
        await ledger.list_reservations(scope="causal", key="key", agent_name="worker")
        ledger._connection.set_trace_callback(None)
        plans = [
            " ".join(row[3] for row in ledger._connection.execute(f"EXPLAIN QUERY PLAN {query}"))
            for query in statements
            if "FROM cayu_budget_reservations" in query
            and not query.startswith("SELECT 1 FROM")  # Pins the snapshot by reading one row.
        ]
        assert len(plans) == 3
        assert not any("SCAN cayu_budget" in plan for plan in plans)
        assert "idx_cayu_budget_reservations_scope (scope=? AND budget_key=?)" in plans[0]
        assert "idx_cayu_budget_reservations_limit (budget_limit_id=?" in plans[1]
        assert "idx_cayu_budget_reservations_scope (scope=? AND budget_key=?)" in plans[2]
    finally:
        await ledger.close()
