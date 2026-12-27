"""``SessionStore.load_last_numbered_session`` on every store."""

from __future__ import annotations

import asyncio

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)

from cayu.messages import Message
from cayu.sessions import RunRequest, run_once_attempt_id
from cayu.sessions._access_rules import _SessionAccessBounds
from cayu.sessions._numbered_ids import NUMBER_PATTERN, numbered_session_id, session_number
from cayu.sessions._run_attempt_ids import NUMBER_PATTERN as ATTEMPT_PATTERN
from cayu.sessions.access import (
    SessionAccessDenied,
    SessionAccessRule,
    SessionAccessScope,
    SessionAccessSelector,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.storage._postgres_page_reads import (
    LAST_NUMBERED_SESSION_ID,
    LAST_RETIRED_SESSION_ID,
    LAST_RUN_ONCE_ATTEMPT,
)
from cayu.storage.migrations import SchemaMode
from cayu.storage.postgres import PostgresSessionStore

__all__ = ["conformance_postgres_dsn", "session_store_case"]

PREFIX = "job-0a9-"
NUMBERS = [1, 2, 9, 10, 99, 100, 1200]
OURS = [numbered_session_id(PREFIX, number) for number in NUMBERS]
# Other IDs, also ones that some collation puts between ours. The bare numbers are the ones
# whose greatest depends on the collation: 10 as a number, 9 as text.
OTHERS = [
    "job-0a9",
    PREFIX,
    f"{PREFIX}n",
    f"{PREFIX}o",
    *(f"{PREFIX}n{bare}" for bare in ("5", "9", "10", "29", "999", "2010", "3100x", "n19")),
    f"{PREFIX}N15",
    f"{PREFIX}ñ15",
    f"{PREFIX.upper()}n15",
    PREFIX.replace("-", "_") + "n15",
    f"{PREFIX.replace('-', '')}n15",
    f"{PREFIX}-n15",
    "job-n9",
    "job-n10",
    "zzz",
]


async def _create(store, session_id: str, **labels: str) -> None:
    await store.create(
        RunRequest(
            agent_name="writer",
            session_id=session_id,
            messages=[Message.text("user", "go")],
            labels=labels,
        ),
        identity=SessionIdentity(provider_name="test", model="test"),
    )


async def _check(store) -> None:
    async def last(before: int | None = None, prefix: str = PREFIX) -> str | None:
        session = await store.load_last_numbered_session(prefix, before=before)
        return None if session is None else session.id

    for session_id in OTHERS:
        await _create(store, session_id)
    assert await last() is None and await last(10) is None and await last(prefix="job-") is None
    for session_id in (*OURS[1::2], *OURS[::2]):
        await _create(store, session_id)
    assert await last() == OURS[-1]
    assert [await last(before) for before in NUMBERS] == [None, *OURS[:-1]]
    assert await last(11) == numbered_session_id(PREFIX, 10)
    # Another prefix has numbers of its own.
    assert await last(prefix="job-") is None
    await store.delete_session(OURS[-1])
    await store.delete_session(OURS[1])
    assert await last() == OURS[-2] and await last(9) == OURS[0]
    # Deleted sessions count by the receipts they left, apart from the ones still there.
    assert await store.last_retired_session_number(PREFIX) is None
    retired = [*OTHERS, *OURS[2:5]]
    receipt = {"plan_id": "0" * 64}
    for session_id in retired:
        await store.delete_session(session_id, closure_receipt=receipt)
    assert await store.last_retired_session_number(PREFIX) == NUMBERS[4]
    assert await store.last_retired_session_number("job-") is None
    assert await last() == OURS[-2]


async def _check_attempts(store) -> None:
    """``last_run_once_attempt``: its numbers have no count of digits in front."""

    work = "Jöb 7-a_%"
    others = [
        f"{work}~attempt-{suffix}" for suffix in ("", "1", "04", "98x", "a", "9~attempt-99", "9 7")
    ]
    others += [f"{work}0", f"{work.upper()}~attempt-97", f"{work}-attempt-96", f"{work}attempt95"]
    for session_id in others:
        await _create(store, session_id)
    assert await store.last_run_once_attempt(work) is None
    assert await store.last_run_once_attempt(work[:-1]) is None
    for number in (1, 2, 100, 9, 10):
        await _create(store, run_once_attempt_id(work, number))
    receipt = {"plan_id": "0" * 64}
    assert await store.last_run_once_attempt(work) == (100, False)
    await store.delete_session(run_once_attempt_id(work, 100))
    assert await store.last_run_once_attempt(work) == (10, False)
    await store.delete_session(run_once_attempt_id(work, 10), closure_receipt=receipt)
    assert await store.last_run_once_attempt(work) == (10, True)
    # What is stored below a deleted one doesn't count, nor does the work itself.
    await store.delete_session(work, closure_receipt=receipt)
    assert await store.last_run_once_attempt(work) == (10, True)
    assert await store.last_run_once_attempt(f"{work}~attempt-9") == (99, False)


def test_the_ids_sort_as_their_numbers_and_nothing_else_has_one() -> None:
    assert sorted(OURS) == OURS and [session_number(PREFIX, each) for each in OURS] == NUMBERS
    assert [session_number(PREFIX, other) for other in OTHERS] == [None] * len(OTHERS)
    assert session_number(PREFIX, f"{PREFIX}n1\uff19") is None
    assert session_number(PREFIX, f"{OURS[0]}\n") is None


@pytest.mark.parametrize("prefix", ["", "job", "job_", "jób-", "job n-", "job-%", 7])
def test_a_prefix_whose_order_depends_on_the_collation_is_refused(prefix) -> None:
    async def scenario() -> None:
        with pytest.raises(ValueError, match="prefix must be"):
            await InMemorySessionStore().load_last_numbered_session(prefix)
        with pytest.raises(ValueError, match="prefix must be"):
            await InMemorySessionStore().last_retired_session_number(prefix)

    asyncio.run(scenario())


@pytest.mark.parametrize("before", [0, -1, 10**9, True, "2"])
def test_a_bound_that_is_no_number_is_refused(before) -> None:
    async def scenario() -> None:
        with pytest.raises(ValueError, match="from 1 to 999999999"):
            await InMemorySessionStore().load_last_numbered_session(PREFIX, before=before)

    asyncio.run(scenario())


@pytest.mark.store_semantics
def test_the_last_number_is_found_on_every_store(session_store_case) -> None:
    async def scenario() -> None:
        store = await _open_store(session_store_case)
        try:
            await _check(store)
            await _check_attempts(store)
        finally:
            await _close_store(store)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "locale",
    [
        "LOCALE_PROVIDER libc LOCALE 'en_US.utf8'",
        "LOCALE_PROVIDER icu ICU_LOCALE 'en-US' LOCALE 'en_US.utf8'",
        # Compares runs of digits as numbers.
        "LOCALE_PROVIDER icu ICU_LOCALE 'en-u-kn-true' LOCALE 'en_US.utf8'",
    ],
    ids=["en_US", "icu", "icu_numeric"],
)
def test_the_primary_key_serves_the_read_under_a_language_collation(postgres_dsn, locale) -> None:
    name = "cayu_test_numbered_ids"
    dsn = make_conninfo(postgres_dsn, dbname=name)
    drop = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))

    async def scenario() -> None:
        store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        try:
            await _check(store)
            await _check_attempts(store)
        finally:
            await store.close()

    with psycopg.connect(postgres_dsn, autocommit=True) as server:
        server.execute(drop)
        create = sql.SQL("CREATE DATABASE {} TEMPLATE template0 ENCODING 'UTF8' ")
        try:
            server.execute(create.format(sql.Identifier(name)) + sql.SQL(locale))
        except (psycopg.errors.FeatureNotSupported, psycopg.errors.WrongObjectType) as error:
            # Built without ICU, or without this locale.
            pytest.skip(f"The server lacks this locale: {error}")
        try:
            asyncio.run(scenario())
            with psycopg.connect(dsn) as connection:
                # The tables are too small for the planner to prefer the index by itself.
                connection.execute("SET enable_seqscan = off")
                connection.execute("SET enable_bitmapscan = off")
                values = {
                    "prefix": PREFIX,
                    "after": f"{PREFIX}n",
                    "before": f"{PREFIX}o",
                    "pattern": NUMBER_PATTERN,
                }
                for query, key in (
                    (LAST_NUMBERED_SESSION_ID, "cayu_sessions_pkey"),
                    (LAST_RETIRED_SESSION_ID, "cayu_session_closure_receipts_pkey"),
                ):
                    rows = connection.execute("EXPLAIN " + query, values)
                    plan = "\n".join(row[0] for row in rows)
                    assert f"Backward using {key}" in plan and "Sort" not in plan, plan
                values = {"first": "work", "after": "work~attempt-", "before": "work~attempt-a"}
                rows = connection.execute(
                    "EXPLAIN " + LAST_RUN_ONCE_ATTEMPT, {**values, "pattern": ATTEMPT_PATTERN}
                )
                plan = "\n".join(row[0] for row in rows)
                assert plan.count("Index Cond") == 4 and "Seq Scan" not in plan, plan
        finally:
            server.execute(drop)


@pytest.mark.store_semantics
def test_a_last_session_the_caller_may_not_read_is_refused(session_store_case, monkeypatch) -> None:
    scope = SessionAccessScope(
        read=(SessionAccessRule((SessionAccessSelector("person", values=("ben",)),)),)
    )

    async def bounds(kind="sessions"):
        return _SessionAccessBounds(scope, scope)

    async def scenario() -> None:
        store = await _open_store(session_store_case)
        try:
            await _create(store, OURS[0], person="ben")
            with monkeypatch.context() as patch:
                patch.setattr("cayu.resource_access.current_data_bounds", bounds)
                session = await store.load_last_numbered_session(PREFIX)
                assert session is not None and session.id == OURS[0]
            await _create(store, OURS[1], person="ada")
            with monkeypatch.context() as patch:
                patch.setattr("cayu.resource_access.current_data_bounds", bounds)
                # Not the earlier one, as if it were the last.
                with pytest.raises(SessionAccessDenied):
                    await store.load_last_numbered_session(PREFIX)
        finally:
            await _close_store(store)

    asyncio.run(scenario())
