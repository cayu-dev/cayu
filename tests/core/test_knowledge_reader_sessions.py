"""Which sessions were shown an entry: by a lookup, by a recheck of it, or by a merge of it."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest
from tests.core import test_knowledge_agent_checks as rechecks
from tests.core import test_knowledge_agent_maintenance as merges
from tests.core.test_knowledge_lookup_totals import _Backend, _lookup

from cayu.applications import CayuApp
from cayu.events import Event, EventType
from cayu.knowledge._erasure_view import knowledge_erasure_view
from cayu.knowledge.checks import KnowledgeChecks
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.messages import Message
from cayu.notices import InMemoryNoticeStore
from cayu.sessions.knowledge_usage import fold_knowledge_reader_sessions
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest, bind_knowledge_maintenance
from cayu.storage import InMemoryKnowledgeStore
from cayu.storage._knowledge_session_index_schema import (
    KNOWLEDGE_SESSION_INDEX_REVISION,
    MAINTENANCE_SESSIONS_INDEX,
    RECHECK_SESSIONS_INDEX,
)
from cayu.storage._postgres_session_queries import knowledge_reader_sessions_sql
from cayu.storage._sqlite_session_queries import KNOWLEDGE_READER_SESSIONS_SQL
from cayu.storage.migrations import SchemaMode

pytestmark = pytest.mark.store_semantics


class _Database(_Backend):
    """A database for one test: these take indexes away and add thousands of rows."""

    def __init__(self, name: str, tmp_path, request) -> None:
        super().__init__("sqlite", tmp_path, request)
        self.name = name
        if name == "postgres":
            self.dsn = request.getfixturevalue("postgres_test_dsn")


class _Memory:
    name = "memory"

    async def open(self) -> InMemorySessionStore:
        return InMemorySessionStore()


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def backend(request, tmp_path) -> Any:
    return _Memory() if request.param == "memory" else _Backend(request.param, tmp_path, request)


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path) -> _Database:
    return _Database(request.param, tmp_path, request)


def _ref(entry_id: str, revision: int = 1) -> KnowledgeRevisionRef:
    return KnowledgeRevisionRef(entry_id=entry_id, revision=revision)


async def _create(
    store: Any,
    session_id: str,
    *,
    recheck: Any = None,
    merge: tuple[KnowledgeRevisionRef, ...] = (),
    parent: str | None = None,
) -> None:
    request = RunRequest(
        session_id=session_id,
        parent_session_id=parent,
        agent_name="assistant",
        messages=[Message.text("user", "hi")],
        metadata={} if recheck is None else {"knowledge_recheck": recheck},
    )
    if merge:
        sources = [{"entry_id": one.entry_id, "revision": one.revision} for one in merge]
        bind_knowledge_maintenance(request, {"role": "plan", "sources": sources})
    await store.create(request, identity=SessionIdentity(provider_name="scripted", model="m"))


async def _paged(store: Any, entry_id: str, merged_from: Any = ()) -> list[str]:
    found: list[str] = []
    page = [""]
    while page:
        page = await store.knowledge_reader_sessions(
            entry_id,
            merged_from=merged_from,
            limit=1,
            after=found[-1] if found else None,
        )
        assert len(page) <= 1
        found += page
    return found


def test_the_sessions_of_lookups_rechecks_and_merges_are_found(backend) -> None:
    mark = uuid4().hex
    note, other, third, merged = (f"{mark}-{name}" for name in ("note", "other", "third", "merged"))

    async def scenario() -> list[tuple[list[str], list[str]]]:
        store = await backend.open()
        try:
            await _create(store, f"{mark}-Z-lookup")
            await store.append_events(
                f"{mark}-Z-lookup", [_lookup(f"{mark}-Z-lookup", "support", [note])]
            )
            await _create(store, f"{mark}-a-recheck", recheck={"entry_id": note, "revision": 1})
            await _create(store, f"{mark}-b-recheck", recheck={"entry_id": other, "revision": 1})
            await _create(store, f"{mark}-c-merge", merge=(_ref(note), _ref(other, 2)))
            await _create(store, f"{mark}-d-merge", merge=(_ref(other, 3), _ref(third)))
            await _create(store, f"{mark}-e-merge", merge=(_ref(third), _ref(other, 2)))
            await _create(store, f"{mark}-f-plain")
            # What an application may put under the same name is no recheck, and any length
            # of it can be stored.
            await _create(store, f"{mark}-g-text", recheck="note")
            await _create(store, f"{mark}-h-long", recheck={"entry_id": "long" * 3000})
            await _create(store, f"{mark}-i-list", recheck=[note])
            answers = []
            for entry_id, merged_from in (
                (note, ()),
                (other, ()),
                (merged, ()),
                # The merged entry's text was before whoever was asked about all its sources,
                # at the revisions that went into it.
                (merged, ([_ref(note), _ref(other, 2)],)),
                (merged, ([_ref(other, 2)], [_ref(third)])),
                (merged, ([_ref(note), _ref(third)], [])),
                (merged, ([_ref(other, 3)],)),
            ):
                fold = await fold_knowledge_reader_sessions(
                    store, entry_id, merged_from=merged_from, limit=99, after=None
                )
                answers.append((await _paged(store, entry_id, merged_from), fold))
            return answers
        finally:
            if backend.name != "memory":
                await store.close()

    found = asyncio.run(scenario())
    assert all(paged == fold for paged, fold in found)
    assert [[one.removeprefix(f"{mark}-") for one in paged] for paged, _ in found] == [
        ["Z-lookup", "a-recheck", "c-merge"],
        ["b-recheck", "c-merge", "d-merge", "e-merge"],
        [],
        ["c-merge"],
        ["c-merge", "d-merge", "e-merge"],
        [],
        ["d-merge"],
    ]


def _shown(session_id: str, **payload: Any) -> Event:
    return Event(type=EventType.KNOWLEDGE_LOOKUP, session_id=session_id, payload=payload)


def test_what_a_lookup_showed_counts_and_not_what_it_held_back(backend) -> None:
    mark = uuid4().hex
    here, elsewhere = "a" * 32, "b" * 32
    lookups = {
        # A read or a listing returns nothing to a search, and may name no namespace.
        "read": {"entry_ids": [], "shown_ids": [mark], "store_id": here},
        "held-back": {"namespace": "support", "entry_ids": [mark], "shown_ids": []},
        "older": {"namespace": "support", "entry_ids": ["else", mark]},
        "other-store": {"entry_ids": [], "shown_ids": [mark], "store_id": elsewhere},
        "no-list": {"entry_ids": mark},
        "no-shown-list": {"entry_ids": [mark], "shown_ids": mark},
        "keys": {"entry_ids": {mark: mark}},
        "unreported": {"entry_ids": [], "store_id": here, "unreported": True},
    }

    async def scenario() -> list[list[str]]:
        store = await backend.open()
        try:
            for name, payload in lookups.items():
                await _create(store, f"{mark}-{name}")
                await store.append_events(f"{mark}-{name}", [_shown(f"{mark}-{name}", **payload)])
            # Forks of a session that was shown it, and of one that wrote it.
            for name, parent in (("fork", "read"), ("fork-2", "fork"), ("wrote-fork", "keys")):
                await _create(store, f"{mark}-{name}", parent=f"{mark}-{parent}")
            answers = []
            for store_id, written_by in ((None, ()), (here, ()), (here, (f"{mark}-keys", "gone"))):
                asked = {"store_id": store_id, "written_by": written_by, "limit": 99}
                native = await store.knowledge_reader_sessions(mark, **asked)
                assert native == await fold_knowledge_reader_sessions(
                    store, mark, after=None, **asked
                )
                answers.append([one.removeprefix(f"{mark}-") for one in native])
            return answers
        finally:
            if backend.name != "memory":
                await store.close()

    shown = ["fork", "fork-2", "older", "read"]
    assert asyncio.run(scenario()) == [
        ["fork", "fork-2", "older", "other-store", "read"],
        shown,
        [*shown, "wrote-fork"],
    ]


def test_sessions_from_before_the_indexes_are_found(database) -> None:
    mark = uuid4().hex

    async def scenario() -> tuple[list[str], list[str]]:
        store = await database.open()
        try:
            await _create(store, f"{mark}-recheck", recheck={"entry_id": mark, "revision": 1})
            await _create(store, f"{mark}-merge", merge=(_ref(mark), _ref("other")))
        finally:
            await store.close()
        both = (MAINTENANCE_SESSIONS_INDEX, RECHECK_SESSIONS_INDEX)
        for index in both:
            await database.execute(f"DROP INDEX {index}")
        await database.execute(
            "DELETE FROM cayu_schema_migrations "
            f"WHERE revision >= {KNOWLEDGE_SESSION_INDEX_REVISION}"
        )
        store = await database.open(SchemaMode.MIGRATE)
        try:
            found = await _paged(store, mark)
        finally:
            await store.close()
        catalog = (
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name IN (?, ?)"
            if database.name == "sqlite"
            else "SELECT indexname FROM pg_indexes "
            "WHERE schemaname = current_schema() AND indexname IN (?, ?)"
        )
        return found, sorted(row[0] for row in await database.execute(catalog, both))

    found, indexes = asyncio.run(scenario())
    assert found == [f"{mark}-merge", f"{mark}-recheck"]
    assert indexes == [MAINTENANCE_SESSIONS_INDEX, RECHECK_SESSIONS_INDEX]


#: Enough sessions that PostgreSQL reads an index by its own choice.
_MANY = 5_000


async def _with_many_sessions(database: _Database, mark: str) -> None:
    """One recheck and one merge session among many that are neither."""

    store = await database.open()
    try:
        await _create(store, f"{mark}-plain")
        await _create(store, f"{mark}-recheck", recheck={"entry_id": mark, "revision": 1})
        await _create(store, f"{mark}-merge", merge=(_ref(mark), _ref("other")))
    finally:
        await store.close()
    columns = "SELECT name FROM pragma_table_info('cayu_sessions')"
    numbers = (
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < "
        f"{_MANY}) INSERT INTO cayu_sessions"
    )
    source = "n"
    if database.name == "postgres":
        columns = (
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'cayu_sessions' "
            "AND is_generated = 'NEVER'"
        )
        numbers, source = "INSERT INTO cayu_sessions", f"generate_series(1, {_MANY}) AS n(i)"
    else:
        # They call functions that only a store's own connection has.
        triggers = "SELECT name FROM sqlite_master WHERE type = 'trigger'"
        for (trigger,) in await database.execute(f"{triggers} AND tbl_name = 'cayu_sessions'"):
            await database.execute(f"DROP TRIGGER {trigger}")
    names = [row[0] for row in await database.execute(columns)]
    values = [f"{name} || '-' || i" if name in ("id", "instance_id") else name for name in names]
    await database.execute(
        f"{numbers}({', '.join(names)}) SELECT {', '.join(values)} "
        f"FROM cayu_sessions, {source} WHERE id = ?",
        (f"{mark}-plain",),
    )
    if database.name == "postgres":
        await database.execute("ANALYZE cayu_sessions")


@pytest.mark.parametrize("analyzed", [False, True])
def test_sqlite_reads_them_from_its_indexes(tmp_path, request, analyzed) -> None:
    database, mark = _Database("sqlite", tmp_path, request), uuid4().hex

    async def scenario() -> list[str]:
        await _with_many_sessions(database, mark)
        if analyzed:
            await database.execute("ANALYZE")
        wanted = {
            "entry_id": mark,
            "store_id": None,
            "groups": "[]",
            "written_by": "[]",
            "after": "",
            "limit": 9,
        }
        rows = await database.execute(
            f"EXPLAIN QUERY PLAN {KNOWLEDGE_READER_SESSIONS_SQL}",
            wanted,  # type: ignore[arg-type]
        )
        return [str(row[-1]) for row in rows]

    plan = asyncio.run(scenario())
    on_sessions = [step for step in plan if "cayu_sessions" in step or "child" in step]
    assert len(on_sessions) == 3, plan
    assert f"INDEX {RECHECK_SESSIONS_INDEX} (<expr>=?)" in on_sessions[0], plan
    assert f"INDEX {MAINTENANCE_SESSIONS_INDEX}" in on_sessions[1], plan
    # What was forked or started from them, and the lookups by their type.
    assert all("(parent_session_id=?)" in step for step in on_sessions[2:]), plan
    assert any("cayu_events USING INDEX" in step and "event_type=?" in step for step in plan), plan


def test_postgres_reads_them_from_its_indexes(tmp_path, request) -> None:
    import psycopg

    database, mark = _Database("postgres", tmp_path, request), uuid4().hex

    async def scenario() -> str:
        await _with_many_sessions(database, mark)
        wanted = {
            "entry_id": mark,
            "store_id": None,
            "written_by": [],
            "after": "",
            "limit": 9,
            "group_0": f'[{{"entry_id": "{mark}"}}]',
            "group_1": '[{"entry_id": "one", "revision": 1}, {"entry_id": "two", "revision": 1}]',
        }
        async with await psycopg.AsyncConnection.connect(database.dsn) as conn:
            cursor = await conn.execute(
                "EXPLAIN (COSTS OFF) " + knowledge_reader_sessions_sql(2), wanted
            )
            return "\n".join(row[0] for row in await cursor.fetchall())

    plan = asyncio.run(scenario())
    assert RECHECK_SESSIONS_INDEX in plan, plan
    assert plan.count(f"Bitmap Index Scan on {MAINTENANCE_SESSIONS_INDEX}") == 2, plan
    assert "Seq Scan on cayu_sessions" not in plan, plan


@pytest.mark.anyio
async def test_the_preview_names_the_sessions_that_agents_ran() -> None:
    """A real recheck and a real merge pass, each asked about the entry."""

    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    apps: list[CayuApp] = []
    try:
        await knowledge.create_entry(rechecks._entry(), access_scope=rechecks.SCOPE)
        checking = rechecks._app(rechecks._scripted(rechecks._answer("still_correct")))
        apps.append(checking)
        checks = KnowledgeChecks([rechecks._check(checking)])
        await rechecks._pass(knowledge, notices, checks).run()

        await merges._fill(knowledge)
        merging = merges._app(merges._scripted(merges.MERGE, merges.FINE))
        apps.append(merging)
        await merges._plan(merging, knowledge)

        for app, entry_id, count in ((checking, "parse-note", 1), (merging, "note-2", 2)):
            view = await knowledge_erasure_view(
                knowledge,
                entry_id,
                notices=notices,
                sessions=app.session_store,
                work_contexts=None,
                access_scope=rechecks.SCOPE,
                redact=lambda value: value,
            )
            ran = sorted(session.id for session in await merges._sessions(app))
            assert len(ran) == count
            assert view["leaves"]["reader_sessions"] == ran
    finally:
        for app in apps:
            await app.aclose()


@pytest.mark.anyio
async def test_the_preview_of_a_merged_entry_names_who_wrote_it() -> None:
    from tests.core.test_knowledge_maintenance_persistence import _accepted, _publisher

    knowledge, sessions = InMemoryKnowledgeStore(), InMemorySessionStore()
    request, routing, planning = await _accepted(knowledge, "merged")
    proposal = (await _publisher(knowledge).publish(request, routing, planning)).proposal
    await _create(sessions, "wrote-it", merge=tuple(proposal.sources))
    await _create(sessions, "another-merge", merge=(proposal.sources[0], _ref("else")))

    view = await knowledge_erasure_view(
        knowledge,
        proposal.replacement.entry_id,
        notices=None,
        sessions=sessions,
        work_contexts=None,
        access_scope=rechecks.SCOPE,
        redact=lambda value: value,
    )
    assert view["removes"]["maintenance_proposals"] == [proposal.id]
    assert view["leaves"]["reader_sessions"] == ["wrote-it"]
