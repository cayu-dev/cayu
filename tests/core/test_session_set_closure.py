"""``delete_sessions`` erases finished trees as one set, exactly as one closure each would."""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest

from cayu import AgentSpec, CayuApp
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.runtime.session_closure import (
    SessionClosureCoordinator,
    SessionClosureDisposition,
    SessionClosureRecord,
)
from cayu.sessions._closure_records import ClosureRecordsBuilder
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode

pytestmark = pytest.mark.store_semantics

RESET = SessionQuery(labels={"job": "reset"})


class Dependent:
    """A dependent store that blocks the sessions it is told to and records erasures."""

    store_id = "set-closure-dependent"

    def __init__(self, blocked: frozenset[str] = frozenset()) -> None:
        self.blocked = blocked
        self.erased: list[str] = []

    async def inspect_session_closure(self, session_id, *, policy):
        if session_id in self.blocked:
            return SessionClosureRecord(
                store_id=self.store_id,
                record_class="records",
                disposition=SessionClosureDisposition.RETAINED,
                erasure_blocked=True,
            )
        return SessionClosureRecord(
            store_id=self.store_id,
            record_class="records",
            disposition=SessionClosureDisposition.OWNED_ELIGIBLE,
            count=1,
        )

    async def erase_session_closure(self, session_id, *, policy, plan_id):
        self.erased.append(session_id)
        return SessionClosureRecord(
            store_id=self.store_id,
            record_class="records",
            disposition=SessionClosureDisposition.ERASED,
            count=1,
        )

    async def export_session_closure(self, session_id, *, policy):
        return {"records": []}


class _Backend:
    """Where one test's stores live, and how to copy one store's contents to another."""

    def __init__(self, kind: str, tmp_path, server_dsn: str | None) -> None:
        self.kind = kind
        self._tmp_path = tmp_path
        self._server_dsn = server_dsn
        self._databases: list[str] = []

    def location(self) -> str:
        if self.kind == "sqlite":
            return str(self._tmp_path / f"{uuid4().hex}.db")
        import psycopg
        from psycopg.conninfo import make_conninfo

        name = f"cayu_set_closure_{uuid4().hex}"
        with psycopg.connect(self._server_dsn, autocommit=True) as connection:
            connection.execute(f"CREATE DATABASE {name}")
        self._databases.append(name)
        return make_conninfo(self._server_dsn, dbname=name)

    def copy(self, source: str) -> str:
        if self.kind == "sqlite":
            target = str(self._tmp_path / f"{uuid4().hex}.db")
            shutil.copyfile(source, target)
            return target
        import psycopg
        from psycopg.conninfo import conninfo_to_dict, make_conninfo

        name = f"cayu_set_closure_{uuid4().hex}"
        template = conninfo_to_dict(source)["dbname"]
        with psycopg.connect(self._server_dsn, autocommit=True) as connection:
            connection.execute(f"CREATE DATABASE {name} TEMPLATE {template}")
        self._databases.append(name)
        return make_conninfo(self._server_dsn, dbname=name)

    def open(self, location: str):
        if self.kind == "sqlite":
            return SQLiteSessionStore(location)
        return PostgresSessionStore(location, schema_mode=SchemaMode.CREATE)

    def rows(self, location: str) -> dict[str, list[str]]:
        """Every row of every table, sorted, leaving out what a deletion stamps with its time."""

        if self.kind == "sqlite":
            connection = sqlite3.connect(location)
            # A full-text index's shadow tables hold b-tree blocks that differ with
            # deletion order; the index's own table compares its rows.
            listing = (
                "SELECT name FROM sqlite_master AS t WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' AND NOT EXISTS (SELECT 1 FROM sqlite_master AS v "
                "WHERE v.sql LIKE 'CREATE VIRTUAL%' AND t.name LIKE v.name || '_%')"
            )
        else:
            import psycopg

            connection = psycopg.connect(location)
            listing = (
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_type = 'BASE TABLE'"
            )
        try:
            dump = {}
            for (table,) in connection.execute(listing).fetchall():
                cursor = connection.execute(f'SELECT * FROM "{table}"')
                names = [column[0] for column in cursor.description]
                dump[table] = sorted(
                    _row(table, dict(zip(names, row, strict=True))) for row in cursor
                )
            return dump
        finally:
            connection.close()

    def drop(self) -> None:
        if self.kind == "sqlite" or not self._databases:
            return
        import psycopg

        with psycopg.connect(self._server_dsn, autocommit=True) as connection:
            for name in self._databases:
                connection.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


def _row(table: str, row: dict) -> str:
    if table == "cayu_session_closure_receipts":
        row.pop("committed_at")
        receipt = row["receipt_json"]
        receipt = json.loads(receipt) if isinstance(receipt, str) else dict(receipt)
        if isinstance(receipt.get("manifest"), dict):
            receipt["manifest"].pop("generated_at", None)
        row["receipt_json"] = receipt
    return json.dumps(row, sort_keys=True, default=str)


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request, tmp_path):
    server_dsn = (
        request.getfixturevalue("_postgres_server_dsn") if request.param == "postgres" else None
    )
    value = _Backend(request.param, tmp_path, server_dsn)
    try:
        yield value
    finally:
        value.drop()


@asynccontextmanager
async def _app(store, dependent: Dependent | None = None):
    app = CayuApp(
        session_store=store,
        enable_logging=False,
        session_closure_stores=() if dependent is None else (dependent,),
    )
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    try:
        yield app
    finally:
        await app.aclose()
        await store.close()


async def _session(store, session_id, *, parent=None, labelled=True, status=None):
    await store.create(
        RunRequest(
            session_id=session_id,
            agent_name="assistant",
            messages=[Message.text("user", "hello")],
            labels={"job": "reset"} if labelled else {},
            parent_session_id=parent,
            metadata={"note": session_id},
        ),
        identity=SessionIdentity(provider_name="provider", model="model"),
    )
    await store.append_transcript_messages(session_id, [Message.text("user", "hello")])
    for index in range(3):
        await store.append_event(
            session_id,
            Event(id=f"{session_id}-{index}", session_id=session_id, type="custom.x", payload={}),
        )
    if status is None:
        await store.update_status(session_id, SessionStatus.COMPLETED)
        await store.append_event(
            session_id,
            Event(
                id=f"{session_id}-done",
                session_id=session_id,
                type=EventType.SESSION_COMPLETED,
                payload={},
            ),
        )
    elif status is not SessionStatus.PENDING:
        await store.update_status(session_id, status)


async def _seed(store) -> None:
    for index in range(6):
        await _session(store, f"leaf-{index}")
    await _session(store, "tree")
    await _session(store, "tree-child", parent="tree", labelled=False)
    await _session(store, "tree-grandchild", parent="tree-child", labelled=False)
    await _session(store, "other")
    await _session(store, "kept", labelled=False)
    await _session(store, "running", status=SessionStatus.RUNNING)
    await _session(store, "pending", status=SessionStatus.PENDING)
    await _session(store, "open-below")
    await _session(
        store, "open-child", parent="open-below", labelled=False, status=SessionStatus.PENDING
    )


def _outcome(result) -> dict:
    return {
        "deleted": sorted(result.deleted),
        "closed": sorted(result.closed),
        "refused": sorted((item.session_id, item.reason) for item in result.refused),
    }


def _count_deletions(monkeypatch) -> list[str]:
    calls: list[str] = []
    original = CayuApp.delete_session

    async def delete_session(self, session_id, **kwargs):
        calls.append(session_id)
        return await original(self, session_id, **kwargs)

    monkeypatch.setattr(CayuApp, "delete_session", delete_session)
    return calls


def test_the_set_leaves_what_one_closure_each_leaves(backend, monkeypatch) -> None:
    async def scenario() -> None:
        seeded = backend.location()
        store = backend.open(seeded)
        await _seed(store)
        await store.close()
        copied = backend.copy(seeded)

        outcomes, erased = {}, {}
        per_session = _count_deletions(monkeypatch)
        for location, together in ((seeded, True), (copied, False)):
            per_session.clear()
            store = backend.open(location)
            if not together:
                store.supports_session_closure_sets = False
            dependent = Dependent(blocked=frozenset({"other"}))
            async with _app(store, dependent) as app:
                outcomes[together] = _outcome(await delete_sessions(app, RESET))
            erased[together] = sorted(dependent.erased)
            if together:
                # Only the root the dependent store blocks went one at a time.
                assert per_session == ["other"]
            else:
                assert sorted(per_session) == sorted(
                    [*(f"leaf-{index}" for index in range(6)), "tree", "other"]
                )

        assert outcomes[True] == outcomes[False]
        assert outcomes[True]["deleted"] == sorted([*(f"leaf-{i}" for i in range(6)), "tree"])
        refused = dict(outcomes[True]["refused"])
        assert set(refused) == {"other", "running", "pending", "open-below"}
        assert "give a close reason" in refused["running"]
        assert erased[True] == erased[False]
        assert {"tree-child", "tree-grandchild"} <= set(erased[True])

        together, alone = backend.rows(seeded), backend.rows(copied)
        assert together.keys() == alone.keys()
        assert {
            table: (together[table], alone[table])
            for table in together
            if together[table] != alone[table]
        } == {}
        gone = {*(f"leaf-{index}" for index in range(6)), "tree", "tree-child", "tree-grandchild"}
        # Nothing of a deleted session is left but its closure receipt and claim.
        for table, rows in together.items():
            if table in {"cayu_session_closure_receipts", "cayu_session_closure_progress"}:
                continue
            for row in rows:
                values = json.loads(row)
                for column in ("session_id", "id", "root_session_id", "parent_session_id"):
                    if table == "cayu_sessions" or column != "id":
                        assert values.get(column) not in gone, (table, row)

    asyncio.run(scenario())


def test_sessions_closed_by_the_call_go_with_the_set(backend, monkeypatch) -> None:
    async def scenario() -> None:
        store = backend.open(backend.location())
        await _session(store, "done")
        await _session(store, "pending", status=SessionStatus.PENDING)
        await _session(store, "kept", labelled=False, status=SessionStatus.PENDING)
        per_session = _count_deletions(monkeypatch)
        inventories: list[int] = []
        original = ClosureRecordsBuilder.__init__

        def builder(self, **kwargs):
            inventories.append(1)
            original(self, **kwargs)

        monkeypatch.setattr(ClosureRecordsBuilder, "__init__", builder)
        async with _app(store) as app:
            result = await delete_sessions(app, RESET, close_reason="Reset")
            assert sorted(result.deleted) == ["done", "pending"] and result.done
            assert result.closed == ("pending",)
            assert per_session == []
            # Each session's own records were read once, by the claim.
            assert len(inventories) == 2
            for session_id in ("done", "pending"):
                assert await store.load(session_id) is None
            assert (await store.load("kept")).status is SessionStatus.PENDING

    asyncio.run(scenario())


def test_a_session_that_turns_active_before_the_claim_is_refused_alone(
    backend, monkeypatch
) -> None:
    async def scenario() -> None:
        store = backend.open(backend.location())
        for index in range(3):
            await _session(store, f"leaf-{index}")
        original = SessionClosureCoordinator.erase_set

        async def erase_set(self, plans, **options):
            # Planned finished, then a new run starts before the claim.
            await store.update_status("leaf-1", SessionStatus.RUNNING)
            return await original(self, plans, **options)

        monkeypatch.setattr(SessionClosureCoordinator, "erase_set", erase_set)
        async with _app(store) as app:
            result = await delete_sessions(app, RESET)
            assert sorted(result.deleted) == ["leaf-0", "leaf-2"]
            assert [item.session_id for item in result.refused] == ["leaf-1"]
            reason = result.refused[0].reason
            assert "running" in reason
            assert "interrupt_session" in reason
            assert "close_session" in reason
            assert "finished_only" not in reason
            running = await store.load("leaf-1")
            assert running is not None and running.status is SessionStatus.RUNNING
            # No claim of the set is left on it: it keeps working.
            await store.append_event(
                "leaf-1",
                Event(id="leaf-1-after", session_id="leaf-1", type="custom.x", payload={}),
            )

    asyncio.run(scenario())


def test_a_claimed_set_fences_writes_until_it_is_deleted(backend, monkeypatch) -> None:
    async def scenario() -> None:
        store = backend.open(backend.location())
        await _session(store, "leaf")
        await _session(store, "tree")
        await _session(store, "tree-child", parent="tree", labelled=False)
        original = SessionClosureCoordinator._settle_set_dependents
        refused: list[str] = []

        async def settle(self, plan, policy, work):
            for session_id in plan.targets:
                with pytest.raises(ValueError, match="owned by an unfinished recursive closure"):
                    await store.append_event(
                        session_id,
                        Event(
                            id=f"{session_id}-late",
                            session_id=session_id,
                            type="custom.x",
                            payload={},
                        ),
                    )
                with pytest.raises(ValueError, match="owned by an unfinished recursive closure"):
                    await store.update_status(session_id, SessionStatus.RUNNING)
                # Nor can a child join it, so the set orphans none.
                with pytest.raises(ValueError, match="unfinished recursive closure"):
                    await _session(store, f"{session_id}-late-child", parent=session_id)
                refused.append(session_id)
            return await original(self, plan, policy, work)

        monkeypatch.setattr(SessionClosureCoordinator, "_settle_set_dependents", settle)
        async with _app(store) as app:
            result = await delete_sessions(app, RESET)
            assert sorted(result.deleted) == ["leaf", "tree"] and result.done
            assert sorted(refused) == ["leaf", "tree", "tree-child"]
            for session_id in ("leaf", "tree", "tree-child"):
                assert await store.load(session_id) is None

    asyncio.run(scenario())


def test_a_tree_the_set_cannot_delete_is_finished_by_its_own_closure(backend, monkeypatch) -> None:
    async def scenario() -> None:
        store = backend.open(backend.location())
        await _session(store, "leaf")
        await _session(store, "tree")
        await _session(store, "tree-child", parent="tree", labelled=False)
        attempts: list[int] = []

        async def delete_set(self, ready, *, check_only=False):
            if check_only:
                return [plan for plan, _items in ready]
            # The set's own deletion fails after the claims and dependent stores
            # settled, as a crash would leave it.
            attempts.append(len(ready))
            return []

        monkeypatch.setattr(SessionClosureCoordinator, "_delete_set", delete_set)
        per_session = _count_deletions(monkeypatch)
        async with _app(store) as app:
            result = await delete_sessions(app, RESET)
            assert attempts == [2]
            # Each per-session closure resumed from the set's claim.
            assert sorted(per_session) == ["leaf", "tree"]
            assert sorted(result.deleted) == ["leaf", "tree"] and result.done
            for session_id in ("leaf", "tree", "tree-child"):
                assert await store.load(session_id) is None

    asyncio.run(scenario())


def test_a_tree_a_deletion_guard_refuses_keeps_its_roots_dependents(backend, monkeypatch) -> None:
    async def scenario() -> None:
        store = backend.open(backend.location())
        await _session(store, "tree")
        await _session(store, "tree-child", parent="tree", labelled=False)
        # As an active context-view pin on the child refuses its deletion.
        pinned = ValueError("Session has an active context-view retention pin.")
        if backend.kind == "sqlite":
            name = "_require_session_deletable_unlocked"
            original = getattr(type(store), name)

            def guarded(self, session, **kwargs):
                if session.id == "tree-child":
                    raise pinned
                return original(self, session, **kwargs)
        else:
            name = "_session_deletion_failures"
            original = getattr(type(store), name)

            async def guarded(self, cur, items, **kwargs):
                failures = await original(self, cur, items, **kwargs)
                for session, _receipt in items:
                    if session.id == "tree-child":
                        failures.setdefault(session.id, pinned)
                return failures

        monkeypatch.setattr(type(store), name, guarded)
        dependent = Dependent()
        async with _app(store, dependent) as app:
            result = await delete_sessions(app, RESET)
            assert [item.session_id for item in result.refused] == ["tree"]
            assert "stopped before durable completion" in result.refused[0].reason
            # Only what the per-session erase reaches before the refusal is gone.
            assert dependent.erased == ["tree-child"]
            assert await store.load("tree") is not None

    asyncio.run(scenario())
