from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import pytest

from cayu.sessions import SessionQuery
from cayu.storage import _sqlite_connection as sqlite_connection
from cayu.storage import _sqlite_schema_snapshot as sqlite_schema_snapshot
from cayu.storage import _sqlite_support as sqlite_support
from cayu.storage import migrations as schema
from cayu.storage._diagnostic_inspection import diagnostic_store_inspection
from cayu.storage.sqlite import SQLiteSessionStore


def _snapshot_database(path: Path) -> dict[str, Any]:
    """Capture semantic catalog, pragma, foreign-key, and row state of a closed SQLite store."""
    connection = sqlite3.connect(path)
    try:
        catalog = connection.execute(
            "SELECT type, name, tbl_name, sql FROM main.sqlite_master ORDER BY rowid"
        ).fetchall()
        eval_runs_refs = connection.execute(
            "SELECT type, name, tbl_name, sql FROM main.sqlite_master "
            "WHERE tbl_name = 'cayu_eval_runs' OR sql LIKE '%cayu_eval_runs%' ORDER BY rowid"
        ).fetchall()
        pragmas = {
            name: connection.execute(f"PRAGMA {name}").fetchone()[0]
            for name in (
                "user_version",
                "journal_mode",
                "page_size",
                "freelist_count",
                "auto_vacuum",
                "encoding",
                "application_id",
            )
        }
        migrations = connection.execute(
            "SELECT revision, kind, compatible_from, checksum "
            "FROM cayu_schema_migrations ORDER BY revision"
        ).fetchall()
        integrity = connection.execute("PRAGMA integrity_check").fetchall()
        fk_check = connection.execute("PRAGMA foreign_key_check").fetchall()
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM main.sqlite_master WHERE type = 'table' ORDER BY name"
            ).fetchall()
        ]
        fk_lists = {
            table: connection.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
            for table in tables
        }
        table_rows: dict[str, list[tuple[Any, ...]]] = {}
        for table in tables:
            if table in {"cayu_schema_migrations", "cayu_store_identity"}:
                continue
            try:
                table_rows[table] = connection.execute(
                    f'SELECT rowid, * FROM "{table}" ORDER BY rowid'
                ).fetchall()
            except sqlite3.OperationalError:
                table_rows[table] = connection.execute(f'SELECT * FROM "{table}"').fetchall()
        store_ids = connection.execute(
            "SELECT store_id FROM cayu_store_identity ORDER BY rowid"
        ).fetchall()
        return {
            "catalog": catalog,
            "eval_runs_refs": eval_runs_refs,
            "pragmas": pragmas,
            "migrations": migrations,
            "integrity": integrity,
            "fk_check": fk_check,
            "fk_lists": fk_lists,
            "table_rows": table_rows,
            "store_ids": store_ids,
        }
    finally:
        connection.close()


def _store_opener_worker(
    worker_id: int,
    barrier: Any,
    paths: list[str],
    out_queue: Any,
    busy_timeout_ms: int,
) -> None:
    sqlite_connection._SQLITE_BUSY_TIMEOUT_MS = busy_timeout_ms
    failures: list[tuple[int, str, str]] = []
    for index, raw_path in enumerate(paths):
        barrier.wait()
        try:
            store = SQLiteSessionStore(Path(raw_path))
        except BaseException as exc:
            failures.append((index, type(exc).__name__, str(exc)))
        else:
            try:
                assert (
                    sqlite_support.read_schema_state(store._connection).revision
                    == schema.LATEST_REVISION
                )
            except BaseException as exc:
                failures.append((index, type(exc).__name__, str(exc)))
            finally:
                asyncio.run(store.close())
    out_queue.put((worker_id, failures))


def test_fresh_create_matches_stepwise_migrate_catalog_and_state(tmp_path: Path) -> None:
    stepwise_path = tmp_path / "stepwise.sqlite"
    create_a_path = tmp_path / "create_a.sqlite"
    create_b_path = tmp_path / "create_b.sqlite"

    stepwise = sqlite_connection.connect(stepwise_path)
    try:
        sqlite_support.reconcile_schema(stepwise, schema.SchemaMode.MIGRATE)
        assert stepwise.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert stepwise.execute("PRAGMA legacy_alter_table").fetchone()[0] == 0
    finally:
        stepwise.close()

    create_a = sqlite_connection.connect(create_a_path)
    try:
        sqlite_support.reconcile_schema(create_a, schema.SchemaMode.CREATE)
        assert create_a.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert create_a.execute("PRAGMA legacy_alter_table").fetchone()[0] == 0
    finally:
        create_a.close()

    create_b = sqlite_connection.connect(create_b_path)
    try:
        sqlite_support.reconcile_schema(create_b, schema.SchemaMode.CREATE)
    finally:
        create_b.close()

    snap_stepwise = _snapshot_database(stepwise_path)
    snap_a = _snapshot_database(create_a_path)
    snap_b = _snapshot_database(create_b_path)

    assert snap_a["catalog"] == snap_stepwise["catalog"]
    assert snap_a["eval_runs_refs"] == snap_stepwise["eval_runs_refs"]
    assert snap_a["fk_lists"] == snap_stepwise["fk_lists"]
    assert snap_a["pragmas"] == snap_stepwise["pragmas"]
    assert snap_a["pragmas"]["freelist_count"] == 0
    assert snap_a["migrations"] == snap_stepwise["migrations"]
    assert all(row[3] is None for row in snap_a["migrations"])
    assert snap_a["integrity"] == [("ok",)]
    assert snap_a["fk_check"] == []
    assert snap_a["table_rows"] == snap_stepwise["table_rows"]
    assert len(snap_a["store_ids"]) == 1
    assert len(snap_b["store_ids"]) == 1
    assert snap_a["store_ids"] != snap_b["store_ids"]


def test_fresh_create_commits_once_and_keeps_pragmas_at_every_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "commits.sqlite"
    connection = sqlite_connection.connect(db_path)
    try:
        commits = 0
        raw = getattr(connection, "_connection", connection)
        real_commit = raw.commit
        snapshot_applied = False
        orig_apply_snapshot = sqlite_schema_snapshot.apply_sqlite_schema_snapshot

        def forbid_stepwise(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("fresh CREATE must use the schema snapshot, not _apply_revision")

        def checked_apply_snapshot(
            conn: sqlite3.Connection,
            snapshot: sqlite_schema_snapshot.SQLiteSchemaSnapshot,
        ) -> None:
            nonlocal snapshot_applied
            fk_before = conn.execute("PRAGMA foreign_keys").fetchone()[0]
            legacy_before = conn.execute("PRAGMA legacy_alter_table").fetchone()[0]
            assert (fk_before, legacy_before) == (1, 0)
            orig_apply_snapshot(conn, snapshot)
            fk_after = conn.execute("PRAGMA foreign_keys").fetchone()[0]
            legacy_after = conn.execute("PRAGMA legacy_alter_table").fetchone()[0]
            assert (fk_after, legacy_after) == (1, 0)
            snapshot_applied = True

        class _CountingConnection:
            def __getattr__(self, name: str) -> Any:
                return getattr(raw, name)

            def commit(self) -> None:
                nonlocal commits
                commits += 1
                real_commit()

        monkeypatch.setattr(sqlite_support, "_apply_revision", forbid_stepwise)
        monkeypatch.setattr(
            sqlite_schema_snapshot, "apply_sqlite_schema_snapshot", checked_apply_snapshot
        )
        counting: Any = _CountingConnection()
        sqlite_support.reconcile_schema(counting, schema.SchemaMode.CREATE)
        assert commits == 1
        assert snapshot_applied is True
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA legacy_alter_table").fetchone()[0] == 0
    finally:
        connection.close()


def test_fresh_create_rejects_transient_foreign_key_orphan_and_rolls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "orphan_snapshot.sqlite"
    connection = sqlite_connection.connect(db_path)
    try:
        orig_apply = sqlite_schema_snapshot.apply_sqlite_schema_snapshot

        def apply_with_transient_orphan(
            conn: sqlite3.Connection,
            snapshot: sqlite_schema_snapshot.SQLiteSchemaSnapshot,
        ) -> None:
            orig_apply(conn, snapshot)
            conn.execute(
                "INSERT INTO cayu_session_labels (session_id, key, value) "
                "VALUES ('missing-parent', 'env', 'orphan')"
            )

        monkeypatch.setattr(
            sqlite_schema_snapshot, "apply_sqlite_schema_snapshot", apply_with_transient_orphan
        )
        with pytest.raises(sqlite3.IntegrityError):
            sqlite_support.reconcile_schema(connection, schema.SchemaMode.CREATE)
        assert not connection.in_transaction
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA legacy_alter_table").fetchone()[0] == 0
        assert connection.execute("SELECT 1 FROM main.sqlite_master LIMIT 1").fetchone() is None
    finally:
        connection.close()


def test_fresh_create_runs_intermediate_validators_on_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "validator.sqlite"
    connection = sqlite_connection.connect(db_path)
    try:
        seen_revisions: list[int] = []

        def failing_validator(conn: sqlite3.Connection) -> None:
            seen_revisions.append(sqlite_support.read_schema_state(conn).revision)
            raise RuntimeError("injected revision 38 validator failure")

        monkeypatch.setattr(
            sqlite_support.sqlite_task_schema,
            "_validate_task_terminalization_receipt_table",
            failing_validator,
        )
        with pytest.raises(RuntimeError, match="injected revision 38 validator failure"):
            sqlite_support.reconcile_schema(connection, schema.SchemaMode.MIGRATE)
        assert seen_revisions == [37]
        assert not connection.in_transaction
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA legacy_alter_table").fetchone()[0] == 0
        assert sqlite_support.read_schema_state(connection).revision == 37
    finally:
        connection.close()


@pytest.mark.parametrize(
    "fail_mode",
    ["validator", "foreign_key_violation"],
)
def test_fresh_create_revision_72_failure_rolls_back_and_keeps_pragmas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_mode: str,
) -> None:
    db_path = tmp_path / f"rev72_{fail_mode}.sqlite"
    connection = sqlite_connection.connect(db_path)
    try:
        if fail_mode == "validator":
            monkeypatch.setattr(
                sqlite_support.sqlite_eval_schema,
                "_validate_eval_run_max_concurrency_schema",
                lambda _c: (_ for _ in ()).throw(RuntimeError("injected rev 72 validator failure")),
            )
            pattern = "injected rev 72 validator failure"
        else:
            monkeypatch.setitem(
                sqlite_support.sqlite_schema_history._MIGRATION_STEPS,
                72,
                sqlite_support.sqlite_schema_history._MIGRATION_STEPS[72]
                + "\nINSERT INTO cayu_session_labels (session_id, key, value) "
                "VALUES ('missing-parent', 'env', 'orphan');",
            )
            pattern = "SQLite migration revision 72 broke an eval-store foreign key"

        with pytest.raises(RuntimeError, match=pattern):
            sqlite_support.reconcile_schema(connection, schema.SchemaMode.MIGRATE)
        assert not connection.in_transaction
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA legacy_alter_table").fetchone()[0] == 0
        assert sqlite_support.read_schema_state(connection).revision == 71

        monkeypatch.undo()
        sqlite_support.reconcile_schema(connection, schema.SchemaMode.MIGRATE)
        assert sqlite_support.read_schema_state(connection).revision == schema.LATEST_REVISION
    finally:
        connection.close()


def _seed_legacy_budget_reservations(path: Path, *, status: str) -> None:
    conn = sqlite_connection.connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE budget_reservations (
                reservation_id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                budget_key TEXT NOT NULL,
                window TEXT NOT NULL,
                currency TEXT NOT NULL,
                session_id TEXT,
                agent_name TEXT,
                provider_name TEXT,
                model TEXT,
                reserved_amount REAL NOT NULL,
                actual_amount REAL,
                status TEXT NOT NULL,
                reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO budget_reservations VALUES (
                'res-1', 'session', 'k1', 'total', 'usd', 's1', 'a1', 'openai', 'm1',
                1.0, 0.5, ?, NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
            )
            """,
            (status,),
        )
        conn.commit()
    finally:
        conn.close()


def test_gate_bypasses_legacy_budget_reservations_settled_and_active(tmp_path: Path) -> None:
    settled_path = tmp_path / "legacy_settled.sqlite"
    _seed_legacy_budget_reservations(settled_path, status="settled")
    conn = sqlite_connection.connect(settled_path)
    try:
        sqlite_support.reconcile_schema(conn, schema.SchemaMode.CREATE)
        assert sqlite_support.read_schema_state(conn).revision == schema.LATEST_REVISION
        migrated = conn.execute(
            "SELECT reservation_id, status FROM cayu_budget_reservations"
        ).fetchall()
        assert [(row[0], row[1]) for row in migrated] == [("res-1", "settled")]
        assert (
            conn.execute(
                "SELECT 1 FROM main.sqlite_master WHERE name = 'budget_reservations'"
            ).fetchone()
            is None
        )
    finally:
        conn.close()

    active_path = tmp_path / "legacy_active.sqlite"
    _seed_legacy_budget_reservations(active_path, status="active")
    conn = sqlite_connection.connect(active_path)
    try:
        with pytest.raises(RuntimeError, match="Schema revision 25 cannot migrate active"):
            sqlite_support.reconcile_schema(conn, schema.SchemaMode.CREATE)
        assert sqlite_support.read_schema_state(conn).revision == 24
    finally:
        conn.close()


def test_gate_rechecks_empty_catalog_under_begin_immediate(tmp_path: Path) -> None:
    db_path = tmp_path / "raced_legacy.sqlite"
    connection = sqlite_connection.connect(db_path)
    try:
        raw = getattr(connection, "_connection", connection)
        inserted = False

        class _InjectBetweenProbeAndBegin:
            def __getattr__(self, name: str) -> Any:
                return getattr(raw, name)

            def execute(self, sql: str, parameters: Any = ()) -> Any:
                nonlocal inserted
                if sql == "BEGIN IMMEDIATE" and not inserted:
                    inserted = True
                    _seed_legacy_budget_reservations(db_path, status="active")
                return raw.execute(sql, parameters)

        with pytest.raises(RuntimeError, match="Schema revision 25 cannot migrate active"):
            sqlite_support.reconcile_schema(
                _InjectBetweenProbeAndBegin(),  # type: ignore[arg-type]
                schema.SchemaMode.CREATE,
            )
        assert inserted is True
        assert sqlite_support.read_schema_state(connection).revision == 24
    finally:
        connection.close()


def test_gate_bypasses_non_empty_user_objects_delete_mode_nonstandard_pragmas_and_observers(
    tmp_path: Path,
) -> None:
    # 1. Unrelated user table & view
    user_path = tmp_path / "user_obj.sqlite"
    conn = sqlite_connection.connect(user_path)
    try:
        conn.execute("CREATE TABLE app_notes (id INTEGER PRIMARY KEY)")
        conn.execute("CREATE VIEW app_view AS SELECT 1 AS one")
        conn.commit()
        assert sqlite_support._try_apply_fresh_database(conn) is False
        sqlite_support.reconcile_schema(conn, schema.SchemaMode.CREATE)
        assert sqlite_support.read_schema_state(conn).revision == schema.LATEST_REVISION
        assert (
            conn.execute("SELECT 1 FROM main.sqlite_master WHERE name = 'app_notes'").fetchone()
            is not None
        )
    finally:
        conn.close()

    # 2. DELETE journal mode
    del_path = tmp_path / "delete_mode.sqlite"
    del_conn = sqlite3.connect(del_path)
    try:
        del_conn.row_factory = sqlite3.Row
        del_conn.execute("PRAGMA foreign_keys = ON")
        assert sqlite_support._try_apply_fresh_database(del_conn) is False
    finally:
        del_conn.close()

    # 3. Non-standard initial pragmas
    ns_path = tmp_path / "nonstandard.sqlite"
    ns_conn = sqlite_connection.connect(ns_path)
    try:
        ns_conn.execute("PRAGMA foreign_keys = OFF")
        assert sqlite_support._try_apply_fresh_database(ns_conn) is False
        ns_conn.execute("PRAGMA foreign_keys = ON")
        ns_conn.execute("PRAGMA legacy_alter_table = ON")
        assert sqlite_support._try_apply_fresh_database(ns_conn) is False
        ns_conn.execute("PRAGMA legacy_alter_table = OFF")
    finally:
        ns_conn.close()

    # 4. Active diagnostic inspection, unnamed temp DELETE DB, and :memory: OFF vs MEMORY
    mem_conn = sqlite_connection.connect(Path(":memory:"))
    try:
        with diagnostic_store_inspection():
            assert sqlite_support._try_apply_fresh_database(mem_conn) is False
        assert sqlite_support._try_apply_fresh_database(mem_conn) is True
        assert sqlite_support.read_schema_state(mem_conn).revision == schema.LATEST_REVISION
    finally:
        mem_conn.close()

    temp_db = sqlite3.connect("")
    try:
        temp_db.row_factory = sqlite3.Row
        temp_db.execute("PRAGMA foreign_keys = ON")
        assert str(temp_db.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "delete"
        assert sqlite_support._try_apply_fresh_database(temp_db) is False
    finally:
        temp_db.close()

    off_mem = sqlite3.connect(":memory:")
    try:
        off_mem.row_factory = sqlite3.Row
        off_mem.execute("PRAGMA foreign_keys = ON")
        off_mem.execute("PRAGMA journal_mode = OFF")
        assert str(off_mem.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "off"
        assert sqlite_support._try_apply_fresh_database(off_mem) is False
    finally:
        off_mem.close()

    # 5. Falsey progress observer sees individual commits and resumes cleanly on error
    class _FalseyObserver:
        def __init__(self) -> None:
            self.seen: list[int] = []

        def __bool__(self) -> bool:
            return False

        def __call__(self, event: schema.RevisionCommitted) -> None:
            self.seen.append(event.revision)
            if event.revision == 73:
                raise RuntimeError("stop at 73")

    obs_path = tmp_path / "observed.sqlite"
    obs_conn = sqlite_connection.connect(obs_path)
    try:
        observer = _FalseyObserver()
        assert not bool(observer)
        with (
            pytest.raises(RuntimeError, match="stop at 73"),
            schema.observe_migration_progress(observer),
        ):
            sqlite_support.reconcile_schema(obs_conn, schema.SchemaMode.CREATE)
        assert observer.seen == list(range(1, 74))
        assert sqlite_support.read_schema_state(obs_conn).revision == 73
        sqlite_support.reconcile_schema(obs_conn, schema.SchemaMode.MIGRATE)
        assert sqlite_support.read_schema_state(obs_conn).revision == schema.LATEST_REVISION
    finally:
        obs_conn.close()


def test_opens_succeed_with_inaccessible_tmpdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses chmod 000 directory permissions")

    # Prepare an existing supported revision-(LATEST - 1) store and a user-table file first.
    rev_prev_path = tmp_path / "existing_prev.sqlite"
    prev_conn = sqlite_connection.connect(rev_prev_path)
    try:
        sqlite_support.reconcile_schema(prev_conn, schema.SchemaMode.CREATE)
        prev_rev = schema.LATEST_REVISION - 1
        assert prev_rev >= schema.MIN_SUPPORTED_REVISION
        prev_conn.execute(
            "DELETE FROM cayu_schema_migrations WHERE revision > ?",
            (prev_rev,),
        )
        prev_conn.execute(f"PRAGMA user_version = {prev_rev}")
        prev_conn.commit()
    finally:
        prev_conn.close()

    user_table_path = tmp_path / "user_table.sqlite"
    user_conn = sqlite_connection.connect(user_table_path)
    try:
        user_conn.execute("CREATE TABLE external_notes (id INTEGER PRIMARY KEY)")
        user_conn.commit()
    finally:
        user_conn.close()

    locked_tmp = tmp_path / "locked_tmp"
    locked_tmp.mkdir()
    locked_tmp.chmod(0o000)
    try:
        for var in ("TMPDIR", "TEMP", "TMP"):
            monkeypatch.setenv(var, str(locked_tmp))
        monkeypatch.setattr(tempfile, "tempdir", str(locked_tmp))

        # 1. Existing supported store at LATEST_REVISION - 1 opens cleanly.
        conn_prev = sqlite_connection.connect(rev_prev_path)
        try:
            sqlite_support.reconcile_schema(conn_prev, schema.SchemaMode.CREATE)
            assert (
                sqlite_support.read_schema_state(conn_prev).revision == schema.LATEST_REVISION - 1
            )
        finally:
            conn_prev.close()

        # 2. File with an unrelated user table opens cleanly.
        conn_user = sqlite_connection.connect(user_table_path)
        try:
            sqlite_support.reconcile_schema(conn_user, schema.SchemaMode.CREATE)
            assert sqlite_support.read_schema_state(conn_user).revision == schema.LATEST_REVISION
            assert (
                conn_user.execute(
                    "SELECT 1 FROM main.sqlite_master WHERE name = 'external_notes'"
                ).fetchone()
                is not None
            )
        finally:
            conn_user.close()

        # 3. Fresh store opens cleanly via SQLiteSessionStore without touching TMPDIR.
        fresh_path = tmp_path / "fresh_under_locked_tmp.sqlite"
        store = SQLiteSessionStore(fresh_path)
        try:
            assert (
                sqlite_support.read_schema_state(store._connection).revision
                == schema.LATEST_REVISION
            )
        finally:
            asyncio.run(store.close())
    finally:
        locked_tmp.chmod(0o700)


def test_fresh_create_transaction_control_modes_and_durability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy_mode = getattr(sqlite3, "LEGACY_TRANSACTION_CONTROL", None)

    for index, isolation_level in enumerate(("", "DEFERRED", "IMMEDIATE", "EXCLUSIVE", None)):
        # 1. Successful single-tx CREATE must commit durably and release the write lock.
        ok_path = tmp_path / f"tx_ok_{index}.sqlite"
        conn = sqlite_connection.connect(ok_path)
        raw = getattr(conn, "_connection", conn)
        raw.isolation_level = isolation_level
        try:
            sqlite_support.reconcile_schema(conn, schema.SchemaMode.CREATE)
            assert not conn.in_transaction
            observer = sqlite_connection.connect(ok_path)
            try:
                assert sqlite_support.read_schema_state(observer).revision == schema.LATEST_REVISION
                observer.execute("BEGIN IMMEDIATE")
                observer.rollback()
            finally:
                observer.close()
        finally:
            conn.close()

        # 2. Failed single-tx CREATE must roll back and leave an empty unlocked database.
        fail_path = tmp_path / f"tx_fail_{index}.sqlite"
        fail_conn = sqlite_connection.connect(fail_path)
        raw_fail = getattr(fail_conn, "_connection", fail_conn)
        raw_fail.isolation_level = isolation_level
        try:
            orig_apply = sqlite_schema_snapshot.apply_sqlite_schema_snapshot

            def fail_mid_snapshot(
                conn: sqlite3.Connection,
                snapshot: sqlite_schema_snapshot.SQLiteSchemaSnapshot,
                *,
                _apply: Any = orig_apply,
            ) -> None:
                _apply(conn, snapshot)
                raise RuntimeError("injected snapshot failure")

            monkeypatch.setattr(
                sqlite_schema_snapshot, "apply_sqlite_schema_snapshot", fail_mid_snapshot
            )
            with pytest.raises(RuntimeError, match="injected snapshot failure"):
                sqlite_support.reconcile_schema(fail_conn, schema.SchemaMode.CREATE)
            assert not fail_conn.in_transaction
            observer = sqlite_connection.connect(fail_path)
            try:
                assert (
                    observer.execute("SELECT 1 FROM main.sqlite_master LIMIT 1").fetchone() is None
                )
                assert sqlite_support.read_schema_state(observer).revision == schema.UNINITIALIZED
                observer.execute("BEGIN IMMEDIATE")
                observer.rollback()
            finally:
                observer.close()
        finally:
            monkeypatch.undo()
            fail_conn.close()

    # 3. Python 3.12+ autocommit=True and autocommit=False bypass the single-tx path.
    if legacy_mode is not None:
        ac_true_path = tmp_path / "autocommit_true.sqlite"
        ac_true = sqlite_connection.connect(ac_true_path)
        try:
            raw_true = getattr(ac_true, "_connection", ac_true)
            raw_true.autocommit = True
            assert sqlite_support._try_apply_fresh_database(ac_true) is False
            with pytest.raises(sqlite3.OperationalError):
                sqlite_support.reconcile_schema(ac_true, schema.SchemaMode.CREATE)
        finally:
            ac_true.close()

        ac_false_path = tmp_path / "autocommit_false.sqlite"
        ac_false = sqlite_connection.connect(ac_false_path)
        try:
            raw_false = getattr(ac_false, "_connection", ac_false)
            raw_false.autocommit = False
            assert ac_false.in_transaction is True
            assert sqlite_support._try_apply_fresh_database(ac_false) is False
        finally:
            ac_false.close()


def test_concurrent_threads_and_processes_opening_new_session_store_succeed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Give concurrent workers a generous busy timeout so slow or single-core CI
    # machines do not flake on the 5 s production timeout; timeout expiry itself
    # is covered deterministically by its own test.
    race_busy_timeout_ms = 120_000
    monkeypatch.setattr(sqlite_connection, "_SQLITE_BUSY_TIMEOUT_MS", race_busy_timeout_ms)

    thread_paths = [tmp_path / f"t_{i}.sqlite" for i in range(2)]
    barrier = threading.Barrier(2)
    thread_failures: list[tuple[int, int, str, str]] = []
    lock = threading.Lock()

    def thread_worker(worker_id: int) -> None:
        for index, path in enumerate(thread_paths):
            barrier.wait()
            try:
                store = SQLiteSessionStore(path)
            except BaseException as exc:
                with lock:
                    thread_failures.append((worker_id, index, type(exc).__name__, str(exc)))
            else:
                try:
                    assert (
                        sqlite_support.read_schema_state(store._connection).revision
                        == schema.LATEST_REVISION
                    )
                except BaseException as exc:
                    with lock:
                        thread_failures.append((worker_id, index, type(exc).__name__, str(exc)))
                finally:
                    asyncio.run(store.close())

    threads = [threading.Thread(target=thread_worker, args=(wid,)) for wid in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=300)
        assert not thread.is_alive()
    assert thread_failures == []

    proc_paths = [tmp_path / f"p_{i}.sqlite" for i in range(2)]
    ctx = mp.get_context("spawn")
    proc_barrier = ctx.Barrier(2)
    out_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_store_opener_worker,
            args=(wid, proc_barrier, [str(p) for p in proc_paths], out_queue, race_busy_timeout_ms),
        )
        for wid in range(2)
    ]
    for proc in procs:
        proc.start()
    results = [out_queue.get(timeout=300) for _ in range(2)]
    for proc in procs:
        proc.join(timeout=300)
        assert not proc.is_alive()
        assert proc.exitcode == 0
    assert [(wid, item) for wid, items in results for item in items] == []


def test_busy_timeout_expires_with_database_is_locked_while_writer_holds_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert sqlite_connection._SQLITE_BUSY_TIMEOUT_MS == 5000
    db_path = tmp_path / "locked_timeout.sqlite"
    holder = sqlite_connection.connect(db_path)
    try:
        holder.execute("BEGIN IMMEDIATE")
        monkeypatch.setattr(sqlite_connection, "_SQLITE_BUSY_TIMEOUT_MS", 50)
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            SQLiteSessionStore(db_path)
        holder.rollback()
    finally:
        holder.close()

    monkeypatch.undo()
    store = SQLiteSessionStore(db_path)
    try:
        assert (
            sqlite_support.read_schema_state(store._connection).revision == schema.LATEST_REVISION
        )
    finally:
        asyncio.run(store.close())


@pytest.mark.parametrize("kill_at", [100, 400, "before_commit"])
def test_sigkill_mid_single_tx_creation_rolls_back_to_empty_and_reopens(
    tmp_path: Path,
    kill_at: int | str,
) -> None:
    if not hasattr(signal, "SIGKILL"):
        pytest.skip("SIGKILL unavailable on this platform")

    db_path = tmp_path / f"kill_{kill_at}.sqlite"
    script = f"""
import os, signal
from pathlib import Path
from cayu.storage import _sqlite_connection as sc, _sqlite_support as ss, migrations as schema

kill_at = {kill_at!r}
conn = sc.connect(Path({str(db_path)!r}))
raw = getattr(conn, "_connection", conn)
if isinstance(kill_at, int):
    class _KillAtStatement:
        def __init__(self):
            self.executed = 0
        def __getattr__(self, name):
            return getattr(raw, name)
        def execute(self, sql, parameters=()):
            result = raw.execute(sql, parameters)
            if raw.in_transaction:
                self.executed += 1
                if self.executed == kill_at:
                    os.kill(os.getpid(), signal.SIGKILL)
            return result
    conn = _KillAtStatement()
else:
    class _KillOnCommit:
        def __getattr__(self, name):
            return getattr(raw, name)
        def commit(self):
            os.kill(os.getpid(), signal.SIGKILL)
    conn = _KillOnCommit()
ss.reconcile_schema(conn, schema.SchemaMode.CREATE)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == -signal.SIGKILL

    # Uncommitted single transaction rolled back cleanly; reopen succeeds to LATEST_REVISION.
    reopened = sqlite_connection.connect(db_path)
    try:
        assert reopened.execute("SELECT 1 FROM main.sqlite_master LIMIT 1").fetchone() is None
        assert reopened.execute("PRAGMA user_version").fetchone()[0] == 0
        assert reopened.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        sqlite_support.reconcile_schema(reopened, schema.SchemaMode.CREATE)
        assert sqlite_support.read_schema_state(reopened).revision == schema.LATEST_REVISION
        sqlite_support.reconcile_schema(reopened, schema.SchemaMode.VALIDATE)
    finally:
        reopened.close()


def test_existing_validate_migrate_half_created_and_in_transaction_stay_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Existing store at LATEST_REVISION never enters single-tx creation.
    existing_path = tmp_path / "existing.sqlite"
    seed = sqlite_connection.connect(existing_path)
    try:
        sqlite_support.reconcile_schema(seed, schema.SchemaMode.CREATE)
    finally:
        seed.close()

    forbidden_calls: list[str] = []

    def fail_single_tx(_conn: sqlite3.Connection) -> bool:
        forbidden_calls.append("single_tx")
        raise AssertionError("_try_apply_fresh_database must not run")

    monkeypatch.setattr(sqlite_support, "_try_apply_fresh_database", fail_single_tx)

    for mode in (schema.SchemaMode.CREATE, schema.SchemaMode.VALIDATE, schema.SchemaMode.MIGRATE):
        conn = sqlite_connection.connect(existing_path)
        try:
            sqlite_support.reconcile_schema(conn, mode)
        finally:
            conn.close()

    ro_conn = sqlite_connection.connect(existing_path, read_only=True)
    try:
        sqlite_support.reconcile_schema(ro_conn, schema.SchemaMode.VALIDATE)
    finally:
        ro_conn.close()
    assert forbidden_calls == []
    monkeypatch.undo()

    # Half-created file at revision 10 bypasses single-tx and raises SchemaTooOld.
    half_path = tmp_path / "half.sqlite"
    half = sqlite_connection.connect(half_path)
    try:
        half.execute(sqlite_support.sqlite_schema_history._MIGRATIONS_TABLE_DDL)
        sqlite_support._apply_baseline(half)
        for rev in schema.pending(schema.BASELINE_REVISION):
            if rev.revision > 10:
                break
            sqlite_support._apply_revision(half, rev)
        assert sqlite_support._try_apply_fresh_database(half) is False
        with pytest.raises(schema.SchemaTooOld):
            sqlite_support.reconcile_schema(half, schema.SchemaMode.CREATE)
    finally:
        half.close()

    # Active transaction bypasses single-tx.
    in_tx = sqlite_connection.connect(tmp_path / "in_tx.sqlite")
    try:
        in_tx.execute("BEGIN")
        assert sqlite_support._try_apply_fresh_database(in_tx) is False
        in_tx.rollback()
    finally:
        in_tx.close()


def test_fresh_store_open_runs_no_alter_table_or_drop_statements(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    traced_sql: list[str] = []
    real_connect = sqlite3.connect

    def tracing_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(traced_sql.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracing_connect)
    db_path = tmp_path / "traced_fresh.sqlite"

    async def open_and_query() -> int:
        store = SQLiteSessionStore(db_path)
        try:
            await store.list_sessions(SessionQuery(limit=1))
            return sqlite_support.read_schema_state(store._connection).revision
        finally:
            await store.close()

    revision = asyncio.run(open_and_query())
    assert revision == schema.LATEST_REVISION
    assert traced_sql
    leading_verbs = [" ".join(sql.lstrip().upper().split()[:2]) for sql in traced_sql]
    alter_or_drop = [
        sql
        for sql, lead in zip(traced_sql, leading_verbs, strict=True)
        if lead.startswith("ALTER TABLE") or lead.startswith("DROP ")
    ]
    assert alter_or_drop == []


def test_packaged_snapshot_matches_latest_revision_and_stale_snapshot_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packaged = sqlite_schema_snapshot.load_sqlite_schema_snapshot()
    assert packaged is not None
    assert packaged.revision == schema.LATEST_REVISION

    stale = sqlite_schema_snapshot.SQLiteSchemaSnapshot(
        revision=schema.LATEST_REVISION - 1,
        statements=packaged.statements,
        rows=packaged.rows,
    )
    monkeypatch.setattr(sqlite_schema_snapshot, "load_sqlite_schema_snapshot", lambda: stale)

    db_path = tmp_path / "stale_fallback.sqlite"
    connection = sqlite_connection.connect(db_path)
    try:
        assert sqlite_support._try_apply_fresh_database(connection) is False
        sqlite_support.reconcile_schema(connection, schema.SchemaMode.CREATE)
        assert sqlite_support.read_schema_state(connection).revision == schema.LATEST_REVISION
    finally:
        connection.close()
