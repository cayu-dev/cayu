# The application database

`cayu.app_database` keeps an application's own tables beside Cayu's, with plain SQL. The same
code runs on the PostgreSQL database a deployment uses and in a SQLite file on a laptop. It
needs no ORM, and every part works alone.

```python
from pathlib import Path

from cayu.app_database import AppDatabase, AppRevision, app_database_url, lock

REVISIONS = [
    AppRevision("CREATE TABLE app.orders (id TEXT PRIMARY KEY, state TEXT NOT NULL)"),
    AppRevision("ALTER TABLE app.orders ADD COLUMN note TEXT"),
]

db = AppDatabase(app_database_url(Path(__file__).parent))


def open_order(connection) -> str:
    lock(connection, "order:42")
    row = connection.execute("SELECT state FROM app.orders WHERE id = '42'").fetchone()
    if row is not None:
        return row["state"]
    connection.execute("INSERT INTO app.orders (id, state) VALUES ('42', 'open')")
    return "open"


db.migrate(REVISIONS)  # In a deploy step, or before a local start.
state = await db.run(open_order)
```

| Piece | What it does |
| --- | --- |
| `app_database_url(project_root=None, *, direct=False, sqlite_path=None)` | The address of the application's tables |
| `AppDatabase(url)`, `AppDatabase(pool=...)` | The database; `schema="app"` names where the tables live |
| `db.transaction()` | One transaction, on the driver's own connection |
| `await db.run(work)` | `work(connection)` in one transaction, in a worker thread |
| `db.migrate(revisions)` | Applies the revisions the database doesn't have yet |
| `lock(connection, key)`, `try_lock(connection, key)` | One transaction at a time on a key |
| `SharedDatabase(open_database)` | One database for the process, opened at the first call |
| `db.close()` | Refuses new transactions and closes the connections; call it at shutdown |

A transaction's connection, cursors and unread results end with its block: read rows inside it.
On PostgreSQL the driver's connection goes back to its pool, so don't keep it: a kept one, or a
named cursor that was closed and is run again, would reach the transaction of its next user, and
not every such use is refused. When a block leaves a named cursor, a stream, a copy or a pipeline
open, the connection is closed instead, and the pool opens another.

An object belongs to the process that made it (see [After a fork](#after-a-fork)).

An application keeps one for its whole process, because each has its own connections:
`database = SharedDatabase(lambda: AppDatabase(app_database_url(root)))` in a module, and
`database()` where it is needed. Every thread gets the same object, also when many ask at once.
Nothing is read or opened before the first call. After `database.close()` the next call opens
another, a forked process opens its own, and the end of the process closes it.

## Which database

`app_database_url` reads the variables Cayu's stores read:

- `CAYU_DATABASE_URL` names PostgreSQL: that database. With `direct=True`,
  `CAYU_DATABASE_DIRECT_URL` is preferred, which migrations need behind a pooling proxy. It is
  another way to the same server: when the tables are in a SQLite file, it raises.
- It isn't set: `data/cayu-app.db` in `project_root`.
- `sqlite_path` is for a project that keeps Cayu's own file somewhere else: the tables' file is
  beside that one.
- It names a SQLite file: a file beside that one, so `state.db` gives `state-app.db`.
- Without `project_root`, anything but PostgreSQL raises. Use this where a local file would be
  a mistake.

`AppDatabase` takes a `postgresql://` URL with any parameters the server's client library knows,
or an absolute `sqlite:///` URL without parameters. It refuses a relative path and `:memory:`; a
test uses a file in a temporary folder. SQLite is also refused under `CAYU_REQUIRE_POSTGRES=1`.
PostgreSQL needs `cayu[postgres]`.

With a URL the object has a pool of its own, of at most `CAYU_DATABASE_POOL_MAX` connections and
apart from the pool of Cayu's stores. With `pool=` it uses your `psycopg_pool.ConnectionPool`,
with that pool's row type and isolation level, and never closes it. When every connection is
in use, a transaction waits as long as psycopg's pool does and then raises its `PoolTimeout`.

## What each database guarantees

| | PostgreSQL | SQLite |
| --- | --- | --- |
| A transaction | `READ COMMITTED`, or what your `pool=` chose; many at once | `BEGIN IMMEDIATE`; one at a time per file, reads included |
| `lock` | Waits for the key, holds it until the transaction ends | Adds nothing: the transaction already holds the file |
| `try_lock` | `False` when another transaction holds the key; never waits | Always `True` |
| The process dies | Undone; the server frees the lock once it sees the connection gone | Undone; the next transaction starts at once |
| The connection drops | Undone, and the driver's error is raised | There is no connection to a server |
| The connection drops during `COMMIT` | `CommitOutcomeUnknown` | `CommitOutcomeUnknown` when the disk fails there |

On SQLite, transactions of one `AppDatabase` queue. Another process, or another object on the
same file, waits five seconds and then gets "database is locked", with nothing run. A slow
reader therefore blocks everybody: read what you need and leave the block. Each transaction
opens the file and closes it again, so fetch rows inside the block.

A lock protects writes made on its own connection. If that connection is lost, the lock is free
at once and those writes are undone, but a file or a request sent meanwhile is not.

`lock` and `try_lock` need `READ COMMITTED` and refuse a stronger level, because there every read
sees the state from before the wait. A `pool=` keeps the level it, its role or its server chose,
because an application that chose `SERIALIZABLE` relies on it; such an application leaves the
lock out and runs the transaction again after a serialization failure. `migrate` always runs at
`READ COMMITTED`.

Nothing is retried once your code has run. `CommitOutcomeUnknown` means the transaction was kept
whole or not at all: read what it would have written before running it again.

`TransactionBroken` means the block didn't end as one transaction. Either it ended the
transaction itself, with `COMMIT` or `executescript`, or it caught an error after which
PostgreSQL keeps nothing. For a statement that may fail on PostgreSQL, use
`with connection.transaction():` inside the block.

psycopg's `Rollback`, raised in a `db.transaction()` block, undoes the block and ends it without an
exception. Work given to `db.run` that raises it is undone too, and `db.run` raises
`AppDatabaseError`: a result always means that the work was kept. A revision that raises it fails.

Cayu tells the transaction it began from a later one by a savepoint, `cayu_app_transaction`,
that it sets first and releases before the commit. A replacement goes unnoticed only when the
block sets a savepoint of that name itself. On PostgreSQL the savepoint adds no round trip, but a
transaction that writes uses one more transaction id, and `SET TRANSACTION` can't change the
isolation level inside the block: set it on the pool. Savepoints of your own work as usual. Read a
psycopg stream to its end, or close it: a block that leaves a query running is undone and raises.

A thread has one transaction at a time on a database. Opening a second one raises, through
another object too, because on SQLite it would wait for itself. Pass the connection on instead,
and don't keep a transaction open across an `await`.

A thread can't be stopped. When the caller of `run` is cancelled, it waits for the transaction
to end and then raises the cancellation. A note on the exception tells a person how the
transaction ended. Code that needs to know reads the database.

## Revisions

`migrate` runs each revision in a transaction of its own and records its number, its place in
the list, in `app.schema_revisions`. It returns the numbers it applied. `history=` names another
table, for a second list in the same schema.

- A revision that fails is undone; earlier ones stay. After a lost connection or a killed
  process, run `migrate` again.
- Processes that start together take turns, and the later ones find nothing to do. On SQLite a
  revision that takes longer than five seconds makes the others fail with "database is locked".
- A database with more revisions than the list raises `SchemaTooNew`. Pass `allow_newer=True` to
  run an older release against tables a newer one only added to.
- A gap in the recorded numbers is damage and is refused.
- **Only the count is compared.** Append to the list. A revision that was changed, reordered or
  removed after it ran is not noticed.
- On PostgreSQL a change waits for a table's lock as long as `cayu storage migrate` does. The
  schema is created only when it is missing, so a role without that right can use one it was
  given.
- A new schema named like the role would become the role's default schema, and Cayu's stores
  would look for their tables there. `migrate` refuses to create it. A schema that exists is
  used as it is, even when it is the default one: that changes nothing for Cayu.

A step is a script or a function that gets the connection. Give `postgres=` or `sqlite=` where the
two differ, and `""` where one needs nothing. A step must not end its transaction: that raises,
and what it committed stays. So `CREATE INDEX CONCURRENTLY` and `VACUUM` can't be revisions.
SQLite doesn't enforce foreign keys while a revision runs, so a table can be rebuilt; a revision
that leaves rows pointing nowhere is undone.

The rows that point nowhere are compared before and after it, not counted:

- A revision that repairs some of them, or leaves them as they were, passes. One that breaks another
  row is undone, however many it repairs.
- A row is known by its table, its primary key, and the foreign key as declared, with its values. So a
  table can be rebuilt with new row ids. Without a primary key a row is known by its row id.
- When a table with such rows gets another name, or their key or value changes, they can't be told
  from new ones. The revision is undone, and the error describes both. Repair or delete those rows
  in an earlier revision.

Alembic's migrations are checked the same way, all of one `upgrade` together.

## SQL that runs on both

The SQLite file is attached under the schema's name, so `app.orders` works on both, and creating
a table without the schema fails instead of losing it. Don't attach a second file and expect one
transaction to cover both: SQLite doesn't promise that here.

These differ, and nothing translates them:

| | PostgreSQL | SQLite |
| --- | --- | --- |
| Parameters | `%s` | `?` |
| An index | `CREATE INDEX i ON app.orders (state)` | `CREATE INDEX app.i ON orders (state)` |
| A foreign key | `REFERENCES app.orders (id)` | `REFERENCES orders (id)` |
| Only here | `JSONB`, arrays, `FOR UPDATE`, changing a constraint | |
| Rows | `dict` (or your `pool=`'s row type) | `sqlite3.Row` |

With `AppDatabase(url)`, read columns by name (`row["col"]`) or call `dict(row)`, which works on
both. For the same behavior with `pool=`, configure the psycopg pool with
`kwargs={"row_factory": psycopg.rows.dict_row}`; its default rows are tuples. With the row types
used by `AppDatabase(url)`, don't use positions (`row[0]`), unpacking, `tuple(row)`, `row.get(...)`,
or `"col" in row` directly on a row: on PostgreSQL `row[0]` raises `KeyError` and unpacking or
`tuple(row)` gives column names instead of values; on SQLite `row.get(...)` raises `AttributeError`
and `"col" in row` checks values instead of column names.

`db.backend` says which one is in use.

## After a fork

A forked process gets copies of its parent's objects, and none of its transactions:

| In the forked process | What happens |
| --- | --- |
| `SharedDatabase` | The next call opens a database for this process |
| An `AppDatabase` from before the fork | `transaction()`, `run` and `migrate` raise `AppDatabaseError`; `close()` does nothing. The same for its SQLAlchemy engine |
| The connection of a block it was forked in | Every statement fails. Leaving the block neither commits nor undoes anything: the parent's block does |
| A key the parent has locked | Not held here; `lock` waits for the parent as for anyone |
| A SQLite file on which any thread of the parent had a transaction open | `transaction()` raises, also after the parent's transaction has ended: SQLite can't use the file again in such a process |
| A listener on an engine | It stays with that engine: add it to the new one |

The parent goes on as before, whatever the forked process does, and closing in one doesn't close
in the other. A process started by `spawn` or `forkserver` has none of this. A pool of your own is
yours to open again after a fork.

Fork before starting other threads, or start the process with `spawn` or `forkserver`.
Cayu's own locks and its pool's never keep a forked process waiting. The system libraries under
them have locks too, for looking up the server's name for example, and one that another thread
held at the fork may stay held in the forked process. Then every call there fails with
`psycopg_pool.PoolTimeout` after 30 seconds, while the parent goes on. Calling again doesn't
help: end that process and start a new one.

## SQLAlchemy

`cayu.app_database.sqlalchemy` puts SQLAlchemy on an `AppDatabase`. It needs `cayu[sqlalchemy]`,
and plain SQL works beside it. Give the models' `MetaData` the schema's name.

```python
from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from cayu.app_database import lock
from cayu.app_database.sqlalchemy import create_app_engine, run_in_thread


class Base(DeclarativeBase):
    metadata = MetaData(
        schema="app",
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "fk": "fk_%(table_name)s_%(column_0_N_name)s",
        },
    )


sessions = sessionmaker(create_app_engine(db), expire_on_commit=False)


def open_order(session: Session) -> None:
    lock(session, "order:42")
    if session.get(Order, "42") is None:
        session.add(Order(id="42", state="open"))


await run_in_thread(sessions, open_order)
```

Without async code, SQLAlchemy's own block does the same work:

```python
with sessions() as session, session.begin():
    open_order(session)
```

**This block can lose everything without an error.** When a flush fails inside it and the code
catches that error, SQLAlchemy has undone the whole transaction, and the block still ends as if
it had worked. `run_in_thread` raises `PendingRollbackError` there, so prefer it. In a block of your
own, let the error of a flush leave the block, or put what may fail in
`with session.begin_nested():`.

`db` begins and ends every transaction of the engine, so all that is said above holds: one
transaction for each thread, its isolation level, `lock`, `TransactionBroken` and
`CommitOutcomeUnknown`. The engine has no pool or isolation level of its own to set, and no
two-phase transactions: an `isolation_level`, `postgresql_deferrable` or two-phase call raises.
`postgresql_readonly=True` works, on the engine or on a connection. Names are the same on both databases: `Base.metadata.create_all`,
reflection and foreign keys use `app`. The differences between SQL dialects stay SQLAlchemy's.

A session holds the thread's transaction from its first statement until it commits, rolls back
or closes, and on SQLite that holds the file. These endings are its own:

- `session.commit()` and `session.rollback()` end the transaction and free its locks. The next
  statement begins another one. Inside `with session.begin():` and `run_in_thread`, SQLAlchemy
  refuses that statement.
- Reading an object after a commit loads it again, which begins a transaction. With
  `expire_on_commit=False` it doesn't. After the session is closed, an expired object raises.
- A flush that fails undoes the whole transaction, on both databases, also when the code catches
  the error (see above).
- `with session.begin_nested():` is for something that may fail while the rest goes on.
- A connection of the engine is one transaction, open from `connect()`. After its commit, take a
  new one. Its cursors and unread results end with it.
- After a statement such as `COMMIT` or `ROLLBACK` the next one raises `TransactionBroken`,
  because it would be kept by itself.
- A session belongs to one thread at a time, as SQLAlchemy says; nothing here checks that. Close it:
  one that is only dropped is undone when Python collects it.
- `AsyncSession` needs an async driver and refuses this engine. From async code use
  `run_in_thread`.

SQLite keeps no time zone. A `DateTime(timezone=True)` column is stored there in UTC and comes back
in UTC, so a time compares equal on both databases. A time without a zone is taken as UTC.

## Alembic

`cayu.app_database.alembic` runs Alembic's migrations on an `AppDatabase`. It needs
`cayu[alembic]`. This is a whole `migrations/env.py`:

```python
from pathlib import Path

from alembic import context

from cayu.app_database import AppDatabase, app_database_url
from cayu.app_database.alembic import run_migrations
from my_app.models import Base

with AppDatabase(app_database_url(Path(__file__).parents[1], direct=True)) as database:
    run_migrations(context, database, Base.metadata)
```

`alembic upgrade`, `downgrade`, `check`, `revision --autogenerate` and `upgrade --sql` work as
usual, and look only at the application's schema. The version table is `app.alembic_version`.

- All revisions of one command run in one transaction. When one fails, or the process dies, none
  of them is kept, nor a schema or a version row.
- Processes that start together take turns, as with `migrate`, and wait as long for a table's
  lock. On SQLite one that waits longer than five seconds gets "database is locked".
- `autocommit_block()` is refused, because it would keep half of the command, also in a script of
  `upgrade --sql`. A revision that sends `COMMIT` or `ROLLBACK` raises `TransactionBroken` and
  isn't recorded; what it committed stays.
- Autogenerate writes changes in `batch_alter_table`, which SQLite needs to rebuild a table and
  PostgreSQL runs as plain `ALTER`. A batch can change only a constraint that has a name, so set
  a `naming_convention`. Foreign keys are checked after the revisions, as with `migrate`.
- The schema may not be the role's default one, even when it exists: Alembic couldn't tell it from
  the schema with Cayu's tables.
- More keyword arguments of `run_migrations` go to Alembic's `context.configure`. Your
  `include_name` and `include_object` leave out more within the schema. An option that would change
  the schema, the version table's schema or the transaction raises `ValueError`.

Autogenerate writes a revision that runs on both databases:

- It raises when PostgreSQL would refuse or cut a name: two tables, indexes or unique constraints
  of the schema with one name, or a table, column or name of your own longer than 63 bytes.
  SQLite takes them all, so the deploy would be the first to fail. Every column belongs in the
  convention's names (`column_0_N_name`), or two constraints that start with one column collide.
  A name the convention makes too long is shortened on PostgreSQL, the same way each time.
- The defaults `sa.true()`, `sa.false()` and `sa.func.now()` are written as they are in the
  models, not in the SQL of the database at hand. Another default is yours to check.
- Set the convention with the first table. On tables that PostgreSQL has named itself, the next
  revision would drop their constraints and add them again.

`migrate` and Alembic keep separate histories, and moving an application from one to the other
is not covered here: choose one for a schema.
