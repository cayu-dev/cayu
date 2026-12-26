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


def open_order(connection) -> bool:
    lock(connection, "order:42")
    if connection.execute("SELECT 1 FROM app.orders WHERE id = '42'").fetchone():
        return False
    connection.execute("INSERT INTO app.orders (id, state) VALUES ('42', 'open')")
    return True


db.migrate(REVISIONS)  # In a deploy step, or before a local start.
opened = await db.run(open_order)
```

| Piece | What it does |
| --- | --- |
| `app_database_url(project_root=None, *, direct=False)` | The address of the application's tables |
| `AppDatabase(url)`, `AppDatabase(pool=...)` | The database; `schema="app"` names where the tables live |
| `db.transaction()` | One transaction, on the driver's own connection |
| `await db.run(work)` | `work(connection)` in one transaction, in a worker thread |
| `db.migrate(revisions)` | Applies the revisions the database doesn't have yet |
| `lock(connection, key)`, `try_lock(connection, key)` | One transaction at a time on a key |
| `db.close()` | Refuses new transactions and closes the connections; call it at shutdown |

An object belongs to the process that made it: open it after a fork, as with Cayu's stores.

## Which database

`app_database_url` reads the variables Cayu's stores read:

- `CAYU_DATABASE_URL` names PostgreSQL: that database. With `direct=True`,
  `CAYU_DATABASE_DIRECT_URL` is preferred, which migrations need behind a pooling proxy. It is
  another way to the same server: when the tables are in a SQLite file, it raises.
- It isn't set: `data/cayu-app.db` in `project_root`.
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

`db.backend` says which one is in use.
