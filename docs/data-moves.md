# Data moves

Migrations change schemas: `cayu storage migrate` for Cayu's tables, Alembic for an
application's own (`cayu guide applications#application-tables`). Moving data, such as
copying records from an older store into new tables or reshaping rows, is a data move:
`cayu.data_moves`.

## A move

A `DataMove` is a name and four plain callables. Each is ordinary application code you can
call and test on its own.

```python
from cayu.app_database import lock
from cayu.data_moves import DataMove, SourcePage, StepOutcome, StepResult

from database.models import Invoice
from database.session import session


def read(cursor: str | None, limit: int) -> SourcePage[dict]:
    rows = old_store.invoices(after=cursor, limit=limit)
    return SourcePage(rows, rows[-1]["id"] if len(rows) == limit else None)


def apply(row: dict, *, dry_run: bool) -> StepResult:
    with session() as db, db.begin():
        lock(db, f"invoice:{row['id']}")
        existing = db.get(Invoice, row["id"])
        if existing is None:
            if not dry_run:
                # The app bumps `revision` on its own writes; `moved_revision` is the
                # revision this move left the row at.
                db.add(Invoice(id=row["id"], total=row["total"], revision=1, moved_revision=1))
            return StepResult(StepOutcome.CREATED)
        if existing.revision != existing.moved_revision:
            return StepResult(StepOutcome.CONFLICT, "changed in the app since it was moved")
        if existing.total == row["total"]:
            return StepResult(StepOutcome.UNCHANGED)
        if not dry_run:
            existing.total = row["total"]
            existing.revision = existing.moved_revision = existing.revision + 1
        return StepResult(StepOutcome.UPDATED)


def verify(*, dry_run: bool) -> list[str]:
    return [] if dry_run or counts_match() else ["invoice counts differ"]


INVOICES = DataMove("invoices", read, key=lambda row: row["id"], apply=apply, verify=verify)
```

- `read(cursor, limit)` returns up to `limit` items after `cursor`, and the cursor of the next
  page, or `None` after the last.
- `key(item)` names the item in the report.
- `apply(item, dry_run=...)` moves one item and returns its `StepOutcome`: `CREATED`,
  `UPDATED`, `UNCHANGED`, `SKIPPED` or `CONFLICT`. It must be idempotent, so a rerun answers
  `UNCHANGED` for what an earlier run moved. When the target row exists and the application
  has changed it since, it answers `CONFLICT` and leaves the row alone. With `dry_run=True` it
  decides the same way and writes nothing. A step that raises is reported as `FAILED`.
- `verify(dry_run=...)`, optional, runs after the last page and returns the problems it finds.

## Running it

Declare the project's moves by name in `pyproject.toml`:

```toml
[tool.cayu.data_moves]
invoices = "moves.invoices:INVOICES"
```

```sh
uv run cayu data-move run invoices --dry-run
uv run cayu data-move run invoices --json
uv run cayu data-move run moves.other:OTHER   # a module:name works too
```

The target is a declared name, or the `module:name` of a `DataMove` or of a function
without arguments that returns one. Nothing is imported until a move is used. The report
counts each outcome and lists the conflicts, failures and skips. It exits 0 when every page
was read with no conflict, failure or verify problem, and 3 otherwise. A failing item is
reported and the run goes on; `--stop-on-failure` stops at the first one instead. The report
then names it as `stopped_by` and leaves its page uncounted, since going on moves that page
again.
`--max-items` stops at a page boundary. A run that stops reports `resume_after`; pass it as
`--after` to go on. Because every step is idempotent, a rerun from the start is also safe.

## Run records

Each `cayu data-move run` is recorded as it goes: once before the first page, after every page
and at the end. The record holds the run's options, its report so far and the cursor to go
on from. When the process stops mid-run (a deploy, a crash, a host that went to sleep), or
when `--max-items` or `--stop-on-failure` stopped the run, the record says where it got to:

```sh
uv run cayu data-move runs                       # newest first
uv run cayu data-move runs --run-id RUN --json   # one whole record
uv run cayu data-move resume moves.invoices:INVOICES            # the newest open run
uv run cayu data-move resume moves.invoices:INVOICES --run-id RUN
```

`resume` goes on from the record with the options the run started with, adding to the same
counts. A page that was being moved when the process stopped is moved again. Its steps are
idempotent, so they answer `UNCHANGED`, and the counts include that page twice. Run one move
at a time: the record doesn't stop two processes from running the same move at once.
`--no-record` runs without one.

Records are one JSON file per run in `CAYU_DATA_VOLUME/data-moves` when the host has a data
volume, so `cayu cloud data ls data-moves` and `cayu cloud data cat data-moves/RUN.json`
read them on a Cayu Cloud Agent. Without a data volume they go in the project's
`data/data-moves`; `--runs-dir` picks another directory. Code that keeps records elsewhere
passes its own `DataMoveRunStore` (`save`, `get` and `list_runs`) to
`cayu.data_move_runs.run_recorded` and `resume_recorded`.

## Where it runs

The move connects wherever its own code does, usually `CAYU_DATABASE_URL`. So the same
command runs on a laptop, against a scratch database in CI, or as part of the deploy step
that migrates the application's tables. Python code can call
`run_data_move(move, dry_run=..., page_size=..., after=..., max_items=...)` directly and
read the `DataMoveReport` it returns.

## All or nothing

A `DataMove` keeps each item by itself, so a run that stops halfway leaves half of the rows. Use
a `WholeDataMove` when that must not happen: it fills tables of the
[application database](app-database.md) in one transaction, checks them there, and commits only
when the check finds nothing.

```python
from cayu.app_database import AppDatabase, app_database_url
from cayu.whole_data_moves import WholeDataMove, run_whole_data_move


def copy(old, connection) -> None:
    for author in old.authors():
        connection.execute(
            "INSERT INTO app.authors (id, name) VALUES (%s, %s)", (author.id, author.name)
        )


def verify(old, connection) -> list[str]:
    row = connection.execute("SELECT count(*) AS found FROM app.authors").fetchone()
    expected = old.count_authors()
    return [] if row["found"] == expected else [f"authors: {row['found']} instead of {expected}"]


with AppDatabase(app_database_url()) as database:
    move = WholeDataMove(
        name="library",
        target=lambda: database,
        tables=("authors",),
        source=open_old_library,
        copy=copy,
        verify=verify,
    )
    report = run_whole_data_move(move, dry_run=True)
```

- `source` is a function that returns a context manager. It is entered once, so `copy` and
  `verify` read the same thing. Open one snapshot in it when the source can change, such as a
  `REPEATABLE READ` transaction.
- `copy(source, connection)` writes through the driver's connection, `psycopg` or `sqlite3`.
- `verify(source, connection)` returns the problems it finds. It can only read: a write in it
  fails.
- `tables` are all the tables that `copy` fills, parents before the tables that refer to them.
  Foreign keys are checked after the copy, before `verify`.
- Neither function may commit or roll back. The database refuses a commit from inside them, so
  half of a copy is never kept.

The tables must be empty. With `replace=True` their rows are deleted first, in the same
transaction. After the copy, identity columns, `serial` columns and numeric defaults that take a
sequence go on after the highest copied number. Triggers of the tables run as for any other write.

On PostgreSQL the role owns the tables' sequences and needs the right to create a table in the
schema. While a move runs, nobody else gets a number from those sequences.

### What is undone and what is refused

A rollback takes back the rows. This is what happens to everything else, in a dry run and in a move
that fails. A move that is refused changes nothing.

| | PostgreSQL | SQLite |
| --- | --- | --- |
| Rows of any table that the copy writes, listed or not | Undone | Undone |
| Numbers from a sequence that a listed column's default names, `setval` too | Undone | Undone (`AUTOINCREMENT`) |
| Numbers from any other sequence, such as one that a trigger, a function or `nextval('x'::text)` asks | **Skipped**: they are not given out again | None there |
| A sequence with `CACHE` above 1 on a listed column | Refused: an open connection may hold numbers that the copied rows use. The message has the statement that sets it to 1 | None there |
| `replace` and a foreign key from an unlisted table, to a listed one or to any partition above or below it | Refused, with the table's name | Refused |
| `replace` and an unlisted table that inherits from a listed one | Refused | None there |
| `replace` and the partitions of a listed table | Deleted with it, and undone with it | None there |
| `replace` and a trigger or rule that the delete sets off | Refused, unless disabled: what it writes can't be seen beforehand | Refused when it writes to an unlisted table |
| Triggers and rules that the copy sets off | Run. What they write in this database is undone | Run, and undone |
| Views, foreign tables and virtual tables among the listed ones, or foreign partitions of one | Refused | Refused |
| Rows that row-level security hides from the role | Refused | None there |
| Generated columns | Computed by the database, undone | Computed by the database, undone |
| Materialized views | Undone when the copy refreshes one. The move doesn't: refresh them afterwards | None there |
| Large objects | Those that the copy makes are undone. `replace` doesn't delete the ones that its rows named | None there |
| `NOTIFY` | Sent only when the move is kept | None there |
| Foreign keys that were broken before the move | Can't be, unless enforcement was off | Left as they are, and they hide no new one |
| What a function does outside this database: a file, a program, another server | **Stays** | **Stays** |

An `UNLOGGED` table is emptied by PostgreSQL after a crash, also when the move was kept.

### What became of a run

`report.outcome` says what the database kept, and `report.clean` is true for a move that was kept
and for a dry run in which everything matched.

| `report.outcome` | What it means | What to do |
| --- | --- | --- |
| `KEPT` | All rows are there | Nothing |
| `UNDONE` | Nothing was kept. `verify_problems` or `reason` says why, except after a clean dry run | Fix that and run it again |
| `UNKNOWN` | The connection was lost while committing, and the database couldn't be asked, or the one that answered can't be shown to be the same | `settle_whole_data_move(move, report.run_id, database=report.database)` |
| `UNKNOWN` with `report.ended_itself` | `copy` or `verify` ended the transaction and may have written outside it | Look at the tables, correct the function, run with `replace=True` |

Each run that is kept leaves a row in the table `cayu_data_moves`, beside the application's
tables and written in the same transaction. That is how a lost answer is settled: the row is there
or it isn't. A step that raises `psycopg.Rollback` is undone and reported as `UNDONE`. `run_migrations` leaves the table alone. A migration environment that doesn't use it
must skip the table in its own `include_name`, or autogenerate drops it.

- `settle_whole_data_move` waits until the run has ended, and so does another run. Pass
  `waiting=` a function that tells the person so; it is called before the wait.
  On SQLite the wait is for the file: it ends with SQLite's busy timeout and `database is
  locked`, and `waiting` isn't called. Ask again once the run has ended.
- Ctrl-C and a cancel end a run without a report. Pass a `run_id` of your own, a new one for each
  run, to settle such a run.
- `report.database` says which database the run reached. Pass it as `database=` when the target may
  have changed since: another database that doesn't have the run then answers `UNKNOWN`. So does
  every database when `report.database` is `None`, because the server didn't say which one it is.
  Leave `database` out only when you know that it is the right one.
- `UNDONE` is final. A run that isn't in the database may not have begun yet, so
  `settle_whole_data_move` writes the answer into `cayu_data_moves`, and that run is then refused.
- It asks the database that `target` names, which must be the one the run wrote to, on its
  primary server. A replica is refused, since it may not have the commit yet. After a failover
  that lost the commit the answer is `UNDONE`, and that is right: the rows are gone too.

### While a server runs

A server on the same tables needs no setting and asks nothing. The database's own locks decide:

| The server | What it sees |
| --- | --- |
| Reads while a move runs, whether it started before or during the move | The rows from before, until the move is kept; then all of the new ones |
| Writes to a listed table while a move runs | On PostgreSQL the write waits for the end of the move. On SQLite any write to the file waits as long as SQLite's busy timeout, then raises `database is locked`: send it again |
| Has a write open when a move begins | The move waits for it, and calls `waiting` first |
| Has read before the move and writes afterwards what it worked out from that | On PostgreSQL both happen, without an error: an old value is on top of the new rows. On SQLite too, when it read in an earlier transaction; in the same one its write raises `database is locked`. See below |
| Starts after a move with an unknown outcome | All of the move or nothing of it. It can serve; `settle_whole_data_move` tells which |

Stop the server for the move when it writes from what it read earlier. That is the only way that
also covers a server that reads in one transaction and writes in a later one.

When it reads and writes in the same transaction, the database can stop it:

- On PostgreSQL, begin `copy` with the lock that also keeps readers out:

  ```python
  connection.execute("LOCK TABLE app.authors, app.books")  # all of the move's tables
  ```

  It waits for every transaction that has read these tables. From then on readers wait for the
  end of the move, not only writers, also in a dry run. When a transaction that has read them
  wants to write, each waits for the other, and PostgreSQL ends one with `deadlock detected`: the
  server's transaction, which it can send again, or the move, which is then undone and can run
  again.

  Don't take this lock when `source` reads the move's own tables through another connection: the
  move would wait for its own source, without an end and without an error. Stop the server instead.
- On SQLite nothing is needed. A transaction that has read before the move can't write after it:
  SQLite refuses with `database is locked`. The move waits for an `AppDatabase.transaction()`,
  because that takes the file's write lock at its start, also for a block that only reads.

What a server keeps in memory, such as a cache of these tables, is its own to refresh after a
move.

### With the command

Declare the move like any other, or name it as `module:name`:

```sh
uv run cayu data-move run library --dry-run
uv run cayu data-move run library                 # --replace empties the tables first
uv run cayu data-move runs
uv run cayu data-move settle library --run-id RUN
```

`run` prints the run's id before it begins. `run` and `settle` exit with 0 when the move was kept,
or a dry run was clean, with 3 when nothing was kept, and with 4 when that isn't known. A command
that couldn't start exits with 2. There is nothing to `resume`.

The run is recorded in `whole/RUN.json` in the folder of the other [run records](#run-records):
before the source opens, again before the first write, and at the end. Without the first two
nothing is written to the database. When the last one can't be written, the command still prints
the outcome. A run whose process died, or that was stopped with Ctrl-C, stays in `runs` as
"no outcome recorded; it may still be running".

`settle` finds out what became of it, and waits for a run that is still going. **It writes** when
the answer is "undone": into `cayu_data_moves`, so that the run can't begin any more, and into
`whole/RUN.settled.json` beside the record.

| What `settle` finds | What it answers |
| --- | --- |
| The run's record has its outcome | That outcome, also when an earlier `settle` said something else. The database isn't asked |
| The database has the run's finished marker | Kept, whichever database it is and also without a record |
| The run had not reached its database yet | Undone. If it is still opening its source, it is refused when it gets there |
| No marker, in the database that the record names | Undone |
| No marker, in another database, also another file at the same path, or nobody can tell because the server doesn't say which one it is | Not known. With `--this-database` a person says that it is the same one, moved or restored: undone, and the record notes that, with both databases |
| No marker and no record, for example because a person deleted it | Not known |
| A database that can't be asked, a replica, a SQLite file that the run still holds after SQLite's busy timeout, or a step that ended the transaction itself | Not known |

A step that ends the transaction itself and whose process then dies leaves nothing to see it by, so
`settle` calls that run undone. What the step wrote outside the transaction is still there.

The record names a PostgreSQL database by its server's system identifier, its own id, its name and
the schema, and a SQLite one by its file: the path, the device and the inode. A file that was
restored, or whose disk was mounted again, can therefore count as another one, and a run that it
doesn't have is then "not known" until you say `--this-database`.

The record has no address. A login in a URL and what looks like a password, a token or a key are
replaced with `[REDACTED]` in the record and the output, and of a driver's error only the message
is kept, without the rows it quotes. The problems that `verify` returns are kept as you wrote
them, so name a row by its id, not by what is in it.

`cayu data-move runs --json` has these runs in `whole_runs`, beside `runs`. The routes below move
item by item: they refuse a `WholeDataMove` and don't list its runs. On a Cayu Cloud Agent
`cayu cloud data cat data-moves/whole/RUN.json` reads a record.

## On a deployed Agent

A Cayu Cloud Agent runs its declared moves itself, with its own database and secrets:

```sh
cayu cloud data-move run invoices --application acme-orders --dry-run
cayu cloud data-move runs --application acme-orders
cayu cloud data-move runs --run-id RUN --application acme-orders
cayu cloud data-move resume invoices --application acme-orders
```

`cayu serve` mounts the routes for `[tool.cayu.data_moves]` under its API path
(`/api/data-moves`, `cayu.server.data_moves`), behind the server's own authentication; a
server without authentication (`--dev`) refuses them. The CLI reaches them with the Agent's
Developer dashboard login, as `cayu cloud data` does. `run` and `resume` start the run in the
Agent's web process, then read its record every two seconds until it stops (`--no-wait`
returns at once; `--wait-seconds` bounds the wait, and the run goes on after it). The
command exits 3, as `cayu data-move run` does, when the run stopped, wasn't clean or was
still running when the wait ended, and 0 when it was clean; `--no-wait` exits 0 once the run has
started. `run` and `resume` change the Agent, so like other changing `cayu cloud` commands
they check that the Agent belongs to the organization they act in (`--organization`). One run of a move goes at a time.

The run lives in the web process. When the process stops (a deploy, a restart, an Agent that
sleeps when idle), the run's record in the Agent's data volume keeps the cursor of its last
page, and `resume` goes on from it. Such a run reads as `stopped` once no process runs it,
so the routes assume the Agent has one web process. Keep the Agent awake for a long move, or resume it after.
An Agent whose release was built with a Cayu without these routes answers `unsupported`.
A maintained public service (`service_factory`) owns its routes, so it opts in itself: pass
the declared moves to `create_agent_service`, and they are served at
`{control_plane_path}/api/data-moves` behind the service's `operator_access`:

```python
from cayu.server import create_agent_service
from cayu.server.data_moves import declared_data_move_sources

service = create_agent_service(
    app,
    ...,  # the service's other arguments
    data_moves=declared_data_move_sources(),
)
```

Without it, `cayu serve` says the declared moves aren't served and how to serve them.
`data_move_router` can also be included in any other FastAPI app; mount it under that app's
Cayu API path so `cayu cloud data-move` finds `/data-moves` there.
