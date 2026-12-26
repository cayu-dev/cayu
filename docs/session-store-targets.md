# Session-store targets

Cayu storage-aware CLI commands resolve one durable session store without
importing or constructing the application factory. The shared resolver applies
this precedence:

1. explicit `--sqlite PATH` or `--postgres DSN` options;
2. `CAYU_DATABASE_URL`;
3. `[tool.cayu.session_store]` in the nearest applicable `pyproject.toml`;
4. the exact `data/cayu.db` file under that project root, when it exists;
5. an actionable missing-configuration error.

`--sqlite` and `--postgres` are mutually exclusive. An explicit option always
wins over the environment and project configuration, which keeps scripts and
cross-project inspection deterministic.

## Project configuration

Configure SQLite with an explicit typed table:

```toml
[tool.cayu.session_store]
backend = "sqlite"
path = "data/cayu.db"
```

Relative paths resolve from the directory containing `pyproject.toml`, not the
caller's current working directory.

Without a `session_store` table, Cayu recognizes only the exact
`<project>/data/cayu.db` convention. It does not search for alternate filenames
or create the file during resolution.

Configure Postgres by naming an environment variable:

```toml
[tool.cayu.session_store]
backend = "postgres"
env = "CAYU_DATABASE_URL"
```

Do not place a production DSN in `pyproject.toml`. Cayu reads the named variable
when the command runs. `postgres://` and `postgresql://` URLs are accepted.

## CLI workflow contract

Storage-aware commands that adopt this resolver can use a configured project
without a repeated selector. Their explicit `--sqlite` and `--postgres` options
inspect another store or override project settings without guessing from an
untyped value.

`CAYU_DATABASE_URL` can also select a store without changing project
configuration. It accepts a Postgres URL or an absolute SQLite URL such as
`sqlite:///srv/cayu/cayu.db`.

A Windows file is `sqlite:///C:/app/cayu.db`, and one on a share is
`sqlite:////host/share/cayu.db`. Escape spaces, `%`, `#` and `?` as in any URL (`%20`).

## Application stores

Application factories select their stores from the same variable with
`open_application_stores(configured_database_url(), sqlite_path=...)`, which parses
URLs with this resolver's implementation (`cayu.storage.targets`). Generated
projects keep `[tool.cayu.session_store]` pointed at the local SQLite file that
the factory uses without `CAYU_DATABASE_URL`, so the CLI and the app select the
same store for every combination of the variable and that section. Explicit
`--sqlite` and `--postgres` options still override both for one command.

| Variable | Read by | Effect |
| --- | --- | --- |
| `CAYU_DATABASE_URL` | App factories and the CLI | Postgres URL, or absolute SQLite URL. Unset selects the project's local SQLite file. A set but blank value is an error. |
| `CAYU_DATABASE_POOL_MAX` | `open_application_stores`, `open_agent_snapshot_store` and the project Evals store | Maximum connections per pool (default 5). The application's PostgreSQL session, task, knowledge, and (with `product_operations=True` or `agent_snapshots=True`) product operation and agent snapshot stores share one pool. `open_agent_snapshot_store` builds a snapshot store with its own pool. |
| `CAYU_DATABASE_DIRECT_URL` | `open_application_stores` | Optional Postgres URL for the task-admission `LISTEN` connection. `LISTEN` does not survive transaction pooling, so set it to a direct server address when `CAYU_DATABASE_URL` points at PgBouncer or a similar proxy. Pooled store traffic keeps using `CAYU_DATABASE_URL`. |
| `CAYU_DATABASE_MIGRATION_LOCK_TIMEOUT` | `cayu storage migrate` and Postgres stores opened with `SchemaMode.MIGRATE` | Longest wait, in whole seconds, for one lock in a migration transaction (default 30). A revision that waits longer, or deadlocks, rolls back and runs again, up to 5 attempts. `0` waits indefinitely. |
| `CAYU_REQUIRE_POSTGRES` | Every Cayu SQLite store | `1` makes SQLite stores raise at construction; `0` or unset changes nothing. Deployments set it so a missing `CAYU_DATABASE_URL` fails at startup. |

The application stores also include a durable budget ledger in the same
database (`ApplicationStores.budget_ledger`): a `SQLiteBudgetLedger` in the
SQLite file, or a `PostgresBudgetLedger` on the shared pool, so it adds no
connections. A `CayuApp` built on those stores' session store without its own
`budget_ledger` uses it, so budget reservations survive restarts. Pass
`CayuApp(budget_ledger=...)` to use another ledger, or
`open_application_stores(..., budget_ledger=False)` to build none.

They also include a durable event watcher store in the same database
(`ApplicationStores.event_watcher_store`): a `SQLiteEventWatcherStore` in the
SQLite file, or a `PostgresEventWatcherStore` on the shared pool, so it adds no
connections either. A `CayuApp` built on those stores' session store without its
own `event_watcher_store` uses it, so watcher cursors survive restarts and a
restarted `cayu serve` or worker does not deliver old events again. Pass
`CayuApp(event_watcher_store=...)` to use another store, or
`open_application_stores(..., event_watchers=False)` to build none and keep the
in-memory default.

They also include a notice store in the same database
(`ApplicationStores.notice_store`): a `SQLiteNoticeStore` in the SQLite file, or a
`PostgresNoticeStore` on the shared pool, so it adds no connections. A `CayuApp`
built on those stores' session store without its own `notice_store` uses it, so the
app's inbox notices and knowledge flags are kept. It raises nothing itself. Pass
`CayuApp(notice_store=...)` to use another store, or
`open_application_stores(..., notices=False)` to build none.

With a task store they also include a task step store in the same database
(`ApplicationStores.task_step_store`): a `SQLiteTaskStepStore` in the SQLite file, or a
`PostgresTaskStepStore` on the shared pool, so it adds no connections. A `CayuApp`
built on that task store without its own `task_step_store` uses it, so a task handler
saves its steps with `task_steps(app.task_step_store, task)`
([saved step results](triggering-runs.md#saved-step-results)). It is recorded beside the
task store, not the session store, because steps are keyed by task id. Pass
`CayuApp(task_step_store=...)` to use another store, or
`open_application_stores(..., task_steps=False)` to build none.

`open_application_stores(..., task_progress=True)` adds a task progress store the same
way (`ApplicationStores.task_progress_store`), so a handler of a `CayuApp` built on that
task store can call `report_task_progress(app, done=1)`
([task progress](triggering-runs.md#report-progress)).

`ApplicationStores.knowledge_store_for(scope)` builds another knowledge store
bound to `scope` in the same database, for an application that keeps several
knowledge namespaces with their own access scopes: a `SQLiteKnowledgeStore` in
the SQLite file, or a `PostgresKnowledgeStore` on the shared pool, so it adds no
connections and `connection_budget` is unchanged. Cayu enforces each store's
scope the way it enforces the application's own knowledge store: every operation
runs under it, and passing any other `access_scope` raises
`KnowledgeAccessDenied`. Any scope the application could bind to a store it built
itself is accepted; it need not lie within `knowledge_scope`. Each call builds a
new store, so build one per scope at startup. `ApplicationStores.close()` closes
them with the other stores.
`ApplicationStores.scoped_knowledge_stores` lists them in the order they were built;
registration with Cayu Cloud reports their shared knowledge
([Cloud inventory](cloud-inventory.md)).

A `CayuApp` built on these stores' session store that takes them in
`owned_resources`, as generated projects do, exposes them as
`app.application_stores`, so a worker, router or tool that is given only the app
can call `app.application_stores.knowledge_store_for(scope)` without a second
pool. The app closes them at shutdown; parts don't. It is `None` when the app
runs on stores it was given without that handover, so check before using it.

A PostgreSQL-backed application process therefore opens at most
`CAYU_DATABASE_POOL_MAX` pooled connections, one dedicated listener connection,
and, when `cayu serve` or `cayu check` assembles the project, the Evals store's
pool. The PostgreSQL application stores validate the schema; apply migrations
with `cayu storage migrate` as a deploy step.

Target resolution only identifies and validates the requested backend. It does
not search arbitrary directories, import an app factory, create a database, or
run migrations. Read-only commands open the resolved target under their own
non-mutating backend contract.

## Storage commands

`cayu storage status`, `cayu storage migrate`, `cayu storage export`,
`cayu storage prune` and `cayu storage verify-events` use this resolver. Without `--sqlite` or `--postgres` they select the store from
`CAYU_DATABASE_URL`, then `[tool.cayu.session_store]`, then the existing
`data/cayu.db` convention. An explicit option always wins, and `--postgres`
still accepts a libpq key/value DSN as well as a URL. The JSON output names
the selection in `target_source` (for example `explicit`,
`environment:CAYU_DATABASE_URL`, or `project:APP_DATABASE_URL`).

Output and errors never contain the connection string. The Postgres `target`
field and the migration receipt carry only the scheme, host, port, and
database name; credentials and query parameters are removed, including from
driver errors after a failed connection.

`cayu storage prune` dry-runs or applies storage retention; its sessions and
evals targets use this resolver, and its artifacts and workspaces targets use
the project's application stores. See [Storage retention](storage-retention.md).

`cayu storage verify-events` reruns full durable validation over every stored
event, in sequence order, and lists the rows that fail. Reads trust the rows
the store's own ingestion validated and skip two payload checks (node count
and nesting depth) that only an edit made directly to the database could
break; this command is how to confirm none was. It reads only, reports
each failure's sequence, session, event type and error without payload
content, and exits 5 when any row fails. `--max-events N` checks a bounded
batch and prints the sequence to pass to `--after-sequence` next.

### Direct connection for migrations

Migrations hold session-level PostgreSQL advisory locks while they build
indexes concurrently. A transaction-pooling proxy such as PgBouncer can run
consecutive statements of one session on different server connections, so it
cannot preserve those locks. When the application's `CAYU_DATABASE_URL` points
at such a pooler, also set `CAYU_DATABASE_DIRECT_URL` to an unpooled URL for
the same database:

- `cayu storage migrate` and `cayu storage status` connect through
  `CAYU_DATABASE_DIRECT_URL` whenever it is set and the target was resolved
  rather than passed with `--sqlite` or `--postgres`;
- the resolved store must be Postgres, and the variable must contain a
  Postgres URL; otherwise the command fails without connecting;
- `cayu storage export` and the running application keep using the pooled
  `CAYU_DATABASE_URL`.

## Deployment migration step

Postgres stores validate their schema at startup and never run DDL, so a
running service never changes the schema under another version. Apply migrations as a separate deployment step:

1. Run `cayu storage migrate` as a one-off task from the release image, with
   the service's exact environment and secrets, before the new service
   version starts. The migration preflight reads the same configuration the
   application reads, including the public-authority alias keyring
   (`CAYU_PUBLIC_AUTHORITY_ALIAS_*`), so a different environment can pass or
   fail preflight differently from the service.
2. Keep the connection string in `CAYU_DATABASE_URL` (or the variable named
   by `[tool.cayu.session_store]`) instead of the command line, where task
   definitions, process listings, and logs would expose it.
3. Start the service only after the step exits `0`. A failed migration then
   fails the deployment instead of crash-looping application processes.

Stop the previous release's workers and servers before the step when you can.
Additive revisions keep the old release compatible with the migrated schema,
but a revision is not an online change: it can hold a table lock while it
backfills, and writers that need that table wait until it commits. On Postgres
each revision runs in one transaction that waits at most
`CAYU_DATABASE_MIGRATION_LOCK_TIMEOUT` seconds (default 30) for any one lock,
and rolls back and runs again after a lock timeout or a deadlock, up to 5
attempts, logging a warning for each retry. If every attempt
fails, the step exits non-zero with the database at the last revision that
committed; stop the writers and run it again.

### Migration progress

By default `migrate` writes one result when it finishes, so a platform running
it as a task cannot tell which revision a long migration has reached. Pass
`--progress` to also write one line to stdout as each revision commits,
flushed before the next revision starts:

```console
cayu storage migrate --json --progress
```

With JSON output (the default) each line is a JSON object, and the usual
result follows as the last line, unchanged:

```json
{"backend": "postgres", "committed_at": "2026-11-15T18:04:33.315545Z", "event": "revision_committed", "kind": "additive", "remaining": 2, "revision": 157, "schema_version": "1", "staged": false}
```

- `revision` and `kind` name the revision that committed, and `remaining`
  counts the revisions still to apply after it; `0` means the schema is at
  this build's latest revision, though the command still validates, delivers
  its receipt, and writes the result after that.
- `committed_at` is the UTC time the backend reported the commit.
- `staged` is `false` on PostgreSQL: the database itself has reached the
  revision, and a failure later leaves it there. SQLite migrates a staging
  copy and replaces the database only after every revision passes, so its
  lines say `staged: true`; if the migration then fails, the database keeps
  its original revision.
- A database with no Cayu schema reports the baseline (revision 1) first.
- Lines with an `event` field are progress; the line without one is the
  result or, on failure, the `error` object. A consumer that reads only the
  last line keeps working with or without `--progress`. Without `--progress`
  the output is exactly one JSON document, as before.

With `--table`, each revision prints a short line such as
`committed revision 157 (additive), 2 remaining` (`staged revision ...` on
SQLite) before the usual summary. Progress always goes to stdout, so with
`--output FILE` the file holds only the result. A resumed migration reports
only the revisions it commits itself, and a SQLite run that only recovers
an earlier receipt reports none.

Code that migrates through a store with `SchemaMode.MIGRATE` can observe the
same events: wrap it in `cayu.storage.migrations.observe_migration_progress(callback)`,
which calls `callback` with a `RevisionCommitted` (`revision`, `kind`,
`committed_at`, `remaining`) after each commit. The scope is a context
variable, so it follows `asyncio.run` and `asyncio.to_thread`. An exception
from the callback stops the migration after the revision it reported.

On every supported Python, opening a fresh empty SQLite database in
`SchemaMode.CREATE` with WAL mode (or an in-memory database using `MEMORY`
journaling) initializes the schema in a single `BEGIN IMMEDIATE` transaction,
so concurrent first openers wait up to the 5-second `busy_timeout` instead of
seeing a half-created schema (if a contender waits longer than 5 seconds it
raises `database is locked`), and an interrupted creation leaves the database
either empty or complete. A store created this way may differ from one made
step by step in physical page allocation and SQLite's internal schema version
counter only (nothing the library reads). Opens under
`observe_migration_progress`, existing or non-empty files, non-WAL files,
unnamed temporary or `OFF`-journal databases, diagnostic inspection, and direct
`reconcile_schema` callers already in a transaction, using non-legacy
`autocommit` transaction control, or with non-default `foreign_keys` or
`legacy_alter_table` settings keep step-by-step per-revision commits and do not
serialize concurrent openers; initialize or migrate first when using progress
observation alongside concurrent workers.

A platform can ask first whether a release needs the step:

```console
cayu storage status --json
```

| Exit | `migration.need` | Meaning |
| --- | --- | --- |
| `0` | `up_to_date` | The database is at this build's latest revision. |
| `3` | `forward_migration` | A forward migration is available and its read-only preflight passes with the given inputs. |
| `4` | `incompatible` | This build cannot migrate the database with the given inputs. |
| `1` | — | General error, such as an unresolvable target or a failed connection. |
| `2` | — | Command-line usage error. |

The `migration` object reports:

- `input_revision` — the database's current revision (`0` when it has no Cayu
  schema) and `input_empty`, which is true only when the database contains no
  Cayu relations at all;
- `target_revision` — this build's latest revision;
- `breaking_boundary` and `breaking_revisions` — whether breaking revisions
  lie between input and target, and which ones `migrate` must acknowledge. An
  empty database has none. Both are `null` when the input state cannot be
  interpreted;
- `missing_acknowledgements` — breaking revisions not covered by the
  `--acknowledge-breaking` options passed to `status`;
- `resuming` — whether an interrupted Postgres migration left a durable
  receipt that `migrate` will resume;
- `reason` and `detail` — for `incompatible`: `database_newer_than_build`,
  `invalid_schema_state`, `breaking_acknowledgement_required`, or
  `migration_preflight_rejected` (for example a missing alias keyring or
  schema privileges).

`status` accepts the same `--acknowledge-breaking REVISION` and
`--reset-empty-recall-state` inputs as `migrate` and runs the same read-only
preflight, so exit `3` means the matching `migrate` invocation would pass
preflight. `status` does not take backup options; `migrate` still requires
backup authority for a database that holds Cayu data (see below). `status`
never writes to the database. When `migration.resuming` is true, `migrate`
resumes the recorded operation without repeating preflight, and `status`
likewise skips it.

### Backup authority

A SQLite migration copies the database to a retained backup before it
changes anything: by default a uniquely named
`<database>.cayu-backup-<random>.sqlite3` next to the database, at `--backup
PATH`, or in `--backup-dir DIR`. In a backup directory the name also carries a
digest of the database's resolved path
(`<database>.<digest>.cayu-backup-<random>.sqlite3`), so databases with the
same file name can share one directory. The backup is a full copy and stays
after a successful migration. `migrate` reports its path and size (`backup.path`,
`backup.bytes` in JSON). `--keep-backups N` deletes all but the newest `N`
automatically named backups of the same database in the backup directory
after a successful migration; files at an explicit `--backup` path, or of
other databases, are never touched, and the removed files are listed in
`backup.removed`. `--waive-backup` keeps no backup after the migration.

Before it writes anything, a SQLite migration checks that the disk has room.
It writes a snapshot of the database (the retained backup, or a temporary
snapshot next to the database with `--waive-backup`), then a migrated copy next
to the database that replaces it. While revisions apply, or while aliases are
backfilled for a newly configured public-authority alias key, the copy's
write-ahead log and the copy itself grow. The estimate is one database size for
the snapshot, one for the copy, and 75% of a database size of working space
when revisions or an alias backfill are pending; needs on the same file system
add up. When a file system is short, `migrate` exits 1 before writing and says
how much it needs and how much is free. When the backup's file system is the
short one, it also lists older automatic backups of the database there and
suggests pointing `--backup-dir` (or `--backup`) at another disk. Free space or
pass `--skip-disk-space-check` to start anyway.

A Postgres migration of a database that already holds Cayu data records its
backup authority in the migration receipt. Pass exactly one of:

- `--backup-managed rds-snapshot:<snapshot identifier>` for an RDS snapshot
  taken before the migration. The identifier starts with a letter, contains
  letters, digits, and single hyphens, does not end with a hyphen, and is at
  most 255 characters. An automated snapshot may keep its `rds:` prefix.
- `--backup-managed rds-pitr:<timestamp>` for an RDS point-in-time recovery
  target. The timestamp is RFC 3339 in UTC, for example
  `2026-09-29T12:00:00Z` (`+00:00` is also accepted).
- `--backup-managed pitr:<provider>:<timestamp>` for a point-in-time recovery
  target on any other platform, with the same timestamp format as `rds-pitr`.
  The provider is the platform's own name for its point-in-time recovery, for
  example `pitr:cloudsql:2026-09-29T12:00:00Z`: lowercase letters, digits, and
  hyphens, starting with a letter, at most 32 characters. Cayu calls no
  provider API; it checks the form and records the reference as given, so a new
  platform needs no Cayu change.
- `--backup-sha256 SHA256` for an application-consistent backup you hold.
- `--waive-backup` for an explicit operator waiver.

The receipt records a managed backup as
`{"mode": "provider_managed", "reference": "<REF>", ...}`, distinct from a
waiver (`"mode": "waived"`). `--backup-managed` is valid only for Postgres.

When the database has no Cayu schema yet, the first migration needs no backup
authority: the receipt records `input_revision: 0`, `input_empty: true`, and
`backup.mode: "not_required"`. A backup option passed for an empty database is
accepted and recorded as given, so a platform may always pass one.

A receipt binds its exact invocation. If a migration is interrupted, rerun the
same command with the same backup option; a new reference (for example a new
`rds-pitr` or `pitr:<provider>:` timestamp) is rejected as a different migration
invocation.
