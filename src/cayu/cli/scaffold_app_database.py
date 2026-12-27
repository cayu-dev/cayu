"""The `app-database` capability: application tables in a schema of their own.

Cayu's own stores keep their `cayu_*` tables in the database's default schema and migrate
them with `cayu storage migrate`. This capability generates the application's side: models, an
Alembic environment and a session over `cayu.app_database`, which has the rules. SQLAlchemy and
Alembic are the generated project's dependencies.
"""

from __future__ import annotations

APP_DATABASE = "app-database"

_PACKAGE_INIT = '"""Application-owned tables and the connection that reads and writes them."""\n'

_MODELS = '''"""Application-owned tables, in the `app` schema beside Cayu's `cayu_*` tables.

Add a table here, then generate and review its migration:
`uv run alembic revision --autogenerate -m "describe the change"`.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, MetaData, String, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA = "app"


class Base(DeclarativeBase):
    metadata = MetaData(
        schema=SCHEMA,
        # A migration can change a constraint on SQLite only when it has a name.
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "fk": "fk_%(table_name)s_%(column_0_N_name)s",
        },
    )


class Note(Base):
    """An example table; replace it with the application's own records."""

    __tablename__ = "notes"

    id: Mapped[int] = mapped_column(primary_key=True)
    body: Mapped[str] = mapped_column(String(2000))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
'''

_SESSION = '''"""The application's database, opened on first use, never at import or startup.

__WHERE__

Cayu Cloud smoke-tests a release without database credentials, so nothing here may connect
while the application starts. Migrations run as a deploy step, never from the app.

Sessions are synchronous, and routes, tools and task handlers are async. From async code,
`await run_in_thread(work)` runs `work(db)` in a worker thread, in one transaction. Copy the
plain values you need and end the transaction before slow work such as a model call: an open
one keeps a connection, and a thread has one at a time.
"""

from __future__ import annotations

from collections.abc import Callable
__PATH_IMPORT__from typing import TypeVar

from cayu.app_database import AppDatabase, SharedDatabase, app_database_url
from cayu.app_database import sqlalchemy as app_sqlalchemy
from sqlalchemy import Engine
from sqlalchemy.orm import Session

T = TypeVar("T")

__LOCAL_FILE__
def open_database(*, direct: bool = False) -> AppDatabase:
    """`direct=True`, for migrations, prefers the server address behind a pooling proxy."""

    return AppDatabase(app_database_url(direct=direct__SQLITE_PATH__))


# `database()` is the same one everywhere in the process, and is closed when the process ends.
database = SharedDatabase(open_database)


def engine() -> Engine:
    return app_sqlalchemy.create_app_engine(database())


def session() -> Session:
    """A new session: use it as a context manager and commit what it changes."""

    return Session(engine(), expire_on_commit=False)


async def run_in_thread(work: Callable[[Session], T]) -> T:
    """Run `work(db)` in a worker thread with a new session, committing when it returns.

    Return plain values or loaded rows, never the session. A cancelled caller waits for the
    transaction to end: no database work outlives it.
    """

    return await app_sqlalchemy.run_in_thread(session, work)
'''

_ALEMBIC_INI = """# Migrations for the application's own tables, in the `app` schema.
# Cayu's tables are migrated by `cayu storage migrate`, never by Alembic.
[alembic]
script_location = %(here)s/migrations
prepend_sys_path = .
path_separator = os
file_template = %%(rev)s_%%(slug)s
"""

_ENV = '''"""Migrations for the `app` schema only; Cayu's own tables stay unseen."""

from __future__ import annotations

from alembic import context
from cayu.app_database.alembic import run_migrations

from database.models import Base
from database.session import open_database

with open_database(direct=True) as database:
    run_migrations(context, database, Base.metadata)
'''

_SCRIPT_MAKO = '''"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision | comma,n}
Create Date: ${create_date}
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
${imports if imports else ""}
revision = ${repr(up_revision)}
down_revision = ${repr(down_revision)}
branch_labels = ${repr(branch_labels)}
depends_on = ${repr(depends_on)}


def upgrade() -> None:
    ${upgrades if upgrades else "pass"}


def downgrade() -> None:
    ${downgrades if downgrades else "pass"}
'''

_FIRST_REVISION = '''"""Create the application's first table.

Revision ID: 0001
Revises:
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "notes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("body", sa.String(length=2000), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        schema="app",
    )


def downgrade() -> None:
    op.drop_table("notes", schema="app")
'''

_TEST = '''"""Application tables, on __TESTED_ON__.

With `CAYU_TEST_POSTGRES_DSN` naming a server where you may create databases, each test
creates its own there and drops it afterwards. `CAYU_REQUIRE_POSTGRES_TESTS=1` (as in the
generated CI) makes the tests fail without one.
Tests of the application's own behavior take the `migrated_database` fixture: Cayu's tables
and the application's, built by their migrations rather than `create_all`; other test modules
import it from here (`from test_app_database import migrated_database  # noqa: F401`).
"""

from __future__ import annotations

import asyncio
import contextlib
import os

import pytest
from alembic import command
from alembic.config import Config
from cayu.app_database import lock
from cayu.cli import main as cayu
from cayu.testing.postgres import scratch_database
from sqlalchemy import inspect

from database import session
from database.models import SCHEMA, Base, Note

ALEMBIC = Config("alembic.ini")
SERVER = os.environ.get("CAYU_TEST_POSTGRES_DSN", "")
# Where another database would hide a missing server, such as CI, the tests fail instead.
REQUIRED = os.environ.get("CAYU_REQUIRE_POSTGRES_TESTS", "").strip() not in ("", "0")
__SKIP__

def test_every_table_lives_in_the_app_schema() -> None:
    assert Base.metadata.tables
    assert {table.schema for table in Base.metadata.tables.values()} == {SCHEMA}


@contextlib.contextmanager
def _address(tmp_path, migrated: bool):
    if SERVER:
        with scratch_database(
            SERVER, cayu_migrations=migrated, app_migrations=migrated, prefix="app_test"
        ) as url:
            yield url
    elif REQUIRED:
        pytest.fail(
            "CAYU_REQUIRE_POSTGRES_TESTS is set, so this test needs PostgreSQL: set "
            "CAYU_TEST_POSTGRES_DSN to a server where it may create databases."
        )
    else:
        __WITHOUT_SERVER__


def _scratch(monkeypatch, tmp_path, *, migrated: bool):
    with _address(tmp_path, migrated) as url:
        monkeypatch.setenv("CAYU_DATABASE_URL", url)
        monkeypatch.delenv("CAYU_DATABASE_DIRECT_URL", raising=False)
        session.database.close()  # The next use reads the address again.
        if migrated and not SERVER:
            _cayu_migrate()
            _app_migrate()
        try:
            yield url
        finally:
            session.database.close()


@pytest.fixture
def database(monkeypatch, tmp_path):
    """An empty scratch database, for the tests of the migrations themselves."""

    yield from _scratch(monkeypatch, tmp_path, migrated=False)


@pytest.fixture
def migrated_database(monkeypatch, tmp_path):
    """A scratch database migrated as a deploy migrates one: Cayu's tables, then the app's."""

    yield from _scratch(monkeypatch, tmp_path, migrated=True)


def _app_migrate() -> None:
    command.upgrade(ALEMBIC, "head")


def _cayu_migrate() -> None:
    assert cayu(["storage", "migrate", "--json"]) == 0


def test_nothing_connects_until_a_session_needs_the_database(monkeypatch) -> None:
    monkeypatch.setenv("CAYU_DATABASE_URL", "postgresql://nowhere.invalid/none")
    session.database.close()
    session.engine()
    session.database.close()


@pytest.mark.parametrize("cayu_first", [True, False])
def test_both_migrations_run_in_either_order_and_agree_with_the_models(
    database, cayu_first: bool
) -> None:
    steps = (_cayu_migrate, _app_migrate)
    for step in steps if cayu_first else reversed(steps):
        step()
    with session.engine().connect() as connection:
        tables = set(inspect(connection).get_table_names(SCHEMA))
    assert {table.name for table in Base.metadata.tables.values()} <= tables
    assert not {name for name in tables if name.startswith("cayu_")}
    # Fails on any autogenerate operation, such as dropping a Cayu table it shouldn't see.
    command.check(ALEMBIC)


def test_concurrent_callers_create_a_row_once(migrated_database) -> None:
    def claim(db) -> bool:
        lock(db, "note:1")
        if db.get(Note, 1) is not None:
            return False
        db.add(Note(id=1, body="once"))
        return True

    async def callers() -> list[bool]:
        # More than the connections of one process.
        return await asyncio.gather(*(session.run_in_thread(claim) for _ in range(15)))

    assert sum(asyncio.run(callers())) == 1
'''

# Replaces the default "share it with your own table prefix" line in the storage guidance.
_TABLES = """- Application-owned records, such as orders, cases, members, and sync cursors,
  live beside Cayu's in an `app` schema: models in `database/models.py`, Alembic
  migrations in `migrations/`. __WHERE__
  Alembic never sees Cayu's `cayu_*` tables.
  Never change `search_path`.
- Add a table: define its model, run
  `uv run alembic revision --autogenerate -m "describe the change"`, review the
  file in `migrations/versions/`, then `uv run alembic upgrade head`. A new local
  database also needs `uv run cayu storage migrate` first. The application
  connects on first use and never migrates itself. Details:
  `cayu guide applications#application-tables`.
- `database/session.py` is synchronous. From async code, `await run_in_thread(work)`
  runs the database work in a worker thread in one transaction; never hold a session
  across an `await` of slow work. A thread has one transaction at a time, so pass the
  session on instead of opening a second.
- Code that creates rows under a deterministic key claims, then rechecks: inside the
  transaction, `lock(db, key)` from `cayu.app_database`, then read again before
  writing. The lock ends with the transaction.
- Tests that read and write these tables take the `migrated_database` fixture in
  `tests/test_app_database.py` (another test module imports it:
  `from test_app_database import __IMPORTS__  # noqa: F401`):
  a scratch database built by both migrations. Evals run
  against one with `uv run --no-sync cayu dev postgres scratch -- uv run --no-sync cayu
  eval run`.
- __TESTED__ Run
  `eval "$(uv run --no-sync cayu dev postgres up --export)"` before `uv run --no-sync
  pytest` to start a throwaway one, the one the generated CI uses, and set the variable;
  `uv run --no-sync cayu dev postgres down` removes it and its data.
"""


def app_database_guidance(local_file: str | None) -> str:
    """``local_file`` holds the tables without a server; ``None`` where they need PostgreSQL."""

    postgres_only = local_file is None
    if postgres_only:
        where = "They need PostgreSQL:\n  `CAYU_DATABASE_URL` names it."
        tested = (
            "The tests that read and write these tables need a PostgreSQL server where they\n"
            "  may create databases (`CAYU_TEST_POSTGRES_DSN`), and are skipped without one."
        )
    else:
        where = (
            "One variable places both:\n  with `CAYU_DATABASE_URL` they are in that database, and "
            "without it in local SQLite,\n  at "
            f"`{local_file}`. A deployment sets it together "
            "with\n  `CAYU_REQUIRE_POSTGRES=1`, which refuses both files."
        )
        tested = (
            "Those tests use a SQLite file, or PostgreSQL when `CAYU_TEST_POSTGRES_DSN` names a\n"
            "  server where they may create databases. Test there too before a deploy."
        )
    imports = "migrated_database, requires_postgres" if postgres_only else "migrated_database"
    return (
        _TABLES.replace("__WHERE__", where)
        .replace("__TESTED__", tested)
        .replace("__IMPORTS__", imports)
    )


_ON_SQLITE = """yield f"sqlite:///{(tmp_path / 'cayu.db').as_posix().lstrip('/')}\""""

_SKIP = """SKIPPED = "CAYU_TEST_POSTGRES_DSN is not set"
requires_postgres = pytest.mark.skipif(not SERVER and not REQUIRED, reason=SKIPPED)
"""


_LOCAL_FILE = """# Cayu's own local file. The application's tables get one beside it.
LOCAL_DATABASE = Path(__file__).resolve().parents[1] / "__LOCAL_DATABASE__"

"""


def app_database_files(*, postgres_only: bool, local_database: str) -> dict[str, str]:
    """The files `--with app-database` adds. ``postgres_only`` is for organizations, whose
    memberships have no SQLite store; ``local_database`` is where Cayu's own file is."""

    where = (
        "`CAYU_DATABASE_URL` names it, and it must be PostgreSQL."
        if postgres_only
        else "It follows Cayu's stores: PostgreSQL when `CAYU_DATABASE_URL` names it, otherwise a\n"
        "local SQLite file. A deployment sets `CAYU_REQUIRE_POSTGRES=1`, which refuses both files."
    )
    session = (
        _SESSION.replace("__WHERE__", where)
        .replace("__PATH_IMPORT__", "" if postgres_only else "from pathlib import Path\n")
        .replace("__LOCAL_FILE__", "" if postgres_only else _LOCAL_FILE)
        .replace("__SQLITE_PATH__", "" if postgres_only else ", sqlite_path=LOCAL_DATABASE")
        .replace("__LOCAL_DATABASE__", local_database)
    )
    test = (
        _TEST.replace("__SKIP__", _SKIP if postgres_only else "")
        .replace("__WITHOUT_SERVER__", "pytest.skip(SKIPPED)" if postgres_only else _ON_SQLITE)
        .replace("__TESTED_ON__", "PostgreSQL" if postgres_only else "a SQLite file or PostgreSQL")
    )
    return {
        "alembic.ini": _ALEMBIC_INI,
        "database/__init__.py": _PACKAGE_INIT,
        "database/models.py": _MODELS,
        "database/session.py": session,
        "migrations/env.py": _ENV,
        "migrations/script.py.mako": _SCRIPT_MAKO,
        "migrations/versions/0001_app_tables.py": _FIRST_REVISION,
        "tests/test_app_database.py": test,
    }
