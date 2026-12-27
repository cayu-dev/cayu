"""Alembic on an application database: one call for a project's ``migrations/env.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cayu.app_database._marker import check_still_marked
from cayu.app_database._names import DATA_MOVES
from cayu.app_database.errors import AppDatabaseError
from cayu.app_database.revisions import foreign_key_violations, prepare_schema, scalars
from cayu.storage.targets import SessionStoreBackend

try:
    import alembic  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name != "alembic":
        raise
    raise ModuleNotFoundError(
        'cayu.app_database.alembic requires the alembic extra. Install "cayu[alembic]".',
        name=exc.name,
    ) from exc

from sqlalchemy import PrimaryKeyConstraint, UniqueConstraint, event
from sqlalchemy.dialects.postgresql.base import PGDialect
from sqlalchemy.exc import IdentifierError
from sqlalchemy.sql.elements import False_, True_
from sqlalchemy.sql.functions import now

from cayu.app_database.sqlalchemy import engine_on

if TYPE_CHECKING:
    from collections.abc import Iterator

    from alembic.runtime.environment import EnvironmentContext
    from sqlalchemy import MetaData

    from cayu.app_database.database import AppDatabase

__all__ = ["run_migrations"]

# What `context.configure` takes that can't change which tables Alembic sees, or its transaction.
_OPTIONS = {
    *("alembic_module_prefix", "sqlalchemy_module_prefix", "user_module_prefix"),
    *("upgrade_token", "downgrade_token", "render_item", "render_as_batch"),
    *("compare_type", "compare_server_default", "autogenerate_plugins"),
    *("include_name", "include_object", "process_revision_directives", "on_version_apply"),
    *("output_buffer", "starting_rev", "tag", "template_args"),
    *("version_table", "version_table_pk"),
}


def run_migrations(
    context: EnvironmentContext | Any, database: AppDatabase, metadata: MetaData, **options: Any
) -> None:
    """Do what the ``alembic`` command asks, on ``database``'s schema only.

    ``context`` is ``alembic.context``. All revisions of one command run in one transaction,
    with the version table in the schema: they are kept together or not at all, and processes
    that start together take turns. ``options`` go to ``context.configure``; one that would
    change this is refused, and ``include_name`` filters within the schema.
    """

    if refused := sorted(options.keys() - _OPTIONS):
        raise ValueError(f"run_migrations sets this itself or doesn't know it: {refused}.")

    schema = database.schema
    if metadata.schema != schema:
        raise ValueError(f"The models' MetaData must have schema={schema!r}, as the database has.")
    on_sqlite = database.backend is SessionStoreBackend.SQLITE

    include = options.pop("include_name", None)

    def include_name(name: str | None, type_: str, parent_names: Any) -> bool:
        # Cayu's own tables are in the default schema, which arrives as None.
        if type_ == "schema" and name != schema:
            return False
        if type_ == "table" and name == DATA_MOVES:
            return False  # A data move's own table, which no model names.
        return include is None or include(name, type_, parent_names)

    render = options.pop("render_item", None)

    def render_item(type_: str, item: Any, autogen_context: Any) -> str | bool:
        rendered = False if render is None else render(type_, item, autogen_context)
        if rendered is False and type_ == "server_default":
            return _portable_default(item, autogen_context)
        return rendered

    directives = options.pop("process_revision_directives", None)

    def process_revision_directives(*arguments: Any) -> None:
        _refuse_names_postgres_would_refuse(metadata)
        if directives is not None:
            directives(*arguments)

    settings: dict[str, Any] = {
        "target_metadata": metadata,
        "include_schemas": True,
        "include_name": include_name,
        "render_item": render_item,
        "process_revision_directives": process_revision_directives,
        "version_table_schema": schema,
        # SQLite can't alter most of a table: a batch rebuilds it, and is plain ALTER elsewhere.
        "render_as_batch": True,
        **options,
    }
    if context.is_offline_mode():
        context.configure(
            dialect_name="sqlite" if on_sqlite else "postgresql",
            literal_binds=True,
            # Otherwise the script would have the driver's doubled percent signs.
            dialect_opts={"paramstyle": "named"},
            transactional_ddl=True,
            **settings,
        )
        _refuse_autocommit(context)
        with context.begin_transaction():
            if not on_sqlite:
                context.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            context.run_migrations()
        return
    with engine_on(database, migrating=True).connect() as connection, connection.begin():
        driver: Any = connection.connection.driver_connection
        violations = 0
        if on_sqlite:
            violations = foreign_key_violations(driver, schema)
        else:
            prepare_schema(driver, schema)
            if scalars(driver, "SELECT current_schema()") == [schema]:
                raise AppDatabaseError(
                    f"Schema {schema!r} is this role's default schema, which Alembic can't tell "
                    "from the one with Cayu's tables. Use a role or a schema with another name."
                )
        context.configure(connection=connection, **settings)
        _refuse_autocommit(context)
        history = (schema, options.get("version_table", "alembic_version"))

        def before_execute(connection: Any, statement: Any, *_rest: Any) -> None:
            # A revision that replaced the transaction must not be recorded in the new one.
            table = getattr(statement, "table", None)
            if table is not None and (table.schema, table.name) == history:
                check_still_marked(connection.connection.driver_connection, "A revision")

        event.listen(connection, "before_execute", before_execute)
        with context.begin_transaction():
            context.run_migrations()
        if on_sqlite and foreign_key_violations(driver, schema) > violations:
            raise AppDatabaseError(
                "The migrations leave rows whose foreign key names no row. They were undone."
            )


def _refuse_autocommit(context: Any) -> None:
    def autocommit_block() -> Any:
        raise AppDatabaseError(
            "autocommit_block() would keep the revisions so far even if a later one fails. Run "
            "a statement that can't be in a transaction by itself, outside the migrations."
        )

    context.get_context().autocommit_block = autocommit_block


def _portable_default(default: Any, autogen_context: Any) -> str | bool:
    """A default as the models write it. Alembic writes it in the SQL of the database in use:
    ``false()`` as SQLite's ``0``, which PostgreSQL refuses, and ``now()``, which SQLite does."""

    expression = getattr(default, "arg", None)
    prefix = autogen_context.opts["sqlalchemy_module_prefix"] or ""
    for kind, written in ((False_, "false()"), (True_, "true()"), (now, "func.now()")):
        if isinstance(expression, kind):
            return prefix + written
    return False


# PostgreSQL's NAMEDATALEN - 1, in bytes. It cuts a longer name without an error.
_LONGEST_NAME = PGDialect.max_identifier_length


def _refuse_names_postgres_would_refuse(metadata: MetaData) -> None:
    """SQLite takes these names, so the revision would work there and fail at the deploy."""

    owners: dict[tuple[str, str], str] = {}
    for space, name, owner in _names(metadata):
        if len(name.encode()) > _LONGEST_NAME:
            raise AppDatabaseError(
                f"{owner} has a name longer than the {_LONGEST_NAME} bytes PostgreSQL keeps: {name}."
            )
        if other := owners.get((space, name)):
            both = " and ".join(sorted((owner, other)))
            raise AppDatabaseError(
                f"{both} would both be named {name}, which PostgreSQL refuses. "
                "Give one of them a name=."
            )
        owners[space, name] = owner


def _names(metadata: MetaData) -> Iterator[tuple[str, str, str]]:
    """Where each name has to be unique on PostgreSQL, the name there, and what has it."""

    preparer = PGDialect().identifier_preparer
    for table in metadata.tables.values():
        relations = f"schema {table.schema}"
        yield relations, table.name, f"Table {table.name}"
        for column in table.columns:
            yield f"columns of {table.fullname}", column.name, f"Column {table.name}.{column.name}"
        for item in (*table.constraints, *table.indexes):
            columns = ", ".join(column.name for column in getattr(item, "columns", ()))
            owner = f"{type(item).__name__}({columns}) of table {table.name}"
            if item.name is None:
                continue  # PostgreSQL finds a free one.
            try:
                name = preparer.format_constraint(item)
            except IdentifierError as error:
                raise AppDatabaseError(f"{owner}: {error}") from error
            if name is None:
                continue  # Nor does the convention name it.
            name = name.strip('"')
            if item in table.constraints:
                yield f"constraints of {table.fullname}", name, owner
            if item in table.indexes or isinstance(item, (PrimaryKeyConstraint, UniqueConstraint)):
                # Such a constraint is kept as an index.
                yield relations, name, owner
