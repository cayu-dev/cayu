"""Alembic on an application database: one call for a project's ``migrations/env.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cayu.app_database._marker import check_still_marked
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

from sqlalchemy import event

from cayu.app_database.sqlalchemy import engine_on

if TYPE_CHECKING:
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
        return include is None or include(name, type_, parent_names)

    settings: dict[str, Any] = {
        "target_metadata": metadata,
        "include_schemas": True,
        "include_name": include_name,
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
