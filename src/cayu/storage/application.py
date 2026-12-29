"""Environment-selected session, task, knowledge, product, snapshot, watcher and notice stores and ledger."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cayu.storage._diagnostic_inspection import current_diagnostic_store_inspection
from cayu.storage.targets import (
    DATABASE_DIRECT_URL_ENV,
    SessionStoreBackend,
    SessionStoreTargetError,
    application_store_target,
    configured_database_direct_url,
    configured_database_pool_max,
    parse_database_url,
    require_sqlite_store_allowed,
)

if TYPE_CHECKING:
    from datetime import datetime

    from cayu.approvals.authorization_grants import ToolAuthorizationGrantStore
    from cayu.budgets.base import BudgetLedger
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.records import KnowledgeBasisRequirement
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.notices import NoticeStore
    from cayu.observability.watchers import EventWatcherStore
    from cayu.runtime.public_authority import PublicAuthorityAliasCodec
    from cayu.server import ProductOperationStore
    from cayu.sessions.store import SessionStore
    from cayu.snapshots.base import AgentSnapshotStore
    from cayu.tasks.progress import TaskProgressStore
    from cayu.tasks.steps import TaskStepStore
    from cayu.tasks.store import TaskStore
    from cayu.work_context import AgentWorkContextStore


class ApplicationStores:
    """The stores selected by :func:`open_application_stores` and their resources.

    The object owns every store it built and, for PostgreSQL, the shared
    connection pool. ``close()`` closes the stores and then the pool, each at
    most once; after a failed close, calling it again retries only what did not
    close. Cayu's server does not close application stores; long-lived processes
    keep them for their lifetime, and tests or scripts close them explicitly.

    ``budget_ledger`` and ``event_watcher_store`` are recorded beside
    ``session_store``: a ``CayuApp`` built on that session store without its own
    ``budget_ledger`` or ``event_watcher_store`` uses them.
    ``notice_store`` and ``work_context_store`` are recorded the same way, for an app without
    its own.
    ``task_step_store`` is recorded beside ``task_store``: a ``CayuApp`` built on that
    task store without its own ``task_step_store`` uses it. ``task_progress_store`` is
    recorded the same way.

    :meth:`knowledge_store_for` builds further knowledge stores, each bound to its
    own scope, in the same database; it owns and closes those as well.
    """

    __slots__ = (
        "_agent_snapshot_store",
        "_backend",
        "_budget_ledger",
        "_close_lock",
        "_closed",
        "_closed_parts",
        "_closing",
        "_event_watcher_store",
        "_knowledge_store",
        "_knowledge_store_factory",
        "_notice_store",
        "_pool",
        "_pool_max_size",
        "_product_store",
        "_scoped_knowledge_stores",
        "_session_store",
        "_task_admission_listener",
        "_task_progress_store",
        "_task_step_store",
        "_task_store",
        "_tool_authorization_grant_store",
        "_work_context_store",
    )

    def __init__(
        self,
        *,
        backend: SessionStoreBackend,
        session_store: SessionStore,
        task_store: TaskStore | None,
        knowledge_store: KnowledgeStore | None,
        product_store: ProductOperationStore | None = None,
        agent_snapshot_store: AgentSnapshotStore | None = None,
        tool_authorization_grant_store: ToolAuthorizationGrantStore | None = None,
        budget_ledger: BudgetLedger | None = None,
        event_watcher_store: EventWatcherStore | None = None,
        notice_store: NoticeStore | None = None,
        work_context_store: AgentWorkContextStore | None = None,
        task_step_store: TaskStepStore | None = None,
        task_progress_store: TaskProgressStore | None = None,
        pool: Any | None = None,
        pool_max_size: int | None = None,
        task_admission_listener: bool = False,
    ) -> None:
        if budget_ledger is not None:
            from cayu.budgets._store_ledgers import attach_session_store_budget_ledger

            attach_session_store_budget_ledger(session_store, budget_ledger)
        if event_watcher_store is not None:
            from cayu.observability._store_watchers import (
                attach_session_store_event_watcher_store,
            )

            attach_session_store_event_watcher_store(session_store, event_watcher_store)
        if notice_store is not None:
            from cayu._store_notices import attach_session_store_notice_store

            attach_session_store_notice_store(session_store, notice_store)
        if work_context_store is not None:
            from cayu._store_work_contexts import attach_session_store_work_context_store

            attach_session_store_work_context_store(session_store, work_context_store)
        if task_step_store is not None:
            from cayu._store_task_steps import attach_task_store_step_store

            attach_task_store_step_store(task_store, task_step_store)
        if task_progress_store is not None:
            from cayu._store_task_progress import attach_task_store_progress_store

            attach_task_store_progress_store(task_store, task_progress_store)
        self._backend = backend
        self._session_store = session_store
        self._task_store = task_store
        self._knowledge_store = knowledge_store
        self._product_store = product_store
        self._agent_snapshot_store = agent_snapshot_store
        self._tool_authorization_grant_store = tool_authorization_grant_store
        self._budget_ledger = budget_ledger
        self._event_watcher_store = event_watcher_store
        self._notice_store = notice_store
        self._work_context_store = work_context_store
        self._task_step_store = task_step_store
        self._task_progress_store = task_progress_store
        self._pool = pool
        self._pool_max_size = pool_max_size
        self._task_admission_listener = task_admission_listener
        self._close_lock = threading.Lock()
        self._closed = False
        self._closing: asyncio.Future[None] | None = None
        self._closed_parts: set[int] = set()
        # Set by open_application_stores; stores built another way have none.
        self._knowledge_store_factory: Callable[[KnowledgeAccessScope], KnowledgeStore] | None = (
            None
        )
        self._scoped_knowledge_stores: list[KnowledgeStore] = []

    def __repr__(self) -> str:
        return (
            "ApplicationStores("
            f"backend={self._backend.value!r}, "
            f"tasks={self._task_store is not None!r}, "
            f"knowledge={self._knowledge_store is not None!r}, "
            f"product_operations={self._product_store is not None!r}, "
            f"agent_snapshots={self._agent_snapshot_store is not None!r}, "
            f"tool_authorization_grants={self._tool_authorization_grant_store is not None!r}, "
            f"budget_ledger={self._budget_ledger is not None!r}, "
            f"event_watchers={self._event_watcher_store is not None!r}, "
            f"notices={self._notice_store is not None!r}, "
            f"work_contexts={self._work_context_store is not None!r}, "
            f"task_steps={self._task_step_store is not None!r}, "
            f"task_progress={self._task_progress_store is not None!r}, "
            f"pool_max_size={self._pool_max_size!r})"
        )

    @property
    def backend(self) -> SessionStoreBackend:
        return self._backend

    @property
    def session_store(self) -> SessionStore:
        return self._session_store

    @property
    def task_store(self) -> TaskStore | None:
        return self._task_store

    @property
    def knowledge_store(self) -> KnowledgeStore | None:
        return self._knowledge_store

    def knowledge_store_for(self, scope: KnowledgeAccessScope) -> KnowledgeStore:
        """Build a knowledge store bound to ``scope`` in the application's database.

        The store is the same class as ``knowledge_store`` would be (SQLite in the
        same file, or PostgreSQL on the shared pool) and enforces ``scope`` the same
        way: every operation runs under it, and a call that passes any other
        ``access_scope`` raises ``KnowledgeAccessDenied``. Any ``scope`` the
        application could bind to a store it built itself is accepted; it need not
        be ``knowledge_scope`` or lie within it. Build one store per scope, for
        example one per knowledge namespace at startup: each call builds a new store.

        A PostgreSQL store borrows the shared pool, so ``connection_budget`` is
        unchanged. These stores belong to this object: ``close()`` closes them with
        the others, and building one after ``close()`` was called raises
        ``RuntimeError``.
        """

        from cayu.knowledge.scopes import KnowledgeAccessScope

        if type(scope) is not KnowledgeAccessScope:
            raise TypeError("scope must be a KnowledgeAccessScope.")
        with self._close_lock:
            if self._closed or self._closing is not None:
                raise RuntimeError("These application stores are closed.")
            if self._knowledge_store_factory is None:
                raise RuntimeError(
                    "knowledge_store_for needs application stores built by open_application_stores."
                )
            store = self._knowledge_store_factory(scope)
            self._scoped_knowledge_stores.append(store)
        return store

    @property
    def scoped_knowledge_stores(self) -> tuple[KnowledgeStore, ...]:
        """The stores :meth:`knowledge_store_for` built, in the order it built them.

        Each is bound to its own scope (``bound_access_scope()``). Registration with
        Cayu Cloud lists their shared knowledge beside the application's own store,
        including a store built after the server started.
        """

        with self._close_lock:
            return tuple(self._scoped_knowledge_stores)

    @property
    def product_store(self) -> ProductOperationStore | None:
        """The maintained service's product operation store, when requested."""

        return self._product_store

    @property
    def agent_snapshot_store(self) -> AgentSnapshotStore | None:
        """The agent snapshot manifest store, when requested."""

        return self._agent_snapshot_store

    @property
    def tool_authorization_grant_store(self) -> ToolAuthorizationGrantStore | None:
        """The tool authorization grant store, when requested."""

        return self._tool_authorization_grant_store

    @property
    def budget_ledger(self) -> BudgetLedger | None:
        """The durable budget ledger in the same database, when built."""

        return self._budget_ledger

    @property
    def event_watcher_store(self) -> EventWatcherStore | None:
        """The durable event watcher store in the same database, when built."""

        return self._event_watcher_store

    @property
    def notice_store(self) -> NoticeStore | None:
        """The notice store in the same database, when built: inbox notices and knowledge flags."""

        return self._notice_store

    @property
    def work_context_store(self) -> AgentWorkContextStore | None:
        """The store of agents' work contexts and staged recall in the same database, when built."""

        return self._work_context_store

    @property
    def task_step_store(self) -> TaskStepStore | None:
        """The saved step results of the task store's tasks, in the same database, when built."""

        return self._task_step_store

    @property
    def task_progress_store(self) -> TaskProgressStore | None:
        """The reported progress of the task store's tasks, in the same database, when built."""

        return self._task_progress_store

    @property
    def pool_max_size(self) -> int | None:
        """Maximum pooled PostgreSQL connections shared by the stores, if any."""

        return self._pool_max_size

    @property
    def connection_budget(self) -> int:
        """Most PostgreSQL connections these stores open (pool plus listener).

        Stores from :meth:`knowledge_store_for` borrow the pool and add none.
        """

        if self._backend is SessionStoreBackend.SQLITE:
            return 0
        pooled = self._pool_max_size or 0
        return pooled + (1 if self._task_admission_listener else 0)

    async def close(self) -> None:
        """Close the stores, then the shared pool.

        Once everything closed, later calls do nothing. After a failure, a later
        call retries only the parts that did not close.
        """

        with self._close_lock:
            if self._closed:
                return
            closing = self._closing
            if closing is None or closing.done():
                # Concurrent callers share one pass and see its outcome; a
                # cancelled caller leaves it running for the next one to join.
                closing = asyncio.ensure_future(self._close_pass())
                closing.add_done_callback(_retrieve_close_outcome)
                self._closing = closing
        await asyncio.shield(closing)

    async def _close_pass(self) -> None:
        errors: list[Exception] = []
        # The task store first: it owns the dedicated LISTEN connection.
        for part in (
            self._task_store,
            self._product_store,
            self._agent_snapshot_store,
            self._tool_authorization_grant_store,
            self._budget_ledger,
            self._event_watcher_store,
            self._notice_store,
            self._work_context_store,
            self._task_step_store,
            self._task_progress_store,
            self._knowledge_store,
            *self._scoped_knowledge_stores,
            self._session_store,
            self._pool,
        ):
            close = getattr(part, "close", None)
            if close is None or id(part) in self._closed_parts:
                continue
            try:
                await close()
            except Exception as exc:
                errors.append(exc)
            else:
                self._closed_parts.add(id(part))
        # Only a complete pass without failures closes the stores for good.
        self._closed = not errors
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("Application stores did not close cleanly.", errors)

    async def __aenter__(self) -> ApplicationStores:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()


def open_application_stores(
    database_url: str | None,
    *,
    sqlite_path: str | os.PathLike[str],
    tasks: bool = True,
    knowledge_scope: KnowledgeAccessScope | None = None,
    knowledge_basis_requirement: KnowledgeBasisRequirement | None = None,
    product_operations: bool = False,
    agent_snapshots: bool = False,
    tool_authorization_grants: bool = False,
    budget_ledger: bool = True,
    event_watchers: bool = True,
    notices: bool = True,
    work_contexts: bool = True,
    task_steps: bool = True,
    task_progress: bool = False,
    public_authority_alias_codec: PublicAuthorityAliasCodec | None = None,
    pool_max_size: int | None = None,
    direct_database_url: str | None = None,
    clock: Callable[[], datetime] | None = None,
) -> ApplicationStores:
    """Build the application's session, task, and knowledge stores.

    ``database_url`` is normally ``configured_database_url()``, the value of
    ``CAYU_DATABASE_URL``. A ``postgres://`` or ``postgresql://`` URL builds the
    PostgreSQL stores on one shared connection pool of at most ``pool_max_size``
    connections (default ``CAYU_DATABASE_POOL_MAX``, else 5). They validate the
    schema at first use; migrations are an explicit deploy step
    (``cayu storage migrate``). The task store keeps one dedicated ``LISTEN``
    connection outside the pool for task-admission wakeups. It connects to
    ``direct_database_url`` (default ``CAYU_DATABASE_DIRECT_URL``, else
    ``database_url``), because ``LISTEN`` does not survive transaction pooling.

    ``None`` builds SQLite stores in ``sqlite_path``, which must be absolute, with
    SQLite's local-development schema behavior. An absolute ``sqlite:///`` URL
    selects that file instead, matching the CLI's store resolution. Any other URL
    scheme raises :class:`~cayu.storage.targets.SessionStoreTargetError`.

    ``tasks`` and ``knowledge_scope`` choose which optional stores exist.
    ``knowledge_basis_requirement`` makes the knowledge store, and every store
    :meth:`ApplicationStores.knowledge_store_for` builds, refuse entries that don't say
    what they rest on (``KnowledgeBasisRequirement``); by default none is required.
    ``product_operations=True`` adds the maintained service's product operation
    store (it requires the server extra); on PostgreSQL it shares the pool, so the
    connection budget is unchanged. ``agent_snapshots=True`` adds an
    ``AgentSnapshotStore`` for snapshot manifests, bindings and pins: SQLite in the
    same file, or PostgreSQL on the shared pool. Snapshot provider objects stay in
    the ``AgentSnapshotObjectStore`` the application composes with it.
    ``tool_authorization_grants=True`` adds a ``ToolAuthorizationGrantStore`` for
    remembered approvals: SQLite in the same file, or PostgreSQL on the shared
    pool.

    ``budget_ledger=True`` (the default) adds a durable budget ledger: a
    ``SQLiteBudgetLedger`` in the same SQLite file, or a ``PostgresBudgetLedger``
    on the shared pool. A ``CayuApp`` built on this session store without its own
    ``budget_ledger`` uses it, so budget reservations, such as a fork controller's
    per-fork caps, survive restarts. Passing ``CayuApp(budget_ledger=...)`` still
    selects any other ledger; ``budget_ledger=False`` builds none. Diagnostic
    inspection never builds one.

    ``event_watchers=True`` (the default) adds a durable event watcher store: a
    ``SQLiteEventWatcherStore`` in the same SQLite file, or a
    ``PostgresEventWatcherStore`` on the shared pool. A ``CayuApp`` built on this
    session store without its own ``event_watcher_store`` uses it, so watcher
    cursors survive restarts and a restarted app does not deliver old events
    again. Passing ``CayuApp(event_watcher_store=...)`` still selects any other
    store; ``event_watchers=False`` builds none and leaves the in-memory default.
    Diagnostic inspection never builds one.

    ``notices=True`` (the default) adds a notice store for inbox notices: a
    ``SQLiteNoticeStore`` in the same SQLite file, or a ``PostgresNoticeStore`` on
    the shared pool. A ``CayuApp`` built on this session store without its own
    ``notice_store`` uses it, so the app's notices and knowledge flags are kept for
    people. It raises nothing itself: a notice exists only once the application
    raises one, or registers a knowledge check that finds an entry wrong. Passing
    ``CayuApp(notice_store=...)`` still selects any other store; ``notices=False``
    builds none. Diagnostic inspection never builds one. Nothing connects to
    PostgreSQL during construction.

    ``work_contexts=True`` (the default) adds the store of agents' work contexts and staged
    recall the same way: a ``SQLiteAgentWorkContextStore`` or a
    ``PostgresAgentWorkContextStore``. A ``CayuApp`` built on this session store without its
    own ``work_context_store`` uses it to erase the recall that repeats an erased knowledge
    entry. ``work_contexts=False`` and diagnostic inspection build none.

    ``task_steps=True`` (the default) adds a task step store beside the task store: a
    ``SQLiteTaskStepStore`` in the same SQLite file, or a ``PostgresTaskStepStore`` on
    the shared pool. A ``CayuApp`` built on this task store without its own
    ``task_step_store`` uses it, so a task handler saves its steps with
    ``task_steps(app.task_step_store, task)``. ``task_steps=False`` builds none, and
    neither does ``tasks=False`` or diagnostic inspection.

    ``task_progress=True`` adds a task progress store the same way: a
    ``SQLiteTaskProgressStore`` or a ``PostgresTaskProgressStore``, which a ``CayuApp``
    built on this task store uses unless given its own ``task_progress_store``, so a
    task handler can call ``report_task_progress(app, done=1)``. It is off by default
    because an app with one looks up its running tasks' progress for each activity page
    Cayu Cloud reads. ``tasks=False`` and diagnostic inspection build none.

    ``clock``, when given, is a callable returning a timezone-aware ``datetime`` and is
    passed to every store that takes one (as ``clock``, and as ``ownership_clock`` on
    SQLite stores that take one), including stores built by
    :meth:`ApplicationStores.knowledge_store_for`. On PostgreSQL, task leases and task
    ownership claims keep the database's clock because ``PostgresTaskStore`` has no
    ``ownership_clock``, while product execution and recall delivery leases use the
    injected clock; use SQLite when a test needs to advance task leases.
    """

    if type(tasks) is not bool:
        raise TypeError("tasks must be a bool.")
    if type(product_operations) is not bool:
        raise TypeError("product_operations must be a bool.")
    if type(agent_snapshots) is not bool:
        raise TypeError("agent_snapshots must be a bool.")
    if type(tool_authorization_grants) is not bool:
        raise TypeError("tool_authorization_grants must be a bool.")
    if type(budget_ledger) is not bool:
        raise TypeError("budget_ledger must be a bool.")
    if type(event_watchers) is not bool:
        raise TypeError("event_watchers must be a bool.")
    if type(notices) is not bool:
        raise TypeError("notices must be a bool.")
    if type(work_contexts) is not bool:
        raise TypeError("work_contexts must be a bool.")
    if type(task_steps) is not bool:
        raise TypeError("task_steps must be a bool.")
    if type(task_progress) is not bool:
        raise TypeError("task_progress must be a bool.")
    if clock is not None and not callable(clock):
        raise TypeError("clock must be callable.")
    target = application_store_target(database_url, sqlite_path=sqlite_path)
    if target.backend is SessionStoreBackend.SQLITE:
        assert target.sqlite_path is not None
        return _open_sqlite_stores(
            target.sqlite_path,
            tasks=tasks,
            knowledge_scope=knowledge_scope,
            knowledge_basis_requirement=knowledge_basis_requirement,
            product_operations=product_operations,
            agent_snapshots=agent_snapshots,
            tool_authorization_grants=tool_authorization_grants,
            budget_ledger=budget_ledger,
            event_watchers=event_watchers,
            notices=notices,
            work_contexts=work_contexts,
            task_steps=tasks and task_steps,
            task_progress=tasks and task_progress,
            public_authority_alias_codec=public_authority_alias_codec,
            clock=clock,
        )
    assert target.postgres_dsn is not None
    if pool_max_size is None:
        pool_max_size = configured_database_pool_max()
    elif type(pool_max_size) is not int or pool_max_size < 1:
        raise ValueError("pool_max_size must be a positive integer.")
    if direct_database_url is None:
        direct_database_url = configured_database_direct_url()
    listener_dsn = target.postgres_dsn
    if direct_database_url is not None:
        direct = parse_database_url(
            direct_database_url, source=f"environment:{DATABASE_DIRECT_URL_ENV}"
        )
        if direct.backend is not SessionStoreBackend.POSTGRES or direct.postgres_dsn is None:
            raise SessionStoreTargetError(f"{DATABASE_DIRECT_URL_ENV} must contain a Postgres URL.")
        listener_dsn = direct.postgres_dsn
    return _open_postgres_stores(
        target.postgres_dsn,
        listener_dsn=listener_dsn,
        pool_max_size=pool_max_size,
        tasks=tasks,
        knowledge_scope=knowledge_scope,
        knowledge_basis_requirement=knowledge_basis_requirement,
        product_operations=product_operations,
        agent_snapshots=agent_snapshots,
        tool_authorization_grants=tool_authorization_grants,
        budget_ledger=budget_ledger,
        event_watchers=event_watchers,
        notices=notices,
        work_contexts=work_contexts,
        task_steps=tasks and task_steps,
        task_progress=tasks and task_progress,
        public_authority_alias_codec=public_authority_alias_codec,
        clock=clock,
    )


def _open_sqlite_stores(
    path: Path,
    *,
    tasks: bool,
    knowledge_scope: KnowledgeAccessScope | None,
    knowledge_basis_requirement: KnowledgeBasisRequirement | None,
    product_operations: bool,
    agent_snapshots: bool,
    tool_authorization_grants: bool,
    budget_ledger: bool,
    event_watchers: bool,
    notices: bool,
    work_contexts: bool,
    task_steps: bool,
    task_progress: bool,
    public_authority_alias_codec: PublicAuthorityAliasCodec | None,
    clock: Callable[[], datetime] | None,
) -> ApplicationStores:
    from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
    from cayu.storage.sqlite import SQLiteSessionStore
    from cayu.storage.tasks_sqlite import SQLiteTaskStore

    # Fail before opening any file when the deployment requires PostgreSQL.
    require_sqlite_store_allowed("The application's SQLite stores")
    session_store = SQLiteSessionStore(
        path,
        public_authority_alias_codec=public_authority_alias_codec,
        ownership_clock=clock,
    )
    task_store = SQLiteTaskStore(path, clock=clock, ownership_clock=clock) if tasks else None
    knowledge_store = (
        SQLiteKnowledgeStore(
            path,
            access_scope=knowledge_scope,
            clock=clock,
            basis_requirement=knowledge_basis_requirement,
        )
        if knowledge_scope is not None
        else None
    )
    product_store = None
    if product_operations:
        from cayu.storage.product_operations_sqlite import SQLiteProductOperationStore

        product_store = SQLiteProductOperationStore(path, clock=clock)
    snapshot_store = None
    if agent_snapshots:
        from cayu.snapshots.base import SQLiteAgentSnapshotStore

        snapshot_store = SQLiteAgentSnapshotStore(path)
    grant_store = None
    if tool_authorization_grants:
        from cayu.storage.authorization_grants_sqlite import SQLiteToolAuthorizationGrantStore

        grant_store = SQLiteToolAuthorizationGrantStore(path)
    ledger = None
    watcher_store = None
    notice_store = None
    work_context_store = None
    step_store = None
    progress_store = None
    # Diagnostic inspection is read-only: it never reserves budget, claims events or
    # raises notices.
    if current_diagnostic_store_inspection() is None:
        if budget_ledger:
            from cayu.storage.budget_ledger import SQLiteBudgetLedger

            ledger = SQLiteBudgetLedger(path, clock=clock)
        if event_watchers:
            from cayu.storage.event_watchers import SQLiteEventWatcherStore

            watcher_store = SQLiteEventWatcherStore(path, clock=clock)
        if notices:
            from cayu.storage.notices_sqlite import SQLiteNoticeStore

            notice_store = SQLiteNoticeStore(path)
        if work_contexts:
            from cayu.storage.work_context_sqlite import SQLiteAgentWorkContextStore

            work_context_store = SQLiteAgentWorkContextStore(path, clock=clock)
        if task_steps:
            from cayu.storage.task_steps_sqlite import SQLiteTaskStepStore

            step_store = SQLiteTaskStepStore(path)
        if task_progress:
            from cayu.storage.task_progress_sqlite import SQLiteTaskProgressStore

            progress_store = SQLiteTaskProgressStore(path)
    stores = ApplicationStores(
        backend=SessionStoreBackend.SQLITE,
        session_store=session_store,
        task_store=task_store,
        knowledge_store=knowledge_store,
        product_store=product_store,
        agent_snapshot_store=snapshot_store,
        tool_authorization_grant_store=grant_store,
        budget_ledger=ledger,
        event_watcher_store=watcher_store,
        notice_store=notice_store,
        work_context_store=work_context_store,
        task_step_store=step_store,
        task_progress_store=progress_store,
    )
    stores._knowledge_store_factory = lambda scope: SQLiteKnowledgeStore(
        path,
        access_scope=scope,
        clock=clock,
        basis_requirement=knowledge_basis_requirement,
    )
    return stores


def _open_postgres_stores(
    dsn: str,
    *,
    listener_dsn: str,
    pool_max_size: int,
    tasks: bool,
    knowledge_scope: KnowledgeAccessScope | None,
    knowledge_basis_requirement: KnowledgeBasisRequirement | None,
    product_operations: bool,
    agent_snapshots: bool,
    tool_authorization_grants: bool,
    budget_ledger: bool,
    event_watchers: bool,
    notices: bool,
    work_contexts: bool,
    task_steps: bool,
    task_progress: bool,
    public_authority_alias_codec: PublicAuthorityAliasCodec | None,
    clock: Callable[[], datetime] | None,
) -> ApplicationStores:
    try:
        from psycopg_pool import AsyncConnectionPool

        from cayu.storage.budget_postgres import PostgresBudgetLedger
        from cayu.storage.event_watchers_postgres import PostgresEventWatcherStore
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
        from cayu.storage.migrations import SchemaMode
        from cayu.storage.notices_postgres import PostgresNoticeStore
        from cayu.storage.postgres import PostgresSessionStore
        from cayu.storage.task_progress_postgres import PostgresTaskProgressStore
        from cayu.storage.task_steps_postgres import PostgresTaskStepStore
        from cayu.storage.tasks_postgres import PostgresTaskStore
        from cayu.storage.work_context_postgres import PostgresAgentWorkContextStore
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] not in {"psycopg", "psycopg_pool"}:
            raise
        raise SessionStoreTargetError(
            'PostgreSQL application stores require the postgres extra. Install "cayu[postgres]".'
        ) from exc

    product_store_type: Any = None
    snapshot_store_type: Any = None
    if agent_snapshots:
        from cayu.storage.agent_snapshots_postgres import PostgresAgentSnapshotStore

        snapshot_store_type = PostgresAgentSnapshotStore
    grant_store_type: Any = None
    if tool_authorization_grants:
        from cayu.storage.authorization_grants_postgres import PostgresToolAuthorizationGrantStore

        grant_store_type = PostgresToolAuthorizationGrantStore
    if product_operations:
        from cayu.storage.product_operations_postgres import PostgresProductOperationStore

        product_store_type = PostgresProductOperationStore

    if current_diagnostic_store_inspection() is not None:
        # Diagnostic inspection opens read-only stores, which must own their pools.
        session_store = PostgresSessionStore(
            dsn,
            max_size=pool_max_size,
            public_authority_alias_codec=public_authority_alias_codec,
            clock=clock,
        )
        task_store = PostgresTaskStore(dsn, max_size=pool_max_size, clock=clock) if tasks else None
        knowledge_store = (
            PostgresKnowledgeStore(
                dsn,
                max_size=pool_max_size,
                access_scope=knowledge_scope,
                clock=clock,
                basis_requirement=knowledge_basis_requirement,
            )
            if knowledge_scope is not None
            else None
        )
        stores = ApplicationStores(
            backend=SessionStoreBackend.POSTGRES,
            session_store=session_store,
            task_store=task_store,
            knowledge_store=knowledge_store,
            product_store=(
                product_store_type(dsn, max_size=pool_max_size, clock=clock)
                if product_store_type is not None
                else None
            ),
            agent_snapshot_store=(
                snapshot_store_type(dsn, max_size=pool_max_size) if snapshot_store_type else None
            ),
            tool_authorization_grant_store=(
                grant_store_type(dsn, max_size=pool_max_size) if grant_store_type else None
            ),
        )
        stores._knowledge_store_factory = lambda scope: PostgresKnowledgeStore(
            dsn,
            max_size=pool_max_size,
            read_only=True,
            access_scope=scope,
            clock=clock,
            basis_requirement=knowledge_basis_requirement,
        )
        return stores

    pool = AsyncConnectionPool(
        dsn,
        min_size=1,
        max_size=pool_max_size,
        open=False,
        # Disable server-side prepared statements so pooled traffic works behind a
        # transaction-pooling proxy. A connect option, not a configure callback,
        # keeps the pool acceptable to the task store's mutation boundary.
        kwargs={"prepare_threshold": None},
    )
    session_store = PostgresSessionStore(
        pool=pool,
        schema_mode=SchemaMode.VALIDATE,
        public_authority_alias_codec=public_authority_alias_codec,
        clock=clock,
    )
    task_store = (
        PostgresTaskStore(
            pool=pool,
            schema_mode=SchemaMode.VALIDATE,
            clock=clock,
            task_admission_listener_conninfo=listener_dsn,
        )
        if tasks
        else None
    )
    knowledge_store = (
        PostgresKnowledgeStore(
            pool=pool,
            schema_mode=SchemaMode.VALIDATE,
            access_scope=knowledge_scope,
            clock=clock,
            basis_requirement=knowledge_basis_requirement,
        )
        if knowledge_scope is not None
        else None
    )
    product_store = (
        product_store_type(pool=pool, schema_mode=SchemaMode.VALIDATE, clock=clock)
        if product_store_type is not None
        else None
    )
    stores = ApplicationStores(
        backend=SessionStoreBackend.POSTGRES,
        session_store=session_store,
        task_store=task_store,
        knowledge_store=knowledge_store,
        product_store=product_store,
        agent_snapshot_store=(
            snapshot_store_type(pool=pool, schema_mode=SchemaMode.VALIDATE)
            if snapshot_store_type
            else None
        ),
        tool_authorization_grant_store=(
            grant_store_type(pool=pool, schema_mode=SchemaMode.VALIDATE)
            if grant_store_type
            else None
        ),
        budget_ledger=(
            PostgresBudgetLedger(pool=pool, schema_mode=SchemaMode.VALIDATE, clock=clock)
            if budget_ledger
            else None
        ),
        event_watcher_store=(
            PostgresEventWatcherStore(pool=pool, schema_mode=SchemaMode.VALIDATE)
            if event_watchers
            else None
        ),
        notice_store=(
            PostgresNoticeStore(pool=pool, schema_mode=SchemaMode.VALIDATE) if notices else None
        ),
        work_context_store=(
            PostgresAgentWorkContextStore(pool=pool, schema_mode=SchemaMode.VALIDATE, clock=clock)
            if work_contexts
            else None
        ),
        task_step_store=(
            PostgresTaskStepStore(pool=pool, schema_mode=SchemaMode.VALIDATE)
            if task_steps
            else None
        ),
        task_progress_store=(
            PostgresTaskProgressStore(pool=pool, schema_mode=SchemaMode.VALIDATE)
            if task_progress
            else None
        ),
        pool=pool,
        pool_max_size=pool_max_size,
        task_admission_listener=task_store is not None,
    )
    stores._knowledge_store_factory = lambda scope: PostgresKnowledgeStore(
        pool=pool,
        schema_mode=SchemaMode.VALIDATE,
        access_scope=scope,
        clock=clock,
        basis_requirement=knowledge_basis_requirement,
    )
    return stores


def open_agent_snapshot_store(
    database_url: str | None,
    *,
    sqlite_path: str | os.PathLike[str],
    pool_max_size: int | None = None,
) -> AgentSnapshotStore:
    """Build one agent snapshot store from the same selection as the application stores.

    ``database_url`` is normally ``configured_database_url()``. A PostgreSQL URL
    builds a ``PostgresAgentSnapshotStore`` with its own pool of at most
    ``pool_max_size`` connections (default ``CAYU_DATABASE_POOL_MAX``, else 5). It
    validates revision 120 at first use, so run ``cayu storage migrate`` first.
    ``None`` builds a ``SQLiteAgentSnapshotStore`` at the absolute ``sqlite_path``,
    which refuses to open under ``CAYU_REQUIRE_POSTGRES=1``. The caller owns the
    store; close a PostgreSQL one with ``await store.close()``. Applications that
    already open their stores with :func:`open_application_stores` pass
    ``agent_snapshots=True`` instead to share its pool.
    """

    target = application_store_target(database_url, sqlite_path=sqlite_path)
    if target.backend is SessionStoreBackend.SQLITE:
        from cayu.snapshots.base import SQLiteAgentSnapshotStore

        assert target.sqlite_path is not None
        return SQLiteAgentSnapshotStore(target.sqlite_path)
    assert target.postgres_dsn is not None
    if pool_max_size is None:
        pool_max_size = configured_database_pool_max()
    elif type(pool_max_size) is not int or pool_max_size < 1:
        raise ValueError("pool_max_size must be a positive integer.")
    try:
        import psycopg_pool  # noqa: F401 - report a missing extra before the store's import guard

        from cayu.storage.agent_snapshots_postgres import PostgresAgentSnapshotStore
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] not in {"psycopg", "psycopg_pool"}:
            raise
        raise SessionStoreTargetError(
            'The PostgreSQL agent snapshot store requires the postgres extra. Install "cayu[postgres]".'
        ) from exc
    return PostgresAgentSnapshotStore(target.postgres_dsn, max_size=pool_max_size)


__all__ = ["ApplicationStores", "open_agent_snapshot_store", "open_application_stores"]


def _retrieve_close_outcome(closing: asyncio.Future[None]) -> None:
    if not closing.cancelled():
        closing.exception()
