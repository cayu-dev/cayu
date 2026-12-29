"""One read seam for `cayu task`: a local task store or a Cayu server's task API.

Both readers return tasks in the shape of the Cayu server's task API (``GET
/api/tasks`` and ``GET /api/tasks/{id}``), so the command renders one shape whichever
it read. They also read the sessions run under a task (``SessionQuery.task_id``): their
time breakdown and the event-loop lag recorded on them. ``StoreTaskReader`` takes any
``TaskStore``; ``open_store_task_reader`` opens a SQLite or Postgres one read-only.
``ApiTaskReader`` takes any ``CayuApi``, such as a Cayu Cloud Agent's
(`open_cloud_agent_api`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast
from urllib.parse import quote

from cayu.cli._cloud_agent_api import CayuApi, CayuApiError, CayuApiNotFound
from cayu.cli.store_targets import SessionStoreBackend, SessionStoreTarget
from cayu.tasks._value_filters import TaskValueFilters
from cayu.tasks.operations import OPERATION_ID_METADATA_KEY
from cayu.tasks.records import TaskStatus

if TYPE_CHECKING:
    from cayu.sessions.event_queries import EventQuery
    from cayu.sessions.queries import SessionQuery
    from cayu.sessions.records import EventRecord
    from cayu.sessions.store import SessionStore
    from cayu.tasks.progress import TaskProgress, TaskProgressStore
    from cayu.tasks.records import Task
    from cayu.tasks.step_reading import TaskStepSource
    from cayu.tasks.steps import TaskStepRecord, TaskStepSize
    from cayu.tasks.store import TaskStore

# The server's task list takes at most this many rows per page (`TaskQuery.limit`).
MAX_TASK_PAGE = 1000
# Sessions run under one task that `cayu task show` reads; the rest are left out.
MAX_TASK_SESSIONS = 100
# A session is created after the task it runs under; this allows for clock skew.
_TASK_SESSION_SKEW = timedelta(minutes=5)


@dataclass(frozen=True)
class TaskListRequest:
    """Filters and one page of a newest-updated-first task list."""

    status: TaskStatus | None = None
    # One task type; give ``type`` or ``types``, not both.
    type: str | None = None
    # Tasks of any of these types; empty, with no ``type``, means every type.
    types: tuple[str, ...] = ()
    agent: str | None = None
    session_id: str | None = None
    parent_task_id: str | None = None
    # Only tasks whose input (or metadata) has each of these top-level values, as the
    # task's detail shows them: text as is, numbers by value, booleans as true or false.
    # A run's tasks are ``metadata={"run": RUN}``.
    input: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, str] = field(default_factory=dict)
    # Only tasks created with every one of these labels (``TaskQuery.labels``).
    labels: Mapping[str, str] = field(default_factory=dict)
    limit: int = 50
    offset: int = 0

    def __post_init__(self) -> None:
        if self.type is not None and self.types:
            raise ValueError("Give type or types, not both.")
        # Refuse malformed value filters when the request is made, not when it is read.
        TaskValueFilters.of(self.input, self.metadata)

    @property
    def values(self) -> TaskValueFilters:
        """The ``input`` and ``metadata`` filters."""
        return TaskValueFilters.of(self.input, self.metadata)

    @property
    def matched_types(self) -> tuple[str, ...]:
        """The task types listed; empty means every type."""
        return self.types or (() if self.type is None else (self.type,))


@dataclass(frozen=True)
class TaskLatestRequest:
    """The newest finished tasks, or with ``by`` the newest per input key."""

    types: tuple[str, ...] = ()
    status: TaskStatus | None = TaskStatus.COMPLETED
    by: str | None = None
    agent: str | None = None
    limit: int = 1


class TaskReader(Protocol):
    """Reads tasks from one source; see the module docstring for the row shape."""

    source: dict[str, Any]

    async def list_tasks(self, request: TaskListRequest) -> list[dict[str, Any]]:
        """One page of list rows: no ``input``, ``result``, ``error`` or ``metadata``, but
        the error's ``error_code`` and ``error_summary`` (missing from servers that
        predate them)."""
        ...

    async def load_task(self, task_id: str) -> dict[str, Any] | None:
        """The task's detail, with its result, or ``None`` when there is no such task."""
        ...

    async def latest_tasks(self, request: TaskLatestRequest) -> list[dict[str, Any]]:
        """The newest finished tasks (``TaskStore.latest_tasks``), as task details."""
        ...

    async def check_task_counts(self) -> dict[str, Any]:
        """``TaskStore.check_task_counts`` as JSON (``TaskCountsCheck``)."""
        ...

    async def fenced_tasks(self, *, settle: bool) -> dict[str, Any]:
        """The fenced tasks (``fenced_tasks_report``), or with ``settle`` the ones settled
        because Cloud recorded their worker's run stopped (``settle_fenced_tasks_report``)."""
        ...

    async def task_session_ids(self, task: dict[str, Any]) -> tuple[list[str], bool] | None:
        """The sessions run under the task, oldest first: at most ``MAX_TASK_SESSIONS``,
        and whether more were left out. ``None`` when the source can't list them."""
        ...

    async def session_timing(self, session_id: str) -> dict[str, Any] | None:
        """The session's time breakdown (``SessionTiming``), or ``None`` when the source
        can't say."""
        ...

    async def event_loop_lag(self, session_ids: Sequence[str]) -> dict[str, Any] | None:
        """The worker's event-loop lag recorded on these sessions
        (``read_sessions_event_loop_lag``), or ``None`` when the source can't say."""
        ...

    async def task_progress(self, task_id: str) -> dict[str, Any] | None:
        """The task's reported progress (``TaskProgress``), or ``None`` when it reported
        none or the source keeps no progress."""
        ...

    async def task_steps(
        self, task_id: str, *, after: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        """One page of the task's saved steps and claims (``TaskStepPage``)."""
        ...

    async def task_step(self, task_id: str, step: str) -> dict[str, Any] | None:
        """One saved step with its result (``TaskStepRecord``), or ``None`` when the task
        saved no such step."""
        ...

    async def list_task_groups(
        self,
        *,
        attention: bool = True,
        quiescence_statuses: Sequence[str] | None = None,
        after_group_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """One page of task group inspection summaries."""
        ...

    async def load_task_group(self, group_id: str) -> dict[str, Any] | None:
        """Full inspection detail for one task group, or ``None`` when missing."""
        ...

    async def close(self) -> None: ...


class SQLiteProgressReader:
    """Reads task progress from a SQLite file without writing to it, so a read-only
    snapshot can be inspected; a database without the progress table has none."""

    def __init__(self, path: Path) -> None:
        self._path = path

    async def load_progress(self, task_id: str) -> TaskProgress | None:
        import asyncio
        import sqlite3

        from cayu.storage._task_progress_schema import TASK_PROGRESS_TABLE
        from cayu.tasks.progress import task_progress_record

        def read() -> tuple[Any, ...] | None:
            connection = sqlite3.connect(f"{self._path.resolve().as_uri()}?mode=ro", uri=True)
            try:
                columns = "task_id, done, total, counts_json, updated_at_ms"
                named = connection.execute(f"PRAGMA table_info({TASK_PROGRESS_TABLE})")
                # A file from before progress had a note is read as it is.
                if any(column[1] == "note" for column in named):
                    columns += ", note"
                return connection.execute(
                    f"SELECT {columns} FROM {TASK_PROGRESS_TABLE} WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
            except sqlite3.OperationalError:
                return None
            finally:
                connection.close()

        row = await asyncio.to_thread(read)
        return None if row is None else task_progress_record(*row)

    async def close(self) -> None:
        return None


class SQLiteStepReader:
    """Reads saved task steps from a SQLite file without writing to it, as
    :class:`SQLiteProgressReader` does; a database without the steps table has none."""

    def __init__(self, path: Path) -> None:
        self._path = path

    async def load_step(self, task_id: str, step: str) -> TaskStepRecord | None:
        from cayu.storage._task_step_schema import TASK_STEPS_TABLE
        from cayu.tasks.steps import task_step_ids, task_step_record

        rows = await self._read(
            f"SELECT task_id, step, result_json, saved_at_ms FROM {TASK_STEPS_TABLE} "
            "WHERE task_id = ? AND step = ?",
            task_step_ids(task_id, step),
        )
        return task_step_record(*rows[0]) if rows else None

    async def list_step_sizes(
        self, task_id: str, *, after: str | None = None, limit: int = 100
    ) -> list[TaskStepSize]:
        from cayu.storage._task_step_schema import sqlite_task_step_sizes_query
        from cayu.tasks.steps import (
            optional_task_step_key,
            task_step_key,
            task_step_list_limit,
            task_step_size,
        )

        after = optional_task_step_key(after, "after")
        rows = await self._read(
            sqlite_task_step_sizes_query(),
            (task_step_key(task_id, "task_id"), after, after, task_step_list_limit(limit)),
        )
        return [task_step_size(*row) for row in rows]

    async def _read(self, query: str, values: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        import asyncio
        import sqlite3

        from cayu.storage._task_step_schema import TASK_STEPS_TABLE

        def read() -> list[tuple[Any, ...]]:
            connection = sqlite3.connect(f"{self._path.resolve().as_uri()}?mode=ro", uri=True)
            try:
                known = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                    (TASK_STEPS_TABLE,),
                ).fetchone()
                return [] if known is None else connection.execute(query, values).fetchall()
            finally:
                connection.close()

        return await asyncio.to_thread(read)


class StoreTaskReader:
    """Reads a ``TaskStore`` the caller opened, and its sessions from ``sessions`` when
    given; ``close`` closes both."""

    def __init__(
        self,
        store: TaskStore,
        *,
        source: dict[str, Any],
        sessions: SessionStore | None = None,
        progress: TaskProgressStore | SQLiteProgressReader | None = None,
        steps: TaskStepSource | None = None,
    ) -> None:
        self._store = store
        self._sessions = sessions
        self._progress = progress
        self._steps = steps
        self.source = source

    async def task_progress(self, task_id: str) -> dict[str, Any] | None:
        if self._progress is None:
            return None
        from cayu.storage.migrations import SchemaTooOld

        try:
            progress = await self._progress.load_progress(task_id)
        except SchemaTooOld:
            # A database from before progress was kept has none.
            return None
        return None if progress is None else progress.model_dump(mode="json")

    async def _require_task(self, task_id: str) -> None:
        if await self.load_task(task_id) is None:
            raise ValueError(f"Task not found: {task_id}")

    async def task_steps(
        self, task_id: str, *, after: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        from cayu.storage.migrations import SchemaTooOld
        from cayu.tasks.step_reading import TaskStepPage, read_task_steps

        if self._steps is None:
            raise ValueError("This task source keeps no saved steps.")
        await self._require_task(task_id)
        try:
            page = await read_task_steps(self._steps, task_id, after=after, limit=limit)
        except SchemaTooOld:
            # A database from before steps were kept has none.
            page = TaskStepPage(task_id=task_id, steps=())
        return page.model_dump(mode="json")

    async def task_step(self, task_id: str, step: str) -> dict[str, Any] | None:
        from cayu.storage.migrations import SchemaTooOld

        if self._steps is None:
            raise ValueError("This task source keeps no saved steps.")
        await self._require_task(task_id)
        try:
            record = await self._steps.load_step(task_id, step)
        except SchemaTooOld:
            return None
        return None if record is None else record.model_dump(mode="json")

    async def list_tasks(self, request: TaskListRequest) -> list[dict[str, Any]]:
        from cayu.tasks.index import TaskIndexQuery
        from cayu.tasks.queries import TaskOrder, TaskQuery

        query = TaskQuery(
            status=request.status,
            types=request.matched_types or None,
            assigned_agent_name=request.agent,
            session_id=request.session_id,
            parent_task_id=request.parent_task_id,
            labels=dict(request.labels),
            limit=request.limit,
            offset=request.offset,
            order_by=TaskOrder.UPDATED_AT_DESC,
        )
        if not request.values:
            return [task_projection(task) for task in await self._store.list_tasks(query)]
        # The store can't filter by input or metadata values, so its task index visits
        # every task in one read snapshot (a page can't shift between reads) and keeps the
        # ones the predicate matches, as the server's filtered task list does. With a
        # predicate the index leaves the type, agent, session and parent filters to it.
        values = request.values
        types = request.matched_types

        def matches(task: Task) -> bool:
            return (
                (not types or task.type in types)
                and (request.agent is None or task.assigned_agent_name == request.agent)
                and (request.session_id is None or task.session_id == request.session_id)
                and (
                    request.parent_task_id is None or task.parent_task_id == request.parent_task_id
                )
                and values.matches(task, _redacted)
            )

        result = await self._store.query_task_index(
            TaskIndexQuery(
                filters=query.model_copy(
                    update={
                        "types": None,
                        "assigned_agent_name": None,
                        "session_id": None,
                        "parent_task_id": None,
                    }
                )
            ),
            matches=matches,
        )
        return [task_projection(task) for task in result.items]

    async def load_task(self, task_id: str) -> dict[str, Any] | None:
        task = await self._store.load_task(task_id)
        if task is None:
            return None
        blocking = await self._store.load_blocking_task(task)
        waits_for = None
        if blocking is not None:
            waits_for = {
                "id": blocking.id,
                "type": blocking.type,
                "status": blocking.status.value,
                "worker_id": blocking.worker_id,
            }
        task_group_id: str | None = None
        if self._store.supports_task_groups and (
            task.graph_id is not None or task.retry_series is not None
        ):
            try:
                task_group_id = await self._store.find_task_group_id(task.id)
            except NotImplementedError:
                task_group_id = None
        return {
            **task_projection(task, detail=True),
            "waits_for": waits_for,
            "task_group_id": task_group_id,
        }

    async def list_task_groups(
        self,
        *,
        attention: bool = True,
        quiescence_statuses: Sequence[str] | None = None,
        after_group_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        from datetime import UTC

        from cayu.tasks._group_inspection import (
            ATTENTION_QUIESCENCE_STATUSES,
            inspect_task_group_summary,
        )
        from cayu.tasks.groups import TaskGroupQuiescenceStatus

        if not self._store.supports_task_groups:
            raise CayuApiError("unsupported", "This task store does not support task groups.")
        statuses = (
            tuple(TaskGroupQuiescenceStatus(item) for item in quiescence_statuses)
            if quiescence_statuses
            else (ATTENTION_QUIESCENCE_STATUSES if attention else None)
        )
        try:
            snapshots = await self._store.list_task_groups(
                quiescence_statuses=statuses,
                after_group_id=after_group_id,
                limit=limit,
            )
        except NotImplementedError as exc:
            raise CayuApiError(
                "unsupported", str(exc) or "This task store does not support task groups."
            ) from None
        now = (
            await self._store.lease_clock()
            if self._store.supports_lease_clock
            else datetime.now(UTC)
        )
        return {
            "groups": [inspect_task_group_summary(snapshot, now=now) for snapshot in snapshots],
            "next_after_group_id": (
                snapshots[-1].receipt.group_id if len(snapshots) == limit else None
            ),
        }

    async def load_task_group(self, group_id: str) -> dict[str, Any] | None:
        from datetime import UTC

        from cayu.tasks._group_inspection import inspect_task_group, load_group_inspection_tasks

        if not self._store.supports_task_groups:
            raise CayuApiError("unsupported", "This task store does not support task groups.")
        try:
            snapshot = await self._store.load_task_group(group_id)
        except NotImplementedError as exc:
            raise CayuApiError(
                "unsupported", str(exc) or "This task store does not support task groups."
            ) from None
        if snapshot is None:
            return None
        tasks = await load_group_inspection_tasks(self._store, snapshot)
        now = (
            await self._store.lease_clock()
            if self._store.supports_lease_clock
            else datetime.now(UTC)
        )
        return inspect_task_group(snapshot, tasks=tasks, now=now)

    async def check_task_counts(self) -> dict[str, Any]:
        return (await self._store.check_task_counts()).model_dump(mode="json")

    async def fenced_tasks(self, *, settle: bool) -> dict[str, Any]:
        from cayu.tasks.cloud_worker_exits import fenced_tasks_report

        if settle:
            # Only the Agent can read Cloud's worker exit record for itself.
            raise CayuApiError(
                "unsupported",
                "Settling fenced tasks reads the Agent's worker exit record on Cayu Cloud; "
                "use `cayu task fenced --application NAME --settle`.",
            )
        return dict(await fenced_tasks_report(self._store))

    async def latest_tasks(self, request: TaskLatestRequest) -> list[dict[str, Any]]:
        from cayu.tasks.queries import TaskQuery

        tasks = await self._store.latest_tasks(
            TaskQuery(
                types=request.types or None,
                status=request.status,
                assigned_agent_name=request.agent,
                limit=request.limit,
            ),
            by=request.by,
        )
        return [task_projection(task, detail=True) for task in tasks]

    async def task_session_ids(self, task: dict[str, Any]) -> tuple[list[str], bool] | None:
        if self._sessions is None:
            return None
        ids: list[str] = []
        query = task_session_query(task)
        while True:
            page = await self._sessions.list_sessions(query)
            ids.extend(session.id for session in page.sessions)
            if len(ids) > MAX_TASK_SESSIONS or page.next_cursor is None:
                return ids[:MAX_TASK_SESSIONS], len(ids) > MAX_TASK_SESSIONS
            query = query.model_copy(update={"cursor": page.next_cursor})

    async def session_timing(self, session_id: str) -> dict[str, Any] | None:
        from cayu.sessions._rollup import session_timing

        if self._sessions is None or await self._sessions.load(session_id) is None:
            return None
        return (await session_timing(self._sessions, session_id)).model_dump(mode="json")

    async def event_loop_lag(self, session_ids: Sequence[str]) -> dict[str, Any] | None:
        from cayu.sessions._event_loop_lag import read_sessions_event_loop_lag

        if self._sessions is None:
            return None
        return await read_sessions_event_loop_lag(self._sessions, session_ids)

    async def close(self) -> None:
        for store in (self._store, self._sessions, self._progress, self._steps):
            close = getattr(store, "close", None)
            if close is not None:
                await close()


class ApiTaskReader:
    """Reads a Cayu server's task API; ``close`` closes the API client."""

    def __init__(self, api: CayuApi, *, source: dict[str, Any]) -> None:
        self._api = api
        self.source = source

    async def list_tasks(self, request: TaskListRequest) -> list[dict[str, Any]]:
        from cayu.tasks.queries import TaskOrder

        types = request.matched_types
        query: dict[str, str | list[str]] = {
            key: value
            for key, value in {
                **_type_query(types),
                "status": None if request.status is None else request.status.value,
                "assigned_agent_name": request.agent,
                "session_id": request.session_id,
                "parent_task_id": request.parent_task_id,
                "limit": str(request.limit),
                "offset": str(request.offset),
                "order_by": TaskOrder.UPDATED_AT_DESC.value,
            }.items()
            if value is not None
        }
        if request.values:
            self._require_surface(
                "task_value_filters", "can't filter tasks by input, metadata or run"
            )
            if any(key == OPERATION_ID_METADATA_KEY for key, _value in request.values.metadata):
                # Such a server would answer with no tasks, as if none had been created.
                self._require_surface(
                    "task_operation_ids", "doesn't record the operation id of its tasks"
                )
            query["input"] = [f"{key}={value}" for key, value in request.values.input]
            query["metadata"] = [f"{key}={value}" for key, value in request.values.metadata]
        if request.labels:
            self._require_surface("task_label_filters", "can't filter tasks by label")
            query["label"] = [f"{key}={value}" for key, value in request.labels.items()]
        body = self._task_list(self._api.get("/tasks", query=query, resource="tasks"))
        if types and any(row["type"] not in types for row in body):
            # A server that predates `types` ignores it and lists every type.
            raise CayuApiError(
                "unsupported",
                f"{self._api.description} can't list several task types at once; "
                "list one --type at a time.",
            )
        return body

    def _require_surface(self, surface: str, missing: str) -> None:
        # A server without the filters ignores them and lists other tasks.
        capability = self._api.get("/contract", resource="server capabilities")
        for key in ("capabilities", "surfaces", surface, "read", "enabled"):
            capability = capability.get(key) if isinstance(capability, dict) else None
        if capability is not True:
            raise CayuApiError(
                "unsupported",
                f"{self._api.description} {missing}; its Cayu predates that.",
            )

    async def latest_tasks(self, request: TaskLatestRequest) -> list[dict[str, Any]]:
        query: dict[str, str | list[str]] = {
            key: value
            for key, value in {
                **_type_query(request.types),
                "status": None if request.status is None else request.status.value,
                "by": request.by,
                "assigned_agent_name": request.agent,
                "limit": str(request.limit),
            }.items()
            if value is not None
        }
        try:
            body = self._api.get("/tasks/latest", query=query, resource="tasks")
        except CayuApiNotFound:
            # A server that predates the route reads `latest` as a task id.
            raise CayuApiError(
                "unsupported",
                f"{self._api.description} can't read the latest tasks; its Cayu predates "
                "`GET /tasks/latest`.",
            ) from None
        return self._task_list(body)

    async def check_task_counts(self) -> dict[str, Any]:
        from cayu.tasks.index import TaskCountsCheck

        try:
            body = self._api.get("/tasks/counts/check", resource="tasks")
        except CayuApiNotFound:
            raise CayuApiError(
                "unsupported",
                f"{self._api.description} can't check task counts; its Cayu predates "
                "`GET /tasks/counts/check`.",
            ) from None
        try:
            return TaskCountsCheck.model_validate(body).model_dump(mode="json")
        except ValueError:
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned invalid task counts."
            ) from None

    async def fenced_tasks(self, *, settle: bool) -> dict[str, Any]:
        try:
            body = (
                self._api.post("/fenced-tasks/settle", {}, resource="tasks")
                if settle
                else self._api.get("/fenced-tasks", resource="tasks")
            )
        except CayuApiNotFound:
            body = None
        key = "settled" if settle else "tasks"
        if body is None:
            raise CayuApiError(
                "unsupported",
                f"{self._api.description} can't list or settle fenced tasks; its Cayu "
                "predates `GET /fenced-tasks`.",
            )
        if not isinstance(body, dict) or not isinstance(body.get(key), list):
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned an invalid fenced-task report."
            )
        return cast("dict[str, Any]", body)

    def _task_list(self, body: object) -> list[dict[str, Any]]:
        if not isinstance(body, list) or not all(_is_task_row(row) for row in body):
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned an invalid task list."
            )
        return cast("list[dict[str, Any]]", body)

    async def load_task(self, task_id: str) -> dict[str, Any] | None:
        try:
            body = self._api.get(f"/tasks/{quote(task_id, safe='')}", resource="tasks")
        except CayuApiNotFound:
            return None
        if not _is_task_row(body):
            raise CayuApiError("not_cayu", f"{self._api.description} returned an invalid task.")
        return {**body, "task_group_id": body.get("task_group_id")}

    async def task_session_ids(self, task: dict[str, Any]) -> tuple[list[str], bool] | None:
        from cayu.cli._agent_session_reader import AgentSessionReader

        try:
            page = await AgentSessionReader(self._api).list_sessions(task_session_query(task))
        except CayuApiError as exc:
            # A server without session reads, an Agent whose Cayu predates the task filter,
            # or one that didn't answer just now.
            if exc.category in {"unsupported", "not_found"} or exc.transient:
                return None
            raise
        ids = [row["id"] for row in page.rows if isinstance(row.get("id"), str)]
        return ids[:MAX_TASK_SESSIONS], len(ids) > MAX_TASK_SESSIONS

    async def session_timing(self, session_id: str) -> dict[str, Any] | None:
        from cayu.cli._agent_session_reader import AgentSessionReader

        try:
            return AgentSessionReader(self._api).timing(session_id)
        except ValueError:
            # The task names a session the server no longer has.
            return None
        except CayuApiError as exc:
            if not exc.transient:
                raise
            # The server didn't answer just now; the task itself was read.
            return None

    async def event_loop_lag(self, session_ids: Sequence[str]) -> dict[str, Any] | None:
        from cayu.cli._agent_session_reader import AgentSessionReader
        from cayu.sessions._event_loop_lag import read_sessions_event_loop_lag

        try:
            return await read_sessions_event_loop_lag(
                _SkipMissingSessions(AgentSessionReader(self._api)), session_ids
            )
        except CayuApiError as exc:
            # An Agent whose Cayu predates the record refuses its event type; the server
            # may also not have answered just now. The task itself was read.
            if exc.category in {"request_rejected", "unsupported"} or exc.transient:
                return None
            raise

    async def task_progress(self, task_id: str) -> dict[str, Any] | None:
        try:
            body = self._api.get(f"/tasks/{quote(task_id, safe='')}/progress", resource="tasks")
        except CayuApiNotFound:
            # No progress reported, no progress store, or no such task.
            return None
        except CayuApiError as exc:
            # A server from before progress, a caller its role doesn't let read it, or a
            # server that didn't answer just now: the task shows without progress.
            if exc.category in {"unsupported", "forbidden"} or exc.transient:
                return None
            raise
        if not isinstance(body, dict) or type(body.get("done")) is not int:
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned invalid task progress."
            )
        return body

    @staticmethod
    def _steps_not_read(task_id: str, answer: CayuApiNotFound) -> Exception:
        # Asked with the steps rather than before them: a task's own route takes no slash.
        if answer.detail == "Task was not found.":
            return ValueError(f"Task not found: {task_id}")
        return answer

    async def task_steps(
        self, task_id: str, *, after: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        from cayu.tasks.step_reading import TaskStepPage

        query = {"task_id": task_id, "limit": str(limit)}
        if after is not None:
            query["after"] = after
        try:
            body = self._api.get("/task-steps", query=query, resource="task steps")
        except CayuApiNotFound as exc:
            raise self._steps_not_read(task_id, exc) from None
        try:
            return TaskStepPage.model_validate(body).model_dump(mode="json")
        except ValueError:
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned invalid task steps."
            ) from None

    async def task_step(self, task_id: str, step: str) -> dict[str, Any] | None:
        from cayu.tasks.step_reading import TASK_STEP_MISSING
        from cayu.tasks.steps import TaskStepRecord

        query = {"task_id": task_id, "step": step}
        try:
            body = self._api.get(
                "/task-steps/result", query=query, resource="task steps", any_size=True
            )
        except CayuApiNotFound as exc:
            if exc.detail == TASK_STEP_MISSING:
                return None
            raise self._steps_not_read(task_id, exc) from None
        try:
            return TaskStepRecord.model_validate(body).model_dump(mode="json")
        except ValueError:
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned an invalid task step."
            ) from None

    def _task_groups_unsupported(self) -> CayuApiError:
        return CayuApiError(
            "unsupported",
            f"{self._api.description} can't read task groups; its Cayu predates "
            "`GET /task-groups`.",
        )

    def _check_older_server_for_task_groups(self, original: CayuApiError) -> None:
        if original.category == "unsupported" and original.status_code == 404:
            raise self._task_groups_unsupported() from None
        if original.category in {"not_served", "not_cayu"}:
            try:
                self._api.get("/app", resource="agent")
            except CayuApiError:
                raise original from None
            raise self._task_groups_unsupported() from None

    async def list_task_groups(
        self,
        *,
        attention: bool = True,
        quiescence_statuses: Sequence[str] | None = None,
        after_group_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        query: dict[str, str | list[str]] = {"limit": str(limit)}
        if quiescence_statuses:
            query["quiescence_status"] = list(quiescence_statuses)
        else:
            query["attention"] = "true" if attention else "false"
        if after_group_id is not None:
            query["after_group_id"] = after_group_id
        try:
            body = self._api.get("/task-groups", query=query, resource="task groups")
        except CayuApiNotFound:
            raise self._task_groups_unsupported() from None
        except CayuApiError as exc:
            self._check_older_server_for_task_groups(exc)
            raise
        if not isinstance(body, dict) or not isinstance(body.get("groups"), list):
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned an invalid task group page."
            )
        return cast("dict[str, Any]", body)

    async def load_task_group(self, group_id: str) -> dict[str, Any] | None:
        from cayu.tasks._group_inspection import TASK_GROUP_NOT_FOUND

        try:
            body = self._api.get(f"/task-groups/{quote(group_id, safe='')}", resource="task groups")
        except CayuApiNotFound as exc:
            if exc.detail == TASK_GROUP_NOT_FOUND:
                return None
            raise self._task_groups_unsupported() from None
        except CayuApiError as exc:
            self._check_older_server_for_task_groups(exc)
            raise
        if not isinstance(body, dict) or not isinstance(body.get("group_id"), str):
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned an invalid task group."
            )
        return cast("dict[str, Any]", body)

    async def close(self) -> None:
        self._api.close()


class _SkipMissingSessions:
    """Reads events as ``reader`` does, finding none for a session the server no longer
    has."""

    def __init__(self, reader: Any) -> None:
        self._reader = reader

    async def query_events(self, query: EventQuery) -> list[EventRecord]:
        try:
            return await self._reader.query_events(query)
        except ValueError:
            return []


def task_session_query(task: dict[str, Any]) -> SessionQuery:
    """The first page of the sessions run under ``task``, oldest first."""

    from cayu.sessions.queries import SessionOrder, SessionQuery

    created = _instant(task.get("created_at"))
    return SessionQuery(
        task_id=task["id"],
        created_since=None if created is None else created - _TASK_SESSION_SKEW,
        order_by=SessionOrder.CREATED_AT_ASC,
        # One more than shown says whether more were left out.
        limit=MAX_TASK_SESSIONS + 1,
    )


def _instant(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        instant = datetime.fromisoformat(value)
    except ValueError:
        return None
    return instant if instant.tzinfo is not None else None


def open_store_task_reader(target: SessionStoreTarget) -> StoreTaskReader:
    """Open the task store in ``target``'s database read-only."""

    from cayu.storage import migrations as schema

    if target.backend is SessionStoreBackend.SQLITE:
        path = target.sqlite_path
        if path is None:
            raise AssertionError("Resolved SQLite target has no path.")
        if not path.is_file():
            raise ValueError(f"No SQLite database exists at {path}.")
        from cayu.storage import SQLiteTaskStore

        store: TaskStore = SQLiteTaskStore(
            path, schema_mode=schema.SchemaMode.VALIDATE, read_only=True
        )
        return StoreTaskReader(
            store,
            source={"kind": "sqlite", "path": str(path)},
            sessions=_session_store(target),
            progress=SQLiteProgressReader(path),
            steps=SQLiteStepReader(path),
        )
    if target.postgres_dsn is None:
        raise AssertionError("Resolved Postgres target has no DSN.")
    from cayu.storage import PostgresTaskStore

    store = PostgresTaskStore(
        target.postgres_dsn, schema_mode=schema.SchemaMode.VALIDATE, read_only=True
    )
    from cayu.storage.task_progress_postgres import PostgresTaskProgressReader
    from cayu.storage.task_steps_postgres import PostgresTaskStepStore

    return StoreTaskReader(
        store,
        source={"kind": "postgres"},
        sessions=_session_store(target),
        progress=PostgresTaskProgressReader(
            target.postgres_dsn, schema_mode=schema.SchemaMode.VALIDATE
        ),
        steps=PostgresTaskStepStore(target.postgres_dsn, schema_mode=schema.SchemaMode.VALIDATE),
    )


def _session_store(target: SessionStoreTarget) -> SessionStore:
    """The session store in the task store's database, opened read-only."""

    from cayu.storage import migrations as schema

    if target.backend is SessionStoreBackend.SQLITE:
        from cayu.storage import SQLiteSessionStore

        assert target.sqlite_path is not None
        return SQLiteSessionStore(
            target.sqlite_path, schema_mode=schema.SchemaMode.VALIDATE, read_only=True
        )
    from cayu.storage import PostgresSessionStore

    assert target.postgres_dsn is not None
    return PostgresSessionStore(
        target.postgres_dsn, schema_mode=schema.SchemaMode.VALIDATE, read_only=True
    )


def _redacted(value: Any, _field: str) -> Any:
    """A local task's input or metadata as `cayu task show` prints it, so a hidden value
    never selects a task."""

    from cayu.sessions._call_inspection import redact_inspection_value

    return redact_inspection_value(value)


def task_projection(task: Task, *, detail: bool = False) -> dict[str, Any]:
    """A local task in the server's public task shape (list row, or detail)."""

    from cayu.tasks.records import task_error_code, task_error_summary
    from cayu.tasks.restart import restarts_after_stop

    row: dict[str, Any] = {
        "id": task.id,
        "graph_id": task.graph_id,
        "prerequisite_task_ids": list(task.prerequisite_task_ids),
        "concurrency_key": task.concurrency_key,
        "type": task.type,
        "title": task.title,
        "description": task.description,
        "status": task.status.value,
        "status_reason": task.status_reason,
        "status_payload": task.status_payload,
        "error_code": task_error_code(task),
        "error_summary": task_error_summary(task),
        "session_id": task.session_id,
        "parent_task_id": task.parent_task_id,
        "assigned_agent_name": task.assigned_agent_name,
        "available_at": _iso(task.available_at),
        "worker_id": task.worker_id,
        "lease_expires_at": _iso(task.lease_expires_at),
        "created_at": task.created_at.isoformat(),
        "updated_at": task.updated_at.isoformat(),
        "completed_at": _iso(task.completed_at),
        "retry_series": None if task.retry_series is None else _retry_series(task),
        "schedule": None if task.schedule is None else _schedule(task),
        "restarts_after_stop": restarts_after_stop(task),
    }
    if detail:
        row.update(
            input=task.input,
            result=task.result,
            error=task.error,
            metadata=task.metadata,
            started_at=_iso(task.started_at),
            first_started_at=_iso(task.first_started_at),
        )
    return row


def _retry_series(task: Task) -> dict[str, Any]:
    series = task.retry_series
    assert series is not None
    projected = series.model_dump(mode="json", warnings=False, exclude={"authority_sha256"})
    projected["cumulative_tokens"] = str(series.cumulative_tokens)
    projected["tokens_remaining"] = (
        None if series.tokens_remaining is None else str(series.tokens_remaining)
    )
    projected["policy"]["max_total_tokens"] = (
        None if series.policy.max_total_tokens is None else str(series.policy.max_total_tokens)
    )
    return projected


def _schedule(task: Task) -> dict[str, Any]:
    # Like the server, show the controls and times, not the schedule's content hashes.
    schedule = task.schedule
    assert schedule is not None
    return {
        "schema_version": schedule.schema_version,
        "revision": schedule.revision,
        "admitted_at": _iso(schedule.admitted_at),
        "policy": {
            "expires_at": _iso(schedule.policy.expires_at),
            "misfire_policy": schedule.policy.misfire_policy.value,
            "misfire_grace_seconds": schedule.policy.misfire_grace_seconds,
        },
    }


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _type_query(types: tuple[str, ...]) -> dict[str, str | list[str] | None]:
    # One type goes as `type`, which every server reads; several as `types`.
    return {
        "type": types[0] if len(types) == 1 else None,
        "types": list(types) if len(types) > 1 else None,
    }


def _is_task_row(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    row = cast("dict[str, Any]", value)
    return all(isinstance(row.get(key), str) for key in ("id", "status", "type"))


def open_writable_task_store(target: SessionStoreTarget) -> tuple[Any, dict[str, Any]]:
    """The task store in ``target``'s database, opened for writing (never migrated), and its
    source as command output names it."""

    from cayu.cli.store_targets import SessionStoreBackend
    from cayu.storage import migrations as schema

    if target.backend is SessionStoreBackend.SQLITE:
        path = target.sqlite_path
        assert path is not None
        if not path.is_file():
            raise ValueError(f"No SQLite database exists at {path}.")
        from cayu.storage import SQLiteTaskStore

        return (
            SQLiteTaskStore(path, schema_mode=schema.SchemaMode.VALIDATE),
            {"kind": "sqlite", "path": str(path)},
        )
    assert target.postgres_dsn is not None
    from cayu.storage import PostgresTaskStore

    return (
        PostgresTaskStore(target.postgres_dsn, schema_mode=schema.SchemaMode.VALIDATE),
        {"kind": "postgres"},
    )
