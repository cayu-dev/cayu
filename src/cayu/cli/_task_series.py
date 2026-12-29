"""`cayu task series`: list, show, pause, resume, skip and delete recurring task series.

Series live in the task store (``TaskStore.save_task_series``). These commands work
on a local store (``--sqlite``, ``--postgres`` or the project's) directly, and on a
running server (``--server-url``) or a Cayu Cloud Agent (``--application``) through
its ``/task-series`` routes; an Agent whose Cayu predates them gets a clear error. Each
occurrence is an ordinary task whose metadata names its series, so
``cayu task list --metadata cayu_series_id=ID`` lists a series' occurrences anywhere task
reads work. ``skip`` cancels one occurrence with its schedule revision, read from the
task, which is how a managed schedule is cancelled.
"""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING, Any

from cayu.cli._output import add_output_options, print_table
from cayu.cli._read_targets import ReadTarget, add_read_target_options

if TYPE_CHECKING:
    from cayu.tasks.series import TaskSeriesState

CLI_SCHEMA_VERSION = "1"
_DEFAULT_LIMIT = 100


def add_series_parser(commands: Any) -> None:
    series = commands.add_parser(
        "series",
        help="List, show, pause, resume, skip or delete recurring task series.",
        description=(
            "Recurring task series kept in the task store: a local one (--sqlite, --postgres "
            "or the project's), a running server (--server-url) or a Cloud Agent "
            "(--application). List a series' occurrences with "
            "`cayu task list --metadata cayu_series_id=ID`."
        ),
    )
    actions = series.add_subparsers(dest="series_command", required=True)
    listing = actions.add_parser(
        "list",
        help="List the stored series.",
        description=(
            "List the stored series by id: whether each is paused, its rule and the "
            "occurrence queued last. Inspect one with `cayu task series show ID`."
        ),
    )
    listing.add_argument("--limit", type=int, default=_DEFAULT_LIMIT, help="At most this many.")
    listing.add_argument("--offset", type=int, default=0, help="Skip this many first.")
    show = actions.add_parser(
        "show",
        help="Show one series.",
        description=(
            "Show one stored series. List its occurrences with "
            "`cayu task list --metadata cayu_series_id=ID`."
        ),
    )
    pause = actions.add_parser(
        "pause",
        help="Pause a series: an occurrence that ends queues nothing more.",
        description=(
            "Pause a series: an occurrence that ends queues nothing more, and the one "
            "already queued stays. Continue it with `cayu task series resume ID`."
        ),
    )
    resume = actions.add_parser(
        "resume",
        help="Resume a series; queue its next occurrence if nothing is queued.",
        description=(
            "Resume a paused series and queue its next occurrence if nothing is queued. "
            "Check it with `cayu task series show ID`."
        ),
    )
    skip = actions.add_parser(
        "skip",
        help="Cancel the series' queued occurrence; the series goes on with the next one.",
        description=(
            "Cancel one occurrence of a stored series: the one queued now, or the occurrence "
            "--task names. It sends a revision-fenced schedule cancellation with the "
            "revision read from the task, which `cayu task cancel` can't do for a managed "
            "schedule. The cancellation ends the occurrence, so the series queues its next "
            "one in the same transaction, and the skipped time isn't queued again. An "
            "occurrence a worker is running is asked to stop, as `cayu task cancel` asks, "
            "and the series goes on once it has stopped. Check it with "
            "`cayu task series show ID`."
        ),
    )
    skip.add_argument(
        "--task",
        dest="task_id",
        metavar="TASK_ID",
        help="This occurrence of the series instead of the one queued now.",
    )
    delete = actions.add_parser(
        "delete",
        help="Delete a series; its tasks stay.",
        description=(
            "Delete a stored series; its tasks stay, and an occurrence that ends queues "
            "nothing more. Find what is left with "
            "`cayu task list --metadata cayu_series_id=ID`."
        ),
    )
    for parser in (show, pause, resume, skip, delete):
        parser.add_argument("series_id")
    for parser in (listing, show, pause, resume, skip, delete):
        add_read_target_options(parser)
        add_output_options(parser, formats=("table", "json"), default="table")


def _open_store(target: ReadTarget) -> tuple[Any, dict[str, Any]]:
    """The series store for ``target``: its local database's task store, opened for writing
    (never migrated), or an agent's API for ``--server-url`` and ``--application``."""

    from cayu.cli._task_readers import open_writable_task_store

    if target.store is None:
        return _open_api(target)
    store, source = open_writable_task_store(target.store)
    return _LocalSeriesStore(store), source


class _LocalSeriesStore:
    """A local task store, with the occurrence reads and the fenced cancellation as the
    agent's API answers them, so ``skip`` reads both the same way."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    async def load_occurrence(self, task_id: str) -> dict[str, Any] | None:
        task = await self._store.load_task(task_id)
        return None if task is None else task.model_dump(mode="json")

    async def cancel_occurrence(
        self, task_id: str, *, operation_id: str, expected_revision: int
    ) -> str:
        from cayu.tasks.scheduling import TaskScheduleCancelRequest, TaskScheduleConflict

        try:
            receipt = await self._store.cancel_scheduled_task(
                TaskScheduleCancelRequest(
                    task_id=task_id,
                    operation_id=operation_id,
                    expected_revision=expected_revision,
                )
            )
        except (KeyError, TaskScheduleConflict):
            raise _changed(task_id) from None
        return receipt.type.value


_UNSUPPORTED_HINT = (
    "List a series' occurrences with `cayu task list --metadata cayu_series_id=ID` instead."
)


def _state(answer: Any) -> TaskSeriesState:
    from cayu.tasks.series import TaskSeriesState

    if not isinstance(answer, dict) or not isinstance(answer.get("state"), dict):
        raise ValueError("The agent returned an unusable task series.")
    return TaskSeriesState.model_validate(answer["state"])


class _ApiSeriesStore:
    """The task-series store methods these commands use, through an agent's API."""

    def __init__(self, api: Any) -> None:
        self._api = api
        self._discovered = False

    def _call(self, call: Any) -> Any:
        from cayu.cli._cloud_agent_api import CayuApiError

        try:
            if not self._discovered:
                # Find the API first, so a missing series route reads as an older Cayu.
                self._api.get("/app", resource="agent")
                self._discovered = True
            return call()
        except CayuApiError as exc:
            if exc.category == "unsupported":
                raise ValueError(f"{exc} {_UNSUPPORTED_HINT}") from None
            raise

    @staticmethod
    def _path(series_id: str, action: str = "") -> str:
        from urllib.parse import quote

        return f"/task-series/{quote(series_id, safe='')}{action}"

    async def list_task_series(self, *, limit: int, offset: int) -> list[TaskSeriesState]:
        page = self._call(
            lambda: self._api.get(
                "/task-series",
                query={"limit": str(limit), "offset": str(offset)},
                resource="task series",
            )
        )
        if not isinstance(page, dict) or not isinstance(page.get("series"), list):
            raise ValueError("The agent returned an unusable task series page.")
        return [_state(item) for item in page["series"]]

    async def load_task_series(self, series_id: str) -> TaskSeriesState | None:
        from cayu.cli._cloud_agent_api import CayuApiNotFound

        try:
            state = self._call(lambda: self._api.get(self._path(series_id), resource="task series"))
        except CayuApiNotFound:
            return None
        return _state(state)

    async def set_task_series_paused(self, series_id: str, paused: bool) -> TaskSeriesState:
        from cayu.cli._cloud_agent_api import CayuApiNotFound

        action = "/pause" if paused else "/resume"
        try:
            state = self._call(
                lambda: self._api.mutate(self._path(series_id, action), {}, resource="task series")
            )
        except CayuApiNotFound:
            raise KeyError(series_id) from None
        return _state(state)

    async def delete_task_series(self, series_id: str) -> bool:
        from cayu.cli._cloud_agent_api import CayuApiNotFound

        try:
            self._call(
                lambda: self._api.mutate(
                    self._path(series_id, "/delete"), {}, resource="task series"
                )
            )
        except CayuApiNotFound:
            return False
        return True

    async def load_occurrence(self, task_id: str) -> dict[str, Any] | None:
        # By query, not path: an occurrence id holds its series id, which may hold a slash.
        tasks = self._call(lambda: self._api.get("/tasks", query={"ids": task_id}, resource="task"))
        if tasks == []:
            return None
        if (
            not isinstance(tasks, list)
            or len(tasks) != 1
            or not isinstance(tasks[0], dict)
            or tasks[0].get("id") != task_id
        ):
            raise ValueError("The agent returned an unusable task.")
        return tasks[0]

    async def cancel_occurrence(
        self, task_id: str, *, operation_id: str, expected_revision: int
    ) -> str:
        from cayu.cli._cloud_agent_api import CayuApiError

        body = {
            "task_id": task_id,
            "operation_id": operation_id,
            "expected_revision": expected_revision,
        }
        try:
            receipt = self._call(
                lambda: self._api.mutate("/tasks/schedule/cancel", body, resource="task schedule")
            )
        except CayuApiError as exc:
            # 404: gone since it was read; 409: its schedule moved on since.
            if exc.status_code in {404, 409}:
                raise _changed(task_id) from None
            raise
        if not isinstance(receipt, dict) or receipt.get("task_id") != task_id:
            raise ValueError("The agent returned an unusable schedule receipt.")
        return str(receipt.get("type"))

    async def close(self) -> None:
        self._api.close()


def _retry(task_id: str) -> str:
    # Every retry names the occurrence: the series' next one may have moved on since.
    return f"`cayu task series skip SERIES_ID --task {task_id}`"


def _changed(task_id: str) -> ValueError:
    return ValueError(
        f"Task {task_id} changed while it was being skipped; check it with "
        f"`cayu task show {task_id}` and run {_retry(task_id)} again."
    )


def _unconfirmed(task_id: str, exc: Exception) -> ValueError:
    return ValueError(
        f"{exc} The agent may have skipped occurrence {task_id}; run {_retry(task_id)} "
        "to find out, so no other occurrence is skipped."
    )


#: The schedule operation of a skip at one revision: a skip retried at the same revision
#: is the same request, so the store returns its first receipt; the revision keeps it
#: from meeting the content of a skip sent at another one.
def _skip_operation(revision: int) -> str:
    return f"task-series-skip-r{revision}"


async def _skip(store: Any, series_id: str, task_id: str | None) -> dict[str, Any]:
    """Cancel ``series_id``'s queued occurrence, or ``task_id``; return what happened."""

    from cayu.cli._cloud_agent_api import CayuApiError
    from cayu.tasks.bulk_cancellation import _CANCELLATION_REQUESTED
    from cayu.tasks.records import _TERMINAL_TASK_STATUSES
    from cayu.tasks.restart import WORKER_LOSS_FENCE_CODES
    from cayu.tasks.series import SERIES_ID_METADATA_KEY

    state = await store.load_task_series(series_id)
    if state is None:
        raise ValueError(f"No task series {series_id}.")
    if task_id is None:
        task_id = state.next_task_id
        if task_id is None:
            raise ValueError(f"Series {series_id} has no occurrence queued.")
    task = await store.load_occurrence(task_id)
    if task is None:
        raise ValueError(f"No task {task_id}.")
    metadata = task.get("metadata")
    if not isinstance(metadata, dict) or metadata.get(SERIES_ID_METADATA_KEY) != series_id:
        raise ValueError(f"Task {task_id} isn't an occurrence of series {series_id}.")
    status = task.get("status")
    if status == "cancelled":
        outcome = "already_cancelled"
    elif status in _TERMINAL_TASK_STATUSES:
        raise ValueError(f"Occurrence {task_id} already ended ({status}).")
    elif task.get("status_reason") in _CANCELLATION_REQUESTED:
        payload = task.get("status_payload")
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict) and error.get("code") in WORKER_LOSS_FENCE_CODES:
            # Fenced because its worker was lost: settling it may still run it again.
            raise ValueError(
                f"Occurrence {task_id} is fenced after its worker was lost, not skipped; "
                "settle it (`cayu guide lost-worker`) before skipping it."
            )
        outcome = "already_stopping"
    else:
        schedule = task.get("schedule")
        revision = schedule.get("revision") if isinstance(schedule, dict) else None
        if type(revision) is not int:
            raise ValueError(f"Task {task_id} has no managed schedule.")
        try:
            kind = await store.cancel_occurrence(
                task_id, operation_id=_skip_operation(revision), expected_revision=revision
            )
        except CayuApiError as exc:
            if exc.category != "outcome_unknown":
                raise
            # The cancellation may have gone through and moved the series on, so a plain
            # rerun would skip the next occurrence too.
            raise _unconfirmed(task_id, exc) from None
        outcome = "cancelled" if kind == "task.schedule_cancelled" else "stopping"
    try:
        after = await store.load_task_series(series_id)
    except (CayuApiError, ValueError, OSError):
        # The skip stands; only the series' new state is unknown, which isn't deletion.
        return {"task_id": task_id, "outcome": outcome, "state": None, "series_read": False}
    return {"task_id": task_id, "outcome": outcome, "state": after, "series_read": True}


_SKIP_TEXT = {
    "cancelled": "Skipped occurrence {task}.",
    "already_cancelled": "Occurrence {task} was already cancelled.",
    "stopping": "Asked the worker running occurrence {task} to stop; it is cancelled once "
    "its handler has stopped.",
    "already_stopping": "Occurrence {task} was already asked to stop.",
}


def _open_api(target: ReadTarget) -> tuple[Any, dict[str, Any]]:
    if target.server_url is not None:
        from cayu.cli._cloud_agent_api import CayuApi
        from cayu.cli.diagnostics import read_authorization

        api = CayuApi(
            target.server_url,
            authorization=read_authorization(target.authorization_env),
            timeout_seconds=target.timeout_seconds,
        )
        return _ApiSeriesStore(api), {"kind": "server", "url": target.server_url}
    from cayu.cli._cloud_agent_api import open_cloud_agent_api

    assert target.application is not None
    api = open_cloud_agent_api(
        target.application,
        context=target.context,
        timeout_seconds=target.timeout_seconds,
        wake_timeout_seconds=target.wake_timeout_seconds,
        offers_wake_option=True,
    )
    return _ApiSeriesStore(api), {"kind": "cayu_cloud", "application": target.application}


def series_row(state: TaskSeriesState) -> dict[str, Any]:
    recurrence = state.series.recurrence
    row: dict[str, Any] = {
        "series_id": state.series.series_id,
        "paused": state.paused,
        "type": state.series.task.type,
        "rule": (
            f"cron {recurrence.cron}"
            if recurrence.cron is not None
            else f"every {recurrence.every_seconds}s"
        ),
        "timezone": recurrence.timezone,
    }
    if recurrence.skipped_times == "shift":
        row["skipped_times"] = recurrence.skipped_times
    row.update(
        {
            "next_task_id": state.next_task_id,
            "retry_attempts": (
                None
                if state.series.retry_policy is None
                else state.series.retry_policy.max_attempts
            ),
            "missed_occurrences": state.missed_occurrences,
            "last_missed_at": None
            if state.last_missed_at is None
            else state.last_missed_at.isoformat(),
            "revision": state.revision,
            "updated_at": state.updated_at.isoformat(),
        }
    )
    return row


_COLUMNS = ("series_id", "paused", "type", "rule", "timezone", "next_task_id", "updated_at")


async def run_series(args: argparse.Namespace, target: ReadTarget) -> int:
    from cayu.sessions._call_inspection import redact_inspection_value

    store, source = _open_store(target)
    try:
        command = args.series_command
        if command == "list":
            states = await store.list_task_series(limit=args.limit, offset=args.offset)
            if args.output_format == "json":
                payload = {
                    "schema_version": CLI_SCHEMA_VERSION,
                    "source": source,
                    "series": [state.model_dump(mode="json") for state in states],
                }
                print(
                    json.dumps(redact_inspection_value(payload), ensure_ascii=False, sort_keys=True)
                )
            elif not states:
                print("No task series.")
            else:
                print_table(
                    _COLUMNS, [redact_inspection_value(series_row(state)) for state in states]
                )
            return 0
        if command == "delete":
            deleted = await store.delete_task_series(args.series_id)
            if args.output_format == "json":
                print(
                    json.dumps(
                        {
                            "schema_version": CLI_SCHEMA_VERSION,
                            "source": source,
                            "series_id": args.series_id,
                            "deleted": deleted,
                        },
                        sort_keys=True,
                    )
                )
            else:
                print(
                    f"Deleted series {args.series_id}; its tasks stay."
                    if deleted
                    else f"No task series {args.series_id}."
                )
            return 0 if deleted else 1
        if command == "skip":
            skipped = await _skip(store, args.series_id, args.task_id)
            state = skipped["state"]
            if args.output_format == "json":
                print(
                    json.dumps(
                        redact_inspection_value(
                            {
                                "schema_version": CLI_SCHEMA_VERSION,
                                "source": source,
                                "series_id": args.series_id,
                                "task_id": skipped["task_id"],
                                "outcome": skipped["outcome"],
                                "series_read": skipped["series_read"],
                                "series": None if state is None else state.model_dump(mode="json"),
                            }
                        ),
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
                return 0
            print(_SKIP_TEXT[skipped["outcome"]].format(task=skipped["task_id"]))
            if not skipped["series_read"]:
                print(
                    f"Series {args.series_id} could not be read again; check it with "
                    f"`cayu task series show {args.series_id}`. Don't skip again without "
                    f"--task {skipped['task_id']}."
                )
            elif state is None:
                print(f"Series {args.series_id} was deleted meanwhile.")
            elif state.paused:
                print(f"Series {args.series_id} is paused; resuming it queues the next occurrence.")
            elif state.next_task_id not in (None, skipped["task_id"]):
                print(f"Next occurrence: {state.next_task_id}")
            elif state.next_task_id is None:
                print(f"Series {args.series_id} has no further occurrence.")
            return 0
        if command == "show":
            state = await store.load_task_series(args.series_id)
            if state is None:
                raise ValueError(f"No task series {args.series_id}.")
        else:
            try:
                state = await store.set_task_series_paused(args.series_id, command == "pause")
            except KeyError:
                raise ValueError(f"No task series {args.series_id}.") from None
        if args.output_format == "json":
            print(
                json.dumps(
                    redact_inspection_value(
                        {
                            "schema_version": CLI_SCHEMA_VERSION,
                            "source": source,
                            "series": state.model_dump(mode="json"),
                        }
                    ),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        else:
            print_table(
                ("field", "value"),
                [
                    {"field": k, "value": v}
                    for k, v in redact_inspection_value(series_row(state)).items()
                ],
            )
            print(
                f"Its occurrences: cayu task list --metadata cayu_series_id={state.series.series_id}"
            )
        return 0
    finally:
        await store.close()
