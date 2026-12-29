"""`cayu task`: read durable tasks from a local store or a Cayu Cloud Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys
import time
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from cayu.cli._cloud_agent_api import CayuApiError
from cayu.cli._output import (
    add_output_options,
    note,
    print_table,
    terminal_safe,
)
from cayu.cli._read_targets import (
    ReadTarget,
    _positive_seconds,
    add_read_target_options,
    run_read_command,
)
from cayu.tasks._value_filters import TaskValueFilters
from cayu.tasks.operations import OPERATION_ID_METADATA_KEY
from cayu.tasks.records import TaskStatus
from cayu.tasks.steps import TASK_STEP_LIST_MAX

if TYPE_CHECKING:
    from cayu.cli._task_readers import TaskReader
    from cayu.sessions._rollup import SessionTiming

CLI_SCHEMA_VERSION = "1"
# A retry series has at most 100 attempts (`TaskRetryPolicy.max_attempts`).
_MAX_SERIES_ATTEMPTS = 100
_CANCELLATION_REQUEST_REASONS = frozenset(
    {"cancellation_requested", "retry_cancellation_requested"}
)
# Only a task a worker holds carries the request; a hold's own reason may use the same text.
_CANCELLATION_REQUEST_STATUSES = frozenset({TaskStatus.CLAIMED.value, TaskStatus.RUNNING.value})


class WorkerLossEvidence(StrEnum):
    """What made it safe to settle a task whose worker lost its lease (``evidence_kind``)."""

    LEASE_EXPIRED = "lease_expired"
    RESTART_LIMIT_REACHED = "restart_limit_reached"
    SESSION_INTERRUPTED = "session_interrupted"
    TASK_ENDED = "task_ended"
    HANDLER_STOPPED = "handler_stopped"
    OTHER = "other"


#: How the task table output names what fenced a cancelled task.
_FENCED_BY_TEXT = {"worker_loss": "worker lost", "request": "requested"}

# The evidence id prefixes Cayu records when it settles such a task; see `_worker_loss`.
_WORKER_LOSS_EVIDENCE_PREFIXES = (
    ("lease-expired-at:", WorkerLossEvidence.LEASE_EXPIRED),
    ("restart-limit-reached:", WorkerLossEvidence.RESTART_LIMIT_REACHED),
    ("session-interrupted:", WorkerLossEvidence.SESSION_INTERRUPTED),
    ("task-ended:", WorkerLossEvidence.TASK_ENDED),
    ("task-worker-quiescence:", WorkerLossEvidence.HANDLER_STOPPED),
    ("task-worker-retry-quiescence:", WorkerLossEvidence.HANDLER_STOPPED),
    ("dispatch-quiescence:", WorkerLossEvidence.HANDLER_STOPPED),
)
# Evidence ids that end in ":<session instance>:<run epoch>".
_SESSION_RUN_EVIDENCE = frozenset(
    {WorkerLossEvidence.SESSION_INTERRUPTED, WorkerLossEvidence.TASK_ENDED}
)

#: ``cayu task wait`` exit codes. 1 remains any other error and 2 an argparse usage error.
EXIT_TASK_COMPLETED = 0
#: The task failed, or was skipped because a prerequisite didn't complete.
EXIT_TASK_FAILED = 3
EXIT_TASK_CANCELLED = 4
#: The task is still unfinished after ``--wait-seconds``, as `timeout` reports it.
EXIT_WAIT_TIMED_OUT = 124
# A task ends in one of these statuses; each has its exit code.
_TERMINAL_EXIT_CODES = {
    TaskStatus.COMPLETED.value: EXIT_TASK_COMPLETED,
    TaskStatus.FAILED.value: EXIT_TASK_FAILED,
    TaskStatus.DEPENDENCY_SKIPPED.value: EXIT_TASK_FAILED,
    TaskStatus.CANCELLED.value: EXIT_TASK_CANCELLED,
}
_TIMED_OUT = "timed_out"
DEFAULT_WAIT_SECONDS = 6 * 60 * 60.0
DEFAULT_POLL_SECONDS = 5.0
# Commands that change a task through the agent's API (`_control_plane_actions`).
_ACTIONS = frozenset(
    {"create", "graph-create", "block", "hold", "cancel", "delete", "resume", "replay"}
)


def add_task_parser(subparsers: Any) -> None:
    """Register the ``cayu task`` command group."""

    from cayu.cli._task_readers import MAX_TASK_PAGE

    task = subparsers.add_parser(
        "task",
        help="Inspect and control durable tasks.",
        description=(
            "Read durable tasks from a local store (--sqlite, --postgres, or the project's "
            "store) or from a Cayu Cloud Agent (--application NAME). Start with "
            "`cayu task list`."
        ),
    )
    commands = task.add_subparsers(dest="task_command", required=True)

    from cayu.cli._control_plane_actions import add_action_target_options

    create = commands.add_parser(
        "create",
        help="Queue a declared task on a running agent.",
        description=(
            "Queue a declared task on a running agent. Inspect its result with "
            "`cayu task show TASK_ID`. Retain the operation ID and input for exact retry."
        ),
    )
    create.add_argument("type", help="Declared task type (see the dashboard task catalog).")
    create.add_argument("--input-file", type=Path, help="JSON object containing task input.")
    create.add_argument(
        "--operation-id", required=True, help="Retain this ID and input for exact retry."
    )
    add_action_target_options(create)
    graph = commands.add_parser(
        "graph-create",
        help="Atomically queue a declared task graph.",
        description=(
            "Atomically queue a declared task graph from a JSON file. Inspect an emitted "
            "task ID with `cayu task show TASK_ID`. Retain the operation ID and graph for exact retry."
        ),
    )
    graph.add_argument(
        "file", type=Path, help="JSON object with nodes {key,type,input,prerequisite_keys}."
    )
    graph.add_argument(
        "--operation-id", required=True, help="Retain this ID and graph for exact retry."
    )
    add_action_target_options(graph)
    for name, help_text in (("block", "Block a task."), ("hold", "Pause a task until resumed.")):
        action = commands.add_parser(
            name,
            help=help_text,
            description=(
                f"{help_text} Inspect the current result with `cayu task show TASK_ID` "
                "before retrying an uncertain request."
            ),
        )
        action.add_argument("task_id")
        action.add_argument("--reason")
        action.add_argument(
            "--payload-file", type=Path, help="Optional JSON object with hold details."
        )
        add_action_target_options(action)

    cancel = commands.add_parser(
        "cancel",
        help="Cancel a task.",
        description=(
            "Cancel a task. Idle work is cancelled at once; a task a worker is running is "
            "asked to stop and is cancelled once its handler has stopped (its reason shows "
            "cancellation_requested until then). The worker sees the request at its next "
            "heartbeat, refuses new runs in the handler, gives it the worker's grace period "
            "(30 seconds by default) and then cancels it, so its running sessions end "
            "interrupted, unless the worker was started with interrupt_on_cancel=False. "
            "Tasks that depend on it are then skipped. "
            "Inspect the result with `cayu task show TASK_ID`. "
            "Without a task id, cancel every unfinished task the filters match, such as "
            "`cayu task cancel --label job=close --wait 30`, and wait for them to settle."
        ),
    )
    cancel.add_argument("task_id", nargs="?")
    cancel.add_argument("--reason", help="Why, recorded as the task's cancellation message.")
    cancel.add_argument(
        "--label",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Without a task id: only tasks created with this label. Repeat for several.",
    )
    cancel.add_argument("--type", help="Without a task id: only tasks of this type.")
    cancel.add_argument(
        "--session", metavar="SESSION_ID", help="Without a task id: only this session's tasks."
    )
    cancel.add_argument(
        "--parent", metavar="TASK_ID", help="Without a task id: only this task's children."
    )
    cancel.add_argument(
        "--wait",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Without a task id: wait up to this long (at most 60) for the tasks to settle.",
    )
    add_action_target_options(cancel)
    delete = commands.add_parser(
        "delete",
        help="Delete a finished task and what is stored with it.",
        description=(
            "Delete a finished task: its input, result, receipts, saved steps, progress and "
            "every attempt of its retry policy. Refused, with the reason, for one that "
            "hasn't finished (cancel it first), that belongs to a session or a task graph, "
            "that has a child task (delete that first), or whose task series could queue its "
            "occurrence again. Sessions its handler started stay (`cayu session delete`). "
            "Its retry key stays used, so a late repeat of the same event queues nothing."
        ),
    )
    delete.add_argument("task_id")
    delete.add_argument(
        "--allow-repeat",
        action="store_true",
        help=(
            "Drop the task's retry key too, so the same event queues a new task. Also needed "
            "for an occurrence of a series the task store doesn't keep."
        ),
    )
    add_action_target_options(delete)
    resume = commands.add_parser(
        "resume",
        help="Resume a held, blocked or attention-needed task.",
        description=(
            "Return a task that `cayu task hold` paused, `cayu task block` blocked or that "
            "needs attention to the pending queue, where a worker picks it up again."
        ),
    )
    resume.add_argument("task_id")
    add_action_target_options(resume)
    replay = commands.add_parser(
        "replay",
        help="Queue a declared task again with the same input.",
        description=(
            "Queue a new task of the same declared type with the same input as TASK_ID, "
            "as the dashboard's replay does. The agent must still declare the type and "
            "accept the input. Retain the operation ID for exact retry; the new task's ID "
            "is printed."
        ),
    )
    replay.add_argument("task_id")
    replay.add_argument("--operation-id", required=True, help="Retain this ID for exact retry.")
    add_action_target_options(replay)

    scrub = commands.add_parser(
        "scrub-error",
        help="Re-redact a task's stored error, or every task's with --all.",
        description=(
            "Apply the current redaction (the agent's registered secrets, then credential "
            "shapes such as Authorization headers and tokens) to a task's stored error, the "
            "error a pending cancellation keeps, and every receipt copy of the task. Use it "
            "after a redaction fix, for records written before it. Each changed field records "
            "the scrub under `cayu_scrub`; output names tasks, fields and counts, never the "
            "text. --all sweeps every task that keeps failure text; --dry-run writes nothing. "
            "A task a worker holds is skipped. Against a running server or a Cloud Agent "
            "(--server-url, --application) it uses the agent's API and needs full access; a "
            "local store (--sqlite, --postgres or the project's) is changed directly and "
            "only credential shapes are masked there. Inspect the result with "
            "`cayu task show TASK_ID`."
        ),
    )
    from cayu.cli._task_failure_scrub import add_scrub_arguments

    add_scrub_arguments(scrub)
    add_read_target_options(scrub)
    add_output_options(scrub, formats=("table", "json"), default="table")

    from cayu.cli._task_series import add_series_parser

    add_series_parser(commands)

    from cayu.cli._task_groups import add_group_parser

    add_group_parser(commands)

    list_parser = commands.add_parser(
        "list",
        help="List tasks, most recently updated first.",
        description=(
            "List tasks, most recently updated first. Rows leave out each task's input and "
            "result; `cayu task show TASK_ID` has them."
        ),
    )
    list_parser.add_argument(
        "--status", choices=tuple(item.value for item in TaskStatus), help="Only this status."
    )
    list_parser.add_argument(
        "--type",
        action="extend",
        dest="types",
        default=[],
        type=_task_types_argument,
        metavar="TYPE",
        help=(
            "Only tasks of this exact type. Repeat --type or separate types with commas "
            "for tasks of any of several types."
        ),
    )
    list_parser.add_argument("--agent", help="Only tasks assigned to this agent.")
    list_parser.add_argument("--session", metavar="SESSION_ID", help="Only this session's tasks.")
    list_parser.add_argument(
        "--parent", metavar="TASK_ID", help="Only tasks whose parent is this task."
    )
    list_parser.add_argument(
        "--input",
        action="append",
        dest="input_filters",
        default=[],
        type=_value_filter_argument,
        metavar="KEY=VALUE",
        help=(
            "Only tasks whose input has this top-level value, as `cayu task show` prints it, "
            "such as --input repository=acme/api. Numbers match by value, booleans as true "
            "or false. Repeat for several; every one must match."
        ),
    )
    list_parser.add_argument(
        "--metadata",
        action="append",
        dest="metadata_filters",
        default=[],
        type=_value_filter_argument,
        metavar="KEY=VALUE",
        help="Only tasks whose metadata has this top-level value, matched as --input is.",
    )
    list_parser.add_argument(
        "--run",
        help="Only tasks of this run: their metadata's `run` (the same as --metadata run=RUN).",
    )
    list_parser.add_argument(
        "--operation-id",
        metavar="ID",
        help=(
            "Only tasks created with this operation id (`cayu task create`, `replay` or "
            "`graph-create`), whoever created them."
        ),
    )
    list_parser.add_argument(
        "--label",
        action="append",
        dest="label_filters",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Only tasks created with this label (TaskCreate.labels, and a session's labels "
            "for a task created in it). Repeat for several; every one must match."
        ),
    )
    list_parser.add_argument(
        "--limit",
        type=_page_limit,
        default=50,
        help=f"Tasks per page, 1-{MAX_TASK_PAGE - 1} (default: 50).",
    )
    list_parser.add_argument(
        "--offset", type=_nonnegative_int, default=0, help="Skip this many tasks."
    )
    add_read_target_options(list_parser)
    add_output_options(list_parser, formats=("table", "json", "jsonl"), default="table")

    latest_parser = commands.add_parser(
        "latest",
        help="Show the newest completed task of a type, or the newest per input key.",
        description=(
            "Show the newest tasks that finished with --status (default: completed), newest "
            "first by completion time, with their input and result. With --by input.KEY, "
            "show the newest task for each distinct value of that input field, such as "
            "--by input.repository; tasks whose field is missing or isn't text are left out. "
            "The store or server picks them in one read."
        ),
    )
    latest_parser.add_argument(
        "--type",
        action="extend",
        dest="types",
        default=[],
        type=_task_types_argument,
        metavar="TYPE",
        help="Only tasks of this type. Repeat --type or separate types with commas.",
    )
    latest_parser.add_argument(
        "--status",
        choices=(*_FINISHED_STATUSES, "any"),
        default=TaskStatus.COMPLETED.value,
        help="Only tasks that finished this way, or any (default: completed).",
    )
    latest_parser.add_argument(
        "--by",
        metavar="input.KEY",
        type=_latest_by_argument,
        help="The newest task per distinct value of this input field.",
    )
    latest_parser.add_argument("--agent", help="Only tasks assigned to this agent.")
    latest_parser.add_argument(
        "--limit",
        type=_page_limit,
        help=(
            f"How many tasks (or keys, with --by), 1-{MAX_TASK_PAGE - 1} "
            "(default: 1, or 50 with --by)."
        ),
    )
    add_read_target_options(latest_parser)
    add_output_options(latest_parser, formats=("table", "json"), default="table")

    counts_parser = commands.add_parser(
        "counts",
        help="Show stored task counts by status, and check them against a recount.",
        description=(
            "Show the task counts by status that the task list's status chips read. With "
            "--recompute, recount every task and compare; exits 1 when they differ."
        ),
    )
    counts_parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recount every task and compare with the stored counts.",
    )
    add_read_target_options(counts_parser)
    add_output_options(counts_parser, formats=("table", "json"), default="table")

    fenced_parser = commands.add_parser(
        "fenced",
        help="List tasks fenced after their worker was lost, and settle them on Cayu Cloud.",
        description=(
            "List the tasks still claimed after their worker stopped renewing its lease, "
            "with whether Cayu Cloud recorded that the worker's run stopped. With --settle, "
            "restart or cancel eligible tasks. Unresolved local execution can block both. "
            "Settling needs the Agent's own view of Cloud's worker exit record, so use it "
            "with --application. Only tasks whose worker id came from cloud_worker_id match."
        ),
    )
    fenced_parser.add_argument(
        "--settle",
        action="store_true",
        help="Settle eligible tasks whose worker run Cayu Cloud recorded as stopped, and "
        "report which tasks still need attention.",
    )
    add_read_target_options(fenced_parser)
    add_output_options(fenced_parser, formats=("table", "json"), default="table")

    show_parser = commands.add_parser(
        "show",
        help="Show one task with its result, cancellation and retry series.",
        description=(
            "Show one task: its status, result or error, why it was cancelled (for a task "
            "Cayu settled after its worker was lost, which worker, when its lease expired "
            "and what made settling it safe), and every attempt of its retry series."
        ),
    )
    show_parser.add_argument("task_id")
    add_read_target_options(show_parser)
    add_output_options(show_parser, formats=("table", "json"), default="table")
    _add_field_options(show_parser)

    steps_parser = commands.add_parser(
        "steps",
        help="List the steps a task's handler saved, or show one step's result.",
        description=(
            "List the steps a task's handler saved (`task_steps`): when, how large each "
            "result is, and each claim made before an outside effect with whether a result "
            "followed. --step NAME shows that step's result."
        ),
    )
    steps_parser.add_argument("task_id")
    steps_parser.add_argument("--step", metavar="NAME", help="Show this step with its result.")
    steps_parser.add_argument(
        "--after", metavar="NAME", help="List from after this name: a page's `next_after`."
    )
    steps_parser.add_argument(
        "--limit",
        type=_step_page_limit,
        default=100,
        help=f"Steps per page, 1-{TASK_STEP_LIST_MAX} (default: 100).",
    )
    add_read_target_options(steps_parser)
    add_output_options(steps_parser, formats=("table", "json"), default="table")
    _add_field_options(
        steps_parser,
        "With --step, print only this field of its result, a dotted path such as `error` or "
        "`items.0.title` (a number picks a list item). Printed as JSON unless --raw is given.",
    )

    wait_parser = commands.add_parser(
        "wait",
        help="Wait until a task ends, then show it.",
        description=(
            "Wait until a task completes, fails or is cancelled, then show it as "
            "`cayu task show` does. A failed attempt whose retry series goes on is followed "
            f"to its next attempt. Exits {EXIT_TASK_COMPLETED} when the task completed, "
            f"{EXIT_TASK_FAILED} when it failed or was skipped, {EXIT_TASK_CANCELLED} when it "
            f"was cancelled, {EXIT_WAIT_TIMED_OUT} when it is still unfinished after "
            "--wait-seconds, and 1 when it can't be read."
        ),
    )
    wait_parser.add_argument("task_id")
    wait_parser.add_argument(
        "--wait-seconds",
        type=_positive_seconds,
        default=DEFAULT_WAIT_SECONDS,
        metavar="SECONDS",
        help=f"How long to wait for the task (default: {DEFAULT_WAIT_SECONDS:.0f}).",
    )
    wait_parser.add_argument(
        "--poll-seconds",
        type=_positive_seconds,
        default=DEFAULT_POLL_SECONDS,
        metavar="SECONDS",
        help=f"How often to read the task (default: {DEFAULT_POLL_SECONDS:.0f}).",
    )
    add_read_target_options(wait_parser)
    add_output_options(wait_parser, formats=("table", "json"), default="table")
    _add_field_options(wait_parser)


def _add_field_options(
    parser: argparse.ArgumentParser,
    field_help: str = (
        "Print only this field of the task, a dotted path into the task as `--json` shows "
        "it under `task`, such as `result.markdown` or `result.items.0.title` (a number "
        "picks a list item). Printed as JSON unless --raw is given."
    ),
) -> None:
    parser.add_argument("--field", metavar="PATH", help=field_help)
    parser.add_argument(
        "--raw",
        action="store_true",
        help=(
            "With --field, print a text value as plain text instead of a JSON string; other "
            "values are still printed as JSON. On a terminal, control characters are escaped."
        ),
    )


_FINISHED_STATUSES = (
    TaskStatus.COMPLETED.value,
    TaskStatus.FAILED.value,
    TaskStatus.CANCELLED.value,
    TaskStatus.DEPENDENCY_SKIPPED.value,
)


def _latest_by_argument(value: str) -> str:
    from cayu.tasks.queries import latest_tasks_key_path

    try:
        latest_tasks_key_path(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def _task_types_argument(value: str) -> list[str]:
    types = [item.strip() for item in value.split(",")]
    if not all(types):
        raise argparse.ArgumentTypeError("task types are non-empty, separated by commas")
    return types


def _value_filter_argument(value: str) -> tuple[str, str]:
    key, separator, text = value.partition("=")
    if not separator or not key or key != key.strip():
        raise argparse.ArgumentTypeError("give KEY=VALUE, such as repository=acme/api")
    return key, text


def _value_filters(pairs: list[tuple[str, str]], flag: str) -> dict[str, str]:
    """``--input`` or ``--metadata`` (with ``--run`` and ``--operation-id``) values by key. A key given twice is
    refused, since no task has two values for it."""

    keys = [key for key, _value in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"Give each {flag} key once: {', '.join(repeated)}.")
    return dict(pairs)


def run_task(args: argparse.Namespace) -> int:
    from cayu.sessions._label_filter_syntax import parse_label_filters

    if args.task_command in _ACTIONS:
        from cayu.cli._control_plane_actions import run_action

        return run_action(args)
    if getattr(args, "raw", False) and args.field is None:
        print("error: --raw prints one field; add --field PATH.", file=sys.stderr)
        return 2
    if args.task_command == "steps":
        if args.field is not None and args.step is None:
            print("error: --field reads one step's result; add --step NAME.", file=sys.stderr)
            return 2
        if args.after is not None and args.step is not None:
            print("error: --after pages the list; leave it out with --step.", file=sys.stderr)
            return 2
    if args.task_command == "list":
        metadata = [*args.metadata_filters, *([] if args.run is None else [("run", args.run)])]
        if args.operation_id is not None:
            metadata.append((OPERATION_ID_METADATA_KEY, args.operation_id))
        try:
            args.input_values = _value_filters(args.input_filters, "--input")
            args.metadata_values = _value_filters(metadata, "--metadata (or --run, --operation-id)")
            # At most eight of each, as the server takes.
            TaskValueFilters.of(args.input_values, args.metadata_values)
            args.labels = parse_label_filters(args.label_filters)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.task_command == "group" and args.group_command == "list" and args.all and args.statuses:
        print("error: give either --all or --status, not both.", file=sys.stderr)
        return 2
    return run_read_command(
        args,
        _run_task_command,
        error_code="TASK_INSPECTION_FAILED",
        schema_version=CLI_SCHEMA_VERSION,
    )


async def _run_task_command(args: argparse.Namespace, target: ReadTarget) -> int:
    if args.task_command == "scrub-error":
        from cayu.cli._task_failure_scrub import run_scrub

        return await run_scrub(args, target)
    if args.task_command == "series":
        from cayu.cli._task_series import run_series

        return await run_series(args, target)
    reader = open_task_reader(target)
    try:
        if args.task_command == "list":
            return await _list_tasks(args, reader)
        if args.task_command == "latest":
            return await _latest_tasks(args, reader)
        if args.task_command == "counts":
            return await _task_counts(args, reader)
        if args.task_command == "fenced":
            return await _fenced_tasks(args, reader)
        if args.task_command == "wait":
            return await _wait_for_task(args, reader)
        if args.task_command == "steps":
            return await _task_steps(args, reader)
        if args.task_command == "group":
            from cayu.cli._task_groups import run_group

            return await run_group(args, reader)
        return await _show_task(args, reader)
    finally:
        await reader.close()


def open_task_reader(target: ReadTarget) -> TaskReader:
    """The task reader for a resolved ``--sqlite``/``--postgres``/``--application``."""

    from cayu.cli._task_readers import ApiTaskReader, open_store_task_reader

    if target.server_url is not None:
        from cayu.cli._cloud_agent_api import CayuApi
        from cayu.cli.diagnostics import read_authorization

        api = CayuApi(
            target.server_url,
            authorization=read_authorization(target.authorization_env),
            timeout_seconds=target.timeout_seconds,
        )
        return ApiTaskReader(api, source={"kind": "server", "url": target.server_url})
    if target.store is not None:
        return open_store_task_reader(target.store)
    assert target.application is not None
    from cayu.cli._cloud_agent_api import open_cloud_agent_api

    api = open_cloud_agent_api(
        target.application,
        context=target.context,
        timeout_seconds=target.timeout_seconds,
        wake_timeout_seconds=target.wake_timeout_seconds,
        offers_wake_option=True,
    )
    return ApiTaskReader(api, source={"kind": "cayu_cloud", "application": target.application})


async def _list_tasks(args: argparse.Namespace, reader: TaskReader) -> int:
    from cayu.cli._task_readers import TaskListRequest
    from cayu.cli.session import _redact_sensitive

    rows = await reader.list_tasks(
        TaskListRequest(
            status=None if args.status is None else TaskStatus(args.status),
            types=tuple(dict.fromkeys(args.types)),
            agent=args.agent,
            session_id=args.session,
            parent_task_id=args.parent,
            input=args.input_values,
            metadata=args.metadata_values,
            labels=args.labels,
            # One more than asked says whether another page follows.
            limit=args.limit + 1,
            offset=args.offset,
        )
    )
    has_more = len(rows) > args.limit
    tasks = [{**row, "cancellation": cancellation_summary(row)} for row in rows[: args.limit]]
    payload = _redact_sensitive(
        {
            "schema_version": CLI_SCHEMA_VERSION,
            "source": reader.source,
            "tasks": tasks,
            "has_more": has_more,
            "next_offset": args.offset + len(tasks) if has_more else None,
        }
    )
    if args.output_format == "json":
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    elif args.output_format == "jsonl":
        for task in payload["tasks"]:
            print(json.dumps(task, ensure_ascii=False, sort_keys=True))
    elif not payload["tasks"]:
        print("No tasks.")
    else:
        print_table(
            ("id", "type", "status", "reason", "agent", "attempt", "worker", "updated_at"),
            [_table_row(task) for task in payload["tasks"]],
        )
        if has_more:
            print(f"More tasks follow; add --offset {payload['next_offset']}.")
    return 0


async def _latest_tasks(args: argparse.Namespace, reader: TaskReader) -> int:
    from cayu.cli._task_readers import TaskLatestRequest
    from cayu.cli.session import _redact_sensitive
    from cayu.tasks.queries import latest_tasks_key_path, task_input_key

    limit = args.limit or (1 if args.by is None else 50)
    rows = await reader.latest_tasks(
        TaskLatestRequest(
            types=tuple(dict.fromkeys(args.types)),
            status=None if args.status == "any" else TaskStatus(args.status),
            by=args.by,
            agent=args.agent,
            limit=limit,
        )
    )
    path = None if args.by is None else latest_tasks_key_path(args.by)
    tasks = [
        {**row, "key": task_input_key(row.get("input"), path)} if path is not None else row
        for row in rows
    ]
    payload = _redact_sensitive(
        {
            "schema_version": CLI_SCHEMA_VERSION,
            "source": reader.source,
            "by": args.by,
            "tasks": tasks,
        }
    )
    if args.output_format == "json":
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    elif not payload["tasks"]:
        print("No finished tasks match.")
    else:
        columns = ("id", "type", *(("key",) if path is not None else ()), "status", "completed_at")
        print_table(
            columns,
            [{column: task.get(column) for column in columns} for task in payload["tasks"]],
        )
    return 0


async def _task_counts(args: argparse.Namespace, reader: TaskReader) -> int:
    check = await reader.check_task_counts()
    payload: dict[str, Any] = {
        "schema_version": CLI_SCHEMA_VERSION,
        "source": reader.source,
        "by_status": check["by_status"],
    }
    if args.recompute:
        payload.update(
            recounted_by_status=check["recounted_by_status"],
            differences=check["differences"],
            matches=check["matches"],
        )
    if args.output_format == "json":
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        rows = [
            {
                "status": status,
                "count": count,
                **(
                    {"recounted": check["recounted_by_status"].get(status, 0)}
                    if args.recompute
                    else {}
                ),
            }
            for status, count in check["by_status"].items()
        ]
        print_table(("status", "count", *(("recounted",) if args.recompute else ())), rows)
        if args.recompute:
            if check["matches"]:
                print("The stored counts match a recount.")
            else:
                print_table(
                    ("internal", "status", "type", "assigned_agent_name", "stored", "recounted"),
                    check["differences"],
                )
    return 0 if not args.recompute or check["matches"] else 1


async def _fenced_tasks(args: argparse.Namespace, reader: TaskReader) -> int:
    report = await reader.fenced_tasks(settle=args.settle)
    key = "settled" if args.settle else "tasks"
    if args.output_format == "json":
        payload = {"schema_version": CLI_SCHEMA_VERSION, "source": reader.source, **report}
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0
    rows = report[key]
    # A server whose Cayu predates `settles_by` says only whether `--settle` settles it.
    columns = ("id", "type", "status", "worker_id", "lease_expires_at", "worker_run_stopped") + (
        ("settles_by", "settles_at", "settles_as")
        if any("settles_by" in row for row in rows)
        else ("settleable",)
    )
    if rows:
        print_table(columns, rows)
    else:
        print("No fenced task was settled." if args.settle else "No task is fenced.")
    if report.get("truncated"):
        print("More fenced tasks exist than are listed.")
    for line in _fenced_next_steps(report, settle=args.settle):
        print(line)
    if report.get("worker_exits") != "read":
        print(f"Cayu Cloud's worker exit record: {report.get('worker_exits_message')}")
    return 0


def _fenced_next_steps(report: dict[str, Any], *, settle: bool) -> list[str]:
    """What happens to the tasks still fenced, one line for each way they are settled."""

    left = report.get("waiting") or [] if settle else report["tasks"]
    ways = [
        row.get("settles_by") or ("cloud_exit_record" if row.get("settleable") else "person")
        for row in left
    ]
    lines = []
    if count := ways.count("cloud_exit_record"):
        lines.append(
            f"{_tasks(count)} can be settled now: Cayu Cloud recorded that the worker's run "
            "stopped. A running task worker does it itself, or run `cayu task fenced --settle`."
        )
    if count := ways.count("single_worker"):
        times = sorted(
            str(row["settles_at"])
            for row in left
            if row.get("settles_by") == "single_worker" and row.get("settles_at")
        )
        lines.append(
            f"{_tasks(count)} will be settled by the Agent's own worker, which declares it is the "
            f"only one: at its first look after {times[0] if times else 'its wait'}"
            f"{' (the first of them)' if len(times) > 1 else ''}. `--settle` leaves that to it. A "
            "worker that keeps running looks by itself; one run with `--until-idle` looks when it "
            "next runs (Cayu Cloud wakes it, or run `cayu worker NAME --until-idle`)."
        )
    if count := ways.count("session_recovery"):
        lines.append(
            f"{_tasks(count)} attached to a session: a task worker that recovers interrupted "
            "sessions (the default) and whose query matches the task "
            "settles it as cancelled with the session, unless the session "
            "needs a person or waits on a subagent. `cayu inspect --fenced-tasks` gives the step "
            "for that."
        )
    if count := ways.count("person"):
        # A server that predates the field can't say either.
        unknown = report.get("single_workers", "unknown") == "unknown"
        lines.append(
            f"{_tasks(count)} waiting for a person. Check any local execution and its external "
            "effects before reconciliation. `cayu inspect --fenced-tasks` gives the step for "
            "each. See `cayu guide lost-worker` for recovery options."
            + (
                " The Agent can't say whether a worker declares it is the only one "
                "(`reconcile_abandoned_after_s`)."
                if unknown
                else ""
            )
        )
    return lines


def _tasks(count: int) -> str:
    return "1 task" if count == 1 else f"{count} tasks"


async def _show_task(args: argparse.Namespace, reader: TaskReader) -> int:
    task = await reader.load_task(args.task_id)
    if task is None:
        raise ValueError(f"Task not found: {args.task_id}")
    _render_task(args, await _task_payload(reader, task))
    return 0


async def _task_steps(args: argparse.Namespace, reader: TaskReader) -> int:
    from cayu.cli.session import _redact_sensitive

    head = {"schema_version": CLI_SCHEMA_VERSION, "source": reader.source}
    if args.step is not None:
        step = await reader.task_step(args.task_id, args.step)
        if step is None:
            raise ValueError(f"Task {args.task_id} saved no step {args.step!r}.")
        step = {**step, "result": _redact_sensitive(step["result"])}
        if args.field is not None:
            value = value_at_field(step["result"], args.field, f"Step {args.step!r}", "the result")
            _print_field(value, raw=args.raw)
        elif args.output_format == "json":
            print(json.dumps({**head, "step": step}, ensure_ascii=False, sort_keys=True))
        else:
            print(terminal_safe(f"{step['step']}, saved {step['saved_at']}"))
            result = json.dumps(step["result"], ensure_ascii=False, indent=2, sort_keys=True)
            print(terminal_safe(result, keep_lines=True))
        return 0
    page = await reader.task_steps(args.task_id, after=args.after, limit=args.limit)
    for item in page["steps"]:
        if claim := item["claim"]:
            # By value: the claim's own `token` is a reference, not a secret.
            claim.update(
                token=_redact_sensitive(claim["token"]), data=_redact_sensitive(claim["data"])
            )
    if args.output_format == "json":
        print(json.dumps({**head, **page}, ensure_ascii=False, sort_keys=True))
        return 0
    results = [item for item in page["steps"] if item["claim"] is None]
    claims = [item for item in page["steps"] if item["claim"] is not None]
    if not page["steps"]:
        print("No saved steps." if args.after is None else "No more saved steps.")
    print_table(("step", "saved_at", "result_bytes"), results)
    if claims:
        print("\nClaims" if results else "Claims")
        print_table(
            ("step", "claimed_at", "result_saved", "token", "data"),
            [
                {
                    "step": item["step"],
                    **item["claim"],
                    "result_saved": "yes" if item["claim"]["result_saved"] else "no",
                    "data": (
                        None
                        if item["claim"]["data"] is None
                        else json.dumps(item["claim"]["data"], ensure_ascii=False, sort_keys=True)
                    ),
                }
                for item in claims
            ],
        )
    if page["next_after"] is not None:
        print(f"More steps can follow; add --after {shlex.quote(page['next_after'])}.")
    return 0


async def _wait_for_task(args: argparse.Namespace, reader: TaskReader) -> int:
    """Read the task until it ends or ``--wait-seconds`` pass, then show it.

    A terminal attempt with a successor in its retry series hands the wait to that attempt.
    Failures to reach a server say nothing about the task, so they are read through, except a
    sleeping Agent under ``--no-wait``, which fails at once as every read does.
    """

    deadline = time.monotonic() + args.wait_seconds
    task_id = args.task_id
    task: dict[str, Any] | None = None
    unread: CayuApiError | None = None
    shown: str | None = None
    followed = {task_id}
    no_wake_wait = args.wake_timeout_seconds == 0
    while True:
        try:
            current = await reader.load_task(task_id)
        except CayuApiError as exc:
            if not exc.transient or (exc.category == "starting" and no_wake_wait):
                raise
            if unread is None:
                note(f"{exc} Reading task {task_id} again.")
            unread = exc
        else:
            unread = None
            if current is None:
                raise ValueError(f"Task not found: {task_id}")
            task = current
            status = task["status"]
            successor = _object(task.get("retry_series")).get("successor_task_id")
            if status in _TERMINAL_EXIT_CODES and isinstance(successor, str):
                if successor in followed or len(followed) >= _MAX_SERIES_ATTEMPTS:
                    # A series links each attempt to a new one, at most 100 of them.
                    raise ValueError(
                        f"Task {args.task_id}'s retry series can't be followed past task "
                        f"{task_id}: its attempts link back to an earlier one or exceed "
                        f"{_MAX_SERIES_ATTEMPTS}."
                    )
                note(f"Task {task_id} {status}; its retry series goes on as task {successor}.")
                followed.add(successor)
                task_id = successor
                # Only the attempt waited on now says how the work ended.
                task = None
                continue
            line = f"Task {task_id} is {status}."
            if line != shown:
                note(line)
                shown = line
            if status in _TERMINAL_EXIT_CODES:
                break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(args.poll_seconds, remaining))
    if task is None:
        # Every read of the attempt waited on failed until the wait ran out.
        assert unread is not None
        raise unread
    outcome = task["status"] if task["status"] in _TERMINAL_EXIT_CODES else _TIMED_OUT
    payload = await _task_payload(reader, task)
    payload["wait"] = {"task_id": args.task_id, "outcome": outcome}
    try:
        _render_task(args, payload)
    except TaskFieldMissing as exc:
        # A task that didn't complete often has no result yet: say so, and still exit with
        # how it ended, so a script can tell a failed or running task from a read error.
        if outcome == "completed":
            raise
        note(str(exc))
    if outcome == _TIMED_OUT:
        note(
            f"Task {task['id']} is still {task['status']} after waiting "
            f"{args.wait_seconds:g}s; it goes on."
        )
        return EXIT_WAIT_TIMED_OUT
    return _TERMINAL_EXIT_CODES[outcome]


async def _task_payload(reader: TaskReader, task: dict[str, Any]) -> dict[str, Any]:
    from cayu.cli._task_readers import MAX_TASK_SESSIONS
    from cayu.cli.session import _redact_sensitive

    session_id = task.get("session_id")
    linked = await reader.task_session_ids(task)
    linked_ids, more = linked or ([], False)
    # The task's own session, then the sessions run under it. Sessions created before Cayu
    # recorded the link aren't listed.
    session_ids = list(
        dict.fromkeys([*([session_id] if isinstance(session_id, str) else []), *linked_ids])
    )[:MAX_TASK_SESSIONS]
    return _redact_sensitive(
        {
            "schema_version": CLI_SCHEMA_VERSION,
            "source": reader.source,
            "task": task,
            "cancellation": cancellation_summary(task),
            "retry_series": await _retry_series(reader, task),
            "progress": await _task_progress(reader, task),
            "event_loop_lag": (await reader.event_loop_lag(session_ids) if session_ids else None),
            "timing": await _task_timing(
                reader, session_ids, listed=linked is not None, truncated=more
            ),
        }
    )


async def _task_progress(reader: TaskReader, task: dict[str, Any]) -> dict[str, Any] | None:
    # A reader written before progress has no ``task_progress``; its tasks show none.
    read = getattr(reader, "task_progress", None)
    return None if read is None else await read(task["id"])


async def _task_timing(
    reader: TaskReader, session_ids: list[str], *, listed: bool, truncated: bool
) -> dict[str, Any]:
    """The time breakdown summed over the task's sessions (``SessionTimingTotals``).

    ``session_ids`` names the sessions read, ``sessions_truncated`` says more were left
    out, ``sessions_listed`` whether the source could list the sessions run under the task
    (an Agent whose Cayu predates the link can't), and ``untimed_session_ids`` the sessions
    whose breakdown the source didn't report.
    """

    from cayu.sessions._rollup import SessionTiming, add_session_timings

    timings: list[SessionTiming] = []
    untimed: list[str] = []
    for session_id in session_ids:
        timing = await reader.session_timing(session_id)
        if timing is None:
            untimed.append(session_id)
        else:
            timings.append(SessionTiming.model_validate(timing))
    return {
        **add_session_timings(timings).model_dump(mode="json"),
        "session_ids": session_ids,
        "sessions_truncated": truncated,
        "sessions_listed": listed,
        "untimed_session_ids": untimed,
    }


def _render_task(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    field = getattr(args, "field", None)
    if field is not None:
        _print_field(task_field(payload["task"], field), raw=args.raw)
    elif args.output_format == "json":
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        _print_task(payload)


class TaskFieldMissing(ValueError):
    """The task has no value at a `--field` path."""


def task_field(task: dict[str, Any], path: str) -> object:
    """The value at the dotted ``path`` in ``task`` (:func:`value_at_field`)."""

    return value_at_field(task, path, f"Task {task.get('id')}", "the task")


def value_at_field(root: object, path: str, owner: str, root_name: str) -> object:
    """The value at the dotted ``path`` in ``root``; a number part picks a list item.

    Raises `TaskFieldMissing` naming the first part ``owner`` doesn't have, and `ValueError`
    for a path that isn't one.
    """

    parts = path.split(".")
    if not path or any(not part for part in parts):
        raise ValueError(f"--field must be a dotted path such as result.markdown, not {path!r}.")
    value: Any = root
    for index, part in enumerate(parts):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            where = ".".join(parts[:index]) or root_name
            if isinstance(value, list):
                kind = f" ({where} is a list of {len(value)} items)"
            elif value is None:
                kind = f" ({where} is null)"
            elif not isinstance(value, dict):
                kind = f" ({where} is not an object)"
            else:
                kind = ""
            raise TaskFieldMissing(f"{owner} has no field {path}: {where} has no {part!r}{kind}.")
    return value


def _print_field(value: object, *, raw: bool) -> None:
    if raw and isinstance(value, str):
        # Plain text for a pipe or a file; escaped on a terminal, as remote text always is.
        print(terminal_safe(value, keep_lines=True) if sys.stdout.isatty() else value)
    else:
        print(json.dumps(value, ensure_ascii=False, sort_keys=True))


def cancellation_summary(task: dict[str, Any]) -> dict[str, Any] | None:
    """Why a task was cancelled, or that cancelling it was asked for; ``None`` otherwise.

    A live task whose cancellation was asked for carries ``status_reason``
    ``cancellation_requested`` (``retry_cancellation_requested`` in a retry series) until
    its worker stops, with the request's error and event in ``status_payload``. A task
    cancelled after its worker was lost carries the reconciliation in ``status_payload``,
    with its outcome (for example ``quiescent``), and ``worker_loss`` tells what happened;
    otherwise a cancelled task's reason is its ``error``.

    ``fenced_by`` says what fenced a task that was asked to stop or settled after its worker
    was lost: ``worker_loss`` when the worker or expired-claim reclamation fenced it,
    ``request`` when someone asked to cancel it. Both settle the same way, so only the fence's
    error code tells them apart. Once a task is settled that code is only in its ``error``,
    which list rows carry as ``error_code``. A row from a server that predates
    ``error_code`` has ``fenced_by`` ``None`` once its task is settled.
    """

    from cayu.tasks.restart import WORKER_LOSS_FENCE_CODES

    status = task.get("status")
    reason = task.get("status_reason")
    requested = status in _CANCELLATION_REQUEST_STATUSES and reason in _CANCELLATION_REQUEST_REASONS
    if status != TaskStatus.CANCELLED.value and not requested:
        return None
    payload = _object(task.get("status_payload"))
    reconciliation = _object(payload.get("cancellation_reconciliation"))
    # A pending request keeps its error and event in the payload until the worker stops.
    request_event = _object(payload.get("event"))
    error = _object(task.get("error")) or _object(payload.get("error"))
    actor = _object(reconciliation.get("reconciled_by"))
    # A list row has no error, only its code, and not from a server older than that field.
    code = _text(task.get("error_code")) or _text(error.get("code"))
    fenced_by = None
    if (requested or reconciliation) and code is not None:
        fenced_by = "worker_loss" if code in WORKER_LOSS_FENCE_CODES else "request"
    return {
        "state": "cancelled" if status == TaskStatus.CANCELLED.value else "requested",
        "reason": reason,
        "requested_at": _text(reconciliation.get("cancellation_requested_at"))
        or _text(request_event.get("occurred_at")),
        "outcome": _text(_object(reconciliation.get("evidence")).get("outcome")),
        "reconciled_by": _text(actor.get("subject")),
        "error_code": code,
        "error_message": _text(error.get("message")),
        "fenced_by": fenced_by,
        "worker_loss": _worker_loss(task, reconciliation),
    }


def _worker_loss(task: dict[str, Any], reconciliation: dict[str, Any]) -> dict[str, Any] | None:
    """How a task was settled after the worker holding it lost its lease; ``None`` otherwise.

    The reconciliation's evidence id says what made settling it safe. Cayu records:

    - ``lease-expired-at:TIME``: the worker was found gone once its lease expired, by a
      worker declared the only one (``--reconcile-abandoned-after-seconds``) or by the
      application (``reconcile_abandoned_tasks``).
    - ``restart-limit-reached:LIMIT:lease-expired-at:TIME``: the same, for a restartable
      task that had used up its restarts after a lost worker.
    - ``session-interrupted:INSTANCE:EPOCH``: the task's agent session is interrupted,
      which fences the lost worker's run.
    - ``task-ended:INSTANCE:EPOCH``: a session wake whose task had already ended.
    - ``task-worker-quiescence:``, ``task-worker-retry-quiescence:`` and
      ``dispatch-quiescence:``: the worker's lease expired before it settled the
      cancellation, and it saw its handler stop.

    An application that settles a task itself may record other evidence (``other``).
    """

    from cayu.tasks.cancellation import (
        TaskCancellationReconciliationEventType,
        TaskRetryCancellationReconciliationEventType,
    )

    worker_id = _text(reconciliation.get("original_worker_id"))
    lease_expired_at = _text(reconciliation.get("original_lease_expires_at"))
    if worker_id is None or lease_expired_at is None:
        return None
    evidence = _object(reconciliation.get("evidence"))
    evidence_id = _text(evidence.get("evidence_id")) or ""
    kind = next(
        (kind for prefix, kind in _WORKER_LOSS_EVIDENCE_PREFIXES if evidence_id.startswith(prefix)),
        WorkerLossEvidence.OTHER,
    )
    # What follows the prefix: "LIMIT:lease-expired-at:TIME" or "INSTANCE:EPOCH".
    detail = evidence_id.partition(":")[2]
    limit = detail.partition(":")[0]
    instance, _, epoch = detail.rpartition(":")
    session_run = kind in _SESSION_RUN_EVIDENCE
    actor = _object(reconciliation.get("reconciled_by"))
    events = reconciliation.get("events")
    reconciled_event_types = {
        TaskCancellationReconciliationEventType.RECONCILED.value,
        TaskRetryCancellationReconciliationEventType.RECONCILED.value,
    }
    settled = next(
        (
            event
            for event in map(_object, events if isinstance(events, list) else ())
            if event.get("type") in reconciled_event_types
        ),
        {},
    )
    loss: dict[str, Any] = {
        "worker_id": worker_id,
        "lease_expired_at": lease_expired_at,
        "settled_at": _text(settled.get("occurred_at")),
        "settled_by": _text(actor.get("subject")),
        "settled_by_source": _text(actor.get("source")),
        "evidence_kind": kind.value,
        "evidence_id": evidence_id or None,
        "validator_id": _text(evidence.get("validator_id")),
        "validator_version": _text(evidence.get("validator_version")),
        "session_instance_id": (instance or None) if session_run else None,
        "session_run_epoch": _count(epoch) if session_run else None,
        "restart_limit": (
            _count(limit) if kind is WorkerLossEvidence.RESTART_LIMIT_REACHED else None
        ),
    }
    loss["summary"] = _worker_loss_summary(task, loss, kind)
    return loss


def _worker_loss_summary(
    task: dict[str, Any], loss: dict[str, Any], kind: WorkerLossEvidence
) -> str:
    worker, expired = loss["worker_id"], loss["lease_expired_at"]
    if kind is WorkerLossEvidence.HANDLER_STOPPED:
        sentences = [
            f"Worker {worker}'s lease expired at {expired} before it settled the "
            "cancellation, and it saw its handler stop."
        ]
    else:
        sentences = [f"Worker {worker} stopped renewing its lease, which expired at {expired}."]
    limit = loss["restart_limit"]
    if limit is not None:
        sentences.append(
            f"It wasn't restarted: it had reached its limit of {limit} "
            f"restart{'' if limit == 1 else 's'} after a lost worker."
        )
    elif kind is WorkerLossEvidence.SESSION_INTERRUPTED:
        session = _text(task.get("session_id"))
        epoch = loss["session_run_epoch"]
        sentences.append(
            "Its session"
            + ("" if session is None else f" {session}")
            + " was interrupted"
            + ("" if epoch is None else f" (run epoch {epoch})")
            + ", so the lost run couldn't go on."
        )
    elif kind is WorkerLossEvidence.TASK_ENDED:
        sentences.append("The task this session wake would have continued had already ended.")
    cancelled = "Cayu cancelled the task"
    if loss["settled_at"] is not None:
        cancelled += f" at {loss['settled_at']}"
    if loss["settled_by"] is not None:
        cancelled += f" (settled by {loss['settled_by']})"
    sentences.append(cancelled + ".")
    return " ".join(sentences)


def _object(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _count(text: str) -> int | None:
    # Only ASCII digits: `int` refuses others that `isdigit` accepts, such as "²".
    return int(text) if text.isascii() and text.isdigit() else None


async def _retry_series(reader: TaskReader, task: dict[str, Any]) -> dict[str, Any] | None:
    """The task's retry series with every attempt found through its predecessor links."""

    series = task.get("retry_series")
    if not isinstance(series, dict):
        return None
    attempts = {task["id"]: task}
    complete = True
    for link in ("predecessor_task_id", "successor_task_id"):
        current: dict[str, Any] = task
        while True:
            linked = _object(current.get("retry_series")).get(link)
            if not isinstance(linked, str) or linked in attempts:
                break
            if len(attempts) >= _MAX_SERIES_ATTEMPTS:
                # More links than a series can have; stop rather than follow them all.
                complete = False
                break
            try:
                loaded = await reader.load_task(linked)
            except CayuApiError as exc:
                if not exc.transient:
                    raise
                # The server didn't answer for this attempt just now; the task itself was
                # read, so show it with the attempts read so far.
                loaded = None
            if loaded is None:
                # The linked attempt is gone (for example, retention removed it) or unread.
                complete = False
                break
            attempts[linked] = loaded
            current = loaded
    return {
        **series,
        "attempts": sorted(
            (_attempt_row(attempt) for attempt in attempts.values()),
            key=lambda row: row["attempt"] if isinstance(row["attempt"], int) else 0,
        ),
        "attempts_complete": complete,
    }


def _attempt_row(task: dict[str, Any]) -> dict[str, Any]:
    series = task.get("retry_series")
    series = series if isinstance(series, dict) else {}
    return {
        "task_id": task.get("id"),
        "attempt": series.get("attempt"),
        "status": task.get("status"),
        "disposition": series.get("disposition"),
        "worker_id": task.get("worker_id"),
        "updated_at": task.get("updated_at"),
        "completed_at": task.get("completed_at"),
    }


def _table_row(task: dict[str, Any]) -> dict[str, Any]:
    series = task.get("retry_series")
    attempt = None
    if isinstance(series, dict):
        policy = series.get("policy")
        limit = policy.get("max_attempts") if isinstance(policy, dict) else None
        attempt = f"{series.get('attempt')}/{limit}" if limit is not None else series.get("attempt")
    cancellation = task.get("cancellation")
    # A failed task's reason is its error summary; servers that predate it send none.
    reason = task.get("status_reason") or task.get("error_summary")
    if isinstance(cancellation, dict):
        details = [
            detail
            for detail in (
                cancellation.get("outcome"),
                _FENCED_BY_TEXT.get(cancellation.get("fenced_by")),
            )
            if detail
        ]
        if details:
            reason = f"{reason or 'cancelled'} ({', '.join(details)})"
    return {
        "id": task.get("id"),
        "type": task.get("type"),
        "status": task.get("status"),
        "reason": reason,
        "agent": task.get("assigned_agent_name"),
        "attempt": attempt,
        "worker": task.get("worker_id"),
        "updated_at": task.get("updated_at"),
    }


def task_progress_text(progress: dict[str, Any]) -> str:
    """``12 of 40 done (approved 10, failed 2): grading trial 3``, from a ``TaskProgress`` as JSON."""

    total = progress.get("total")
    text = f"{progress.get('done')} {'' if total is None else f'of {total} '}done"
    counts = progress.get("counts") or {}
    if counts:
        text += " (" + ", ".join(f"{name} {count}" for name, count in counts.items()) + ")"
    if progress.get("note"):
        text += f": {progress['note']}"
    return text


def _waits_for_text(blocking: dict[str, Any]) -> str:
    """``task d1, claimed by worker w1, in queue cayu.dispatch``."""

    worker = blocking.get("worker_id")
    held = f" by worker {worker}" if worker else ""
    return f"task {blocking.get('id')}, {blocking.get('status')}{held}, in queue {blocking.get('type')}"


def _print_task(payload: dict[str, Any]) -> None:
    from cayu.sessions._event_loop_lag import event_loop_lag_text

    task = payload["task"]
    fields = (
        "id",
        "type",
        "title",
        "status",
        "status_reason",
        "assigned_agent_name",
        "session_id",
        "parent_task_id",
        "task_group_id",
        "worker_id",
        "lease_expires_at",
        "created_at",
        "first_started_at",
        "started_at",
        "updated_at",
        "completed_at",
    )
    print_table(
        ("field", "value"),
        [{"field": name, "value": task.get(name)} for name in fields if task.get(name) is not None],
    )
    waits_for = task.get("waits_for")
    if isinstance(waits_for, dict):
        print(f"\nWaits for: {terminal_safe(_waits_for_text(waits_for))}")
    task_group_id = task.get("task_group_id")
    if isinstance(task_group_id, str):
        safe_group = terminal_safe(task_group_id)
        print(
            f"\nTask group: {safe_group} "
            f"(inspect with `cayu task group show {shlex.quote(safe_group)}`)"
        )
    progress = payload.get("progress")
    if isinstance(progress, dict):
        print(f"\nProgress: {terminal_safe(task_progress_text(progress))}")
    cancellation = payload["cancellation"]
    if cancellation is not None:
        print("\nCancellation")
        print_table(
            ("field", "value"),
            [
                {
                    "field": key,
                    "value": _FENCED_BY_TEXT.get(value, value) if key == "fenced_by" else value,
                }
                for key, value in cancellation.items()
                if value and key != "worker_loss"
            ],
        )
        loss = cancellation["worker_loss"]
        if loss is not None:
            print("\nWorker loss")
            print(terminal_safe(loss["summary"]))
            print_table(
                ("field", "value"),
                [
                    {"field": key, "value": value}
                    for key, value in loss.items()
                    if value is not None and key != "summary"
                ],
            )
    _print_task_timing(payload.get("timing"), task["id"])
    lag = event_loop_lag_text(payload.get("event_loop_lag"))
    if lag is not None:
        print("\nEvent loop")
        print(terminal_safe(lag))
    series = payload["retry_series"]
    if series is not None:
        print(
            "\n"
            + terminal_safe(f"Retry series {series.get('series_id')} ({series.get('disposition')})")
        )
        print_table(
            ("attempt", "task_id", "status", "disposition", "completed_at"),
            series["attempts"],
        )
        if not series["attempts_complete"]:
            print("Some attempts of this series could not be read.")
    for section in ("result", "error"):
        value = task.get(section)
        if value is not None:
            print(f"\n{section.capitalize()}")
            print(
                terminal_safe(
                    json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
                    keep_lines=True,
                )
            )


def _print_task_timing(timing: object, task_id: str) -> None:
    from cayu.cli._task_readers import MAX_TASK_SESSIONS
    from cayu.cli.session import print_timing_totals

    if not isinstance(timing, dict):
        return
    data = cast("dict[str, Any]", timing)
    print()
    if not data["session_ids"]:
        print(
            "Sessions: none run under this task are recorded."
            if data["sessions_listed"]
            else "Sessions: this Agent's Cayu doesn't list the sessions run under a task; "
            "redeploy it with a newer cayu release to see them."
        )
        return
    print_timing_totals(data)
    if data["sessions_truncated"]:
        print(f"Only the first {MAX_TASK_SESSIONS} sessions were read.")
    if data["untimed_session_ids"]:
        print(
            f"{len(data['untimed_session_ids'])} sessions report no timing; their Agent's "
            "Cayu predates it."
        )
    print(terminal_safe(f"List them with `cayu session list --task {task_id}`."))


def _page_limit(value: str) -> int:
    from cayu.cli._task_readers import MAX_TASK_PAGE

    limit = _nonnegative_int(value)
    if not 1 <= limit < MAX_TASK_PAGE:
        raise argparse.ArgumentTypeError(f"must be between 1 and {MAX_TASK_PAGE - 1}")
    return limit


def _step_page_limit(value: str) -> int:
    limit = _nonnegative_int(value)
    if not 1 <= limit <= TASK_STEP_LIST_MAX:
        raise argparse.ArgumentTypeError(f"must be between 1 and {TASK_STEP_LIST_MAX}")
    return limit


def _nonnegative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None
    if number < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return number
