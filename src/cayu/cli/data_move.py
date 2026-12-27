"""`cayu data-move run MODULE:NAME`: run a data move (`cayu.data_moves`) and report it.

The target is a `DataMove`, or a function without arguments that returns one, in the project
in the working directory. The move connects wherever its own code does, usually
`CAYU_DATABASE_URL`, so the command runs the same on a laptop, in CI and as a deploy step.
Each run is recorded as it goes (`cayu.data_move_runs`); `resume` goes on from a record and
`runs` lists them.

A `WholeDataMove` runs with the same command (`cayu._whole_data_move_runs` keeps its record).
It can't be resumed; `settle` says whether a run without an outcome was kept.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from shlex import quote
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from cayu.data_move_runs import (
    DataMoveRun,
    DataMoveRunStore,
    FileDataMoveRunStore,
    RunOptions,
    default_run_store,
    resume_recorded,
    run_recorded,
)
from cayu.data_moves import DataMove, DataMoveReport, StepOutcome, run_data_move

if TYPE_CHECKING:
    from cayu._whole_data_move_runs import WholeRun, WholeRunFiles
    from cayu.whole_data_moves import MoveOutcome, WholeDataMove

_TARGET_HELP = (
    "A name declared in [tool.cayu.data_moves], or the module:name of a DataMove, a "
    "WholeDataMove or a function returning one."
)
#: Exit status of a run that read every page with no conflict, failure or verify problem.
EXIT_CLEAN = 0
#: Exit status of a run with conflicts, failures or verify problems, or that stopped early.
EXIT_NOT_CLEAN = 3
#: Exit status when nobody can say whether a whole data move was kept.
EXIT_NOT_KNOWN = 4


def add_data_move_parser(subparsers: Any) -> None:
    group = subparsers.add_parser(
        "data-move",
        help="Run a data move: copy or reshape records, item by item or all or nothing.",
        description=(
            "Run a data move defined with cayu.data_moves: a paged source and one idempotent "
            "step per item, with dry run, conflict reporting and a final check. Or one defined "
            "with cayu.whole_data_moves, which is kept whole or not at all."
        ),
    )
    commands = group.add_subparsers(dest="data_move_command", required=True)
    run = commands.add_parser(
        "run",
        help="Run a data move and report what each item's step did.",
        description=(
            "Run the data move TARGET (module:name of a DataMove, or of a function that "
            "returns one) page by page, then its verify step. Exits 0 when every page was "
            f"read with no conflict, failure or verify problem, {EXIT_NOT_CLEAN} otherwise; "
            "rerun with --after RESUME_AFTER to go on from where a run stopped. A WholeDataMove "
            "runs in one transaction: exits 0 when it was kept or a dry run matched, "
            f"{EXIT_NOT_CLEAN} when nothing was kept, and {EXIT_NOT_KNOWN} when that isn't "
            "known, which `settle` can find out."
        ),
    )
    run.add_argument("target", help=_TARGET_HELP)
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="Decide every item's outcome without writing anything.",
    )
    run.add_argument(
        "--page-size", type=_positive, default=None, help="Items per source page (100)."
    )
    run.add_argument(
        "--after", help="Start after this source cursor, from a report's resume_after."
    )
    run.add_argument(
        "--max-items",
        type=_positive,
        help="Stop after about this many items, at a page boundary.",
    )
    run.add_argument(
        "--stop-on-failure",
        action="store_true",
        help="Stop at the first item whose step fails, instead of reporting it and going on.",
    )
    run.add_argument(
        "--no-record",
        action="store_true",
        help="Keep no run record, so the run can't be resumed with `resume`.",
    )
    run.add_argument(
        "--replace",
        action="store_true",
        help="WholeDataMove only: empty its tables first, in the same transaction.",
    )
    run.add_argument("--run-id", help="WholeDataMove only: a new id for the run, to settle it by.")
    _add_store(run)
    run.add_argument("--json", action="store_true", help="Print the report as JSON.")
    settle = commands.add_parser(
        "settle",
        help="Say whether a WholeDataMove's run was kept. Writes to the database if it wasn't.",
        description=(
            "Say what became of run --run-id of the WholeDataMove TARGET, after waiting for it "
            "when it still runs. When nothing was kept, this WRITES that down in the move's "
            "database (table cayu_data_moves) and beside the run's record, and the run can't "
            "begin any more. When the answer isn't known it writes nothing to the database. "
            f"Exits 0 when the run was kept, {EXIT_NOT_CLEAN} when it was undone and "
            f"{EXIT_NOT_KNOWN} when that isn't known."
        ),
    )
    settle.add_argument("target", help=_TARGET_HELP)
    settle.add_argument("--run-id", required=True, help="The run to settle.")
    settle.add_argument(
        "--this-database",
        action="store_true",
        help=(
            "Take the database that answers for the one the run wrote to, though its record "
            "names another one or none. The record then says that you did."
        ),
    )
    _add_store(settle)
    settle.add_argument("--json", action="store_true", help="Print the answer as JSON.")
    resume = commands.add_parser(
        "resume",
        help="Go on with a recorded run from where it stopped.",
        description=(
            "Go on with run --run-id, or the newest run of TARGET that didn't finish, from its "
            "record, with the options it started with. A run whose process stopped mid-page "
            "moves that page again; its steps are idempotent."
        ),
    )
    resume.add_argument("target", help=_TARGET_HELP)
    resume.add_argument("--run-id", help="The run to go on with (default: the newest open one).")
    _add_store(resume)
    resume.add_argument("--json", action="store_true", help="Print the run record as JSON.")
    runs = commands.add_parser(
        "runs",
        help="List recorded runs, newest first.",
        description="List the recorded data-move runs, newest first, or show one with --run-id.",
    )
    runs.add_argument("--move", help="Only the runs of the move with this name.")
    runs.add_argument("--run-id", help="Show this run's whole record.")
    runs.add_argument("--limit", type=_positive, default=20, help="Runs to list (20).")
    _add_store(runs)
    runs.add_argument("--json", action="store_true", help="Print JSON.")


def _add_store(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--runs-dir",
        type=Path,
        help=(
            "Where run records live (default: CAYU_DATA_VOLUME/data-moves, else "
            "data/data-moves in the working directory)."
        ),
    )


def run_data_move_command(args: argparse.Namespace) -> int:
    from cayu._data_move_declarations import whole_data_move_refusal
    from cayu._whole_data_move_runs import redacted

    store: DataMoveRunStore = (
        default_run_store() if args.runs_dir is None else FileDataMoveRunStore(args.runs_dir)
    )
    if args.data_move_command == "runs":
        return _list_runs(args, store)
    move = _load_move(args.target)
    if move is None:
        return 2
    if not isinstance(move, DataMove):
        if args.data_move_command == "settle":
            return _settle(args, move)
        if args.data_move_command == "run":
            return _run_whole(args, move)
    if refusal := whole_data_move_refusal(move, redacted(args.target)):
        return _refuse(refusal)
    assert isinstance(move, DataMove)
    if args.data_move_command == "settle":
        return _refuse("only a WholeDataMove is settled. Go on with this one with `resume`.")
    if args.data_move_command == "resume":
        try:
            run = resume_recorded(move, store, run_id=args.run_id)
        except (LookupError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return _finish(args, run.report, run)
    if args.replace or args.run_id is not None:
        return _refuse("--replace and --run-id are for a WholeDataMove.")
    options = RunOptions(
        page_size=args.page_size or 100,
        max_items=args.max_items,
        stop_on_failure=args.stop_on_failure,
    )
    if args.no_record:
        report = run_data_move(
            move,
            dry_run=args.dry_run,
            page_size=options.page_size,
            after=args.after,
            max_items=options.max_items,
            stop_on_failure=options.stop_on_failure,
        )
        return _finish(args, report, None)
    run = run_recorded(move, store, dry_run=args.dry_run, after=args.after, options=options)
    return _finish(args, run.report, run)


def _load_move(target_name: str) -> DataMove[Any] | WholeDataMove[Any] | None:
    from cayu._data_move_declarations import (
        DataMoveDeclarationError,
        declared_data_move_project,
        load_declared_move,
        load_move,
    )
    from cayu._whole_data_move_runs import redacted

    try:
        if ":" not in target_name:
            root, declared = declared_data_move_project()
            if target_name not in declared:
                print(
                    f"error: no data move {target_name!r} is declared in "
                    "[tool.cayu.data_moves]; name one, or give its module:name.",
                    file=sys.stderr,
                )
                return None
            return load_declared_move(target_name, declared[target_name], project=root)
        return load_move(target_name)
    except DataMoveDeclarationError as exc:
        print(f"error: {redacted(str(exc))}", file=sys.stderr)
        return None


def _refuse(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def _whole_files(args: argparse.Namespace) -> WholeRunFiles:
    from cayu._whole_data_move_runs import WholeRunFiles

    return WholeRunFiles(args.runs_dir or default_run_store().directory)


def _settle_line(args: argparse.Namespace, target: str, run_id: str) -> str:
    from cayu._whole_data_move_runs import redacted

    where = "" if args.runs_dir is None else f" --runs-dir {quote(str(args.runs_dir))}"
    return f"cayu data-move settle {quote(redacted(target))} --run-id {run_id}{where}"


def _say(message: str) -> None:
    """Beside the answer, which `--json` keeps alone on standard output."""

    print(message, file=sys.stderr, flush=True)


def _run_whole(args: argparse.Namespace, move: WholeDataMove[Any]) -> int:
    from cayu._whole_data_move_runs import run_with_record

    if args.page_size or args.after or args.max_items or args.stop_on_failure or args.no_record:
        return _refuse(
            "a WholeDataMove has no pages and always keeps a record, so it takes no --page-size, "
            "--after, --max-items, --stop-on-failure or --no-record."
        )
    files = _whole_files(args)
    for earlier in files.list_runs(move.name):
        if earlier.can_settle:
            _say(
                f"The outcome of the earlier run {earlier.run_id} isn't known. "
                f"`{_settle_line(args, args.target, earlier.run_id)}` finds out."
            )
    run_id = uuid4().hex[:16] if args.run_id is None else args.run_id
    try:
        _say(f"Data move {move.name}, run {run_id}.")
        run, unsaved = run_with_record(
            move,
            files,
            target=args.target,
            run_id=run_id,
            dry_run=args.dry_run,
            replace=args.replace,
            waiting=lambda: _say("Waiting for another run or transaction on these tables to end."),
        )
    except (OSError, ValueError) as exc:
        return _refuse(f"nothing ran: {exc}")
    except BaseException:
        _say(f"Interrupted. `{_settle_line(args, args.target, run_id)}` says whether it was kept.")
        raise
    if unsaved is not None:
        _say(f"warning: the outcome couldn't be recorded: {unsaved}")
    if args.json:
        print(json.dumps(run.to_json(), indent=2))
    else:
        _print_whole(run, _settle_line(args, args.target, run_id))
    return _exit(run.outcome, run.clean)


def _settle(args: argparse.Namespace, move: WholeDataMove[Any]) -> int:
    from cayu._whole_data_move_runs import database_name, settle_from_record

    files = _whole_files(args)
    try:
        run = files.get(args.run_id)
        if run is not None and run.data["move"] != move.name:
            return _refuse(f"run {args.run_id} is of the data move {run.data['move']!r}.")
        found = settle_from_record(
            move,
            files,
            args.run_id,
            this_database=args.this_database,
            waiting=lambda: _say("Waiting for the run to end, or for another one."),
        )
    except (OSError, ValueError) as exc:
        return _refuse(str(exc))
    if found.unsaved is not None:
        _say(f"warning: the outcome couldn't be recorded: {found.unsaved}")
    if args.json:
        answer = {"run_id": args.run_id, "move": move.name, "outcome": found.outcome}
        answer |= {"clean": found.clean, "reason": found.reason, "override": found.override}
        print(json.dumps(answer, indent=2))
        return _exit(found.outcome, found.clean)
    print(f"Run {args.run_id}: {_OUTCOMES[found.outcome]}")
    if found.reason is not None:
        print(f"  {found.reason}")
    if found.override is not None:
        print(
            f"  The record names {database_name(found.override['recorded'])}. You said that it is "
            f"{database_name(found.override['answered'])}, which answered. The record says so now."
        )
    return _exit(found.outcome, found.clean)


_OUTCOMES = {
    None: "no outcome recorded; it may still be running.",
    "kept": "kept.",
    "undone": "undone, nothing was kept.",
    "unknown": "not known whether it was kept.",
}


def _exit(outcome: MoveOutcome | None, clean: bool) -> int:
    if outcome in (None, "unknown"):
        return EXIT_NOT_KNOWN
    return EXIT_CLEAN if clean else EXIT_NOT_CLEAN


def _print_whole(run: WholeRun, settle_line: str) -> None:
    data, outcome = run.data, run.outcome
    mode = " (dry run)" if data["dry_run"] else ""
    said = "clean, nothing was kept." if data["dry_run"] and run.clean else _OUTCOMES[outcome]
    print(f"Data move {data['move']}{mode}, run {run.run_id}: {said}")
    print(f"  started {data['started_at']}")
    for table, count in data["rows"].items():
        print(f"  {table}: {count} row(s)")
    for problem in data["verify_problems"]:
        print(f"  verify: {problem}")
    if data["reason"] is not None:
        print(f"  {data['reason']}")
    if run.settled.get("override"):
        print("  A person said that the database which answered is the one the run wrote to.")
    if data["ended_itself"]:
        print("  A step ended the transaction itself. Look at the tables, then correct the step.")
    elif run.can_settle:
        print(f"  `{settle_line}` finds out.")


def _finish(args: argparse.Namespace, report: DataMoveReport, run: DataMoveRun | None) -> int:
    if args.json:
        print(json.dumps(report.to_json() if run is None else run.to_json(), indent=2))
    else:
        _print_report(report, run)
    return EXIT_CLEAN if report.clean else EXIT_NOT_CLEAN


def _list_runs(args: argparse.Namespace, store: DataMoveRunStore) -> int:
    if args.run_id is not None:
        try:
            run = store.get(args.run_id)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        whole = _whole_files(args).get(args.run_id) if run is None else None
        if whole is not None:
            if args.json:
                print(json.dumps(whole.to_json(), indent=2))
            else:
                _print_whole(whole, _settle_line(args, whole.data["target"], whole.run_id))
            return 0
        if run is None:
            print(f"error: no run {args.run_id} is recorded", file=sys.stderr)
            return 3
        if args.json:
            print(json.dumps(run.to_json(), indent=2))
        else:
            _print_report(run.report, run)
        return 0
    runs = store.list_runs(args.move, limit=args.limit)
    whole_runs = _whole_files(args).list_runs(args.move, limit=args.limit)
    newest = sorted([*runs, *whole_runs], key=lambda run: run.started_at, reverse=True)
    del newest[args.limit :]
    if args.json:
        listed = {
            "runs": [run.to_json() for run in newest if isinstance(run, DataMoveRun)],
            "whole_runs": [run.to_json() for run in newest if not isinstance(run, DataMoveRun)],
        }
        print(json.dumps(listed, indent=2))
        return 0
    if not newest:
        print("No data-move runs are recorded.")
    for run in newest:
        if not isinstance(run, DataMoveRun):
            dry = " dry-run" if run.data["dry_run"] else ""
            print(
                f"{run.run_id}  {run.data['move']}  whole{dry}  "
                f"{run.started_at.isoformat(timespec='seconds')}  {_OUTCOMES[run.outcome]}"
            )
            if run.can_settle:
                print(f"  `{_settle_line(args, run.data['target'], run.run_id)}` finds out.")
            continue
        counts = ", ".join(
            f"{outcome.value} {count}" for outcome, count in run.report.counts.items() if count
        )
        dry = " dry-run" if run.report.dry_run else ""
        print(
            f"{run.run_id}  {run.move}  {run.status}{dry}  "
            f"{run.started_at.isoformat(timespec='seconds')}  {counts or 'no items'}"
        )
    return 0


def _print_report(report: DataMoveReport, run: DataMoveRun | None = None) -> None:
    mode = " (dry run: nothing written)" if report.dry_run else ""
    recorded = "" if run is None else f", run {run.run_id}"
    print(f"Data move {report.name}{mode}{recorded}: {report.pages} page(s).")
    for outcome in StepOutcome:
        if report.counts[outcome]:
            print(f"  {outcome.value}: {report.counts[outcome]}")
    for item in report.items:
        reason = f": {item.detail}" if item.detail else ""
        print(f"  {item.outcome.value} {item.key}{reason}")
    if report.stopped_by is not None:
        reason = f": {report.stopped_by.detail}" if report.stopped_by.detail else ""
        print(f"  stopped at {report.stopped_by.key}{reason}")
    for problem in report.verify_problems:
        print(f"  verify: {problem}")
    if not report.complete:
        if run is not None:
            print(
                "Stopped before the last page; go on with "
                f"`cayu data-move resume TARGET --run-id {run.run_id}`."
            )
        else:
            resume = "" if report.resume_after is None else f" --after={quote(report.resume_after)}"
            print(f"Stopped before the last page; go on with `cayu data-move run ...{resume}`.")


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError("must be a whole number of at least 1")
    return number
