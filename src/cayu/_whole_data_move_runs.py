"""The record of whole data moves that `cayu data-move` ran, and how it settles one.

`whole/RUN_ID.json` belongs to the run: written before its source opens, once its database is
known and nothing is written yet, and at its end. `whole/RUN_ID.settled.json` belongs to
`settle`, so that neither overwrites what the other found.

The record never decides. That a run was kept is proven by its marker in the database, and that
it wasn't by the database it ran in. A run that never reached a database is closed here: it
looks for `settle`'s file after it has written which database it reached, so one of the two
always sees the other.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cayu.app_database.errors import AppDatabaseError
from cayu.data_move_runs import checked_run_id, is_run_id, write_record
from cayu.whole_data_moves import (
    Found,
    MoveOutcome,
    SameDatabase,
    WholeDataMove,
    WholeDataMoveReport,
    look_up,
    run_and_report,
)

WHOLE_RUNS = "whole"
_SETTLED = ".settled.json"
# Up to the last `@` of the word, because a password may hold a `/` or an `@` itself.
_URL_LOGIN = re.compile(r"(?<=://)\S+(?=@)")


def redacted(text: str) -> str:
    """`text` without what looks like a password, a token or a key."""

    from cayu.sessions._call_inspection import redact_inspection_value

    return redact_inspection_value(_URL_LOGIN.sub("[REDACTED]", text))


class RunExists(ValueError):
    """The run id was used before."""


@dataclass(frozen=True, slots=True)
class WholeRun:
    """One record, with what `settle` found out about it."""

    data: Mapping[str, Any]
    settled: Mapping[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.data["run_id"]

    @property
    def started_at(self) -> datetime:
        return datetime.fromisoformat(self.data["started_at"])

    @property
    def outcome(self) -> MoveOutcome | None:
        """What became of it. `None` while nobody knows whether it still runs.

        | The run's own record | `settle` found nothing | `settle` found kept or undone |
        | --- | --- | --- |
        | no outcome yet | `None` | what `settle` found |
        | kept or undone | the record's | the record's |
        | unknown | unknown | what `settle` found |
        | a step ended the transaction | unknown | unknown |
        """

        if self.data["ended_itself"]:
            # The marker says nothing about such a run, so neither does what `settle` read there.
            return MoveOutcome.UNKNOWN
        own = MoveOutcome(self.data["outcome"]) if self.data["outcome"] else None
        if own in (None, MoveOutcome.UNKNOWN) and self.settled.get("outcome"):
            return MoveOutcome(self.settled["outcome"])
        return own

    @property
    def is_open(self) -> bool:
        """Whether nobody knows yet what became of it."""

        return self.outcome in (None, MoveOutcome.UNKNOWN)

    @property
    def can_settle(self) -> bool:
        return self.is_open and not self.data["ended_itself"]

    @property
    def clean(self) -> bool:
        return self.outcome is MoveOutcome.KEPT or bool(self.data["clean"])

    def to_json(self) -> dict[str, Any]:
        return {
            **self.data,
            "outcome": self.outcome,
            "clean": self.clean,
            "settled": dict(self.settled) or None,
        }


class WholeRunFiles:
    """The records in the folder `whole` of the directory that holds the other runs' records."""

    def __init__(self, runs: Path) -> None:
        self.directory = runs / WHOLE_RUNS

    def _run(self, run_id: str) -> Path:
        return self.directory / f"{checked_run_id(run_id)}.json"

    def _settled(self, run_id: str) -> Path:
        return self.directory / f"{checked_run_id(run_id)}{_SETTLED}"

    def create(self, data: Mapping[str, Any]) -> None:
        """Write a new record. Of two commands with one run id, only one gets past this."""

        self.directory.mkdir(parents=True, exist_ok=True)
        run_id = data["run_id"]
        try:
            with open(self._run(run_id), "x", encoding="utf-8"):
                pass
        except FileExistsError:
            raise RunExists(f"The run id {run_id!r} was used before. Take a new one.") from None
        if self._settled(run_id).exists():
            raise RunExists(f"The run id {run_id!r} was settled before. Take a new one.")
        self.save(data)

    def save(self, data: Mapping[str, Any]) -> None:
        write_record(self._run(data["run_id"]), data)

    def settle(self, run_id: str, found: Mapping[str, Any]) -> None:
        write_record(self._settled(run_id), found)

    def is_settled(self, run_id: str) -> bool:
        return self._settled(run_id).exists()

    def get(self, run_id: str) -> WholeRun | None:
        """The record; `None` when there is none, or it can't be read."""

        own, by_settle = self._run(run_id), self._settled(run_id)
        try:
            data = json.loads(own.read_text(encoding="utf-8"))
            settled: Mapping[str, Any] = {}
            with suppress(FileNotFoundError):
                settled = json.loads(by_settle.read_text(encoding="utf-8"))
            run = WholeRun(data, settled)
            _ = run.to_json(), run.started_at, data["move"], data["reached"], data["database"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None
        return run

    def list_runs(self, move: str | None = None, *, limit: int | None = None) -> list[WholeRun]:
        """The newest first. A record that this version can't read isn't listed."""

        names = [path.name.removesuffix(".json") for path in self.directory.glob("*.json")]
        found = [self.get(name) for name in names if is_run_id(name)]
        runs = [run for run in found if run is not None and move in (None, run.data["move"])]
        return sorted(runs, key=lambda run: run.started_at, reverse=True)[:limit]


@dataclass(slots=True)
class Finding:
    """What `settle` says, and why it says no more."""

    outcome: MoveOutcome
    clean: bool = False
    reason: str | None = None
    # Which database was recorded and which one answered, when a person said it is the same.
    override: Mapping[str, Any] | None = None
    unsaved: str | None = None


def run_with_record(
    move: WholeDataMove[Any],
    files: WholeRunFiles,
    *,
    target: str,
    run_id: str,
    dry_run: bool,
    replace: bool,
    waiting: Callable[[], None],
) -> tuple[WholeRun, str | None]:
    """Run `move`, and say why its end couldn't be recorded, when it couldn't.

    Raises before anything runs when the first record can't be written.
    """

    report = WholeDataMoveReport(move.name, run_id, dry_run, replace)
    started_at = _now()
    reached = False

    def record(ended_at: str | None = None) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "move": move.name,
            "target": redacted(target),
            "status": "started" if ended_at is None else "ended",
            "started_at": started_at,
            "ended_at": ended_at,
            "dry_run": dry_run,
            "replace": replace,
            "reached": reached,
            "database": None if report.database is None else dict(report.database),
            "outcome": None if ended_at is None else report.outcome,
            "clean": ended_at is not None and report.clean,
            "rows": report.rows,
            "verify_problems": [redacted(problem) for problem in report.verify_problems],
            "reason": None if report.reason is None else redacted(report.reason),
            "ended_itself": report.ended_itself,
        }

    def before_the_first_write() -> None:
        nonlocal reached
        reached = True
        files.save(record())
        if files.is_settled(run_id):
            raise AppDatabaseError(
                f"The run {run_id!r} was settled as undone before it began. Start a new one."
            )

    files.create(record())
    run_and_report(move, report, waiting, before_the_first_write)
    ended = record(_now())
    try:
        files.save(ended)
    except OSError as error:
        return WholeRun(ended), redacted(str(error))
    return WholeRun(ended), None


def settle_from_record(
    move: WholeDataMove[Any],
    files: WholeRunFiles,
    run_id: str,
    *,
    this_database: bool,
    waiting: Callable[[], None],
) -> Finding:
    """What became of the run `run_id`. Writes that down when it was undone, and only then ends it."""

    run = files.get(run_id)
    if run is not None and run.outcome is not None and not run.is_open:
        return Finding(run.outcome, run.clean)
    if run is not None and run.data["ended_itself"]:
        return Finding(
            MoveOutcome.UNKNOWN,
            reason="A step of the move ended the transaction itself and may have written outside "
            "it. Look at the tables.",
        )
    if run is not None and not run.data["reached"]:
        files.settle(run_id, {"at": _now(), "outcome": None})
        run = files.get(run_id)
        if run is not None and not run.data["reached"]:
            found = Finding(MoveOutcome.UNDONE, reason="It had not reached its database.")
            _save(files, run_id, found)
            return found

    recorded = None if run is None else run.data["database"]
    try:
        answer = look_up(
            move.target(),
            run_id,
            waiting,
            recorded=recorded,
            # Nobody can say of a run without a record where it was.
            vouched=this_database and run is not None,
            close_for=move.name,
        )
    except Exception as error:
        reason = f"The database couldn't be asked: {type(error).__name__}: {error}"
        return Finding(MoveOutcome.UNKNOWN, reason=redacted(reason))
    found = Finding(answer.outcome, answer.outcome is MoveOutcome.KEPT)
    if answer.outcome is MoveOutcome.UNDONE and answer.same is not SameDatabase.SAME:
        found.override = {"recorded": recorded, "answered": answer.database}
    if answer.outcome is MoveOutcome.UNKNOWN:
        found.reason = _why_unknown(run, recorded, answer)
    elif run is not None:
        _save(files, run_id, found)
    return found


def _why_unknown(run: WholeRun | None, recorded: Mapping[str, Any] | None, answer: Found) -> str:
    if run is None:
        return (
            "There is no readable record of it here, and this database has no finished run of "
            "that id. It may have run in another one."
        )
    if answer.same is SameDatabase.SAME:
        return "The database has the run as unfinished. Look at the tables."
    return (
        f"The run wrote to {database_name(recorded)}, and {database_name(answer.database)} "
        "answers now, without a trace of a finished run. If it is the same one, moved or "
        "restored, say so with --this-database."
    )


def database_name(identity: Mapping[str, Any] | None) -> str:
    if identity is None:
        return "a database that doesn't say which one it is"
    if identity["kind"] == "sqlite":
        return (
            f"the file {identity['file']} (device {identity['device']}, inode {identity['inode']})"
        )
    return (
        f"PostgreSQL database {identity['name']} (oid {identity['database']}, schema "
        f"{identity['schema']}) of server {identity['system']}"
    )


def _save(files: WholeRunFiles, run_id: str, found: Finding) -> None:
    try:
        files.settle(run_id, {"at": _now(), "outcome": found.outcome, "override": found.override})
    except OSError as error:
        found.unsaved = redacted(str(error))


def _now() -> str:
    return datetime.now(UTC).isoformat()
