"""Keep a finished eval run: check its outputs before the first trial, then write what can be."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cayu._validation import DurableValueError, copy_durable_metadata
from cayu.cli._eval_memory_key import MEMORY_EVIDENCE_KEY_METADATA
from cayu.cli._output import refuse_database_output, terminal_safe
from cayu.evals._admission import LaunchSchedulingSummary


def metadata_has_room(metadata: dict[str, Any]) -> bool:
    """Whether run metadata can also hold the fixed-size entries the command adds."""

    now = datetime.now(UTC).replace(microsecond=1)
    longest = sys.float_info.min  # No nonnegative float prints longer.
    evidence = LaunchSchedulingSummary(
        stagger_seconds=longest,
        admission_count=sys.maxsize,
        first_admitted_at=now,
        last_admitted_at=now,
        minimum_interval_seconds=longest,
    )
    added = {
        "cayu_launch_scheduling": evidence.model_dump(mode="json"),
        MEMORY_EVIDENCE_KEY_METADATA: {"source": "environment or project_file"},
    }
    try:
        copy_durable_metadata({**metadata, **added})
    except DurableValueError:
        return False
    return True


def require_metadata_room(metadata: dict[str, Any]) -> None:
    """Refuse suite metadata that leaves no room for what the command records of a run."""

    if not metadata_has_room(metadata):
        raise ValueError(
            "The suite's metadata leaves no room for what cayu eval run records with it; "
            "shorten it. No trial started."
        )


def prepare_output_files(*outputs: tuple[str, str | None]) -> None:
    """Refuse a result file that can't be written, while no trial has run yet."""

    for option, value in outputs:
        if value is None:
            continue
        path = Path(value)
        try:
            refuse_database_output(path)
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ValueError(f"{option} can't be written: {exc}. No trial started.") from exc
        blocked = path.is_dir() or not os.access(path if path.exists() else path.parent, os.W_OK)
        if blocked:
            raise ValueError(f"{option} can't be written: {value}. No trial started.")


def write_results(
    content: str,
    *,
    output: str | None,
    html_output: str | None,
    render_html: Callable[[], str],
    write: Callable[[str, str | None], None],
) -> bool:
    """Write a finished run's JSON and HTML; say what couldn't be written and return False.

    JSON that can't reach its file goes to standard output, and neither result keeps the
    other, or a later publication, from being written.
    """

    complete = True
    try:
        write(content, output)
    except OSError as exc:
        if output is None:
            raise
        _note(f"--output could not be written ({exc}); the JSON result is on standard output.")
        write(content, None)
        complete = False
    if html_output is not None:
        try:
            write(render_html(), html_output)
        except Exception as exc:
            _note(
                f"--html-output could not be written ({type(exc).__name__}: {exc}); "
                "`cayu eval report` makes it from the JSON result."
            )
            complete = False
    return complete


def _note(message: str) -> None:
    print(f"cayu eval run: {terminal_safe(message)}", file=sys.stderr)
