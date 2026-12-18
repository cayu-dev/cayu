from __future__ import annotations

import argparse
import contextlib
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Literal, TextIO

OutputKind = Literal["text", "json", "jsonl"]
_OUTPUT_KINDS: frozenset[str] = frozenset({"text", "json", "jsonl"})
_noted_output: list[OutputKind] = []


def add_output_options(
    parser: argparse.ArgumentParser,
    *,
    formats: Sequence[str] = ("json", "table"),
    default: str = "json",
    output_help: str = "Write output to FILE instead of stdout.",
) -> None:
    """Add the shared format/destination contract for structured CLI output."""

    choices = tuple(formats)
    if default not in choices:
        raise ValueError("default output format must be one of formats")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--format",
        dest="output_format",
        choices=choices,
        default=default,
        help=f"Output format (default: {default}).",
    )
    if "json" in choices:
        group.add_argument(
            "--json",
            dest="output_format",
            action="store_const",
            const="json",
            help="Emit JSON (shorthand for `--format json`).",
        )
    if "table" in choices:
        group.add_argument(
            "--table",
            dest="output_format",
            action="store_const",
            const="table",
            help="Emit human-readable output (shorthand for `--format table`).",
        )
    if "html" in choices:
        group.add_argument(
            "--html",
            dest="output_format",
            action="store_const",
            const="html",
            help="Emit HTML (shorthand for `--format html`).",
        )
    if "jsonl" in choices:
        group.add_argument(
            "--jsonl",
            dest="output_format",
            action="store_const",
            const="jsonl",
            help="Emit JSON Lines (shorthand for `--format jsonl`).",
        )
    parser.add_argument(
        "--output",
        "-o",
        metavar="FILE",
        help=output_help,
    )


def parsed_output_kind(args: argparse.Namespace) -> OutputKind:
    """What a parsed command writes to stdout: text, one JSON document, or JSON Lines.

    A command that takes :func:`add_output_options` writes its ``output_format``,
    chosen or default; one with a ``--json`` switch writes JSON when it is on and
    text otherwise. A command with neither declares its output with
    ``set_defaults(_output_kind=...)``: a kind, or a function of the parsed
    arguments for one whose options pick it. Anything else writes text.
    """

    declared = getattr(args, "_output_kind", None)
    if callable(declared):
        declared = declared(args)
    if declared in _OUTPUT_KINDS:
        return declared
    chosen = getattr(args, "output_format", None)
    if chosen in {"json", "jsonl"}:
        return chosen
    if chosen is None and getattr(args, "json", False) is True:
        return "json"
    return "text"


def note_output_kind(kind: OutputKind) -> None:
    """Record what the running command writes to stdout, for the newer-release notice.

    Once a command has written JSON Lines it stays a stream of records, whatever it
    writes after them.
    """

    if _noted_output and _noted_output[0] == "jsonl":
        return
    _noted_output[:] = [kind]


def noted_output_kind() -> OutputKind | None:
    return _noted_output[0] if _noted_output else None


def forget_output_kind() -> None:
    _noted_output.clear()


@contextlib.contextmanager
def output_destination(path: str | None) -> Iterator[TextIO]:
    """Redirect stdout to an explicit destination while leaving stderr alone."""

    if path is None:
        yield sys.stdout
        return
    with (
        Path(path).open("w", encoding="utf-8") as stream,
        contextlib.redirect_stdout(stream),
    ):
        yield stream


# C0 and C1 control characters, which a terminal may act on (escape sequences, OSC 52).
_TERMINAL_CONTROLS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_TERMINAL_CONTROLS_EXCEPT_LINES = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def terminal_safe(text: str, *, keep_lines: bool = False) -> str:
    """``text`` with control characters shown as ``\\xNN``, for human-readable output.

    Stored or remote text (task titles, error messages, knowledge entries) can carry
    escape sequences that would rewrite the terminal or its clipboard. ``keep_lines``
    keeps newlines and tabs for multi-line text.
    """

    pattern = _TERMINAL_CONTROLS_EXCEPT_LINES if keep_lines else _TERMINAL_CONTROLS
    return pattern.sub(lambda match: f"\\x{ord(match.group()):02x}", text)


def note(text: str) -> None:
    """Print ``text`` on stderr with controls escaped: progress beside a command's output."""

    print(terminal_safe(text, keep_lines=True), file=sys.stderr, flush=True)


def print_table(headers: Sequence[str], rows: Sequence[Mapping[str, object]]) -> None:
    """Print ``rows`` as aligned columns, ``-`` for a missing value, controls escaped."""

    if not rows:
        return
    rendered = [
        [
            "-" if row.get(header) is None else terminal_safe(str(row.get(header)))
            for header in headers
        ]
        for row in rows
    ]
    widths = [
        max(len(header), *(len(row[index]) for row in rendered))
        for index, header in enumerate(headers)
    ]
    print("  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    for row in rendered:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))
