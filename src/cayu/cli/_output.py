from __future__ import annotations

import argparse
import contextlib
import errno
import os
import re
import stat
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Literal, TextIO

OutputKind = Literal["text", "json", "jsonl"]
_OUTPUT_KINDS: frozenset[str] = frozenset({"text", "json", "jsonl"})
_noted_output: list[OutputKind] = []
# The parsed arguments of a running command that signs in to Cayu Cloud for its Agent.
_CLOUD_COMMAND: ContextVar[argparse.Namespace | None] = ContextVar(
    "cayu_cli_cloud_command", default=None
)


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


# What a SQLite database starts with, and the files SQLite keeps beside one: the write-ahead
# log (either byte order), the rollback journal, and the shared-memory file, whose format
# version 3007000 is in the machine's byte order: https://www.sqlite.org/fileformat.html
# and https://www.sqlite.org/walformat.html
_DATABASE_HEADERS = (
    b"SQLite format 3\x00",
    b"\x37\x7f\x06\x82",
    b"\x37\x7f\x06\x83",
    b"\xd9\xd5\x05\xf9\x20\xa1\x63\xd7",
    (3007000).to_bytes(4, sys.byteorder) + bytes(4),
)
# What SQLite adds to a database's name for the files it keeps beside it.
_DATABASE_SUFFIXES = ("-wal", "-shm", "-journal")


class OutputRefused(OSError):
    """An output that isn't opened, since writing it would destroy what is there.

    Raised before the command did any work, so there is nothing to look up before a retry.
    """


class OutputIsDatabase(OutputRefused):
    """The file named for a command's output is a SQLite database, or one of its files."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(
            errno.EEXIST,
            f"{path} is a SQLite database or one of its files, which writing would destroy; "
            "choose another file",
        )

    def __str__(self) -> str:
        return str(self.strerror)


def refuse_database_output(path: str | Path, database: str | Path | None = None) -> None:
    """Raise ``OutputIsDatabase`` when writing to ``path`` would destroy a SQLite database.

    Call it before the file is opened for writing, which empties it. ``database`` is the one
    the command uses, when it knows it: its files are recognized whatever they hold. The names
    SQLite uses beside a database count also while no such file exists, since SQLite would
    take what is written there for its own.

    Only a file that isn't there counts as nothing to lose. Whatever else keeps this from
    looking is raised as the ``OSError`` it is, so nothing is written that wasn't looked at.
    """

    target = Path(path)
    found = _file_at(target)
    if found is not None and not stat.S_ISREG(found.st_mode):
        return  # A pipe, a terminal or another device holds nothing, and reading may wait.
    names = {target, _written_file(target)}
    if (
        (found is not None and not _write_only(target) and _starts_like_database(target))
        or any(
            name.name.lower().endswith(suffix) and _is_database(Path(str(name)[: -len(suffix)]))
            for name in names
            for suffix in _DATABASE_SUFFIXES
        )
        or (database is not None and _is_file_of(names, found, Path(database)))
    ):
        raise OutputIsDatabase(path)


def _file_at(path: Path, *, follow_links: bool = True) -> os.stat_result | None:
    try:
        return path.stat(follow_symlinks=follow_links)
    except FileNotFoundError:
        return None


def _written_file(path: Path) -> Path:
    """The file that writing to ``path`` writes, every link followed; it may not exist yet."""

    passed = set()
    try:
        while path not in passed:
            passed.add(path)
            folder = Path(os.path.realpath(path.parent, strict=True))
            path = folder / path.name
            found = _file_at(path, follow_links=False)
            if found is None or not stat.S_ISLNK(found.st_mode):
                return path
            passed.add(path)
            path = folder / os.readlink(path)
    except FileNotFoundError:
        return path  # Its folder isn't there, so nothing is, and opening it fails.
    raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))


def _write_only(path: Path) -> bool:
    """Whether the file's permissions let this process write it and not read it."""

    return os.access(path, os.W_OK) and not os.access(path, os.R_OK)


def _is_database(path: Path) -> bool:
    found = _file_at(path)
    return found is not None and stat.S_ISREG(found.st_mode) and _starts_like_database(path)


def _is_file_of(names: set[Path], found: os.stat_result | None, database: Path) -> bool:
    # SQLite names the files beside a database after the file a link leads to.
    database = _written_file(database)
    for suffix in ("", *_DATABASE_SUFFIXES):
        file = Path(f"{database}{suffix}")
        if file in names:
            return True
        kept = _file_at(file)
        if found is not None and kept is not None and os.path.samestat(found, kept):
            return True
    return False


def _starts_like_database(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            start = stream.read(max(map(len, _DATABASE_HEADERS)))
    except FileNotFoundError:
        return False
    return start.startswith(_DATABASE_HEADERS)


@contextlib.contextmanager
def keeping_cloud_login(args: argparse.Namespace) -> Iterator[None]:
    """While the command runs, refuse an output that would replace what it signs in with.

    An `--application` command signs in after its output is opened, which empties the file.
    """

    from cayu.cli._cloud_login_files import remembering_piped_context

    named = getattr(args, "application", None) is not None
    token = _CLOUD_COMMAND.set(args if named else None)
    try:
        with remembering_piped_context():
            yield
    finally:
        _CLOUD_COMMAND.reset(token)


def _refuse_cloud_login_output(path: str) -> None:
    args = _CLOUD_COMMAND.get()
    if args is None:
        return
    from cayu.cli._read_targets import cloud_login_output_conflict

    conflict = cloud_login_output_conflict(path, getattr(args, "context", None))
    if conflict is not None:
        raise OutputRefused(conflict)


@contextlib.contextmanager
def output_destination(path: str | None, *, database: str | Path | None = None) -> Iterator[TextIO]:
    """Redirect stdout to an explicit destination while leaving stderr alone.

    A SQLite database, or one of its files, is refused before it is opened; ``database`` is
    the one the command uses, as ``refuse_database_output`` takes it. So is a file that an
    `--application` command signs in to Cayu Cloud with (``keeping_cloud_login``).
    """

    if path is None:
        yield sys.stdout
        return
    refuse_database_output(path, database)
    _refuse_cloud_login_output(path)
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
