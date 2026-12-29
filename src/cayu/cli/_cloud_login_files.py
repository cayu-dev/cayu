"""The files signing in to Cayu Cloud reads, which no command's output may replace."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

# What the running command read of a context that can be read only once, by its path.
_READ_ONCE: ContextVar[dict[Path, str] | None] = ContextVar("cayu_cli_read_once", default=None)


@contextmanager
def remembering_piped_context() -> Iterator[None]:
    """While the command runs, keep a context that is a pipe (`--context /dev/stdin`, a process
    substitution), so that the check of the output and signing in can both use it."""

    token = _READ_ONCE.set({})
    try:
        yield
    finally:
        _READ_ONCE.reset(token)


def context_text(path: Path) -> str:
    """The text of the Cloud context at ``path``."""

    kept = _READ_ONCE.get()
    if kept is None or _rereadable(path):
        return path.read_text()
    if path not in kept:
        kept[path] = path.read_text()
    return kept[path]


def cloud_login_files(context: Path | None) -> list[tuple[str, Path]]:
    """The files an `--application` command may sign in to Cayu Cloud with: the active
    selection, the context it selects (`--context`, `CAYU_CLOUD_CONTEXT` or the selection), the
    API key file or install login that context or `CAYU_CLOUD_API_KEY_FILE` names, the portal
    sign-in the context names, and the saved login."""

    from cayu.cli._cloud_auth import _default_auth_path
    from cayu.cli.cloud import (
        CloudCommandError,
        _active_config_path,
        _context_file_path,
        _read_context,
        _selected_context_path,
    )

    files = [
        ("the Cloud selection", _active_config_path()),
        ("the Cloud login", _default_auth_path()),
    ]
    key_file = os.environ.get("CAYU_CLOUD_API_KEY_FILE")
    if key_file:
        files.append(("the Cloud API key file", Path(key_file).expanduser()))
    try:
        chosen = _selected_context_path(context)
        if chosen is not None:
            files.append(("the Cloud context", chosen))
            if _READ_ONCE.get() is not None or _rereadable(chosen):
                selected = _read_context(chosen)
                # A context signs in with an API-key file or with its install's own login.
                key, label = (
                    ("login_file", "the Cloud login")
                    if "login_file" in selected
                    else ("api_key_file", "the Cloud API key file")
                )
                files.append((label, _context_file_path(chosen, str(selected[key]))))
                # A sign-in through the portal is kept in a file of its own, read first.
                if "cli_session_file" in selected:
                    portal = _context_file_path(chosen, str(selected["cli_session_file"]))
                    files.append(("the Cloud sign-in", portal))
    except CloudCommandError:
        # No valid context is selected; signing in reports that.
        pass
    return files


def refuse_cloud_login_output(arguments: argparse.Namespace) -> None:
    """Refuse a `cayu cloud` command whose `--output` is a file it signs in with, before it
    does anything. A command that only ever makes a new file says so with
    ``_cloud_output_is_new`` and isn't looked at: `bundle` works without a login."""

    output = getattr(arguments, "output", None)
    if output is None or getattr(arguments, "_cloud_output_is_new", False):
        return
    from cayu.cli.cloud import CloudCommandError

    # As the command opens it: of these, only `console` expands a leading `~`.
    written = Path(output).expanduser() if arguments.command == "console" else Path(output)
    files = cloud_login_files(getattr(arguments, "context", None))
    key_file = getattr(arguments, "api_key_file", None)
    if key_file is not None:
        files.append(("the Cloud API key file", Path(key_file).expanduser()))
    for name, path in files:
        if same_file(written, path):
            raise CloudCommandError("invalid_input", f"--output and {name} name the same file.")


def _rereadable(path: Path) -> bool:
    """Whether ``path`` can be read a second time: a regular file,
    not a pipe or a descriptor (`/dev/stdin`) that one read drains."""

    resolved = path.resolve()
    return resolved.parts[1:2] not in {("dev",), ("proc",)} and resolved.is_file()


def same_file(first: Path, second: Path) -> bool:
    if first.resolve() == second.resolve():
        return True
    try:
        return first.samefile(second)
    except OSError:
        # A file that doesn't exist yet, or that can't be read, is no file already named
        # twice; writing it reports what is wrong.
        return False
