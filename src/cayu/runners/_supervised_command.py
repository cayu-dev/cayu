"""Run local commands so that a file says which of them have stopped, with all they started."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Final

_SUPERVISOR: Final = str(Path(__file__).with_name("_command_supervisor.py"))


def own_exit() -> int | None:
    """A descriptor that says when this process is gone, for a supervisor to watch.

    The end of a pipe doesn't: a process that was forked from this one holds a copy of it. It
    is opened once and kept. ``None`` where the system has no such descriptors.
    """

    return _own_exit(os.getpid())


@lru_cache(maxsize=1)
def _own_exit(process_id: int) -> int | None:
    try:
        return os.pidfd_open(process_id)
    except (AttributeError, OSError):
        return None


def let_it_outlive_its_transport(process: asyncio.subprocess.Process) -> None:
    """Keep asyncio from killing a supervisor that still ends what it supervises.

    A transport kills its process when it is closed or collected, which also happens after the
    loop has ended. A supervisor ends by itself, at the latest when this process is gone.
    """

    popen = getattr(getattr(process, "_transport", None), "_proc", None)
    if popen is not None:
        popen.kill = lambda: None


@dataclass(frozen=True)
class CommandNotes:
    """Where the end of each command is noted.

    ``file`` is open for appending. ``start`` notes there that a command is about to start,
    and returns the line that says it has stopped.
    """

    file: int
    start: Callable[[], str]


command_notes: ContextVar[CommandNotes | None] = ContextVar("cayu_command_notes", default=None)


class CommandSupervisorLost(RuntimeError):
    """The supervisor ended without saying that the command stopped, so it may still run."""


class SupervisedCommand:
    """One command that a supervisor of its own runs. Leaving the context ends it."""

    # The command's own variables could change how the supervisor itself behaves.
    environment: Final = {"PATH": os.defpath, "LANG": "C.UTF-8"}

    def __init__(self, argv: list[str], variables: dict[str, str], notes: CommandNotes) -> None:
        pairs = [f"{name}={value}" for name, value in variables.items()]
        parts = [str(len(argv)), *argv, *pairs]
        if any("\0" in part for part in parts):
            raise ValueError("embedded null byte")
        if (worker := own_exit()) is None:
            raise RuntimeError("Supervised commands need a system that has process descriptors.")
        # In memory only, because a variable can hold a secret.
        self._launch = os.memfd_create("cayu-command")
        try:
            with os.fdopen(os.dup(self._launch), "wb") as launch:
                launch.write(os.fsencode("\0".join(parts)))
            self._read, self._write = os.pipe()
        except BaseException:
            os.close(self._launch)
            raise
        self._open = {self._launch, self._read, self._write}
        self.pass_fds = (self._read, self._launch, notes.file, worker)
        self._notes = notes
        self._end = ""

    def __enter__(self) -> SupervisedCommand:
        return self

    def __exit__(self, *_exc: object) -> None:
        for descriptor in tuple(self._open):
            self._close(descriptor)

    def _close(self, descriptor: int) -> None:
        if descriptor in self._open:
            self._open.discard(descriptor)
            os.close(descriptor)

    def start(self) -> list[str]:
        """Note that the command starts, and return how to start its supervisor."""

        self._end = self._notes.start()
        return [sys.executable, "-I", "-S", _SUPERVISOR, self._end, *map(str, self.pass_fds)]

    def admit(self) -> None:
        """Let the supervisor start the command. Until then it can't have run."""

        self._tell(b"\x01")

    def never_ran(self) -> None:
        """Note the end of a command that was never admitted."""

        with suppress(OSError):
            os.write(self._notes.file, f"{self._end}\n".encode())

    def stop(self) -> None:
        """Ask the supervisor to end the command and everything that it started."""

        # Closing alone isn't enough while a process forked from this one holds a copy.
        self._tell(b"\x00")
        self._close(self._write)

    def _tell(self, message: bytes) -> None:
        if self._write in self._open:
            with suppress(BrokenPipeError):  # The supervisor has ended.
                os.write(self._write, message)

    def stopped(self) -> bool:
        """Whether it has said that nothing of the command is left, or that it never ran."""

        return self._ending() is not None

    def raise_failure(self) -> None:
        """Raise the error that kept the command from starting, or that nobody stopped it."""

        ending = self._ending()
        if ending is None:
            raise CommandSupervisorLost("The command's supervisor was lost while it ran.")
        if ending:
            raise OSError(ending, os.strerror(ending))

    def _ending(self) -> int | None:
        written = os.pread(self._launch, 16, 0)
        number = written.removesuffix(b"\n")
        # Until then it holds the launch, which has a zero byte after its first number.
        return int(number) if number != written and number.isdigit() else None
