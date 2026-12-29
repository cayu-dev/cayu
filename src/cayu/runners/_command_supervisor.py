"""Run one local command, and end whatever is left of it before saying that it stopped.

``LocalRunner`` runs this file by path with ``python -I -S``, so it can't import ``cayu``:

    worker --control pipe--> supervisor --> command --> anything it starts

The supervisor adopts every process whose parent ends, also one that left the command's group
or session. It ends them all when the command itself has ended, when the worker asks for it or
when the worker is gone. ``worker_fd`` says that, since a process forked from the worker can
hold the pipe open. Only when no process is left does it write the note to ``notes_fd``.
It starts the command only once the worker has admitted it, so that a worker whose launch
failed or was cancelled knows that nothing ran.
Its copy of that descriptor also keeps a lock on the file. The command gets neither.

It starts once for every command, so it imports as little as it can.
"""

import os
import select
import signal
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import _process_tree as tree  # ty: ignore[unresolved-import]

_ADMITTED = b"\x01"
# Between SIGTERM and SIGKILL. A killed command gets no grace.
_NO_GRACE = 0.0
_KILL_GRACE_SECONDS = 1.0


def _start(argv: list[bytes], variables: dict[bytes, bytes]) -> tuple[int | None, int]:
    """Start the command in a session of its own. Return its process and why it didn't run."""

    read_fd, write_fd = os.pipe()
    try:
        pid = os.fork()
    except OSError as error:
        return None, error.errno or 0
    if pid == 0:
        try:
            os.setsid()
            for number in (signal.SIGPIPE, signal.SIGXFSZ):
                signal.signal(number, signal.SIG_DFL)  # Python ignores them.
            os.execvpe(argv[0], argv, variables)
        except OSError as error:
            os.write(write_fd, str(error.errno).encode())
        finally:
            os._exit(127)
    os.close(write_fd)
    failure = os.read(read_fd, 16)
    os.close(read_fd)
    return pid, int(failure or 0)


def _admitted(control_fd: int, worker_fd: int) -> bool:
    """Whether the worker lets the command start, once it says so or something else."""

    poller = select.poll()
    poller.register(control_fd, select.POLLIN)
    poller.register(worker_fd, select.POLLIN)
    if any(descriptor == worker_fd for descriptor, _events in poller.poll()):
        return False
    return os.read(control_fd, 2) == _ADMITTED


def _wait(command: int, control_fd: int, wake_fd: int, worker_fd: int) -> int | None:
    """Sleep until the command ends, or until the worker asks for its end or is gone."""

    poller = select.poll()
    poller.register(control_fd, select.POLLIN)
    poller.register(wake_fd, select.POLLIN)
    poller.register(worker_fd, select.POLLIN)
    while True:
        status = tree.reap_exited(worker_pid=command, worker_status=None)
        if status is not None:
            return status
        for descriptor, _events in poller.poll():
            if descriptor != wake_fd or signal.SIGTERM in os.read(wake_fd, 512):
                return None


def main(note: str, control_fd: int, launch_fd: int, notes_fd: int, worker_fd: int) -> int:
    tree.enable_child_subreaper()
    tree.direct_children()
    wake_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)
    signal.set_wakeup_fd(write_fd, warn_on_full_buffer=False)
    # A handler, because the command would inherit an ignored signal.
    for number in (signal.SIGCHLD, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, lambda _number, _frame: None)
    for descriptor in (control_fd, launch_fd, notes_fd, worker_fd):
        os.set_inheritable(descriptor, False)
    count, *parts = os.pread(launch_fd, os.fstat(launch_fd).st_size, 0).split(b"\0")
    argv, variables = parts[: int(count)], parts[int(count) :]
    command = status = None
    failure = 0
    if _admitted(control_fd, worker_fd):
        command, failure = _start(argv, dict(pair.split(b"=", 1) for pair in variables))
    # The ends of its pipes have to be the command's alone.
    null = os.open(os.devnull, os.O_RDWR)
    for descriptor in range(3):
        os.dup2(null, descriptor)
    if command is not None:
        status = _wait(command, control_fd, wake_fd, worker_fd)
    status = tree.settle_owned_children(
        worker_process_group_id=command,
        worker_status=status,
        term_grace_seconds=_NO_GRACE,
        kill_grace_seconds=_KILL_GRACE_SECONDS,
    )
    line = note.encode() + b"\n"
    if os.write(notes_fd, line) != len(line):
        return 1
    os.ftruncate(launch_fd, 0)
    os.pwrite(launch_fd, b"%d\n" % failure, 0)
    if status is None:
        return 1
    if os.WIFSIGNALED(status):
        import resource

        # It ends as the command did, and a dump of its own would land in the workspace.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return tree.propagate_worker_status(status)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], *map(int, sys.argv[2:])))
