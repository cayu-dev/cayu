from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import signal
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import BinaryIO, TypeVar

from cayu._task_wait import await_process_launch, run_thread_to_completion
from cayu._validation import require_durable_clean_nonblank, require_durable_text
from cayu.runners._cleanup import _cleanup_artifact
from cayu.runners._diagnostics import SubprocessLaunchRefused, tag_runner_failure_phase
from cayu.runners._process_groups import _group_can_execute, _group_exists
from cayu.runners._redacted_output import RedactedOutputCapture
from cayu.runners._supervised_command import SupervisedCommand, let_it_outlive_its_transport
from cayu.runners.base import ExecResult, attach_cancellation_artifacts
from cayu.vaults import SecretRedactor
from cayu.vaults.redaction import _bounded_redacted_head

# Wall-clock bound for draining captured stdout/stderr after the child has been
# killed. A daemonizing grandchild can inherit the pipe write ends and keep them
# open indefinitely, so the post-kill read tasks would otherwise never see EOF
# and hang forever, defeating the timeout guarantee.
_DRAIN_AFTER_KILL_S = 2.0
_TASKKILL_TIMEOUT_S = 2.0
_TASKKILL_ENV_KEYS = (
    "COMSPEC",
    "PATH",
    "PATHEXT",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERPROFILE",
)

_BinaryIOResultT = TypeVar("_BinaryIOResultT")


class _SubprocessIO:
    """Retain stream failures even when a task propagates cancellation."""

    failed = False

    async def observe(self, operation: Awaitable[None]) -> None:
        try:
            await operation
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError) or error.__cause__ is not None:
                self.failed = True
            raise


class _BinaryOutputCapture:
    """Write a subprocess byte channel directly into a bounded caller sink."""

    def __init__(self, stream: BinaryIO, *, limit: int | None) -> None:
        self.stream = stream
        self.limit = limit
        self.total_bytes = 0
        self.written_bytes = 0
        self.truncated = False

    async def append(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        writable = len(chunk)
        if self.limit is not None:
            writable = min(writable, max(0, self.limit - self.written_bytes))
            self.truncated = self.truncated or writable < len(chunk)
        if writable:
            content = chunk[:writable]
            offset = 0
            while offset < writable:
                pending = content[offset:]
                written = await _run_binary_stream_io(
                    lambda pending=pending: self.stream.write(pending),
                    operation="Binary subprocess stdout write",
                )
                if written is None:
                    written = len(pending)
                if type(written) is not int or written <= 0 or written > len(pending):
                    raise OSError("Binary stdout stream returned an invalid write count.")
                offset += written
            self.written_bytes += writable


def validate_runner_env_name(value: str, field_name: str) -> str:
    """Return one portable environment-variable name without normalizing it."""

    name = require_durable_clean_nonblank(value, field_name)
    if "=" in name:
        raise ValueError(f"`{field_name}` must not contain '='.")
    if "\n" in name or "\r" in name:
        raise ValueError(f"`{field_name}` must not contain line breaks.")
    return name


def validate_runner_env_remove(keys: tuple[str, ...]) -> tuple[str, ...]:
    """Validate and own removal names before runner preparation can suspend."""

    if type(keys) is not tuple:
        raise TypeError("Runner env_remove must be a tuple.")
    return tuple(validate_runner_env_name(key, "Runner env_remove entry") for key in keys)


def runner_env_name_identity(name: str, *, case_sensitive: bool) -> str:
    """Return the backend-specific identity used for environment names."""

    return name if case_sensitive else name.upper()


def remove_runner_env(
    environment: dict[str, str],
    keys: tuple[str, ...],
    *,
    case_sensitive: bool = True,
) -> dict[str, str]:
    """Return an environment without explicitly forbidden variables."""

    removed = {
        runner_env_name_identity(key, case_sensitive=case_sensitive)
        for key in validate_runner_env_remove(keys)
    }
    return {
        key: value
        for key, value in environment.items()
        if runner_env_name_identity(key, case_sensitive=case_sensitive) not in removed
    }


class SubprocessCommand:
    """Validated command shape for internal runner subprocess execution."""

    def __init__(
        self,
        *,
        argv: list[str] | None = None,
        shell: str | None = None,
    ) -> None:
        if (argv is None) == (shell is None):
            raise ValueError("SubprocessCommand requires exactly one of argv or shell.")
        if argv is not None:
            if type(argv) is not list:
                raise TypeError("Subprocess argv must be a list.")
            if not argv:
                raise ValueError("Subprocess argv cannot be empty.")
            for item in argv:
                if type(item) is not str:
                    raise ValueError("Subprocess argv entries must be strings.")
                require_durable_text(item, "Subprocess argv entry")
            if not argv[0].strip():
                raise ValueError("Subprocess argv must start with a program name.")
            self.argv = list(argv)
            self.shell = None
            return
        if type(shell) is not str or not shell.strip():
            raise ValueError("Subprocess shell command must be a non-empty string.")
        require_durable_text(shell, "Subprocess shell command")
        self.argv = None
        self.shell = shell

    @property
    def command_name(self) -> str:
        if self.argv:
            return self.argv[0]
        return "shell"


def _result_of_failed_launch(
    error: Exception,
    command: SubprocessCommand,
    *,
    redactor: SecretRedactor,
    output_limit: int | None,
) -> ExecResult:
    """What a command that isn't there or can't be run gives. Any other failure is raised."""

    if isinstance(error, FileNotFoundError):
        message, exit_code = f"Command not found: {command.command_name}", 127
    elif isinstance(error, PermissionError):
        message, exit_code = f"Command not executable: {command.command_name}", 126
    else:
        if isinstance(error, OSError) and error.errno == errno.E2BIG:
            refusal = SubprocessLaunchRefused(errno.E2BIG, "Local subprocess launch refused")
            tag_runner_failure_phase(refusal, "launch")
            raise refusal from None
        tag_runner_failure_phase(error, "launch")
        raise error
    return _redact_and_bound_exec_result(
        ExecResult(
            stderr=message,
            exit_code=exit_code,
            stdout_bytes=0,
            stderr_bytes=len(message.encode("utf-8")),
        ),
        redactor=redactor,
        output_limit=output_limit,
    )


async def run_subprocess(
    command: SubprocessCommand,
    *,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int | None = None,
    stdin: str | None = None,
    stdin_stream: BinaryIO | None = None,
    stdout_stream: BinaryIO | None = None,
    stdout_limit_bytes: int | None = None,
    output_limit_bytes: int | None = None,
    output_redactor: SecretRedactor | None = None,
    start_new_session: bool | None = None,
    report_cleanup: bool = False,
    supervised: SupervisedCommand | None = None,
) -> ExecResult:
    """Run a subprocess with bounded output, timeout, and cancellation cleanup.

    Only LocalRunner opts into report_cleanup: killing a local adapter helper
    does not establish quiescence of the remote command that helper launched.
    ``supervised`` holds the same command and environment, for a supervisor to run.
    """

    if type(command) is not SubprocessCommand:
        raise TypeError("run_subprocess command must be a SubprocessCommand.")
    owned_command = (
        SubprocessCommand(argv=command.argv)
        if command.argv is not None
        else SubprocessCommand(shell=command.shell)
    )
    del command
    timeout = validate_timeout(timeout_s)
    standard_input = validate_stdin(stdin)
    binary_input = validate_binary_input_stream(stdin_stream)
    binary_output = validate_binary_output_stream(stdout_stream)
    if standard_input is not None and binary_input is not None:
        raise ValueError("Subprocess accepts either text stdin or binary stdin, not both.")
    if binary_output is None and stdout_limit_bytes is not None:
        raise ValueError("Subprocess stdout_limit_bytes requires a binary stdout stream.")
    binary_output_limit = (
        None if stdout_limit_bytes is None else validate_output_limit(stdout_limit_bytes)
    )
    input_bytes = standard_input.encode("utf-8") if standard_input is not None else None
    output_limit = validate_output_limit(output_limit_bytes)
    if output_redactor is not None and not isinstance(output_redactor, SecretRedactor):
        raise TypeError("run_subprocess output_redactor must be a SecretRedactor.")
    redactor = output_redactor or SecretRedactor()
    working_dir = _copy_cwd(cwd)
    environment = copy_runner_env(env, inherit_env=False)
    env = None
    use_new_session = os.name == "posix" if start_new_session is None else start_new_session
    started_command, pass_fds = owned_command, ()
    if supervised is not None:
        environment = dict(supervised.environment)
        started_command = SubprocessCommand(argv=supervised.start())
        pass_fds = supervised.pass_fds

    try:
        if started_command.argv is not None:
            if os.name == "posix":
                spawn = asyncio.create_subprocess_exec(
                    *started_command.argv,
                    cwd=working_dir,
                    env=environment,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=use_new_session,
                    pass_fds=pass_fds,
                )
            else:
                spawn = asyncio.create_subprocess_exec(
                    *started_command.argv,
                    cwd=working_dir,
                    env=environment,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
        else:
            if owned_command.shell is None:
                raise ValueError("Subprocess shell command cannot be None.")
            if os.name == "posix":
                spawn = asyncio.create_subprocess_shell(
                    owned_command.shell,
                    cwd=working_dir,
                    env=environment,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=use_new_session,
                )
            else:
                spawn = asyncio.create_subprocess_shell(
                    owned_command.shell,
                    cwd=working_dir,
                    env=environment,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
        # The spawn coroutine owns the detached environment now. Drop this
        # frame's direct reference before cancellation can cross the await.
        environment = {}
        launch = asyncio.ensure_future(spawn)
        launch_cancellation = await await_process_launch(
            launch, cancelled_timeout_s=_DRAIN_AFTER_KILL_S
        )
        if launch_cancellation is not None:
            failure = launch.exception() if launch.done() else TimeoutError()
            if failure is not None:
                if supervised is not None:
                    supervised.never_ran()
                # A program that isn't there or can't be run was never started, so there
                # is nothing to stop. After any other failure that isn't known.
                if report_cleanup:
                    never_ran = isinstance(failure, (FileNotFoundError, PermissionError))
                    attach_cancellation_artifacts(
                        launch_cancellation, [_local_cleanup_artifact(never_ran)]
                    )
                raise launch_cancellation
        process = launch.result()
        if supervised is not None:
            let_it_outlive_its_transport(process)
            if launch_cancellation is None:
                supervised.admit()
    except Exception as error:
        if supervised is not None:
            supervised.never_ran()
        return _result_of_failed_launch(
            error, owned_command, redactor=redactor, output_limit=output_limit
        )

    stdout = RedactedOutputCapture(redactor=redactor, limit=output_limit)
    binary_stdout = (
        None
        if binary_output is None
        else _BinaryOutputCapture(binary_output, limit=binary_output_limit)
    )
    stderr = RedactedOutputCapture(redactor=redactor, limit=output_limit)
    io_state = _SubprocessIO()
    stdin_task = asyncio.create_task(
        io_state.observe(_write_stdin(process, input_bytes, input_stream=binary_input))
    )
    stdout_task = asyncio.create_task(
        io_state.observe(
            _read_limited(process.stdout, stdout)
            if binary_stdout is None
            else _read_binary_limited(process.stdout, binary_stdout)
        )
    )
    stderr_task = asyncio.create_task(io_state.observe(_read_limited(process.stderr, stderr)))
    wait_task = asyncio.create_task(process.wait())
    cleanup_complete = False
    try:
        if launch_cancellation is not None:
            raise launch_cancellation
        completed, _ = await asyncio.wait(
            (stdin_task, stdout_task, stderr_task, wait_task),
            timeout=timeout,
            return_when=asyncio.FIRST_EXCEPTION,
        )
        io_failure = _completed_subprocess_task_failure(
            (stdin_task, stdout_task, stderr_task, wait_task),
            completed=completed,
        )
        if io_failure is not None:
            tag_runner_failure_phase(
                io_failure,
                "process_wait"
                if wait_task.done()
                and not wait_task.cancelled()
                and wait_task.exception() is io_failure
                else "stream_handling",
            )
            await _cleanup_failed_subprocess_io(
                process,
                process_group=use_new_session if supervised is None else supervised,
                stdin_task=stdin_task,
                stdout_task=stdout_task,
                stderr_task=stderr_task,
                wait_task=wait_task,
                io_failure=io_failure,
            )
            raise io_failure
        timed_out = len(completed) != 4
        if timed_out:
            cleanup_complete = await _kill_timed_out_process(
                process,
                process_group=use_new_session if supervised is None else supervised,
                stdin_task=stdin_task,
                stdout_task=stdout_task,
                stderr_task=stderr_task,
                wait_task=wait_task,
            )
        await _cleanup_io_tasks(stdin_task)
        if timed_out:
            await _bounded_drain(
                process,
                stdout_task,
                stderr_task,
                wait_task,
                supervised=supervised is not None,
                captures=(stdout if binary_stdout is None else binary_stdout, stderr),
            )
        else:
            await asyncio.gather(stdout_task, stderr_task)
            if supervised is not None:
                try:
                    supervised.raise_failure()
                except OSError as error:
                    return _result_of_failed_launch(
                        error, owned_command, redactor=redactor, output_limit=output_limit
                    )
    except asyncio.CancelledError as cancellation:
        cleanup_complete = await _cleanup_cancelled_process(
            process,
            process_group=use_new_session if supervised is None else supervised,
            stdin_task=stdin_task,
            stdout_task=stdout_task,
            stderr_task=stderr_task,
            wait_task=wait_task,
        )
        if report_cleanup:
            attach_cancellation_artifacts(
                cancellation,
                [
                    _local_cleanup_artifact(
                        cleanup_complete and not io_state.failed and cancellation.__cause__ is None
                    )
                ],
            )
        raise
    except BaseException as error:
        cancellation = await _cleanup_io_tasks_resisting_cancellation(
            stdin_task, stdout_task, stderr_task, wait_task
        )
        if cancellation is not None:
            raise cancellation from error
        raise

    cleanup_complete = (
        cleanup_complete
        and not io_state.failed
        and _subprocess_io_settled(process, stdin_task, stdout_task, stderr_task, wait_task)
    )
    return ExecResult(
        stdout="" if binary_stdout is not None else stdout.text(),
        stderr=stderr.text(),
        exit_code=process.returncode
        if process.returncode is not None
        else (-1 if timed_out else 0),
        timed_out=timed_out,
        artifacts=[_local_cleanup_artifact(cleanup_complete)]
        if timed_out and report_cleanup
        else [],
        stdout_truncated=(
            binary_stdout.truncated if binary_stdout is not None else stdout.truncated
        ),
        stderr_truncated=stderr.truncated,
        stdout_bytes=(
            binary_stdout.total_bytes if binary_stdout is not None else stdout.total_bytes
        ),
        stderr_bytes=stderr.total_bytes,
    )


def merge_runner_env_overrides(
    base_env: dict[str, str],
    overrides: dict[str, str],
    *,
    case_sensitive: bool,
) -> dict[str, str]:
    """Apply explicit values using the backend's environment-name identity."""

    override_names = {
        runner_env_name_identity(name, case_sensitive=case_sensitive) for name in overrides
    }
    merged = {
        name: value
        for name, value in base_env.items()
        if runner_env_name_identity(name, case_sensitive=case_sensitive) not in override_names
    }
    merged.update(overrides)
    return merged


def copy_runner_env(
    env: dict[str, str] | None,
    *,
    inherit_env: bool,
    case_sensitive: bool = True,
) -> dict[str, str]:
    """Validate and copy a command environment.

    With ``inherit_env=False`` (what sandbox runners use) the host process
    environment is never included; only the explicit ``env`` entries are.
    """

    if env is not None and type(env) is not dict:
        raise TypeError("Runner env must be a dictionary.")
    base_env = (
        _copy_runner_env_entries(os.environ.copy(), case_sensitive=case_sensitive)
        if inherit_env
        else {}
    )
    if env is None:
        return base_env
    copied = _copy_runner_env_entries(env, case_sensitive=case_sensitive)
    return merge_runner_env_overrides(
        base_env,
        copied,
        case_sensitive=case_sensitive,
    )


def _copy_runner_env_entries(
    env: dict[str, str],
    *,
    case_sensitive: bool,
) -> dict[str, str]:
    """Validate and own one environment source under backend name identity."""

    copied: dict[str, str] = {}
    identities: set[str] = set()
    for key, value in env.items():
        key = validate_runner_env_name(key, "Runner env key")
        if type(value) is not str:
            raise ValueError("Runner env values must be strings.")
        value = require_durable_text(value, "Runner env value")
        identity = runner_env_name_identity(key, case_sensitive=case_sensitive)
        if identity in identities:
            raise ValueError("Runner env contains duplicate environment variable names.")
        identities.add(identity)
        copied[key] = value
    return copied


def validate_timeout(timeout_s: int | None) -> int | None:
    """Accept ``None`` or a positive ``int`` command timeout in seconds."""

    if timeout_s is None:
        return None
    if type(timeout_s) is not int:
        raise TypeError("Runner timeout_s must be an integer.")
    if timeout_s <= 0:
        raise ValueError("Runner timeout_s must be greater than zero.")
    return timeout_s


def validate_stdin(stdin: str | None) -> str | None:
    """Accept ``None`` or text without Unicode surrogates (NUL is allowed)."""

    if stdin is None:
        return None
    if type(stdin) is not str:
        raise TypeError("Runner stdin must be a string.")
    try:
        stdin.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("Runner stdin must not contain Unicode surrogate code points.") from None
    return stdin


def validate_binary_input_stream(stream: BinaryIO | None) -> BinaryIO | None:
    if stream is None:
        return None
    if isinstance(stream, (str, bytes, bytearray, memoryview, os.PathLike)) or not callable(
        getattr(stream, "read", None)
    ):
        raise TypeError("Subprocess binary stdin must be a readable binary stream or None.")
    return stream


def validate_binary_output_stream(stream: BinaryIO | None) -> BinaryIO | None:
    if stream is None:
        return None
    if isinstance(stream, (str, bytes, bytearray, memoryview, os.PathLike)) or not callable(
        getattr(stream, "write", None)
    ):
        raise TypeError("Subprocess binary stdout must be a writable binary stream or None.")
    return stream


def validate_output_limit(output_limit_bytes: int | None) -> int | None:
    """Accept ``None`` or a positive ``int`` per-stream capture limit in bytes."""

    if output_limit_bytes is None:
        return None
    if type(output_limit_bytes) is not int:
        raise TypeError("Runner output_limit_bytes must be an integer.")
    if output_limit_bytes <= 0:
        raise ValueError("Runner output_limit_bytes must be greater than zero.")
    return output_limit_bytes


def _completed_subprocess_task_failure(
    tasks: tuple[asyncio.Task, ...],
    *,
    completed: set[asyncio.Task],
) -> BaseException | None:
    """Return the first task failure in stable channel order."""

    for task in tasks:
        if task not in completed:
            continue
        if task.cancelled():
            return RuntimeError("Subprocess I/O task was cancelled unexpectedly.")
        failure = task.exception()
        if failure is not None:
            return failure
    return None


def _redact_and_bound_exec_result(
    result: ExecResult,
    *,
    redactor: SecretRedactor,
    output_limit: int | None,
) -> ExecResult:
    stdout, stdout_redaction_truncated = _redact_and_bound_output(
        result.stdout,
        redactor=redactor,
        output_limit=output_limit,
    )
    stderr, stderr_redaction_truncated = _redact_and_bound_output(
        result.stderr,
        redactor=redactor,
        output_limit=output_limit,
    )
    return result.model_copy(
        update={
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": result.stdout_truncated
            or stdout_redaction_truncated
            or (
                output_limit is not None
                and result.stdout_bytes is not None
                and result.stdout_bytes > output_limit
            ),
            "stderr_truncated": result.stderr_truncated
            or stderr_redaction_truncated
            or (
                output_limit is not None
                and result.stderr_bytes is not None
                and result.stderr_bytes > output_limit
            ),
        }
    )


def _redact_and_bound_output(
    value: str,
    *,
    redactor: SecretRedactor,
    output_limit: int | None,
) -> tuple[str, bool]:
    redacted = redactor.redact_text(value)
    if output_limit is None:
        return redacted, False
    encoded = redacted.encode("utf-8", "replace")
    if len(encoded) <= output_limit:
        return redacted, False

    return (
        _bounded_redacted_head(encoded, max_bytes=output_limit).decode(
            "utf-8",
            "ignore",
        ),
        True,
    )


def _copy_cwd(cwd: Path | str | None) -> str | None:
    if cwd is None:
        return None
    if isinstance(cwd, Path):
        return str(cwd)
    if type(cwd) is str:
        return cwd
    raise TypeError("Subprocess cwd must be a string, Path, or None.")


async def _kill_process(
    process: asyncio.subprocess.Process,
    *,
    process_group: bool | SupervisedCommand,
) -> bool:
    if isinstance(process_group, SupervisedCommand):
        process_group.stop()
        return True
    if os.name == "posix" and process_group:
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return True
        except ProcessLookupError:
            return True
    if os.name == "nt" and await _taskkill_tree(process.pid):
        return False
    process.kill()
    return False


async def _kill_timed_out_process(
    process: asyncio.subprocess.Process,
    *,
    process_group: bool | SupervisedCommand,
    stdin_task: asyncio.Task[None],
    stdout_task: asyncio.Task[None],
    stderr_task: asyncio.Task[None],
    wait_task: asyncio.Task[int],
) -> bool:
    """Kill a timed-out process without letting cancellation strand its I/O tasks."""
    termination_task = asyncio.create_task(
        _kill_process_and_wait(process, process_group=process_group, wait_task=wait_task)
    )
    try:
        cancellation = await _await_task_resisting_cancellation(termination_task)
    except Exception as termination_error:
        cancellation = await _cleanup_io_tasks_resisting_cancellation(
            stdin_task, stdout_task, stderr_task, wait_task
        )
        if cancellation is not None:
            cancellation.add_note(
                "Process termination failed before cancellation interrupted I/O cleanup: "
                f"{type(termination_error).__name__}: {termination_error}"
            )
            raise cancellation from termination_error
        raise
    if cancellation is not None:
        await _cleanup_io_tasks_resisting_cancellation(
            stdin_task, stdout_task, stderr_task, wait_task
        )
        raise cancellation
    return termination_task.result()


async def _cleanup_cancelled_process(
    process: asyncio.subprocess.Process,
    *,
    process_group: bool | SupervisedCommand,
    stdin_task: asyncio.Task[None],
    stdout_task: asyncio.Task[None],
    stderr_task: asyncio.Task[None],
    wait_task: asyncio.Task[int],
) -> bool:
    """Finish bounded process teardown while preserving the caller's cancellation."""
    termination_task = asyncio.create_task(
        _kill_process_and_wait(process, process_group=process_group, wait_task=wait_task)
    )
    complete = False
    try:
        await _await_task_resisting_cancellation(termination_task)
        complete = termination_task.result()
    except Exception:
        # Cancellation stays authoritative even if the preferred tree cleanup
        # fails unexpectedly. Make one final best-effort direct-child kill.
        if isinstance(process_group, SupervisedCommand):
            process_group.stop()
        else:
            with contextlib.suppress(OSError):
                process.kill()
    finally:
        try:
            io_cancellation = await _cleanup_io_tasks_resisting_cancellation(
                stdin_task, stdout_task, stderr_task, wait_task
            )
            if io_cancellation is not None and io_cancellation.__cause__ is not None:
                complete = False
        except Exception:
            complete = False
        finally:
            # A cancelled reader may stop after its last data chunk but before
            # consuming EOF. Close remaining pipe transports while the event
            # loop is alive; closure alone does not prove child termination.
            detached = _detach_process(
                process, supervised=isinstance(process_group, SupervisedCommand)
            )
    return (
        complete
        and detached
        and _subprocess_io_settled(process, stdin_task, stdout_task, stderr_task, wait_task)
    )


def _subprocess_io_settled(process: asyncio.subprocess.Process, *tasks: asyncio.Task) -> bool:
    # A wait created after the leader exits can finish before inherited pipes
    # close. Require consumed EOF too; cancelling readers is not proof of EOF.
    return all(
        stream is None or stream.at_eof() for stream in (process.stdout, process.stderr)
    ) and all(task.done() and (task.cancelled() or task.exception() is None) for task in tasks)


async def _cleanup_failed_subprocess_io(
    process: asyncio.subprocess.Process,
    *,
    process_group: bool | SupervisedCommand,
    stdin_task: asyncio.Task[None],
    stdout_task: asyncio.Task[None],
    stderr_task: asyncio.Task[None],
    wait_task: asyncio.Task[int],
    io_failure: BaseException,
) -> None:
    """Settle a child after a caller-owned stream fails, preserving cancellation."""

    cleanup_task = asyncio.create_task(
        _cleanup_cancelled_process(
            process,
            process_group=process_group,
            stdin_task=stdin_task,
            stdout_task=stdout_task,
            stderr_task=stderr_task,
            wait_task=wait_task,
        )
    )
    cancellation = await _await_task_resisting_cancellation(cleanup_task)
    if cancellation is not None:
        raise cancellation from io_failure


async def _kill_process_and_wait(
    process: asyncio.subprocess.Process,
    *,
    process_group: bool | SupervisedCommand,
    wait_task: asyncio.Task[int],
) -> bool:
    tree_killed = await _kill_process(process, process_group=process_group)
    started = asyncio.get_running_loop().time()
    # Bounded (see _await_process_exit): a pending process.wait() can wait for
    # captured pipe EOF, so a pipe-holding descendant must not hang this.
    await _await_process_exit(wait_task)
    if not tree_killed or not wait_task.done() or wait_task.cancelled():
        return False
    wait_task.result()
    if process.returncode is None:
        return False
    if isinstance(process_group, SupervisedCommand):
        return process_group.stopped()
    # Killing the leader alone is insufficient. Require the owned POSIX group
    # to be gone and the wait to have completed. I/O EOF is checked separately.
    return await _await_group_stopped(process.pid, started=started)


async def _await_group_stopped(group: int, *, started: float) -> bool:
    """Wait for a killed group to stop, in what is left of the cleanup's time.

    SIGKILL returns before its targets are gone. A descendant closes its pipes
    first, then finishes exiting, then stays a zombie until its new parent
    reaps it, and the group answers signal 0 all that time. So the leader's
    exit and pipe EOF can both come before the group is empty.

    ``started`` is when the kill returned. The wait for the leader and this
    one share ``_DRAIN_AFTER_KILL_S`` from there.
    """
    loop = asyncio.get_running_loop()
    deadline = started + _DRAIN_AFTER_KILL_S
    paused = False
    try:
        while _group_exists(group):
            remaining = deadline - loop.time()
            # A zombie nobody reaps must not use up the time, but finding it
            # walks the whole process table. Do that only after one pause or
            # when the time is over, off the event loop.
            if (paused or remaining <= 0) and not await asyncio.to_thread(
                _group_can_execute, group
            ):
                return True
            if remaining <= 0:
                return False
            # Pause as long as the wait so far. The first pause is then the
            # time the leader took to exit on this machine, and a group that
            # stays costs a few checks, not a steady poll.
            now = loop.time()
            await asyncio.sleep(max(0.0, min(now - started, deadline - now)))
            paused = True
    except OSError:
        return False
    return True


def _local_cleanup_artifact(complete: bool) -> dict:
    return _cleanup_artifact(
        adapter="local",
        action="kill_command",
        status="completed" if complete else "failed",
        timeout_s=_DRAIN_AFTER_KILL_S,
    )


async def _await_task_resisting_cancellation(
    task: asyncio.Task[_BinaryIOResultT],
) -> asyncio.CancelledError | None:
    """Let a bounded cleanup task finish, remembering repeated caller cancellation."""
    cancellation: asyncio.CancelledError | None = None
    task_exception: BaseException | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if task.cancelled():
                raise
            if cancellation is None:
                cancellation = exc
        except Exception as exc:
            task_exception = exc
            break
    if task_exception is None:
        task_exception = task.exception()
    if task_exception is not None:
        if cancellation is None:
            raise task_exception
        cancellation.add_note(
            "Cleanup task failed while cancellation was pending: "
            f"{type(task_exception).__name__}: {task_exception}"
        )
        cancellation.__cause__ = task_exception
    return cancellation


async def _run_binary_stream_io(
    operation_factory: Callable[[], _BinaryIOResultT],
    *,
    operation: str,
) -> _BinaryIOResultT:
    """Run caller-owned blocking stream I/O without blocking the event loop.

    A Python thread cannot be force-stopped safely. If the surrounding I/O task
    is cancelled, retain ownership and wait until the exact delegated call has
    settled before propagating cancellation, so a staging lease cannot be
    released while the thread can still access its stream.
    """

    io_task = asyncio.create_task(run_thread_to_completion(operation_factory))
    cancellation = await _await_task_resisting_cancellation(io_task)
    try:
        result = io_task.result()
    except BaseException as io_error:
        if cancellation is not None:
            cancellation.add_note(
                f"{operation} failed while caller cancellation was pending: "
                f"{type(io_error).__name__}: {io_error}"
            )
            raise cancellation from io_error
        raise
    if cancellation is not None:
        raise cancellation
    return result


async def _cleanup_io_tasks_resisting_cancellation(
    *tasks: asyncio.Task,
) -> asyncio.CancelledError | None:
    cleanup_task = asyncio.create_task(_cleanup_io_tasks(*tasks))
    return await _await_task_resisting_cancellation(cleanup_task)


async def _taskkill_tree(pid: int) -> bool:
    """Kill a Windows process together with its child tree via ``taskkill /T``.

    ``Process.kill`` maps to ``TerminateProcess``, which only reaps the direct
    child, so a spawned grandchild could keep the captured pipes open. Returns
    True when the tree kill was issued successfully.
    """
    try:
        completed = await asyncio.wait_for(
            asyncio.to_thread(
                subprocess.run,
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                check=False,
                env={name: os.environ[name] for name in _TASKKILL_ENV_KEYS if name in os.environ},
                timeout=_TASKKILL_TIMEOUT_S,
            ),
            timeout=_TASKKILL_TIMEOUT_S,
        )
    except (TimeoutError, OSError, ValueError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


async def _bounded_drain(
    process: asyncio.subprocess.Process,
    stdout_task: asyncio.Task[None],
    stderr_task: asyncio.Task[None],
    wait_task: asyncio.Task[int],
    *,
    supervised: bool,
    captures: tuple[RedactedOutputCapture | _BinaryOutputCapture, ...],
) -> None:
    """Await the post-kill exit + read tasks under a wall-clock bound.

    Shielded so the read tasks keep accumulating into their captures until the
    deadline; on timeout the captures are marked truncated and every task is
    cancelled so a pipe-holding grandchild cannot block the caller forever.
    """
    try:
        await asyncio.wait_for(
            asyncio.gather(
                asyncio.shield(stdout_task),
                asyncio.shield(stderr_task),
                asyncio.shield(wait_task),
            ),
            timeout=_DRAIN_AFTER_KILL_S,
        )
    except TimeoutError:
        for capture in captures:
            capture.truncated = True
        await _cleanup_io_tasks(stdout_task, stderr_task, wait_task)
        _detach_process(process, supervised=supervised)
    except asyncio.CancelledError:
        await _cleanup_io_tasks(stdout_task, stderr_task, wait_task)
        _detach_process(process, supervised=supervised)
        raise


def _detach_process(process: asyncio.subprocess.Process, *, supervised: bool) -> bool:
    """Close the subprocess transport after abandoning a pipe-holding child.

    The direct child is already killed; closing the transport releases our pipe
    ends while the loop is still running, avoiding an "event loop is closed"
    teardown warning if a leaked descendant keeps the write ends open.

    A supervisor may still be ending its command, and its transport stays to await its exit.
    Only the pipes are closed.
    """
    transport = getattr(process, "_transport", None)
    if transport is None:
        return False
    try:
        if supervised:
            for descriptor in range(3):
                if (pipe := transport.get_pipe_transport(descriptor)) is not None:
                    pipe.close()
            return True
        transport.close()
    except Exception:
        return False
    return True


async def _await_process_exit(wait_task: asyncio.Task[int]) -> None:
    """Wait for the killed process to exit, capped by the wall-clock bound.

    asyncio resolves ``process.wait()`` only once every captured pipe reaches
    EOF, so a daemonizing descendant that inherited the write ends would keep it
    pending forever. The bound lets us abandon that wait (leaving ``wait_task``
    to be cancelled by the caller) instead of hanging.
    """
    try:
        await asyncio.wait_for(asyncio.shield(wait_task), timeout=_DRAIN_AFTER_KILL_S)
    except TimeoutError:
        return
    except asyncio.CancelledError:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(wait_task), timeout=_DRAIN_AFTER_KILL_S)
        raise


async def _cleanup_io_tasks(*tasks: asyncio.Task) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _write_stdin(
    process: asyncio.subprocess.Process,
    input_bytes: bytes | None,
    *,
    input_stream: BinaryIO | None = None,
) -> None:
    if process.stdin is None:
        return
    try:
        if input_bytes is not None:
            process.stdin.write(input_bytes)
            await process.stdin.drain()
        elif input_stream is not None:
            while True:
                chunk = await _run_binary_stream_io(
                    lambda: input_stream.read(1 << 16),
                    operation="Binary subprocess stdin read",
                )
                if type(chunk) is not bytes:
                    raise TypeError("Subprocess binary stdin stream must return bytes.")
                if not chunk:
                    break
                process.stdin.write(chunk)
                await process.stdin.drain()
        process.stdin.close()
        await process.stdin.wait_closed()
    except (BrokenPipeError, ConnectionResetError):
        return


async def _read_limited(
    stream: asyncio.StreamReader | None,
    out: RedactedOutputCapture,
) -> None:
    if stream is None:
        out.finish_complete()
        return
    try:
        while True:
            chunk = await stream.read(8192)
            if not chunk:
                out.finish_complete()
                return
            out.append(chunk)
    except BaseException:
        out.abort()
        raise


async def _read_binary_limited(
    stream: asyncio.StreamReader | None,
    out: _BinaryOutputCapture,
) -> None:
    if stream is None:
        return
    while True:
        chunk = await stream.read(1 << 16)
        if not chunk:
            return
        await out.append(chunk)
