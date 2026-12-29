"""Run a reviewed Python script in a sandbox and get its output files back."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import posixpath
import secrets
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from cayu._task_wait import join_tasks
from cayu._validation import copy_json_object
from cayu.runners.base import (
    DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ExecCommand,
    ExecResult,
    Runner,
)
from cayu.workspaces.base import (
    WorkspaceFileReadRequest,
    WorkspaceReadResult,
    _validate_workspace_relative_path,
)
from cayu.workspaces.runner import RunnerWorkspace

if TYPE_CHECKING:
    from cayu.events import Event
    from cayu.tools._runner import InvocationRunnerHandle
    from cayu.tools.base import RunnerHandle

_SCRIPT_DIRECTORY = "script"
_PARAMETERS_FILE = "parameters.json"
# Hashes a file in the sandbox, a megabyte at a time, so it holds no more than that.
_DIGEST = (
    "import hashlib, sys\n"
    "digest = hashlib.sha256()\n"
    "with open(sys.argv[1], 'rb') as file:\n"
    "    for chunk in iter(lambda: file.read(1 << 20), b''):\n"
    "        digest.update(chunk)\n"
    "print(digest.hexdigest())\n"
)
_OUTPUT_DIRECTORY = "output"
# Makes the output directory, then becomes the script's own process.
_LAUNCH = 'mkdir -p -- "$1" && shift && exec "$@"'


@dataclass(frozen=True)
class SandboxScript:
    """A Python script and the modules it shares with others.

    ``source`` runs as ``script.py <parameters file> <output directory>``.
    ``modules`` maps paths to sources that are copied beside it, so the script
    imports them by name: ``{"paging.py": ...}`` is ``import paging``, and
    ``{"aws/__init__.py": ..., "aws/calls.py": ...}`` is a package.
    """

    source: str
    modules: Mapping[str, str] = field(default_factory=dict)
    name: str = "script.py"

    def __post_init__(self) -> None:
        files: dict[str, str] = {}
        for path, source in ((self.name, self.source), *dict(self.modules).items()):
            if type(path) is not str or type(source) is not str:
                raise TypeError("SandboxScript paths and sources must be strings.")
            normalized = _validate_workspace_relative_path(path)
            if normalized in files:
                raise ValueError(f"SandboxScript has more than one file named {normalized}.")
            files[normalized] = source
        name = _validate_workspace_relative_path(self.name)
        if "/" in name:
            raise ValueError("SandboxScript name must be a file name, without a directory.")
        del files[name]
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "modules", MappingProxyType(files))


@dataclass(frozen=True)
class SandboxScriptResult:
    """What one run of a script left.

    ``execution`` is the script's command result, with its exit code, stdout
    and stderr. ``files`` maps each file the script wrote to its output
    directory, by path within it, to its content. A script that failed keeps
    the files it wrote; one that timed out has none, since it may have been
    stopped while writing them.

    ``egress_requests`` are the request events of the egress requests that
    completed while the script ran, or ``None`` when the runner doesn't record
    requests. A request the proxy refused before the broker, such as plain HTTP, has
    no event. A runner can't tell which command sent a request, so one sent by
    another command running at the same time is among them.

    ``redacted_files`` names the files in ``files`` whose bytes secret
    redaction changed when run through a tool's ``ctx.runner``. With a plain
    ``Runner``, nothing is redacted and it is empty.
    """

    execution: ExecResult
    files: Mapping[str, bytes]
    egress_requests: tuple[Event, ...] | None
    redacted_files: tuple[str, ...] = ()


class SandboxScriptOutputError(RuntimeError):
    """A script ran, but its output files could not be returned.

    ``result`` is its run without files, so a caller knows how the script ended
    and what it requested before deciding whether to run it again.
    """

    def __init__(self, message: str, *, result: SandboxScriptResult) -> None:
        self.result = result
        super().__init__(message)


async def run_sandbox_script(
    runner: Runner | RunnerHandle,
    script: SandboxScript,
    *,
    parameters: Mapping[str, Any] | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int | None = None,
    output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    max_files_bytes: int | None = None,
    python_executable: str = "python3",
) -> SandboxScriptResult:
    """Run ``script`` in ``runner``'s sandbox and return its files, exit code and requests.

    ``runner`` may be a plain ``Runner`` or the handle a tool receives as
    ``ctx.runner``. With ``ctx.runner``, every command is recorded and bound to
    the tool call, ``execution`` is redacted, and each decoded output file is
    redacted once with the invocation's secrets after its full transfer and
    digest check; ``redacted_files`` names any file whose bytes changed.

    The script, its modules and ``parameters`` (as a JSON file) go into a new
    directory under the runner's default directory. The script runs there with
    two arguments: the parameters file and an empty output directory. Files it
    writes to that directory come back in full, whatever the runner's output
    limit for one command. The directory is removed afterwards, also when the run
    fails or is cancelled, so runs in one sandbox don't see each other's files.

    A script that exits with an error is a result, not an exception. Once it has
    run, failing to return its files raises ``SandboxScriptOutputError``, which
    carries the rest. ``max_files_bytes`` refuses output files that are larger in
    all, before reading any of them; by default nothing limits them.

    ``parameters`` and the output files stay in the sandbox's file system while
    the script runs, where every process in the sandbox can read them, so give a
    credential to the script through virtual egress and not as a parameter.
    """

    if type(script) is not SandboxScript:
        raise TypeError("script must be a SandboxScript.")
    if max_files_bytes is not None and (type(max_files_bytes) is not int or max_files_bytes < 0):
        raise ValueError("max_files_bytes must be a non-negative integer or None.")
    bridge = None
    if isinstance(runner, Runner):
        workspace_runner: Runner = runner
        exec_runner: Runner | InvocationRunnerHandle = runner
    else:
        from cayu.tools._runner import InvocationRunnerHandle, sandbox_script_runner_bridge

        if not isinstance(runner, InvocationRunnerHandle):
            raise TypeError("runner must be a Runner or a tool's ctx.runner.")
        bridge = sandbox_script_runner_bridge(runner)
        workspace_runner = bridge.workspace_runner
        exec_runner = runner
    parameters_json = json.dumps(
        copy_json_object(dict(parameters or {}), "parameters"), ensure_ascii=False
    )
    run_directory = f".cayu-script-{secrets.token_hex(12)}"
    root = posixpath.join(exec_runner.resolve_cwd(None), run_directory)
    workspace = RunnerWorkspace(
        workspace_runner, workspace_id="sandbox-script", python_executable=python_executable
    )
    files = {
        _PARAMETERS_FILE: parameters_json,
        posixpath.join(_SCRIPT_DIRECTORY, script.name): script.source,
    }
    for path, source in script.modules.items():
        files[posixpath.join(_SCRIPT_DIRECTORY, path)] = source
    output = posixpath.join(root, _OUTPUT_DIRECTORY)
    try:
        for path, content in files.items():
            await workspace.write_bytes(
                posixpath.join(run_directory, path), content.encode("utf-8")
            )
        # Asked only now: a deferred runner exists once it has run something.
        observing = exec_runner.observe_egress_requests()
        with observing or contextlib.nullcontext() as requests:
            execution = await exec_runner.exec(
                ExecCommand.process(
                    "sh",
                    "-c",
                    _LAUNCH,
                    "sh",
                    output,
                    python_executable,
                    posixpath.join(root, _SCRIPT_DIRECTORY, script.name),
                    posixpath.join(root, _PARAMETERS_FILE),
                    output,
                ),
                cwd=root,
                env=env,
                timeout_s=timeout_s,
                output_limit_bytes=output_limit_bytes,
            )
            egress_requests = None if requests is None else tuple(requests)
        result = SandboxScriptResult(
            execution=execution, files=MappingProxyType({}), egress_requests=egress_requests
        )
        if execution.timed_out or execution.cancelled:
            return result
        try:
            # Rooted at this run's directory, so nothing else in the sandbox is walked.
            run = RunnerWorkspace(
                workspace_runner,
                cwd=run_directory,
                workspace_id="sandbox-script-run",
                python_executable=python_executable,
            )

            async def digest(path: str) -> str:
                checked = await workspace_runner.exec(
                    ExecCommand.process(
                        python_executable, "-c", _DIGEST, posixpath.join(root, path)
                    ),
                    cwd=root,
                )
                if checked.exit_code != 0:
                    detail = checked.stderr.strip() or checked.stdout.strip()
                    raise RuntimeError(f"{path} could not be checked: {detail}")
                return checked.stdout.strip()

            outputs = await _read_output(run, max_files_bytes, digest)
            if bridge is not None:
                outputs, redacted_files = bridge.redact_files(outputs)
            else:
                redacted_files = ()
        except Exception as error:
            message = (
                f"The script exited with code {execution.exit_code}, but its output files "
                f"could not be returned: {error}"
            )
            cause: Exception | None = error
            if bridge is not None:
                redacted_message = bridge.redact_text(message)
                if redacted_message != message:
                    cause = None
                message = redacted_message
            raise SandboxScriptOutputError(message, result=result) from cause
        return SandboxScriptResult(
            execution=execution,
            files=MappingProxyType(outputs),
            egress_requests=egress_requests,
            redacted_files=redacted_files,
        )
    finally:
        # Best effort: a sandbox that can't run this is closed or about to be. In a
        # task of its own, so a cancellation that arrives now doesn't stop it.
        cleanup = asyncio.create_task(
            exec_runner.exec(ExecCommand.process("rm", "-rf", "--", root))
        )
        await join_tasks((cleanup,))


async def _read_output(
    run: RunnerWorkspace,
    max_files_bytes: int | None,
    digest: Callable[[str], Awaitable[str]],
) -> dict[str, bytes]:
    """Every regular file in the run's output directory, read in full, by path within it.

    A file read in one page is one read. One read in several pages is checked against
    the file's digest taken after the last page: a process the script left behind may
    still be writing it, and pages of two versions of the same size would otherwise
    make a file that was never there.
    """

    # The listing is bounded by what its answer can hold, not by a count of files.
    listed = await run.list(f"{_OUTPUT_DIRECTORY}/**/*", limit=2**31 - 1)
    if listed.truncated:
        raise RuntimeError(
            f"it wrote {listed.total_count} files, more than one listing returns; "
            "write fewer files or pack them into an archive"
        )
    if not listed.paths:
        return {}
    # Measured in the sandbox first, so files over the caller's limit never reach this
    # process, and one command is never asked for more than a page in all: it holds what
    # it returns in the sandbox's memory, which may be small.
    total, largest = await run._observe_transfer_sizes(listed.paths)
    _require_within(total, max_files_bytes)
    page_bytes = run.default_read_limit_bytes
    first: dict[str, WorkspaceReadResult] = {}
    if total <= page_bytes:
        outcomes = await run.read_files(
            [
                WorkspaceFileReadRequest(path=path, max_bytes=max(1, largest))
                for path in listed.paths
            ]
        )
        for path, outcome in zip(listed.paths, outcomes, strict=True):
            if isinstance(outcome, Exception):
                raise outcome
            if isinstance(outcome, WorkspaceReadResult):
                first[path] = outcome
    files: dict[str, bytes] = {}
    total = 0
    for path in listed.paths:
        name = posixpath.relpath(path, _OUTPUT_DIRECTORY)
        page = first.pop(path, None) or await run.read_bytes(path, max_bytes=page_bytes)
        size = page.total_bytes
        # Again, for a file that a process the script left behind is still writing.
        total += size
        _require_within(total, max_files_bytes)
        content = bytearray(page.content)
        while len(content) < size:
            page = await run.read_bytes(path, offset=len(content), max_bytes=page_bytes)
            if page.total_bytes != size or not page.content:
                raise RuntimeError(f"{name} changed while it was read")
            content += page.content
        if page.offset and hashlib.sha256(content).hexdigest() != await digest(path):
            raise RuntimeError(f"{name} changed while it was read")
        files[name] = bytes(content)
    return files


def _require_within(total: int, max_files_bytes: int | None) -> None:
    if max_files_bytes is not None and total > max_files_bytes:
        raise RuntimeError(f"they hold {total} bytes, more than max_files_bytes={max_files_bytes}")


__all__ = [
    "SandboxScript",
    "SandboxScriptOutputError",
    "SandboxScriptResult",
    "run_sandbox_script",
]
