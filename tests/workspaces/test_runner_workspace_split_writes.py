"""Writing files through runners that bound a command's stdin."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cayu.environments.deferred import DeferredRunner
from cayu.runners import ExecCommand, ExecResult, LaunchedRunner, LocalRunner
from cayu.sandbox_broker import BrokeredSandboxRunner
from cayu.sandbox_broker.client import MAX_COMMAND_STDIN_BYTES
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.workspaces import RunnerWorkspace
from cayu.workspaces import _guest_guard as guest_guard
from cayu.workspaces import runner as runner_workspace_module

_PROGRAM_BYTES = len(runner_workspace_module._RUNNER_WORKSPACE_PROGRAM.encode())
# The split-write program is a little larger; this leaves about 3 KB for each part.
_BOUND = 4096 + len(
    runner_workspace_module._split_write_program(
        runner_workspace_module._RUNNER_WORKSPACE_PROGRAM
    ).encode()
)


class _BoundedRunner(LocalRunner):
    """A local runner that refuses stdin over a bound before running anything."""

    def __init__(self, root: Path, *, bound: int = _BOUND) -> None:
        super().__init__(root, inherit_env=False)
        self.max_exec_stdin_bytes = bound
        self.operations: list[str] = []
        self.stdin_sizes: list[int] = []
        self.before: dict[int, Any] = {}

    async def exec(
        self, command: ExecCommand, *, stdin: str | None = None, **kwargs: Any
    ) -> ExecResult:
        size = len((stdin or "").encode())
        bound = self.max_exec_stdin_bytes
        if bound is not None and size > bound:
            raise ValueError(f"stdin exceeds {bound} bytes")
        argv = command.argv or []
        self.operations.append(argv[3])
        self.stdin_sizes.append(size)
        hook = self.before.pop(len(self.operations), None)
        if hook is not None:
            await hook()
        return await super().exec(command, stdin=stdin, **kwargs)


@pytest.fixture
def guest_tmp(tmp_path: Path) -> Path:
    """The guest's temporary directory, watched for parts left behind."""

    directory = tmp_path / "guest-tmp"
    directory.mkdir()
    wrapper = tmp_path / "guest-python"
    wrapper.write_text(f'#!/bin/sh\nTMPDIR="{directory}" exec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    return directory


def _deferred(live: Any, root: Path) -> DeferredRunner:
    """A runner that becomes ``live`` on its first command, and knows no bound before."""

    class State:
        materialized_runner: Any = None

        async def materialize(self, reason: str) -> Any:
            del reason
            self.materialized_runner = live
            return live

    return DeferredRunner(
        State(),  # type: ignore[arg-type]
        default_cwd=str(root),
        configured_candidate=None,
        environment_authority=None,
        isolation="unknown",
    )


def _workspace(runner: Any, guest_tmp: Path) -> RunnerWorkspace:
    return RunnerWorkspace(
        runner,
        workspace_id="bounded",
        python_executable=str(guest_tmp.parent / "guest-python"),
    )


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    return root


def _left_behind(root: Path, guest_tmp: Path) -> list[str]:
    return sorted(
        path.name
        for directory in (root, guest_tmp)
        for path in directory.rglob("*")
        if "cayu-workspace-write" in path.name
    )


_CONTENT = os.urandom(20_000)


def _instrument(monkeypatch: pytest.MonkeyPatch, marker: str, code: str) -> None:
    source = runner_workspace_module._SPLIT_WRITE_SOURCE
    assert source.count(marker) == 1
    monkeypatch.setattr(
        runner_workspace_module, "_SPLIT_WRITE_SOURCE", source.replace(marker, code)
    )


def test_a_file_over_the_stdin_bound_goes_in_parts_that_fill_it(
    tmp_path: Path, guest_tmp: Path
) -> None:
    root = _root(tmp_path)
    runner = _BoundedRunner(root)
    asyncio.run(_workspace(runner, guest_tmp).write_bytes("data/é/parameters.bin", _CONTENT))

    assert (root / "data/é/parameters.bin").read_bytes() == _CONTENT
    assert set(runner.operations) == {"write_part"}
    # Each part but the last takes what the bound leaves it, to base64's four bytes.
    for size in runner.stdin_sizes[:-1]:
        assert _BOUND - 100 < size <= _BOUND
    assert runner.stdin_sizes[-1] <= _BOUND
    assert _left_behind(root, guest_tmp) == []


@pytest.mark.parametrize("over", [0, 1])
def test_one_command_is_used_up_to_the_bound_exactly(
    tmp_path: Path, guest_tmp: Path, over: int
) -> None:
    root = _root(tmp_path)
    request = len(json.dumps({"path": "a.bin", "content_base64": ""}))
    content = b"x" * 30_000
    runner = _BoundedRunner(root, bound=_PROGRAM_BYTES + request + 40_000 - over)
    asyncio.run(_workspace(runner, guest_tmp).write_bytes("a.bin", content))

    assert (root / "a.bin").read_bytes() == content
    assert runner.operations == (["write_part", "write_part"] if over else ["write"])


def test_readers_see_the_old_file_until_the_last_part(tmp_path: Path, guest_tmp: Path) -> None:
    root = _root(tmp_path)
    target = root / "a.bin"
    target.write_bytes(b"original")
    target.chmod(0o640)
    runner = _BoundedRunner(root)
    seen: list[tuple[bytes, list[str]]] = []

    async def look() -> None:
        seen.append((target.read_bytes(), sorted(path.name for path in root.iterdir())))

    runner.before = {2: look, 3: look}
    asyncio.run(_workspace(runner, guest_tmp).write_bytes("a.bin", _CONTENT))

    assert seen == [(b"original", ["a.bin"])] * 2
    assert target.read_bytes() == _CONTENT
    assert target.stat().st_mode & 0o777 == 0o640


@pytest.mark.parametrize("stop", ["fails", "cancelled"])
def test_a_write_that_stops_halfway_changes_nothing_and_cleans_up(
    tmp_path: Path, guest_tmp: Path, stop: str
) -> None:
    root = _root(tmp_path)
    (root / "a.bin").write_bytes(b"original")
    runner = _BoundedRunner(root)

    async def run() -> None:
        reached = asyncio.Event()

        async def hold() -> None:
            assert _left_behind(root, guest_tmp) != []
            if stop == "fails":
                raise ConnectionError("the sandbox went away")
            reached.set()
            await asyncio.Event().wait()

        runner.before = {3: hold}
        write = asyncio.create_task(_workspace(runner, guest_tmp).write_bytes("a.bin", _CONTENT))
        if stop == "cancelled":
            await reached.wait()
            write.cancel()
        with pytest.raises(ConnectionError if stop == "fails" else asyncio.CancelledError):
            await write

    asyncio.run(run())
    assert runner.operations == ["write_part"] * 3 + ["discard_write"]
    assert (root / "a.bin").read_bytes() == b"original"
    assert _left_behind(root, guest_tmp) == []


def test_a_guest_killed_while_publishing_leaves_the_old_file(
    tmp_path: Path, guest_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    (root / "a.bin").write_bytes(b"original")
    # SIGKILL runs no cleanup in the guest, as when the sandbox kills the command.
    _instrument(
        monkeypatch,
        "                # CAYU_TEST_BEFORE_WRITE_PUBLISH",
        "                os.kill(os.getpid(), 9)",
    )
    runner = _BoundedRunner(root, bound=_BOUND)

    with pytest.raises(RuntimeError):
        asyncio.run(_workspace(runner, guest_tmp).write_bytes("a.bin", _CONTENT))

    assert (root / "a.bin").read_bytes() == b"original"
    assert _left_behind(root, guest_tmp) == []


@pytest.mark.parametrize("failed_part", [1, 2])
def test_a_part_that_cannot_be_stored_cleans_up_without_the_host(
    tmp_path: Path, guest_tmp: Path, monkeypatch: pytest.MonkeyPatch, failed_part: int
) -> None:
    root = _root(tmp_path)
    (root / "a.bin").write_bytes(b"original")
    offset = "== 0" if failed_part == 1 else "> 0"
    _instrument(
        monkeypatch,
        "        # CAYU_TEST_AFTER_WRITE_PART",
        f"        if offset {offset}: raise OSError(errno.ENOSPC, 'No space left on device')",
    )
    runner = _BoundedRunner(root)

    async def lost() -> None:
        raise ConnectionError("the sandbox takes no more commands")

    # The command after the failed part is the host's cleanup, which fails here.
    runner.before = {failed_part + 1: lost}
    with pytest.raises(RuntimeError, match="No space left"):
        asyncio.run(_workspace(runner, guest_tmp).write_bytes("a.bin", _CONTENT))
    assert (root / "a.bin").read_bytes() == b"original"
    assert _left_behind(root, guest_tmp) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root can use every directory")
@pytest.mark.parametrize("mode", [0o000, 0o500])
def test_a_temporary_directory_the_guest_cannot_use_is_passed_over(
    tmp_path: Path, guest_tmp: Path, mode: int
) -> None:
    root = _root(tmp_path)
    unusable = tmp_path / "unusable"
    unusable.mkdir(mode=mode)
    wrapper = tmp_path / "guest-python"
    wrapper.write_text(
        f'#!/bin/sh\nTMPDIR="{unusable}" TEMP="{guest_tmp}" exec "{sys.executable}" "$@"\n'
    )
    runner = _BoundedRunner(root)
    staged: list[list[str]] = []

    async def look() -> None:
        staged.append(_left_behind(root, guest_tmp))

    runner.before = {2: look}
    try:
        asyncio.run(_workspace(runner, guest_tmp).write_bytes("a.bin", _CONTENT))
    finally:
        unusable.chmod(0o700)
    assert (root / "a.bin").read_bytes() == _CONTENT
    assert len(staged[0]) == 1 and _left_behind(root, guest_tmp) == []


def test_a_second_cancellation_does_not_stop_the_cleanup(tmp_path: Path, guest_tmp: Path) -> None:
    root = _root(tmp_path)
    runner = _BoundedRunner(root)

    async def run() -> None:
        writing, cleaning, resume = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def hold() -> None:
            writing.set()
            await asyncio.Event().wait()

        async def clean() -> None:
            cleaning.set()
            await resume.wait()

        runner.before = {2: hold, 3: clean}
        write = asyncio.create_task(_workspace(runner, guest_tmp).write_bytes("a.bin", _CONTENT))
        await writing.wait()
        write.cancel()
        await cleaning.wait()
        write.cancel()
        await asyncio.sleep(0)
        assert not write.done()
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await write

    asyncio.run(run())
    assert runner.operations[-1] == "discard_write"
    assert _left_behind(root, guest_tmp) == []
    assert not (root / "a.bin").exists()


def test_a_private_file_stays_private_while_it_is_replaced(
    tmp_path: Path, guest_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    target = root / "a.bin"
    target.write_bytes(b"original")
    target.chmod(0o600)
    # A reader who opened the copy before its permissions were narrowed would keep it.
    _instrument(
        monkeypatch,
        "                digest = hashlib.sha256()",
        "                digest = hashlib.sha256()\n"
        "                if os.fstat(temp_fd).st_mode & 0o077: raise OSError('exposed')",
    )
    asyncio.run(_workspace(_BoundedRunner(root), guest_tmp).write_bytes("a.bin", _CONTENT))
    assert target.read_bytes() == _CONTENT
    assert target.stat().st_mode & 0o777 == 0o600


def test_only_split_writes_carry_their_program(tmp_path: Path, guest_tmp: Path) -> None:
    root = _root(tmp_path)
    runner = _BoundedRunner(root)
    workspace = _workspace(runner, guest_tmp)

    async def run() -> None:
        await workspace.list()
        await workspace.write_bytes("small", b"x")

    asyncio.run(run())
    assert runner.stdin_sizes[0] == _PROGRAM_BYTES
    assert "write_part" not in runner_workspace_module._RUNNER_WORKSPACE_PROGRAM


def test_two_writers_of_one_file_leave_one_of_their_contents(
    tmp_path: Path, guest_tmp: Path
) -> None:
    root = _root(tmp_path)
    contents = [bytes([value]) * 20_000 for value in (1, 2, 3)]

    async def run() -> None:
        workspace = _workspace(_BoundedRunner(root), guest_tmp)
        await asyncio.gather(*(workspace.write_bytes("a.bin", content) for content in contents))

    asyncio.run(run())
    assert (root / "a.bin").read_bytes() in contents
    assert _left_behind(root, guest_tmp) == []


def test_parts_changed_in_the_guest_are_refused(tmp_path: Path, guest_tmp: Path) -> None:
    root = _root(tmp_path)
    runner = _BoundedRunner(root)

    async def tamper() -> None:
        [staged] = guest_tmp.glob("cayu-workspace-write-*")
        staged.write_bytes(b"\0" * staged.stat().st_size)

    runner.before = {3: tamper}
    with pytest.raises(RuntimeError, match="changed in the guest"):
        asyncio.run(_workspace(runner, guest_tmp).write_bytes("a.bin", _CONTENT))
    assert not (root / "a.bin").exists()
    assert _left_behind(root, guest_tmp) == []


def test_lost_parts_are_refused(tmp_path: Path, guest_tmp: Path) -> None:
    root = _root(tmp_path)
    runner = _BoundedRunner(root)

    async def lose() -> None:
        [staged] = guest_tmp.glob("cayu-workspace-write-*")
        staged.unlink()

    runner.before = {2: lose}
    with pytest.raises(RuntimeError, match="earlier parts of a workspace write are gone"):
        asyncio.run(_workspace(runner, guest_tmp).write_bytes("a.bin", _CONTENT))
    assert not (root / "a.bin").exists()


@pytest.mark.parametrize("hazard", ["symlink", "directory", "hard_link"])
def test_a_split_write_refuses_the_targets_a_direct_one_does(
    tmp_path: Path, guest_tmp: Path, hazard: str
) -> None:
    root = _root(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    if hazard == "symlink":
        (root / "a.bin").symlink_to(outside)
    elif hazard == "directory":
        (root / "a.bin").mkdir()
    else:
        os.link(outside, root / "a.bin")

    for content in (b"small", _CONTENT):
        with pytest.raises((ValueError, IsADirectoryError)):
            asyncio.run(_workspace(_BoundedRunner(root), guest_tmp).write_bytes("a.bin", content))
    assert outside.read_bytes() == b"outside"
    assert _left_behind(root, guest_tmp) == []


def test_a_bound_too_small_for_the_program_says_so(tmp_path: Path, guest_tmp: Path) -> None:
    runner = _BoundedRunner(_root(tmp_path), bound=1024)
    with pytest.raises(RuntimeError, match="takes 1024 bytes of command stdin"):
        asyncio.run(_workspace(runner, guest_tmp).write_bytes("a.bin", b"x"))
    assert runner.operations == []


def test_wrappers_declare_the_bound_and_a_deferred_runner_learns_it(
    tmp_path: Path, guest_tmp: Path
) -> None:
    root = _root(tmp_path)
    live = _BoundedRunner(root)

    wrapped = LaunchedRunner(_deferred(live, root), lambda command: command)
    assert wrapped.max_exec_stdin_bytes is None

    # The first write starts the runner, finds it too large for one command, and splits.
    asyncio.run(_workspace(wrapped, guest_tmp).write_bytes("a.bin", _CONTENT))
    assert wrapped.max_exec_stdin_bytes == live.max_exec_stdin_bytes
    assert set(live.operations) == {"write_part"}
    assert (root / "a.bin").read_bytes() == _CONTENT


def test_a_brokered_sandbox_takes_a_file_larger_than_its_stdin_bound(tmp_path: Path) -> None:
    assert LocalRunner.max_exec_stdin_bytes is None
    assert BrokeredSandboxRunner.max_exec_stdin_bytes == MAX_COMMAND_STDIN_BYTES
    content = os.urandom(2 * MAX_COMMAND_STDIN_BYTES)

    async def run() -> None:
        broker = FakeBroker(tmp_path / "cloud")
        client = broker.client()
        created = await client.create(
            idempotency_key="split-write",
            image="coding-python",
            egress_mode="none",
            lease_seconds=60,
        )
        sandbox = await client.wait_until_ready(created.id, timeout_s=5, poll_interval_s=0)
        runner = BrokeredSandboxRunner(client, sandbox, poll_wait_seconds=1)
        workspace = RunnerWorkspace(
            runner, workspace_id="brokered", python_executable=sys.executable
        )
        await workspace.write_bytes("parameters.bin", content)
        assert len(broker.started) == 3
        first = await workspace.read_bytes("parameters.bin", max_bytes=len(content))
        rest = await workspace.read_bytes(
            "parameters.bin", offset=len(first.content), max_bytes=len(content)
        )
        assert first.content + rest.content == content
        await runner.close()

    asyncio.run(run())


def _guard_runner(root: Path, *, room: int) -> _BoundedRunner:
    """A runner whose bound leaves ``room`` bytes beside the guard program."""

    return _BoundedRunner(root, bound=len(guest_guard.GUEST_GUARD_PROGRAM.encode()) + room)


def test_create_and_replace_keep_the_whole_stdin_bound(tmp_path: Path, guest_tmp: Path) -> None:
    root = _root(tmp_path)
    runner = _guard_runner(root, room=4)
    workspace = _workspace(runner, guest_tmp)
    bound = runner.max_exec_stdin_bytes
    beside = b"abc"  # Four bytes of base64: all the room beside the program.
    alone = os.urandom(bound // 4 * 3)  # All the bound takes without it.

    async def run() -> None:
        created = await workspace.create_bytes("a.bin", beside)
        replaced = await workspace.replace_bytes(
            "a.bin", alone, expected_revision=str(created.after_revision)
        )
        assert (root / "a.bin").read_bytes() == alone
        await workspace.create_bytes("b.bin", alone)
        assert (root / "b.bin").read_bytes() == alone
        with pytest.raises(ValueError, match="stdin exceeds"):
            await workspace.replace_bytes(
                "a.bin", alone + b"abc", expected_revision=str(replaced.after_revision)
            )
        assert (root / "a.bin").read_bytes() == alone

    asyncio.run(run())
    assert runner.operations == ["create", "replace", "create"]
    assert runner.stdin_sizes == [bound, len(alone) // 3 * 4, len(alone) // 3 * 4]


def test_a_large_create_is_the_first_command_of_a_deferred_runner(
    tmp_path: Path, guest_tmp: Path
) -> None:
    root = _root(tmp_path)
    live = _guard_runner(root, room=0)
    deferred = _deferred(live, root)
    content = os.urandom(live.max_exec_stdin_bytes // 4 * 3)
    asyncio.run(_workspace(deferred, guest_tmp).create_bytes("a.bin", content))
    assert (root / "a.bin").read_bytes() == content
    assert live.operations == ["create"]


def test_a_brokered_sandbox_creates_a_file_that_fills_its_stdin_bound(tmp_path: Path) -> None:
    content = os.urandom(MAX_COMMAND_STDIN_BYTES // 4 * 3)

    async def run() -> None:
        broker = FakeBroker(tmp_path / "cloud")
        runner = await broker.runner(idempotency_key="full-create", lease_seconds=60)
        workspace = RunnerWorkspace(
            runner, workspace_id="brokered", python_executable=sys.executable
        )
        result = await workspace.create_bytes("full.bin", content)
        assert result.after_sha256 == sha256(content).hexdigest()
        with pytest.raises(ValueError, match="stdin exceeds"):
            await workspace.create_bytes("over.bin", content + b"x")
        await runner.close()

    asyncio.run(run())


def test_the_stdin_bound_counts_bytes_not_characters() -> None:
    def exceeds(bound: int | None, stdin: str | None) -> bool:
        runner: Any = SimpleNamespace(max_exec_stdin_bytes=bound)
        return guest_guard._exceeds_stdin_bound(runner, "ab", stdin)

    assert not exceeds(None, "é" * 100)
    assert not exceeds(2, None) and exceeds(1, None)
    assert not exceeds(4, "cd") and exceeds(3, "cd")
    assert not exceeds(4, "é") and exceeds(3, "é")


def test_a_sidecar_runner_takes_a_file_larger_than_its_stdin_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.runners.lambda_microvm_harness import ClientTokenLambdaModel, SupervisorTransport

    from cayu.runners import LambdaMicroVMRunner, aws_lambda_microvm

    monkeypatch.setattr(aws_lambda_microvm, "LAMBDA_MICROVM_MAX_STDIN_BYTES", _BOUND)
    root = _root(tmp_path)
    runner = LambdaMicroVMRunner(
        ClientTokenLambdaModel(),
        microvm_id="microvm-split-write",
        endpoint="microvm-split-write.lambda-microvm.invalid",
        endpoint_transport=SupervisorTransport(root),
        default_cwd=str(root),
        poll_interval_s=0,
    )
    workspace = RunnerWorkspace(runner, python_executable=sys.executable)
    content = os.urandom(_BOUND)
    operations: list[str] = []
    original_exec = runner._exec

    async def recording_exec(command: ExecCommand, **kwargs: Any) -> ExecResult:
        assert command.argv is not None
        operations.append(command.argv[3])
        return await original_exec(command, **kwargs)

    monkeypatch.setattr(runner, "_exec", recording_exec)

    async def run() -> None:
        await workspace.write_bytes("a.bin", content)
        assert (root / "a.bin").read_bytes() == content
        assert len(operations) > 1 and set(operations) == {"write_part"}
        # Only write_bytes splits.
        with pytest.raises(ValueError, match="stdin exceeds"):
            await workspace.create_bytes("b.bin", content)
        with pytest.raises(ValueError, match="stdin exceeds"):
            await workspace.write_tar_bytes(content)
        assert not (root / "b.bin").exists()

    asyncio.run(run())
